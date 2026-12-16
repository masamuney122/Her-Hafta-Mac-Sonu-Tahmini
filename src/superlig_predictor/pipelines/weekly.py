"""Hata toleranslı haftalık uçtan uca tahmin orkestratörü ve Markdown bülten üreticisi.

Adımlar:
1. Biten haftanın sonuç, dizilim ve oyuncu istatistiklerini çek (opsiyonel; hata olursa uyarıyla devam).
2. Kaydedilmiş önceki tahminleri gerçek sonuçlarla değerlendir (RPS / Log-Loss / ECE).
3. Gelecek haftanın takımları için Google News RSS + LLM sakatlık/ceza taraması (hata toleranslı).
4. Gelecek haftanın tahminlerini üret, veritabanına kaydet ve Markdown bülteni yaz.
"""

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.core.enums import SeasonScope
from superlig_predictor.features.data import load_league_data
from superlig_predictor.features.estimated_xi import estimate_starting_xi
from superlig_predictor.modeling.predictor import MatchPrediction, next_round, predict_round, round_fixtures
from superlig_predictor.pipelines.etl import run_etl_sync
from superlig_predictor.pipelines.evaluate import EvaluationReport, evaluate_saved_predictions
from superlig_predictor.pipelines.intel import run_intel_sync
from superlig_predictor.pipelines.predict import save_predictions

log = logging.getLogger(__name__)


@dataclass
class WeeklyRunResult:
    round_number: int
    model_run_id: int
    predictions: list[MatchPrediction]
    evaluation: EvaluationReport
    report_path: Path | None = None
    warnings: list[str] = field(default_factory=list)


def render_weekly_markdown(
    *,
    season_code: str,
    round_number: int,
    predictions: list[MatchPrediction],
    evaluation: EvaluationReport,
    missing_notes: dict[str, list[str]],
    warnings: list[str],
) -> str:
    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Süper Lig {season_code} — {round_number}. Hafta Tahmin Bülteni",
        f"_Üretim zamanı: {now_str} | Model: `{predictions[0].model_name if predictions else '-'}`_",
        "",
        "## Maç Tahminleri ve Piyasa Kıyaslaması",
        "",
        "| Maç | Beklenen Gol (xG) | 1 | X | 2 | 2.5 Üst | Piyasa (1-X-2) | En Olası 3 Skor |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for p in predictions:
        market = " / ".join(f"{x:.2f}" for x in p.market_probs) if p.market_probs else "-"
        top3 = ", ".join(f"**{s}** ({pr:.0%})" for s, pr in p.probs.top3_scores)
        lines.append(
            f"| {p.home_name} - {p.away_name} | {p.lambda_home:.2f} - {p.lambda_away:.2f} "
            f"| {p.probs.home:.0%} | {p.probs.draw:.0%} | {p.probs.away:.0%} | {p.probs.over_25:.0%} "
            f"| {market} | {top3} |"
        )

    # Öne çıkan bağlam ve eksik notları
    lines.extend(["", "## Öne Çıkan Sinyaller ve Eksikler", ""])
    any_note = False
    for p in predictions:
        notes: list[str] = []
        rest_diff = p.features.get("rest_days_diff", 0.0)
        if abs(rest_diff) >= 2.0:
            notes.append(
                f"Dinlenme farkı: {p.home_name} {p.features.get('home_rest_days', 0):.1f} gün vs "
                f"{p.away_name} {p.features.get('away_rest_days', 0):.1f} gün"
            )
        if p.market_probs:
            edge_h = p.probs.home - p.market_probs[0]
            edge_a = p.probs.away - p.market_probs[2]
            if max(abs(edge_h), abs(edge_a)) >= 0.06:
                notes.append(
                    f"Piyasa ayrışması: Ev {edge_h:+.0%}, Dep {edge_a:+.0%}"
                )
        for team_name in (p.home_name, p.away_name):
            if missing_notes.get(team_name):
                notes.append(f"{team_name} eksikler: {', '.join(missing_notes[team_name])}")
        if notes:
            any_note = True
            lines.append(f"- **{p.home_name} - {p.away_name}:** " + " | ".join(notes))
    if not any_note:
        lines.append("- Bu hafta için kritik dinlenme farkı veya sakatlık uyarısı bulunmadı.")

    if evaluation.n_matches > 0 and evaluation.rps is not None:
        lines.extend([
            "",
            "## Geçmiş Tahmin Performansı (Gerçekleşen)",
            "",
            f"- Değerlendirilen maç: **{evaluation.n_matches}**",
            f"- Model RPS: **{evaluation.rps:.4f}** | Log-Loss: **{evaluation.log_loss:.4f}** "
            f"| Brier: **{evaluation.brier:.4f}** | Kalibrasyon (ECE): **{evaluation.ece:.4f}**",
        ])
        if evaluation.market_rps is not None:
            diff = evaluation.rps - evaluation.market_rps
            lines.append(f"- Piyasa RPS: **{evaluation.market_rps:.4f}** (fark: `{diff:+.4f}`)")

    if warnings:
        lines.extend(["", "## Pipeline Uyarıları", ""])
        for w in warnings:
            lines.append(f"- {w}")

    lines.append("")
    return "\n".join(lines)


def run_weekly_pipeline(
    session: Session,
    *,
    provider_name: str = "espn",
    llm_mode: str = "auto",
    model_mode: str = "hybrid",
    round_number: int | None = None,
    skip_etl: bool = False,
    skip_intel: bool = False,
    include_europe: bool = False,
    report_dir: Path | None = Path("reports"),
    settings: Settings | None = None,
) -> WeeklyRunResult:
    cfg = settings or get_settings()
    warnings: list[str] = []

    # 1) Biten hafta ETL (hata toleranslı)
    if not skip_etl:
        try:
            run_etl_sync(
                session,
                provider_name=provider_name,
                season_code=cfg.current_season,
                scope=SeasonScope.FULL,
                include_europe=include_europe,
            )
        except Exception as exc:
            msg = f"ETL adımı atlandı (mevcut DB verisi kullanılıyor): {exc}"
            log.warning(msg)
            warnings.append(msg)

    # 2) Önceki tahminlerin değerlendirilmesi
    evaluation = evaluate_saved_predictions(session)

    # Gelecek haftayı ve o haftanın takımlarını belirle
    data = load_league_data(session)
    target_round = round_number or next_round(data, cfg)
    fixtures = round_fixtures(data, cfg.current_season, target_round)
    round_team_ids = sorted(set(fixtures["home_id"].tolist()) | set(fixtures["away_id"].tolist()))
    round_team_names = [data.team_names[tid] for tid in round_team_ids if tid in data.team_names]

    # 3) Haftalık haber + sakatlık NLP istihbaratı (hata toleranslı)
    if not skip_intel and round_team_names:
        try:
            run_intel_sync(session, team_names=round_team_names, llm_mode=llm_mode)
            data = load_league_data(session)  # Yeni sakatlık kayıtlarını bellek tablosuna yansıt
        except Exception as exc:
            msg = f"Haber/NLP istihbaratı atlandı: {exc}"
            log.warning(msg)
            warnings.append(msg)

    # 4) Tahmin üret ve kaydet
    predictions = predict_round(data, target_round, cfg, mode=model_mode)
    run_id = save_predictions(session, predictions, target_round, cfg)

    # 5) Tahmini İlk 11 eksik notlarını topla ve Markdown bülteni yaz
    as_of = fixtures["kickoff"].min().to_pydatetime()
    missing_notes: dict[str, list[str]] = {}
    for tid in round_team_ids:
        xi = estimate_starting_xi(session, tid, cutoff_utc=as_of, settings=cfg)
        if xi.missing_starters:
            missing_notes[data.team_names[tid]] = [
                f"{m.player_name} ({m.position}, {m.status} -> {m.replacement_name or '-'})"
                for m in xi.missing_starters
            ]

    report_path: Path | None = None
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"{cfg.current_season}_round_{target_round:02d}.md"
        md = render_weekly_markdown(
            season_code=cfg.current_season,
            round_number=target_round,
            predictions=predictions,
            evaluation=evaluation,
            missing_notes=missing_notes,
            warnings=warnings,
        )
        report_path.write_text(md, encoding="utf-8")

    return WeeklyRunResult(
        round_number=target_round,
        model_run_id=run_id,
        predictions=predictions,
        evaluation=evaluation,
        report_path=report_path,
        warnings=warnings,
    )
