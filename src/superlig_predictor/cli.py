"""Komut satırı arayüzü.

Örnek:
    superlig init-db
    superlig seed
    superlig backtest --start-round 1
    superlig predict
"""

import logging
from pathlib import Path

import typer

from superlig_predictor.core.config import get_settings
from superlig_predictor.core.enums import SeasonScope
from superlig_predictor.db.session import create_schema, make_engine, session_scope
from superlig_predictor.features.data import load_league_data
from superlig_predictor.features.estimated_xi import estimate_starting_xi
from superlig_predictor.features.team_priors import update_team_priors
from superlig_predictor.modeling.predictor import next_round, predict_round
from superlig_predictor.modeling.walk_forward import run_walk_forward
from superlig_predictor.nlp.entity_matcher import EntityMatcher
from superlig_predictor.pipelines.etl import cache_summary, run_etl_sync
from superlig_predictor.pipelines.evaluate import evaluate_saved_predictions
from superlig_predictor.pipelines.ingest import Ingestor
from superlig_predictor.pipelines.intel import run_intel_sync
from superlig_predictor.pipelines.predict import save_predictions
from superlig_predictor.pipelines.web_export import export_web_data
from superlig_predictor.pipelines.weekly import run_weekly_pipeline
from superlig_predictor.providers.mock_seed import SeedDataProvider

app = typer.Typer(help="Süper Lig haftalık skor tahmin sistemi", no_args_is_help=True)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


@app.command("init-db")
def init_db() -> None:
    """Veritabanı tablolarını oluşturur."""
    create_schema(make_engine())
    typer.echo("Tablolar hazır.")


@app.command()
def seed(random_seed: int = 42) -> None:
    """Deterministik örnek Süper Lig verisini yükler ve sezon başı prior'larını hesaplar."""
    engine = make_engine()
    create_schema(engine)
    with session_scope(engine) as session:
        report = Ingestor(session, SeedDataProvider(seed=random_seed)).run()
        update_team_priors(session)
    for key, count in report.counts.items():
        typer.echo(f"  {key:<20} {count}")
    typer.echo(f"  Oyuncu xG'si eksik maç: {report.missing_player_xg_matches}")


@app.command("compute-priors")
def compute_priors() -> None:
    """Geçen sezondan sezon başı takım güçlerini yeniden hesaplar."""
    with session_scope(make_engine()) as session:
        update_team_priors(session)
        data = load_league_data(session)
    typer.echo(f"{'Takım':<20}{'Hücum':>8}{'Savunma':>9}")
    for team_id, prior in sorted(data.priors.items(), key=lambda kv: kv[1].defense - kv[1].attack):
        typer.echo(f"{data.team_names[team_id]:<20}{prior.attack:>8.3f}{prior.defense:>9.3f}")


@app.command()
def backtest(
    start_round: int = 1,
    end_round: int | None = None,
    mode: str = typer.Option("compare", help="compare | hybrid | dixon_coles"),
) -> None:
    """Walk-forward doğrulama: dixon_coles, hybrid_lgbm, piyasa ve taban çizgisini karşılaştırır."""
    with session_scope(make_engine()) as session:
        data = load_league_data(session)
    result = run_walk_forward(data, start_round, end_round, mode=mode)
    typer.echo(f"\nWalk-forward ({get_settings().current_season}, hafta {start_round}+, mod={mode}) - düşük daha iyi\n")
    typer.echo(result.summary.round(4).to_string())
    if "market" in result.summary.index:
        typer.echo(f"\nModel - piyasa RPS farkı: {result.model_vs_market_rps:+.4f} (negatif = model daha iyi)")


@app.command()
def predict(
    round_number: int | None = typer.Option(None, "--round"),
    mode: str = typer.Option("hybrid", help="hybrid | dixon_coles"),
    save: bool = True,
) -> None:
    """Gelecek (veya verilen) haftanın tahminlerini üretir, piyasa ile karşılaştırır ve kaydeder."""
    with session_scope(make_engine()) as session:
        data = load_league_data(session)
        round_number = round_number or next_round(data)
        predictions = predict_round(data, round_number, mode=mode)
        if save:
            run_id = save_predictions(session, predictions, round_number)

    typer.echo(f"\n{get_settings().current_season} - {round_number}. hafta tahminleri\n")
    header = f"{'Maç':<36}{'xG':>11}  {'1':>5}{'X':>6}{'2':>6}  {'Ü2.5':>5}  {'Piyasa 1-X-2':<17}{'En olası skorlar'}"
    typer.echo(header)
    typer.echo("-" * len(header) + "-" * 20)
    for p in predictions:
        market = " ".join(f"{x:.2f}" for x in p.market_probs) if p.market_probs else "-"
        top3 = ", ".join(f"{s} ({pr:.0%})" for s, pr in p.probs.top3_scores)
        typer.echo(f"{p.home_name + ' - ' + p.away_name:<36}{p.lambda_home:>5.2f}-{p.lambda_away:<5.2f}"
                   f"  {p.probs.home:>5.2f}{p.probs.draw:>6.2f}{p.probs.away:>6.2f}  {p.probs.over_25:>5.2f}"
                   f"  {market:<17}{top3}")
        rest = p.features
        if abs(rest["rest_days_diff"]) >= 2:
            typer.echo(f"{'':<4}dinlenme: ev {rest['home_rest_days']:.1f} gün / dep {rest['away_rest_days']:.1f} gün")
    if save:
        typer.echo(f"\nKaydedildi (model_run_id={run_id}).")


@app.command("etl-sync")
def etl_sync(
    provider: str = typer.Option("espn", help="Veri sağlayıcı: espn | sofascore | auto"),
    season: str = typer.Option("2026-27", help="Sezon kodu: 2026-27 veya 2025-26"),
    scope: str = typer.Option(SeasonScope.FULL, help="full | formations_only"),
    max_days: int | None = typer.Option(None, help="Test/hızlı çekim için maç günü sınırı"),
    include_europe: bool = typer.Option(False, help="Avrupa kupası fikstürlerini de çek (dinlenme günü)"),
    refresh_cache: bool = typer.Option(False, help="Önbelleği yoksay ve yeniden çek"),
) -> None:
    """Canlı ücretsiz kaynaktan ham veriyi önbelleğe alır ve veritabanına işler."""
    engine = make_engine()
    create_schema(engine)
    with session_scope(engine) as session:
        summary = run_etl_sync(
            session,
            provider_name=provider,
            season_code=season,
            scope=scope,
            max_matchdays=max_days,
            include_europe=include_europe,
            refresh_cache=refresh_cache,
        )
    typer.echo(
        f"\nETL tamamlandı | kaynak={summary.provider_used} | sezon={summary.season_code} ({summary.scope})\n"
        f"HTTP: {summary.network_requests} yeni istek, {summary.cache_hits} önbellek isabeti"
    )
    for key, count in summary.ingest.counts.items():
        typer.echo(f"  {key:<20} {count}")
    typer.echo(f"  Oyuncu xG'si eksik maç: {summary.ingest.missing_player_xg_matches}")


@app.command("cache-stats")
def cache_stats() -> None:
    """Ham önbellek (`raw_source_cache`) doluluk özetini gösterir."""
    with session_scope(make_engine()) as session:
        rows = cache_summary(session)
    if not rows:
        typer.echo("Önbellek boş.")
        return
    typer.echo(f"{'Kaynak':<14}{'Tip':<18}{'Kayıt':>8}")
    for source, entity_type, count in rows:
        typer.echo(f"{source:<14}{entity_type:<18}{count:>8}")


@app.command("intel-sync")
def intel_sync(
    team: list[str] = typer.Option(None, "--team", help="Belirli takım(lar); boşsa tüm TR takımları"),
    llm: str = typer.Option("auto", help="auto | gemini | mock"),
    days: int = typer.Option(3, help="Google News RSS kaç günlük haber taranacak"),
    include_sports_feeds: bool = typer.Option(False, help="Genel Türkçe spor RSS beslemelerini de ekle"),
    refresh_cache: bool = typer.Option(False, help="RSS önbelleğini yoksay"),
) -> None:
    """Google News RSS haberlerini çekip LLM ile `player_availability` tablosunu günceller."""
    with session_scope(make_engine()) as session:
        summary = run_intel_sync(
            session,
            team_names=team or None,
            llm_mode=llm,
            days=days,
            include_sports_feeds=include_sports_feeds,
            refresh_cache=refresh_cache,
        )
    typer.echo(
        f"\nİstihbarat tamamlandı | LLM={summary.llm_provider} | takımlar={summary.teams_scanned} | "
        f"haberler={summary.articles_fetched}\n"
        f"HTTP: {summary.network_requests} yeni istek, {summary.cache_hits} önbellek isabeti\n"
        f"Çıkarılan: {summary.records_extracted} | Eşleşen: {summary.records_matched} | "
        f"Eşleşmeyen: {summary.records_unmatched}"
    )
    if summary.unmatched_names:
        typer.echo("Eşleşmeyen isimler: " + ", ".join(summary.unmatched_names[:10]))


@app.command("estimated-xi")
def estimated_xi(
    team: str = typer.Option(..., "--team", help="Takım adı veya kısaltması (örn. Galatasaray, FB)"),
    window: int = typer.Option(5, help="Son kaç lig maçı alışkanlık penceresi olsun"),
) -> None:
    """Takımın son maç alışkanlığı ve sakat/cezalı durumuna göre Tahmini İlk 11'ini gösterir."""
    with session_scope(make_engine()) as session:
        matched = EntityMatcher(session).match_team(team)
        if matched is None:
            typer.echo(f"Takım bulunamadı: {team}", err=True)
            raise typer.Exit(code=1)
        xi = estimate_starting_xi(session, matched.entity_id, window_matches=window)

    typer.echo(
        f"\n{matched.canonical_name} — Tahmini İlk 11 "
        f"(dizilim: {xi.formation or '-'}, son {xi.matches_sampled} maç)\n"
    )
    for slot in xi.starters:
        extra = f" <- {slot.replaces_player_name} yerine" if slot.replaces_player_name else ""
        typer.echo(
            f"  {slot.position:<4} {slot.player_name:<26} olasılık={slot.play_probability:.0%}"
            f"  ({slot.status}, son={slot.recent_starts} ilk11, {slot.season_minutes} dk){extra}"
        )
    if xi.missing_starters:
        typer.echo("\nEksik As Oyuncular:")
        for m in xi.missing_starters:
            typer.echo(
                f"  - {m.player_name} ({m.position}, {m.status}, güven={m.confidence:.2f})"
                f" -> yedek: {m.replacement_name or '-'}"
            )


@app.command()
def evaluate(model_run_id: int | None = typer.Option(None, help="Belirli model_run_id; boşsa son tahminler")) -> None:
    """Kaydedilmiş geçmiş tahminleri gerçek maç skorlarıyla değerlendirir (RPS, Log-Loss, ECE)."""
    with session_scope(make_engine()) as session:
        rep = evaluate_saved_predictions(session, model_run_id=model_run_id)
    if rep.n_matches == 0:
        typer.echo("Değerlendirilecek bitmiş maç tahmini bulunamadı.")
        return
    typer.echo(
        f"\nKaydedilmiş Tahmin Değerlendirmesi (n={rep.n_matches})\n"
        f"  RPS       : {rep.rps:.4f}\n"
        f"  Log-Loss  : {rep.log_loss:.4f}\n"
        f"  Brier     : {rep.brier:.4f}\n"
        f"  ECE       : {rep.ece:.4f}"
    )
    if rep.market_rps is not None and rep.rps is not None:
        typer.echo(f"  Piyasa RPS: {rep.market_rps:.4f} (fark: {rep.rps - rep.market_rps:+.4f}, n={rep.n_market_matches})")


@app.command("run-weekly")
def run_weekly(
    provider: str = typer.Option("espn", help="ETL sağlayıcısı: espn | sofascore | auto"),
    llm: str = typer.Option("auto", help="NLP çıkarıcı: auto | gemini | mock"),
    mode: str = typer.Option("hybrid", help="Model: hybrid | dixon_coles"),
    round_number: int | None = typer.Option(None, "--round", help="Belirli hafta; boşsa sıradaki hafta"),
    skip_etl: bool = typer.Option(False, help="ETL adımını atla"),
    skip_intel: bool = typer.Option(False, help="Haber/NLP adımını atla"),
    include_europe: bool = typer.Option(False, help="Avrupa kupası fikstürlerini de çek"),
    report_dir: Path = typer.Option(Path("reports"), help="Markdown bülten çıktı klasörü"),
) -> None:
    """Uçtan uca haftalık akış: ETL -> değerlendirme -> haber NLP -> tahmin -> Markdown bülten."""
    engine = make_engine()
    create_schema(engine)
    with session_scope(engine) as session:
        result = run_weekly_pipeline(
            session,
            provider_name=provider,
            llm_mode=llm,
            model_mode=mode,
            round_number=round_number,
            skip_etl=skip_etl,
            skip_intel=skip_intel,
            include_europe=include_europe,
            report_dir=report_dir,
        )
    typer.echo(
        f"\nHaftalık akış tamamlandı | Hafta={result.round_number} | model_run_id={result.model_run_id} "
        f"| maç={len(result.predictions)}"
    )
    if result.report_path:
        typer.echo(f"Bülten: {result.report_path}")
    if result.warnings:
        typer.echo("Uyarılar:")
        for w in result.warnings:
            typer.echo(f"  - {w}")


@app.command("export-web")
def export_web(
    output: Path = typer.Option(Path("docs/data/latest.json"), "--out", help="GitHub Pages JSON çıktı yolu"),
    round_number: int | None = typer.Option(None, "--round", help="Belirli hafta; boşsa sıradaki hafta"),
    mode: str = typer.Option("hybrid", help="hybrid | dixon_coles"),
    include_backtest: bool = typer.Option(True, help="Walk-Forward ablation metriklerini dahil et"),
) -> None:
    """GitHub Pages vitrini için güncel tahmin ve backtest verilerini JSON olarak dışa aktarır."""
    with session_scope(make_engine()) as session:
        path = export_web_data(
            session,
            output_path=output,
            round_number=round_number,
            mode=mode,
            include_backtest=include_backtest,
        )
    typer.echo(f"Web verisi üretildi: {path}")


if __name__ == "__main__":
    app()
