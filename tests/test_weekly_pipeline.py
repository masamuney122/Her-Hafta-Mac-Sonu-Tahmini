"""Sprint 5 testleri: geçmiş tahmin değerlendirme, haftalık orkestratör, Markdown bülten ve hata toleransı."""

from datetime import UTC, datetime

import pytest

from superlig_predictor.db.session import session_scope
from superlig_predictor.modeling.predictor import predict_round
from superlig_predictor.pipelines.evaluate import evaluate_saved_predictions, update_run_metrics
from superlig_predictor.pipelines.predict import save_predictions
from superlig_predictor.pipelines.scheduler import seconds_until_next_run
from superlig_predictor.pipelines.web_export import export_web_data
from superlig_predictor.pipelines.weekly import run_weekly_pipeline


def test_evaluate_saved_predictions_on_finished_round(engine, league_data):
    # 15. hafta bitmiş maçlardan oluşur; tahmin kaydedip değerlendirelim.
    preds = predict_round(league_data, 15, mode="hybrid")
    with session_scope(engine) as session:
        run_id = save_predictions(session, preds, 15)
        rep = update_run_metrics(session, run_id)
        overall = evaluate_saved_predictions(session)

    assert rep.n_matches == 9
    assert rep.rps is not None and 0.0 <= rep.rps <= 1.0
    assert rep.log_loss is not None and rep.log_loss > 0.0
    assert rep.ece is not None and 0.0 <= rep.ece <= 1.0
    assert rep.market_rps is not None and rep.n_market_matches == 9
    assert overall.n_matches >= 9


def test_weekly_pipeline_generates_markdown_and_tolerates_etl_failure(engine, tmp_path):
    with session_scope(engine) as session:
        result = run_weekly_pipeline(
            session,
            provider_name="broken_provider",   # ETL hata fırlatmalı ama akış kırılmamalı
            model_mode="hybrid",
            skip_etl=False,
            skip_intel=True,
            report_dir=tmp_path,
        )

    assert result.round_number == 17
    assert len(result.predictions) == 9
    assert len(result.warnings) == 1
    assert "ETL adımı atlandı" in result.warnings[0]
    assert result.report_path is not None and result.report_path.exists()

    content = result.report_path.read_text(encoding="utf-8")
    assert "17. Hafta Tahmin Bülteni" in content
    assert "Maç Tahminleri ve Piyasa Kıyaslaması" in content
    assert "Pipeline Uyarıları" in content
    assert "Galatasaray" in content


def test_scheduler_next_run_seconds():
    # Çarşamba 10:00 UTC -> Perşembe 10:00 UTC tam 24 saat (86400 sn)
    wed = datetime(2026, 12, 16, 10, 0, tzinfo=UTC)
    assert seconds_until_next_run(target_weekday=3, target_hour_utc=10, now=wed) == pytest.approx(86400.0)
    # Perşembe 10:00 UTC'de bir sonraki hafta (7 gün) hesaplanmalı
    thu = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)
    assert seconds_until_next_run(target_weekday=3, target_hour_utc=10, now=thu) == pytest.approx(7 * 86400.0)


def test_export_web_data_schema(engine, tmp_path):
    import json

    out = tmp_path / "latest.json"
    with session_scope(engine) as session:
        export_web_data(session, output_path=out, include_backtest=False)

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["round"] == 17
    assert len(payload["matches"]) == 9
    first = payload["matches"][0]
    assert len(first["score_matrix"]) == 6 and len(first["score_matrix"][0]) == 6
    assert len(first["top3_scores"]) == 3
    assert len(first["lineups"]["home"]["starters"]) == 11
