"""수위 변동 점검 스크립트(scripts/eval_level_variability.py) — 가르는 규칙과 저장된 수치와의 일치.

저장된 백테스트를 조용한 날 / 움직인 날로 가를 뿐이므로, 갈라서 다시 센 전체 오차는 산출물에 적힌 시험 오차와 같아야 한다.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REGION = "geum_mainstem"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("eval_level_variability", ROOT / "scripts" / "eval_level_variability.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script() -> Any:
    return _load_script()


@pytest.fixture(scope="module")
def payload(script: Any) -> dict[str, Any]:
    return script.build(ROOT / "regions", [REGION])


def test_change_stats_counts_only_observed_pairs(script: Any) -> None:
    y = np.full(200, 2.0)
    y[100:] = 2.5  # 한 번 50 cm 오른다
    y[10] = np.nan  # 결측 하루 — 이 날이 낀 쌍은 세지 않는다
    week = script.change_stats(y, 7, 0.10)
    assert week["n"] == 193 - 2
    assert week["median_abs_m"] == 0.0
    assert week["max_abs_m"] == pytest.approx(0.5)
    assert week["share_moving"] == pytest.approx(7 / 191)
    assert week["moving_median_abs_m"] == pytest.approx(0.5)
    assert week["top5pct_share_of_squares"] == pytest.approx(1.0)


def test_split_backtest_persistence_and_perfect(script: Any) -> None:
    rng = np.random.default_rng(0)
    origin = 3.0 + rng.normal(0, 0.02, 400)
    truth = origin + rng.normal(0, 0.02, 400)
    truth[::10] += 0.4  # 열흘에 한 번 40 cm 오른다
    same = script.split_backtest(truth, origin, origin, 0.10)
    assert same["skill_vs_persistence"] == pytest.approx(0.0)
    assert same["calm"]["n"] + same["moving"]["n"] == same["n"]
    assert same["rising"]["n"] + same["falling"]["n"] == same["moving"]["n"]
    assert same["rising"]["followed_fraction_median"] == pytest.approx(0.0)
    assert same["moving"]["share_of_squared_error"] > 0.9
    perfect = script.split_backtest(truth, truth, origin, 0.10)
    assert perfect["mae_m"] == pytest.approx(0.0)
    assert perfect["nse"] == pytest.approx(1.0)
    assert perfect["rising"]["followed_fraction_median"] == pytest.approx(1.0)


def test_tier_cuts_and_rank_correlation(script: Any) -> None:
    low, high = script.TIER_CUTS
    assert script.tier_of(low - 0.01) == "steady"
    assert script.tier_of(low) == "eventful"
    assert script.tier_of(high) == "always"
    assert script.rank_correlation([1, 2, 3, 4], [10, 20, 40, 80]) == pytest.approx(1.0)
    assert script.rank_correlation([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)
    assert script.rank_correlation([1, 1, 1], [1, 2, 3]) is None


def test_within_year_width_ignores_a_step_between_years(script: Any) -> None:
    """기준면이 한 번 옮겨 간 지점 — 전 기간 폭은 부풀어도 한 해 안의 폭은 그대로다."""

    from types import SimpleNamespace

    dates = np.arange(np.datetime64("2020-01-01"), np.datetime64("2023-01-01"))
    wave = 0.1 * np.sin(np.arange(dates.size) * 2 * np.pi / 365.25)
    y = np.where(dates < np.datetime64("2021-01-01"), 2.0, 5.0) + wave
    station = SimpleNamespace(id="s", name="s", terrain="mainstem")
    row = script.station_row("r", station, SimpleNamespace(y=y, dates=dates), {"split": {"test_start": "2022-01-01"}})
    assert sorted(row["level_p05_95_by_year"]) == ["2020", "2021", "2022"]
    assert row["level"]["p05_95_m"] > 2.5
    assert row["level_p05_95_year_median_m"] == pytest.approx(0.2, abs=0.02)
    assert row["level_p05_95_year_median_before_test_m"] == pytest.approx(0.2, abs=0.02)
    assert row["backtest"] == {}


def test_backtest_split_reproduces_stored_test_error(script: Any, payload: dict[str, Any]) -> None:
    assert payload["n_stations"] >= 3
    for row in payload["stations"]:
        assert row["tier"] in {"steady", "eventful", "always"}
        assert row["level"]["p05_95_m"] <= row["level"]["min_max_m"]
        for h in script.BACKTEST_HORIZONS:
            cell = row["backtest"][str(h)]
            assert cell["rmse_m"] == pytest.approx(cell["stored_test_rmse_m"], abs=1e-9)
            assert cell["calm"]["n"] + cell["moving"]["n"] == cell["n"]
            parts = (cell["calm"].get("share_of_squared_error") or 0.0) + (cell["moving"].get("share_of_squared_error") or 0.0)
            assert parts == pytest.approx(1.0)


def test_markdown_tables_have_one_row_per_station(script: Any, payload: dict[str, Any]) -> None:
    tables = script.render_markdown(payload)
    assert {"distribution", "backtest_1", "backtest_7", "backtest_30", "correlation", "tiers"} <= set(tables)
    assert len(tables["distribution"].splitlines()) == 2 + payload["n_stations"]
    assert len(tables["backtest_7"].splitlines()) == 2 + payload["n_stations"]
