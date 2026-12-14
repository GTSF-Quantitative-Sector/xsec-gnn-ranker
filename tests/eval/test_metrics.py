import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from gnns.eval import metrics

T1, T2 = datetime(2024, 1, 5, 16), datetime(2024, 1, 12, 16)


def _pred() -> pl.DataFrame:
    # T1: scores rank perfectly (IC 1); T2: perfectly reversed (IC -1).
    return pl.DataFrame(
        {
            "timestamp": [T1] * 4 + [T2] * 4,
            "ticker": list("ABCD") * 2,
            "score": [4.0, 3.0, 2.0, 1.0] * 2,
            "fwd_return": [0.04, 0.03, 0.02, 0.01, -0.04, -0.03, -0.02, -0.01],
        }
    )


def test_daily_ic_and_summary():
    ic = metrics.daily_ic(_pred())
    assert ic["ic"].to_list() == pytest.approx([1.0, -1.0])
    s = metrics.ic_summary(ic)
    assert s["mean_ic"] == pytest.approx(0.0) and s["hit_rate"] == 0.5 and s["n_dates"] == 2


def test_icir_annual_and_its_relation_to_ic_t():
    ic = pl.DataFrame({"ic": [0.1, 0.3, 0.2, 0.0]})  # mean 0.15, std 0.129
    icir = 0.15 / 0.12909944
    s = metrics.ic_summary(ic, periods_per_year=52.0)
    assert s["icir_annual"] == pytest.approx(icir * math.sqrt(52))
    assert s["ic_t"] == pytest.approx(icir * math.sqrt(4))
    years = 4 / 52
    assert s["ic_t"] == pytest.approx(s["icir_annual"] * math.sqrt(years))


@pytest.mark.parametrize(("bar", "expected"), [("1d", 252), ("5d", 50.4), ("65m", 6 * 252)])
def test_bars_per_year(bar, expected):
    assert metrics.bars_per_year(bar) == pytest.approx(expected)


def test_cross_sectional_corr():
    f = pl.DataFrame(
        {
            "timestamp": [T1] * 4 + [T2] * 4,
            "a": [1.0, 2.0, 3.0, 4.0] * 2,
            "b": [2.0, 4.0, 6.0, 9.0] * 2,  # same order as a
            "c": [4.0, 3.0, 2.0, 1.0] * 2,  # reversed
        }
    )
    m = metrics.cross_sectional_corr(f, ["a", "b", "c"])
    assert m.ravel().tolist() == pytest.approx([1, 1, -1, 1, 1, -1, -1, -1, 1])


def test_quantiles_top_k_and_universe():
    p = _pred()
    q = metrics.quantile_returns(p, 2).filter(pl.col("timestamp") == T1)
    assert q["ret"].to_list() == pytest.approx([0.035, 0.015])  # Q1 = top scores
    assert metrics.top_k_returns(p, 1)["ret"].to_list() == pytest.approx([0.04, -0.04])
    assert metrics.universe_returns(p)["ret"].to_list() == pytest.approx([0.025, -0.025])


def _ranked_dates(rets: list[list[float]]) -> pl.DataFrame:
    """One date per row; names scored best first, with the given returns."""
    rows = [
        (T1 + timedelta(weeks=w), f"N{i:02d}", -float(i), r)
        for w, date in enumerate(rets)
        for i, r in enumerate(date)
    ]
    return pl.DataFrame(rows, schema=["timestamp", "ticker", "score", "fwd_return"], orient="row")


def test_quantile_summary_corr_and_tail_spread():
    rising = [[0.04, 0.03, 0.02, 0.01], [0.08, 0.03, 0.02, 0.01]]
    s = metrics.quantile_summary(_ranked_dates(rising), 4)
    assert s["quantile_corr"] == pytest.approx(1.0)
    assert s["spread_mean"] == pytest.approx(0.05)  # (0.03 + 0.07) / 2
    assert s["spread_t"] == pytest.approx(0.05 / np.std([0.03, 0.07], ddof=1) * math.sqrt(2))
    falling = metrics.quantile_summary(_ranked_dates([r[::-1] for r in rising]), 4)
    assert falling["quantile_corr"] == pytest.approx(-1.0)


def test_spread_takes_a_tenth_of_the_names_from_each_end():
    rets = [float(20 - i) for i in range(20)]  # 20 (best) .. 1
    means = {
        q: metrics.quantile_summary(_ranked_dates([rets, rets]), q)["spread_mean"] for q in (10, 20)
    }
    assert means == pytest.approx({10: 18.0, 20: 18.0})  # (20 + 19) / 2 - (2 + 1) / 2


def test_paired_folds_matches_the_t_interval():
    a, b = [0.03, 0.01, 0.05, 0.02], [0.01, 0.02, 0.01, 0.01]
    r = metrics.paired_folds(a, b)
    d = np.subtract(a, b)
    se = d.std(ddof=1) / 2
    assert r["diff"] == pytest.approx(d.mean()) and r["se"] == pytest.approx(se)
    assert r["ci_high"] - r["diff"] == pytest.approx(3.182446 * se)  # t(3), 97.5%
    assert r["diff"] - r["ci_low"] == pytest.approx(3.182446 * se)
    assert (r["folds_won"], r["folds"]) == (3, 4)
    with pytest.raises(ValueError, match="at least 2 folds"):
        metrics.paired_folds([1.0], [0.0])


def test_seed_average_averages_ranks_not_raw_scores():
    p = _ranked_dates([[0.1, 0.2, 0.3]])
    loud = p.with_columns(score=pl.Series([0.0, 5000.0, 1000.0]))  # ranks 1, 3, 2
    avg = metrics.seed_average([p, loud.reverse()])  # p's ranks 3, 2, 1
    assert avg["ticker"].to_list() == ["N00", "N01", "N02"]
    assert avg["score"].to_list() == pytest.approx([4 / 6, 5 / 6, 3 / 6])
    assert avg["fwd_return"].to_list() == [0.1, 0.2, 0.3]
    one = metrics.daily_ic(metrics.seed_average([loud]))["ic"].to_list()
    assert one == pytest.approx(metrics.daily_ic(loud)["ic"].to_list())
    with pytest.raises(ValueError, match="same names and dates"):
        metrics.seed_average([p, p.head(2)])


def test_outside_drops_the_dates_inside_any_period():
    p = _ranked_dates([[0.1]] * 5)
    t = p["timestamp"].to_list()
    assert metrics.outside(p, [(t[1], t[2]), (t[4], t[4])])["timestamp"].to_list() == [t[0], t[3]]
    assert metrics.outside(p, []).equals(p)
