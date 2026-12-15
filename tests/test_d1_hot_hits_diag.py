"""The hot-hit diagnostic's distribution / response split on synthetic hits (post hoc, after study MU2l)."""

import sys
from pathlib import Path

import numpy as np
import pytest

D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
sys.path.insert(0, str(D1))
hh = pytest.importorskip("d1_hot_hits_diag")


def hits(rng, n_events=40, per_event=30, mev_scale=15.0, pe_per_mev=lambda e, d: 40.0 - 0.02 * d - 0.05 * e):
    """Columns event, PE, visible MeV, distance (cm), ADC; PE per MeV falls with hit energy and distance."""
    ev = np.repeat(np.arange(n_events), per_event).astype(float)
    e = rng.exponential(mev_scale, ev.size) + 0.2
    d = rng.uniform(0.0, 390.0, ev.size)
    pe = e * pe_per_mev(e, d)
    adc = np.minimum(pe * 3.0, 4095.0)
    return np.c_[ev, pe, e, d, adc]


def test_same_hits_split_to_zero_and_a_uniform_scale_is_all_response():
    h = hits(np.random.default_rng(1))
    s = hh.split(h, h)
    assert s["ratio"] == pytest.approx(1.0, abs=1e-14) and abs(s["distribution"]) < 1e-14 and abs(s["response"]) < 1e-14
    d = h.copy()
    d[:, hh.PE] *= 0.9
    s = hh.split(h, d)
    assert s["response"] == pytest.approx(-0.1, rel=1e-12) and abs(s["distribution"]) < 1e-14
    assert abs(s["closure"]) < 1e-14


def test_hotter_hits_at_the_same_response_are_all_distribution():
    rng = np.random.default_rng(2)
    st, de = hits(rng), hits(rng, mev_scale=40.0)          # the same response function, hotter detsim hits
    s = hh.split(st, de, mev_edges=np.array([0.0, np.inf]), dist_edges=np.array([0.0, np.inf]))
    assert abs(s["distribution"]) < 1e-14                  # one bin: no distribution term, everything is response
    s = hh.split(st, de)
    assert s["ratio"] < 1.0 and s["distribution"] < 0.0
    assert abs(s["response"]) < 0.25 * abs(s["distribution"])   # fine bins leave little within-bin mixing
    assert abs(s["closure"]) < 1e-12


def test_a_bin_only_one_arm_fills_is_reported_and_the_split_closes():
    rng = np.random.default_rng(3)
    st = hits(rng, mev_scale=5.0)
    st = st[st[:, hh.MEV] < 150.0]
    de = np.r_[st, [[0, 4000.0, 250.0, 100.0, 4095.0]]]    # one detsim hit in a hit-energy bin stock never fills
    s = hh.split(st, de)
    assert s["detsim_share_without_stock"] == pytest.approx(250.0 / de[:, hh.MEV].sum(), rel=1e-12)
    assert s["stock_share_without_detsim"] == 0.0
    R_d = de[:, hh.PE].sum() / de[:, hh.MEV].sum()
    R_s = st[:, hh.PE].sum() / st[:, hh.MEV].sum()
    assert s["ratio"] == pytest.approx(R_d / R_s, rel=1e-12) and abs(s["closure"]) < 1e-12


def test_tables_and_top_adc():
    h = hits(np.random.default_rng(4))
    t = hh.by_hit_energy(h, 40)
    assert sum(b["mev_share"] for b in t) == pytest.approx(1.0, rel=1e-12)
    assert sum(b["hits_per_event"] for b in t) == pytest.approx(len(h) / 40, rel=1e-12)
    top = hh.top_adc(h, 40)
    m = h[:, hh.ADC] >= hh.ADC_TOP
    assert m.any() and top["hits_per_event"] == pytest.approx(m.sum() / 40)
    assert top["lowest_visible_mev"] <= top["visible_mev_quantiles"]["q25"] <= top["visible_mev_quantiles"]["q90"]
    assert hh.top_adc(h[~m], 40) == {"hits_per_event": 0.0}


def test_summarise_splits_by_true_energy():
    rng = np.random.default_rng(5)
    st, de = hits(rng), hits(rng, mev_scale=20.0)
    es = np.c_[np.ones(40), np.r_[np.full(20, 300.0), np.full(10, 3000.0), np.full(10, 9500.0)]]
    s = hh.summarise(st, es, de, es)
    assert set(s["split"]) == {"all", "0-500MeV", "2000-5000MeV", "8000-infMeV"}
    assert s["split"]["0-500MeV"]["events"] == 20 and s["split"]["8000-infMeV"]["events"] == 10
    with pytest.raises(ValueError, match="outside the true-energy bins"):
        hh.summarise(st, np.c_[np.ones(40), np.full(40, -1.0)], de, es)
    json_ok = __import__("json").dumps(s)
    assert "NaN" not in json_ok
