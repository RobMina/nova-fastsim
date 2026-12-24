"""The hot-hit diagnostic on hepsimbench.split: column mapping, true-energy strata and errors (synthetic hits)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hepsimbench.split")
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


def events(true_mev):
    return np.c_[np.ones(len(true_mev)), np.asarray(true_mev, float)]


def test_columns_map_to_energy_light_and_the_binning_variables():
    h = hits(np.random.default_rng(0))
    d = hh.hits(h)
    np.testing.assert_array_equal(d["energy"], h[:, hh.MEV])
    np.testing.assert_array_equal(d["light"], h[:, hh.PE])
    np.testing.assert_array_equal(d["distance"], h[:, hh.DIST])
    np.testing.assert_array_equal(d["adc"], h[:, hh.ADC])
    assert d["event"].dtype.kind == "i" and d["event"].tolist() == h[:, hh.EV].astype(int).tolist()


def test_same_hits_split_to_zero_and_a_uniform_scale_is_all_response():
    h = hits(np.random.default_rng(1))
    es = events(np.full(40, 300.0))
    s = hh.summarise(h, es, h, es)["split"]["all"]
    assert s["ratio"] == pytest.approx(1.0, abs=1e-14) and abs(s["distribution"]) < 1e-14 and abs(s["response"]) < 1e-14
    d = h.copy()
    d[:, hh.PE] *= 0.9
    s = hh.summarise(h, es, d, es)["split"]["all"]
    assert s["response"] == pytest.approx(-0.1, rel=1e-12) and abs(s["distribution"]) < 1e-14
    assert abs(s["closure"]) < 1e-14
    R_s = h[:, hh.PE].sum() / h[:, hh.MEV].sum()
    assert s["R_ref"] == pytest.approx(R_s, rel=1e-12) and s["R_cand"] == pytest.approx(0.9 * R_s, rel=1e-12)


def test_strata_follow_the_true_energy_and_carry_jackknife_errors():
    rng = np.random.default_rng(5)
    st, de = hits(rng), hits(rng, mev_scale=20.0)
    es = events(np.r_[np.full(20, 300.0), np.full(10, 3000.0), np.full(10, 9500.0)])
    s = hh.summarise(st, es, de, es)
    assert set(s["split"]) == {"all", "0-500", "2000-5000", "8000-inf"}
    assert s["split"]["0-500"]["events"] == 20 and s["split"]["8000-inf"]["events"] == 10
    a = s["split"]["all"]
    assert all(a[f"{k}_se"] is not None and a[f"{k}_se"] > 0 for k in ("ratio", "distribution", "response"))
    json.dumps(s, allow_nan=False)
    assert "ratio_se" not in hh.summarise(st, es, de, es, errors=False)["split"]["all"]
    with pytest.raises(ValueError, match="outside the strata edges"):
        hh.summarise(st, events(np.full(40, -1.0)), de, es)
    with pytest.raises(ValueError, match="different event counts"):
        hh.summarise(st, es, de, es[:-1])


def test_per_hit_energy_table_and_top_adc_tail():
    h = hits(np.random.default_rng(4))
    es = events(np.full(40, 300.0))
    s = hh.summarise(h, es, h, es)
    t = s["by_bin"]["ref"]
    assert s["by_bin"]["variable"] == "energy" and len(t) == len(hh.MEV_EDGES) - 1
    assert sum(b["energy_share"] or 0.0 for b in t) == pytest.approx(1.0, rel=1e-12)
    assert sum(b["hits_per_event"] for b in t) == pytest.approx(len(h) / 40, rel=1e-12)
    top = s["tail"]["ref"]
    m = h[:, hh.ADC] >= hh.ADC_TOP
    assert m.any() and top["hits_per_event"] == pytest.approx(m.sum() / 40)
    assert top["lowest_energy"] <= top["energy_quantiles"]["q25"] <= top["energy_quantiles"]["q90"]


def test_the_rescore_jackknife_runs_on_the_new_split():
    R = pytest.importorskip("d1_rescore")
    rng = np.random.default_rng(6)
    st, de = hits(rng), hits(rng, mev_scale=20.0)
    es = events(np.r_[np.full(30, 300.0), np.full(10, 9500.0)])
    out = R.jackknife_terms(R.hot_hits_fn, {"stock": (st, es), "detsim": (de, es)}, 40, 10)
    for k in ("all/ratio", "all/distribution", "all/response", "8000-inf/ratio"):
        assert k in out and out[k]["se"] > 0
    full = hh.summarise(st, es, de, es, errors=False)["split"]
    assert out["all/ratio"]["value"] == pytest.approx(full["all"]["ratio"], rel=1e-12)
    # the delete-one-group jackknife and hep-simbench's delete-one-event errors agree roughly
    se_event = hh.summarise(st, es, de, es)["split"]["all"]["ratio_se"]
    assert 0.3 < out["all/ratio"]["se"] / se_event < 3.0
