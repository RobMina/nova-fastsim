"""d1_rescore: histograms rebuilt from per-event arrays, clustered and paired errors, jackknife over event groups."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hepsimbench.paired")
D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
sys.path.insert(0, str(D1))
R = pytest.importorskip("d1_rescore")
D = pytest.importorskip("d1_compare")
L2 = pytest.importorskip("d1_l2")
from hepsimbench import paired as P  # noqa: E402
from hepsimbench import score as S  # noqa: E402


def l1_run(tmp_path, rng, shift=0.0, n=400):
    """A synthetic level-1 run in the d1_compare layout: per-event arrays, hists.json and scores.json."""
    base = tmp_path / "e_l1"
    frac_s = rng.uniform(0.2, 0.8, n)
    prof_s = rng.gamma(2.0, 1.0, (n, 12))
    arms = {"stock": (frac_s, prof_s),
            "float64": (np.clip(frac_s + shift + rng.normal(0, 0.01, n), 0, 1), prof_s + rng.normal(0, 0.05, (n, 12)))}
    hists = {}
    for arm, (fr, pr) in arms.items():
        d = base / ("reference" if arm == "stock" else "submission") / "D1-L1" / arm
        d.mkdir(parents=True)
        h = {"escint_frac": D.counts(fr, 0.0, 1.0, 20), "long_profile": D.profile(pr, 12)}
        (d / "hists.json").write_text(json.dumps({"hists": h}))
        np.savez(d / "per_event.npz", escint_frac=fr, long_profile=pr)
        hists[arm] = h
    rows = [{"hist": k, **S.statistic(hists["stock"][k], hists["float64"][k], "same_events", name=k)}
            for k in hists["stock"]]
    (base / "scores.json").write_text(json.dumps({"workflows": {"D1-L1": {"float64": {"hists": rows}}}}))
    return tmp_path


def test_rebuilt_level_matches_the_stored_scores_and_pairing_tightens(tmp_path):
    run = l1_run(tmp_path, np.random.default_rng(1), shift=0.002)
    out = R.rescore_level(run, "e_l1", json.loads((run / "e_l1" / "scores.json").read_text()))["float64"]
    stored = {r["hist"]: r for r in json.loads((run / "e_l1" / "scores.json").read_text())
              ["workflows"]["D1-L1"]["float64"]["hists"]}
    for k, r in out.items():
        assert r["original"]["chi2"] == pytest.approx(stored[k]["chi2"], rel=1e-12)
    # one entry per event: the clustered variance is the Poisson one
    assert out["escint_frac"]["clustered"]["chi2"] == pytest.approx(out["escint_frac"]["original"]["chi2"], rel=1e-12)
    # the detsim profile is the stock one plus small per-event noise: paired errors see the 0.05 noise, not the spread
    assert out["long_profile"]["paired"]["chi2"] > out["long_profile"]["original"]["chi2"]
    assert out["long_profile"]["original"]["chi2ndf"] < 1.0


def test_rebuild_refuses_a_stored_histogram_it_cannot_reproduce(tmp_path):
    run = l1_run(tmp_path, np.random.default_rng(2))
    p = run / "e_l1" / "submission" / "D1-L1" / "float64" / "hists.json"
    h = json.loads(p.read_text())
    h["hists"]["escint_frac"]["counts"][0] += 1
    p.write_text(json.dumps(h))
    with pytest.raises(SystemExit, match="rebuilt detsim counts"):
        R.rescore_level(run, "e_l1", json.loads((run / "e_l1" / "scores.json").read_text()))


def test_clustered_hits_widen_the_errors_and_pairing_cancels_shared_clusters():
    rng = np.random.default_rng(3)
    edges = np.geomspace(5.0, 5000.0, 31)
    n = 300
    mult = rng.integers(1, 30, n)                            # hits per event: strongly clustered
    ev = np.repeat(np.arange(n), mult)
    x_s = np.exp(rng.normal(4.0, 1.0, ev.size))
    x_d = x_s * np.exp(rng.normal(0.0, 0.02, ev.size))       # the same hits, slightly smeared
    hs = {"edges": edges.tolist(), "counts": P.clustered_hist(np.clip(x_s, 5, 4999), ev, edges)[0].tolist()}
    hd = {"edges": edges.tolist(), "counts": P.clustered_hist(np.clip(x_d, 5, 4999), ev, edges)[0].tolist()}
    r = R.score_counts("hit_pe", hs, hd, x_s, ev, x_d, ev, n)
    assert r["clustered"]["chi2"] < r["original"]["chi2"]     # sum n^2 > sum n
    assert r["paired"]["chi2ndf"] > r["clustered"]["chi2ndf"]  # shared events cancel in the difference


def test_ratio_linearisation_matches_d1_l2s_delta_method():
    rng = np.random.default_rng(4)
    n = 200
    ev = np.repeat(np.arange(n), 5)
    hits = np.c_[ev, rng.gamma(3.0, 10.0, ev.size), rng.gamma(2.0, 1.0, ev.size), rng.uniform(0, 400, ev.size)]
    per = {"hits": hits, "events": np.zeros((n, 5))}
    A, B = R.ratio_parts(per, L2.TEST_BINS)
    Rv, z = R.ratio_and_z(A, B)
    R2, err, _ = L2.ratio_profile(hits, L2.TEST_BINS, n)
    np.testing.assert_allclose(Rv, R2, rtol=1e-12)
    np.testing.assert_allclose(np.sqrt(P.batch_var(z) * (n - 1) / n), err, rtol=1e-9)


def test_subset_renumbers_events_and_keeps_their_hits():
    hits = np.c_[[0, 0, 1, 2, 2, 2], np.arange(6.0)]
    evs = np.arange(3.0)[:, None] * 10
    h, e = R.subset(hits, evs, np.array([True, False, True]))
    assert e[:, 0].tolist() == [0.0, 20.0]
    assert h[:, 0].tolist() == [0, 0, 1, 1, 1] and h[:, 1].tolist() == [0, 1, 3, 4, 5]


def test_jackknife_of_a_mean_is_its_standard_error():
    rng = np.random.default_rng(5)
    n = 1000
    v = rng.normal(1.0, 2.0, n)
    arms = {"x": (np.c_[np.arange(n), v], np.c_[v])}
    out = R.jackknife_terms(lambda x: {"mean": float(x[1][:, 0].mean())}, arms, n, 50)
    assert out["mean"]["value"] == pytest.approx(v.mean())
    assert out["mean"]["se"] == pytest.approx(v.std(ddof=1) / np.sqrt(n), rel=0.25)


def test_rebuild_refuses_a_histogram_missing_from_the_stored_scores(tmp_path):
    run = l1_run(tmp_path, np.random.default_rng(6))
    p = run / "e_l1" / "scores.json"
    s = json.loads(p.read_text())
    rows = s["workflows"]["D1-L1"]["float64"]["hists"]
    s["workflows"]["D1-L1"]["float64"]["hists"] = [r for r in rows if r["hist"] != "long_profile"]
    p.write_text(json.dumps(s))
    with pytest.raises(SystemExit, match="not in the stored scores"):
        R.rescore_level(run, "e_l1", s)


def test_rebuild_refuses_a_dtype_with_histograms_but_no_per_event_arrays(tmp_path):
    run = l1_run(tmp_path, np.random.default_rng(7))
    (run / "e_l1" / "submission" / "D1-L1" / "float64" / "per_event.npz").unlink()
    with pytest.raises(SystemExit, match="without per_event.npz"):
        R.rescore_level(run, "e_l1", json.loads((run / "e_l1" / "scores.json").read_text()))


def test_paired_ratio_keeps_a_distance_bin_one_arm_leaves_empty():
    rng = np.random.default_rng(8)
    n = 200
    ev = np.repeat(np.arange(n), 8)
    dist = rng.uniform(0.0, 399.0, ev.size)
    hits_s = np.c_[ev, rng.gamma(3.0, 10.0, ev.size), rng.gamma(2.0, 1.0, ev.size), dist]
    hits_d = hits_s[dist < 380.0].copy()                     # detsim leaves the last distance bin empty
    hits_d[:, 1] *= np.exp(rng.normal(0.0, 0.05, len(hits_d)))  # and smears the PE, so no bin has zero variance
    per_s, per_d = {"hits": hits_s, "events": np.zeros((n, 5))}, {"hits": hits_d, "events": np.zeros((n, 5))}

    def stored(h):
        Rv, err, _ = L2.ratio_profile(h, L2.TEST_BINS, n)
        return {"edges": L2.TEST_BINS.tolist(), "values": Rv.tolist(), "errors": err.tolist()}

    r = R.score_ratio("pe_per_mev_vs_dist", stored(hits_s), stored(hits_d), per_s, per_d)
    assert r["paired"]["ndf"] == len(L2.TEST_BINS) - 1      # the empty detsim bin is scored, not dropped
    assert r["paired"]["flag"]


def test_jackknife_refuses_too_few_or_too_many_groups():
    arms = {"x": (np.c_[np.arange(10), np.ones(10)], np.ones((10, 1)))}
    for groups in (1, 11):
        with pytest.raises(SystemExit, match="jackknife groups"):
            R.jackknife_terms(lambda x: {"m": 1.0}, arms, 10, groups)
