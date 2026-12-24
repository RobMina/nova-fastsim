"""Study MU2s Stage A: the objective at fit endpoints with paired event-jackknife errors (synthetic records)."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
sys.path.insert(0, str(D1))
import d1_objective_jackknife as J  # noqa: E402

PARTS = {"a": [0, 3], "hot_shares": [3, None]}
N_OBS, G, PER = 6, 10, 7


def record(name, det_shift, crit_sha, rng_seed=0, stock=None, groups=G, layout=None):
    layout = PARTS if layout is None else layout
    rng = np.random.default_rng(rng_seed)
    n = [PER] * groups
    S = stock if stock is not None else np.random.default_rng(99).normal(1.0, 0.1, size=(groups, N_OBS)) * PER
    D = S + PER * np.asarray(det_shift) + rng.normal(0, 0.02, size=(groups, N_OBS)) * PER
    se = np.full(N_OBS, 0.05)
    use = np.ones(N_OBS, bool)
    f, t = D.sum(0) / (PER * groups), S.sum(0) / (PER * groups)
    r = (f - t) / se
    parts = {k: slice(v[0], v[1]) for k, v in layout.items()}
    return {"criteria_sha256": crit_sha, "evaluated": name, "events": PER * groups, "seed": 3, "chunks": [0, 1],
            "pulls": {"parts": layout}, "se": se.tolist(), "use": use.tolist(),
            "chi2_parts": {k: {"chi2": float(np.sum(r[sl] ** 2)), "bins": 3} for k, sl in parts.items()},
            "groups": {"n": n, "stock": S.tolist(), "detsim": D.tolist()}}


@pytest.fixture
def crit(tmp_path):
    p = tmp_path / "crit.json"
    p.write_text(json.dumps({"stage_a": {"term": "hot_shares", "k_se": 2.0}}))
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def write(tmp_path, recs):
    out = []
    for r in recs:
        p = tmp_path / f"{r['evaluated']}.json"
        p.write_text(json.dumps(r))
        out.append(p)
    return out


def test_term_that_reverses_the_order_matters(tmp_path, crit):
    cp, sha = crit
    ref = record("ref", [0.10, 0.10, 0.10, 0.30, 0.30, 0.30], sha, 1)
    x = record("x", [0.12, 0.12, 0.12, 0.05, 0.05, 0.05], sha, 2)      # other parts worse, hot shares much better
    paths = write(tmp_path, [ref, x])
    assert J.main([str(tmp_path / "out.json"), "--criteria", str(cp), *map(str, paths)]) == 0
    out = json.loads((tmp_path / "out.json").read_text())
    row = out["rows"][0]
    assert row["delta_other"] > 0 > row["delta_other"] + row["delta_term"] and row["delta_term_se"] > 0
    assert row["matters"] and out["term_can_matter"]


def test_small_term_does_not_matter(tmp_path, crit):
    cp, sha = crit
    ref = record("ref", [0.10, 0.10, 0.10, 0.10, 0.10, 0.10], sha, 1)
    x = record("x", [0.30, 0.30, 0.30, 0.09, 0.09, 0.09], sha, 2)
    paths = write(tmp_path, [ref, x])
    J.main([str(tmp_path / "out.json"), "--criteria", str(cp), *map(str, paths)])
    out = json.loads((tmp_path / "out.json").read_text())
    assert not out["rows"][0]["reverses_order"] and not out["term_can_matter"]


def test_jackknife_of_a_mean_is_its_standard_error():
    v = np.random.default_rng(4).normal(size=40)
    loo = [(v.sum() - x) / (len(v) - 1) for x in v]
    assert J.jk_se(loo) == pytest.approx(v.std(ddof=1) / np.sqrt(len(v)), rel=1e-12)


def test_mismatched_inputs_fail_closed(tmp_path, crit):
    cp, sha = crit
    ref = record("ref", [0.1] * N_OBS, sha, 1)
    bad = [record("other_crit", [0.1] * N_OBS, "0" * 64, 2),
           {**record("seed", [0.1] * N_OBS, sha, 2), "seed": 4},
           record("events", [0.1] * N_OBS, sha, 2, stock=np.ones((G, N_OBS)) * PER)]
    other_se = record("other_se", [0.1] * N_OBS, sha, 2)
    other_se["se"] = (np.asarray(other_se["se"]) * 1.1).tolist()
    stale = record("stale", [0.1] * N_OBS, sha, 2)
    stale["chi2_parts"]["a"]["chi2"] += 1.0
    no_groups = {k: v for k, v in record("nogroups", [0.1] * N_OBS, sha, 2).items() if k != "groups"}
    for r, msg in zip(bad + [other_se, stale, no_groups],
                      ["criteria", "seed", "stock sums", "uncertainties differ", "recorded", "jackknife group"]):
        paths = write(tmp_path, [ref, r])
        with pytest.raises(SystemExit, match=msg):
            J.main([str(tmp_path / "out.json"), "--criteria", str(cp), *map(str, paths)])


def test_overlapping_parts_count_each_bin_once(tmp_path, crit):
    """The cell spectrum's top bins are a part inside the spectrum part: the other parts are the total minus the term."""
    cp, sha = crit
    lay = {"a": [0, 3], "a_top": [1, 3], "hot_shares": [3, None]}
    ref = record("ref", [0.10, 0.10, 0.10, 0.30, 0.30, 0.30], sha, 1, layout=lay)
    x = record("x", [0.10, 0.16, 0.16, 0.05, 0.05, 0.05], sha, 2, layout=lay)
    paths = write(tmp_path, [ref, x])
    J.main([str(tmp_path / "out.json"), "--criteria", str(cp), *map(str, paths)])
    out = json.loads((tmp_path / "out.json").read_text())
    row, c = out["rows"][0], out["chi2_parts"]
    total = {k: v["_total"] for k, v in c.items()}
    assert row["delta_other"] == pytest.approx(total["x"] - total["ref"] - row["delta_term"], rel=1e-12)
    assert row["delta_other"] == pytest.approx(row["delta_parts"]["a"], rel=1e-12)      # not a + a_top
    assert row["delta_parts"]["a_top"] > 0
