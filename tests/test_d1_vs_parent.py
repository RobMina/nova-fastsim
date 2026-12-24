"""d1_vs_parent: level-by-level parent / candidate comparison on hepsimbench.compare (synthetic scores)."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("hepsimbench.compare")
D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
sys.path.insert(0, str(D1))
V = pytest.importorskip("d1_vs_parent")


def row(hist, chi2ndf, p):
    return {"hist": hist, "chi2": chi2ndf * 10, "ndf": 10, "chi2ndf": chi2ndf, "p": p, "kind": "same_events"}


def write(run, level, wf, rows_by_dtype):
    d = run / level
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores.json").write_text(json.dumps(
        {"workflows": {wf: {dt: {"hists": rows} for dt, rows in rows_by_dtype.items()}}}))


def test_a_newly_flagged_histogram_is_a_regression_and_fails(tmp_path):
    par, cand = tmp_path / "parent", tmp_path / "cand"
    write(par, "e_l1", "D1-L1", {"float64": [row("a", 1.0, 0.5), row("b", 5.0, 1e-9)]})
    write(cand, "e_l1", "D1-L1", {"float64": [row("a", 3.0, 1e-6), row("b", 1.5, 0.1)]})
    r = V.compare_runs(par, cand)
    assert [(x["level"], x["hist"]) for x in r["regressions"]] == [("e_l1", "a")]
    assert [(x["level"], x["hist"]) for x in r["recovered"]] == [("e_l1", "b")]
    assert V.main([str(par), str(cand), "--fail-on-regression"]) == 1
    assert V.main([str(par), str(cand)]) == 0


def test_a_level_lost_fails_and_a_level_gained_does_not(tmp_path):
    par, cand = tmp_path / "parent", tmp_path / "cand"
    rows = {"float32": [row("a", 1.0, 0.5)], "float64": [row("a", 1.0, 0.5)]}
    write(par, "e_l1", "D1-L1", rows)
    write(cand, "e_l1", "D1-L1", rows)
    write(cand, "l1", "D1-MU-L1", rows)                     # only the candidate scored the muons
    r = V.compare_runs(par, cand)
    assert r["gained"] == [{"level": "l1", "workflow": None, "dtype": None, "reason": "no scores.json"}]
    assert not r["regressions"] and not r["lost"]
    assert V.main([str(par), str(cand), "--fail-on-regression"]) == 0
    assert [x["level"] for x in V.compare_runs(cand, par)["lost"]] == ["l1"]
    assert V.main([str(cand), str(par), "--fail-on-regression"]) == 1


def test_a_lost_dtype_inside_a_level_fails(tmp_path):
    par, cand = tmp_path / "parent", tmp_path / "cand"
    write(par, "e_l2", "D1-L2", {"float32": [row("a", 1.0, 0.5)], "float64": [row("a", 1.0, 0.5)]})
    write(cand, "e_l2", "D1-L2", {"float64": [row("a", 1.0, 0.5)]})
    r = V.compare_runs(par, cand)
    assert [(x["level"], x["dtype"]) for x in r["lost"]] == [("e_l2", "float32")]
    assert V.main([str(par), str(cand), "--fail-on-regression"]) == 1


def test_no_scores_anywhere_or_a_bad_file_exits_2(tmp_path, capsys):
    par, cand = tmp_path / "parent", tmp_path / "cand"
    par.mkdir(), cand.mkdir()
    assert V.main([str(par), str(cand)]) == 2
    (par / "e_l1").mkdir()
    (par / "e_l1" / "scores.json").write_text("{}")
    write(cand, "e_l1", "D1-L1", {"float64": [row("a", 1.0, 0.5)]})
    assert V.main([str(par), str(cand)]) == 2
    assert "error" in capsys.readouterr().err


def test_a_mistyped_parent_or_nothing_in_common_exits_2(tmp_path):
    cand = tmp_path / "cand"
    write(cand, "e_l1", "D1-L1", {"float64": [row("a", 1.0, 0.5)]})
    assert V.main([str(tmp_path / "typo"), str(cand), "--fail-on-regression"]) == 2
    par = tmp_path / "parent"
    write(par, "l1", "D1-MU-L1", {"float64": [row("a", 1.0, 0.5)]})   # no level scored in both runs
    assert V.main([str(par), str(cand), "--fail-on-regression"]) == 2


def test_a_histogram_dropped_inside_an_arm_is_lost(tmp_path):
    par, cand = tmp_path / "parent", tmp_path / "cand"
    write(par, "e_l1", "D1-L1", {"float64": [row("a", 1.0, 0.5), row("b", 1.0, 0.5)]})
    write(cand, "e_l1", "D1-L1", {"float64": [row("a", 1.0, 0.5)]})
    r = V.compare_runs(par, cand)
    assert [(x["level"], x["dtype"], x["hist"]) for x in r["lost"]] == [("e_l1", "float64", "b")]
    assert V.main([str(par), str(cand), "--fail-on-regression"]) == 1
