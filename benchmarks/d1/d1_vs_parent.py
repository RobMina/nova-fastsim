"""Compare a candidate D1 run with its parent, level by level, with ``hepsimbench.compare`` (the regression rule).

    python benchmarks/d1/d1_vs_parent.py PARENT_RUN CANDIDATE_RUN [--levels e_l1 e_l2 l1 l2] [--out CMP.json]
        [--fail-on-regression]

Every level directory (``e_l1``, ``e_l2``, ``l1``, ``l2``) that holds a ``scores.json`` in either run is compared:
per workflow, dtype and histogram the D1 flag rule (chi2/ndf > 2 and p < 1e-3) is applied to both runs' stored
statistics and each histogram is labelled ``regression`` (unflagged in the parent, flagged in the candidate),
``recovered``, ``flagged`` or ``ok``. A level or arm the parent scored and the candidate did not is *lost* and counts
against the candidate like a regression; one only the candidate scored is *gained*. Both runs must be scored against
the same stock reference (the D1 test chunks); a histogram the parent scored and the candidate did not is lost too.
With ``--fail-on-regression`` the exit code is 1 when anything regressed or was lost; a missing run directory, no
level scored in both runs, or unreadable input exits 2. Results are collaboration data: write CMP.json to a private area.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hepsimbench import compare as C

LEVELS = ("e_l1", "e_l2", "l1", "l2")


def compare_runs(parent: Path, candidate: Path, levels=LEVELS, chi2ndf: float = C.CHI2NDF, p: float = C.P_MAX) -> dict:
    """Per level: hepsimbench.compare.compare of the two scores.json, or the level's status when one side lacks it.
    Returns {"rule", "levels", "regressions", "recovered", "lost", "gained"}; list entries carry their level."""
    for run in (parent, candidate):
        if not Path(run).is_dir():
            raise ValueError(f"{run}: no such run directory")
    out = {"rule": {"chi2ndf": chi2ndf, "p": p}, "levels": {}, "regressions": [], "recovered": [], "lost": [],
           "gained": []}
    for lv in levels:
        fp, fc = Path(parent) / lv / "scores.json", Path(candidate) / lv / "scores.json"
        if not fp.exists() and not fc.exists():
            continue
        if not fc.exists() or not fp.exists():
            lost = not fc.exists()
            out["levels"][lv] = {"status": "only_in_parent" if lost else "only_in_candidate"}
            out["lost" if lost else "gained"].append({"level": lv, "workflow": None, "dtype": None,
                                                      "reason": "no scores.json"})
            continue
        r = C.compare(fp, fc, chi2ndf=chi2ndf, p=p)
        out["levels"][lv] = r
        for key, src in (("regressions", "regressions"), ("recovered", "recovered"), ("lost", "lost_arms"),
                         ("gained", "gained_arms")):
            out[key] += [{"level": lv, **x} for x in r[src]]
        for w, by in r["arms"].items():                 # a histogram the parent scored and the candidate did not
            for dt, arm in by.items():
                out["lost"] += [{"level": lv, "workflow": w, "dtype": dt, "hist": h["hist"],
                                 "reason": "histogram not scored"}
                                for h in arm.get("hists", []) if h["label"] == "only_in_parent"]
    if not any("arms" in v for v in out["levels"].values()):
        raise ValueError("no level is scored in both runs: nothing to compare (wrong run directory?)")
    return out


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.3g}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("parent", type=Path, help="the parent's run directory")
    ap.add_argument("candidate", type=Path, help="the candidate's run directory")
    ap.add_argument("--levels", nargs="+", default=list(LEVELS), choices=LEVELS)
    ap.add_argument("--out", type=Path, help="write the comparison JSON here")
    ap.add_argument("--fail-on-regression", action="store_true",
                    help="exit 1 when a histogram regressed or a level or arm the parent scored is missing")
    a = ap.parse_args(argv)
    try:
        r = compare_runs(a.parent, a.candidate, a.levels)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.out:
        a.out.write_text(json.dumps(r, indent=1, allow_nan=False))
    for lv, res in r["levels"].items():
        if "arms" not in res:
            print(f"{lv}: {res['status']}")
            continue
        for w, by in res["arms"].items():
            for dt, arm in by.items():
                if arm["status"] != "compared":
                    print(f"{lv} {w}/{dt}: {arm['status']}")
                    continue
                c = {k: v for k, v in arm["counts"].items() if v}
                print(f"{lv} {w}/{dt}: flagged {arm['parent']['n_flagged']} -> {arm['candidate']['n_flagged']}  {c}")
                for h in arm["hists"]:
                    if h["label"] in ("regression", "recovered"):
                        print(f"  {h['label']:>10}  {h['hist']}  chi2/ndf {_fmt(h['parent']['chi2ndf'])} -> "
                              f"{_fmt(h['candidate']['chi2ndf'])}")
    return 1 if a.fail_on_regression and (r["regressions"] or r["lost"]) else 0


if __name__ == "__main__":
    sys.exit(main())
