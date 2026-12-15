"""Post-hoc diagnostic: moments of saved D1 count histograms, stock against detsim, across runs.

    python benchmarks/d1/d1_hist_moments.py OUT.json --runs LABEL=RUN_DIR ... --levels e_l1 e_l2 [--hists NAME ...]

Reads ``RUN_DIR/LEVEL/reference/<workflow>/stock/hists.json`` and ``RUN_DIR/LEVEL/submission/<workflow>/<float>/hists.json``
(written by d1_compare.py and d1_l2.py) and reports, for every count histogram (``edges`` and ``counts``), the binned
mean, standard deviation, 10/50/90 % quantiles and the fractions in the first and last bin (the fills clip into the
range, so those bins hold the under- and overflow). Profiles (``values``) are skipped. No simulation is run. The
numbers compare with the collaboration simulation: write OUT.json to a private area.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def moments(h: dict) -> dict:
    e, c = np.asarray(h["edges"], float), np.asarray(h["counts"], float)
    n = c.sum()
    if n <= 0:
        return {"n": 0}
    x = 0.5 * (e[1:] + e[:-1])
    m = float((c * x).sum() / n)
    cdf = np.cumsum(c) / n
    q = {f"q{int(100 * p)}": float(np.interp(p, np.r_[0.0, cdf], e)) for p in (0.1, 0.5, 0.9)}
    return {"n": int(n), "mean": m, "sd": float(np.sqrt((c * (x - m) ** 2).sum() / n)), **q,
            "first_bin": float(c[0] / n), "last_bin": float(c[-1] / n)}


def level(run: Path, lev: str, names) -> dict:
    ref = next((run / lev / "reference").iterdir())
    wf = ref.name
    arms = {"stock": ref / "stock" / "hists.json"}
    arms.update({fl: run / lev / "submission" / wf / fl / "hists.json" for fl in ("float64", "float32")})
    out = {}
    for arm, p in arms.items():
        hs = json.loads(p.read_text())["hists"]
        for k, h in hs.items():
            if "counts" in h and (not names or k in names):
                out.setdefault(k, {})[arm] = moments(h)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--runs", nargs="+", required=True, help="LABEL=RUN_DIR")
    ap.add_argument("--levels", nargs="+", default=["e_l1", "e_l2"])
    ap.add_argument("--hists", nargs="*", default=[])
    a = ap.parse_args(argv)
    res = {"post_hoc": True, "runs": {}}
    for spec in a.runs:
        lab, d = spec.split("=", 1)
        res["runs"][lab] = {lev: level(Path(d), lev, a.hists) for lev in a.levels if (Path(d) / lev).is_dir()}
    a.out.write_text(json.dumps(res, indent=1))
    for lab, levs in res["runs"].items():
        for lev, hs in levs.items():
            for k, arms in hs.items():
                for arm, m in arms.items():
                    if m.get("n"):
                        print(f"{lab:12s} {lev:5s} {k:14s} {arm:8s} n {m['n']:6d} mean {m['mean']:.5g} sd {m['sd']:.4g} "
                              f"q10 {m['q10']:.4g} q50 {m['q50']:.4g} q90 {m['q90']:.4g} "
                              f"first {m['first_bin']:.3f} last {m['last_bin']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
