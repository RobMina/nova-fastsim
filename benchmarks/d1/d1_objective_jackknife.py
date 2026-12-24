"""Study MU2s Stage A: a declared fit objective at several fit endpoints, per part and in total, with paired
event-jackknife errors of each endpoint's difference from the reference, and the declared Stage A decision.

    python benchmarks/d1/d1_objective_jackknife.py OUT.json --criteria CRITERIA.json REF.json OTHER.json ...

Each input is a ``d1_fit_stochastic.py --evaluate`` record of CRITERIA's objective (same criteria sha256, train
events, seed and chunks) with ``jackknife_groups`` sums; REF is the reference endpoint. The uncertainties are the
records' own (the objective's, at its start: they must be the same in every record). A group's events are deleted
from the stock and the detsim means together, so the errors of the differences are paired (groups of unequal size are
treated as equal, a small bias when only the last one is short). CRITERIA's ``stage_a``: ``term`` (a part name) and
``k_se``. "The other parts" are the whole objective (every used bin once; some parts overlap, as the cell spectrum's
top bins do) minus the term. Decision: the term can matter if, for some endpoint, adding it reverses the sign of the
other parts' difference from the reference and its own difference exceeds ``k_se`` jackknife errors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _slices(rec):
    return {k: slice(v[0], v[1]) for k, v in rec["pulls"]["parts"].items()}


TOTAL = "_total"


def chi2_parts(det_sum, stock_sum, n, se, use, parts):
    """The chi2 of each part and, under ``TOTAL``, of the whole objective (every used bin once)."""
    r = np.where(use, (det_sum / n - stock_sum / n) / np.where(use, se, 1.0), 0.0)
    return {**{k: float(np.sum(r[sl] ** 2)) for k, sl in parts.items()}, TOTAL: float(np.sum(r ** 2))}


def load(paths, crit_sha):
    recs = []
    for p in paths:
        r = json.loads(Path(p).read_text())
        if r.get("criteria_sha256") != crit_sha:
            raise SystemExit(f"{p}: evaluated under another criteria file")
        if "groups" not in r:
            raise SystemExit(f"{p}: no jackknife group sums (jackknife_groups)")
        recs.append(r)
    ref = recs[0]
    for p, r in zip(paths, recs):
        for k in ("events", "seed", "chunks"):
            if r[k] != ref[k]:
                raise SystemExit(f"{p}: {k} {r[k]} differs from the reference's {ref[k]}")
        if r["groups"]["n"] != ref["groups"]["n"] or r["pulls"]["parts"] != ref["pulls"]["parts"]:
            raise SystemExit(f"{p}: jackknife groups or objective layout differ from the reference's")
        if not np.allclose(r["groups"]["stock"], ref["groups"]["stock"], rtol=1e-12, atol=0):
            raise SystemExit(f"{p}: stock sums differ from the reference's (not the same events)")
        if r["use"] != ref["use"] or not np.allclose(r["se"], ref["se"], rtol=1e-12, atol=0):
            raise SystemExit(f"{p}: uncertainties differ from the reference's (not the objective's own)")
    return recs


def analyse(recs):
    """Per endpoint: the chi2 parts (checked against the record) and their leave-one-group-out values."""
    parts = _slices(recs[0])
    n = np.asarray(recs[0]["groups"]["n"], float)
    S = np.asarray(recs[0]["groups"]["stock"], float)
    out = []
    for r in recs:
        D = np.asarray(r["groups"]["detsim"], float)
        se, use = np.asarray(r["se"], float), np.asarray(r["use"], bool)
        full = chi2_parts(D.sum(0), S.sum(0), n.sum(), se, use, parts)
        for k, v in full.items():
            if k == TOTAL:
                continue
            if not np.isclose(v, r["chi2_parts"][k]["chi2"], rtol=1e-8, atol=1e-8):
                raise SystemExit(f"{r['evaluated']}: {k} chi2 {v} from the groups, {r['chi2_parts'][k]['chi2']} recorded")
        loo = [chi2_parts(D.sum(0) - D[g], S.sum(0) - S[g], n.sum() - n[g], se, use, parts) for g in range(len(n))]
        out.append({"full": full, "loo": loo})
    return out


def jk_se(values):
    v = np.asarray(values, float)
    g = len(v)
    return float(np.sqrt((g - 1) / g * np.sum((v - v.mean()) ** 2)))


def decide(recs, res, term, k_se):
    ref = res[0]
    rows = []
    for r, x in zip(recs[1:], res[1:]):
        def d_of(full_or_loo):
            return {k: full_or_loo[0][k] - full_or_loo[1][k] for k in full_or_loo[0]}
        d = d_of((x["full"], ref["full"]))
        d_loo = [d_of((a, b)) for a, b in zip(x["loo"], ref["loo"])]
        d_old = d[TOTAL] - d[term]                                   # every used bin once
        d_term = d[term]
        se_term = jk_se([dl[term] for dl in d_loo])
        se_old = jk_se([dl[TOTAL] - dl[term] for dl in d_loo])
        reverses = d_old != 0 and np.sign(d_old + d_term) != np.sign(d_old)
        rows.append({"endpoint": r["evaluated"], "delta_parts": d,
                     "delta_parts_se": {k: jk_se([dl[k] for dl in d_loo]) for k in d},
                     "delta_other": d_old, "delta_other_se": se_old, "delta_term": d_term, "delta_term_se": se_term,
                     "reverses_order": bool(reverses), "term_significant": bool(abs(d_term) > k_se * se_term),
                     "matters": bool(reverses and abs(d_term) > k_se * se_term)})
    return {"rows": rows, "term_can_matter": any(r["matters"] for r in rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--criteria", type=Path, required=True)
    ap.add_argument("evaluations", type=Path, nargs="+", help="the reference endpoint's record first")
    a = ap.parse_args(argv)
    if len(a.evaluations) < 2:
        raise SystemExit("need the reference and at least one other endpoint")
    raw = a.criteria.read_bytes()
    crit = json.loads(raw)
    st = crit.get("stage_a")
    if st is None:
        raise SystemExit(f"{a.criteria}: no stage_a declaration")
    recs = load(a.evaluations, hashlib.sha256(raw).hexdigest())
    if st["term"] not in recs[0]["pulls"]["parts"]:
        raise SystemExit(f"term {st['term']!r} is not a part of the objective")
    res = analyse(recs)
    dec = decide(recs, res, st["term"], float(st["k_se"]))
    out = {"criteria": a.criteria.name, "criteria_sha256": hashlib.sha256(raw).hexdigest(),
           "reference": recs[0]["evaluated"], "groups": len(recs[0]["groups"]["n"]),
           "chi2_parts": {r["evaluated"]: x["full"] for r, x in zip(recs, res)}, **dec}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    for row in dec["rows"]:
        print(f"{row['endpoint']}: other parts {row['delta_other']:+.1f} +- {row['delta_other_se']:.1f}, "
              f"{st['term']} {row['delta_term']:+.1f} +- {row['delta_term_se']:.1f}, reverses {row['reverses_order']}, "
              f"matters {row['matters']}")
    print(f"term can matter: {dec['term_can_matter']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
