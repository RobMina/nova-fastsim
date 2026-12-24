"""Rescore D1 runs from their per-event arrays with clustered and paired errors (no simulation is rerun).

The D1 comparisons score per-hit histograms (``hit_pe``) with Poisson errors although one event fills a bin many
times, and compare stock and detsim as independent samples although both run on the same events. This script
rebuilds every histogram from the ``per_event.npz`` files a run left next to its ``hists.json`` (and checks that
the rebuilt counts and the original chi2 match what the run stored, failing closed otherwise), then scores each one
three ways with ``hepsimbench``:

- ``original``: the run's own statistic (Poisson same-events counts, or the values and errors it stored);
- ``clustered``: counts with the clustered variance sum_e n_eb^2 per arm (``hepsimbench.paired.clustered_hist``),
  arms still independent; for per-event histograms (one entry per event) it equals ``original``;
- ``paired``: stock and detsim on the same events, the variance of the per-bin difference taken from the per-event
  differences (``paired_sumsq`` for counts; the per-event difference of rows for profiles; the delta method on the
  per-event linearised ratios for ``pe_per_mev_vs_dist``).

A histogram is flagged when chi2/ndf > 2 and p < 1e-3 (the D1 rule). The hot-hit split (``d1_hot_hits_diag``) and the
light budget (``d1_light_budget_diag``) get delete-one-group jackknife errors over event groups, and with two runs
on the same events (``--runs A=DIR B=DIR``) the differences B - A of every term get a jackknife error from the same
groups. Stock data and results are collaboration data: write OUT.json to a private area.

    python benchmarks/d1/d1_rescore.py OUT.json --runs MU2l=RUN_A MU2r=RUN_B [--groups 50]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hepsimbench import paired as P  # noqa: E402
from hepsimbench import score as S  # noqa: E402

THRESHOLD, P_FLAG = 2.0, 1e-3
DTYPES = ("float32", "float64")
# level directory -> (workflow, per-event layout); "rows": one array per histogram, "l2": hits + events
LEVELS = {"e_l1": ("D1-L1", "rows"), "e_l2": ("D1-L2", "l2"), "l1": ("D1-MU-L1", "rows"), "l2": ("D1-L2", "l2")}
HIT_PE_CLIP = (5.0, 4999.0)          # d1_l2.l2_hists clips hit PE into the first and last bins like this
DIST_COL, PE_COL, MEV_COL, EV_COL = 3, 1, 2, 0


def flag(r: dict) -> bool:
    return bool(r["chi2ndf"] is not None and r["chi2ndf"] > THRESHOLD and r["p"] is not None and r["p"] < P_FLAG)


def finish(chi2: float, ndf: int, kind: str) -> dict:
    r = S._finish(chi2, ndf, kind)
    r["flag"] = flag(r)
    return r


# ---------------------------------------------------------------- rebuilding the histograms

def clip_like_counts(x, edges, name):
    """The clipping the D1 writers apply before numpy.histogram (d1_compare.counts, d1_l2.l2_hists)."""
    lo, hi = edges[0], edges[-1]
    if name == "hit_pe":
        return np.clip(x, *HIT_PE_CLIP)
    return np.clip(x, lo, hi - 1e-9 * (hi - lo))


def l2_values(per: dict, name: str):
    """(values, event index) of an L2 histogram from hits [ev, pe, mev, dist, ...] and events [nsig, pe, E, ...]."""
    h, e = per["hits"], per["events"]
    if name == "hit_pe":
        return h[:, PE_COL], h[:, EV_COL].astype(int)
    idx = np.arange(len(e))
    if name == "nsig_hits":
        return e[:, 0], idx
    if name == "sig_pe_frac":
        return e[:, 1] / e[:, 2], idx
    raise KeyError(name)


def ratio_parts(per: dict, edges):
    """Per-event, per-distance-bin sums of PE and MeV (d1_l2.ratio_profile's A and B)."""
    h, n = per["hits"], len(per["events"])
    h = h[h[:, MEV_COL] > 0]                                       # ratio_profile's min_mev = 0 cut
    ev, pe, mev, dist = h[:, EV_COL].astype(int), h[:, PE_COL], h[:, MEV_COL], h[:, DIST_COL]
    b = np.clip(np.digitize(dist, edges) - 1, 0, len(edges) - 2)
    A = np.zeros((n, len(edges) - 1))
    B = np.zeros_like(A)
    np.add.at(A, (ev, b), pe)
    np.add.at(B, (ev, b), mev)
    return A, B


def ratio_and_z(A, B):
    sa, sb = A.sum(0), B.sum(0)
    ok = sb > 0
    R = np.where(ok, sa / np.where(ok, sb, 1.0), 0.0)
    z = np.where(ok, (A - R * B) / np.where(ok, sb, 1.0), 0.0)    # per-event linearised contribution to R
    return R, z


# ---------------------------------------------------------------- one histogram, three ways

def score_counts(name, ref_h, cand_h, x_s, c_s, x_d, c_d, n_events):
    edges = np.asarray(ref_h["edges"], float)
    xs, xd = clip_like_counts(np.asarray(x_s, float), edges, name), clip_like_counts(np.asarray(x_d, float), edges, name)
    hs, hd = P.clustered_hist(xs, c_s, edges), P.clustered_hist(xd, c_d, edges)
    for got, want, arm in ((hs[0], ref_h["counts"], "stock"), (hd[0], cand_h["counts"], "detsim")):
        if not np.array_equal(got, np.asarray(want, float)):
            raise SystemExit(f"{name}: rebuilt {arm} counts differ from the stored histogram")
    out = {"original": S.statistic(ref_h, cand_h, "same_events", name=name)}
    out["original"]["flag"] = flag(out["original"])
    out["clustered"] = S.statistic({**ref_h, "sumw2": hs[1].tolist()}, {**cand_h, "sumw2": hd[1].tolist()},
                                   "same_events", name=name)
    out["clustered"]["flag"] = flag(out["clustered"])
    var = P.paired_sumsq(hs, hd, len(edges) - 1)
    D = hd[0] - hs[0]
    use = var > 0
    out["paired"] = finish(float((D[use] ** 2 / var[use]).sum()), int(use.sum()), "paired_events")
    out["entries_per_event"] = {"stock": float(hs[0].sum() / n_events), "detsim": float(hd[0].sum() / n_events)}
    return out


def score_profile(name, ref_h, cand_h, rows_s, rows_d):
    for rows, h, arm in ((rows_s, ref_h, "stock"), (rows_d, cand_h, "detsim")):
        if not np.allclose(rows.mean(0), np.asarray(h["values"], float), rtol=1e-12, atol=0):
            raise SystemExit(f"{name}: rebuilt {arm} profile differs from the stored histogram")
    out = {"original": S.statistic(ref_h, cand_h, "same_events", name=name)}
    out["original"]["flag"] = flag(out["original"])
    out["clustered"] = dict(out["original"])                  # one row per event: already event-level errors
    d = rows_d - rows_s
    n = len(d)
    D, var = d.mean(0), P.batch_var(d) / n ** 2
    use = var > 0
    out["paired"] = finish(float((D[use] ** 2 / var[use]).sum()), int(use.sum()), "paired_events")
    return out


def score_ratio(name, ref_h, cand_h, per_s, per_d):
    edges = np.asarray(ref_h["edges"], float)
    (As, Bs), (Ad, Bd) = ratio_parts(per_s, edges), ratio_parts(per_d, edges)
    Rs, zs = ratio_and_z(As, Bs)
    Rd, zd = ratio_and_z(Ad, Bd)
    for R, h, arm in ((Rs, ref_h, "stock"), (Rd, cand_h, "detsim")):
        if not np.allclose(R, np.asarray(h["values"], float), rtol=1e-9, atol=0):
            raise SystemExit(f"{name}: rebuilt {arm} ratio differs from the stored histogram")
    out = {"original": S.statistic(ref_h, cand_h, "same_events", name=name)}
    out["original"]["flag"] = flag(out["original"])
    out["clustered"] = dict(out["original"])                  # the stored errors are already over events
    var = P.batch_var(zd - zs)
    use = var > 0                    # a bin one arm leaves empty stays in: R = 0 and z = 0 there, as in the original
    D = Rd - Rs
    out["paired"] = finish(float((D[use] ** 2 / var[use]).sum()), int(use.sum()), "paired_events")
    return out


def load_hists(path: Path) -> dict:
    return json.loads(path.read_text())["hists"]


def rescore_level(run: Path, level: str, stored: dict) -> dict:
    wf, layout = LEVELS[level]
    base = run / level
    ref = base / "reference" / wf / "stock"
    per_s = dict(np.load(ref / "per_event.npz"))
    hs = load_hists(ref / "hists.json")
    res = {}
    for dt in DTYPES:
        sub = base / "submission" / wf / dt
        if not (sub / "per_event.npz").exists():
            if (sub / "hists.json").exists():
                raise SystemExit(f"{level} {dt}: hists.json without per_event.npz, so this dtype cannot be rescored")
            continue
        per_d = dict(np.load(sub / "per_event.npz"))
        hd = load_hists(sub / "hists.json")
        if layout == "l2":
            ns, nd = len(per_s["events"]), len(per_d["events"])
            if ns != nd or not np.allclose(per_s["events"][:, 2], per_d["events"][:, 2], rtol=1e-6):
                raise SystemExit(f"{level}: stock and detsim events are not the same events in the same order")
        out = {}
        for name, h in hs.items():
            if layout == "rows":
                rs, rd = np.asarray(per_s[name], float), np.asarray(per_d[name], float)
                if len(rs) != len(rd):
                    raise SystemExit(f"{level} {name}: arms have different event counts")
                if rs.ndim == 2:
                    out[name] = score_profile(name, h, hd[name], rs, rd)
                else:
                    idx = np.arange(len(rs))
                    out[name] = score_counts(name, h, hd[name], rs, idx, rd, idx, len(rs))
            elif name == "pe_per_mev_vs_dist":
                out[name] = score_ratio(name, h, hd[name], per_s, per_d)
            else:
                (xs, cs), (xd, cd) = l2_values(per_s, name), l2_values(per_d, name)
                out[name] = score_counts(name, h, hd[name], xs, cs, xd, cd, len(per_s["events"]))
            want = next((x for x in stored["workflows"][wf][dt]["hists"] if x["hist"] == name), None)
            if want is None:
                raise SystemExit(f"{level} {dt} {name}: not in the stored scores, so the rebuild cannot be checked")
            got, stored_chi2 = out[name]["original"]["chi2"], want["chi2"]
            if (got is None) != (stored_chi2 is None) or (
                    got is not None and not np.isclose(got, stored_chi2, rtol=1e-9, atol=1e-12)):
                raise SystemExit(f"{level} {dt} {name}: rebuilt chi2 {got} differs from the stored {stored_chi2}")
        res[dt] = out
    return res


# ---------------------------------------------------------------- diagnostics: jackknife over event groups

def subset(hits, evs, keep):
    """The events with ``keep`` True and their hits, events renumbered 0..m-1 in order."""
    new = np.full(len(evs), -1)
    new[keep] = np.arange(int(keep.sum()))
    m = keep[hits[:, EV_COL].astype(int)]
    h = hits[m].copy()
    h[:, EV_COL] = new[h[:, EV_COL].astype(int)]
    return h, evs[keep]


def flatten(d, prefix=""):
    """Numeric leaves of nested dicts and lists as {"a/b/0/c": value}."""
    out = {}
    items = d.items() if isinstance(d, dict) else enumerate(d) if isinstance(d, list) else ()
    for k, v in items:
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, (dict, list)):
            out.update(flatten(v, key))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None:
            out[key] = float(v)
    return out


def jackknife_terms(fn, arms: dict, n_events: int, groups: int) -> dict:
    """fn(**subset arms) -> nested dict; its value on all events and a jackknife error for each numeric leaf.
    ``arms``: name -> (hits, events) on the same events in the same order."""
    if not 2 <= groups <= n_events:
        raise SystemExit(f"jackknife groups must be between 2 and the number of events ({n_events}), got {groups}")
    full = flatten(fn(**{k: v for k, v in arms.items()}))
    g = np.arange(n_events) * groups // n_events
    reps = []
    for k in range(groups):
        keep = g != k
        reps.append(flatten(fn(**{a: subset(h, e, keep) for a, (h, e) in arms.items()})))
    keys = [k for k in full if np.isfinite(full[k]) and all(k in r and np.isfinite(r[k]) for r in reps)]
    dropped = [k for k in full if k not in keys]
    if dropped:
        print(f"jackknife: dropped {len(dropped)} terms missing or not finite in some replica: "
              f"{', '.join(dropped[:8])}{' ...' if len(dropped) > 8 else ''}", file=sys.stderr)
    se = P.jackknife_se(np.array([[r[k] for k in keys] for r in reps]))
    return {k: {"value": full[k], "se": float(s)} for k, s in zip(keys, se)}


def hot_hits_fn(stock, detsim):
    import d1_hot_hits_diag as H
    return H.summarise(stock[0], stock[1], detsim[0], detsim[1], errors=False)["split"]   # errors: the group jackknife


def light_fn(stock, detsim):
    import d1_light_budget_diag as B
    bs, bd = B.budget(*stock), B.budget(*detsim)
    return {k: bd[k] / bs[k] for k in bs if k != "events"}


def diag_arms(npz: Path, detsim_key: str):
    z = dict(np.load(npz))
    return {"stock": (z["stock_hits"], z["stock_events"]), "detsim": (z[f"{detsim_key}_hits"], z[f"{detsim_key}_events"])}


def diag_files(run: Path, label: str):
    for sp in ("train", "test"):
        hh = run / f"hot_hits_{label}_{sp}.per_event.npz"
        if hh.exists():
            for dt in DTYPES:
                yield f"hot_hits/{sp}/{dt}", hot_hits_fn, hh, dt
        lb = run / f"light_budget_{sp}.per_event.npz"
        if lb.exists():
            yield f"light_budget/{sp}/float64", light_fn, lb, "detsim"


def rescore_diagnostics(run: Path, label: str, groups: int) -> dict:
    out = {}
    for key, fn, npz, dk in diag_files(run, label):
        arms = diag_arms(npz, dk)
        out[key] = jackknife_terms(fn, arms, len(arms["stock"][1]), groups)
    return out


def difference_diagnostics(runs: dict, groups: int) -> dict:
    """B - A for every term of every diagnostic both runs have, with a jackknife error from the same event groups."""
    (la, ra), (lb, rb) = list(runs.items())[:2]
    fa = {k: (fn, npz, dk) for k, fn, npz, dk in diag_files(ra, la)}
    out = {}
    for key, fn, npz, dk in diag_files(rb, lb):
        if key not in fa:
            continue
        A, B = diag_arms(fa[key][1], fa[key][2]), diag_arms(npz, dk)
        if not (np.array_equal(A["stock"][1], B["stock"][1]) and len(A["detsim"][1]) == len(B["detsim"][1])):
            raise SystemExit(f"{key}: the two runs are not on the same events")

        def diff(stock, a_detsim, b_detsim):
            x, y = flatten(fn(stock=stock, detsim=a_detsim)), flatten(fn(stock=stock, detsim=b_detsim))
            return {k: y[k] - x[k] for k in x if k in y}

        arms = {"stock": A["stock"], "a_detsim": A["detsim"], "b_detsim": B["detsim"]}
        out[key] = jackknife_terms(diff, arms, len(A["stock"][1]), groups)
    return out


# ---------------------------------------------------------------- driver

def summary(levels: dict) -> dict:
    """Flag counts per level and dtype under each error model."""
    out = {}
    for lev, dts in levels.items():
        for dt, hists in dts.items():
            out[f"{lev}/{dt}"] = {m: sorted(n for n, r in hists.items() if r[m]["flag"])
                                  for m in ("original", "clustered", "paired")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--runs", nargs="+", required=True, help="LABEL=RUN_DIR (the label names the hot-hit files)")
    ap.add_argument("--groups", type=int, default=50, help="jackknife event groups")
    ap.add_argument("--levels", nargs="*", default=list(LEVELS))
    a = ap.parse_args(argv)
    runs = dict(x.split("=", 1) for x in a.runs)
    runs = {k: Path(v) for k, v in runs.items()}
    res = {"post_hoc": True, "rule": {"chi2ndf_above": THRESHOLD, "p_below": P_FLAG}, "groups": a.groups, "runs": {}}
    for label, run in runs.items():
        lv = {}
        for lev in a.levels:
            if (run / lev / "scores.json").exists() and any((run / lev).rglob("per_event.npz")):
                lv[lev] = rescore_level(run, lev, json.loads((run / lev / "scores.json").read_text()))
        res["runs"][label] = {"dir": str(run), "levels": lv, "flags": summary(lv),
                              "diagnostics": rescore_diagnostics(run, label, a.groups)}
    if len(runs) >= 2:
        res["difference"] = {"of": list(runs)[:2][::-1], "diagnostics": difference_diagnostics(runs, a.groups)}
    a.out.write_text(json.dumps(res, indent=1))
    for label, r in res["runs"].items():
        for k, f in r["flags"].items():
            print(label, k, " | ".join(f"{m} {len(v)}: {','.join(v)}" for m, v in f.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
