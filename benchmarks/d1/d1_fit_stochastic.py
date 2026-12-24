"""D1 stochastic deposit tier: train fits of the readout threshold, the stochastic shower parameters and the Birks
dE/dx of the mean shower (benchmarks/d1/stochastic_criteria.json).

    python benchmarks/d1/d1_fit_stochastic.py OUT.json --description ND.json --params DEPOSIT_FIT.json
        --stock CHUNK.npz ... --hepevt CHUNK.txt ... --chunk-ids ID ... [--max-events 2500] [--batch 25] [--seed 3]
        [--criteria CRITERIA.json]

Only train chunks (ids 0-9) are accepted. OUT.json holds ``settings`` (``n_stoch``) and a ``params`` override dict
for ``d1_compare.py --params`` and ``d1_l2.py --params``, applied after the deposit fit. Stock data and results are
collaboration data: write OUT.json to a private area. ``--criteria`` names another declaration with the same
``model.settings`` and ``fits_on_train`` layout (study MU2g); a null ``fits_on_train.birks`` skips the Birks root find.
``fits_on_train.stochastic.method`` "nelder-mead" (study MU2i) minimises the same chi2 with bounded Nelder-Mead on
forward evaluations (no errors); absent, the trust-region least squares on the analytic Jacobian.
``fits_on_train.stochastic.cell_spectrum`` (studies MU2j and MU2k: ``bins``, ``lo``, ``width`` in log10 MeV,
``overflow``) sets the cell spectrum; absent, 30 bins over [-1, 2] with cells above dropped.
``--scan SCAN.json`` and ``--gradcheck GC.json`` (post-hoc diagnostics) fit nothing: 1-D chi2 scans around the start,
central differences against the analytic Jacobian and chi2 along the Gauss-Newton step; the Jacobian against central
differences per stage at shrinking steps (``--gradcheck-cells PARAM:EVENT``: the cells that dominate one event).
``--evaluate FIT.json`` (study MU2n) fits nothing either: the chi2 of ``--criteria``'s objective (uncertainties at
its start, as in a fit) at FIT.json's ``params`` with FIT.json's ``settings`` in place of ``model.settings``.
``fits_on_train.stochastic.hot_shares`` (study MU2p: ``lo_log10_mev``, ``classes_gev``) adds a term to the objective:
per event, the share of the deposited energy in cells above ``lo_log10_mev``, binned as the cell spectrum (weighted
by energy), one block per true-energy class ``[lo, hi)`` in GeV (null: no upper edge); absent, no such term.
Study MU2s adds two optional keys: ``groups_log10_mev`` (edges; null: no upper edge) sums the hot bins into wider
groups (each bin by its lower edge), and ``se_floor`` (``abs``, ``rel``) floors the term's uncertainty at
``max(abs, rel * |stock|)`` in the bins that have one. ``--evaluate`` also records the observables' sums over
``fits_on_train.stochastic.jackknife_groups`` consecutive groups of whole batches (stock and detsim, the same events
and keys at every endpoint), for the paired event jackknife of ``d1_objective_jackknife.py``. The evaluated file is
applied after ``--params`` (all its parameters and settings), so an endpoint that fitted other parameters (a hinge
slope) is evaluated as it was fitted; every fitted name must be set by one of those files. The uncertainties are the
objective's own, from ``--criteria``'s model and ``--params`` at its start, so every endpoint is scored with the same
ones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from d1_compare import apply_fit, plane_of, selected, stock_cells  # noqa: E402
from d1_fit_deposits import observables  # noqa: E402

CRIT = HERE / "stochastic_criteria.json"
N_SPEC_OLD = 30
# the cell spectrum: log10(MeV) bins over [-1, 2], cells above dropped (configure_spectrum changes it)
N_SPEC, SPEC_LO, SPEC_W, SPEC_OVERFLOW = N_SPEC_OLD, -1.0, 0.1, False
# MU2p: {"k0": first spectrum bin of the hot shares, "classes": [(lo, hi) MeV]}; MU2s adds "groups" (a [bins, groups]
# 0/1 matrix or None) and "floor" ((abs, rel) or None); None: no hot-share term
HOT = None


def _parts(n, lo=-1.0, w=0.1, hot=None):
    k = int(round((2.0 - lo) / w))            # the first bin above 100 MeV; inside cell_spectrum (MU2j, MU2k)
    top = (("cell_spectrum_top", slice(max(k, 0), n)),) if n > k else ()
    hs = (("hot_shares", slice(n + 153, None)),) if hot is not None else ()
    return (("cell_spectrum", slice(0, n)), *top, ("long_profile", slice(n, n + 120)),
            ("lat_profile", slice(n + 120, n + 150)), ("escint", slice(n + 150, n + 151)),
            ("depth_moments", slice(n + 151, n + 153)), *hs)


PARTS = _parts(N_SPEC)
# --scan (post-hoc diagnostic): 1-D grids, central-difference steps (small: local slope; large: across jumps)
SCAN_GRID = {"stoch_len": [3.0, 5.0, 6.5, 8.0, 9.5, 11.0, 13.0],
             "stoch_theta": [0.15, 0.3, 0.4, 0.5, 0.6, 0.8, 1.1],
             "stoch_tmax_sigma": [0.0, 0.15, 0.3, 0.6, 1.0],
             "stoch_gamma_frac": [0.0, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]}
SCAN_H_LARGE = {"stoch_len": 0.25, "stoch_theta": 0.025, "stoch_tmax_sigma": 0.03, "stoch_gamma_frac": 0.0025}


def spectrum_np(edep):
    e = edep.ravel()
    e = e[e > 0]
    f = (np.log10(e) - SPEC_LO) / SPEC_W - 0.5
    i0 = np.floor(f).astype(int)
    fr = f - i0
    h = np.zeros(N_SPEC)
    for i, w in ((i0, 1.0 - fr), (i0 + 1, fr)):
        if SPEC_OVERFLOW:                     # MU2j: the top bin collects every cell above its lower edge
            i = np.minimum(i, N_SPEC - 1)
        ok = (i >= 0) & (i < N_SPEC)
        np.add.at(h, i[ok], w[ok])
    return h


def spectrum_jnp(edep):
    import jax.numpy as jnp
    e = edep.reshape(-1)
    pos = e > 0
    f = (jnp.log10(jnp.where(pos, e, 1.0)) - SPEC_LO) / SPEC_W - 0.5
    i0 = jnp.floor(f).astype(jnp.int32)
    fr = f - i0
    h = jnp.zeros(N_SPEC, e.dtype)
    for i, w in ((i0, 1.0 - fr), (i0 + 1, fr)):
        if SPEC_OVERFLOW:
            i = jnp.minimum(i, N_SPEC - 1)
        ok = pos & (i >= 0) & (i < N_SPEC)
        h = h.at[jnp.clip(i, 0, N_SPEC - 1)].add(jnp.where(ok, w, 0.0))
    return h


def configure_spectrum(cfg, hot=None):
    """Set the fit's cell spectrum from ``fits_on_train.stochastic.cell_spectrum`` (study MU2j) and its hot-share
    term from ``fits_on_train.stochastic.hot_shares`` (study MU2p); None restores the old spectrum or drops the term.
    Called once in ``main`` before anything is traced; the spectrum functions and PARTS read these globals, so jax's
    compiled traces are cleared (a jitted spectrum_jnp would otherwise keep the old binning)."""
    global N_SPEC, SPEC_LO, SPEC_W, SPEC_OVERFLOW, PARTS, GC_GROUPS, HOT
    if cfg is None:
        N_SPEC, SPEC_LO, SPEC_W, SPEC_OVERFLOW = N_SPEC_OLD, -1.0, 0.1, False
    else:
        N_SPEC, SPEC_LO, SPEC_W = int(cfg["bins"]), float(cfg["lo"]), float(cfg["width"])
        SPEC_OVERFLOW = bool(cfg["overflow"])
    HOT = None
    if hot is not None:
        k0 = int(round((float(hot["lo_log10_mev"]) - SPEC_LO) / SPEC_W))
        if not 0 <= k0 < N_SPEC:
            raise SystemExit(f"hot_shares lo_log10_mev {hot['lo_log10_mev']} is outside the cell spectrum")
        HOT = {"k0": k0, "classes": [(1000.0 * lo, np.inf if hi is None else 1000.0 * hi)
                                     for lo, hi in hot["classes_gev"]], "groups": None, "floor": None}
        if hot.get("groups_log10_mev") is not None:
            HOT["groups"] = hot_groups(k0, hot["groups_log10_mev"])
        if hot.get("se_floor") is not None:
            fl = hot["se_floor"]
            if not isinstance(fl, dict) or set(fl) != {"abs", "rel"}:
                raise SystemExit(f"hot_shares se_floor needs exactly abs and rel: {fl}")
            if float(fl["abs"]) < 0 or float(fl["rel"]) < 0:
                raise SystemExit(f"hot_shares se_floor must not be negative: {fl}")
            HOT["floor"] = (float(fl["abs"]), float(fl["rel"]))
    PARTS = _parts(N_SPEC, SPEC_LO, SPEC_W, HOT)
    GC_GROUPS = _gc_groups()
    if "jax" in sys.modules:
        sys.modules["jax"].clear_caches()


def hot_groups(k0, edges):
    """Study MU2s: the 0/1 matrix ``[N_SPEC - k0, groups]`` that sums the hot bins into groups by their lower edges
    (log10 MeV; the last edge may be None: no upper edge). The groups must start at the first hot bin's lower edge,
    lie on bin edges, increase, and cover every hot bin."""
    lo_edges = SPEC_LO + SPEC_W * np.arange(k0, N_SPEC)
    e = [float(x) for x in edges[:-1]] + [np.inf if edges[-1] is None else float(edges[-1])]
    if len(e) < 2 or any(b <= a for a, b in zip(e[:-1], e[1:])):
        raise SystemExit(f"hot_shares groups_log10_mev must increase: {edges}")
    if abs(e[0] - lo_edges[0]) > 1e-9:
        raise SystemExit(f"hot_shares groups_log10_mev start at {e[0]}, the first hot bin at {lo_edges[0]:.3f}")
    on_edge = [abs((x - SPEC_LO) / SPEC_W - round((x - SPEC_LO) / SPEC_W)) < 1e-6 for x in e if np.isfinite(x)]
    if not all(on_edge):
        raise SystemExit(f"hot_shares groups_log10_mev must lie on the cell spectrum's bin edges: {edges}")
    g = np.zeros((len(lo_edges), len(e) - 1))
    for j in range(len(e) - 1):
        g[(lo_edges >= e[j] - 1e-9) & (lo_edges < e[j + 1] - 1e-9), j] = 1.0
    if not np.all(g.sum(1) == 1.0):
        raise SystemExit(f"hot_shares groups_log10_mev {edges} leave hot bins out (top bin edge "
                         f"{lo_edges[-1]:.2f})")
    if not np.all(g.sum(0) > 0):
        raise SystemExit(f"hot_shares groups_log10_mev {edges} have an empty group (top bin edge {lo_edges[-1]:.2f})")
    return g


def depth_moments(xp, edep, vtx_plane):
    per_plane = edep.sum(-1)
    z = xp.arange(per_plane.shape[-1]) - vtx_plane[..., None]
    tot = per_plane.sum(-1)
    d = (per_plane * z).sum(-1) / xp.where(tot > 0, tot, 1.0)
    return xp.stack([d, d * d], axis=-1)


def hot_shares(xp, edep, e_true):
    """Study MU2p: per event, the share of its deposited energy in each cell-spectrum bin from ``HOT["k0"]`` up
    (the spectrum's soft binning and overflow, each cell weighted by its energy), one block per true-energy class,
    zero outside the event's class. Written without scatters so numpy and jax share it."""
    e = edep.reshape(edep.shape[:-2] + (-1,))
    pos = e > 0
    f = (xp.log10(xp.where(pos, e, 1.0)) - SPEC_LO) / SPEC_W - 0.5
    if SPEC_OVERFLOW:
        f = xp.minimum(f, N_SPEC - 1.0)
    f = xp.where(pos, f, -10.0)
    w = xp.maximum(0.0, 1.0 - xp.abs(f[..., None] - xp.arange(HOT["k0"], N_SPEC)))   # [..., cells, bins]
    tot = e.sum(-1)
    h = (w * e[..., None]).sum(-2) / xp.where(tot > 0, tot, 1.0)[..., None]
    if HOT.get("groups") is not None:                                    # MU2s: wider groups of hot bins
        h = h @ xp.asarray(HOT["groups"], h.dtype)
    et = xp.asarray(e_true)
    return xp.concatenate([h * ((et >= lo) & (et < hi))[..., None] for lo, hi in HOT["classes"]], axis=-1)


def full_obs(xp, edep, e_true, vtx_plane, view, spec):
    o = [spec, observables(xp, edep, e_true, vtx_plane, view), depth_moments(xp, edep, vtx_plane)]
    if HOT is not None:
        o.append(hot_shares(xp, edep, e_true))
    return xp.concatenate(o, axis=-1)


def scan(a, crit, names, x0, lo, hi, r0, jac, batch_obs, batches, n_ev, target, se, use, t0):
    """Post-hoc diagnostic (--scan): does the analytic Jacobian predict how chi2 changes, and where is chi2 lowest?"""
    import jax.numpy as jnp

    def white(f):
        return ((f - target) / np.where(use, se, 1.0))[use]

    def fwd(theta):
        t = jnp.asarray(theta, jnp.float64)
        f = np.asarray(sum(batch_obs(t, *b)[0] for b in batches) / n_ev)
        print(f"  chi2 {np.sum(white(f) ** 2):10.1f}  theta {np.round(theta, 5).tolist()}", flush=True)
        return f

    def parts(f):
        r = (f - target) / np.where(use, se, 1.0)
        return {name: float(np.sum(r[sl][use[sl]] ** 2)) for name, sl in PARTS}

    J = jac(x0)
    rec = {"post_hoc": True, "criteria": a.criteria.name,
           "criteria_sha256": hashlib.sha256(a.criteria.read_bytes()).hexdigest(), "seed": a.seed, "events": n_ev,
           "centre": dict(zip(names, x0.tolist())), "chi2_centre": float(np.sum(r0 ** 2)),
           "slopes": {}, "gauss_newton_line": {}, "scans": {}}
    for i, n in enumerate(names):
        s = {"analytic_dchi2": float(2.0 * r0 @ J[:, i])}
        for lab, h in (("small", 1e-4 * max(abs(x0[i]), 0.01)), ("large", SCAN_H_LARGE[n])):
            xp, xm = x0.copy(), x0.copy()
            xp[i] += h
            xm[i] -= h
            fp, fm = fwd(xp), fwd(xm)
            d = (white(fp) - white(fm)) / (2 * h)
            cp, cm = float(np.sum(white(fp) ** 2)), float(np.sum(white(fm) ** 2))
            pp, pm = parts(fp), parts(fm)
            s[lab] = {"h": h, "chi2_plus": cp, "chi2_minus": cm, "fd_dchi2": (cp - cm) / (2 * h),
                      "fd_dchi2_parts": {k: (pp[k] - pm[k]) / (2 * h) for k in pp},
                      "cos_fd_vs_analytic": float(d @ J[:, i] / (np.linalg.norm(d) * np.linalg.norm(J[:, i]) + 1e-300)),
                      "norm_fd_over_analytic": float(np.linalg.norm(d) / (np.linalg.norm(J[:, i]) + 1e-300))}
        rec["slopes"][n] = s
    step = -np.linalg.lstsq(J, r0, rcond=None)[0]
    rec["gauss_newton_line"]["step"] = dict(zip(names, step.tolist()))
    pts = []
    for t in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
        x = np.clip(x0 + t * step, lo, hi)
        f = fwd(x)
        pts.append({"t": t, "theta": x.tolist(), "chi2": float(np.sum(white(f) ** 2)),
                    "chi2_linear": float(np.sum((r0 + J @ (x - x0)) ** 2))})
    rec["gauss_newton_line"]["points"] = pts
    for i, n in enumerate(names):
        rows = []
        for v in SCAN_GRID[n]:
            x = x0.copy()
            x[i] = v
            f = fwd(x)
            rows.append({"value": v, "chi2": float(np.sum(white(f) ** 2)), "parts": parts(f)})
        rec["scans"][n] = rows
    rec["seconds"] = time.time() - t0
    a.scan.parent.mkdir(parents=True, exist_ok=True)
    a.scan.write_text(json.dumps(rec, indent=1))
    print(json.dumps({"slopes": rec["slopes"], "gauss_newton_line": rec["gauss_newton_line"]}, indent=1))


def nelder_mead(chi2, x0, lo, hi, fc):
    """Bounded Nelder-Mead on ``chi2(x)`` (study MU2i): parameters scaled to [0, 1] over ``[lo, hi]``, initial simplex
    the start plus ``fc["initial_step"]`` of each range along each axis (reflected to stay inside), at most
    ``fc["max_nfev"]`` evaluations, ``xatol`` (scaled) and ``fatol`` (chi2). Returns ``(x, info)``."""
    from scipy.optimize import minimize

    lo, hi, x0 = (np.asarray(v, float) for v in (lo, hi, x0))
    span = hi - lo
    z0 = (x0 - lo) / span
    step = float(fc["initial_step"])
    simplex = [z0]
    for i in range(len(z0)):
        z = z0.copy()
        z[i] = z0[i] + step if z0[i] + step <= 1.0 else z0[i] - step
        simplex.append(z)
    res = minimize(lambda z: float(chi2(lo + np.clip(z, 0.0, 1.0) * span)), z0, method="Nelder-Mead",
                   bounds=[(0.0, 1.0)] * len(z0),
                   options={"initial_simplex": np.asarray(simplex), "maxfev": int(fc["max_nfev"]),
                            "xatol": float(fc["xatol"]), "fatol": float(fc["fatol"])})
    x = lo + np.clip(res.x, 0.0, 1.0) * span
    sim_ = res.final_simplex
    info = {"nfev": int(res.nfev), "status": int(res.status), "message": str(res.message),
            "success": bool(res.success),
            "simplex_size_scaled": float(np.max(np.abs(sim_[0] - sim_[0][0]))),
            "simplex_chi2_spread": float(np.max(sim_[1]) - np.min(sim_[1]))}
    return x, info


def _gc_groups():
    return (("seg_track", slice(0, 4)), ("seg_shower", slice(4, 8)), ("seg_piece", slice(8, 12)),
            ("cell_totals", slice(12, 15)),
            *((n, slice(15 + s.start, None if s.stop is None else 15 + s.stop)) for n, s in PARTS))


GC_GROUPS = _gc_groups()
GC_STEPS = tuple(10.0 ** -j for j in range(1, 8))     # central-difference steps, relative to each parameter's value


def gradcheck(a, det, base, names, x0, batches, view, n_batches):
    """Post-hoc diagnostic (--gradcheck): the analytic Jacobian against central differences at shrinking steps, per
    stage (segment energies and energy-weighted midpoints by kind, cell totals, each term of the fit's observables),
    with the shower photons as configured and switched off. Float64 only: small-step differences need it."""
    import jax
    import jax.numpy as jnp
    from dataclasses import replace
    from novafastsim_detsim import deposits, sim

    tab = sim.tables(jnp.float64)
    use_b = batches[:n_batches]

    def build(det_):
        def per_event(theta, sub, vp, et, keys):
            p = dict(base)
            for i, n in enumerate(names):
                p[n] = theta[i]

            def one(e, k):
                seg = deposits.sampled_from_particles(det_, p, tab, e, k)
                r = sim.accumulate(det_, p, seg)
                ed = jnp.where(seg.mask, seg.edep, 0.0)
                mid = 0.5 * (seg.p0 + seg.p1)
                f = []
                for kind in (deposits.TRACK, deposits.SHOWER, deposits.PIECE):
                    w = jnp.where(seg.kind == kind, ed, 0.0)
                    f += [w.sum(), *(w[:, None] * mid).sum(0)]
                f += [r.edep.sum(), (r.edep ** 2).sum(), r.evis.sum()]
                return jnp.stack(f), r.edep

            segf, edep = jax.vmap(one)(sub, keys)
            o = full_obs(jnp, edep, et, vp, view, jax.vmap(spectrum_jnp)(edep))
            return jnp.concatenate([segf, o], axis=-1)                         # [B, D]

        return jax.jit(per_event), jax.jit(jax.jacfwd(per_event))

    def run(label, det_):
        f_ev, j_ev = build(det_)
        t = jnp.asarray(x0, jnp.float64)
        F0 = [np.asarray(f_ev(t, *b)) for b in use_b]
        J = np.concatenate([np.asarray(j_ev(t, *b)) for b in use_b])             # [E, D, P]
        out = {"value": np.concatenate(F0).sum(0).tolist(), "params": {}}
        for i, n in enumerate(names):
            an_ev = J[:, :, i]
            rows = []
            for rel in GC_STEPS:
                h = rel * max(abs(x0[i]), 1e-3)
                xp, xm = x0.copy(), x0.copy()
                xp[i] += h
                xm[i] -= h
                fd_ev = np.concatenate([(np.asarray(f_ev(jnp.asarray(xp), *b)) - np.asarray(f_ev(jnp.asarray(xm), *b)))
                                        / (2 * h) for b in use_b])
                row = {"rel_step": rel, "h": h, "groups": {}}
                for g, sl in GC_GROUPS:
                    an, fd = an_ev[:, sl].sum(0), fd_ev[:, sl].sum(0)
                    den = np.linalg.norm(an) + np.linalg.norm(fd)
                    ev_err = np.linalg.norm(fd_ev[:, sl] - an_ev[:, sl], axis=1)
                    row["groups"][g] = {"rel_err": float(np.linalg.norm(fd - an) / den) if den > 0 else 0.0,
                                        "norm_an": float(np.linalg.norm(an)), "norm_fd": float(np.linalg.norm(fd)),
                                        "worst_events": np.argsort(ev_err)[::-1][:5].tolist(),
                                        "worst_event_err": np.sort(ev_err)[::-1][:5].tolist()}
                rows.append(row)
                print(f"{label:12s} {n:18s} rel {rel:7.0e}  " + "  ".join(
                    f"{g} {row['groups'][g]['rel_err']:.2e}" for g, _ in GC_GROUPS), flush=True)
            out["params"][n] = rows
        return out

    def cells(spec):
        """Per-cell view of one event: the cells whose log energy moves fastest (they dominate the spectrum's
        derivative), with the analytic and central-difference de/dtheta."""
        name, idx = spec.split(":")
        i, idx = names.index(name), int(idx)
        sub, _, _, keys = batches[idx // a.batch]
        j = idx % a.batch
        ev = jax.tree_util.tree_map(lambda x: x[j], sub)

        def edep_of(theta):
            p = dict(base)
            for q, n in enumerate(names):
                p[n] = theta[q]
            return sim.sampled_deposits(det, p, ev, keys[j]).edep

        t = jnp.asarray(x0, jnp.float64)
        e0 = np.asarray(edep_of(t))
        de = np.asarray(jax.jacfwd(edep_of)(t))[..., i]
        fd = {}
        for rel in (1e-4, 1e-6):
            h = rel * max(abs(x0[i]), 1e-3)
            xp, xm = x0.copy(), x0.copy()
            xp[i] += h
            xm[i] -= h
            fd[rel] = (np.asarray(edep_of(jnp.asarray(xp))) - np.asarray(edep_of(jnp.asarray(xm)))) / (2 * h)
        in_range = e0 > 10.0 ** (SPEC_LO - 0.5 * SPEC_W)
        rate = np.where(in_range, np.abs(de) / np.where(e0 > 0, e0, 1.0), 0.0)
        top = np.argsort(rate.ravel())[::-1][:8]
        tot = float(rate.sum())
        rows = []
        for f in top:
            pl, c = np.unravel_index(f, e0.shape)
            rows.append({"plane": int(pl), "cell": int(c), "edep": float(e0[pl, c]), "de_analytic": float(de[pl, c]),
                         "de_fd_1e-6": float(fd[1e-6][pl, c]), "de_fd_1e-4": float(fd[1e-4][pl, c]),
                         "share_of_sum_rate": float(rate[pl, c] / tot) if tot > 0 else 0.0})
            print(f"  {spec:22s} plane {pl:3d} cell {c:3d}  e {e0[pl, c]:.4g}  de/dth an {de[pl, c]:.4g}  "
                  f"fd1e-6 {fd[1e-6][pl, c]:.4g}  fd1e-4 {fd[1e-4][pl, c]:.4g}  "
                  f"share {rows[-1]['share_of_sum_rate']:.3f}",
                  flush=True)
        q = np.quantile(e0[in_range], [0.1, 0.5, 0.9]).tolist() if in_range.any() else []
        return {"cells_in_range": int(in_range.sum()), "edep_q10_q50_q90": q, "top": rows}

    rec = {"post_hoc": True, "criteria": a.criteria.name,
           "criteria_sha256": hashlib.sha256(a.criteria.read_bytes()).hexdigest(), "seed": a.seed,
           "events": int(sum(b[0].pdg.shape[0] for b in use_b)), "centre": dict(zip(names, x0.tolist())),
           "groups": [g for g, _ in GC_GROUPS], "dtype": "float64"}
    if a.gradcheck_cells:
        rec["cells"] = {s: cells(s) for s in a.gradcheck_cells}
        a.gradcheck.parent.mkdir(parents=True, exist_ok=True)
        a.gradcheck.write_text(json.dumps(rec, indent=1))
        return
    rec["photons_on"] = run("photons_on", det)
    rec["photons_off"] = run("photons_off", replace(det, settings=replace(det.settings, n_shower_photons=0)))
    a.gradcheck.parent.mkdir(parents=True, exist_ok=True)
    a.gradcheck.write_text(json.dumps(rec, indent=1))


def group_sums(per_batch, stock, batch, n_groups):
    """Study MU2s: the observables summed over ``n_groups`` consecutive groups of whole batches. ``per_batch``: the
    detsim sums of each batch (events ``[i * batch, (i + 1) * batch)``); ``stock``: the stock observables per event."""
    nb = len(per_batch)
    if not 2 <= n_groups <= nb:
        raise SystemExit(f"jackknife_groups {n_groups} needs 2 to {nb} (the batches)")
    gid = np.arange(nb) * n_groups // nb
    n, det_, stk = [], [], []
    for g in range(n_groups):
        idx = np.flatnonzero(gid == g)
        ev_ = np.arange(idx[0] * batch, min((idx[-1] + 1) * batch, len(stock)))
        n.append(int(len(ev_)))
        det_.append(np.sum([per_batch[i] for i in idx], axis=0).tolist())
        stk.append(np.asarray(stock)[ev_].sum(0).tolist())
    if sum(n) != len(stock):
        raise SystemExit(f"jackknife groups hold {sum(n)} events, the fit {len(stock)}")
    return {"n": n, "stock": stk, "detsim": det_}


def main(argv=None) -> int:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from scipy.optimize import brentq, least_squares
    from novafastsim_detsim import config, particles, sim
    from novafastsim_detsim.geometry import layout

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--description", type=Path, required=True)
    ap.add_argument("--params", type=Path, nargs="*", default=[], help="earlier fit outputs (the deposit fit)")
    ap.add_argument("--stock", type=Path, nargs="+", required=True)
    ap.add_argument("--hepevt", type=Path, nargs="+", required=True)
    ap.add_argument("--chunk-ids", type=int, nargs="+", required=True)
    ap.add_argument("--max-events", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--criteria", type=Path, default=CRIT)
    ap.add_argument("--scan", type=Path, default=None,
                    help="post-hoc diagnostic: instead of fitting, write chi2 scans around the start, central "
                         "differences against the analytic Jacobian and the Gauss-Newton line to this JSON")
    ap.add_argument("--gradcheck", type=Path, default=None,
                    help="post-hoc diagnostic: instead of fitting, write the analytic Jacobian against central "
                         "differences per stage, photons on and off, to this JSON (float64)")
    ap.add_argument("--evaluate", type=Path, default=None,
                    help="instead of fitting, write the chi2 at this fit file's params and settings (study MU2n)")
    ap.add_argument("--gradcheck-batches", type=int, default=10)
    ap.add_argument("--gradcheck-cells", nargs="*", default=[], metavar="PARAM:EVENT",
                    help="with --gradcheck: only the per-cell view of these (parameter, event index) pairs")
    a = ap.parse_args(argv)
    if not (len(a.stock) == len(a.hepevt) == len(a.chunk_ids)):
        raise SystemExit("--stock, --hepevt and --chunk-ids need the same length")
    if any(c >= 10 for c in a.chunk_ids):
        raise SystemExit("the stochastic fits use train chunks (ids 0-9) only")
    crit = json.loads(a.criteria.read_text())
    fc = crit["fits_on_train"]["stochastic"]
    names = fc["params"]
    configure_spectrum(fc.get("cell_spectrum"), fc.get("hot_shares"))

    from dataclasses import replace
    det, params = config.load_description(a.description)
    det, prior = apply_fit(det, params, a.params)
    det = replace(det, settings=replace(det.settings, **crit["model"]["settings"]))
    det_start, params_start = det, params           # the objective's model: its uncertainties come from here (a fit's)
    ev = None if a.evaluate is None else json.loads(a.evaluate.read_text())
    settings = crit["model"]["settings"]
    if ev is not None:                              # MU2s: the endpoint as fitted, its fit file applied last
        det, params = config.load_description(a.description)
        det, prior = apply_fit(det, params, [*a.params, a.evaluate])
        settings = ev["settings"]
        det = replace(det, settings=replace(det.settings, **settings))
        set_by = {}
        for r in prior:
            set_by.update({n: r["file"] for n in r["params"]})
        missing = [n for n in names if n not in set_by]
        if missing:
            raise SystemExit(f"--evaluate: no fit file (--params or the evaluated one) sets {missing}")
    lay = layout(det)
    pe_edges = np.asarray(lay.plane_edges, np.float64)
    view = np.asarray(lay.view)

    # ---- inputs (train), stock observables, stock signal-hit PE for the threshold
    S_obs, birks_s, parts_l, vtx, etrue, hit_pe = [], [], [], [], [], []
    for sf, hf in zip(a.stock, a.hepevt):
        d = dict(np.load(sf))
        p = particles.from_hepevt(hf.read_text())
        hep_rows = d["ev_evt"].astype(int) - 1
        mom = np.asarray(p.momentum)[hep_rows, 0]
        if not np.allclose(np.sqrt(np.sum(mom ** 2, -1) + 0.511 ** 2) / 1000.0, d["ev_eE"], rtol=1e-4):
            raise SystemExit(f"{sf}: stock events do not match the HepEVT events of {hf}")
        s = selected(d)
        for row in np.flatnonzero(s):
            edep, evis = stock_cells(d, row)
            vp = int(plane_of(d["ev_vz"][row], pe_edges))
            et = d["ev_eE"][row] * 1000.0
            S_obs.append(full_obs(np, edep, np.float64(et), np.int64(vp), view, spectrum_np(edep)))
            birks_s.append(evis.sum() / edep.sum() if edep.sum() > 0 else np.nan)
            vtx.append(vp)
            etrue.append(et)
            hs = (d["hit_row"] == row) & (d["hit_plane"] < 192) & (d["hit_true_e"] > 0)
            hit_pe.append(d["hit_pe"][hs])
        parts_l.append(jax.tree_util.tree_map(lambda x: np.asarray(x)[hep_rows][s], p))
    threshold = round(float(np.quantile(np.concatenate(hit_pe), 0.001)), 1)
    parts = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *parts_l)
    n_all = len(vtx)
    take = np.arange(n_all)[::max(1, int(np.ceil(n_all / a.max_events)))]
    S = np.asarray(S_obs)[take]
    birks_target = float(np.nanmean(np.asarray(birks_s)[take]))
    vtx, etrue = np.asarray(vtx)[take], np.asarray(etrue)[take]
    parts = jax.tree_util.tree_map(lambda x: np.asarray(x)[take], parts)
    target, se_s = S.mean(0), S.std(0, ddof=1) / np.sqrt(len(S))
    print(f"train events {len(take)} of {n_all}; threshold {threshold} PE; stock Birks ratio {birks_target:.5f}",
          flush=True)

    base = config.to_device(params, jnp.float64)
    base_start = base if ev is None else config.to_device(params_start, jnp.float64)
    root = jax.random.PRNGKey(a.seed)
    batches = []
    for i in range(0, len(take), a.batch):
        sl = slice(i, i + a.batch)
        sub = jax.tree_util.tree_map(lambda x: jnp.asarray(x[sl], jnp.float64)
                                     if np.issubdtype(x.dtype, np.floating) else jnp.asarray(x[sl]), parts)
        keys = jax.vmap(lambda j: jax.random.fold_in(root, j))(jnp.arange(i, min(i + a.batch, len(take))))
        batches.append((sub, jnp.asarray(vtx[sl]), jnp.asarray(etrue[sl], jnp.float64), keys))
    if a.gradcheck is not None:
        gradcheck(a, det, base, names, np.array([fc["start"][n] for n in names], float), batches, view,
                  a.gradcheck_batches)
        return 0

    def response(theta, sub, keys, extra=None, det_=None, base_=None):
        det_, base_ = det if det_ is None else det_, base if base_ is None else base_
        p = dict(base_)
        for i, n in enumerate(names):
            p[n] = theta[i]
        if extra:
            p.update(extra)
        return jax.vmap(lambda e, k: sim.sampled_deposits(det_, p, e, k))(sub, keys)

    def make_obs(det_, base_):
        @jax.jit
        def obs(theta, sub, vp, et, keys):
            r = response(theta, sub, keys, det_=det_, base_=base_)
            spec = jax.vmap(spectrum_jnp)(r.edep)
            o = full_obs(jnp, r.edep, et, vp, view, spec)
            return o.sum(0), (o * o).sum(0)
        return obs

    batch_obs = make_obs(det, base)
    obs_start = batch_obs if ev is None else make_obs(det_start, base_start)   # --evaluate: every endpoint, one se
    jac_batch = jax.jit(jax.jacfwd(lambda t, *b: batch_obs(t, *b)[0]))
    x0 = np.array([fc["start"][n] for n in names], float)
    m1, m2 = (np.asarray(sum(x[j] for x in (obs_start(jnp.asarray(x0), *b) for b in batches))) / len(take)
              for j in (0, 1))
    se_d = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0) / (len(take) - 1))
    se = np.sqrt(se_s ** 2 + se_d ** 2)
    use = se > 0
    if HOT is not None and HOT.get("floor") is not None:                 # MU2s: floor the hot-share uncertainties
        hs_sl, (fa, fr) = dict(PARTS)["hot_shares"], HOT["floor"]
        se[hs_sl] = np.where(use[hs_sl], np.maximum(se[hs_sl], np.maximum(fa, fr * np.abs(target[hs_sl]))), se[hs_sl])
    print(f"residual bins {int(use.sum())}", flush=True)

    cache = {}

    def evaluate(theta):
        key = tuple(np.round(theta, 12))
        if key not in cache:
            t = jnp.asarray(theta, jnp.float64)
            f = sum(batch_obs(t, *b)[0] for b in batches) / len(take)
            J = sum(jac_batch(t, *b) for b in batches) / len(take)
            cache.clear()
            cache[key] = (np.asarray(f), np.asarray(J))
        return cache[key]

    def resid(theta):
        f, _ = evaluate(theta)
        r = ((f - target) / np.where(use, se, 1.0))[use]
        print(f"  chi2 {np.sum(r ** 2):10.1f}  theta {np.round(theta, 4).tolist()}", flush=True)
        return r

    def jac(theta):
        return (evaluate(theta)[1] / np.where(use, se, 1.0)[:, None])[use]

    t0 = time.time()
    if ev is not None:
        theta = np.array([float(params[n]) for n in names], float)            # the endpoint, applied above
        per_batch = [np.asarray(batch_obs(jnp.asarray(theta, jnp.float64), *b)[0]) for b in batches]
        f = sum(per_batch) / len(take)
        r = ((f - target) / np.where(use, se, 1.0))[use]
        out = {"criteria_sha256": hashlib.sha256(a.criteria.read_bytes()).hexdigest(), "criteria": a.criteria.name,
               "evaluated": a.evaluate.name, "evaluated_sha256": hashlib.sha256(a.evaluate.read_bytes()).hexdigest(),
               "param_sources": {n: set_by[n] for n in names},
               "prior_fits": prior, "chunks": a.chunk_ids, "events": int(len(take)), "seed": a.seed,
               "settings": settings, "params": {n: float(v) for n, v in zip(names, theta)},
               "start": {n: float(v) for n, v in zip(names, x0)}, "chi2": float(np.sum(r ** 2)),
               "bins": int(use.sum()), "chi2_parts": {
                   name: {"chi2": float(np.sum(((f - target) / np.where(use, se, 1.0))[sl][use[sl]] ** 2)),
                          "bins": int(use[sl].sum())} for name, sl in PARTS}, "seconds": time.time() - t0}
        out["pulls"] = {"values": np.where(use, (f - target) / np.where(use, se, 1.0), np.nan).tolist(),
                        "parts": {name: [sl.start, sl.stop] for name, sl in PARTS}}   # unused bins NaN
        if HOT is not None:
            hs = dict(PARTS)["hot_shares"]
            out["hot_shares"] = {"config": fc["hot_shares"], "first_bin": HOT["k0"], "stock": target[hs].tolist(),
                                 "detsim": f[hs].tolist(), "se": se[hs].tolist()}
        n_groups = int(fc.get("jackknife_groups", 0))
        if n_groups:                                                     # MU2s: sums for the paired event jackknife
            out["groups"] = group_sums(per_batch, S, a.batch, n_groups)
            out["se"], out["use"] = se.tolist(), use.tolist()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))
        print(json.dumps({k: out[k] for k in ("params", "settings", "chi2", "chi2_parts")}, indent=1))
        return 0
    r0 = resid(x0)
    lo = np.array([fc["bounds"][n][0] for n in names], float)
    hi = np.array([fc["bounds"][n][1] for n in names], float)
    if a.scan is not None:
        scan(a, crit, names, x0, lo, hi, r0, jac, batch_obs, batches, len(take), target, se, use, t0)
        return 0
    method = fc.get("method", "least_squares")
    if method == "nelder-mead":                     # MU2i: forward evaluations only
        def chi2_fwd(theta):
            t = jnp.asarray(theta, jnp.float64)
            f = np.asarray(sum(batch_obs(t, *b)[0] for b in batches) / len(take))
            r = ((f - target) / np.where(use, se, 1.0))[use]
            print(f"  chi2 {np.sum(r ** 2):10.1f}  theta {np.round(theta, 4).tolist()}", flush=True)
            return float(np.sum(r ** 2))

        x_fit, nm = nelder_mead(chi2_fwd, x0, lo, hi, fc)
        t = jnp.asarray(x_fit, jnp.float64)
        f = np.asarray(sum(batch_obs(t, *b)[0] for b in batches) / len(take))
        fun = ((f - target) / np.where(use, se, 1.0))[use]
        fit = argparse.Namespace(x=x_fit, fun=fun, nfev=nm["nfev"], status=nm["status"], message=nm["message"])
    elif method == "least_squares":
        fit = least_squares(resid, x0, jac=jac, bounds=(lo, hi), x_scale="jac", max_nfev=60)
        f, _ = evaluate(fit.x)
        nm = None
    else:
        raise SystemExit(f"unknown fits_on_train.stochastic.method {method!r}")
    def parts_of(ff):
        out_ = {}
        for name, sl in PARTS:
            rr = ((ff - target) / np.where(use, se, 1.0))[sl][use[sl]]
            out_[name] = {"chi2": float(np.sum(rr ** 2)), "bins": int(use[sl].sum())}
        return out_

    parts_chi2 = parts_of(f)
    f0 = np.asarray(sum(batch_obs(jnp.asarray(x0, jnp.float64), *b)[0] for b in batches) / len(take))
    parts_chi2_start = parts_of(f0)
    cov = None if nm is not None else np.linalg.pinv(jac(fit.x).T @ jac(fit.x))
    dm = dict(PARTS)["depth_moments"].start                       # mean and mean square of the depth
    depth_sd = {"stock": float(np.sqrt(max(target[dm + 1] - target[dm] ** 2, 0.0))),
                "detsim": float(np.sqrt(max(f[dm + 1] - f[dm] ** 2, 0.0)))}
    print(f"stochastic fit done in {time.time() - t0:.0f} s: {fit.x}", flush=True)

    # ---- Birks: shower_dedx so the mean sampled EdepBirks / Edep equals stock's
    tfit = jnp.asarray(fit.x)

    @jax.jit
    def birks_batch(sd, sub, keys):
        r = response(tfit, sub, keys, {"shower_dedx": sd})
        return jnp.sum(r.evis.sum((-1, -2)) / r.edep.sum((-1, -2)))

    def g(sd):
        v = sum(birks_batch(jnp.asarray(sd, jnp.float64), b[0], b[3]) for b in batches) / len(take)
        print(f"  shower_dedx {sd:.4f}  Birks ratio {float(v):.5f}", flush=True)
        return float(v) - birks_target

    birks_extra = {}
    if crit["fits_on_train"].get("birks") is None:
        birks_note = "not run (criteria)"
    else:
        lo_b, hi_b = crit["fits_on_train"]["birks"].split("bounds [")[1].split("]")[0].split(",")
        lo_b, hi_b = float(lo_b), float(hi_b)
        g_lo, g_hi = g(lo_b), g(hi_b)
        if g_lo * g_hi < 0:
            shower_dedx, birks_note = brentq(g, lo_b, hi_b, xtol=1e-3), "root"
        else:
            shower_dedx, birks_note = (lo_b, "at lower bound") if abs(g_lo) < abs(g_hi) else (hi_b, "at upper bound")
        birks_extra = {"shower_dedx": float(shower_dedx)}

    out = {
        "criteria_sha256": hashlib.sha256(a.criteria.read_bytes()).hexdigest(), "criteria": a.criteria.name,
        "prior_fits": prior, "chunks": a.chunk_ids, "events": int(len(take)), "events_available": n_all,
        "seed": a.seed,
        "settings": crit["model"]["settings"],
        "params": {**{n: float(v) for n, v in zip(names, fit.x)}, "apd.threshold_pe": threshold, **birks_extra},
        "errors": {n: None if cov is None else float(np.sqrt(max(cov[i, i], 0.0))) for i, n in enumerate(names)},
        "method": method, **({"nelder_mead": nm} if nm is not None else {}),
        "chi2_start": float(np.sum(r0 ** 2)), "chi2": float(np.sum(fit.fun ** 2)), "bins": int(use.sum()),
        "chi2_parts": parts_chi2, "chi2_parts_start": parts_chi2_start,
        "cell_spectrum_binning": {"bins": N_SPEC, "lo": SPEC_LO, "width": SPEC_W, "overflow": SPEC_OVERFLOW},
        **({} if HOT is None else {"hot_shares": {
            "config": fc["hot_shares"], "first_bin": HOT["k0"],
            "stock": target[dict(PARTS)["hot_shares"]].tolist(), "detsim": f[dict(PARTS)["hot_shares"]].tolist(),
            "detsim_start": f0[dict(PARTS)["hot_shares"]].tolist()}}),
        "nfev": int(fit.nfev), "status": int(fit.status), "message": fit.message,
        "depth_sd_planes": depth_sd, "birks": {"stock": birks_target, "note": birks_note},
        "cell_spectrum": {"centres_log10_mev": (SPEC_LO + SPEC_W * (np.arange(N_SPEC) + 0.5)).tolist(),
                          "stock": target[:N_SPEC].tolist(), "detsim": f[:N_SPEC].tolist()},
        "seconds": time.time() - t0,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("params", "errors", "chi2_start", "chi2", "bins", "chi2_parts",
                                          "depth_sd_planes", "birks", "message", "seconds")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
