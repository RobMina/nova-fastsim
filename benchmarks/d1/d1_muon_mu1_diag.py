"""POST-HOC diagnostic of study MU1 (not a declared test): where do the stepped tracks' extra planes and cells per plane
come from?

    python benchmarks/d1/d1_muon_mu1_diag.py OUT.json --description ND_MC.json --fls CHUNK_fls.npz ...
        --hepevt CHUNK.txt ... --chunk-ids ID ... --params FIT.json ... [--max-events 2000] [--seed 41]

Runs after MU1's level 1 flagged the plane count (planes with a deposit) and cells per plane far above stock. For the
muon test chunks it splits one draw of detsim's sampled deposits into its parts, with the same keys as
``deposits.sampled_from_particles``: the stepped tracks alone, the Michel showers alone, both, the stepped tracks with
scattering or straggling off, and the straight mean-loss tracks. For each part and for stock it reports the means of
the plane count, the plane span and the cells per plane at several per-cell deposit thresholds. float64 only. With
the MU1b settings in ``--params`` (muon_subcritical_criteria.json) the Michel part includes their stepped tracks.
Collaboration data: point OUT.json at a private area.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d1_compare as D  # noqa: E402
import d1_l2 as L2  # noqa: E402

THRESHOLDS_MEV = (0.0, 1e-3, 1e-2, 0.1, 0.5)


def per_event(e):
    """Means over events of the plane count, plane span and cells per plane above each threshold ([E, P, C] MeV)."""
    out = {}
    for thr in THRESHOLDS_MEV:
        hit = e > thr
        pl = hit.any(axis=2)                                           # [E, P]
        npl = pl.sum(1)
        idx = np.arange(e.shape[1])
        lo = np.where(pl, idx, e.shape[1]).min(1)
        hi = np.where(pl, idx, -1).max(1)
        span = np.where(npl > 0, hi - lo + 1, 0)
        cpp = hit.sum((1, 2)) / np.maximum(npl, 1)
        out[f"{thr:g}"] = {"nplanes": float(npl.mean()), "span": float(span.mean()), "cells_per_plane": float(cpp.mean()),
                           "ncells": float(hit.sum((1, 2)).mean())}
    return out


def main(argv=None) -> int:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from dataclasses import replace
    from novafastsim_detsim import config, deposits, particles, sim

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--description", type=Path, required=True)
    ap.add_argument("--fls", type=Path, nargs="+", required=True)
    ap.add_argument("--hepevt", type=Path, nargs="+", required=True)
    ap.add_argument("--chunk-ids", type=int, nargs="+", required=True)
    ap.add_argument("--params", type=Path, nargs="*", default=[])
    ap.add_argument("--max-events", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--batch", type=int, default=25)
    a = ap.parse_args(argv)
    det, params = config.load_description(a.description)
    det, fits = D.apply_fit(det, params, a.params)
    det = replace(det, settings=replace(det.settings, track_stoch=True))
    P, C = det.geometry.n_planes, det.geometry.n_cells

    stock, parts_l, n_ev = [], [], 0
    for cid, fp, hp in zip(a.chunk_ids, a.fls, a.hepevt):
        if cid < 10 or n_ev >= a.max_events:
            continue
        f = dict(np.load(fp))
        p = particles.from_hepevt(Path(hp).read_text())
        k = f["ev_evt"].astype(int) - 1
        s = D.selected({x: f[x] for x in f if x.startswith("ev_")})
        rows = np.flatnonzero(s)[: a.max_events - n_ev]
        s2 = np.zeros_like(s)
        s2[rows] = True
        for row in rows:
            sel = (f["fls_row"] == row) & (f["fls_plane"] < P)
            e = np.zeros((P, C))
            np.add.at(e, (f["fls_plane"][sel], f["fls_cell"][sel]), f["fls_edep"][sel] * 1000.0)
            stock.append(e)
        parts_l.append(jax.tree_util.tree_map(lambda x: np.asarray(x)[k][s2], p))
        n_ev += len(rows)
    parts = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *parts_l)
    n = np.asarray(parts.pdg).shape[0]
    print(f"{n} events", flush=True)

    pp = config.to_device(params, jnp.float64)
    tab = sim.tables(jnp.float64)

    def variants(pr, pa, key):
        """Per-cell scintillator deposits of each part of one draw (keys as in sampled_from_particles)."""
        k_sh, k_tr, k_mi = jax.random.split(key, 3)
        tr, michel = deposits.stepped_tracks(det, pr, tab, pa, k_tr)
        mi = []                                                        # unflattened [N, ...] parts
        if det.settings.subcritical_tracks:                            # MU1b: sub-critical Michels are tracks
            k_mi, k_mt = jax.random.split(k_mi)
            mi.append(deposits.stepped_tracks(det, pr, tab, michel, k_mt)[0])
        mi += deposits._sampled_showers(det, pr, michel, k_mi, tab)
        sh = deposits._sampled_showers(det, pr, pa, k_sh, tab)
        out = {"tracks": deposits._flatten(tr, *sh), "michel": deposits._flatten(*mi),
               "full": deposits._flatten(tr, *sh, *mi)}
        for name, over in (("tracks_no_ms", {"track_ms_scale": 0.0}), ("tracks_no_xi", {"track_xi_scale": 0.0})):
            q = dict(pr)
            q.update({kk: jnp.asarray(v, jnp.float64) for kk, v in over.items()})
            out[name] = deposits._flatten(deposits.stepped_tracks(det, q, tab, pa, k_tr)[0], *sh)
        out["straight"] = deposits._flatten(deposits.track_segments(det, pr, tab, pa), *sh)
        res = {kk: sim.accumulate(det, pr, v).edep for kk, v in out.items()}
        res["n_michel"] = jnp.sum(michel.mask)
        return res

    run = jax.jit(jax.vmap(lambda pa, kk: variants(pp, pa, kk)))
    key = jax.random.PRNGKey(a.seed)
    acc = {}
    for i in range(0, n, a.batch):
        sl = np.arange(i, min(i + a.batch, n))
        sub = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x)[sl], jnp.float64)
                                     if np.issubdtype(np.asarray(x).dtype, np.floating) else jnp.asarray(np.asarray(x)[sl]), parts)
        r = run(sub, jax.random.split(jax.random.fold_in(key, i), len(sl)))
        for kk, v in r.items():
            acc.setdefault(kk, []).append(np.asarray(v, np.float64))
    acc = {kk: np.concatenate(v) for kk, v in acc.items()}
    n_mi = acc.pop("n_michel")
    m_ev = n_mi > 0
    rec = {"post_hoc": True, "study": "MU1b" if det.settings.subcritical_tracks else "MU1", "fits": fits, "events": int(n), "seed": a.seed,
           "michel_fraction": float(m_ev.mean()),
           "stock": per_event(np.array(stock)),
           **{kk: per_event(v) for kk, v in acc.items()},
           "michel_only_events_with_a_michel": per_event(acc["michel"][m_ev]) if m_ev.any() else None,
           "edep_quantiles_mev": {kk: np.quantile(v[v > 0], [0.01, 0.1, 0.5]).tolist()
                                  for kk, v in (("stock", np.array(stock)), ("full", acc["full"]),
                                                ("michel", acc["michel"]), ("tracks", acc["tracks"]))}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
