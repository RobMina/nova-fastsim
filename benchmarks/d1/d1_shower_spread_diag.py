"""Post-hoc diagnostic: how stock and detsim spread the D1 electrons' energy over cells, in bins of true energy.

    python benchmarks/d1/d1_shower_spread_diag.py OUT.json --description ND.json --stock CHUNK.npz ... --hepevt CHUNK.txt ...
        --chunk-ids ID ... --params FIT.json ... [--split train] [--max-events 1500] [--batch 25] [--seed 7]

Per event, from per-cell visible (Birks) energy: cells and planes with any energy, cells above 1 MeV, the cell-energy
spectrum (cells per event and share of the visible energy in log bins), the lateral spread (per plane the energy-weighted
RMS of the cell index around the plane's energy-weighted centroid, averaged over planes with energy weights) and the
halo (share of each plane's energy more than two cells from its centroid). Detsim: one sampled draw (float64) of the
deposits, also split by segment kind (the mean shower, the stochastic pieces, tracks) to say which part makes the cells.
Stock: the per-cell FLS EdepBirks. Default split train (chunks 0-9). No readout is simulated. Collaboration data: write
OUT.json to a private area.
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
import d1_l2 as L  # noqa: E402

E_BINS = ((0.0, 500.0), (500.0, 1000.0), (1000.0, 2000.0), (2000.0, 5000.0))    # true energy, MeV
CELL_EDGES = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, np.inf])  # cell visible energy, MeV


def event_obs(v):
    """Observables of one event's per-cell visible energy [P, C] (MeV)."""
    tot = v.sum()
    out = {"visible_mev": tot, "cells_any": int((v > 1e-6).sum()), "cells_above_1mev": int((v > 1.0).sum()),
           "planes_any": int((v.sum(1) > 1e-6).sum())}
    pe = v.sum(1)
    c = np.arange(v.shape[1])
    cen = np.where(pe > 0, (v * c).sum(1) / np.where(pe > 0, pe, 1.0), 0.0)
    var = np.where(pe > 0, (v * (c[None, :] - cen[:, None]) ** 2).sum(1) / np.where(pe > 0, pe, 1.0), 0.0)
    out["lateral_rms_cells"] = float((pe * np.sqrt(var)).sum() / tot) if tot > 0 else np.nan
    far = np.abs(c[None, :] - cen[:, None]) > 2.0
    out["halo_share"] = float((v * far).sum() / tot) if tot > 0 else np.nan
    k = np.clip(np.searchsorted(CELL_EDGES, v[v > 1e-6], side="right") - 1, 0, len(CELL_EDGES) - 2)
    out["cells_by_mev"] = np.bincount(k, minlength=len(CELL_EDGES) - 1)
    out["mev_by_mev"] = np.bincount(k, v[v > 1e-6], minlength=len(CELL_EDGES) - 1)
    return out


def summarise(obs, e_true):
    res = {}
    for lo, hi in E_BINS:
        m = (e_true >= lo) & (e_true < hi)
        sel = [o for o, keep in zip(obs, m) if keep]
        if not sel:
            continue
        r = {k: float(np.nanmean([o[k] for o in sel]))
             for k in ("visible_mev", "cells_any", "cells_above_1mev", "planes_any", "lateral_rms_cells", "halo_share")}
        r["events"] = len(sel)
        cb = np.mean([o["cells_by_mev"] for o in sel], 0)
        mb = np.sum([o["mev_by_mev"] for o in sel], 0)
        r["cells_per_event_by_cell_mev"] = cb.tolist()
        r["visible_share_by_cell_mev"] = (mb / mb.sum()).tolist()
        res[f"{lo:g}-{hi:g}"] = r
    return res


def main(argv=None) -> int:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from novafastsim_detsim import config, deposits, sim
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--description", type=Path, required=True)
    ap.add_argument("--stock", type=Path, nargs="+", required=True)
    ap.add_argument("--hepevt", type=Path, nargs="+", required=True)
    ap.add_argument("--chunk-ids", type=int, nargs="+", required=True)
    ap.add_argument("--params", type=Path, nargs="*", default=[])
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--max-events", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    det, params = config.load_description(a.description)
    det, fits = D.apply_fit(det, params, a.params)
    g = det.geometry
    P = g.n_planes
    stock, parts = L.load(a, a.split)

    s_obs, e_true = [], []
    for d, rows in stock:
        for row in rows:
            if len(s_obs) >= a.max_events:
                break
            _, ev = D.stock_cells(d, row, P, g.n_cells)
            s_obs.append(event_obs(ev))
            e_true.append(d["ev_eE"][row] * 1000.0)
    n = len(s_obs)
    e_true = np.asarray(e_true)
    parts = jax.tree_util.tree_map(lambda x: np.asarray(x)[:n], parts)

    p = config.to_device(params, jnp.float64)
    tabs = sim.tables(jnp.float64)
    kinds = {"mean_shower": deposits.SHOWER, "pieces": deposits.PIECE, "tracks": deposits.TRACK}

    @jax.jit
    def one(pp, key):
        seg = deposits.sampled_from_particles(det, p, tabs, pp, key)
        tot = sim.accumulate(det, p, seg).evis
        comp = [sim.accumulate(det, p, seg._replace(mask=seg.mask & (seg.kind == k))).evis for k in kinds.values()]
        return tot, jnp.stack(comp)

    key = jax.random.PRNGKey(a.seed)
    d_obs, c_obs = [], {k: [] for k in kinds}
    for i in range(0, n, a.batch):
        sl = np.arange(i, min(i + a.batch, n))
        sub = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x)[sl]), parts)
        keys = jax.random.split(jax.random.fold_in(key, i), len(sl))
        tot, comp = jax.vmap(one)(sub, keys)
        tot, comp = np.asarray(tot), np.asarray(comp)
        for k in range(len(sl)):
            d_obs.append(event_obs(tot[k]))
            for j, name in enumerate(kinds):
                c_obs[name].append(event_obs(comp[k, j]))
    res = {"post_hoc": True, "split": a.split, "events": n, "fits": [f["file"] for f in fits],
           "cell_mev_edges": CELL_EDGES.tolist(), "stock": summarise(s_obs, e_true), "detsim": summarise(d_obs, e_true),
           "detsim_by_kind": {k: summarise(v, e_true) for k, v in c_obs.items()}}
    a.out.write_text(json.dumps(res, indent=1))
    for b in res["stock"]:
        s, t = res["stock"][b], res["detsim"][b]
        print(f"== E {b} MeV, {s['events']} events")
        for k in ("visible_mev", "cells_any", "cells_above_1mev", "planes_any", "lateral_rms_cells", "halo_share"):
            parts_ = "  ".join(f"{nm} {res['detsim_by_kind'][nm][b][k]:.3g}" for nm in kinds)
            print(f"   {k:18s} stock {s[k]:8.3f}  detsim {t[k]:8.3f}  ratio {t[k] / s[k]:.3f}   [{parts_}]")
        print("   cells/event by cell MeV  stock  " + " ".join(f"{x:6.2f}" for x in s["cells_per_event_by_cell_mev"]))
        print("                            detsim " + " ".join(f"{x:6.2f}" for x in t["cells_per_event_by_cell_mev"]))
        print("   energy share by cell MeV stock  " + " ".join(f"{x:6.3f}" for x in s["visible_share_by_cell_mev"]))
        print("                            detsim " + " ".join(f"{x:6.3f}" for x in t["visible_share_by_cell_mev"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
