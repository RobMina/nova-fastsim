"""Post-hoc diagnostic: where detsim's light per event differs from stock's, factor by factor (D1 electrons).

    python benchmarks/d1/d1_light_budget_diag.py OUT.json --description ND.json --stock CHUNK.npz ... --hepevt CHUNK.txt ...
        --chunk-ids ID ... --params FIT.json ... [--split train] [--max-events 1500] [--batch 50] [--seed 7]

Signal PE per true energy is split as (visible energy in all cells / E) x (visible energy in signal-hit cells / visible
energy in all cells) x (signal PE / visible energy in signal-hit cells), per arm and as detsim / stock ratios; the last
factor is also given in bins of hit ADC (saturation), of distance to the readout and of the hit's visible energy
(threshold), with each bin's share of the visible energy. Stock: visible energy is FLS EdepBirks (all cells) and the
BackTracker true Birks energy of signal hits; detsim: one sampled draw (float64), visible energy after quenching, signal
hits above threshold with visible energy. Default split train (chunks 0-9), so a model chosen from it can be tested on
chunks 10-19. Collaboration data: write OUT.json to a private area.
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

ADC_EDGES = np.array([0.0, 500.0, 1000.0, 2000.0, 3000.0, 3400.0, np.inf])
DIST_EDGES = np.arange(0.0, 400.0 + 1e-9, 40.0)
E_EDGES = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, np.inf])


def binned(h, col, edges):
    """Per bin: share of the visible energy, PE / visible MeV."""
    b = np.clip(np.searchsorted(edges, h[:, col], side="right") - 1, 0, len(edges) - 2)
    tot = h[:, 2].sum()
    out = []
    for k in range(len(edges) - 1):
        m = b == k
        e = h[m, 2].sum()
        out.append({"lo": float(edges[k]), "hi": float(edges[k + 1]), "hits": int(m.sum()),
                    "mev_share": float(e / tot), "pe_per_mev": float(h[m, 1].sum() / e) if e > 0 else None})
    return out


def stock_arm(stock, geo, n_planes, max_events):
    hits, evs = [], []
    k = 0
    for d, rows in stock:
        for row in rows:
            if k >= max_events:
                break
            s = (d["hit_row"] == row) & (d["hit_plane"] < n_planes)
            sig = s & (d["hit_true_e"] > 0)
            pl, vw = d["hit_plane"][sig], d["hit_view"][sig].astype(int)
            vtx = np.array([d["ev_vx"][row], d["ev_vy"][row], d["ev_vz"][row]])
            mom = np.array([d["ev_epx"][row], d["ev_epy"][row], d["ev_epz"][row]])
            w = L.axis_w(vtx, mom, geo["z"][pl], vw)
            hits.append(np.c_[np.full(sig.sum(), k), d["hit_pe"][sig], d["hit_true_e_birks"][sig] * 1000.0,
                              L.distance(geo, pl, vw, w), d["hit_adc"][sig]])
            dm = (d["dep_row"] == row) & (d["dep_plane"] < n_planes)
            evs.append((d["dep_edep_birks"][dm].sum() * 1000.0, d["ev_eE"][row] * 1000.0))
            k += 1
    return np.concatenate(hits), np.array(evs)


def detsim_arm(det, params, parts, geo, batch, seed, n, dtype="float64"):
    import jax
    import jax.numpy as jnp
    from novafastsim_detsim import config, sim
    dt = jnp.dtype(dtype)
    p = config.to_device(params, dt)
    key = jax.random.PRNGKey(seed)
    P, C = det.geometry.n_planes, det.geometry.n_cells
    planes = np.repeat(np.arange(P), C).reshape(P, C)
    hits, evs = [], []
    for i in range(0, n, batch):
        sl = np.arange(i, min(i + batch, n))
        sub = jax.tree_util.tree_map(lambda a: jnp.asarray(np.asarray(a)[sl], dt)
                                     if np.issubdtype(np.asarray(a).dtype, np.floating) else jnp.asarray(np.asarray(a)[sl]), parts)
        r, h = sim.sampled_batch(det, p, sub, jax.random.fold_in(key, i))
        evis, pe, adc, hit = (np.asarray(x, np.float64) for x in (r.evis, h.pe, h.adc, h.hit))
        hit = hit.astype(bool)
        vtx, mom = np.asarray(sub.vertex, np.float64)[:, 0], np.asarray(sub.momentum, np.float64)[:, 0]
        for k, ev in enumerate(sl):
            sig = hit[k] & (evis[k] > 0)
            pl = planes[sig]
            vw = geo["view"][pl]
            w = L.axis_w(vtx[k], mom[k], geo["z"][pl], vw)
            hits.append(np.c_[np.full(sig.sum(), ev), pe[k][sig], evis[k][sig], L.distance(geo, pl, vw, w), adc[k][sig]])
            m = float(L.mass_mev(np.asarray(sub.pdg)[k, 0]))
            evs.append((evis[k].sum(), float(np.sqrt(np.sum(mom[k] ** 2) + m ** 2))))
    return np.concatenate(hits), np.array(evs)


def budget(h, evs):
    n = len(evs)
    ev = h[:, 0].astype(int)
    pe_sig = np.bincount(ev, h[:, 1], minlength=n)
    e_sig = np.bincount(ev, h[:, 2], minlength=n)
    e_all, e_true = evs[:, 0], evs[:, 1]
    f = {"visible_all_over_E": e_all.sum() / e_true.sum(), "signal_share_of_visible": e_sig.sum() / e_all.sum(),
         "pe_per_signal_visible_mev": pe_sig.sum() / e_sig.sum(), "pe_per_E_mev": pe_sig.sum() / e_true.sum(),
         "hits_per_event": len(h) / n, "events": n,
         # per-event means (each event weighted equally, as the level-2 sig_pe_frac histogram does)
         "event_mean_pe_per_E": np.mean(pe_sig / e_true), "event_mean_visible_all_over_E": np.mean(e_all / e_true),
         "event_mean_signal_share": np.mean(e_sig / np.maximum(e_all, 1e-30))}
    for lo, hi in ((0.0, 500.0), (500.0, 1000.0), (1000.0, 2000.0), (2000.0, 5000.0)):
        m = (e_true >= lo) & (e_true < hi)
        f[f"pe_per_E_{lo:g}-{hi:g}MeV"] = pe_sig[m].sum() / e_true[m].sum()
        f[f"visible_over_E_{lo:g}-{hi:g}MeV"] = e_all[m].sum() / e_true[m].sum()
        f[f"signal_share_{lo:g}-{hi:g}MeV"] = e_sig[m].sum() / e_all[m].sum()
        f[f"pe_per_signal_visible_{lo:g}-{hi:g}MeV"] = pe_sig[m].sum() / e_sig[m].sum()
        hm = m[ev]
        f[f"hits_per_event_{lo:g}-{hi:g}MeV"] = hm.sum() / max(m.sum(), 1)
        f[f"mev_per_hit_{lo:g}-{hi:g}MeV"] = h[hm, 2].sum() / max(hm.sum(), 1)
    return {k: float(v) for k, v in f.items()}


def main(argv=None) -> int:
    import jax
    jax.config.update("jax_enable_x64", True)
    from novafastsim_detsim import config
    from novafastsim_detsim.geometry import layout
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--description", type=Path, required=True)
    ap.add_argument("--stock", type=Path, nargs="+", required=True)
    ap.add_argument("--hepevt", type=Path, nargs="+", required=True)
    ap.add_argument("--chunk-ids", type=int, nargs="+", required=True)
    ap.add_argument("--params", type=Path, nargs="*", default=[])
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--max-events", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    det, params = config.load_description(a.description)
    det, fits = D.apply_fit(det, params, a.params)
    g = det.geometry
    lay = layout(det, jax.numpy.float64)
    geo = {"z": np.asarray(lay.z_lo) + 0.5 * g.cell_depth, "view": np.asarray(lay.view), "wc": np.asarray(lay.w_centre),
           "length": 2.0 * np.asarray(lay.half_len), "readout": g.readout_end}
    stock, parts = L.load(a, a.split)
    hs, es = stock_arm(stock, geo, g.n_planes, a.max_events)
    n = len(es)
    parts = jax.tree_util.tree_map(lambda x: np.asarray(x)[:n], parts)
    hd, ed = detsim_arm(det, params, parts, geo, a.batch, a.seed, n)
    if not np.allclose(es[:, 1], ed[:, 1], rtol=1e-4):
        raise SystemExit("stock and detsim events are not the same")
    bs, bd = budget(hs, es), budget(hd, ed)
    res = {"post_hoc": True, "split": a.split, "events": n, "fits": [f["file"] for f in fits],
           "stock": bs, "detsim": bd, "ratio": {k: bd[k] / bs[k] for k in bs if k != "events"}}
    for name, col, edges in (("by_adc", 4, ADC_EDGES), ("by_distance_cm", 3, DIST_EDGES), ("by_hit_visible_mev", 2, E_EDGES)):
        res[name] = {"stock": binned(hs, col, edges), "detsim": binned(hd, col, edges)}
    a.out.write_text(json.dumps(res, indent=1))
    D.save_per_event(a.out.with_suffix(".per_event.npz"), stock_hits=hs, stock_events=es, detsim_hits=hd, detsim_events=ed)
    print(json.dumps({k: res[k] for k in ("events", "stock", "detsim", "ratio")}, indent=1))
    for name in ("by_adc", "by_distance_cm", "by_hit_visible_mev"):
        print(name)
        for s, d in zip(res[name]["stock"], res[name]["detsim"]):
            f = lambda x: "  -  " if x is None else f"{x:7.3f}"
            print(f"  {s['lo']:7g}-{s['hi']:<7g} share stock {s['mev_share']:.4f} detsim {d['mev_share']:.4f}   "
                  f"PE/MeV stock {f(s['pe_per_mev'])} detsim {f(d['pe_per_mev'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
