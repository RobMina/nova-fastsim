"""Post-hoc diagnostic (after study MU2k): where the D1 electrons' soft cells sit, in stock and in detsim.

    python benchmarks/d1/d1_soft_cells_diag.py OUT.json --description ND.json --stock CHUNK.npz ...
        --hepevt CHUNK.txt ... --chunk-ids ID ... --params FIT.json ... [--split train] [--max-events 1500]
        [--batch 25] [--seed 7]

Stock records only the energy per cell, not the particle that left it, so the cells are placed by geometry. Per cell
with a deposit above 1e-6 MeV (MeV in scintillator, the fit's cell-spectrum quantity): its transverse distance from the
electron's straight axis in its plane's view (in cell pitches), its plane's offset from the vertex plane, and whether it
is isolated (no cell with 0.1 MeV or more among the two either side in its plane and the three nearest in the planes of
its view either side). Counts per event in classes of cell energy, summed over the transverse and the longitudinal bins,
in bins of true energy. Detsim: one sampled draw (float64), also split by source (the primary track, the mean shower,
the stochastic pieces, the electrons of the transported shower photons, Michel electrons, delta rays with their
showers, the electrons of the bremsstrahlung photons); the split is checked to add up to the draw.
Stock: the per-cell FLS Edep. No readout is simulated. Collaboration data: write OUT.json to a private area.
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

E_BINS = ((0.0, 500.0), (500.0, 1000.0), (1000.0, 2000.0), (2000.0, 5000.0))   # true energy, MeV
MEV_EDGES = np.array([1e-6, 0.1, 0.3, 1.0, 3.0, np.inf])                          # cell Edep classes, MeV
MEV_NAMES = ("lt0.1", "0.1-0.3", "0.3-1", "1-3", "ge3")
DU_EDGES = np.array([0.0, 1.5, 3.5, 7.5, 15.5, 31.5, np.inf])                      # |transverse| in cell pitches
DP_EDGES = np.array([-np.inf, 0.0, 10.0, 20.0, 40.0, 80.0, np.inf])               # plane offset from the vertex


def axis_du(vtx, mom, u_centres, z, view, pitch):
    """``[P, C]`` transverse distance (cell pitches) of every cell centre from the straight axis through ``vtx``
    along ``mom``, in its plane's view (view 0 measures x, view 1 y; a near-transverse axis is held at the vertex)."""
    d = mom / np.linalg.norm(mom)
    t = np.where(np.abs(d[2]) > 0.05, (z - vtx[2]) / np.where(np.abs(d[2]) > 0.05, d[2], 1.0), 0.0)
    ua = np.where(view == 0, vtx[0] + t * d[0], vtx[1] + t * d[1])
    return (u_centres - ua[:, None]) / pitch


def isolated(e, thr=0.1):
    """``[P, C]`` True where a cell has a deposit and none of its neighbours has ``thr`` MeV or more: cells c-2..c+2
    of its plane and c-1..c+1 of the planes p-2 and p+2 (the same view). The threshold keeps detsim's smooth mean
    shower, which leaves traces in many cells, from counting as neighbours."""
    P, C = e.shape
    on = np.pad(e >= thr, 2)
    nb = np.zeros((P, C), bool)
    for dp, dcs in ((0, (-2, -1, 1, 2)), (-2, (-1, 0, 1)), (2, (-1, 0, 1))):
        for dc in dcs:
            nb |= on[2 + dp:2 + dp + P, 2 + dc:2 + dc + C]
    return (e > MEV_EDGES[0]) & ~nb


def event_maps(e, du, dplane):
    """Counts and energy of one event's cells: ``mev_du`` and ``mev_dp`` [classes, bins], ``iso`` [classes] and
    ``energy`` [classes] (MeV); cells below the first class edge are not counted."""
    m = e > MEV_EDGES[0]
    k = np.searchsorted(MEV_EDGES, e[m], side="right") - 1
    a = np.searchsorted(DU_EDGES, np.abs(du[m]), side="right") - 1
    b = np.searchsorted(DP_EDGES, dplane[m], side="right") - 1
    nk = len(MEV_NAMES)
    out = {"mev_du": np.zeros((nk, len(DU_EDGES) - 1)), "mev_dp": np.zeros((nk, len(DP_EDGES) - 1))}
    np.add.at(out["mev_du"], (k, a), 1.0)
    np.add.at(out["mev_dp"], (k, b), 1.0)
    out["iso"] = np.bincount(k, isolated(e)[m].astype(float), minlength=nk)
    out["energy"] = np.bincount(k, e[m], minlength=nk)
    hot = e > 10.0                          # sanity: the axis runs through the core
    out["core"] = np.array([np.sum(e[hot] * np.abs(du[hot])), np.sum(e[hot])])
    return out


def summarise(maps, e_true):
    res = {}
    for lo, hi in E_BINS:
        sel = [o for o, et in zip(maps, e_true) if lo <= et < hi]
        if not sel:
            continue
        r = {k: np.mean([o[k] for o in sel], 0) for k in ("mev_du", "mev_dp", "iso", "energy", "core")}
        n = r["mev_du"].sum(1)
        c = r.pop("core")
        r = {k: v.tolist() for k, v in r.items()}
        r["core_mean_abs_du"] = float(c[0] / c[1]) if c[1] > 0 else float("nan")
        r["cells"] = n.tolist()
        r["iso_frac"] = (np.asarray(r["iso"]) / np.where(n > 0, n, 1.0)).tolist()
        r["events"] = len(sel)
        res[f"{lo:g}-{hi:g}"] = r
    return res


def main(argv=None) -> int:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from novafastsim_detsim import config, deposits, geometry, sim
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
    st = det.settings
    if not (st.track_stoch and (st.n_delta > 0 or st.n_brem > 0) and st.n_stoch > 0 and st.n_shower_photons > 0):
        raise SystemExit("the source split assumes the MU2 electron path: stepped tracks with delta rays or photons, "
                         "the stochastic tier and transported shower photons")
    g = det.geometry
    P, C = g.n_planes, g.n_cells
    u_c, z_c, view = (np.asarray(x, np.float64) for x in geometry.cell_centres(det, jnp.float64))
    pe_edges = np.asarray(geometry.layout(det, jnp.float64).plane_edges, np.float64)
    stock, parts = L.load(a, a.split)

    s_maps, e_true, du_l, dp_l = [], [], [], []
    for d, rows in stock:
        for row in rows:
            if len(s_maps) >= a.max_events:
                break
            ed, _ = D.stock_cells(d, row, P, C)
            vtx = np.array([d["ev_vx"][row], d["ev_vy"][row], d["ev_vz"][row]])
            mom = np.array([d["ev_epx"][row], d["ev_epy"][row], d["ev_epz"][row]])
            du = axis_du(vtx, mom, u_c, z_c, view, g.cell_pitch)
            dp = np.broadcast_to((np.arange(P) - int(D.plane_of(vtx[2], pe_edges)))[:, None], (P, C))
            s_maps.append(event_maps(ed, du, dp))
            du_l.append(du)
            dp_l.append(dp)
            e_true.append(d["ev_eE"][row] * 1000.0)
    n = len(s_maps)
    e_true = np.asarray(e_true)
    parts = jax.tree_util.tree_map(lambda x: np.asarray(x)[:n], parts)

    p = config.to_device(params, jnp.float64)
    tabs = sim.tables(jnp.float64)
    sources = ("track", "mean_shower", "pieces", "shower_photon_e", "michel", "delta", "brem_photon_e")

    @jax.jit
    def one(pp, key):
        total = sim.accumulate(det, p, deposits.sampled_from_particles(det, p, tabs, pp, key)).edep
        sec = deposits._secondaries(det, p, tabs, pp, key)          # the same draw, keyed by origin
        tr, smooth, pieces, ph_e = sec["primary"]
        groups = ([tr], [smooth], [pieces], [ph_e], sec["michel"], sec["delta"], sec["photon"])
        return total, [sim.accumulate(det, p, deposits._flatten(*g)).edep if g else None for g in groups]

    key = jax.random.PRNGKey(a.seed)
    d_maps, c_maps, worst = [], {k: [] for k in sources}, 0.0
    for i in range(0, n, a.batch):
        sl = np.arange(i, min(i + a.batch, n))
        sub = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x)[sl]), parts)
        keys = jax.random.split(jax.random.fold_in(key, i), len(sl))
        tot, comp = jax.vmap(one)(sub, keys)
        tot = np.asarray(tot)
        comp = [None if c is None else np.asarray(c) for c in comp]
        worst = max(worst, float(np.max(np.abs(sum(c for c in comp if c is not None) - tot))))
        for k, j in enumerate(sl):
            d_maps.append(event_maps(tot[k], du_l[j], dp_l[j]))
            for name, c in zip(sources, comp):
                c_maps[name].append(event_maps(np.zeros((P, C)) if c is None else c[k], du_l[j], dp_l[j]))
    if worst > 1e-6:
        raise SystemExit(f"the sources do not add up to the draw: max |difference| {worst:.3g} MeV")

    res = {"post_hoc": True, "split": a.split, "events": n, "fits": [f["file"] for f in fits],
           "mev_classes": MEV_NAMES, "du_edges_pitch": DU_EDGES.tolist(), "dplane_edges": DP_EDGES.tolist(),
           "sources_sum_max_abs_diff_mev": worst,
           "stock": summarise(s_maps, e_true), "detsim": summarise(d_maps, e_true),
           "detsim_by_source": {k: summarise(v, e_true) for k, v in c_maps.items()}}
    a.out.write_text(json.dumps(res, indent=1))
    soft = slice(1, 4)
    for b in res["stock"]:
        S, T = res["stock"][b], res["detsim"][b]
        print(f"== E {b} MeV, {S['events']} events; core |du| (cells above 10 MeV, energy-weighted) stock "
              f"{S['core_mean_abs_du']:.2f} detsim {T['core_mean_abs_du']:.2f}; soft cells (0.1-3 MeV) per event")
        for key_, edges, lab in (("mev_du", DU_EDGES, "|du| pitches"), ("mev_dp", DP_EDGES, "planes from vertex")):
            print(f"   by {lab}: " + "  ".join(f"[{lo:g},{hi:g})" for lo, hi in zip(edges[:-1], edges[1:])))
            for name, R in (("stock", S), ("detsim", T),
                            *((s, res["detsim_by_source"][s][b]) for s in sources)):
                print(f"     {name:17s}" + " ".join(f"{x:8.2f}" for x in np.asarray(R[key_])[soft].sum(0)))
        print("   cells per event by class " + " ".join(f"{c:>8s}" for c in MEV_NAMES))
        for name, R in (("stock", S), ("detsim", T), *((s, res["detsim_by_source"][s][b]) for s in sources)):
            print(f"     {name:17s} n   " + " ".join(f"{x:8.2f}" for x in R["cells"]))
            print(f"     {'':17s} iso " + " ".join(f"{x:8.3f}" for x in R["iso_frac"]))
    print(f"sources add up to the draw within {worst:.2g} MeV")
    return 0


if __name__ == "__main__":
    sys.exit(main())
