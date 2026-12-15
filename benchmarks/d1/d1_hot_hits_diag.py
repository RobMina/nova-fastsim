"""Post-hoc diagnostic: is detsim's low light per visible MeV in its hot hits a response or a distribution effect?

    python benchmarks/d1/d1_hot_hits_diag.py OUT.json --description ND.json --stock CHUNK.npz ... --hepevt CHUNK.txt ...
        --chunk-ids ID ... --params FIT.json ... [--split train] [--max-events 1500] [--batch 50] [--seed 7]

The signal hits of d1_light_budget_diag.py (same events, same visible energy and PE per hit, the same detsim draw) are
binned in the hit's visible energy (log bins) and its distance to the readout. With s_b a bin's share of the signal
visible energy and r_b its PE per visible MeV, the light per visible MeV is R = sum s_b r_b, and

    R_detsim - R_stock = sum_b (s_detsim - s_stock) r_stock  +  sum_b s_detsim (r_detsim - r_stock)

exactly: the first term is the distribution of the visible energy over hit energies and distances (detsim's shares at
stock's response), the second the response at a fixed hit energy and distance. A bin empty in one arm takes the other
arm's r (the identity holds for any value; the share of each arm's energy in such bins is reported). The split is
given overall and in bins of the true energy. Per hit-energy bin (distances merged): hits per event, energy share and
PE per visible MeV of both arms; and for the hits in the light budget's top ADC bin (ADC >= 3400), quantiles of their
visible energy and their mean PE. Detsim in both floats (one draw each, the same keys). Collaboration data: write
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
import d1_light_budget_diag as B  # noqa: E402

# columns of a hit array (d1_light_budget_diag): event, PE, visible MeV, distance to the readout (cm), ADC
EV, PE, MEV, DIST, ADC = range(5)
MEV_EDGES = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, np.inf])
DIST_EDGES = B.DIST_EDGES
E_BINS = ((0.0, 500.0), (500.0, 1000.0), (1000.0, 2000.0), (2000.0, 5000.0),
          (5000.0, 6000.0), (6000.0, 8000.0), (8000.0, np.inf))   # above 6 GeV a shower outgrows n_stoch 256
ADC_TOP = 3400.0
QUANTILES = (0.25, 0.5, 0.75, 0.9)


def cells(h, mev_edges=MEV_EDGES, dist_edges=DIST_EDGES):
    """Per (hit-energy, distance) bin: visible MeV and PE, flattened."""
    nm, nd = len(mev_edges) - 1, len(dist_edges) - 1
    bm = np.clip(np.searchsorted(mev_edges, h[:, MEV], side="right") - 1, 0, nm - 1)
    bd = np.clip(np.searchsorted(dist_edges, h[:, DIST], side="right") - 1, 0, nd - 1)
    k = bm * nd + bd
    return np.bincount(k, h[:, MEV], minlength=nm * nd), np.bincount(k, h[:, PE], minlength=nm * nd)


def split(hs, hd, **kw):
    """R per arm and the exact distribution / response split of R_detsim - R_stock (both as fractions of R_stock)."""
    es, ps = cells(hs, **kw)
    ed, pd = cells(hd, **kw)
    ss, sd = es / es.sum(), ed / ed.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        rs, rd = ps / es, pd / ed
    only_s, only_d = (es > 0) & (ed == 0), (ed > 0) & (es == 0)
    rs = np.where(es > 0, rs, np.where(ed > 0, rd, 0.0))
    rd = np.where(ed > 0, rd, rs)
    R_s, R_d = float(np.sum(ss * rs)), float(np.sum(sd * rd))
    dist, resp = float(np.sum((sd - ss) * rs)), float(np.sum(sd * (rd - rs)))
    return {"R_stock": R_s, "R_detsim": R_d, "ratio": R_d / R_s, "distribution": dist / R_s,
            "response": resp / R_s, "closure": (R_d - R_s - dist - resp) / R_s,
            "stock_share_without_detsim": float(ss[only_s].sum()),
            "detsim_share_without_stock": float(sd[only_d].sum())}


def by_hit_energy(h, n_events, edges=MEV_EDGES):
    b = np.clip(np.searchsorted(edges, h[:, MEV], side="right") - 1, 0, len(edges) - 2)
    tot = h[:, MEV].sum()
    out = []
    for k in range(len(edges) - 1):
        m = b == k
        e = h[m, MEV].sum()
        out.append({"lo": float(edges[k]), "hi": float(edges[k + 1]), "hits_per_event": float(m.sum() / n_events),
                    "mev_share": float(e / tot), "pe_per_mev": float(h[m, PE].sum() / e) if e > 0 else None,
                    "mean_distance_cm": float(h[m, DIST].mean()) if m.any() else None})
    return out


def top_adc(h, n_events, top=ADC_TOP):
    m = h[:, ADC] >= top
    if not m.any():
        return {"hits_per_event": 0.0}
    q = np.quantile(h[m, MEV], QUANTILES)
    return {"hits_per_event": float(m.sum() / n_events), "mean_pe": float(h[m, PE].mean()),
            "mean_visible_mev": float(h[m, MEV].mean()),
            "pe_per_mev": float(h[m, PE].sum() / h[m, MEV].sum()),
            "visible_mev_quantiles": {f"q{int(100 * p)}": float(v) for p, v in zip(QUANTILES, q)},
            "lowest_visible_mev": float(h[m, MEV].min())}


def summarise(hs, es, hd, ed):
    n = len(es)
    r = {"all": split(hs, hd)}
    for lo, hi in E_BINS:
        ks = np.flatnonzero((es[:, 1] >= lo) & (es[:, 1] < hi))
        if len(ks) == 0:
            continue
        r[f"{lo:g}-{hi:g}MeV"] = split(hs[np.isin(hs[:, EV], ks)], hd[np.isin(hd[:, EV], ks)])
        r[f"{lo:g}-{hi:g}MeV"]["events"] = int(len(ks))
    binned = sum(v["events"] for k, v in r.items() if k != "all")
    if binned != n:
        raise ValueError(f"{n - binned} events outside the true-energy bins")
    return {"split": r, "by_hit_visible_mev": {"stock": by_hit_energy(hs, n), "detsim": by_hit_energy(hd, n)},
            "top_adc": {"stock": top_adc(hs, n), "detsim": top_adc(hd, n)}}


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
    hs, es = B.stock_arm(stock, geo, g.n_planes, a.max_events)
    n = len(es)
    parts = jax.tree_util.tree_map(lambda x: np.asarray(x)[:n], parts)
    res = {"post_hoc": True, "split": a.split, "events": n, "fits": [f["file"] for f in fits], "dtypes": {}}
    per_event = {"stock_hits": hs, "stock_events": es}
    for dt in L.DTYPES:
        hd, ed = B.detsim_arm(det, params, parts, geo, a.batch, a.seed, n, dtype=dt)
        if not np.allclose(es[:, 1], ed[:, 1], rtol=1e-4):
            raise SystemExit("stock and detsim events are not the same")
        s = summarise(hs, es, hd, ed)
        if abs(s["split"]["all"]["closure"]) > 1e-9:
            raise SystemExit(f"distribution + response does not close ({dt})")
        res["dtypes"][dt] = s
        per_event.update({f"{dt}_hits": hd, f"{dt}_events": ed})
    a.out.write_text(json.dumps(res, indent=1))
    D.save_per_event(a.out.with_suffix(".per_event.npz"), **per_event)
    for dt, s in res["dtypes"].items():
        print(dt)
        for k, v in s["split"].items():
            print(f"  {k:>14}  R ratio {v['ratio']:.4f}  distribution {v['distribution']:+.4f}  "
                  f"response {v['response']:+.4f}  (unmatched shares {v['stock_share_without_detsim']:.4f} / "
                  f"{v['detsim_share_without_stock']:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
