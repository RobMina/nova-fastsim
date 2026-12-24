"""Post-hoc diagnostic: is detsim's low light per visible MeV in its hot hits a response or a distribution effect?

    python benchmarks/d1/d1_hot_hits_diag.py OUT.json --description ND.json --stock CHUNK.npz ... --hepevt CHUNK.txt ...
        --chunk-ids ID ... --params FIT.json ... [--split train] [--max-events 1500] [--batch 50] [--seed 7]

The signal hits of d1_light_budget_diag.py (same events, same visible energy and PE per hit, the same detsim draw) are
split with ``hepsimbench.split`` (stock the reference, detsim the candidate), binned in the hit's visible energy (log
bins) and its distance to the readout. With s_b a bin's share of the signal visible energy and r_b its PE per visible
MeV, the light per visible MeV is R = sum s_b r_b, and

    R_detsim - R_stock = sum_b (s_detsim - s_stock) r_stock  +  sum_b s_detsim (r_detsim - r_stock)

exactly: the first term is the distribution of the visible energy over hit energies and distances (detsim's shares at
stock's response), the second the response at a fixed hit energy and distance. The split is given overall and in
strata of the true energy, with delete-one-event jackknife errors (an event leaves both arms) and the paired total
light and energy ratios. Per hit-energy bin (distances merged): hits per event, energy share and PE per visible MeV of
both arms; and for the hits in the light budget's top ADC bin (ADC >= 3400), quantiles of their visible energy and
their mean PE. Detsim in both floats (one draw each, the same keys). Collaboration data: write OUT.json to a private
area.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from hepsimbench import split as HS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d1_compare as D  # noqa: E402
import d1_l2 as L  # noqa: E402
import d1_light_budget_diag as B  # noqa: E402

# columns of a hit array (d1_light_budget_diag): event, PE, visible MeV, distance to the readout (cm), ADC
EV, PE, MEV, DIST, ADC = range(5)
MEV_EDGES = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, np.inf])
DIST_EDGES = B.DIST_EDGES
BINS = {"energy": MEV_EDGES, "distance": DIST_EDGES}
# true-energy strata (MeV); above 6 GeV a shower outgrows n_stoch 256
E_EDGES = np.array([0.0, 500.0, 1000.0, 2000.0, 5000.0, 6000.0, 8000.0, np.inf])
ADC_TOP = 3400.0


def hits(h) -> dict:
    """A D1 hit array as hepsimbench.split hits: energy = visible MeV, light = PE."""
    return {"event": h[:, EV].astype(np.int64), "energy": h[:, MEV], "light": h[:, PE], "distance": h[:, DIST],
            "adc": h[:, ADC]}


def summarise(hs, es, hd, ed, errors: bool = True) -> dict:
    """hepsimbench.split.summarise of the two arms: the split overall and per true-energy stratum ("lo-hi" in MeV),
    the per-hit-energy tables ("by_bin") and the top-ADC hits ("tail"); "ref" is stock and "cand" detsim.

    es, ed: event rows (visible MeV, true MeV), row i = event i of the hits; both arms are the same events."""
    n = len(es)
    if len(ed) != n:
        raise ValueError("stock and detsim have different event counts")
    return HS.summarise(hits(hs), hits(hd), BINS, strata=(np.arange(n), es[:, 1], E_EDGES),
                        per_bin=("energy", MEV_EDGES), tail_cut=("adc", ADC_TOP), n_events=n, errors=errors)


def _fmt(x) -> str:
    return "-" if x is None else f"{x:.4f}"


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
        closure = s["split"]["all"]["closure"]
        if closure is None or abs(closure) > 1e-9:
            raise SystemExit(f"distribution + response does not close ({dt})")
        res["dtypes"][dt] = s
        per_event.update({f"{dt}_hits": hd, f"{dt}_events": ed})
    a.out.write_text(json.dumps(res, indent=1))
    D.save_per_event(a.out.with_suffix(".per_event.npz"), **per_event)
    for dt, s in res["dtypes"].items():
        print(dt)
        for k, v in s["split"].items():
            if "ratio" not in v:
                print(f"  {k:>14}  {v.get('status')}")
                continue
            se = {t: v.get(f"{t}_se") for t in ("ratio", "distribution", "response")}
            print(f"  {k:>14}  R ratio {_fmt(v['ratio'])} +- {_fmt(se['ratio'])}  distribution "
                  f"{_fmt(v['distribution'])} +- {_fmt(se['distribution'])}  response {_fmt(v['response'])} +- "
                  f"{_fmt(se['response'])}  (unmatched shares {_fmt(v['ref_share_without_cand'])} / "
                  f"{_fmt(v['cand_share_without_ref'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
