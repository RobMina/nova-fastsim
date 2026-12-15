"""Post-hoc diagnostic: what sets stock's event-to-event Birks ratio (EdepBirks / Edep) of the D1 electrons.

    python benchmarks/d1/d1_birks_spread_diag.py OUT.json --fls CHUNK_fls.npz ... --chunk-ids ID ...

Train chunks (ids 0-9) only, so that a model chosen from it can still be tested on chunks 10-19. Uses the per-step
FLS records (particle, Edep, EdepBirks, step length) of the events that criteria.json selects, and reports:
the per-event Birks ratio (mean, sd, quantiles) of all deposits, of electrons, positrons and photon-attributed
deposits only, and of hadrons (protons, nuclei, pions); the event's hadronic energy fraction and its correlation with
the Birks ratio; the ratio in bins of true energy; and, for the electromagnetic deposits, the energy-weighted visible
fraction in bins of step dE/dx (Edep / step length), which says how much of the quenching comes from slow particles.
No simulation is run. The numbers are collaboration simulation results: write OUT.json to a private area.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from d1_compare import selected  # noqa: E402

EM = (11, -11, 22)
DEDX_EDGES = np.array([0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0, 20.0, 50.0, np.inf])   # MeV / cm
E_EDGES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0])                                       # GeV


def summary(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    q = np.quantile(x, [0.01, 0.1, 0.5, 0.9, 0.99])
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std()),
            **{f"q{p}": float(v) for p, v in zip((1, 10, 50, 90, 99), q)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--fls", type=Path, nargs="+", required=True)
    ap.add_argument("--chunk-ids", type=int, nargs="+", required=True)
    a = ap.parse_args(argv)
    if len(a.fls) != len(a.chunk_ids) or any(c >= 10 for c in a.chunk_ids):
        raise SystemExit("train chunks (ids 0-9) only, one id per file")
    ev = {k: [] for k in ("e_true", "all", "em", "had", "had_frac", "em_frac_slow")}
    dedx_e = np.zeros(len(DEDX_EDGES) - 1)
    dedx_v = np.zeros(len(DEDX_EDGES) - 1)
    for path in a.fls:
        f = dict(np.load(path))
        rows = np.flatnonzero(selected(f))
        order = np.argsort(f["fls_row"], kind="stable")
        fr = f["fls_row"][order]
        for r in rows:
            s = order[np.searchsorted(fr, r, "left"):np.searchsorted(fr, r, "right")]
            e, v = f["fls_edep"][s].astype(float) * 1e3, f["fls_edep_birks"][s].astype(float) * 1e3          # GeV -> MeV
            pdg, ln = f["fls_pdg"][s], f["fls_len"][s].astype(float)
            if e.sum() <= 0:
                continue
            em = np.isin(pdg, EM)
            had = ~em & ~np.isin(pdg, (13, -13))
            ev["e_true"].append(f["ev_eE"][r])
            ev["all"].append(v.sum() / e.sum())
            ev["em"].append(v[em].sum() / e[em].sum() if e[em].sum() > 0 else np.nan)
            ev["had"].append(v[had].sum() / e[had].sum() if e[had].sum() > 0 else np.nan)
            ev["had_frac"].append(e[had].sum() / e.sum())
            dd = np.where(ln > 0, e / np.where(ln > 0, ln, 1.0), np.inf)       # MeV / cm (FLS step lengths in cm)
            k = np.clip(np.searchsorted(DEDX_EDGES, dd[em], side="right") - 1, 0, len(DEDX_EDGES) - 2)
            np.add.at(dedx_e, k, e[em])
            np.add.at(dedx_v, k, v[em])
            ev["em_frac_slow"].append(e[em][dd[em] > 4.0].sum() / max(e[em].sum(), 1e-30))
    A = {k: np.asarray(x, float) for k, x in ev.items()}
    hf = A["had_frac"]
    res = {
        "post_hoc": True, "chunks": a.chunk_ids, "events": int(len(A["all"])),
        "birks_all": summary(A["all"]), "birks_em": summary(A["em"]), "birks_had": summary(A["had"]),
        "had_frac": summary(hf), "events_with_had_over_1pct": float(np.mean(hf > 0.01)),
        "corr_birks_all_vs_had_frac": float(np.corrcoef(A["all"], hf)[0, 1]),
        "birks_all_without_had_events": summary(A["all"][hf <= 0.01]),
        "birks_all_with_had_events": summary(A["all"][hf > 0.01]),
        "em_frac_above_4_mev_cm": summary(A["em_frac_slow"]),
        "corr_birks_em_vs_slow_frac": float(np.corrcoef(np.nan_to_num(A["em"]), A["em_frac_slow"])[0, 1]),
        "by_true_energy_gev": {f"{lo:g}-{hi:g}": {"all": summary(A["all"][(A["e_true"] >= lo) & (A["e_true"] < hi)]),
                                                   "em": summary(A["em"][(A["e_true"] >= lo) & (A["e_true"] < hi)])}
                               for lo, hi in zip(E_EDGES[:-1], E_EDGES[1:])},
        "em_by_step_dedx_mev_cm": [{"lo": float(lo), "hi": float(hi), "energy_frac": float(de / dedx_e.sum()),
                                    "visible_frac": float(dv / de) if de > 0 else None}
                                   for lo, hi, de, dv in zip(DEDX_EDGES[:-1], DEDX_EDGES[1:], dedx_e, dedx_v)],
    }
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
