"""D1 muon arm, level 1 (benchmarks/d1/muon_physics_criteria.json): stock FLS deposits against detsim's sampled
deposits on the same muons.

    python benchmarks/d1/d1_muon_l1.py OUT_DIR --description ND_MC.json --fls CHUNK_fls.npz ... --hepevt CHUNK.txt ...
        --chunk-ids ID ... --params FIT.json ... [--seed 41] [--batch 25] [--criteria CRITERIA.json]

Test chunks (ids 10-19). ``--fls`` files carry the primary truth (d1_truth_from_hepevt.py). Writes the hep-simbench
reference/submission trees for workflow D1-MU-L1, scores.json and record.json. Collaboration data: point OUT_DIR at a
private area.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d1_compare as D  # noqa: E402
import d1_l2 as L2  # noqa: E402

CRIT = HERE / "muon_physics_criteria.json"
DTYPES = ("float32", "float64")
H = {"escint_frac": (0.0, 1.2, 40), "ncells": (0.0, 300.0, 50), "nplanes": (0.0, 250.0, 50),
     "cells_per_plane": (1.0, 5.0, 40), "late_frac": (0.0, 0.3, 30)}
LATE_NS, CELL_MEV = 500.0, 0.5


def observables(edep_pc, t_pc, t_kin):
    """Per event, from per-cell scintillator energy (MeV) and per-cell time (ns)."""
    tot = edep_pc.sum()
    hit = edep_pc > 0
    planes = np.flatnonzero(hit.any(axis=1))
    t0 = t_pc[hit].min() if hit.any() else 0.0
    late = edep_pc[hit & (t_pc - t0 > LATE_NS)].sum()
    return {"escint_frac": tot / t_kin, "ncells": int((edep_pc > CELL_MEV).sum()), "nplanes": int(len(planes)),
            "cells_per_plane": float(hit.sum() / max(len(planes), 1)), "late_frac": late / tot if tot > 0 else 0.0}


def hists(obs):
    return {"hists": {k: D.counts([o[k] for o in obs], *H[k]) for k in H}}


def main(argv=None) -> int:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hepsimbench.score import score
    from novafastsim_detsim import config, particles, sim

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--description", type=Path, required=True)
    ap.add_argument("--fls", type=Path, nargs="+", required=True)
    ap.add_argument("--hepevt", type=Path, nargs="+", required=True)
    ap.add_argument("--chunk-ids", type=int, nargs="+", required=True)
    ap.add_argument("--params", type=Path, nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--criteria", type=Path, default=CRIT, help="the study's criteria file (its sha256 is recorded)")
    a = ap.parse_args(argv)
    det, params = config.load_description(a.description)
    det, fits = D.apply_fit(det, params, a.params)
    P, C = det.geometry.n_planes, det.geometry.n_cells
    stock_obs, parts_l = [], []
    for cid, fp, hp in zip(a.chunk_ids, a.fls, a.hepevt):
        if cid < 10:
            continue
        f = dict(np.load(fp))
        p = particles.from_hepevt(Path(hp).read_text())
        k = f["ev_evt"].astype(int) - 1
        s = D.selected({x: f[x] for x in f if x.startswith("ev_")})
        m = L2.mass_mev(f["ev_pdg"])
        for row in np.flatnonzero(s):
            sel = (f["fls_row"] == row) & (f["fls_plane"] < P)
            e, tw, w = np.zeros((P, C)), np.zeros((P, C)), np.zeros((P, C))
            pl, ce, ed = f["fls_plane"][sel], f["fls_cell"][sel], f["fls_edep"][sel] * 1000.0
            np.add.at(e, (pl, ce), ed)
            np.add.at(tw, (pl, ce), ed * f["fls_t"][sel])
            t = np.where(e > 0, tw / np.maximum(e, 1e-30), 0.0)
            stock_obs.append(observables(e, t, f["ev_eE"][row] * 1000.0 - m[row]))
        parts_l.append(jax.tree_util.tree_map(lambda x: np.asarray(x)[k][s], p))
    parts = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *parts_l)
    n = np.asarray(parts.pdg).shape[0]
    ref = a.out / "reference" / "D1-MU-L1"
    (ref / "stock").mkdir(parents=True, exist_ok=True)
    (ref / "stock" / "hists.json").write_text(json.dumps(hists(stock_obs)))
    D.save_per_event(ref / "stock" / "per_event.npz", stock_obs)
    (ref / "reference.json").write_text(json.dumps({"stock_rate_per_slot": None, "mode": "same_events", "split": "test",
                                                    "boundary": "HepEVT muon -> per-cell scintillator deposits"}))
    for dt in DTYPES:
        pp = config.to_device(params, getattr(jnp, dt))
        key = jax.random.PRNGKey(a.seed)
        obs = []
        for i in range(0, n, a.batch):
            sl = np.arange(i, min(i + a.batch, n))
            sub = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x)[sl], getattr(jnp, dt))
                                         if np.issubdtype(np.asarray(x).dtype, np.floating) else jnp.asarray(np.asarray(x)[sl]), parts)
            r = sim.sampled_deposits_batch(det, pp, sub, jax.random.fold_in(key, i))
            ed, tm = np.asarray(r.edep, np.float64), np.asarray(r.time, np.float64)
            mom = np.asarray(sub.momentum, np.float64)[:, 0]
            m = L2.mass_mev(np.asarray(sub.pdg)[:, 0])
            for j in range(len(sl)):
                tk = float(np.sqrt(np.sum(mom[j] ** 2) + m[j] ** 2) - m[j])
                obs.append(observables(ed[j], tm[j], tk))
        sub_dir = a.out / "submission" / "D1-MU-L1" / dt
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "hists.json").write_text(json.dumps(hists(obs)))
        D.save_per_event(sub_dir / "per_event.npz", obs)
    res = score(a.out / "submission", a.out / "reference")
    (a.out / "scores.json").write_text(json.dumps(res, indent=1, default=float))
    rec = {"criteria": a.criteria.name, "criteria_sha256": hashlib.sha256(a.criteria.read_bytes()).hexdigest(),
           "fits": fits, "events": int(n),
           "settings": {k: getattr(det.settings, k) for k in ("track_stoch", "n_stoch", "subcritical_tracks",
                                                                "shower_containment", "shower_r_cap", "n_delta",
                                                                "delta_tcut", "n_brem", "brem_kmin", "secondary_steps",
                                                                "secondary_step", "photon_steps", "photon_step")}, "seed": a.seed,
           "means": {k: {"stock": float(np.mean([o[k] for o in stock_obs]))} for k in H},
           "L1": {dt: {h["hist"]: {x: h[x] for x in ("chi2ndf", "ndf", "p", "flag")} for h in r_["hists"]}
                  for dt, r_ in res["workflows"]["D1-MU-L1"].items()}}
    (a.out / "record.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
