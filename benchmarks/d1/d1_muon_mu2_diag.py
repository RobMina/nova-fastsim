"""POST-HOC diagnostic after study MU1b (not a declared test): which particles make stock's extra planes and light?

    python benchmarks/d1/d1_muon_mu2_diag.py OUT.json --description ND_MC.json --fls CHUNK_fls.npz ...
        --hepevt CHUNK.txt ... --chunk-ids ID ... --params FIT.json ... [--max-events 2000] [--seed 41]

After MU1b, detsim's muon events are about 2 planes short of stock and carry about 4 % more scintillator energy. This
splits stock's FLS deposits by the depositing particle (muon, electron, hadron or nucleus, other) and by time (prompt,
or more than 500 ns after the event's first deposit, as in level 1), and detsim's MU1b draw into its muon tracks and
its Michel part. For each class it reports the mean scintillator energy per event, the planes it touches, and the
planes only it touches (planes no muon deposit reaches), split by muon charge. float64 only. ``--params`` must carry
the MU1b settings (muon_subcritical_criteria.json). Collaboration data: point OUT.json at a private area.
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

LATE_NS = 500.0
P_BINS_MEV = ((150.0, 300.0), (300.0, 500.0), (500.0, 800.0), (800.0, 1300.0), (1300.0, 2700.0))


def stock_class(pdg, late):
    """Class name per deposit: mu, e_prompt, e_late, had_prompt, had_late, other."""
    a = np.abs(pdg)
    base = np.where(a == 13, "mu", np.where(a == 11, "e", np.where((a == 2212) | (a == 211) | (a == 321) | (a > 1000000000),
                                                                   "had", "other")))
    return np.where((base == "e") | (base == "had"), np.char.add(base, np.where(late, "_late", "_prompt")), base)


def summarise(events, names):
    """events: per event {class: [P] energy per plane}, with 'mu' (or 'tracks') the muon. Means over events."""
    out = {}
    for c in names:
        e_c = np.array([ev[c].sum() for ev in events])
        pl_c = [ev[c] > 0 for ev in events]
        mu_key = "mu" if "mu" in events[0] else "tracks"
        pl_mu = [ev[mu_key] > 0 for ev in events]
        only = np.array([(a & ~b).sum() for a, b in zip(pl_c, pl_mu)])
        out[c] = {"edep_mev": float(e_c.mean()), "planes": float(np.mean([p.sum() for p in pl_c])),
                  "planes_without_muon": float(only.mean()), "events_with_any": float(np.mean(e_c > 0))}
    tot = [sum(ev[c] for c in names) for ev in events]
    pl = np.array([(t > 0).sum() for t in tot])
    first_last = []
    for ev in events:
        mu_key = "mu" if "mu" in ev else "tracks"
        p = np.flatnonzero(ev[mu_key] > 0)
        first_last.append((p[0], p[-1]) if len(p) else (0, -1))
    fl = np.array(first_last)
    out["all"] = {"edep_mev": float(np.mean([t.sum() for t in tot])), "planes": float(pl.mean())}
    out["muon_span"] = float(np.mean(fl[:, 1] - fl[:, 0] + 1))
    return out


def residual_profile(events, keys, cosz, n_res=30):
    """Stopping muons: per plane counted back from the muon's last plane along its travel (0 = last), the mean energy
    over events times |cos theta_z| (MeV per plane depth; a plane the muon skips counts 0) and the fraction of events
    whose muon touches that plane, for the classes ``keys`` (the first is the muon). Also the per-event total."""
    e_r = np.zeros((len(events), n_res))
    hit_r = np.zeros((len(events), n_res))
    span = np.zeros(len(events), int)
    for j, (ev, c) in enumerate(zip(events, cosz)):
        e = sum(ev[k] for k in keys)
        p = np.flatnonzero(ev[keys[0]] > 0)
        if not len(p):
            continue
        end = p[-1] if c >= 0 else p[0]
        sgn = 1 if c >= 0 else -1
        span[j] = p[-1] - p[0] + 1
        for r in range(n_res):
            q = end - sgn * r
            if 0 <= q < len(e) and (p[0] <= q <= p[-1]):
                e_r[j, r] = e[q] * abs(c)
                hit_r[j, r] = ev[keys[0]][q] > 0
    reach = span[:, None] > np.arange(n_res)[None, :]                 # the track spans that plane
    with np.errstate(invalid="ignore"):
        mean = np.where(reach.sum(0) > 0, (e_r * reach).sum(0) / np.maximum(reach.sum(0), 1), np.nan)
        frac = np.where(reach.sum(0) > 0, (hit_r * reach).sum(0) / np.maximum(reach.sum(0), 1), np.nan)
    return {"mean_mev_x_cos": [None if np.isnan(x) else float(x) for x in mean],
            "touched_fraction": [None if np.isnan(x) else float(x) for x in frac],
            "events_reaching": [int(x) for x in reach.sum(0)],
            "total_mev_mean": float(np.mean([sum(ev[k].sum() for k in keys) for ev in events])),
            "span_mean": float(span.mean())}


def per_plane(events, keys, cosz, n_main, edge=2):
    """Mean energy per muon-crossed plane times |cos theta_z| (MeV per plane depth), over the planes the muon touches,
    in the main detector and the catcher, for the track's interior (``edge`` planes in from each end) and its last
    ``edge`` planes. ``keys``: the classes summed (the first is the muon)."""
    acc = {k: [] for k in ("main_interior", "catcher_interior", "last_planes")}
    for ev, c in zip(events, cosz):
        e = sum(ev[k] for k in keys)
        p = np.flatnonzero(ev[keys[0]] > 0)
        if len(p) < 2 * edge + 1:
            continue
        inner, last = p[edge:-edge], p[-edge:]
        acc["main_interior"] += list(e[inner[inner < n_main]] * abs(c))
        acc["catcher_interior"] += list(e[inner[inner >= n_main]] * abs(c))
        acc["last_planes"] += list(e[last] * abs(c))
    return {k: {"mean_mev": float(np.mean(v)) if v else None, "median_mev": float(np.median(v)) if v else None,
                "n": len(v)} for k, v in acc.items()}


def main(argv=None) -> int:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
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
    if not (det.settings.track_stoch and det.settings.subcritical_tracks):
        raise SystemExit("needs the MU1b settings (track_stoch and subcritical_tracks) in --params")
    P = det.geometry.n_planes
    names = ("mu", "e_prompt", "e_late", "had_prompt", "had_late", "other")

    stock, charge, cosz, other_pdg, parts_l, n_ev = [], [], [], {}, [], 0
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
            t = f["fls_t"][sel]
            cl = stock_class(f["fls_pdg"][sel], t - t.min() > LATE_NS if sel.any() else np.zeros(0, bool))
            ev = {}
            for c in names:
                e = np.zeros(P)
                m = cl == c
                np.add.at(e, f["fls_plane"][sel][m], f["fls_edep"][sel][m] * 1000.0)
                ev[c] = e
            stock.append(ev)
            for q, w in zip(*np.unique(f["fls_pdg"][sel][cl == "other"], return_counts=True)):
                other_pdg[int(q)] = other_pdg.get(int(q), 0) + int(w)
            pm = np.array([f["ev_epx"][row], f["ev_epy"][row], f["ev_epz"][row]], np.float64)
            cosz.append(pm[2] / np.linalg.norm(pm))
            charge.append(int(np.sign(-f["ev_pdg"][row])))              # mu- (13) -> -1, mu+ (-13) -> +1
        parts_l.append(jax.tree_util.tree_map(lambda x: np.asarray(x)[k][s2], p))
        n_ev += len(rows)
    parts = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *parts_l)
    n = np.asarray(parts.pdg).shape[0]
    charge, cosz = np.array(charge), np.array(cosz)
    n_main = int(np.sum(np.asarray(det.geometry.plane_z) < 1290.0)) if det.geometry.plane_z is not None else P
    print(f"{n} events", flush=True)

    pp = config.to_device(params, jnp.float64)
    tab = sim.tables(jnp.float64)

    mu2 = det.settings.n_delta > 0 or det.settings.n_brem > 0
    dparts = ("tracks", "michel", "delta", "photon") if mu2 else ("tracks", "michel")

    def split(pr, pa, key):
        """The draw split as in sampled_from_particles: muon tracks (with any primary showers), the Michel part and,
        with the MU2 settings, the delta-ray and photon-electron parts."""
        k_sh, k_tr, k_mi = jax.random.split(key, 3)
        if mu2:
            parts = deposits._secondaries(det, pr, tab, pa, key)
            acc = {kk: sim.accumulate(det, pr, deposits._flatten(*v)) if v else None for kk, v in parts.items()}
            rt = acc["primary"]
            seg, _, dl, _ = deposits._step(det, pr, tab, pa, k_tr, delta=det.settings.n_delta > 0,
                                           brem=det.settings.n_brem > 0)        # same key: the primary tracks
            loss = jnp.sum(seg.edep * seg.mask)
            if dl is not None:
                pd = jnp.sqrt(jnp.sum(dl.momentum ** 2, -1))
                loss = loss + jnp.sum(jnp.where(dl.mask, jnp.sqrt(pd * pd + deposits.ME_MEV ** 2) - deposits.ME_MEV, 0.0))
            zero = jnp.zeros(det.geometry.n_planes, pa.vertex.dtype)
            out = {"tracks": rt.edep.sum(-1), "track_loss": loss,
                   **{kk: (acc[kk].edep.sum(-1) if acc[kk] is not None else zero) for kk in ("michel", "delta", "photon")}}
        else:
            tr, michel = deposits.stepped_tracks(det, pr, tab, pa, k_tr)
            k_mi, k_mt = jax.random.split(k_mi)
            mi = [deposits.stepped_tracks(det, pr, tab, michel, k_mt)[0], *deposits._sampled_showers(det, pr, michel, k_mi, tab)]
            sh = deposits._sampled_showers(det, pr, pa, k_sh, tab)
            rt, rm = sim.accumulate(det, pr, deposits._flatten(tr, *sh)), sim.accumulate(det, pr, deposits._flatten(*mi))
            out = {"tracks": rt.edep.sum(-1), "michel": rm.edep.sum(-1), "track_loss": jnp.sum(tr.edep * tr.mask)}
        out.update({f"tracks_{k}": rt.diag[k] for k in ("e_scint", "e_inert", "e_absorber", "e_outside")})
        return out

    run = jax.jit(jax.vmap(lambda pa, kk: split(pp, pa, kk)))
    key = jax.random.PRNGKey(a.seed)
    det_ev = []
    for i in range(0, n, a.batch):
        sl = np.arange(i, min(i + a.batch, n))
        sub = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x)[sl], jnp.float64)
                                     if np.issubdtype(np.asarray(x).dtype, np.floating) else jnp.asarray(np.asarray(x)[sl]), parts)
        r = {kk: np.asarray(v, np.float64) for kk, v in run(sub, jax.random.split(jax.random.fold_in(key, i), len(sl))).items()}
        det_ev += [{kk: r[kk][j] for kk in r} for j in range(len(sl))]
    t_kin = np.array([float(np.sqrt(np.sum(np.asarray(parts.momentum, np.float64)[i, 0] ** 2) + mu ** 2) - mu)
                      for i, mu in enumerate(L2.mass_mev(np.asarray(parts.pdg)[:, 0]))])
    loss = np.array([ev.pop("track_loss") for ev in det_ev])
    dd = {k: np.array([ev.pop(f"tracks_{k}") for ev in det_ev]) for k in ("e_scint", "e_inert", "e_absorber", "e_outside")}
    stopped = loss > t_kin - 1e-3                                       # detsim's track lost all its kinetic energy
    main_only = np.array([not (ev["tracks"][n_main:] > 0).any() for ev in det_ev])

    rec = {"post_hoc": True, "study": "MU2" if mu2 else "after MU1b", "fits": fits, "events": int(n), "seed": a.seed, "late_ns": LATE_NS}
    for lab, m in (("all", np.ones(n, bool)), ("mu_plus", charge > 0), ("mu_minus", charge < 0)):
        idx = np.flatnonzero(m)
        rec[lab] = {"events": int(len(idx)),
                    "stock": summarise([stock[i] for i in idx], names),
                    "detsim": summarise([det_ev[i] for i in idx], dparts),
                    "per_plane": {"stock_mu": per_plane([stock[i] for i in idx], ("mu",), cosz[idx], n_main),
                                  "stock_mu_e_prompt_other": per_plane([stock[i] for i in idx], ("mu", "e_prompt", "other"),
                                                                       cosz[idx], n_main),
                                  "detsim_tracks": per_plane([det_ev[i] for i in idx], ("tracks",), cosz[idx], n_main)}}
    rec["n_main_planes"] = n_main
    pmag = np.linalg.norm(np.asarray(parts.momentum, np.float64)[:, 0], axis=-1)
    dk = ("tracks", "delta") if mu2 else ("tracks",)
    sel = np.flatnonzero(stopped & main_only & (np.abs(cosz) > 0.6))   # forward stopping muons in the main detector
    rec["residual_range_stopping"] = {
        "selection": "detsim track stopped, no catcher deposit, |cos theta_z| > 0.6", "events": int(len(sel)),
        "stock_mu": residual_profile([stock[i] for i in sel], ("mu",), cosz[sel]),
        "stock_prompt": residual_profile([stock[i] for i in sel], ("mu", "e_prompt", "other"), cosz[sel]),
        "detsim_tracks": residual_profile([det_ev[i] for i in sel], ("tracks",), cosz[sel]),
        "detsim_" + "_".join(dk): residual_profile([det_ev[i] for i in sel], dk, cosz[sel])}
    rec["per_plane_vs_momentum_mev"] = {}
    for lo, hi in P_BINS_MEV:
        idx = np.flatnonzero((pmag >= lo) & (pmag < hi))
        rec["per_plane_vs_momentum_mev"][f"{lo:g}-{hi:g}"] = {
            "events": int(len(idx)),
            "stock_prompt": per_plane([stock[i] for i in idx], ("mu", "e_prompt", "other"), cosz[idx], n_main)["main_interior"],
            "detsim_" + "_".join(dk): per_plane([det_ev[i] for i in idx], dk, cosz[idx], n_main)["main_interior"]}
    for lab, m in (("stopped", stopped), ("stopped_main_only", stopped & main_only), ("exiting", ~stopped)):
        idx = np.flatnonzero(m)
        st = lambda keys: float(np.mean([sum(stock[i][k].sum() for k in keys) / t_kin[i] for i in idx]))
        rec[f"closure_{lab}"] = {
            "events": int(len(idx)), "t_kin_mean": float(t_kin[idx].mean()),
            "stock_prompt_scint_over_T": st(("mu", "e_prompt", "other", "had_prompt")),
            "stock_mu_scint_over_T": st(("mu",)),
            "stock_all_scint_over_T": st(names),
            "detsim_tracks_scint_over_T": float(np.mean(dd["e_scint"][idx] / t_kin[idx])),
            "detsim_tracks_inert_over_T": float(np.mean(dd["e_inert"][idx] / t_kin[idx])),
            "detsim_tracks_absorber_over_T": float(np.mean(dd["e_absorber"][idx] / t_kin[idx])),
            "detsim_tracks_outside_over_T": float(np.mean(dd["e_outside"][idx] / t_kin[idx])),
            "detsim_track_loss_over_T": float(np.mean(loss[idx] / t_kin[idx])),
            "detsim_all_scint_over_T": float(np.mean([sum(det_ev[i][kk].sum() for kk in dparts) / t_kin[i]
                                                     for i in idx]))}
    rec["other_pdg_deposit_counts"] = dict(sorted(other_pdg.items(), key=lambda kv: -kv[1])[:10])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
