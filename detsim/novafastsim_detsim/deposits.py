"""Primary particles to energy-deposit segments: expected (mean) models, differentiable in the kinematics.

- Charged tracks (mu, pi, K, p): straight line, mean continuous loss from the range table, column density
  ``rho_stop`` inside the plane mixture (the geometry's region boxes), ``rho_abs * stop_abs`` inside absorber boxes
  and none elsewhere. No multiple scattering or hadronic interactions.
- Electromagnetic showers (e+-, photon): gamma-distribution longitudinal profile (Longo-Sestili form, t_max =
  ln(E/E_c) + C + ``shower_tmax_shift`` with C = -0.5 for electrons and +0.5 for photons) and a two-component radial
  profile of the Grindhammer-Peters form, both in units of the mixture's X0 and Moliere radius; integrated by a fixed
  quadrature whose node positions and weights move smoothly with energy, vertex and direction. An electron's own
  ionisation before the shower develops (the "head") is a uniform on-axis deposit of E_c per X0 over the first
  ``head_x0`` radiation lengths, taken from the shower's energy. ``lat_core`` and ``lat_tail`` scale the two radial
  widths and ``lat_pcore`` the core fraction; all four extras are neutral at their defaults (0, 0, 1, 1, 1).
  With ``Settings.lat_pcore_hinge`` E_h > 0 the core fraction of a shower of energy E is further multiplied by
  ``(max(E, E_h) / E_h) ** lat_pcore_slope``: showers below E_h are unchanged, and a slope of 0 changes nothing
  (study MU2q).

Every particle yields ``n_track`` track segments and ``n_long * 2 n_rad * n_phi`` shower segments; the ones its
model does not use carry zero energy, so shapes are fixed.
"""

from __future__ import annotations

import numbers
from dataclasses import replace
from statistics import NormalDist
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammainc

from .config import C_LIGHT, Detector
from .geometry import length_in
from .particles import Particles, mass_of, model_of, species_index
from .ranges import ELECTRON_COLLISION_ROW

TRACK, SHOWER, PIECE = 0, 1, 2     # PIECE: stochastic pieces with Settings.quench_own_dedx (study MU2f)
ME_MEV = 0.51099895
MICHEL_EMAX = 52.83                                   # MeV, endpoint of the Michel spectrum (electron mass neglected)
MICHEL_MEAN = 0.7 * MICHEL_EMAX                       # MeV, mean of 2 x^2 (3 - 2 x)
_MICHEL_X = np.linspace(0.0, 1.0, 1025)
_MICHEL_CDF = 2.0 * _MICHEL_X ** 3 - _MICHEL_X ** 4   # CDF of 2 x^2 (3 - 2 x) on [0, 1]
TAU_MU_PLUS, TAU_MU_MIX, TAU_MU_ABS = 2197.0, 2026.0, 206.0   # ns: free mu+, mu- in carbon-like and iron
MOYAL_MEAN = 0.5772156649 + 0.6931471805599453   # mean of -ln Z^2, Z standard normal (a Python float: weak type)
DELTA_ZA = 0.57034                 # Z/A of the scintillator-equivalent column density (ranges.CH2)
DELTA_K_ZA = 0.1535 * DELTA_ZA     # MeV cm^2 / g: K/2 Z/A of the free-electron (delta-ray) spectrum
N_AVOGADRO = 6.02214076e23
TWO_PI_RE2 = 2.0 * np.pi * 2.8179403262e-13 ** 2   # cm^2, 2 pi r_e^2
SHOWER_SLOTS = 2                   # MU2: super-critical secondaries per track that get a shower


class Segments(NamedTuple):
    p0: object     # [S, 3] cm
    p1: object     # [S, 3] cm
    edep: object   # [S] MeV deposited along the segment (inside the envelope)
    t0: object     # [S] ns
    t1: object     # [S] ns
    kind: object   # [S] TRACK, SHOWER or PIECE
    mask: object   # [S] bool


def _unit(v):
    sq = jnp.sum(v * v, axis=-1, keepdims=True)
    pos = sq > 0
    n = jnp.sqrt(jnp.where(pos, sq, 1.0))
    return jnp.where(pos, v / n, jnp.array([0.0, 0.0, 1.0], v.dtype)), jnp.where(pos, n, 0.0)[..., 0]


def _subcritical(det: Detector, params, p: Particles):
    """``[N]`` electrons and positrons below the critical energy, when ``Settings.subcritical_tracks``."""
    if not det.settings.subcritical_tracks:
        return jnp.zeros(p.pdg.shape, bool)
    m = mass_of(p.pdg, p.vertex.dtype)
    _, pmag = _unit(p.momentum)
    return (jnp.abs(p.pdg) == 11) & (jnp.sqrt(pmag * pmag + m * m) - m < params["ec"])


def _track_use(det: Detector, params, p: Particles):
    """``[N]`` particles that deposit as charged tracks."""
    return ((model_of(p.pdg) == 2) | _subcritical(det, params, p)) & p.mask


def track_segments(det: Detector, params, tables, p: Particles, scale=None) -> Segments:
    """``[N, n_track]`` segments of mean continuous loss for every particle (zero energy for non-tracks); ``scale``
    ``[N]`` multiplies each particle's deposits."""
    s_ = det.settings
    dt = p.vertex.dtype
    T_tab, R_tab = (jnp.asarray(t, dt) for t in tables)
    sp = species_index(p.pdg)
    m = mass_of(p.pdg, dt)
    d, pmag = _unit(p.momentum)
    E = jnp.sqrt(pmag * pmag + m * m)
    T0 = E - m
    R0 = jax.vmap(jnp.interp)(T0, T_tab[sp], R_tab[sp])
    s = jnp.arange(s_.n_track + 1, dtype=dt) * s_.track_step                  # [n+1]
    g = det.geometry
    v = p.vertex[:, None, :]
    dd = d[:, None, :]
    in_mix = length_in(g.region_boxes(), v, dd, 0.0, s[None, :])                 # [N, n+1] cm (d is unit)
    in_abs = length_in(g.absorbers, v, dd, 0.0, s[None, :])
    X = params["rho_stop"] * in_mix + params["rho_abs"] * params["stop_abs"] * in_abs
    R = jnp.maximum(R0[:, None] - X, 0.0)
    T = jax.vmap(jnp.interp)(R, R_tab[sp], T_tab[sp])
    edep = T[:, :-1] - T[:, 1:]
    beta = jnp.where(E > 0, pmag / jnp.where(E > 0, E, 1.0), 1.0)
    sc = jnp.minimum(s[None, :], _stop_length(s, X, R0)[:, None])            # the stopping segment ends at the range
    tt = p.time[:, None] + sc / (jnp.maximum(beta, 1e-3)[:, None] * C_LIGHT)
    pts = p.vertex[:, None, :] + sc[..., None] * d[:, None, :]
    use = _track_use(det, params, p)
    n = s_.n_track
    if scale is not None:
        edep = edep * scale[:, None]
    return Segments(pts[:, :-1], pts[:, 1:], jnp.where(use[:, None], edep, 0.0), tt[:, :-1], tt[:, 1:],
                    jnp.full((p.pdg.shape[0], n), TRACK, jnp.int32), jnp.broadcast_to(use[:, None], edep.shape))


def _stop_length(s, X, R0):
    """``[N]`` path length (cm) at which the column density ``X`` ``[N, n+1]`` along the grid ``s`` reaches the range
    ``R0`` ``[N]`` (linear within the step), or the grid's end if it never does."""
    reached = X >= R0[:, None]
    k = jnp.clip(jnp.argmax(reached, axis=1), 1, s.shape[0] - 1)
    Xa = jnp.take_along_axis(X, (k - 1)[:, None], 1)[:, 0]
    Xb = jnp.take_along_axis(X, k[:, None], 1)[:, 0]
    dX = Xb - Xa
    f = jnp.clip(jnp.where(dX > 0, (R0 - Xa) / jnp.where(dX > 0, dX, 1.0), 1.0), 0.0, 1.0)
    return jnp.where(jnp.any(reached, axis=1), s[k - 1] + f * (s[k] - s[k - 1]), s[-1])


def _in_boxes(boxes, pts):
    """``[...]`` True where points ``[..., 3]`` lie inside any box (x0, x1, y0, y1, z0, z1)."""
    if not boxes:
        return jnp.zeros(pts.shape[:-1], bool)
    b = jnp.asarray(boxes, pts.dtype)
    x, y, z = pts[..., None, 0], pts[..., None, 1], pts[..., None, 2]
    inside = (x >= b[:, 0]) & (x <= b[:, 1]) & (y >= b[:, 2]) & (y <= b[:, 3]) & (z >= b[:, 4]) & (z <= b[:, 5])
    return jnp.any(inside, axis=-1)


def _basis(d):
    dt = d.dtype
    helper = jnp.where(jnp.abs(d[..., 2:3]) < 0.9, jnp.array([0.0, 0.0, 1.0], dt), jnp.array([1.0, 0.0, 0.0], dt))
    e1, _ = _unit(jnp.cross(d, helper))
    return e1, jnp.cross(d, e1)


def _michel_mean_particles(det, params, p, stop, stop_in_abs, stopped, d):
    """The expected path's Michel slots: one per muon, ``MICHEL_MEAN`` along the muon direction at the stop point,
    with the decay probability as the energy scale (returned separately)."""
    dt = p.vertex.dtype
    cap = jnp.where(stop_in_abs, params["mu_capture_abs"], params["mu_capture_mix"])
    p_decay = jnp.where(p.pdg == -13, 1.0, 1.0 - cap)
    tau = jnp.where(p.pdg == -13, TAU_MU_PLUS, jnp.where(stop_in_abs, TAU_MU_ABS, TAU_MU_MIX))
    mom = d * jnp.sqrt((MICHEL_MEAN + ME_MEV) ** 2 - ME_MEV ** 2)
    pdg = jnp.where(p.pdg == -13, -11, 11).astype(jnp.int32)
    mk = Particles(pdg, stop, mom.astype(dt), (p.time + tau).astype(dt), stopped)
    return mk, jnp.where(stopped, p_decay, 0.0)


def mean_michel(det, params, tables, p: Particles):
    """``(Particles, scale)`` of the expected Michel deposits of stopping muons on the straight mean-loss path."""
    s_ = det.settings
    dt = p.vertex.dtype
    g = det.geometry
    T_tab, R_tab = (jnp.asarray(t, dt) for t in tables)
    sp = species_index(p.pdg)
    m = mass_of(p.pdg, dt)
    d, pmag = _unit(p.momentum)
    T0 = jnp.sqrt(pmag * pmag + m * m) - m
    R0 = jax.vmap(jnp.interp)(T0, T_tab[sp], R_tab[sp])
    s = jnp.arange(s_.n_track + 1, dtype=dt) * s_.track_step
    v, dd = p.vertex[:, None, :], d[:, None, :]
    X = (params["rho_stop"] * length_in(g.region_boxes(), v, dd, 0.0, s[None, :])
         + params["rho_abs"] * params["stop_abs"] * length_in(g.absorbers, v, dd, 0.0, s[None, :]))
    reached = X >= R0[:, None]
    stop = p.vertex + _stop_length(s, X, R0)[:, None] * d
    stop_in_mat = _in_boxes(g.region_boxes(), stop) | _in_boxes(g.absorbers, stop)
    stopped = (jnp.abs(p.pdg) == 13) & p.mask & jnp.any(reached, axis=1) & stop_in_mat & (T0 > 0)
    return _michel_mean_particles(det, params, p, stop, _in_boxes(g.absorbers, stop), stopped, d)


def stepped_tracks(det: Detector, params, tables, p: Particles, key):
    """One draw of every charged track, stepped (``Settings.track_stoch``): Moyal straggling of each step's loss,
    Highland scattering of the direction (each step adds the growth of Highland's variance along the accumulated path in
    radiation lengths, so any length is right), and muon decay at rest. Returns ``(Segments [N, n_track], Particles)`` of
    the tracks and of the decay electrons (one slot per particle, masked unless a muon decayed at rest)."""
    seg, michel, _, _ = _step(det, params, tables, p, key)
    return seg, michel


def _safe_sqrt(x):
    """sqrt with a zero (not NaN) gradient at and below 0."""
    pos = x > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def _klein_nishina(k):
    """Klein-Nishina total Compton cross section per electron (cm^2) at photon energy ``k`` (MeV, above ~0.1)."""
    kap = k / ME_MEV
    lg = jnp.log1p(2.0 * kap)
    return TWO_PI_RE2 * ((1.0 + kap) / kap ** 2 * (2.0 * (1.0 + kap) / (1.0 + 2.0 * kap) - lg / kap)
                         + lg / (2.0 * kap) - (1.0 + 3.0 * kap) / (1.0 + 2.0 * kap) ** 2)


def _slots(key, N, K, dt):
    """Pre-drawn slot randoms of a Poisson process: cumulative unit-exponential arrival thresholds and three uniforms."""
    ks = jax.random.split(key, 4)
    tau = jnp.cumsum(jax.random.exponential(ks[0], (N, K), dt), axis=1)
    u = [jax.random.uniform(k, (N, K), dt, minval=1e-7, maxval=1.0 - 1e-7) for k in ks[1:]]
    return tau, u


def _step_draws(key, n, N, dt):
    """The normal draws of :func:`_step`: ``(scattering [n, N, 2], straggling [n, N])``."""
    k_ms, k_st, _ = jax.random.split(key, 3)
    return jax.random.normal(k_ms, (n, N, 2), dt), jax.random.normal(k_st, (n, N), dt)


def _step(det: Detector, params, tables, p: Particles, key, n=None, step=None, delta=False, brem=False,
          draws=None):
    """:func:`stepped_tracks` with options. ``n``/``step``: steps and cm per step (default the primary stepping).
    ``delta``: heavy tracks emit delta rays above ``Settings.delta_tcut`` into ``Settings.n_delta`` slots each.
    ``brem``: electron tracks lose energy by collisions (the collision-only table) and by bremsstrahlung photons
    above ``Settings.brem_kmin`` into ``Settings.n_brem`` slots each. Returns ``(Segments [N, n], michel [N],
    deltas [N, n_delta] or None, photons [N, n_brem] or None)``; deltas are electrons, photons carry pdg 22.
    ``draws``: the scattering and straggling normals (:func:`_step_draws`), drawn from ``key`` when not given; only
    without ``delta`` and ``brem``, whose slot draws depend on the number of tracks."""
    s_ = det.settings
    dt = p.vertex.dtype
    g = det.geometry
    regions, absorbers = g.region_boxes(), g.absorbers
    n = s_.n_track if n is None else n
    step = s_.track_step if step is None else step
    N = p.pdg.shape[0]
    T_tab, R_tab = (jnp.asarray(t, dt) for t in tables)
    ele = jnp.abs(p.pdg) == 11
    sp = species_index(p.pdg)
    if brem:
        sp = jnp.where(ele, ELECTRON_COLLISION_ROW, sp)
    m = mass_of(p.pdg, dt)
    d0, pmag = _unit(p.momentum)
    T0 = jnp.sqrt(pmag * pmag + m * m) - m
    use = _track_use(det, params, p)
    k_mi = jax.random.split(key, 3)[2]
    if draws is None:
        Zms, Zst = _step_draws(key, n, N, dt)
    elif delta or brem:
        raise ValueError("_step: pre-drawn normals only without delta rays and bremsstrahlung")
    else:
        Zms, Zst = draws
    interp_R = jax.vmap(jnp.interp)
    xi_k = params["track_xi_scale"] * 0.1535 * 0.55
    Kd, Kb = (s_.n_delta if delta else 0), (s_.n_brem if brem else 0)
    if Kd:
        tau_d, (ud_e, ud_a, ud_p) = _slots(jax.random.fold_in(key, 101), N, Kd, dt)
        on_d = use & ~ele
    if Kb:
        tau_b, (ub_e, ub_a, _) = _slots(jax.random.fold_in(key, 202), N, Kb, dt)
        on_b = use & ele

    def emit(slot, fire, pos, t, d_out, E_out, frac, step_vec, t1):
        """Write the fired slots: position along the step, direction, energy, time."""
        sp_, sd_, se_, st_, sf_ = slot
        at = pos[:, None, :] + (frac * step)[..., None] * step_vec[:, None, :]
        tt = t[:, None] + frac * (t1 - t)[:, None]
        return (jnp.where(fire[..., None], at, sp_), jnp.where(fire[..., None], d_out, sd_),
                jnp.where(fire, E_out, se_), jnp.where(fire, tt, st_), sf_ | fire)

    def body(c, z):
        pos, d, T, t, stop, t_stop, in_abs_stop, tx0, lam_d, slot_d, lam_b, slot_b = c
        zms, zst = z
        mid = pos + 0.5 * step * d
        in_r = _in_boxes(regions, mid)
        in_a = _in_boxes(absorbers, mid) & ~in_r
        X = step * (params["rho_stop"] * in_r + params["rho_abs"] * params["stop_abs"] * in_a)
        R = interp_R(T, T_tab[sp], R_tab[sp])
        T_mean = interp_R(jnp.maximum(R - X, 0.0), R_tab[sp], T_tab[sp])
        dE_mean = T - T_mean
        E = T + m
        p2 = E * E - m * m
        p_ = jnp.where(p2 > 0, jnp.sqrt(jnp.where(p2 > 0, p2, 1.0)), 0.0)    # no inf * 0 gradient once stopped
        beta = jnp.where(E > 0, p_ / jnp.where(E > 0, E, 1.0), 0.0)
        b2 = jnp.maximum(beta * beta, 1e-6)
        x_x0 = step * (in_r / params["x0"] + in_a / params["x0_abs"])
        alive = (T > 0) & (x_x0 > 0)
        e1, e2 = _basis(d)
        if Kd:                                                   # delta rays: restricted loss on the track
            tc = s_.delta_tcut
            r_ = ME_MEV / jnp.where(m > 0, m, 1.0)
            gam = E / jnp.where(m > 0, m, 1.0)
            bg2 = jnp.maximum(gam * gam - 1.0, 0.0)
            tmax = 2.0 * ME_MEV * bg2 / (1.0 + 2.0 * gam * r_ + r_ * r_)
            ond = on_d & alive & (tmax > tc)
            tmx = jnp.where(ond, tmax, 2.0 * tc)
            xi_raw = DELTA_K_ZA * X / b2
            rate_d = jnp.where(ond, xi_raw * (1.0 / tc - 1.0 / tmx), 0.0)
            e_d = jnp.where(ond, xi_raw * (jnp.log(tmx / tc) - b2 * (tmx - tc) / tmx), 0.0)
            lam_d1 = lam_d + rate_d
            dE_mean = jnp.maximum(dE_mean - jnp.where(lam_d1 <= tau_d[:, -1], e_d, 0.0), 0.0)
        if Kb:                                                   # bremsstrahlung: collision loss plus soft photons
            km = s_.brem_kmin
            onb = on_b & alive & (T > km)
            Ts = jnp.where(T > 0, T, 1.0)
            ks = jnp.minimum(T, km)
            soft = x_x0 * (4.0 / 3.0 * ks - 2.0 / 3.0 * ks * ks / Ts + ks ** 3 / (3.0 * Ts * Ts))
            y0 = jnp.where(onb, km / Ts, 1.0)
            hard = jnp.where(onb, x_x0 * Ts * (4.0 / 3.0 * (1.0 - y0) - 2.0 / 3.0 * (1.0 - y0 * y0)
                                               + (1.0 - y0 ** 3) / 3.0), 0.0)
            rate_b = jnp.where(onb, x_x0 * 4.0 / 3.0 * jnp.log(jnp.where(onb, Ts / km, 1.0)), 0.0)
            lam_b1 = lam_b + rate_b
            dE_mean = dE_mean + jnp.where(on_b & alive, soft, 0.0) + jnp.where(lam_b1 <= tau_b[:, -1], 0.0, hard)
        lam = -jnp.log(jnp.maximum(zst * zst, 1e-30))
        dE = jnp.clip(dE_mean + xi_k * X / b2 * (lam - MOYAL_MEAN), 0.0, T)
        h = lambda u: u * (1.0 + 0.038 * jnp.log(jnp.maximum(u, 1e-6))) ** 2
        dvar = jnp.maximum(h(jnp.maximum(tx0 + x_x0, 1e-6)) - h(jnp.maximum(tx0, 1e-6)), 0.0)
        th0 = params["track_ms_scale"] * 13.6 / jnp.maximum(beta * p_, 1e-6) * _safe_sqrt(dvar)
        th0 = jnp.where(alive, jnp.clip(th0, 0.0, 1.0), 0.0)
        d_new, _ = _unit(d + th0[:, None] * (zms[:, 0:1] * e1 + zms[:, 1:2] * e2))
        fs_ = jnp.where((X > 0) & (dE >= T) & (T > 0), jnp.clip(R / jnp.where(X > 0, X, 1.0), 0.0, 1.0), 1.0)
        p1 = pos + (step * fs_)[:, None] * d                      # the stopping step ends at the remaining range
        t1 = t + step * fs_ / (jnp.maximum(beta, 1e-3) * C_LIGHT)
        sv = d * fs_[:, None]
        avail = T - dE
        if Kd:
            cross = (tau_d > lam_d[:, None]) & (tau_d <= lam_d1[:, None])
            Tp = tc / (1.0 - ud_e * (1.0 - tc / tmx[:, None]))
            fire_d = cross & (ud_a < 1.0 - b2[:, None] * Tp / tmx[:, None]) & ond[:, None]
            Ed = jnp.where(fire_d, Tp, 0.0)
            tot = jnp.sum(Ed, axis=1)
            Ed = Ed * jnp.where(tot > avail, avail / jnp.where(tot > 0, tot, 1.0), 1.0)[:, None]
            avail = avail - jnp.sum(Ed, axis=1)
            pe = _safe_sqrt(Ed * Ed + 2.0 * ME_MEV * Ed)
            ct = jnp.clip(jnp.where(pe > 0, Ed / jnp.where(pe > 0, pe, 1.0), 1.0)
                          * ((E + ME_MEV) / jnp.where(p_ > 0, p_, 1.0))[:, None], 0.0, 1.0)
            st = _safe_sqrt(1.0 - ct * ct)
            ph = 2.0 * jnp.pi * ud_p
            dd = (ct[..., None] * d[:, None, :] + st[..., None] * (jnp.cos(ph)[..., None] * e1[:, None, :]
                                                                  + jnp.sin(ph)[..., None] * e2[:, None, :]))
            frac = jnp.clip((tau_d - lam_d[:, None]) / jnp.maximum(rate_d, 1e-30)[:, None], 0.0, 1.0)
            slot_d = emit(slot_d, fire_d, pos, t, dd * pe[..., None], Ed, frac, sv, t1)
            lam_d = lam_d1
        if Kb:
            cross = (tau_b > lam_b[:, None]) & (tau_b <= lam_b1[:, None])
            kk = km * jnp.exp(ub_e * jnp.log(jnp.where(onb, Ts / km, 1.0))[:, None])
            y = kk / Ts[:, None]
            fire_b = cross & (ub_a < 1.0 - y + 0.75 * y * y) & onb[:, None]
            Eb = jnp.where(fire_b, kk, 0.0)
            tot = jnp.sum(Eb, axis=1)
            Eb = Eb * jnp.where(tot > avail, avail / jnp.where(tot > 0, tot, 1.0), 1.0)[:, None]
            avail = avail - jnp.sum(Eb, axis=1)
            frac = jnp.clip((tau_b - lam_b[:, None]) / jnp.maximum(rate_b, 1e-30)[:, None], 0.0, 1.0)
            slot_b = emit(slot_b, fire_b, pos, t, jnp.broadcast_to(d[:, None, :], Eb.shape + (3,)) * Eb[..., None],
                          Eb, frac, sv, t1)
            lam_b = lam_b1
        T1 = jnp.maximum(avail, 0.0)
        just = (T > 0) & (T1 <= 0)
        stop = jnp.where(just[:, None], p1, stop)
        t_stop = jnp.where(just, t1, t_stop)
        in_abs_stop = jnp.where(just, in_a, in_abs_stop)
        c1 = (p1, d_new, T1, t1, stop, t_stop, in_abs_stop, tx0 + x_x0, lam_d, slot_d, lam_b, slot_b)
        return c1, (pos, p1, dE, t, t1)

    def empty(K):
        z = jnp.zeros((N, K), dt)
        return (jnp.zeros((N, K, 3), dt), jnp.zeros((N, K, 3), dt), z, z, jnp.zeros((N, K), bool))

    zN = jnp.zeros(N, dt)
    init = (p.vertex, d0, T0, p.time, p.vertex, p.time, jnp.zeros(N, bool), zN, zN, empty(Kd), zN, empty(Kb))
    (pos, d, T, t, stop, t_stop, stop_in_abs, _, _, slot_d, _, slot_b), (P0, P1, dE, t0s, t1s) = jax.lax.scan(
        body, init, (Zms, Zst), unroll=max(1, min(s_.scan_unroll, n)))   # unrolled: the same steps, fused across iterations
    tr = lambda a: jnp.moveaxis(a, 0, 1)
    seg = Segments(tr(P0), tr(P1), jnp.where(use[:, None], tr(dE), 0.0), tr(t0s), tr(t1s),
                   jnp.full((N, n), TRACK, jnp.int32), jnp.broadcast_to(use[:, None], (N, n)))
    deltas = photons = None
    if Kd:
        deltas = Particles(jnp.full((N, Kd), 11, jnp.int32), slot_d[0], slot_d[1], slot_d[3], slot_d[4] & (slot_d[2] > 0))
    if Kb:
        photons = Particles(jnp.full((N, Kb), 22, jnp.int32), slot_b[0], slot_b[1], slot_b[3], slot_b[4] & (slot_b[2] > 0))

    # decay at rest
    stop_in_mat = _in_boxes(regions, stop) | _in_boxes(absorbers, stop)
    stopped = (jnp.abs(p.pdg) == 13) & use & (T <= 0) & stop_in_mat & (T0 > 0)
    u = jax.random.uniform(k_mi, (5, N), dt, minval=1e-7, maxval=1.0 - 1e-7)
    cap = jnp.where(stop_in_abs, params["mu_capture_abs"], params["mu_capture_mix"])
    p_decay = jnp.where(p.pdg == -13, 1.0, 1.0 - cap)
    decays = stopped & (u[0] < p_decay)
    x = jnp.interp(u[1], jnp.asarray(_MICHEL_CDF, dt), jnp.asarray(_MICHEL_X, dt))
    Ek = x * MICHEL_EMAX
    pe = jnp.sqrt((Ek + ME_MEV) ** 2 - ME_MEV ** 2)
    ct = 2.0 * u[2] - 1.0
    st = jnp.sqrt(jnp.maximum(1.0 - ct * ct, 0.0))
    ph = 2.0 * jnp.pi * u[3]
    mom = pe[:, None] * jnp.stack([st * jnp.cos(ph), st * jnp.sin(ph), ct], axis=-1)
    tau = jnp.where(p.pdg == -13, TAU_MU_PLUS, jnp.where(stop_in_abs, TAU_MU_ABS, TAU_MU_MIX))
    pdg = jnp.where(p.pdg == -13, -11, 11).astype(jnp.int32)
    michel = Particles(pdg, stop, mom, t_stop - tau * jnp.log(u[4]), decays)
    return seg, michel, deltas, photons


def photon_conversions(det: Detector, params, ph: Particles, key, e=None) -> Particles:
    """``[M]`` photons to electrons at their first interaction (``Settings.n_brem``): Klein-Nishina Compton on the
    scintillator-equivalent column's electrons plus pair production 7 / (9 X0) times a low-Z rise, along a straight
    path of ``photon_steps`` points ``photon_step`` cm apart; the whole photon energy goes to one electron along the
    photon's direction. Photons that do not interact on the grid are masked (lost). ``e`` ``[M]``: the unit-exponential
    depths, drawn from ``key`` when not given."""
    s_ = det.settings
    dt = ph.vertex.dtype
    g = det.geometry
    d, k = _unit(ph.momentum)
    s = jnp.arange(s_.photon_steps + 1, dtype=dt) * s_.photon_step
    v, dd = ph.vertex[:, None, :], d[:, None, :]
    Lr = length_in(g.region_boxes(), v, dd, 0.0, s[None, :])
    La = length_in(g.absorbers, v, dd, 0.0, s[None, :])
    Xc = params["rho_stop"] * Lr + params["rho_abs"] * params["stop_abs"] * La
    Xr = Lr / params["x0"] + La / params["x0_abs"]
    ks = jnp.maximum(k, 0.1)
    mu_c = N_AVOGADRO * DELTA_ZA * _klein_nishina(ks)                              # cm^2 / g
    f_pair = jnp.clip(jnp.log(ks / (2.0 * ME_MEV)) / float(np.log(1000.0 / (2.0 * ME_MEV))), 0.0, 1.0)
    depth = mu_c[:, None] * Xc + (7.0 / 9.0) * f_pair[:, None] * Xr + 1e-9 * s[None, :]
    e = jax.random.exponential(key, k.shape, dt) if e is None else e
    s_int = jax.vmap(jnp.interp)(e, depth, jnp.broadcast_to(s, depth.shape))
    ok = ph.mask & (k > 0) & (e < depth[:, -1])
    pos = ph.vertex + s_int[:, None] * d
    mom = d * _safe_sqrt((k + ME_MEV) ** 2 - ME_MEV ** 2)[:, None]
    return Particles(jnp.full(k.shape, 11, jnp.int32), pos, mom, ph.time + s_int / C_LIGHT, ok)


def longitudinal(E, ec, b, photon, shift=0.0):
    """``(a, t_max)`` of the gamma profile dE/dt = E b (bt)^(a-1) e^(-bt) / Gamma(a), t in X0."""
    y = jnp.maximum(E / ec, 1.0001)
    tmax = jnp.log(y) + jnp.where(photon, 0.5, -0.5) + shift
    a = jnp.maximum(b * tmax + 1.0, 1.2)
    return a, tmax


def lateral(t, tmax, E_gev, z):
    """Grindhammer-Peters-form radial profile at depth ``t``: ``(R_core, R_tail, p_core)`` in Moliere radii."""
    lnE = jnp.log(jnp.maximum(E_gev, 1e-3))
    tau = t / jnp.maximum(tmax, 0.5)
    z1 = 0.0251 + 0.00319 * lnE
    z2 = 0.1162 - 0.000381 * z
    k1 = 0.659 - 0.00309 * z
    k2, k3 = 0.645, -2.59
    k4 = 0.3585 + 0.0421 * lnE
    p1 = 2.632 - 0.00094 * z
    p2 = 0.401 + 0.00187 * z
    p3 = 1.313 - 0.0686 * lnE
    r_c = z1 + z2 * tau
    r_t = k1 * (jnp.exp(k3 * (tau - k2)) + jnp.exp(k4 * (tau - k2)))
    q = (p2 - tau) / p3
    p = jnp.clip(p1 * jnp.exp(q - jnp.exp(q)), 0.0, 1.0)
    return r_c, r_t, p


class Profile(NamedTuple):
    """The mean shower of every particle: longitudinal bins and radial parameters ``[N, n_long]``, axis frame."""

    E: object        # [N] shower energy (kinetic; photon total), MeV
    d: object        # [N, 3] axis
    e1: object       # [N, 3] transverse unit vectors
    e2: object
    edges: object    # [N, nl + 1] depth bin edges, X0
    dF: object       # [N, nl] energy fraction per bin
    r_c: object      # [N, nl] core radius, Moliere radii
    r_t: object      # [N, nl] tail radius, Moliere radii
    pc: object       # [N, nl] core fraction
    use: object      # [N] showering particles


def shower_profile(det: Detector, params, p: Particles, tmax_noise=None) -> Profile:
    """The longitudinal and radial profile of every particle's mean shower. ``tmax_noise`` ``[N]`` (X0) shifts each
    shower's maximum (the stochastic tier's per-shower fluctuation)."""
    s_ = det.settings
    dt = p.vertex.dtype
    nl = s_.n_long
    m = mass_of(p.pdg, dt)
    d, pmag = _unit(p.momentum)
    E = jnp.sqrt(pmag * pmag + m * m) - m                                       # [N] kinetic (photon: total)
    photon = p.pdg == 22
    ec, b = params["ec"], params["shower_b"]
    shift = params["shower_tmax_shift"] + (0.0 if tmax_noise is None else tmax_noise)
    a, tmax = longitudinal(E, ec, b, photon, shift)
    th = jnp.maximum(params["head_x0"], 0.0)
    t_end = jnp.maximum((a + 3.5 * jnp.sqrt(a) + 2.0) / b, 1.5 * th)
    eps = s_.shower_containment
    if eps > 0.0:       # end at the (1 - eps) quantile (Wilson-Hilferty) and renormalise to the kept depth
        z = NormalDist().inv_cdf(1.0 - eps)
        t_q = a * (1.0 - 1.0 / (9.0 * a) + z / (3.0 * jnp.sqrt(a))) ** 3 / b
        t_end = jnp.minimum(t_end, jnp.maximum(t_q, 1.5 * th))
    edges = t_end[:, None] * jnp.linspace(0.0, 1.0, nl + 1, dtype=dt)[None, :]   # [N, nl+1] in X0
    F = gammainc(a[:, None], jnp.maximum(b * edges, 1e-30))
    if eps > 0.0:
        F = F / jnp.maximum(F[:, -1:], 1e-30)
    F = F.at[:, -1].set(1.0)
    dG = F[:, 1:] - F[:, :-1]                                                   # [N, nl] gamma profile
    # electron head: E_c per X0 on the axis over [0, head_x0], at most half the energy
    e_head = jnp.where(jnp.abs(p.pdg) == 11, jnp.minimum(ec * th, 0.5 * E), 0.0)
    fh = jnp.where(E > 0, e_head / jnp.where(E > 0, E, 1.0), 0.0)[:, None]
    th_s = jnp.maximum(th, 1e-6)
    dH = jnp.clip(jnp.minimum(edges[:, 1:], th_s) - edges[:, :-1], 0.0, None) / th_s
    dF = (1.0 - fh) * dG + fh * dH
    t_mid = 0.5 * (edges[:, 1:] + edges[:, :-1])
    r_c, r_t, pc = lateral(t_mid, tmax[:, None], E[:, None] * 1e-3, params["z_eff"])
    r_c, r_t = r_c * params["lat_core"], r_t * params["lat_tail"]
    if s_.lat_pcore_hinge > 0.0:                  # MU2q: the core fraction falls or rises above the hinge energy
        e_h = jnp.asarray(s_.lat_pcore_hinge, dt)
        pc = pc * ((jnp.maximum(E, e_h) / e_h) ** params["lat_pcore_slope"])[:, None]
    pc = jnp.clip(pc * params["lat_pcore"], 0.0, 1.0)
    pos = dF > 0
    pc = jnp.where(pos, ((1.0 - fh) * dG * pc + fh * dH) / jnp.where(pos, dF, 1.0), pc)   # the head is core
    helper = jnp.where(jnp.abs(d[:, 2:3]) < 0.9, jnp.array([0.0, 0.0, 1.0], dt), jnp.array([1.0, 0.0, 0.0], dt))
    e1, _ = _unit(jnp.cross(d, helper))
    e2 = jnp.cross(d, e1)
    return Profile(E, d, e1, e2, edges, dF, r_c, r_t, pc, _shower_use(det, params, p))


def _shower_use(det: Detector, params, p: Particles):
    """``[N]`` the particles that shower (:attr:`Profile.use`)."""
    return (model_of(p.pdg) == 1) & ~_subcritical(det, params, p) & p.mask


def shower_segments(det: Detector, params, p: Particles, prof: Profile | None = None, scale=None) -> Segments:
    """``[N, n_long * 2 n_rad * n_phi]`` segments of the mean shower of every particle (zero for non-showers);
    ``scale`` ``[N]`` multiplies each particle's energy."""
    s_ = det.settings
    dt = p.vertex.dtype
    nl, nr, nf = s_.n_long, s_.n_rad, s_.n_phi
    prof = shower_profile(det, params, p) if prof is None else prof
    x0, rm = params["x0"], params["rm"]
    E, d, e1, e2, edges, dF = prof.E, prof.d, prof.e1, prof.e2, prof.edges, prof.dF
    q = (jnp.arange(nr, dtype=dt) + 0.5) / nr
    qf = jnp.sqrt(q / (1.0 - q))                                                # [nr]
    radius = jnp.concatenate([prof.r_c[..., None] * qf, prof.r_t[..., None] * qf], axis=-1) * rm   # [N, nl, 2nr] cm
    if s_.shower_r_cap > 0.0:
        radius = jnp.minimum(radius, s_.shower_r_cap * rm)
    pc = prof.pc
    w_rad = jnp.concatenate([jnp.broadcast_to(pc[..., None], pc.shape + (nr,)),
                             jnp.broadcast_to((1.0 - pc)[..., None], pc.shape + (nr,))], axis=-1) / nr
    phi = 2.0 * jnp.pi * (jnp.arange(nf, dtype=dt) + 0.5) / nf
    off = (radius[..., None, None] * (jnp.cos(phi)[:, None] * e1[:, None, None, None, :]
                                       + jnp.sin(phi)[:, None] * e2[:, None, None, None, :]))  # [N, nl, 2nr, nf, 3]
    z0 = edges[:, :-1, None, None, None] * x0 * d[:, None, None, None, :]
    z1 = edges[:, 1:, None, None, None] * x0 * d[:, None, None, None, :]
    v = p.vertex[:, None, None, None, :]
    p0 = v + z0 + off
    p1 = v + z1 + off
    Es = E if scale is None else E * scale
    edep = Es[:, None, None, None] * dF[:, :, None, None] * w_rad[..., None] / nf
    edep = jnp.broadcast_to(edep, p0.shape[:-1])
    tt0 = p.time[:, None] + edges[:, :-1] * x0 / C_LIGHT
    tt1 = p.time[:, None] + edges[:, 1:] * x0 / C_LIGHT
    use = prof.use
    N = p.pdg.shape[0]
    S = nl * 2 * nr * nf
    bc = lambda x: jnp.broadcast_to(x[:, :, None, None], (N, nl, 2 * nr, nf)).reshape(N, S)
    return Segments(p0.reshape(N, S, 3), p1.reshape(N, S, 3), jnp.where(use[:, None], edep.reshape(N, S), 0.0),
                    bc(tt0), bc(tt1), jnp.full((N, S), SHOWER, jnp.int32), jnp.broadcast_to(use[:, None], (N, S)))


Q_RAD_MAX = 0.96   # radial quantile cut of the sampled spots: their mean radius matches the n_rad = 3 quadrature


def _profile_points(det: Detector, params, p: Particles, prof: Profile, u0, u1, u2, u3):
    """Points ``[N, n]`` drawn from each shower's mean longitudinal and radial profile at the uniform numbers
    ``u0`` (depth), ``u1`` (core or tail), ``u2`` (radius), ``u3`` (azimuth): ``(depth in X0, position)``."""
    s_ = det.settings
    dt = p.vertex.dtype
    N = p.pdg.shape[0]
    x0, rm = params["x0"], params["rm"]
    cdf = jnp.concatenate([jnp.zeros((N, 1), dt), jnp.cumsum(prof.dF, axis=-1)], axis=-1)
    cdf = cdf / jnp.maximum(cdf[:, -1:], 1e-30)
    t = jax.vmap(jnp.interp)(u0, cdf, prof.edges)                               # [N, n] depth, X0
    nl = prof.dF.shape[1]
    span = jnp.maximum(prof.edges[:, -1:], 1e-12)
    k = jnp.clip(jnp.floor(t / span * nl).astype(jnp.int32), 0, nl - 1)
    r_c = jnp.take_along_axis(prof.r_c, k, axis=-1)
    r_t = jnp.take_along_axis(prof.r_t, k, axis=-1)
    pc = jnp.take_along_axis(prof.pc, k, axis=-1)
    R = jnp.where(u1 < pc, r_c, r_t) * rm
    q = u2 * Q_RAD_MAX
    r = R * jnp.sqrt(q / (1.0 - q))
    if s_.shower_r_cap > 0.0:
        r = jnp.minimum(r, s_.shower_r_cap * rm)
    phi = 2.0 * jnp.pi * u3
    e1, e2, d = prof.e1[:, None, :], prof.e2[:, None, :], prof.d[:, None, :]
    centre = (p.vertex[:, None, :] + (t * x0)[..., None] * d
              + r[..., None] * (jnp.cos(phi)[..., None] * e1 + jnp.sin(phi)[..., None] * e2))
    return t, centre


def _photon_uniforms(s_, key, N, dt):
    """The uniform numbers ``7 x [N, n_shower_photons]`` of :func:`shower_photons`."""
    return [jax.random.uniform(k, (N, s_.n_shower_photons), dt, minval=1e-6, maxval=1.0 - 1e-6)
            for k in jax.random.split(key, 7)]


def shower_photons(det: Detector, params, p: Particles, prof: Profile, key, u=None):
    """``(photons [N, n_shower_photons], energy [N])``: each sampled shower's transported photons (study MU2h).

    They carry ``stoch_gamma_frac`` of the shower energy: energies from dN/dk ~ 1 / k^2 between
    ``Settings.shower_photon_kmin`` and E_c (inverse CDF), slots filled in order until the budget is used (the last
    takes the remainder, so the energy is differentiable in the budget); origins from the shower's profile like the
    pieces' centres; isotropic directions. ``u``: the uniform numbers (:func:`_photon_uniforms`), drawn from ``key``
    when not given."""
    s_ = det.settings
    dt = p.vertex.dtype
    K = s_.n_shower_photons
    N = p.pdg.shape[0]
    u = _photon_uniforms(s_, key, N, dt) if u is None else u
    kmin = s_.shower_photon_kmin
    kmax = jnp.maximum(params["ec"], 1.01 * kmin)
    k = 1.0 / (1.0 / kmin - u[4] * (1.0 / kmin - 1.0 / kmax))
    # the photons come out of the pieces' share, so their budget is capped at it (energy closure for any values)
    budget = jnp.where(prof.use, prof.E * jnp.minimum(params["stoch_gamma_frac"], params["stoch_frac"]), 0.0)
    before = jnp.cumsum(k, axis=-1) - k
    kk = k * jnp.clip((budget[:, None] - before) / k, 0.0, 1.0)
    t, origin = _profile_points(det, params, p, prof, *u[:4])
    ct = 2.0 * u[5] - 1.0
    st = _safe_sqrt(1.0 - ct * ct)
    ph = 2.0 * jnp.pi * u[6]
    dirn = jnp.stack([st * jnp.cos(ph), st * jnp.sin(ph), ct], axis=-1)
    tm = p.time[:, None] + t * params["x0"] / C_LIGHT
    photons = Particles(jnp.full((N, K), 22, jnp.int32), origin, dirn * kk[..., None], tm, prof.use[:, None] & (kk > 0))
    return photons, jnp.sum(kk, axis=-1)


def _shower_photon_segments(det: Detector, params, tables, photons: Particles, key, diag=None, rows=None,
                            n_rows=None) -> Segments:
    """The electrons of the shower photons' first interactions (:func:`photon_conversions`), stepped as sub-critical
    tracks with the secondary stepping (every one is below E_c).

    With ``Settings.photon_capacity`` C (0 < C < the photon slots of the call) only the first C live photons (``mask``,
    in slot order) are searched for a conversion and stepped, with the random numbers of the full set, so a kept photon
    gives exactly the segments it gives without the capacity and the dead slots give none. ``diag`` (dict, required
    then) collects ``photon_overflow`` (live photons beyond C, lost) and ``e_photon_dropped`` (their energy, MeV).

    ``rows`` ``[R]``, ``n_rows``: ``photons`` ``[R, K]`` are the photons of rows ``rows`` of a call with ``n_rows``
    showers (``Settings.primary_shower_capacity``, ``secondary_shower_capacity``); they get the random numbers those
    rows get in the full call."""
    s_ = det.settings
    k_c, k_e = jax.random.split(key)
    flat = _flat_particles(photons)
    det_e = replace(det, settings=replace(s_, subcritical_tracks=True))
    n, step = s_.secondary_steps or None, _secondary_step(s_)
    M = flat.pdg.shape[0]
    cap = _photon_capacity(s_)
    capped = 0 < cap < M
    if rows is None and not capped:
        ge = photon_conversions(det, params, flat, k_c)
        return _step(det_e, params, tables, ge, k_e, n=n, step=step)[0]
    if capped and diag is None:
        raise ValueError("Settings.photon_capacity needs a diagnostics dict (use sampled_blocks_diag or "
                         "sim.sampled_deposits), so that dropped photons are reported")
    dt = flat.vertex.dtype
    K = photons.pdg.shape[-1]
    M_all = M if rows is None else n_rows * K
    slot = jnp.arange(M) if rows is None else (rows[:, None] * K + jnp.arange(K)[None, :]).reshape(-1)
    e = jax.random.exponential(k_c, (M_all,), dt)              # the draws of all slots, as without the capacities
    zms, zst = _step_draws(k_e, n or s_.n_track, M_all, dt)
    if capped:
        live = flat.mask
        n_live = jnp.sum(live, dtype=jnp.int32)
        (idx,) = jnp.nonzero(live, size=cap, fill_value=0)
        sub = Particles(*(x[idx] for x in flat))
        sub = sub._replace(mask=sub.mask & (jnp.arange(cap) < n_live))
        _, k = _unit(flat.momentum)
        beyond = live & (jnp.cumsum(live, dtype=jnp.int32) > cap)
        diag["photon_overflow"] = diag["photon_overflow"] + jnp.maximum(n_live - cap, 0)
        diag["e_photon_dropped"] = diag["e_photon_dropped"] + jnp.sum(jnp.where(beyond, k, 0.0))
        slot = slot[idx]
    else:
        sub = flat
    ge = photon_conversions(det, params, sub, k_c, e=e[slot])
    return _step(det_e, params, tables, ge, k_e, n=n, step=step, draws=(zms[:, slot], zst[:, slot]))[0]


def _brem_photon_segments(det: Detector, params, tables, ph: Particles, key, n, step, diag=None) -> Segments:
    """The electrons of the brem photons ``ph`` ``[M]`` (:func:`photon_conversions`), stepped with ``n`` steps of
    ``step`` cm. With ``Settings.brem_photon_capacity`` C (0 < C < M) only the first C live photons (``mask``, in
    order) are searched for a conversion and stepped, with the random numbers of all M, so a kept photon gives exactly
    its segments and the dead slots give none. ``diag`` (dict, required then) collects ``brem_photon_overflow`` (live
    photons beyond C, lost) and ``e_brem_photon_dropped`` (their energy, MeV)."""
    s_ = det.settings
    k_c, k_e = jax.random.split(key)
    M = ph.pdg.shape[0]
    cap = _capacity(s_, "brem_photon_capacity", 0)
    if not 0 < cap < M:
        ge = photon_conversions(det, params, ph, k_c)
        return _step(det, params, tables, ge, k_e, n=n, step=step)[0]
    if diag is None:
        raise ValueError("Settings.brem_photon_capacity needs a diagnostics dict (use sampled_blocks_diag or "
                         "sim.sampled_deposits), so that dropped photons are reported")
    dt = ph.vertex.dtype
    e = jax.random.exponential(k_c, (M,), dt)                  # the draws of all slots, as without the capacity
    zms, zst = _step_draws(k_e, n or s_.n_track, M, dt)
    live = ph.mask
    n_live = jnp.sum(live, dtype=jnp.int32)
    (idx,) = jnp.nonzero(live, size=cap, fill_value=0)
    sub = Particles(*(x[idx] for x in ph))
    sub = sub._replace(mask=sub.mask & (jnp.arange(cap) < n_live))
    _, k = _unit(ph.momentum)
    beyond = live & (jnp.cumsum(live, dtype=jnp.int32) > cap)
    diag["brem_photon_overflow"] = diag["brem_photon_overflow"] + jnp.maximum(n_live - cap, 0)
    diag["e_brem_photon_dropped"] = diag["e_brem_photon_dropped"] + jnp.sum(jnp.where(beyond, k, 0.0))
    ge = photon_conversions(det, params, sub, k_c, e=e[idx])
    return _step(det, params, tables, ge, k_e, n=n, step=step, draws=(zms[:, idx], zst[:, idx]))[0]


def _capacity(s_, name, lowest) -> int:
    cap = getattr(s_, name)
    if not isinstance(cap, numbers.Integral) or isinstance(cap, bool) or cap < lowest:
        raise ValueError(f"Settings.{name} must be an integer >= {lowest}, got {cap!r}")
    return int(cap)


def _primary_brem(s_) -> bool:
    if not isinstance(s_.primary_brem, bool):
        raise ValueError(f"Settings.primary_brem must be True or False, got {s_.primary_brem!r}")
    return s_.primary_brem


def _photon_capacity(s_) -> int:
    cap = s_.photon_capacity
    if not isinstance(cap, numbers.Integral) or isinstance(cap, bool) or cap < 0:
        raise ValueError(f"Settings.photon_capacity must be an integer >= 0, got {cap!r}")
    return int(cap)


def _shower_capacity(s_, which) -> int:
    """``Settings.primary_shower_capacity`` (``which`` "primary") or ``secondary_shower_capacity``, checked."""
    name = f"{which}_shower_capacity"
    cap = getattr(s_, name)
    if not isinstance(cap, numbers.Integral) or isinstance(cap, bool) or cap < -1:
        raise ValueError(f"Settings.{name} must be an integer >= -1, got {cap!r}")
    return int(cap)


def _secondary_step(s_):
    """cm per step of secondary electrons (None: the primary stepping)."""
    return s_.secondary_step if s_.secondary_steps else None


def _step_len(s_, step=None):
    """The longest segment (cm) of a stepped or mean track with ``step`` cm per step (default the primary stepping)."""
    return s_.track_step if step is None else step


def _stoch_uniforms(s_, key, N, dt):
    """The uniform numbers of :func:`stochastic_segments`: ``6 x [N, n_stoch]``, and with ``Settings.stoch_iso`` a
    seventh (the isotropic choice)."""
    n = s_.n_stoch
    ku = jax.random.split(key, 6)
    m = s_.stoch_stream_slots

    def uniform(k, cols):
        return jax.random.uniform(k, (N, cols), dt, minval=1e-6, maxval=1.0 - 1e-6)

    if 0 < m < n:
        u = [jnp.concatenate([uniform(k, m), uniform(jax.random.fold_in(k, 1), n - m)], axis=1) for k in ku]
    else:
        u = [uniform(k, n) for k in ku]
    if s_.stoch_iso:
        u.append(uniform(jax.random.fold_in(key, 606), n))
    return u


def stochastic_segments(det: Detector, params, p: Particles, prof: Profile, key, e_taken=None, u=None) -> Segments:
    """``[N, n_stoch]`` straight charged-track pieces carrying the fraction ``stoch_frac`` of each shower's energy.

    The track-length picture of a low-Z shower: the energy is deposited by charged tracks crossing a few cells each,
    not spread thinly. Each piece has length ``stoch_len`` (cm, at most ``max_segment``) and carries ``stoch_dedx``
    MeV per cm (the count follows the energy; above ``n_stoch`` pieces their energy grows instead). Its centre is
    drawn from the mean shower's longitudinal and radial profile (inverse CDFs, so the draws are differentiable in the
    shower parameters at fixed random numbers) and its direction is tilted from the axis by a Rayleigh angle of scale
    ``stoch_theta`` (rad). Pieces are kind TRACK: quenching uses their own dE/dx and the minimum-ionisation inert
    stopping; with ``Settings.stoch_as_shower`` they are kind SHOWER and use the shower's inert stopping
    (``shower_inert_scale``) and ``shower_dedx`` like the mean shower; with ``Settings.quench_own_dedx`` they are
    kind PIECE: the shower's inert stopping and their own dE/dx for quenching.

    With ``Settings.stoch_stream_slots`` m (0 < m < ``n_stoch``) the first m pieces take the random numbers that
    ``n_stoch`` = m would give and the others come from their own stream, so a shower needing at most m pieces is
    drawn exactly as with m slots (study MU2n).

    With ``Settings.stoch_iso`` the fraction ``stoch_iso_frac`` of the pieces (chosen by their own random stream, so
    the other draws are unchanged and a fraction of 0 gives the pieces without it) have isotropic directions, the low-
    energy electrons of a shower, and the rest keep the Rayleigh tilt (study MU2o).

    With ``Settings.stoch_len_energy`` a shower's pieces have length ``stoch_len * (E / 1 GeV) ** stoch_len_slope``
    (E its energy; the same bounds), so the energy per piece and the piece count follow the shower energy; a slope of
    0 gives the pieces without it (study MU2p).

    With ``Settings.stoch_theta_hinge`` E_h > 0 the tilt scale of a shower of energy E is ``stoch_theta`` times
    ``(max(E, E_h) / E_h) ** stoch_theta_slope``: showers below E_h are unchanged, and a slope of 0 changes nothing
    (study MU2r).

    ``u``: the uniform numbers (:func:`_stoch_uniforms`), drawn from ``key`` when not given."""
    s_ = det.settings
    dt = p.vertex.dtype
    n = s_.n_stoch
    N = p.pdg.shape[0]
    x0 = params["x0"]
    u = _stoch_uniforms(s_, key, N, dt) if u is None else u
    t, centre = _profile_points(det, params, p, prof, *u[:4])
    e1, e2, d = prof.e1[:, None, :], prof.e2[:, None, :], prof.d[:, None, :]
    theta = params["stoch_theta"] * jnp.sqrt(-2.0 * jnp.log(u[4]))
    if s_.stoch_theta_hinge > 0.0:                # MU2r: one tilt scale per shower above the hinge energy
        e_h = jnp.asarray(s_.stoch_theta_hinge, dt)
        theta = theta * ((jnp.maximum(prof.E, e_h) / e_h) ** params["stoch_theta_slope"])[:, None]
    if s_.stoch_iso:
        iso = u[6] < params["stoch_iso_frac"]
        theta = jnp.where(iso, jnp.arccos(1.0 - 2.0 * u[4]), theta)              # cos(theta) uniform in (-1, 1)
    psi = 2.0 * jnp.pi * u[5]
    dirn = (jnp.cos(theta)[..., None] * d
            + jnp.sin(theta)[..., None] * (jnp.cos(psi)[..., None] * e1 + jnp.sin(psi)[..., None] * e2))
    ell = jnp.clip(params["stoch_len"], 0.1, 0.95 * s_.max_segment)
    if s_.stoch_len_energy:                       # MU2p: one length per shower, [N, 1]
        scale = (jnp.maximum(prof.E, 1.0) / 1000.0) ** params["stoch_len_slope"]
        ell = jnp.clip(params["stoch_len"] * scale, 0.1, 0.95 * s_.max_segment)[:, None]
    half = 0.5 * (ell[..., None] if s_.stoch_len_energy else ell)
    p0 = centre - half * dirn
    p1 = centre + half * dirn
    e_s = prof.E * params["stoch_frac"]                                          # [N]
    if e_taken is not None:                       # MU2h: the energy of the shower's transported photons
        e_s = jnp.maximum(e_s - e_taken, 0.0)
    n_f = jnp.clip(e_s / (params["stoch_dedx"] * (ell[:, 0] if s_.stoch_len_energy else ell)), 1.0, float(n))
    w = jnp.clip(n_f[:, None] - jnp.arange(n, dtype=dt)[None, :], 0.0, 1.0)     # sum w = n_f
    edep = e_s[:, None] * w / n_f[:, None]
    tc = p.time[:, None] + t * x0 / C_LIGHT
    use = prof.use
    return Segments(p0, p1, jnp.where(use[:, None], edep, 0.0), tc - 0.5 * ell / C_LIGHT, tc + 0.5 * ell / C_LIGHT,
                    jnp.full((N, n), PIECE if s_.quench_own_dedx else SHOWER if s_.stoch_as_shower else TRACK,
                             jnp.int32), use[:, None] & (w > 0))


def _flatten(*segs: Segments) -> Segments:
    def cat(*xs):
        return jnp.concatenate([x.reshape((-1,) + x.shape[2:]) for x in xs], axis=0)

    return Segments(*(cat(*parts) for parts in zip(*segs)))


def _flatten_blocks(parts) -> tuple[Segments, tuple]:
    """``(Segments [S], blocks)`` of parts ``[(Segments, max_len or None), ...]``: the segments as :func:`_flatten`
    and, per part in order, ``(rows, max_len)`` (the longest segment of the part in cm; None if not bounded below
    ``Settings.max_segment``), for :func:`novafastsim_detsim.sim.accumulate`."""
    segs = [s for s, _ in parts]
    blocks = tuple((int(np.prod(s.edep.shape)), L) for s, L in parts)
    return _flatten(*segs), blocks


def _expected_parts(det: Detector, params, tables, p: Particles) -> list:
    s_ = det.settings
    parts = [(track_segments(det, params, tables, p), _step_len(s_)), (shower_segments(det, params, p), None)]
    if s_.track_stoch:
        mk, scale = mean_michel(det, params, tables, p)
        parts.append((shower_segments(det, params, mk, scale=scale), None))       # zero for sub-critical electrons
        if s_.subcritical_tracks:
            parts.append((track_segments(det, params, tables, mk, scale=scale), _step_len(s_)))
    return parts


def from_particles(det: Detector, params, tables, p: Particles) -> Segments:
    """All segments of one event's mean deposits, flattened to ``[S]``; with ``Settings.track_stoch`` the mean
    Michel deposits of stopping muons too."""
    return _flatten_blocks(_expected_parts(det, params, tables, p))[0]


def _shower_dtype(s_, dt):
    """The float type of the sampled showers in a run of float type ``dt`` (``Settings.shower_dtype``)."""
    name = s_.shower_dtype
    if name == "":
        return dt
    if name != "float32":
        raise ValueError(f"Settings.shower_dtype must be '' (the run's float type) or 'float32', not {name!r}")
    return jnp.float32 if dt == jnp.float64 else dt


def _cast(tree, dt):
    """``tree`` with its floating arrays in ``dt`` (other leaves unchanged; differentiable)."""
    def one(x):
        return x.astype(dt) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x
    return jax.tree_util.tree_map(one, tree)


def _sampled_shower_parts(det, params, p, key, tables=None, diag=None, which="primary"):
    """The shower parts of one call on particles ``p`` ``[N]``. With the shower capacity C of ``which`` ("primary" or
    "secondary"; ``Settings.primary_shower_capacity`` / ``secondary_shower_capacity``, -1 = all) and C < N, only the
    first C showering particles (:func:`_shower_use`, in order) get a shower, with the random numbers they get without
    the capacity, so a kept shower gives exactly its segments and the others give none (C = 0: no shower parts).
    ``diag`` (dict, required then) collects ``shower_overflow`` (showering particles beyond C, lost) and
    ``e_shower_dropped`` (their energy, MeV).

    With ``Settings.shower_dtype = "float32"`` in a float64 run the showers of the call (draws, profiles, pieces,
    photons and their electrons) are computed in float32, from the particles, parameters and tables cast to it, and
    their segments come back in float64: the showers of a float32 run, inside a float64 run (an approximation: other
    draws and float32 round-off). Which particles shower (against the critical energy) and the shower-capacity
    accounting stay in the run's float type, as for the tracks; the photon-capacity accounting is that of the float32
    photons, summed in the run's float type."""
    s_ = det.settings
    N = p.pdg.shape[0]
    dt = p.vertex.dtype
    sdt = _shower_dtype(s_, dt)
    cap = _shower_capacity(s_, which)
    rows = None
    if 0 <= cap < N:
        if diag is None:
            raise ValueError(f"Settings.{which}_shower_capacity needs a diagnostics dict (use sampled_blocks_diag or "
                             "sim.sampled_deposits), so that dropped showers are reported")
        live = _shower_use(det, params, p)
        n_live = jnp.sum(live, dtype=jnp.int32)
        beyond = live & (jnp.cumsum(live, dtype=jnp.int32) > cap)
        _, pmag = _unit(p.momentum)
        m = mass_of(p.pdg, dt)
        E = jnp.sqrt(pmag * pmag + m * m) - m
        diag["shower_overflow"] = diag["shower_overflow"] + jnp.maximum(n_live - cap, 0)
        diag["e_shower_dropped"] = diag["e_shower_dropped"] + jnp.sum(jnp.where(beyond, E, 0.0))
        if cap == 0:
            return []
        (rows,) = jnp.nonzero(live, size=cap, fill_value=0)
        q = Particles(*(x[rows] for x in p))
        q = q._replace(mask=q.mask & (jnp.arange(cap) < n_live))
    else:
        q = p
    if sdt != dt:                    # the showering particles are those of the run's float type, as for the tracks
        use = _shower_use(det, params, q)
        parts = _shower_parts(det, _cast(params, sdt), _cast(q, sdt), key, _cast(tables, sdt), diag, rows, N, sdt,
                              use)
        return [(_cast(seg, dt), step) for seg, step in parts]
    return _shower_parts(det, params, q, key, tables, diag, rows, N, dt)


def _shower_parts(det, params, q, key, tables, diag, rows, N, dt, use=None):
    """The shower parts of particles ``q`` (the kept rows ``rows`` of the call's ``N``, or all of them with
    ``rows`` None), with draws of float type ``dt``; ``use`` (``[len(q)]``, else :func:`_shower_use` of ``q``) are
    the showering particles."""
    s_ = det.settings

    def take(xs):                                  # the rows of the kept showers in draws of all N particles
        return xs if rows is None else [x[rows] for x in xs]

    def profile(noise=None):
        prof = shower_profile(det, params, q, noise)
        return prof if use is None else prof._replace(use=use)

    if s_.n_stoch <= 0:
        return [(shower_segments(det, params, q, profile()), None)]
    k_t, k_s = jax.random.split(key)
    noise = take([params["stoch_tmax_sigma"] * jax.random.normal(k_t, (N,), dt)])[0]
    prof = profile(noise)
    smooth = shower_segments(det, params, q, prof, scale=jnp.broadcast_to(1.0 - params["stoch_frac"], q.pdg.shape))
    u_st = take(_stoch_uniforms(s_, k_s, N, dt))
    if s_.n_shower_photons <= 0:
        return [(smooth, None), (stochastic_segments(det, params, q, prof, key=k_s, u=u_st), None)]
    if tables is None:
        raise ValueError("Settings.n_shower_photons needs the range tables")
    k_g, k_c = jax.random.split(jax.random.fold_in(key, 404))
    photons, e_g = shower_photons(det, params, q, prof, k_g, u=take(_photon_uniforms(s_, k_g, N, dt)))
    return [(smooth, None), (stochastic_segments(det, params, q, prof, key=k_s, e_taken=e_g, u=u_st), None),
            (_shower_photon_segments(det, params, tables, photons, k_c, diag, rows=rows, n_rows=N),
             _step_len(s_, _secondary_step(s_)))]


def _sampled_showers(det, params, p, key, tables=None):
    """Shower segments of one draw: the stochastic tier with ``Settings.n_stoch > 0``, else the mean showers; with
    ``Settings.n_shower_photons > 0`` (needs ``tables``) also the electrons of the showers' transported photons, whose
    energy is taken from the pieces (own random stream, so the other draws are unchanged)."""
    return [s for s, _ in _sampled_shower_parts(det, params, p, key, tables)]


def _sampled_parts(det: Detector, params, tables, p: Particles, key, diag=None) -> list:
    s_ = det.settings
    if not s_.track_stoch:            # the key is used exactly as before the stepped tracks existed
        return [(track_segments(det, params, tables, p), _step_len(s_)),
                *_sampled_shower_parts(det, params, p, key, tables, diag)]
    if s_.n_delta > 0 or s_.n_brem > 0:   # delta rays and photons (study MU2)
        return sum(_secondary_parts(det, params, tables, p, key, diag).values(), [])
    k_sh, k_tr, k_mi = jax.random.split(key, 3)
    tr, michel = stepped_tracks(det, params, tables, p, k_tr)
    if not s_.subcritical_tracks:
        return [(tr, _step_len(s_)), *_sampled_shower_parts(det, params, p, k_sh, tables, diag),
                *_sampled_shower_parts(det, params, michel, k_mi, tables, diag, "secondary")]
    k_mi, k_mt = jax.random.split(k_mi)                      # sub-critical Michel electrons are stepped tracks
    tr_mi, _ = stepped_tracks(det, params, tables, michel, k_mt)
    return [(tr, _step_len(s_)), (tr_mi, _step_len(s_)), *_sampled_shower_parts(det, params, p, k_sh, tables, diag),
            *_sampled_shower_parts(det, params, michel, k_mi, tables, diag, "secondary")]


def sampled_from_particles(det: Detector, params, tables, p: Particles, key) -> Segments:
    """One draw of the stochastic deposits. Showers (``Settings.n_stoch > 0``): each shower's maximum shifted by
    ``stoch_tmax_sigma`` X0 times a standard normal, the fraction ``stoch_frac`` of its energy in charged-track pieces
    (:func:`stochastic_segments`) and the rest in the mean shower. Tracks (``Settings.track_stoch``): stepped with
    straggling and scattering, and muons that stop decay at rest (:func:`stepped_tracks`); otherwise the mean
    tracks."""
    return _flatten_blocks(_sampled_parts(det, params, tables, p, key))[0]


def sampled_blocks(det: Detector, params, tables, p: Particles, key) -> tuple[Segments, tuple]:
    """:func:`sampled_from_particles` and its blocks (see :func:`_flatten_blocks`)."""
    return _flatten_blocks(_sampled_parts(det, params, tables, p, key))


def sampled_blocks_diag(det: Detector, params, tables, p: Particles, key) -> tuple[Segments, tuple, dict]:
    """:func:`sampled_blocks` and the deposit diagnostics, summed over the event's shower calls: with
    ``Settings.photon_capacity`` > 0, ``photon_overflow`` and ``e_photon_dropped`` (see
    :func:`_shower_photon_segments`); with a shower capacity >= 0, ``shower_overflow`` and ``e_shower_dropped`` (see
    :func:`_sampled_shower_parts`); without ``Settings.primary_brem``, ``brem_overflow`` (primary electron tracks
    that would have emitted brem photons); with ``Settings.brem_photon_capacity`` > 0, ``brem_photon_overflow`` and
    ``e_brem_photon_dropped`` (see :func:`_brem_photon_segments`); else empty."""
    s_ = det.settings
    diag = {}
    if _photon_capacity(s_) > 0:
        diag = {"photon_overflow": jnp.zeros((), jnp.int32), "e_photon_dropped": jnp.zeros((), p.vertex.dtype)}
    if _shower_capacity(s_, "primary") >= 0 or _shower_capacity(s_, "secondary") >= 0:
        diag.update(shower_overflow=jnp.zeros((), jnp.int32), e_shower_dropped=jnp.zeros((), p.vertex.dtype))
    if s_.n_brem > 0 and not _primary_brem(s_):
        diag.update(brem_overflow=jnp.zeros((), jnp.int32))
    if s_.n_brem > 0 and _capacity(s_, "brem_photon_capacity", 0) > 0:
        diag.update(brem_photon_overflow=jnp.zeros((), jnp.int32), e_brem_photon_dropped=jnp.zeros((), p.vertex.dtype))
    seg, blocks = _flatten_blocks(_sampled_parts(det, params, tables, p, key, diag))
    return seg, blocks, diag


def _flat_particles(p: Particles) -> Particles:
    return Particles(*(x.reshape((-1,) + x.shape[2:]) for x in p))


def _rows(seg: Segments, sl) -> Segments:
    return Segments(*(x[sl] for x in seg))


def _cat_particles(*ps: Particles) -> Particles:
    return Particles(*(jnp.concatenate(xs, axis=0) for xs in zip(*ps)))


def _secondaries(det: Detector, params, tables, p: Particles, key) -> dict:
    """Unflattened segment parts of one draw with delta rays and bremsstrahlung photons (``Settings.n_delta``,
    ``Settings.n_brem``), keyed by origin: the primary tracks and showers (their keys as without these switches), the
    secondary electrons (Michel and delta rays: stepped with ``secondary_steps``, showers above E_c) and the electrons
    of the photons' first interactions. Returns a dict of lists."""
    return {k: [s for s, _ in v] for k, v in _secondary_parts(det, params, tables, p, key).items()}


def _secondary_parts(det: Detector, params, tables, p: Particles, key, diag=None) -> dict:
    """:func:`_secondaries` with each part's longest segment (``[(Segments, max_len or None), ...]`` per origin)."""
    s_ = det.settings
    if not s_.subcritical_tracks:
        raise ValueError("Settings.n_delta and n_brem need Settings.subcritical_tracks")
    k_sh, k_tr, k_mi = jax.random.split(key, 3)
    k_mi, k_mt = jax.random.split(k_mi)
    ns = s_.secondary_steps or None
    hs = s_.secondary_step if s_.secondary_steps else None
    brem1 = s_.n_brem > 0 and _primary_brem(s_)
    if s_.n_brem > 0 and not brem1:                  # no primary brem: the electron tracks that would emit are reported
        if diag is None:
            raise ValueError("Settings.primary_brem = False needs a diagnostics dict (use sampled_blocks_diag or "
                             "sim.sampled_deposits), so that electron tracks without brem are reported")
        diag["brem_overflow"] = diag["brem_overflow"] + jnp.sum(_track_use(det, params, p) & (jnp.abs(p.pdg) == 11),
                                                                dtype=jnp.int32)
    tr, michel, deltas, ph1 = _step(det, params, tables, p, k_tr, delta=s_.n_delta > 0, brem=brem1)
    if s_.n_brem > 0 and ph1 is None:                # dead slots: the brem photons' draws stay those of the full set
        N0 = p.pdg.shape[0]
        z = jnp.zeros((N0, s_.n_brem), p.vertex.dtype)
        ph1 = Particles(jnp.full((N0, s_.n_brem), 22, jnp.int32), jnp.zeros((N0, s_.n_brem, 3), p.vertex.dtype),
                        jnp.zeros((N0, s_.n_brem, 3), p.vertex.dtype), z, jnp.zeros((N0, s_.n_brem), bool))
    nm = michel.pdg.shape[0]
    sec = michel if deltas is None else _cat_particles(michel, _flat_particles(deltas))
    tr_s, _, _, ph2 = _step(det, params, tables, sec, k_mt, n=ns, step=hs, brem=s_.n_brem > 0)
    # showers only for the SHOWER_SLOTS most energetic secondaries of each track above E_c (sub-critical ones are
    # tracks; Michel electrons never reach E_c, and more than two super-critical delta rays on one track are rare)
    cand = Particles(*(x[:, None] for x in michel))                       # [N, 1 + n_delta]
    if deltas is not None:
        cand = Particles(*(jnp.concatenate([a, b], axis=1) for a, b in zip(cand, deltas)))
    _, pc = _unit(cand.momentum)
    Tc = jnp.sqrt(pc * pc + ME_MEV * ME_MEV) - ME_MEV
    sup = cand.mask & (Tc >= params["ec"])
    idx = jnp.argsort(jnp.where(sup, -Tc, 1.0), axis=1)[:, : min(SHOWER_SLOTS, cand.pdg.shape[1])]
    pick = Particles(*(jnp.take_along_axis(x, idx[..., None] if x.ndim == 3 else idx, axis=1) for x in cand))
    pick = pick._replace(mask=jnp.take_along_axis(sup, idx, axis=1))
    ls = _step_len(s_, hs)
    out = {"primary": [(tr, _step_len(s_)), *_sampled_shower_parts(det, params, p, k_sh, tables, diag)],
           "michel": [(_rows(tr_s, slice(0, nm)), ls)],
           "delta": [*_sampled_shower_parts(det, params, _flat_particles(pick), k_mi, tables, diag, "secondary")],
           "photon": []}
    if deltas is not None:
        out["delta"].insert(0, (_rows(tr_s, slice(nm, None)), ls))
    if s_.n_brem > 0:
        ph = [_flat_particles(x) for x in (ph1, ph2)]
        out["photon"] = [(_brem_photon_segments(det, params, tables, _cat_particles(*ph), jax.random.fold_in(key, 303),
                                                ns, hs, diag), ls)]
    return out
