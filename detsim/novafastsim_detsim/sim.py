"""The on-device detector simulation: particles -> segments -> cell overlaps -> per-cell response.

Deposits and the plane/cell geometry are this package's; the cell response is scint-fibre-fastsim's: quenching and
looped-fibre transport (``scintfibrefastsim.response.light``, analytic or a ``CellTable`` passed as
``params["optics_table"]``) and the NOvA APD + front end (``scintfibrefastsim.backends.nova_apd``).

``expected`` is deterministic and differentiable in the parameters and the particle kinematics; ``sampled`` adds
the stochastic readout on top of it and, with ``Settings.n_stoch > 0``, draws the showers' deposits too (the
stochastic deposit tier, differentiable in the parameters at fixed random numbers). Both are jitted with the ``Detector`` static and take one event; batch with
``jax.vmap(f, in_axes=(None, None, 0))`` (see :func:`expected_batch`).
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from scintfibrefastsim.backends import nova_apd
from scintfibrefastsim.response import light as cell_light

from . import config, deposits, geometry
from .config import Detector
from .particles import Particles
from .ranges import tables as _range_tables


class Response(NamedTuple):
    """Per-cell expected response ``[n_planes, n_cells]`` and event diagnostics."""

    edep: object    # MeV in scintillator
    evis: object    # MeV after quenching
    pe: object      # expected photoelectrons (photons at the pixel x APD quantum efficiency)
    time: object    # ns, light-weighted mean arrival
    adc: object     # expected DCS peak
    p_hit: object   # probability that the cell is read out
    diag: dict      # e_total, e_scint, e_inert, e_absorber, e_outside, overflow; with the opt-in capacities also
                    # capacity_overflow and e_dropped (Settings.segment_capacity), channel_overflow (channel_capacity),
                    # photon_overflow and e_photon_dropped (photon_capacity, sampled path), shower_overflow and
                    # e_shower_dropped (primary_ and secondary_shower_capacity, sampled path)


class Hits(NamedTuple):
    """One sampled readout, ``[n_planes, n_cells]``."""

    pe: object
    adc: object
    time: object
    hit: object


class SparseHits(NamedTuple):
    """The read-out channels of one event in fixed-size arrays ``[cap]`` (:func:`sparse_hits`): ``index`` the flat
    channel ``plane * n_cells + cell`` (``-1`` in the padding), ``pe``, ``adc`` and ``time`` (0 in the padding), ``n``
    the number of read-out channels and ``overflow`` those beyond ``cap`` (not returned)."""

    index: object
    pe: object
    adc: object
    time: object
    n: object
    overflow: object


@lru_cache(maxsize=None)
def _tables_np():
    return _range_tables()


def tables(dtype):
    T, R = _tables_np()
    return jnp.asarray(T, dtype), jnp.asarray(R, dtype)


def apd_groups(det: Detector):
    """``[P, C]`` crosstalk group of every channel (``Settings.apd_group`` consecutive cells of a plane), or None."""
    n = det.settings.apd_group
    if n <= 0:
        return None
    P, C = det.geometry.n_planes, det.geometry.n_cells
    per = -(-C // n)
    return jnp.asarray(np.arange(P)[:, None] * per + np.arange(C)[None, :] // n, jnp.int32)


def accumulate(det: Detector, params, seg: deposits.Segments, blocks=None, capacity=None) -> Response:
    """Segments to the expected per-cell response. ``blocks`` (static, from ``deposits.sampled_blocks``; used by
    :func:`sampled_deposits` with ``Settings.block_windows``): consecutive row counts of ``seg`` and the longest
    segment of each in cm, so that blocks of short segments use smaller plane and cell windows (the same overlaps, up
    to round-off in the sums over a segment's pieces). With ``capacity`` (default ``Settings.segment_capacity``) the
    rows without energy are dropped first (:func:`compact`) and the blocks are not used."""
    g = det.geometry
    P, C = g.n_planes, g.n_cells
    cap = det.settings.segment_capacity if capacity is None else capacity
    e_total = jnp.sum(jnp.where(seg.mask, seg.edep, 0.0))
    if cap > 0:
        if cap < seg.edep.shape[0]:
            seg, dropped, e_dropped = compact(seg, cap)
        else:                                   # nothing can be dropped: rows without energy add exact zeros
            dropped, e_dropped = jnp.asarray(0, jnp.int32), jnp.zeros((), e_total.dtype)
        blocks = None
    S = seg.edep.shape[0]
    blocks = ((S, None),) if blocks is None else tuple(blocks)
    if sum(n for n, _ in blocks) != S:
        raise ValueError(f"blocks cover {sum(n for n, _ in blocks)} rows, the segments have {S}")
    rs = params["rho_scint"]
    ra = params["rho_abs"] * params["stop_abs"]
    if det.settings.quench_own_dedx:       # MU2f: the mean shower quenches at the scintillator's minimum ionisation
        sh_dedx = rs * params["stoch_dedx"] / params["rho_stop"]
    else:
        sh_dedx = params["shower_dedx"]
    opt, ap = config.optics(params), config.apd(params)
    cols, segcols = [], []
    start = 0
    for n, max_len in blocks:
        sb = deposits.Segments(*(x[start:start + n] for x in seg)) if len(blocks) > 1 else seg
        start += n
        pc = geometry.pieces(det, sb.p0, sb.p1, geometry.windows(det, max_len))
        l_scint = jnp.sum(pc.length, axis=-1)
        l_inert = jnp.maximum(pc.len_box - l_scint, 0.0)
        ri = params["rho_inert"] * params["stop_inert"] * jnp.where(sb.kind != deposits.TRACK,
                                                                   params["shower_inert_scale"], 1.0)
        denom = rs * l_scint + ri * l_inert + ra * pc.len_abs
        has = (denom > 0) & sb.mask
        e_unit = jnp.where(has, sb.edep / jnp.where(has, denom, 1.0), 0.0)        # MeV per scint-equivalent g/cm^2
        e_piece = e_unit[:, None] * rs * pc.length
        dedx = jnp.where(sb.kind == deposits.SHOWER, sh_dedx, e_unit * rs)          # MeV / cm; tracks and pieces: own
        photons, delay = cell_light(e_piece, jnp.broadcast_to(dedx[:, None] / 10.0, e_piece.shape),
                                    pc.distance * 10.0, g.cell(), opt, params.get("optics_table"))
        v_piece = e_piece / (1.0 + opt.birks_kb * dedx[:, None] / 10.0 + opt.birks_kc * (dedx[:, None] / 10.0) ** 2)
        light = nova_apd.photoelectrons(photons, ap)
        if "channel_eff" in params:
            light = light * jnp.reshape(params["channel_eff"], (-1,))[pc.index]
        t_piece = sb.t0[:, None] + (sb.t1 - sb.t0)[:, None] * pc.t_mid + delay
        cols.append([pc.index, e_piece, v_piece, light, light * t_piece])
        segcols.append([e_unit * ri * l_inert, e_unit * ra * pc.len_abs, has, pc.overflow])

    def cat(xs):
        return xs[0].reshape(-1) if len(xs) == 1 else jnp.concatenate([x.reshape(-1) for x in xs])

    idx = cat([c[0] for c in cols])

    def scatter(k):
        return jnp.zeros(P * C, cols[0][k].dtype).at[idx].add(cat([c[k] for c in cols])).reshape(P, C)

    edep, evis, pe, pet = scatter(1), scatter(2), scatter(3), scatter(4)
    lit = pe > 0
    time = jnp.where(lit, pet / jnp.where(lit, pe, 1.0), 0.0)
    if det.settings.channel_capacity > 0:
        adc, p_hit, ch_over = expected_lit(pe, time, ap, det.settings.readout(), apd_groups(det),
                                           det.settings.channel_capacity)
    else:
        adc, p_hit = nova_apd.expected(pe, time, ap, det.settings.readout(), apd_groups(det))
    m = seg.mask
    has = cat([c[2] for c in segcols])
    diag = dict(
        e_total=e_total,
        e_scint=jnp.sum(edep),
        e_inert=jnp.sum(cat([c[0] for c in segcols])),
        e_absorber=jnp.sum(cat([c[1] for c in segcols])),
        e_outside=jnp.sum(jnp.where(m & ~has, seg.edep, 0.0)),
        overflow=jnp.sum(m & cat([c[3] for c in segcols]) & (seg.edep > 0)),
    )
    if cap > 0:
        diag["capacity_overflow"] = dropped
        diag["e_dropped"] = e_dropped
    if det.settings.channel_capacity > 0:
        diag["channel_overflow"] = ch_over
    return Response(edep, evis, pe, time, adc, p_hit, diag)


def expected_lit(pe, time, ap, ro, groups, cap: int):
    """``nova_apd.expected`` evaluated on the lit channels only (charge after the board coupling above zero, at most
    ``cap``); every other channel has no charge, whose expected ADC and hit probability do not depend on the time,
    so it gets the value of a zero-charge channel. Returns ``(adc, p_hit, overflow)``, ``overflow`` counting lit
    channels beyond ``cap`` (they get the zero-charge values too)."""
    q = nova_apd.coupled(pe, groups, ap).reshape(-1)
    t = time.reshape(-1)
    on = q > 0
    n = jnp.sum(on.astype(jnp.int32))
    (idx,) = jnp.nonzero(on, size=cap, fill_value=0)
    valid = jnp.arange(cap) < n
    a_l, p_l = nova_apd.expected(q[idx], t[idx], ap, ro, None)
    a0, p0 = nova_apd.expected(jnp.zeros(1, q.dtype), jnp.zeros(1, q.dtype), ap, ro, None)
    dest = jnp.where(valid, idx, q.shape[0])

    def put(v, v0):
        return jnp.broadcast_to(v0, q.shape).at[dest].set(v, mode="drop").reshape(pe.shape)

    return put(a_l, a0), put(p_l, p0), jnp.maximum(n - cap, 0)


def compact(seg: deposits.Segments, cap: int):
    """``(Segments [cap], dropped, e_dropped)``: the rows that carry energy (``mask`` and ``edep != 0``), in their
    order, padded with empty rows; ``dropped`` counts the rows beyond ``cap`` and ``e_dropped`` is their energy (lost).
    Rows without energy add exact zeros to every output, so with ``dropped == 0`` the response is the one of all
    rows."""
    keep = seg.mask & (seg.edep != 0)
    n = jnp.sum(keep.astype(jnp.int32))
    beyond = keep & (jnp.cumsum(keep.astype(jnp.int32)) > cap)
    e_dropped = jnp.sum(jnp.where(beyond, seg.edep, 0.0))
    (idx,) = jnp.nonzero(keep, size=cap, fill_value=0)
    valid = jnp.arange(cap) < n
    rows = deposits.Segments(*(x[idx] for x in seg))
    rows = rows._replace(edep=jnp.where(valid, rows.edep, 0.0), mask=rows.mask & valid)
    return rows, jnp.maximum(n - cap, 0), e_dropped


@partial(jax.jit, static_argnums=0)
def expected(det: Detector, params, particles: Particles) -> Response:
    """Expected response of one event (``particles`` ``[N]``). ``Settings.segment_capacity`` is not used: most rows of
    the mean deposits carry energy."""
    seg = deposits.from_particles(det, params, tables(particles.vertex.dtype), particles)
    return accumulate(det, params, seg, capacity=0)


@partial(jax.jit, static_argnums=0)
def sampled_deposits(det: Detector, params, particles: Particles, key) -> Response:
    """The response of one draw of the stochastic deposit tier (``Settings.n_stoch > 0``): per-cell deposits and
    expected light of sampled showers, before the readout is sampled."""
    if det.settings.n_stoch <= 0 and not det.settings.track_stoch:
        raise ValueError("sampled_deposits needs Settings.n_stoch > 0 or Settings.track_stoch")
    seg, blocks, extra = deposits.sampled_blocks_diag(det, params, tables(particles.vertex.dtype), particles, key)
    r = accumulate(det, params, seg, blocks if det.settings.block_windows else None)
    return r._replace(diag={**r.diag, **extra}) if extra else r


def readout_key(key):
    """``key`` for the sampled read-out (``nova_apd.sample``), whose photoelectron counts (exact
    ``jax.random.poisson``) JAX draws with the ``threefry2x32`` generator only: the key itself under that generator
    (the default), else a typed ``threefry2x32`` key made of the key's first two words. An ``rbg`` key made with
    ``PRNGKey``, ``split`` and ``fold_in`` has two equal halves, each the ``threefry2x32`` key of the same path, so the
    read-out then draws what it draws under the default generator, per event (not per batch under ``vmap``)."""
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        if "threefry2x32" in str(jax.random.key_impl(key)):
            return key
        data = jax.random.key_data(key)
    else:
        if str(jax.config.jax_default_prng_impl) == "threefry2x32":
            return key
        data = key
    return jax.random.wrap_key_data(data[..., :2], impl="threefry2x32")


@partial(jax.jit, static_argnums=0)
def sampled(det: Detector, params, particles: Particles, key) -> tuple[Response, Hits]:
    """A response and one sampled readout of one event. With ``Settings.n_stoch == 0`` the response is the expected
    one; otherwise it is one draw of the stochastic deposit tier (:func:`sampled_deposits`)."""
    if det.settings.n_stoch > 0 or det.settings.track_stoch:
        key, k_dep = jax.random.split(key)
        r = sampled_deposits(det, params, particles, k_dep)
    else:
        r = expected(det, params, particles)
    return r, Hits(*nova_apd.sample(readout_key(key), r.pe, r.time, config.apd(params), det.settings.readout(),
                                    apd_groups(det)))


def sparse_hits(h: Hits, cap: int) -> SparseHits:
    """The read-out channels of one event (``h.hit``), in channel order, compacted on the device to ``cap`` slots: a
    batch then copies ``cap`` values per field to the host instead of every channel. Channels that are not read out
    are dropped (their sampled charge too); ``overflow`` counts read-out channels beyond ``cap`` and must be 0."""
    if cap <= 0:
        raise ValueError("sparse_hits needs cap > 0")
    on = h.hit.reshape(-1).astype(bool)
    n = jnp.sum(on.astype(jnp.int32))
    (idx,) = jnp.nonzero(on, size=cap, fill_value=0)
    valid = jnp.arange(cap) < n

    def take(x):
        v = x.reshape(-1)[idx]
        return jnp.where(valid, v, jnp.zeros((), v.dtype))

    return SparseHits(jnp.where(valid, idx, -1).astype(jnp.int32), take(h.pe), take(h.adc), take(h.time), n,
                      jnp.maximum(n - cap, 0))


def dense_hits(s: SparseHits, shape) -> Hits:
    """Host-side inverse of :func:`sparse_hits` (NumPy): ``Hits`` of ``shape`` ``(n_planes, n_cells)`` with any
    leading batch axes of ``s``; channels not read out (or beyond the capacity) are 0."""
    index = np.asarray(s.index)
    lead = index.shape[:-1]
    flat = index.reshape(-1, index.shape[-1])
    size = int(np.prod(shape))
    ok = flat >= 0
    rows = np.broadcast_to(np.arange(flat.shape[0])[:, None], flat.shape)[ok]
    cols = flat[ok]
    out = {}
    for f in ("pe", "adc", "time"):
        v = np.asarray(getattr(s, f)).reshape(flat.shape)
        d = np.zeros((flat.shape[0], size), v.dtype)
        d[rows, cols] = v[ok]
        out[f] = d.reshape(*lead, *shape)
    hit = np.zeros((flat.shape[0], size), bool)
    hit[rows, cols] = True
    return Hits(out["pe"], out["adc"], out["time"], hit.reshape(*lead, *shape))


def sampled_deposits_batch(det: Detector, params, particles: Particles, key) -> Response:
    """``sampled_deposits`` over a leading event axis, one key per event."""
    keys = jax.random.split(key, particles.pdg.shape[0])
    return jax.vmap(lambda p, k: sampled_deposits(det, params, p, k))(particles, keys)


def expected_batch(det: Detector, params, particles: Particles) -> Response:
    """``expected`` over a leading event axis."""
    return jax.vmap(lambda p: expected(det, params, p))(particles)


def sampled_batch(det: Detector, params, particles: Particles, key) -> tuple[Response, Hits]:
    """``sampled`` over a leading event axis, one key per event."""
    keys = jax.random.split(key, particles.pdg.shape[0])
    return jax.vmap(lambda p, k: sampled(det, params, p, k))(particles, keys)


def to_numpy(x):
    return jax.tree_util.tree_map(np.asarray, x)
