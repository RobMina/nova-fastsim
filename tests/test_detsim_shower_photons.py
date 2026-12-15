"""Settings.n_shower_photons (study MU2h): sampled showers emit transported low-energy photons."""

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import deposits, sim  # noqa: E402

GEOM = ds.Geometry(n_planes=128, n_cells=96)
BASE_S = replace(ds.Detector(GEOM).settings, n_stoch=192, stoch_as_shower=True, quench_own_dedx=True,
                 secondary_steps=24, secondary_step=2.0)
OFF = ds.Detector(GEOM, BASE_S)
ON = ds.Detector(GEOM, replace(BASE_S, n_shower_photons=64))
E0 = 2000.0
T_KIN = np.hypot(E0, 0.51099895) - 0.51099895
KEY = jax.random.PRNGKey(5)


def params(over=None, dtype="float64"):
    p = ds.to_device(ds.default_params(GEOM), dtype)
    p.update({k: jnp.asarray(v, p["x0"].dtype) for k, v in {"stoch_frac": 1.0, **(over or {})}.items()})
    return p


def electron(dtype=jnp.float64):
    return ds.make([11], [[1.0, 0.7, 30.0]], [[0.0, 0.0, E0]], dtype=dtype)


def segs(det, p, dtype=jnp.float64):
    return deposits.sampled_from_particles(det, p, sim.tables(dtype), electron(dtype), KEY)


def energy_by_kind(seg):
    e, k, m = (np.asarray(x) for x in (seg.edep, seg.kind, seg.mask))
    return {kind: float(e[m & (k == kind)].sum()) for kind in (deposits.TRACK, deposits.SHOWER, deposits.PIECE)}


def photons(p, det=ON):
    prof = deposits.shower_profile(det, p, electron(), jnp.zeros((1,)))
    return deposits.shower_photons(det, p, electron(), prof, jax.random.PRNGKey(9))


def test_off_by_default():
    s = ds.Detector(GEOM).settings
    assert s.n_shower_photons == 0 and float(ds.default_params(GEOM)["stoch_gamma_frac"]) == 0.0


def test_zero_fraction_leaves_the_pieces_unchanged():
    a, b = segs(OFF, params()), segs(ON, params({"stoch_gamma_frac": 0.0}))
    ea, eb = energy_by_kind(a), energy_by_kind(b)
    assert eb[deposits.PIECE] == pytest.approx(ea[deposits.PIECE], rel=1e-12)
    assert eb[deposits.TRACK] == pytest.approx(ea[deposits.TRACK], abs=1e-12)
    n = a.p0.shape[0]
    np.testing.assert_allclose(np.asarray(b.p0[:n]), np.asarray(a.p0), rtol=0, atol=0)   # same draws first


def test_spectrum_and_budget():
    p = params({"stoch_gamma_frac": 0.5})                  # more than the slots hold: every slot is full
    ph, e_g = photons(p)
    k = np.linalg.norm(np.asarray(ph.momentum)[0], axis=-1)
    kmin, kmax = ON.settings.shower_photon_kmin, float(p["ec"])
    assert np.all((k >= kmin * (1 - 1e-9)) & (k <= kmax * (1 + 1e-9)))
    cdf = lambda x: (1 / kmin - 1 / x) / (1 / kmin - 1 / kmax)
    assert np.mean(k < 1.0) == pytest.approx(cdf(1.0), abs=0.15)
    assert float(e_g[0]) == pytest.approx(k.sum(), rel=1e-12) and float(e_g[0]) < 0.5 * T_KIN
    p2 = params({"stoch_gamma_frac": 0.01})                # the budget fits in the slots
    ph2, e2 = photons(p2)
    assert float(e2[0]) == pytest.approx(0.01 * T_KIN, rel=1e-9)
    assert int(np.asarray(ph2.mask).sum()) < ON.settings.n_shower_photons



def test_photon_budget_is_capped_at_the_pieces_share():
    # stoch_gamma_frac above stoch_frac would take more energy than the pieces carry: the budget stops at their share
    _, e_g = photons(params({"stoch_frac": 0.01, "stoch_gamma_frac": 0.02}))
    assert float(e_g[0]) == pytest.approx(0.01 * T_KIN, rel=1e-9)

def test_photon_energy_comes_from_the_pieces_and_energy_closes_up_to_escapes():
    f = 0.02
    seg = segs(ON, params({"stoch_gamma_frac": f}))
    e = energy_by_kind(seg)
    assert e[deposits.PIECE] == pytest.approx((1 - f) * T_KIN, rel=1e-9)
    assert 0.0 < e[deposits.TRACK] <= f * T_KIN * (1 + 1e-9)
    assert e[deposits.TRACK] > 0.5 * f * T_KIN             # most photons interact inside the detector


def test_photons_deposit_off_the_shower_core():
    seg = segs(ON, params({"stoch_gamma_frac": 0.05}))
    k, m, e = np.asarray(seg.kind), np.asarray(seg.mask) & (np.asarray(seg.edep) > 0), np.asarray(seg.edep)
    mid = 0.5 * (np.asarray(seg.p0) + np.asarray(seg.p1))
    r = np.hypot(mid[:, 0] - 1.0, mid[:, 1] - 0.7)
    rp = np.average(r[m & (k == deposits.PIECE)], weights=e[m & (k == deposits.PIECE)])
    rg = np.average(r[m & (k == deposits.TRACK)], weights=e[m & (k == deposits.TRACK)])
    assert rg > 3.0 * rp


def test_gradients_finite():
    names = ("stoch_gamma_frac", "stoch_len", "stoch_theta")
    p = params({"stoch_gamma_frac": 0.03})

    def f(x):
        q = dict(p)
        q.update(dict(zip(names, x)))
        return jnp.sum(sim.sampled_deposits(ON, q, electron(), KEY).evis)

    g = np.asarray(jax.grad(f)(jnp.asarray([float(p[n]) for n in names])))
    assert np.all(np.isfinite(g)) and g[0] != 0.0


def test_float32():
    p = params({"stoch_gamma_frac": 0.03}, "float32")
    r = sim.sampled_deposits(ON, p, electron(jnp.float32), KEY)
    assert r.evis.dtype == jnp.float32 and np.isfinite(float(r.evis.sum()))
    d = {k: float(v) for k, v in r.diag.items()}
    assert d["e_total"] <= T_KIN * (1 + 1e-4) and d["e_total"] >= (1 - 0.03) * T_KIN * (1 - 1e-4)
