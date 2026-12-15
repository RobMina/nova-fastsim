"""Delta rays of heavy tracks and bremsstrahlung photons of electron tracks in the sampled path (Settings.n_delta,
Settings.n_brem; study MU2)."""

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
testing = pytest.importorskip("hepsimlib.testing")
from novafastsim_detsim import deposits, particles, ranges, reco, sim  # noqa: E402

GEOM = ds.Geometry(n_planes=128, n_cells=96)
DET0 = ds.Detector(GEOM)
MU1B = replace(DET0.settings, track_stoch=True, subcritical_tracks=True, shower_containment=0.01, shower_r_cap=3.5)
MU2 = ds.Detector(GEOM, replace(MU1B, n_delta=8, delta_tcut=10.0, n_brem=3, brem_kmin=1.0, secondary_steps=24,
                                secondary_step=2.0))
BASE = ds.default_params(GEOM)
ME = 0.51099895
MMU = 105.6583755


def params(dtype="float64", over=None):
    p = ds.to_device(BASE, dtype)
    p.update({k: jnp.asarray(v, p["x0"].dtype) for k, v in (over or {}).items()})
    return p


def muon(T, vtx=(1.0, 0.5, 30.0), pdg=-13, dtype=jnp.float64):
    pm = np.sqrt((T + MMU) ** 2 - MMU ** 2)
    return ds.make([pdg], [list(vtx)], [[0.0, 0.0, pm]], dtype=dtype)


def electron(T, vtx=(1.0, 0.5, 30.0), dtype=jnp.float64):
    return ds.make([11], [list(vtx)], [[0.0, 0.0, np.sqrt((T + ME) ** 2 - ME ** 2)]], dtype=dtype)


def test_defaults_off_and_tables_carry_the_collision_row():
    s = DET0.settings
    assert (s.n_delta, s.n_brem, s.secondary_steps) == (0, 0, 0)
    T, R = ranges.tables()
    assert T.shape[0] == len(particles.TABLE_SPECIES) + 1 == ranges.ELECTRON_COLLISION_ROW + 1
    Tc, Rc = ranges.electron_collision_range_table()
    Tf, Rf = ranges.electron_range_table()
    assert np.interp(50.0, Tc, Rc) > np.interp(50.0, Tf, Rf)         # no radiative loss: longer range


def test_gev_electron_showers_keep_their_draw():
    e = electron(1500.0)
    key = jax.random.PRNGKey(3)
    a = sim.sampled_deposits(ds.Detector(GEOM, MU1B), params(), e, key)
    b = sim.sampled_deposits(MU2, params(), e, key)
    np.testing.assert_allclose(np.asarray(b.edep), np.asarray(a.edep), rtol=1e-10, atol=1e-10)


def test_delta_rays_conserve_the_track_energy():
    p = params()
    mu = muon(400.0)
    for k in range(4):
        seg, _, dl, _ = deposits._step(MU2, p, sim.tables(jnp.float64), mu, jax.random.PRNGKey(k), delta=True)
        Td = np.where(np.asarray(dl.mask), np.sqrt(np.sum(np.asarray(dl.momentum) ** 2, -1) + ME ** 2) - ME, 0.0)
        assert float(jnp.sum(seg.edep)) + Td.sum() == pytest.approx(400.0, rel=1e-9)
        assert np.all(Td[np.asarray(dl.mask)] >= 10.0 - 1e-9)


def test_photons_conserve_the_electron_energy():
    p = params()
    e = electron(40.0)
    tab = sim.tables(jnp.float64)
    n_ph = 0
    for k in range(8):
        seg, _, _, ph = deposits._step(MU2, p, tab, e, jax.random.PRNGKey(k), n=24, step=2.0, brem=True)
        k_ph = np.where(np.asarray(ph.mask), np.linalg.norm(np.asarray(ph.momentum), axis=-1), 0.0)
        assert float(jnp.sum(seg.edep)) + k_ph.sum() == pytest.approx(40.0, rel=1e-9)
        assert np.all(k_ph[np.asarray(ph.mask)] >= 1.0 - 1e-9)
        n_ph += int(np.asarray(ph.mask).sum())
    assert n_ph > 0


def test_delta_count_follows_the_free_electron_spectrum():
    """A 1 GeV muon over 4 steps of 5 cm: the mean count above T_cut matches the integral of the spectrum."""
    p = params()
    det = ds.Detector(GEOM, replace(MU2.settings, n_delta=8))
    mu = muon(1000.0)
    tab = sim.tables(jnp.float64)
    keys = jax.random.split(jax.random.PRNGKey(7), 4000)
    f = jax.vmap(lambda k: jnp.sum(deposits._step(det, p, tab, mu, k, n=4, step=5.0, delta=True)[2].mask))
    counts = np.asarray(f(keys), np.float64)
    gam = (1000.0 + MMU) / MMU
    bg2, b2 = gam * gam - 1.0, 1.0 - 1.0 / gam ** 2
    r = ME / MMU
    tmax = 2 * ME * bg2 / (1 + 2 * gam * r + r * r)
    xi = deposits.DELTA_K_ZA * 20.0 * float(p["rho_stop"]) / b2
    tc = 10.0
    expect = xi * ((1 / tc - 1 / tmax) - b2 / tmax * np.log(tmax / tc))
    assert counts.mean() == pytest.approx(expect, abs=5 * np.sqrt(expect / len(keys)) + 0.02 * expect)


def test_delta_angle_is_the_two_body_angle():
    p = params(over={"track_ms_scale": 0.0})
    mu = muon(2000.0)
    tab = sim.tables(jnp.float64)
    found = 0
    for k in range(40):
        _, _, dl, _ = deposits._step(MU2, p, tab, mu, jax.random.PRNGKey(k), delta=True)
        mask = np.asarray(dl.mask)[0]
        if not mask.any():
            continue
        pm = np.asarray(dl.momentum)[0][mask]
        pe = np.linalg.norm(pm, axis=-1)
        Te = np.sqrt(pe ** 2 + ME ** 2) - ME
        ct = pm[:, 2] / pe
        # the muon has lost at most its range-table loss by then: bound the muon momentum by its start and end
        E0 = 2000.0 + MMU
        hi = Te / pe * (E0 + ME) / np.sqrt(E0 ** 2 - MMU ** 2)
        assert np.all(ct >= hi - 1e-9) and np.all(ct <= 1.0)
        found += mask.sum()
    assert found > 0


def test_klein_nishina_and_photon_depth():
    assert float(deposits._klein_nishina(jnp.asarray(1.0))) == pytest.approx(2.112e-25, rel=0.01)
    p = params()
    k = 10.0
    n = 3000
    ph = particles.Particles(jnp.full((n,), 22, jnp.int32), jnp.tile(jnp.array([[0.0, 0.0, 5.0]]), (n, 1)),
                             jnp.tile(jnp.array([[0.0, 0.0, k]]), (n, 1)), jnp.zeros(n), jnp.ones(n, bool))
    det = ds.Detector(GEOM, replace(MU2.settings, photon_steps=400, photon_step=2.0))
    ge = deposits.photon_conversions(det, p, ph, jax.random.PRNGKey(5))
    z = np.asarray(ge.vertex)[:, 2][np.asarray(ge.mask)] - 5.0
    mu_c = deposits.N_AVOGADRO * deposits.DELTA_ZA * float(deposits._klein_nishina(jnp.asarray(k)))
    f = np.log(k / (2 * ME)) / np.log(1000.0 / (2 * ME))
    mu = mu_c * float(p["rho_stop"]) + 7.0 / 9.0 * f / float(p["x0"])                      # 1 / cm
    assert np.asarray(ge.mask).mean() > 0.95
    assert z.mean() == pytest.approx(1.0 / mu, rel=0.06)
    assert np.allclose(np.linalg.norm(np.asarray(ge.momentum), axis=-1),
                       np.sqrt((k + ME) ** 2 - ME ** 2))


def test_muon_event_energy_and_secondaries():
    pm = np.sqrt((800.0 + MMU) ** 2 - MMU ** 2)
    mu = ds.make([-13], [[1.0, 0.5, 30.0]], [[0.0, 0.0, pm]], dtype=jnp.float64)
    keys = jax.random.split(jax.random.PRNGKey(4), 6)
    r = jax.vmap(lambda k: sim.sampled_deposits(MU2, params(), mu, k))(keys)
    tot = np.asarray(r.diag["e_scint"] + r.diag["e_inert"] + r.diag["e_absorber"] + r.diag["e_outside"])
    np.testing.assert_allclose(tot, np.asarray(r.diag["e_total"]), rtol=1e-6)
    # deposited energy: the muon's (it stops) plus its Michel, less escaping photons
    extra = np.asarray(r.diag["e_total"]) - 800.0
    assert np.all(extra < deposits.MICHEL_EMAX + 1.0) and np.all(extra > -50.0)
    parts = deposits._secondaries(MU2, params(), sim.tables(jnp.float64), mu, keys[0])
    assert set(parts) == {"primary", "michel", "delta", "photon"}


def test_gradients():
    g = ds.Geometry(n_planes=48, n_cells=40)
    det = ds.Detector(g, replace(MU2.settings, n_stoch=16, n_delta=4, n_brem=2, secondary_steps=12))
    base = ds.default_params(g)
    keys = ["rho_stop", "track_xi_scale", "shower_b"]
    pm = np.sqrt((300.0 + MMU) ** 2 - MMU ** 2)
    ev = ds.make([13, 11], [[2.0, -3.0, 20.0], [-5.0, 4.0, 15.0]], [[0.0, 0.0, pm], [0.0, 0.0, 800.0]],
                 dtype=jnp.float64)
    key = jax.random.PRNGKey(2)

    def f(theta):
        p = ds.to_device(base, "float64")
        p.update({k: theta[i] for i, k in enumerate(keys)})
        q = reco.readout_charge(sim.sampled_deposits(det, p, ev, key))
        return reco.visible_energy(det, p, q)

    testing.assert_gradient(f, jnp.array([float(base["rho_stop"]), 1.0, float(base["shower_b"])]), rel_step=1e-7,
                            rtol=1e-4)


def test_float32():
    r = sim.sampled_deposits(MU2, params("float32"), muon(400.0, dtype=jnp.float32), jax.random.PRNGKey(1))
    assert r.edep.dtype == jnp.float32
    d = {k: float(v) for k, v in r.diag.items()}
    assert d["e_scint"] + d["e_inert"] + d["e_absorber"] + d["e_outside"] == pytest.approx(d["e_total"], rel=1e-4)
    assert 350.0 < d["e_total"] < 400.0 + deposits.MICHEL_EMAX + 1.0
