"""Sub-critical electrons as tracks (Settings.subcritical_tracks) and the shower containment cut and lateral cap
(Settings.shower_containment, Settings.shower_r_cap)."""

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
SUB = ds.Detector(GEOM, replace(DET0.settings, subcritical_tracks=True))
CUT = ds.Detector(GEOM, replace(DET0.settings, shower_containment=0.01, shower_r_cap=3.5))
MU1B = ds.Detector(GEOM, replace(DET0.settings, track_stoch=True, subcritical_tracks=True, shower_containment=0.01,
                                 shower_r_cap=3.5))
BASE = ds.default_params(GEOM)
ME = 0.51099895
WATER = dict(z_over_a=0.55509, i_ev=75.0, cbar=3.5017, x0=0.2400, x1=2.8004, a=0.09116, k=3.4773)


def params(dtype="float64", over=None):
    p = ds.to_device(BASE, dtype)
    p.update({k: jnp.asarray(v, p["x0"].dtype) for k, v in (over or {}).items()})
    return p


def electron(T, vtx=(1.0, 0.5, 30.0), pdg=11, dtype=jnp.float64):
    p = np.sqrt((T + ME) ** 2 - ME ** 2)
    return ds.make([pdg], [list(vtx)], [[0.0, 0.0, p]], dtype=dtype)


def test_defaults_off_and_gev_electrons_unchanged_by_the_track_switch():
    s = DET0.settings
    assert (s.subcritical_tracks, s.shower_containment, s.shower_r_cap) == (False, 0.0, 0.0)
    e = electron(1500.0)
    a, b = sim.expected(DET0, params(), e), sim.expected(SUB, params(), e)
    np.testing.assert_allclose(np.asarray(b.edep), np.asarray(a.edep), rtol=1e-12, atol=1e-12)


def test_electron_stopping_power_and_range_match_estar_water_at_1_mev():
    col, rad = ranges.electron_stopping_power(1.0, WATER, 36.08)
    assert col == pytest.approx(1.849, rel=0.02)                    # ESTAR collision, MeV cm2/g
    T, R = ranges.electron_range_table(mat=WATER, x0=36.08)
    assert np.interp(1.0, T, R) == pytest.approx(0.4367, rel=0.03)  # ESTAR CSDA range, g/cm2
    Tt, Rt = sim.tables(jnp.float64)
    assert Tt.shape[0] == len(particles.TABLE_SPECIES) + 1 == 6                # plus the collision-only electron row


def test_subcritical_electron_is_a_contained_track_of_its_range():
    T = 30.0
    p = params()
    assert T < float(p["ec"])
    r = sim.expected(SUB, p, electron(T))
    d = {k: float(v) for k, v in r.diag.items()}
    assert d["e_total"] == pytest.approx(T, rel=1e-9)
    assert d["e_scint"] + d["e_inert"] + d["e_absorber"] + d["e_outside"] == pytest.approx(T, rel=1e-9)
    Tt, Rt = ranges.electron_range_table()
    reach = np.interp(T, Tt, Rt) / float(p["rho_stop"])
    planes = np.flatnonzero(np.asarray(r.edep).sum(1))
    z_last = GEOM.z_front + (planes[-1] + 0.5) * GEOM.plane_pitch
    assert abs(30.0 + reach - z_last) < GEOM.plane_pitch
    assert (np.asarray(r.edep) > 0).sum() <= 2 * len(planes)          # a track: about a cell per plane, not a shower
    shower = sim.expected(DET0, p, electron(T))
    assert (np.asarray(shower.edep) > 0).sum() > 5 * (np.asarray(r.edep) > 0).sum()


def test_michel_electrons_are_stepped_tracks():
    M = 105.6583755
    pm = np.sqrt((400.0 + M) ** 2 - M ** 2)
    mu = ds.make([-13], [[1.0, 0.5, 30.0]], [[0.0, 0.0, pm]], dtype=jnp.float64)
    keys = jax.random.split(jax.random.PRNGKey(4), 32)
    r = jax.vmap(lambda k: sim.sampled_deposits(MU1B, params(), mu, k))(keys)
    extra = np.asarray(r.diag["e_total"]) - 400.0
    assert np.all(extra > 0.0) and np.all(extra < deposits.MICHEL_EMAX + 1.0)
    tot = np.asarray(r.diag["e_scint"] + r.diag["e_inert"] + r.diag["e_absorber"] + r.diag["e_outside"])
    np.testing.assert_allclose(tot, np.asarray(r.diag["e_total"]), rtol=1e-6)
    # a 400 MeV muon crosses about range / pitch planes; the Michel track adds at most a few
    Tt, Rt = ranges.tables()
    reach = np.interp(400.0, Tt[0], Rt[0]) / float(BASE["rho_stop"])
    n_planes = (np.asarray(r.edep) > 0).any(axis=2).sum(axis=1)
    assert n_planes.max() < reach / GEOM.plane_pitch + 8
    e = sim.expected(MU1B, params(), mu)
    assert float(e.diag["e_total"]) - 400.0 == pytest.approx(deposits.MICHEL_MEAN, rel=1e-6)


def test_containment_cut_keeps_the_energy_and_caps_the_radius():
    p = params()
    e = electron(1000.0)
    prof0 = deposits.shower_profile(DET0, p, e)
    prof = deposits.shower_profile(CUT, p, e)
    assert float(prof.edges[0, -1]) < float(prof0.edges[0, -1])
    assert float(jnp.sum(prof.dF)) == pytest.approx(1.0, rel=1e-12)
    r = sim.expected(CUT, p, e)
    assert float(r.diag["e_total"]) == pytest.approx(1000.0, rel=1e-9)
    seg = deposits.shower_segments(CUT, p, e)
    v = np.asarray(e.vertex)[0]
    off = np.asarray(seg.p0)[0] - v
    rad = np.hypot(off[:, 0], off[:, 1])
    assert rad.max() <= 3.5 * float(p["rm"]) * (1.0 + 1e-9)
    assert np.hypot(*(np.asarray(deposits.shower_segments(DET0, p, e).p0)[0] - v)[:, :2].T).max() > rad.max()


def test_gradients():
    g = ds.Geometry(n_planes=48, n_cells=40)
    det = ds.Detector(g, replace(ds.Detector(g).settings, track_stoch=True, subcritical_tracks=True,
                                 shower_containment=0.01, shower_r_cap=3.5, n_stoch=16))
    base = ds.default_params(g)
    keys = ["rho_stop", "track_xi_scale", "shower_b"]
    ev = ds.make([11, 11], [[2.0, -3.0, 20.0], [-5.0, 4.0, 15.0]],
                 [[0.0, 0.0, np.sqrt(30.5 ** 2 - ME ** 2)], [0.0, 0.0, 800.0]], dtype=jnp.float64)
    key = jax.random.PRNGKey(2)

    def f(theta):
        p = ds.to_device(base, "float64")
        p.update({k: theta[i] for i, k in enumerate(keys)})
        q = reco.readout_charge(sim.sampled_deposits(det, p, ev, key))
        return reco.visible_energy(det, p, q)

    testing.assert_gradient(f, jnp.array([float(base["rho_stop"]), 1.0, float(base["shower_b"])]), rel_step=1e-7,
                            rtol=1e-4)


def test_float32():
    r = sim.sampled_deposits(MU1B, params("float32"), electron(30.0, dtype=jnp.float32), jax.random.PRNGKey(1))
    assert r.edep.dtype == jnp.float32
    d = {k: float(v) for k, v in r.diag.items()}
    assert d["e_scint"] + d["e_inert"] + d["e_absorber"] + d["e_outside"] == pytest.approx(d["e_total"], rel=1e-4)
    assert d["e_total"] == pytest.approx(30.0, rel=1e-4)
