"""Study MU2g: the declaration's layout, and stoch_frac = 1 leaves no smooth remainder in sampled showers."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import deposits, sim  # noqa: E402

CRIT = Path(__file__).resolve().parents[1] / "benchmarks" / "d1" / "no_haze_criteria.json"
GEOM = ds.Geometry(n_planes=128, n_cells=96)
DET = ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, n_stoch=192, stoch_as_shower=True, quench_own_dedx=True))
KEY = jax.random.PRNGKey(5)


def electron():
    return ds.make([11], [[1.0, 0.7, 30.0]], [[0.0, 0.0, 2000.0]], dtype=jnp.float64)


def params(over):
    p = ds.to_device(ds.default_params(GEOM), "float64")
    p.update({k: jnp.asarray(v, jnp.float64) for k, v in over.items()})
    return p


def test_criteria_layout_matches_the_fit_script():
    c = json.loads(CRIT.read_text())
    fc = c["fits_on_train"]["stochastic"]
    assert "stoch_frac" not in fc["params"]
    assert set(fc["params"]) == set(fc["bounds"]) == set(fc["start"])
    assert all(lo <= fc["start"][n] <= hi for n, (lo, hi) in fc["bounds"].items())
    assert c["fits_on_train"]["birks"] is None and c["model"]["settings"] == {"n_stoch": 256}
    assert c["refit_on_train"]["stochastic"]["fixed"] == {"stoch_frac": 1.0}


def test_no_smooth_remainder_and_energy_closes():
    p = params({"stoch_frac": 1.0})
    seg = deposits.sampled_from_particles(DET, p, sim.tables(jnp.float64), electron(), KEY)
    e, k, m = np.asarray(seg.edep), np.asarray(seg.kind), np.asarray(seg.mask)
    assert e[m & (k == deposits.SHOWER)].sum() == 0.0
    assert e[m & (k == deposits.PIECE)].sum() == pytest.approx(np.hypot(2000.0, 0.51099895) - 0.51099895, rel=1e-9)


def test_expected_path_does_not_depend_on_stoch_frac():
    a = sim.expected(DET, params({"stoch_frac": 1.0}), electron())
    b = sim.expected(DET, params({"stoch_frac": 0.5}), electron())
    np.testing.assert_allclose(np.asarray(a.edep), np.asarray(b.edep), rtol=1e-12, atol=1e-12)
