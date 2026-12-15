"""Study MU2l: the declaration differs from MU2j's only in the shower-photon slots, and more slots carry a larger budget."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import deposits  # noqa: E402

D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
CRIT = json.loads((D1 / "fit_photons_criteria.json").read_text())
MU2J = json.loads((D1 / "fit_spectrum_criteria.json").read_text())

GEOM = ds.Geometry(n_planes=128, n_cells=96)
E0 = 2000.0


def test_only_the_photon_slots_change_from_mu2j():
    k, j = copy.deepcopy(CRIT["model"]["settings"]), copy.deepcopy(MU2J["model"]["settings"])
    assert (k.pop("n_shower_photons"), j.pop("n_shower_photons")) == (768, 96)
    assert k == j
    assert CRIT["fits_on_train"] == MU2J["fits_on_train"]


def budget_carried(n_slots, frac):
    s = replace(ds.Detector(GEOM).settings, n_stoch=192, stoch_as_shower=True, quench_own_dedx=True,
                n_shower_photons=n_slots)
    det = ds.Detector(GEOM, s)
    p = ds.to_device(ds.default_params(GEOM), "float64")
    p.update({"stoch_frac": jnp.asarray(1.0), "stoch_gamma_frac": jnp.asarray(frac)})
    e = ds.make([11], [[1.0, 0.7, 30.0]], [[0.0, 0.0, E0]], dtype=jnp.float64)
    prof = deposits.shower_profile(det, p, e, jnp.zeros((1,)))
    ph, e_g = deposits.shower_photons(det, p, e, prof, jax.random.PRNGKey(9))
    return float(e_g[0]), float(prof.E[0]), int(np.asarray(ph.mask).sum()), float(p["ec"])


def test_768_slots_carry_a_budget_that_96_cap():
    kmin = 0.2
    _, _, _, ec = budget_carried(96, 0.0)
    mean_k = kmin * ec * np.log(ec / kmin) / (ec - kmin)              # mean of 1/k^2 on [kmin, E_c]
    frac = 0.6 * 768 * mean_k / E0                                    # well inside 768 slots, far above 96
    e768, budget, n768, _ = budget_carried(768, frac)
    e96, _, n96, _ = budget_carried(96, frac)
    assert e768 == pytest.approx(frac * budget, rel=1e-9) and n768 < 768
    assert e96 < 0.5 * frac * budget and n96 == 96
