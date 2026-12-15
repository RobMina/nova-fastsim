"""Study MU2m: the declaration differs from MU2l's only in n_stoch, and more pieces keep a high-energy shower's pieces
at stoch_dedx where 256 pieces carry more."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from dataclasses import replace  # noqa: E402

from novafastsim_detsim import deposits  # noqa: E402

D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
CRIT = json.loads((D1 / "piece_count_criteria.json").read_text())
MU2L = json.loads((D1 / "fit_photons_criteria.json").read_text())
N_NEW = CRIT["model"]["settings"]["n_stoch"]

GEOM = ds.Geometry(n_planes=128, n_cells=96)


def test_only_n_stoch_changes_from_mu2l():
    m, l_ = copy.deepcopy(CRIT["model"]["settings"]), copy.deepcopy(MU2L["model"]["settings"])
    assert l_.pop("n_stoch") == 256 and m.pop("n_stoch") == N_NEW > 256
    assert m == l_
    assert CRIT["fits_on_train"] == MU2L["fits_on_train"]


def pieces(n_stoch, energy_over_cap):
    """Stochastic pieces of one electron shower whose energy needs ``energy_over_cap`` x 256 pieces at stoch_dedx."""
    det = ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, n_stoch=n_stoch, quench_own_dedx=True))
    p = ds.to_device(ds.default_params(GEOM), "float64")
    p["stoch_frac"] = jnp.asarray(1.0)
    ell = float(np.clip(float(p["stoch_len"]), 0.1, 0.95 * det.settings.max_segment))
    piece = float(p["stoch_dedx"]) * ell
    e0 = energy_over_cap * 256 * piece
    e = ds.make([11], [[1.0, 0.7, 30.0]], [[0.0, 0.0, e0]], dtype=jnp.float64)
    prof = deposits.shower_profile(det, p, e, jnp.zeros((1,)))
    s = deposits.stochastic_segments(det, p, e, prof, jax.random.PRNGKey(5))
    edep, use = np.asarray(s.edep[0]), np.asarray(s.mask[0])
    return edep[use], float(prof.E[0]), piece


def test_more_pieces_keep_stoch_dedx_where_256_carry_more():
    lo, total, piece = pieces(256, 2.0)
    hi, total_hi, _ = pieces(N_NEW, 2.0)
    assert total_hi == pytest.approx(total, rel=1e-12)
    assert lo.sum() == pytest.approx(total, rel=1e-9) and hi.sum() == pytest.approx(total, rel=1e-9)
    assert len(lo) == 256 and lo.max() == pytest.approx(total / 256, rel=1e-9) and lo.min() > 1.9 * piece
    assert len(hi) == int(np.ceil(total / piece)) and hi.max() == pytest.approx(piece, rel=1e-9)


def test_below_the_old_cap_nothing_changes():
    lo, total, piece = pieces(256, 0.5)
    hi, _, _ = pieces(N_NEW, 0.5)
    assert len(lo) == len(hi) == int(np.ceil(total / piece))
    np.testing.assert_allclose(np.sort(lo), np.sort(hi), rtol=1e-12)
