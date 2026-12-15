"""Study MU2p: the stochastic fit's hot-share term (energy shares of the hottest cells per true-energy class)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
sys.path.insert(0, str(D1))
fs = pytest.importorskip("d1_fit_stochastic")

MU2L = json.loads((D1 / "fit_photons_criteria.json").read_text())
SPEC = MU2L["fits_on_train"]["stochastic"]["cell_spectrum"]
HOT = {"lo_log10_mev": 1.7, "classes_gev": [[6.0, 8.0], [8.0, None]]}


@pytest.fixture
def mu2p():
    fs.configure_spectrum(SPEC, HOT)
    yield
    fs.configure_spectrum(None)


def grid(e, seed=1):
    rng = np.random.default_rng(seed)
    g = np.zeros(192 * 96)
    g[rng.choice(g.size, len(e), replace=False)] = e
    return g.reshape(192, 96)


def test_without_the_term_nothing_changes():
    fs.configure_spectrum(SPEC)
    assert fs.HOT is None and "hot_shares" not in dict(fs.PARTS)
    g = grid(10.0 ** np.random.default_rng(3).uniform(-0.9, 2.6, 3000))
    o = fs.full_obs(np, g, np.float64(9000.0), np.int64(20), np.arange(192) % 2, fs.spectrum_np(g))
    assert o.shape == (35 + 153,)
    fs.configure_spectrum(None)


def test_layout(mu2p):
    names = dict(fs.PARTS)
    assert fs.HOT["k0"] == 27                       # the spectrum bin centred at log10(MeV) 1.75
    assert names["depth_moments"] == slice(186, 188) and names["hot_shares"] == slice(188, None)
    g = grid(np.full(50, 60.0))
    o = fs.full_obs(np, g, np.float64(9000.0), np.int64(20), np.arange(192) % 2, fs.spectrum_np(g))
    assert o.shape == (188 + 2 * 8,)


def test_shares_and_classes(mu2p):
    hot, cold = np.full(10, 1000.0), np.full(90, 10.0 ** 1.5)    # past the top bin; below the first hot bin's reach
    g = grid(np.concatenate([hot, cold]))
    share = hot.sum() / (hot.sum() + cold.sum())
    h = fs.hot_shares(np, g, np.float64(9000.0))                   # class [8, inf) GeV
    assert h.shape == (16,) and np.all(h[:8] == 0.0)
    assert h[-1] == pytest.approx(share, rel=1e-12) and np.all(h[8:-1] == 0.0)
    h = fs.hot_shares(np, g, np.float64(7000.0))                   # class [6, 8) GeV
    assert h[7] == pytest.approx(share, rel=1e-12) and np.all(h[8:] == 0.0)
    assert np.all(fs.hot_shares(np, g, np.float64(5999.0)) == 0.0)  # in no class
    e = 10.0 ** np.random.default_rng(4).uniform(-0.9, 3.0, 4000)
    h = fs.hot_shares(np, grid(e), np.float64(9000.0))[8:]
    full = e[e >= 10.0 ** 1.75].sum() / e.sum()                    # at or above the first hot centre: all of it
    part = e[(e > 10.0 ** 1.65) & (e < 10.0 ** 1.75)].sum() / e.sum()
    assert full <= h.sum() <= full + part


@pytest.mark.parametrize("dtype,tol", [("float64", 1e-10), ("float32", 2e-4)])
def test_numpy_and_jax_agree(mu2p, dtype, tol):
    gs = [grid(10.0 ** np.random.default_rng(s).uniform(-0.9, 3.0, 3000), s) for s in (5, 6)]
    et = np.array([7000.0, 12000.0])
    hn = np.stack([fs.hot_shares(np, g, et_) for g, et_ in zip(gs, et)])
    hj = jax.jit(fs.hot_shares, static_argnums=0)(jnp, jnp.asarray(np.stack(gs), getattr(jnp, dtype)),
                                                  jnp.asarray(et, getattr(jnp, dtype)))
    np.testing.assert_allclose(np.asarray(hj, np.float64), hn, rtol=tol, atol=tol)


def test_gradient_is_finite(mu2p):
    g = jnp.asarray(grid(10.0 ** np.random.default_rng(7).uniform(-0.9, 3.0, 2000)))
    d = jax.grad(lambda s: fs.hot_shares(jnp, g * s, jnp.float64(9000.0)).sum())(1.0)
    assert np.isfinite(float(d))
