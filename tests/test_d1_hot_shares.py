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


# ---- study MU2s: merged groups, the uncertainty floor, the group sums for the event jackknife
MU2S = json.loads((D1 / "hot_share_objective_criteria.json").read_text())
HOT_S = MU2S["fits_on_train"]["stochastic"]["hot_shares"]


def test_mu2s_declaration_differs_from_mu2l_only_as_declared():
    import copy
    assert MU2S["model"] == MU2L["model"]
    fm, fl = copy.deepcopy(MU2S["fits_on_train"]["stochastic"]), copy.deepcopy(MU2L["fits_on_train"]["stochastic"])
    assert fm.pop("hot_shares") == HOT_S and fm.pop("jackknife_groups") == 20 and fm.pop("max_nfev") == 150
    assert set(fm.pop("start")) == set(fl.pop("start")) and fl.pop("max_nfev") == 220
    assert fm == fl
    assert MU2S["fits_on_train"]["birks"] is None and MU2S["fits_on_train"]["rest"] == MU2L["fits_on_train"]["rest"]
    assert MU2S["stage_a"]["term"] == "hot_shares" and MU2S["stage_a"]["k_se"] == 2.0


def test_mu2s_groups_sum_the_hot_bins():
    fs.configure_spectrum(SPEC, HOT_S)
    try:
        G = fs.HOT["groups"]
        assert G.shape == (8, 3) and np.all(G.sum(1) == 1.0) and G.sum(0).tolist() == [3.0, 3.0, 2.0]
        assert dict(fs.PARTS)["hot_shares"] == slice(188, None)
        g = grid(10.0 ** np.random.default_rng(8).uniform(-0.9, 3.0, 3000))
        o = fs.full_obs(np, g, np.float64(9000.0), np.int64(20), np.arange(192) % 2, fs.spectrum_np(g))
        assert o.shape == (188 + 4 * 3,)
        h = o[188:]
        fs.configure_spectrum(SPEC, {k: v for k, v in HOT_S.items() if k not in ("groups_log10_mev", "se_floor")})
        raw = fs.hot_shares(np, g, np.float64(9000.0))
        np.testing.assert_allclose(h, (raw.reshape(4, 8) @ G).reshape(-1), rtol=1e-12)
        assert np.all(h[:9] == 0.0) and h[9:].sum() > 0                  # only the 8+ GeV block
        fs.configure_spectrum(SPEC, HOT_S)
        hj = jax.jit(fs.hot_shares, static_argnums=0)(jnp, jnp.asarray(g), jnp.float64(9000.0))
        np.testing.assert_allclose(np.asarray(hj), fs.hot_shares(np, g, np.float64(9000.0)), rtol=1e-10)
    finally:
        fs.configure_spectrum(None)


@pytest.mark.parametrize("edges,msg", [([1.8, 2.0, None], "start"), ([1.7, 2.05, None], "bin edges"),
                                       ([1.7, 2.0, 2.3], "leave hot bins out"), ([1.7, 2.6, None], "empty group"),
                                       ([1.7, 1.7, None], "increase")])
def test_mu2s_bad_groups_fail_closed(edges, msg):
    try:
        with pytest.raises(SystemExit, match=msg):
            fs.configure_spectrum(SPEC, {**HOT_S, "groups_log10_mev": edges})
        with pytest.raises(SystemExit, match="negative"):
            fs.configure_spectrum(SPEC, {**HOT_S, "se_floor": {"abs": -1.0, "rel": 0.0}})
        with pytest.raises(SystemExit, match="exactly abs and rel"):
            fs.configure_spectrum(SPEC, {**HOT_S, "se_floor": {"abs": 0.001}})
    finally:
        fs.configure_spectrum(None)


def test_mu2s_group_sums_cover_every_event_once():
    rng = np.random.default_rng(9)
    n_ev, batch = 103, 10
    stock = rng.normal(size=(n_ev, 5))
    per_batch = [rng.normal(size=5) for _ in range(-(-n_ev // batch))]
    g = fs.group_sums(per_batch, stock, batch, 4)
    assert sum(g["n"]) == n_ev and len(g["n"]) == 4
    np.testing.assert_allclose(np.sum(g["stock"], 0), stock.sum(0), rtol=1e-12)
    np.testing.assert_allclose(np.sum(g["detsim"], 0), np.sum(per_batch, 0), rtol=1e-12)
    for bad in (1, 12):
        with pytest.raises(SystemExit, match="jackknife_groups"):
            fs.group_sums(per_batch, stock, batch, bad)
