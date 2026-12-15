"""Minimum-ionisation stopping powers from element compositions (config.tables_from_description; study MU2c)."""

import os
from pathlib import Path

import pytest

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import config, ranges  # noqa: E402

EL = {"H": [1, 1.00794], "C": [6, 12.0107], "Cl": [17, 35.4527], "Fe": [26, 55.845]}


@pytest.mark.parametrize("fr, rho, pdg_min", [
    ({"H": 0.143711, "C": 0.856289}, 0.94, 2.079),                  # polyethylene
    ({"H": 0.048380, "C": 0.384360, "Cl": 0.567260}, 1.30, 1.778),  # polyvinyl chloride
    ({"Fe": 1.0}, 7.874, 1.451),                                    # iron
])
def test_mip_stopping_matches_pdg_minimum(fr, rho, pdg_min):
    mat = ranges.material_from_composition(fr, {e: EL[e] for e in fr}, rho)
    assert ranges.mip_stopping(mat) == pytest.approx(pdg_min, rel=0.015)


def test_unknown_element_fails_closed():
    with pytest.raises(ValueError):
        ranges.material_from_composition({"X": 1.0}, {"X": [92, 238.0]}, 19.0)


def test_description_without_composition_is_unchanged():
    d = {"materials": {"PVC": {"density_g_cm3": 1.3, "radlen_cm": 20.0, "z": 12.0, "a": 25.0}}}  # synthetic
    assert "stopping" not in config.tables_from_description({**_minimal(), **d})["materials"]["inert"]


def _minimal():
    import json
    root = os.environ.get("NOVA_FASTSIM_INPUTS")
    if not root:
        pytest.skip("private inputs not configured")
    desc = json.loads((Path(root) / "nova" / "detector" / "nd_S26-07-01.json").read_text())
    return {k: v for k, v in desc.items() if k != "materials"}


@pytest.mark.skipif(not os.environ.get("NOVA_FASTSIM_INPUTS"), reason="private inputs not configured")
def test_nd_descriptions_get_the_loaded_pvc_ratio():
    """The ND descriptions carry every material's composition, their stopping ratios are those of the compositions,
    and the loaded PVC stops less per g/cm2 than the textbook pure PVC (no description values in this public test)."""
    import json
    root = Path(os.environ["NOVA_FASTSIM_INPUTS"]) / "nova" / "detector"
    for f in ("nd_S26-07-01.json", "nd_S26-07-01_mc.json"):
        desc = json.loads((root / f).read_text())
        s = {}
        for name in ("Scintillator", "PVC", "Steel"):
            m = desc["materials"][name]
            c = m["composition"]
            s[name] = ranges.mip_stopping(
                ranges.material_from_composition(c["fractions"], c["elements"], float(m["density_g_cm3"])))
        det, p = config.load_description(root / f)
        fs = det.geometry.scint_fraction
        assert float(p["stop_inert"]) == pytest.approx(s["PVC"] / s["Scintillator"], rel=1e-12), f
        assert float(p["stop_abs"]) == pytest.approx(s["Steel"] / s["Scintillator"], rel=1e-12), f
        assert float(p["rho_stop"]) == pytest.approx(
            fs * float(p["rho_scint"]) + (1.0 - fs) * float(p["rho_inert"]) * float(p["stop_inert"]), rel=1e-12), f
        pure = config.INERT.stopping / config.SCINTILLATOR.stopping
        assert 0.95 * pure < float(p["stop_inert"]) < pure, f
        assert float(p["stop_abs"]) == pytest.approx(config.ABSORBER.stopping / config.SCINTILLATOR.stopping,
                                                     rel=0.02), f
