"""Mean range-energy tables of charged tracks in scintillator-equivalent column density (host, NumPy).

Bethe mean stopping power with the Sternheimer density effect for a CH2-like scintillator; below beta*gamma = 0.05
the range follows R ~ T^1.75 matched at that point. Radiative losses (muons above ~100 GeV) are not included.

Electrons (``Settings.subcritical_tracks``: electrons and positrons below the critical energy are tracks): the PDG
Moller collision stopping power (used for both charges) with the same density effect, plus the radiative term
(T + m_e) / X0; below 10 keV the range follows R ~ T^1.75.
"""

from __future__ import annotations

import numpy as np

from .particles import MASS, TABLE_SPECIES

K_BETHE = 0.307075   # MeV cm^2 / mol
ME = 0.51099895      # MeV
# polyethylene-like scintillator: Z/A, I (eV), Sternheimer C, x0, x1, a, k
CH2 = dict(z_over_a=0.57034, i_ev=57.4, cbar=3.0016, x0=0.1370, x1=2.5177, a=0.1211, k=3.4292)
X0_CH2 = 44.77       # g / cm^2, polyethylene radiation length


def stopping_power(T, M, mat=CH2):
    """Mean -dE/dx (MeV cm^2 / g) of a singly charged particle of kinetic energy ``T`` and mass ``M`` (MeV)."""
    T = np.asarray(T, np.float64)
    gamma = 1.0 + T / M
    bg2 = gamma * gamma - 1.0
    b2 = bg2 / (gamma * gamma)
    r = ME / M
    tmax = 2.0 * ME * bg2 / (1.0 + 2.0 * gamma * r + r * r)
    I = mat["i_ev"] * 1e-6
    L = 0.5 * np.log(2.0 * ME * bg2 * tmax / (I * I)) - b2 - 0.5 * _delta(bg2, mat)
    return K_BETHE * mat["z_over_a"] / b2 * L


def _delta(bg2, mat):
    """Sternheimer density-effect correction at (beta gamma)^2 = ``bg2``."""
    x = 0.5 * np.log10(np.maximum(bg2, 1e-30))
    ln10x = 2.0 * np.log(10.0) * x - mat["cbar"]
    return np.where(x >= mat["x1"], ln10x,
                    np.where(x >= mat["x0"], ln10x + mat["a"] * np.maximum(mat["x1"] - x, 0.0) ** mat["k"], 0.0))


# PDG mean excitation energies of the elements (eV), by Z
ELEMENT_I_EV = {1: 19.2, 6: 78.0, 7: 82.0, 8: 95.0, 11: 149.0, 14: 173.0, 15: 173.0, 16: 180.0, 17: 174.0, 20: 191.0,
                22: 233.0, 25: 272.0, 26: 286.0, 29: 322.0, 50: 488.0}
MIP_BETA_GAMMA = 3.5


def material_from_composition(fractions: dict, elements: dict, density: float) -> dict:
    """Bethe-formula material constants of a compound (``fractions``: element mass fractions, ``elements``: element
    ``[Z, A]``, ``density`` g/cm3): Z/A, the mean excitation energy by Bragg additivity of ``ELEMENT_I_EV``, and the
    Sternheimer-Peierls general density-effect parameters from I and the plasma energy (condensed media)."""
    za = {e: float(elements[e][0]) / float(elements[e][1]) for e in fractions}
    missing = sorted({int(round(float(elements[e][0]))) for e in fractions} - set(ELEMENT_I_EV))
    if missing:
        raise ValueError(f"no mean excitation energy for Z = {missing}")
    ZA = sum(w * za[e] for e, w in fractions.items()) / sum(fractions.values())
    lnI = (sum(w * za[e] * np.log(ELEMENT_I_EV[int(round(float(elements[e][0])))]) for e, w in fractions.items())
           / sum(w * za[e] for e, w in fractions.items()))
    I = float(np.exp(lnI))
    hw = 28.816 * np.sqrt(density * ZA)                          # plasma energy, eV
    C = 2.0 * np.log(I / hw) + 1.0
    if I < 100.0:
        x1, x0 = 2.0, (0.2 if C < 3.681 else 0.326 * C - 1.0)
    else:
        x1, x0 = 3.0, (0.2 if C < 5.215 else 0.326 * C - 1.5)
    return dict(z_over_a=float(ZA), i_ev=I, cbar=float(C), x0=float(x0), x1=x1, a=float((C - 4.606 * x0) / (x1 - x0) ** 3),
                k=3.0)


def mip_stopping(mat: dict) -> float:
    """Mean stopping power (MeV cm^2 / g) of a muon at beta gamma ``MIP_BETA_GAMMA`` in ``mat``."""
    M = MASS[13]
    T = M * (np.sqrt(1.0 + MIP_BETA_GAMMA ** 2) - 1.0)
    return float(stopping_power(T, M, mat))


def electron_stopping_power(T, mat=CH2, x0=X0_CH2):
    """``(collision, radiative)`` mean -dE/dx (MeV cm^2 / g) of an electron of kinetic energy ``T`` (MeV): the PDG
    Moller form with the density effect, and (T + m_e) / X0 (``x0`` in g / cm^2)."""
    T = np.asarray(T, np.float64)
    gamma = 1.0 + T / ME
    bg2 = gamma * gamma - 1.0
    b2 = bg2 / (gamma * gamma)
    I = mat["i_ev"] * 1e-6
    F = (1.0 - b2) - (2.0 * gamma - 1.0) / (gamma * gamma) * np.log(2.0) + ((gamma - 1.0) / gamma) ** 2 / 8.0
    L = np.log(ME * bg2 * (0.5 * ME * (gamma - 1.0)) / (I * I)) + F - _delta(bg2, mat)
    return 0.5 * K_BETHE * mat["z_over_a"] / b2 * L, (T + ME) / x0


def _integrate(T, S, t_low):
    inv = 1.0 / S
    R = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(T))])
    r_low = t_low / (1.75 * S[0])         # integral of T^0.75 law matched in slope at t_low
    T_lo = t_low * np.linspace(0.0, 1.0, 17)[:-1]
    return np.concatenate([T_lo, T]), np.concatenate([r_low * (T_lo / t_low) ** 1.75, R + r_low])


def range_table(M, n=800, t_max=1e6, bg_low=0.05, mat=CH2):
    """``(T [n+1], R [n+1])`` with ``T[0] = R[0] = 0``: mean CSDA range in g / cm^2."""
    t_low = M * (np.sqrt(1.0 + bg_low ** 2) - 1.0)
    T = np.geomspace(t_low, t_max, n)
    return _integrate(T, stopping_power(T, M, mat), t_low)


def electron_range_table(n=800, t_max=1e6, t_low=0.01, mat=CH2, x0=X0_CH2):
    """``(T [n+16], R [n+16])`` with ``T[0] = R[0] = 0``: mean CSDA range of an electron in g / cm^2 (collision plus
    radiative loss, the radiated energy counted as lost along the track)."""
    T = np.geomspace(t_low, t_max, n)
    col, rad = electron_stopping_power(T, mat, x0)
    return _integrate(T, col + rad, t_low)


def electron_collision_range_table(n=800, t_max=1e6, t_low=0.01, mat=CH2):
    """As :func:`electron_range_table` with the collision loss only (``Settings.n_brem``: photons are drawn)."""
    T = np.geomspace(t_low, t_max, n)
    return _integrate(T, electron_stopping_power(T, mat)[0], t_low)


ELECTRON_COLLISION_ROW = len(TABLE_SPECIES)   # the extra row after TABLE_SPECIES


def tables(n=800):
    """Stacked tables for ``particles.TABLE_SPECIES`` (the track species, then the electron), then the electron's
    collision-only table (row ``ELECTRON_COLLISION_ROW``): ``(T [6, m], R [6, m])``."""
    rows = [electron_range_table(n) if s == 11 else range_table(MASS[s], n) for s in TABLE_SPECIES]
    rows.append(electron_collision_range_table(n))
    return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])
