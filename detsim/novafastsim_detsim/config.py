"""Detector description: static geometry and settings (jit static arguments) and differentiable parameters.

The cell, its optics and the photodetector come from scint-fibre-fastsim: the cell cross-section and fibre default
to ``scintfibrefastsim.geometry.nova_cell_tdr()``, and the optical and APD parameters are that package's
``CellOptics`` and ``APDParams`` fields, keyed ``optics.<field>`` and ``apd.<field>`` in their units (mm, ns, MeV).
Everything else (planes, deposits) is in cm. The defaults are a public caricature of the Near Detector, not the
collaboration's geometry, materials or calibration; a private inputs bundle overrides them through :func:`load`.
"""

from __future__ import annotations

import json
import math
import numbers
import warnings
from dataclasses import asdict, dataclass, field, fields, replace
from types import MappingProxyType

from scintfibrefastsim.backends.nova_apd import NOVA_APD, APDParams, Readout
from scintfibrefastsim.geometry import Cell, nova_cell_tdr
from scintfibrefastsim.response import NOVA_CELL_OPTICS, CellOptics

C_LIGHT = 29.9792458  # cm / ns
_CELL = nova_cell_tdr()
OPTICS_KEYS = tuple(f"optics.{k}" for k in CellOptics._fields)
APD_KEYS = tuple(f"apd.{k}" for k in APDParams._fields)


@dataclass(frozen=True)
class Geometry:
    """Planes of extruded cells, views alternating; lengths in cm, detector frame with z along the beam.

    Uniform by default: equal pitches, cells centred on 0. A real detector gives tables instead (all or none):
    ``plane_z`` [P] (mid-depth z of each plane's scintillator), ``plane_view`` [P], ``cell_u`` [P][C] (transverse
    cell centres, increasing), ``cell_w`` [P][C] (scintillator widths), ``long_centre`` [P] (centre of the cells along
    their length) and ``length`` (cell length). ``cell_width`` and ``cell_depth`` then describe a typical cell for
    the optics; ``face``/``plane_gap``/``z_front`` are not used for placement.
    """

    n_planes: int = 192
    n_cells: int = 96
    cell_width: float = _CELL.width / 10.0   # scintillator interior across the cell (u)
    cell_depth: float = _CELL.depth / 10.0   # scintillator interior along z
    web: float = _CELL.wall / 10.0           # inert wall between neighbouring cells
    face: float = 0.48        # inert front and back wall of a plane
    plane_gap: float = 0.0
    z_front: float = 0.0
    first_view: int = 0       # view of plane 0: 0 = cells along y measuring x, 1 = cells along x measuring y
    readout_end: tuple = (1, 1)  # per view: fibre ends at +w (1) or -w (-1)
    fibre_diameter: float = _CELL.fibre_diameter / 10.0
    looped: bool = _CELL.looped
    loop_extra: float = _CELL.loop_extra / 10.0
    plane_z: tuple | None = None
    plane_view: tuple | None = None
    cell_u: tuple | None = None
    cell_w: tuple | None = None
    long_centre: tuple | None = None
    length: float | None = None
    plane_length: tuple | None = None   # tables only: per-plane cell length (planes of shorter cells), default length
    regions: tuple | None = None        # boxes (x0, x1, y0, y1, z0, z1) of the plane mixture; default: one envelope
    absorbers: tuple = ()               # boxes (x0, x1, y0, y1, z0, z1) of absorber material (e.g. steel plates)

    def __post_init__(self):
        tabs = (self.plane_z, self.plane_view, self.cell_u, self.cell_w, self.long_centre, self.length)
        if any(t is not None for t in tabs) and not all(t is not None for t in tabs):
            raise ValueError("geometry tables: give plane_z, plane_view, cell_u, cell_w, long_centre and length together")
        if self.tabulated:
            P, C = self.n_planes, self.n_cells
            if len(self.plane_z) != P or len(self.plane_view) != P or len(self.long_centre) != P:
                raise ValueError(f"geometry tables: plane tables need {P} entries")
            if len(self.cell_u) != P or any(len(r) != C for r in self.cell_u) or len(self.cell_w) != P \
                    or any(len(r) != C for r in self.cell_w):
                raise ValueError(f"geometry tables: cell tables need {P} x {C} entries")
            if any(b <= a for a, b in zip(self.plane_z[:-1], self.plane_z[1:])):
                raise ValueError("geometry tables: plane_z must increase")
            if any(b <= a for r in self.cell_u for a, b in zip(r[:-1], r[1:])):
                raise ValueError("geometry tables: cell_u must increase within each plane")
            if self.plane_length is not None and (len(self.plane_length) != P or min(self.plane_length) <= 0):
                raise ValueError(f"geometry tables: plane_length needs {P} positive entries")
        elif self.plane_length is not None:
            raise ValueError("plane_length needs the geometry tables")
        for name, boxes in (("regions", self.regions or ()), ("absorbers", self.absorbers)):
            for b in boxes:
                if len(b) != 6 or not (b[0] < b[1] and b[2] < b[3] and b[4] < b[5]):
                    raise ValueError(f"{name}: boxes are (x0, x1, y0, y1, z0, z1) with lo < hi, got {b}")

    @property
    def tabulated(self) -> bool:
        return self.plane_z is not None

    @property
    def cell_pitch(self) -> float:
        """Uniform: width + web. Tables: the smallest cell spacing (it sets the cell window)."""
        if self.tabulated:
            return min(b - a for r in self.cell_u for a, b in zip(r[:-1], r[1:]))
        return self.cell_width + self.web

    @property
    def plane_pitch(self) -> float:
        """Uniform: depth + faces + gap. Tables: the smallest plane spacing (it sets the plane window)."""
        if self.tabulated:
            return min(b - a for a, b in zip(self.plane_z[:-1], self.plane_z[1:]))
        return self.cell_depth + 2.0 * self.face + self.plane_gap

    @property
    def cell_length(self) -> float:
        """The typical (longest) cell length; per plane see :meth:`lengths`."""
        if self.tabulated:
            return float(max(self.plane_length)) if self.plane_length is not None else float(self.length)
        return self.n_cells * self.cell_pitch

    def lengths(self) -> tuple:
        """Per-plane cell length."""
        if self.tabulated and self.plane_length is not None:
            return tuple(float(v) for v in self.plane_length)
        return (self.cell_length,) * self.n_planes

    def region_boxes(self) -> tuple:
        """Boxes of the plane mixture (path in them outside scintillator is inert wall); default the envelope."""
        if self.regions is not None:
            return tuple(tuple(float(v) for v in b) for b in self.regions)
        h = self.half_width
        return ((-h, h, -h, h, self.z_front_edge, self.z_back),)

    @property
    def half_width(self) -> float:
        """Half-size of the transverse envelope (covers the cells and their length)."""
        if self.tabulated:
            u = max(max(abs(r[0]) + w[0], abs(r[-1]) + w[-1]) for r, w in zip(self.cell_u, self.cell_w))
            lc = max(abs(c) + 0.5 * L for c, L in zip(self.long_centre, self.lengths()))
            return max(u, lc)
        return 0.5 * self.cell_length

    @property
    def z_front_edge(self) -> float:
        return self.plane_z[0] - 0.5 * self.plane_pitch if self.tabulated else self.z_front

    @property
    def z_back(self) -> float:
        if self.tabulated:
            return self.plane_z[-1] + 0.5 * self.plane_pitch
        return self.z_front + self.n_planes * self.plane_pitch

    @property
    def scint_fraction(self) -> float:
        """Scintillator volume fraction of the active region."""
        if self.tabulated:
            # real cells only (ragged planes are padded with zero-width cells), and only the spacings between planes of
            # the same mixture region box (a muon catcher's planes, each its own box, are apart by steel or air gaps)
            rows = [[(u, w) for u, w in zip(ru, rw) if w > 0] for ru, rw in zip(self.cell_u, self.cell_w)]
            mean_w = sum(sum(w for _, w in r) for r in rows) / sum(len(r) for r in rows)
            if all(len(r) == self.n_cells for r in rows):
                span_u = sum(r[-1] - r[0] for r in self.cell_u) / self.n_planes / (self.n_cells - 1)
            else:
                wide = [r for r in rows if len(r) > 1]        # a plane with one real cell (or none) has no pitch
                span_u = sum((r[-1][0] - r[0][0]) / (len(r) - 1) for r in wide) / len(wide)
            boxes = self.region_boxes()
            box = [next((i for i, bx in enumerate(boxes) if bx[4] <= z <= bx[5]), -1) for z in self.plane_z]
            dz = [b - a for a, b in zip(self.plane_z[:-1], self.plane_z[1:])]
            keep = [x for x, i, j in zip(dz, box[:-1], box[1:]) if i == j and i >= 0]
            if not keep:
                keep = [sorted(dz)[len(dz) // 2]]
            if len(keep) == len(dz):
                span_z = (self.plane_z[-1] - self.plane_z[0]) / (self.n_planes - 1)
            else:
                span_z = sum(keep) / len(keep)
            return mean_w * self.cell_depth / (span_u * span_z)
        return self.cell_width * self.cell_depth / (self.cell_pitch * self.plane_pitch)

    def view(self, plane: int) -> int:
        return int(self.plane_view[plane]) if self.tabulated else (plane + self.first_view) % 2

    def cell(self) -> Cell:
        """The scint-fibre-fastsim cell of this geometry (mm)."""
        return Cell(width=self.cell_width * 10.0, depth=self.cell_depth * 10.0, length=self.cell_length * 10.0,
                    wall=self.web * 10.0, fibre_diameter=self.fibre_diameter * 10.0, looped=self.looped,
                    loop_extra=self.loop_extra * 10.0)


@dataclass(frozen=True)
class Settings:
    """Discretisation and readout settings (static: they fix array shapes)."""

    n_long: int = 64          # longitudinal shower bins
    n_rad: int = 3            # radial quadrature nodes per lateral component (core, tail)
    n_phi: int = 6            # azimuthal nodes
    n_stoch: int = 0          # stochastic tier: charged-track pieces per shower in sampled events (0 = off)
    stoch_stream_slots: int = 0  # pieces drawn from the original random stream, the rest from their own (0 = all; MU2n)
    stoch_iso: bool = False   # the fraction stoch_iso_frac of the pieces has isotropic directions (MU2o)
    stoch_len_energy: bool = False  # piece length stoch_len * (E / 1 GeV) ** stoch_len_slope, E the shower's (MU2p)
    lat_pcore_hinge: float = 0.0  # MeV; > 0: core fraction x (max(E, hinge) / hinge) ** lat_pcore_slope (MU2q)
    stoch_theta_hinge: float = 0.0  # MeV; > 0: piece tilt x (max(E, hinge) / hinge) ** stoch_theta_slope (MU2r)
    stoch_as_shower: bool = False  # pieces stop and quench as shower particles (shower_inert_scale, shower_dedx)
    quench_own_dedx: bool = False  # pieces quench with their own dE/dx, the mean shower at minimum ionisation (MU2f)
    n_shower_photons: int = 0  # sampled showers: transported photon slots per shower (0 = off; study MU2h)
    shower_photon_kmin: float = 0.2  # MeV: lower end of the shower photons' 1/k^2 spectrum (upper end E_c)
    n_track: int = 256        # track segments per charged track
    track_stoch: bool = False  # sampled path: stepped tracks (straggling, scattering, muon decay at rest)
    track_step: float = 5.0   # cm per track segment
    subcritical_tracks: bool = False  # electrons and positrons below the critical energy are tracks, not showers
    shower_containment: float = 0.0  # cut the longitudinal profile at this tail fraction and renormalise (0 = off)
    shower_r_cap: float = 0.0  # Moliere radii: cap on the radius of every shower node and stochastic piece (0 = off)
    n_delta: int = 0          # sampled path: delta-ray slots per heavy charged track (0 = off)
    delta_tcut: float = 10.0  # MeV: delta rays above this are electrons of their own, below it stay on the track
    n_brem: int = 0           # sampled path: bremsstrahlung photon slots per electron track (0 = off)
    brem_kmin: float = 1.0    # MeV: photons above this leave the track, below it stay on the track
    secondary_steps: int = 0  # steps of secondary electrons (Michel, delta rays, photon electrons; 0 = n_track)
    secondary_step: float = 2.0  # cm per secondary-electron step (with secondary_steps > 0)
    photon_steps: int = 96    # points of a photon's path grid
    photon_step: float = 2.5  # cm between photon path points
    max_segment: float = 15.0  # cm; sets the plane and cell windows of the geometry
    block_windows: bool = False  # smaller plane/cell windows for blocks of short sampled segments (round-off only)
    segment_capacity: int = 0  # rows per sampled event kept for the geometry after dropping empty ones (0 = all)
    photon_capacity: int = 0  # live shower photons per shower call searched and stepped (0 = all; the others lost)
    primary_shower_capacity: int = -1  # showering primaries per event given a sampled shower (-1 = all; others lost)
    secondary_shower_capacity: int = -1  # the same per secondaries' shower call (Michel, delta rays; -1 = all)
    shower_dtype: str = ""  # sampled showers' float type ("" = the run's; "float32" in a float64 run: mixed)
    primary_brem: bool = True  # primary e tracks emit brem photons (False: none, slots kept dead; such tracks reported)
    brem_photon_capacity: int = 0  # live brem photons per event converted and stepped (0 = all; the others lost)
    channel_capacity: int = 0  # lit channels per event given the expected front-end response (0 = all channels)
    readout_capacity: int = 0  # lit channels per sampled event given a Poisson photoelectron draw (0 = all)
    scan_unroll: int = 1      # track steps per iteration of the stepping scans (fewer, fatter loop steps; round-off only)
    apd_group: int = 0        # cells per plane that share an APD / front-end board (crosstalk groups; 0 = none)
    n_samples: int = 8        # readout samples after the hit
    tick: float = 125.0       # ns per readout sample
    dcs_lag: int = 3          # dual-correlated-sampling lag in samples

    def __post_init__(self):
        k = self.scan_unroll
        if isinstance(k, bool) or not isinstance(k, numbers.Integral) or k < 1:     # True would mean a full unroll to JAX
            raise ValueError(f"Settings.scan_unroll must be an integer >= 1, got {k!r}")
        c = self.readout_capacity     # checked here, not at trace time: True == 1 and 2.0 == 2 hash alike in jit caches
        if isinstance(c, bool) or not isinstance(c, numbers.Integral) or c < 0:
            raise ValueError(f"Settings.readout_capacity must be an integer >= 0, got {c!r}")

    def readout(self) -> Readout:
        return Readout(n_samples=self.n_samples, tick=self.tick, dcs_lag=self.dcs_lag)


# Speed presets for the sampled path: per-sample capacities and the scan unroll. Every capacity fails closed (the
# diagnostics count what would be dropped and must be 0), so a preset gives the response of the plain settings up to
# round-off (``scan_unroll``) or says it did not. "muon": single muons (no showering primary; sized on a muon-gun
# sample; the brem-photon capacity acts on events with more slots than it); "electron": electron showers with no
# showering secondary (none can occur without muons: electrons emit no delta rays and Michel electrons come only from
# muons), on a model whose showers are all pieces
# (``stoch_frac`` 1, so the mean shower's ``n_long * 2 n_rad * n_phi`` rows carry no energy; with a mean-shower part
# one shower needs those rows, 2304 at the default binning, and ``capacity_overflow`` reports it).
# ``readout_capacity`` (the lit channels whose photoelectrons ``sim.sampled`` draws) gives the dense draw's hits bit for
# bit; it needs a JAX whose Poisson sampler can be reproduced on a subset (``live_poisson_supported()``: jax 0.12.1,
# partitionable threefry), so ``speed_preset`` sets it only where that holds and otherwise keeps the detector's own
# value (0 by default: the dense draw, same hits) with a warning. So ``SPEED_PRESETS[name]`` is what a preset sets
# where the live draw is supported; apply presets with ``speed_preset``.
# ``SPEED_HIT_CAPACITY``: the read-out channels per event kept by ``sim.sparse_hits``. Both read-only.
SPEED_PRESETS = MappingProxyType({
    "muon": MappingProxyType({"segment_capacity": 512, "channel_capacity": 512, "photon_capacity": 64,
                              "primary_shower_capacity": 0, "brem_photon_capacity": 32, "readout_capacity": 512,
                              "scan_unroll": 4}),
    "electron": MappingProxyType({"segment_capacity": 2048, "channel_capacity": 1024, "secondary_shower_capacity": 0,
                                  "readout_capacity": 1024, "scan_unroll": 4}),
})
SPEED_HIT_CAPACITY = MappingProxyType({"muon": 512, "electron": 1024})


def speed_preset(detector: "Detector", name: str) -> "Detector":
    """``detector`` with the settings of speed preset ``name`` (:data:`SPEED_PRESETS`); the others unchanged.
    ``readout_capacity`` is set only where the live photoelectron draw reproduces the dense one (otherwise the
    detector's own value is kept, 0 by default: the same hits, drawn densely)."""
    if name not in SPEED_PRESETS:
        raise ValueError(f"unknown speed preset {name!r}; known: {sorted(SPEED_PRESETS)}")
    values = dict(SPEED_PRESETS[name])
    if values.get("readout_capacity", 0) and not _live_readout_supported():
        del values["readout_capacity"]
        warnings.warn(f"speed preset {name!r}: this JAX cannot reproduce its Poisson draw on a subset, so the read-out "
                      f"stays dense (readout_capacity {detector.settings.readout_capacity}; the same hits, slower)",
                      RuntimeWarning, stacklevel=2)
    return replace(detector, settings=replace(detector.settings, **values))


def _live_readout_supported() -> bool:
    try:                                                     # imported here: config itself does not import JAX
        from scintfibrefastsim import live_poisson_jax
    except ImportError:                                      # a scint-fibre-fastsim without the live draw
        return False
    return live_poisson_jax.live_poisson_supported()


@dataclass(frozen=True)
class Detector:
    """Geometry plus settings: the static half of a simulation call."""

    geometry: Geometry = field(default_factory=Geometry)
    settings: Settings = field(default_factory=Settings)

    @property
    def plane_window(self) -> int:
        return int(math.ceil(self.settings.max_segment / self.geometry.plane_pitch)) + 1

    @property
    def cell_window(self) -> int:
        return int(math.ceil(self.settings.max_segment / self.geometry.cell_pitch)) + 1

    @property
    def n_channels(self) -> int:
        return self.geometry.n_planes * self.geometry.n_cells


@dataclass(frozen=True)
class Material:
    """Bulk constants used to derive default shower and range parameters (PDG-style values)."""

    name: str
    density: float      # g / cm^3
    x0: float           # radiation length, g / cm^2
    ec: float           # critical energy for electrons, MeV
    stopping: float     # minimum-ionisation stopping power, MeV cm^2 / g


SCINTILLATOR = Material("liquid scintillator (CH2 caricature)", 0.859, 44.77, 93.1, 2.08)
INERT = Material("PVC", 1.30, 19.63, 50.0, 1.78)
ABSORBER = Material("steel", 7.874, 13.84, 21.68, 1.451)


def derived_params(geometry: Geometry = Geometry(), scint: Material = SCINTILLATOR,
                   inert: Material = INERT, absorber: Material = ABSORBER) -> dict:
    """Shower and range constants of the active-region mixture."""
    fs = geometry.scint_fraction
    ms, mi = fs * scint.density, (1.0 - fs) * inert.density
    ws, wi = ms / (ms + mi), mi / (ms + mi)
    x0_g = 1.0 / (ws / scint.x0 + wi / inert.x0)
    x0 = x0_g / (ms + mi)
    ec = ws * scint.ec + wi * inert.ec
    stop_inert = inert.stopping / scint.stopping
    return dict(
        rho_scint=scint.density,
        rho_inert=inert.density,
        stop_inert=stop_inert,
        rho_stop=ms + mi * stop_inert,
        rho_abs=absorber.density,                       # absorber boxes (e.g. muon-catcher steel)
        stop_abs=absorber.stopping / scint.stopping,    # absorber stopping relative to scintillator, per g/cm^2
        x0_abs=absorber.x0 / absorber.density,          # cm, absorber radiation length
        x0=x0,
        ec=ec,
        rm=21.2052 * x0 / ec,
    )


def default_params(geometry: Geometry = Geometry(), scint: Material = SCINTILLATOR,
                   inert: Material = INERT, absorber: Material = ABSORBER) -> dict:
    """Differentiable parameters (host floats); see docs/detsim.md for meanings and units."""
    p = derived_params(geometry, scint, inert, absorber)
    p.update(
        z_eff=7.0,            # effective Z of the lateral shower parametrisation
        shower_b=0.5,         # longitudinal gamma-profile slope b
        shower_tmax_shift=0.0,  # X0 added to the shower maximum
        head_x0=0.0,          # electrons: X0 of on-axis ionisation (E_c per X0) before the shower
        lat_core=1.0,         # scale of the radial core width
        lat_tail=1.0,         # scale of the radial tail width
        lat_pcore=1.0,        # scale of the core energy fraction
        shower_inert_scale=1.0,  # shower particles' inert/scintillator stopping relative to minimum ionisation
        shower_dedx=2.0,      # MeV/cm, mean dE/dx of shower particles for Birks
        stoch_frac=0.5,       # stochastic tier: shower energy fraction in charged-track pieces
        stoch_len=8.0,        # cm, length of a piece
        stoch_dedx=p["rho_stop"] * scint.stopping,  # MeV/cm of a piece (minimum ionisation in the mixture)
        stoch_theta=0.5,      # rad, Rayleigh scale of a piece's tilt from the shower axis
        stoch_iso_frac=0.0,   # fraction of pieces with isotropic directions (Settings.stoch_iso, study MU2o)
        stoch_len_slope=0.0,  # power of the shower energy in the piece length (Settings.stoch_len_energy, study MU2p)
        lat_pcore_slope=0.0,  # power of the shower energy above Settings.lat_pcore_hinge in the core fraction (MU2q)
        stoch_theta_slope=0.0,  # power of the shower energy above Settings.stoch_theta_hinge in the tilt (MU2r)
        stoch_tmax_sigma=0.0,  # X0, standard deviation of each shower's maximum
        stoch_gamma_frac=0.0,  # shower energy fraction emitted as transported photons (Settings.n_shower_photons)
        track_xi_scale=1.0,   # stepped tracks: scale of the Landau width xi (straggling)
        track_ms_scale=1.0,   # stepped tracks: scale of the Highland scattering angle
        mu_capture_mix=0.077,  # mu- nuclear capture probability at rest in the plane mixture (carbon-like)
        mu_capture_abs=0.91,  # mu- capture probability at rest in the absorber (iron)
        reco_scale=1.0,       # visible-to-true energy scale of reco.energy
    )
    p.update({f"optics.{k}": float(v) for k, v in NOVA_CELL_OPTICS._asdict().items()})
    p.update({f"apd.{k}": float(v) for k, v in NOVA_APD._asdict().items()})
    return p


def optics(params) -> CellOptics:
    """The ``CellOptics`` pytree of a parameter dict."""
    return CellOptics(*(params[k] for k in OPTICS_KEYS))


def apd(params) -> APDParams:
    """The ``APDParams`` pytree of a parameter dict."""
    return APDParams(*(params[k] for k in APD_KEYS))


def to_device(params: dict, dtype=None) -> dict:
    """Parameters as JAX arrays of the device float (``NOVA_DEVICE_FLOAT`` when ``dtype`` is None)."""
    import jax.numpy as jnp
    from novafastsim import dtype as nd

    import jax

    dt = nd.compute_dtype() if dtype is None else nd.compute_dtype(str(jnp.dtype(dtype)))
    if dt == jnp.float64 and not jax.config.jax_enable_x64:
        raise RuntimeError("float64 parameters need jax_enable_x64: call novafastsim.dtype.apply_jax_x64() first")
    def conv(v):
        if hasattr(v, "_fields"):                       # a NamedTuple table such as CellTable
            return type(v)(*(jnp.asarray(a, dt) for a in v))
        return jnp.asarray(v, dt)

    return {k: conv(v) for k, v in params.items()}


def _merge(cls, base, overrides: dict, where: str):
    names = {f.name for f in fields(cls)}
    bad = sorted(set(overrides) - names)
    if bad:
        raise KeyError(f"unknown {where} keys: {bad}")
    deep = lambda v: tuple(deep(x) for x in v) if isinstance(v, (list, tuple)) else v
    over = {k: deep(v) for k, v in overrides.items()}
    return replace(base, **over)


def from_dict(cfg: dict) -> tuple[Detector, dict]:
    """``{"geometry": {...}, "settings": {...}, "materials": {...}, "params": {...}}`` over the defaults; unknown keys
    raise. ``materials`` overrides fields of the scintillator, inert and absorber :class:`Material` (``{"scintillator":
    {"density": ..., "x0": ...}, "inert": {...}, "absorber": {...}}``, g/cm3 and g/cm2), from which the derived
    parameters are computed."""
    bad = sorted(set(cfg) - {"geometry", "settings", "materials", "params", "comment"})
    if bad:
        raise KeyError(f"unknown detector-config sections: {bad}")
    geom = _merge(Geometry, Geometry(), cfg.get("geometry", {}), "geometry")
    sett = _merge(Settings, Settings(), cfg.get("settings", {}), "settings")
    mats = cfg.get("materials", {})
    bad = sorted(set(mats) - {"scintillator", "inert", "absorber"})
    if bad:
        raise KeyError(f"unknown materials: {bad}")
    scint = _merge(Material, SCINTILLATOR, mats.get("scintillator", {}), "material")
    inert = _merge(Material, INERT, mats.get("inert", {}), "material")
    absorber = _merge(Material, ABSORBER, mats.get("absorber", {}), "material")
    params = default_params(geom, scint, inert, absorber)
    over = cfg.get("params", {})
    bad = sorted(set(over) - set(params) - {"channel_eff", "optics_table"})
    if bad:
        raise KeyError(f"unknown params keys: {bad}")
    params.update(over)
    return Detector(geom, sett), params


def tables_from_description(desc: dict) -> dict:
    """A detector-config dict (``{"geometry", "materials"}``) from a tabulated detector description, the format the
    private inputs bundle uses for a real detector:

    ``{"constants": {"cell_depth", "cell_width_wide", "cell_width_narrow", "web", "wall", "cell_length"},
    "readout_end": [sx, sy], "materials": {"Scintillator": {"density_g_cm3", "radlen_cm"}, "PVC": {...}},
    "planes": [{"z", "view", "u": [C_p], "narrow": [C_p] or "w": [C_p], "long_centre", optional "length"}, ...],
    optional "regions": [[x0, x1, y0, y1, z0, z1], ...], optional "absorbers": [{"box": [...], "material"}, ...]}``.
    Planes with fewer cells are padded with zero-width cells; "Steel" sets the absorber material.

    Units cm and g/cm3; ``view`` 0 measures x, 1 measures y. The numbers belong to the description, not to this code."""
    k = desc["constants"]
    planes = desc["planes"]
    C = max(len(p["u"]) for p in planes)
    cu, cw = [], []
    for p in planes:
        u = [float(v) for v in p["u"]]
        w = ([float(v) for v in p["w"]] if "w" in p else
             [float(k["cell_width_narrow"] if n else k["cell_width_wide"]) for n in p["narrow"]])
        pitch = (u[-1] - u[0]) / max(len(u) - 1, 1)
        u += [u[-1] + pitch * (j + 1) for j in range(C - len(u))]     # padding cells of zero width (no scintillator)
        w += [0.0] * (C - len(w))
        cu.append(u)
        cw.append(w)
    geom = dict(
        n_planes=len(planes), n_cells=C,
        cell_width=float(k["cell_width_wide"]), cell_depth=float(k["cell_depth"]), web=float(k["web"]),
        face=float(k["wall"]), readout_end=tuple(int(v) for v in desc.get("readout_end", (1, 1))),
        plane_z=[float(p["z"]) for p in planes], plane_view=[int(p["view"]) for p in planes],
        cell_u=cu, cell_w=cw,
        long_centre=[float(p["long_centre"]) for p in planes], length=float(k["cell_length"]),
        first_view=int(planes[0]["view"]),
    )
    if any("length" in p for p in planes):
        geom["plane_length"] = [float(p.get("length", k["cell_length"])) for p in planes]
    if "regions" in desc:
        geom["regions"] = [[float(v) for v in b] for b in desc["regions"]]
    if "absorbers" in desc:
        geom["absorbers"] = [[float(v) for v in b["box"]] for b in desc["absorbers"]]
    materials = {}
    for name, key in (("Scintillator", "scintillator"), ("PVC", "inert"), ("Steel", "absorber")):
        m = desc.get("materials", {}).get(name)
        if m is None:
            continue
        materials[key] = {"density": float(m["density_g_cm3"])}
        if "radlen_cm" in m:
            materials[key]["x0"] = float(m["radlen_cm"]) * float(m["density_g_cm3"])
        if "composition" in m:                       # minimum-ionisation stopping power from the element composition
            from .ranges import material_from_composition, mip_stopping
            c = m["composition"]
            materials[key]["stopping"] = mip_stopping(
                material_from_composition(c["fractions"], c["elements"], float(m["density_g_cm3"])))
    return {"geometry": geom, "materials": materials}


def load_description(path) -> tuple[Detector, dict]:
    """:func:`from_dict` of :func:`tables_from_description` of a description JSON."""
    with open(path) as f:
        return from_dict(tables_from_description(json.load(f)))


def load(path) -> tuple[Detector, dict]:
    """Read a detector-config JSON (e.g. from the private inputs bundle)."""
    with open(path) as f:
        return from_dict(json.load(f))


def to_dict(detector: Detector, params: dict) -> dict:
    """Inverse of :func:`from_dict` (scalar parameters only)."""
    return dict(geometry=asdict(detector.geometry), settings=asdict(detector.settings),
                params={k: float(v) for k, v in params.items() if k not in ("channel_eff", "optics_table")})
