"""Restore v3 spatial states and change only the pre-release event weights."""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.special import expit, logit


ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "results" / "v3_marked_process"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from results.v3_marked_process.activity import face_distance, standardize
from results.v3_marked_process.kernels import Components, KernelLibrary, KernelSetting


BAND_EDGES_J = (1000.0, 10000.0, 100000.0)
BAND_REPRESENTATIVES_J = (316.2278, 3162.2777, 31622.7766, 316227.766)
PLACEBO_SEEDS = (43, 71, 109, 137, 211, 313, 419, 521)
ARMS = ("AB", "CD", "unweighted", "band", "rawJ", "v3_dynamic", "raw_dynamic", "placebo")
PACKET_SCHEMA = "v4_energy_attribution_v1"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _verify(base, hashes):
    for name, expected in hashes.items():
        if _sha(base / name) != expected:
            raise ValueError(f"A frozen v3 input changed: {base / name}")


def energy_weight(energy_j):
    return 1.0 + np.log1p(energy_j / 10000.0)


def frozen_mark_grid(x, z, face_x, recent_total, recent_high, mark):
    """Evaluate the archived mark coefficients for a day's midnight information."""
    fixed = mark["fixed_train_fraction"]
    smoothed_fraction = (recent_high + 20.0 * fixed) / (recent_total + 20.0)
    recent = np.clip(logit(smoothed_fraction) - logit(fixed), -2.0, 2.0)
    z_term = standardize(z, mark["z_scaler"])
    x_term = standardize(face_distance(x, face_x), mark["distance_scaler"]) if mark["distance_active"] else np.zeros(len(x))
    intercept, face_coef, z_coef, recent_coef = mark["coefficient"]
    return expit(intercept + recent_coef * recent + face_coef * x_term[:, None] + z_coef * z_term[None, :])


@dataclass(frozen=True)
class FrozenComponents:
    """A frozen kernel and optional conditional-high-energy reweighting."""

    base: Components
    h_xz: np.ndarray | None = None
    normalizer: float = 1.0

    def at_cells(self, voxels):
        cells = np.asarray(voxels, dtype=int).reshape(-1, 3)
        mass = self.base.at_cells(cells)
        if self.h_xz is None:
            return mass
        return mass * self.h_xz[cells[:, 0], cells[:, 2]] / self.normalizer

    def density_field(self, base_field=None):
        if base_field is None:
            field = self.base.density_field()
        else:
            field = base_field.copy()
        if self.h_xz is not None:
            field *= self.h_xz[:, None, :].astype(field.dtype, copy=False)
            field /= self.normalizer
        return field


@dataclass(frozen=True)
class FrozenV3:
    site: object
    library: KernelLibrary
    settings: dict
    band_weights: np.ndarray
    band_codes: np.ndarray
    mark_audit: dict
    face: np.ndarray
    face_audit: dict
    input_audit: dict

    def mark_grid(self, day):
        history = self.library.history_indices(day)
        x_edges, _, z_edges = self.site.edges
        x = (x_edges[1:] + x_edges[:-1]) / 2.0
        z = (z_edges[1:] + z_edges[:-1]) / 2.0
        return frozen_mark_grid(x, z, self.face[day], history.stop - history.start,
                                np.count_nonzero(self.library.is_cd[history]), self.mark_audit)

    def _marked(self, baseline, day, arm):
        ids = baseline.source_indices[1:]
        if not len(ids):
            return baseline
        lag = np.exp(-(day - self.site.times[ids]) / baseline.tau)
        bands = self.band_codes[ids]
        raw = energy_weight(self.site.energy_j[ids])

        def normalized(weights):
            weighted = lag * weights
            return weighted / weighted.sum()

        if arm == "band":
            relative = normalized(self.band_weights[bands])
        elif arm == "rawJ":
            relative = normalized(raw)
        elif arm == "placebo":
            groups = [np.flatnonzero(bands == i) for i in range(4)]
            draws = []
            for seed in PLACEBO_SEEDS:
                rng = np.random.default_rng(np.random.SeedSequence(
                    [seed, int(self.site.name), self.site.dates[day].toordinal()]))
                shuffled = raw.copy()
                for members in groups:
                    shuffled[members] = raw[rng.permutation(members)]
                draws.append(normalized(shuffled))
            relative = np.mean(draws, axis=0)
        else:
            raise ValueError(f"Unknown energy mark arm: {arm}")
        prior = baseline.weight[0]
        return replace(baseline, weight=np.r_[prior, (1.0 - prior) * relative])

    @staticmethod
    def _dynamic(components, h):
        normalizer = components.integrate_xz(h)
        if not 0.0 < normalizer < 1.0:
            raise ValueError("Expected a nondegenerate dynamic high-energy probability")
        return FrozenComponents(components, h, normalizer)

    def day(self, day, arms=ARMS):
        """Build the specified forecast arms with shared original KDE components."""
        requested = tuple(arms)
        if not set(requested) <= set(ARMS):
            raise ValueError(f"Unrecognized arms: {set(requested) - set(ARMS)}")
        if any(arm not in ("AB", "CD") for arm in requested):
            baseline = self.library.components(day, "all", self.settings["all"])
        raw = self._marked(baseline, day, "rawJ") if set(requested) & {"rawJ", "raw_dynamic"} else None
        h = self.mark_grid(day) if set(requested) & {"v3_dynamic", "raw_dynamic"} else None
        result = {}
        for arm in requested:
            if arm in ("AB", "CD"):
                result[arm] = FrozenComponents(self.library.components(day, arm, self.settings[arm]))
            elif arm == "unweighted":
                result[arm] = FrozenComponents(baseline)
            elif arm == "rawJ":
                result[arm] = FrozenComponents(raw)
            elif arm in ("band", "placebo"):
                result[arm] = FrozenComponents(self._marked(baseline, day, arm))
            else:
                result[arm] = self._dynamic(baseline if arm == "v3_dynamic" else raw, h)
        return result

    def components(self, day, arm):
        return self.day(day, (arm,))[arm]

    def to_packet(self):
        """Serialize every frozen parameter needed to score future release windows."""
        return {
            "schema": PACKET_SCHEMA,
            "site": self.site.name,
            "timezone": "Asia/Shanghai",
            "history_days": 9,
            "forecast_hours": 24,
            "energy_edges_j": list(BAND_EDGES_J),
            "xyz_edges_m": [edge.tolist() for edge in self.site.edges],
            "settings": {group: asdict(setting) for group, setting in self.settings.items()},
            "prior": {group: [axis.tolist() for axis in self.library.prior[group]]
                      for group in ("AB", "CD", "all")},
            "band_weights": self.band_weights.tolist(),
            "mark": self.mark_audit,
            "face": {key: self.face_audit.get(key) for key in ("mapping", "lag_days", "missing_policy", "relative_offset_rule")},
            "audit": self.input_audit,
        }


class PacketLibrary(KernelLibrary):
    def __init__(self, site, prior):
        self.site = site
        self.is_cd = site.energy_j >= 10000.0
        self.day_offsets = np.searchsorted(site.times, np.arange(len(site.dates) + 1))
        self.prior = {**prior, "energy": prior["all"]}
        self._cached_axes = lru_cache(maxsize=72)(self._recent_axes)


def load_packet(site, packet, face):
    """Apply a saved packet to a fresh catalog calendar without training statistics."""
    if (packet["schema"], packet["site"], packet["timezone"], packet["history_days"],
            packet["forecast_hours"], tuple(packet["energy_edges_j"])) != (
            PACKET_SCHEMA, site.name, "Asia/Shanghai", 9, 24, BAND_EDGES_J):
        raise ValueError("The parameter packet does not match the declared site or release protocol")
    for edges, saved in zip(site.edges, packet["xyz_edges_m"], strict=True):
        if not np.array_equal(edges, saved) or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
            raise ValueError("The parameter packet does not match the catalog XYZ grid")
    face = np.asarray(face, dtype=float)
    xyz = np.asarray(site.xyz, dtype=float)
    if (face.shape != (len(site.dates),) or np.isinf(face).any() or
            len(site.times) != len(site.energy_j) or xyz.shape != (len(site.times), 3) or
            not np.all(np.isfinite(site.times)) or np.any(np.diff(site.times) < 0) or
            np.any((site.times < 0) | (site.times >= len(site.dates))) or
            not np.all(np.isfinite(site.energy_j)) or np.any(site.energy_j < 0) or
            not all(np.all((values >= axis[0]) & (values <= axis[-1])) for values, axis in zip(xyz.T, site.edges, strict=True))):
        raise ValueError("Invalid fresh history, XYZ coordinates, energy or face array")
    weights = np.array(packet["band_weights"], dtype=float)
    if weights.shape != (4,) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Invalid frozen band weights")
    prior = {}
    settings = {}
    for group in ("AB", "CD", "all"):
        axes = tuple(np.asarray(values, dtype=float) for values in packet["prior"][group])
        for mass, edges in zip(axes, site.edges, strict=True):
            if (mass.shape != (len(edges) - 1,) or not np.isfinite(mass).all() or
                    (mass <= 0).any() or abs(mass.sum() - 1.0) > 1e-12):
                raise ValueError(f"Invalid frozen {group} prior")
        prior[group] = axes
        setting = KernelSetting(**packet["settings"][group])
        if (not all(np.isfinite(list(asdict(setting).values()))) or min(setting.sigma_xy, setting.sigma_z, setting.tau) <= 0
                or not 0 < setting.prior_fraction <= 1):
            raise ValueError(f"Invalid frozen {group} bandwidth, decay or prior mixture")
        settings[group] = setting
    mark = packet["mark"]
    if (np.size(mark["coefficient"]) != 4 or not np.all(np.isfinite(mark["coefficient"])) or
            not 0 < mark["fixed_train_fraction"] < 1 or
            any(len(mark[key]) != 2 or not np.all(np.isfinite(mark[key])) or mark[key][1] <= 0
                for key in ("distance_scaler", "z_scaler"))):
        raise ValueError("Invalid frozen dynamic mark")
    bands = np.searchsorted(BAND_EDGES_J, site.energy_j, side="right")
    return FrozenV3(site, PacketLibrary(site, prior), settings, weights, bands, mark,
                    face, packet["face"], packet["audit"])


def load_frozen(site):
    """Restore v3 without re-running any optimization or validation selection."""
    audit_path = V3 / site.name / "run_audit.json"
    audit = _json(audit_path)
    protocol = _json(V3 / "protocol_lock.json")
    if audit["site"] != site.name or audit["protocol_lock"] != protocol or _sha(V3 / protocol["protocol"]) != protocol["sha256"]:
        raise ValueError("v3 locked protocol does not reconcile with the site archive")
    if audit["source_hashes"] != site.source_hashes:
        raise ValueError("v3 site input hashes differ from the current canonical sources")
    _verify(ROOT, audit["code_sha256"])
    face_audit = audit["face"]
    _verify(ROOT.parent, face_audit["sources_sha256"])
    face_rows = face_audit["dates"]
    if face_audit["lag_days"] != 2 or [row["date"] for row in face_rows] != [day.isoformat() for day in site.dates]:
        raise ValueError("The v3 D−2 support no longer matches the catalog calendar")
    face = np.array([np.nan if row["face_x_m"] is None else row["face_x_m"] for row in face_rows], dtype=float)
    for row in face_rows:
        if row["anchor_date"] is not None and row["anchor_date"] > row["Dminus2"]:
            raise ValueError(f"Future work-face anchor in v3 on {row['date']}")

    domain = ROOT.parent / f"chazhi_{site.name}_new6" / "config" / "domain.json"
    if tuple(_json(domain)["energy_edges_j"]) != BAND_EDGES_J:
        raise ValueError("Frozen canonical energy-band edges no longer agree with v4")
    training = getattr(site, audit["cohort"]) & (site.split == "train")
    train_events = training[site.times.astype(int)]
    band_codes = np.searchsorted(BAND_EDGES_J, site.energy_j, side="right")
    energy_groups = [site.energy_j[train_events & (band_codes == i)] for i in range(4)]
    weights = np.array([np.median(energy_weight(energies)) if len(energies) else energy_weight(representative)
                        for energies, representative in zip(energy_groups, BAND_REPRESENTATIVES_J, strict=True)])
    if int(train_events.sum()) != audit["mark"]["train_marks"]:
        raise ValueError("The v3 mark training cohort no longer agrees with the input catalog")
    settings = {group: KernelSetting(**audit["spatial"][group]["selected"]) for group in ("AB", "CD", "all")}
    library = KernelLibrary(site, training)
    input_audit = {
        "source_sha256": {audit_path.relative_to(ROOT).as_posix(): _sha(audit_path), **audit["code_sha256"]},
        "site_source_sha256": site.source_hashes, "face_source_sha256": face_audit["sources_sha256"],
        "v3_protocol_lock": protocol, "v3_cohort": audit["cohort"], "training_days": int(training.sum()),
        "band_edges_j": BAND_EDGES_J, "band_weights": weights.tolist(), "band_training_counts": list(map(len, energy_groups)),
        "band_rule": "Median of 1+log1p(E_J/10000) within each v3 eligible training band; fixed representative if empty",
        "empty_band_representatives_j": BAND_REPRESENTATIVES_J,
        "prior_sha256_float64_le": {group: [hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()
                                           for values in axes] for group, axes in library.prior.items()},
        "placebo": {"seeds": PLACEBO_SEEDS, "entropy": "seed, integer site, Gregorian target-day ordinal",
                     "rule": "Within-day pre-release history only; permute raw energy weights within energy band, normalize each permutation, then average component weights"},
    }
    return FrozenV3(site, library, settings, weights, band_codes, audit["mark"], face, face_audit, input_audit)
