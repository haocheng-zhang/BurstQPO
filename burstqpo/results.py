"""Small result containers shared by the independent period-search methods."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

from .references import ReferenceMixin


def _output_path(path, suffix):
    output = Path(path)
    if output.suffix.lower() != suffix:
        output = output.with_suffix(suffix)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _scalar(data, name, default):
    return data[name].item() if name in data.files else default


def _show_progress(label, index, total, enabled):
    """Print a small dependency-free progress bar for long posterior loops."""
    if not enabled:
        return
    interval = max(1, total // 20)
    if index + 1 != total and (index + 1) % interval:
        return
    percent = 100.0 * (index + 1) / total
    print(f"\r[{label}] {percent:5.1f}%", end="", flush=True)
    if index + 1 == total:
        print()


def _posterior_indices(n_samples, max_samples, random_state):
    if max_samples is None or n_samples <= int(max_samples):
        return np.arange(n_samples)
    max_samples = int(max_samples)
    if max_samples <= 0:
        raise ValueError("max_samples must be positive or None")
    return np.random.default_rng(random_state).choice(
        n_samples, max_samples, replace=False,
    )


def _json_safe(value):
    """Return a strict-JSON representation of nested metadata."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class ResultNamespace(SimpleNamespace):
    """Named summary fields; QPO fields remain visible to static IDE completion."""

    amplitude: object
    decay_rate: object
    frequency: object
    period: object
    damping_time: object
    coherence_cycles: object
    quality_factor: object
    time: object
    mean: object
    std: object
    covariance: object
    sample_indices: object


def _namespace(values):
    return ResultNamespace(**values)


def _central_interval(values):
    low, median, high = np.quantile(values, [0.158655, 0.5, 0.841345])
    return (float(median), float(low - median), float(high - median))


def _qpo_indices(metadata, qpo_index, ndim):
    terms = []

    def collect(value):
        if isinstance(value, dict):
            if value.get("name") == "qpo":
                terms.append(value)
            for item in value.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    collect(metadata.get("kernel_function", {}))
    if not terms:
        return None
    try:
        indices = tuple(int(index) for index in terms[qpo_index]["parameter_indices"])
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("invalid QPO kernel metadata") from exc
    if len(indices) != 3 or min(indices) < 0 or max(indices) >= ndim:
        raise ValueError("invalid QPO parameter indices in result metadata")
    return indices


def _qpo_values(samples, metadata, qpo_index, ndim):
    indices = _qpo_indices(metadata, qpo_index, ndim)
    if indices is None:
        return {}
    log_a, log_c, log_f = np.asarray(samples)[..., indices].T
    amplitude, decay_rate, frequency = np.exp(log_a), np.exp(log_c), np.exp(log_f)
    return {
        "amplitude": amplitude,
        "decay_rate": decay_rate,
        "frequency": frequency,
        "period": 1.0 / frequency,
        "damping_time": 1.0 / decay_rate,
        "coherence_cycles": frequency / decay_rate,
        "quality_factor": np.pi * frequency / decay_rate,
    }


def _point_namespace(sample, names, model_metadata):
    values = {name: float(value) for name, value in zip(names, sample)}
    # Keep sampled parameter names authoritative.  A mean model can itself
    # have a parameter called ``amplitude`` (for example FRED), while the
    # derived QPO summary also uses that physical word.  Updating the mapping
    # blindly used to overwrite the FRED amplitude with the QPO amplitude,
    # making H1 GP plots evaluate the trend with the wrong peak height.
    for name, value in _qpo_values(
        np.asarray(sample)[None, :], model_metadata, 0, len(sample)
    ).items():
        derived_name = name if name not in values else f"qpo_{name}"
        values[derived_name] = float(np.asarray(value).reshape(-1)[0])
    return _namespace(values)


@dataclass(frozen=True)
class WWZResult(ReferenceMixin):
    _reference_keys = ("foster1996",)
    tau: np.ndarray
    frequency: np.ndarray
    power: np.ndarray
    coi: np.ndarray
    p_max: float
    amplitude: np.ndarray
    n_eff: np.ndarray
    _c: float = field(default=0.0125, repr=False, compare=False)
    time_unit: str = "unknown"
    time_origin: float = 0.0
    frequency_min: float = np.nan
    frequency_max: float = np.nan
    frequency_step: float = np.nan
    tau_number: int = 0
    n_observations: int = 0
    time: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    values: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    uncertainty: Optional[np.ndarray] = None

    @property
    def period(self): return 1.0 / self.frequency
    @property
    def c(self): return self._c
    @property
    def wwz(self): return self.power
    @property
    def Z(self): return self.power
    @property
    def z_projection(self): return self.project()
    def project(self, *, use_coi=True):
        from .algorithms.wwz import project_wwz
        bounds = (self.time[0], self.time[-1]) if self.time.size else None
        return project_wwz(
            self.power, self.tau, self.frequency, self._c,
            use_coi=use_coi, time_bounds=bounds,
        )
    def find_peaks(
        self, *, use_coi=True, top_n=3, min_period=0.0, prominence=None,
        distance=1, fit_width=5,
    ):
        """Find WWZ peaks.

        ``top_n`` limits the number of returned peaks. ``min_period`` filters
        shorter periods, while ``prominence``, ``distance`` and ``fit_width``
        control peak detection and local Gaussian fitting. ``use_coi`` excludes
        power outside the cone of influence before searching.
        """
        from .algorithms.wwz import find_wwz_peaks
        return find_wwz_peaks(
            self, use_coi=use_coi, top_n=top_n, min_period=min_period,
            prominence=prominence, distance=distance, fit_width=fit_width,
        )
    def plot_wwz(
        self, *, ax=None, projection_ax=None, light_curve_ax=None,
        show_coi=True, mask_coi=False, projection_use_coi=True,
        coi_alpha=0.18, show_projection=True, show_light_curve=False,
        show_colorbar=True, show_colorbar_label=True, save_path=None,
        title="WWZ", cmap="Greys", power_scale="auto", figsize=(12, 7),
        dpi=200, show=False, show_peaks=False, peak_kwargs=None,
        extra_curves=None,
    ):
        """Plot the WWZ map and optional projections.

        ``ax``, ``projection_ax`` and ``light_curve_ax`` accept Matplotlib
        axes. The remaining parameters control COI display, color scaling,
        peak labels, extra curves, output path, figure size, DPI and display.
        """
        from .visualization import plot_wwz
        return plot_wwz(
            self, ax=ax, projection_ax=projection_ax,
            light_curve_ax=light_curve_ax, show_coi=show_coi, mask_coi=mask_coi,
            projection_use_coi=projection_use_coi, coi_alpha=coi_alpha,
            show_projection=show_projection, show_light_curve=show_light_curve,
            show_colorbar=show_colorbar, show_colorbar_label=show_colorbar_label,
            save_path=save_path, title=title, cmap=cmap,
            power_scale=power_scale, figsize=figsize, dpi=dpi, show=show,
            show_peaks=show_peaks, peak_kwargs=peak_kwargs,
            extra_curves=extra_curves,
        )
    @property
    def metadata(self):
        return {"time_unit": self.time_unit, "time_origin": self.time_origin,
                "frequency_min": self.frequency_min, "frequency_max": self.frequency_max,
                "frequency_step": self.frequency_step, "tau_number": self.tau_number or len(self.tau),
                "n_observations": self.n_observations, "c": self._c}
    def save_npz(self, path):
        output = _output_path(path, ".npz")
        np.savez_compressed(output, tau=self.tau, frequency=self.frequency, power=self.power,
                            coi=self.coi, p_max=self.p_max, amplitude=self.amplitude, n_eff=self.n_eff,
                            c=self._c, time_unit=self.time_unit, time_origin=self.time_origin,
                            frequency_min=self.frequency_min, frequency_max=self.frequency_max,
                            frequency_step=self.frequency_step, tau_number=self.tau_number,
                            n_observations=self.n_observations, time=self.time, values=self.values,
                            uncertainty=(np.asarray([]) if self.uncertainty is None
                                         else self.uncertainty))
        return output
    @classmethod
    def load_npz(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            required = {"tau", "frequency", "power", "coi", "p_max", "amplitude", "n_eff"}
            missing = required.difference(data.files)
            if missing: raise ValueError(f"NPZ file is missing WWZ fields: {sorted(missing)}")
            frequency = np.asarray(data["frequency"], float)
            time = np.asarray(data["time"], float) if "time" in data.files else np.asarray([], dtype=float)
            values = np.asarray(data["values"], float) if "values" in data.files else np.asarray([], dtype=float)
            uncertainty = (np.asarray(data["uncertainty"], float)
                           if "uncertainty" in data.files and data["uncertainty"].size else None)
            return cls(np.asarray(data["tau"], float), frequency, np.asarray(data["power"], float),
                       np.asarray(data["coi"], float), float(data["p_max"]),
                       np.asarray(data["amplitude"], float), np.asarray(data["n_eff"], float),
                       float(_scalar(data, "c", 0.0125)), str(_scalar(data, "time_unit", "unknown")),
                       float(_scalar(data, "time_origin", 0.0)), float(_scalar(data, "frequency_min", frequency[0])),
                       float(_scalar(data, "frequency_max", frequency[-1])),
                       float(_scalar(data, "frequency_step", np.nan)), int(_scalar(data, "tau_number", len(data["tau"]))),
                       int(_scalar(data, "n_observations", 0)), time, values, uncertainty)


WWZResults = WWZResult


@dataclass(frozen=True)
class HHTResult(ReferenceMixin):
    """Hilbert-Huang decomposition and instantaneous-frequency result."""

    time: np.ndarray
    values: np.ndarray
    imfs: np.ndarray
    residual: np.ndarray
    instantaneous_amplitude: np.ndarray
    instantaneous_frequency: np.ndarray
    frequency: np.ndarray
    hilbert_spectrum: np.ndarray
    marginal_spectrum: np.ndarray
    method: str = "emd"
    decomposition: str = "emd"
    time_unit: str = "unknown"
    frequency_unit: str = "1/time"
    frequency_min: float = np.nan
    frequency_max: float = np.nan
    frequency_step: float = np.nan
    orthogonality: float = np.nan
    pairwise_orthogonality: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    noise_amplitudes: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    ensemble_size: int = 0

    @property
    def reference_keys(self):
        return ("huang1998", "yan2024") if self.method == "phht" else ("huang1998",)

    @property
    def n_imfs(self):
        return int(self.imfs.shape[0])

    @property
    def amplitude(self):
        """Compatibility alias for instantaneous amplitude."""
        return self.instantaneous_amplitude

    @property
    def instantaneous_freq(self):
        """Compatibility alias for instantaneous frequency."""
        return self.instantaneous_frequency

    @property
    def spectrum(self):
        """Compatibility alias for the binned Hilbert spectrum."""
        return self.hilbert_spectrum

    def plot_hht(
        self, *, axes=None, save_path=None, title=None, cmap="viridis",
        figsize=(7, 5), dpi=300, show=False, imf_indices=None,
        show_residual=False, frequency_range=None, signal_components=None,
        component_labels=None, component_colors=None, spectrum_components=None,
        markers=None, amplitude_max=None, spectrum_facecolor="#402ca8",
        show_signal=False, frequency_scale=1.0, frequency_label=None,
    ):
        """Plot the signal, IMF components, and Hilbert spectrum.

        ``axes`` supplies external Matplotlib axes. ``imf_indices``,
        ``frequency_range`` and ``amplitude_max`` limit displayed data;
        component, marker, color, title, output and display options customize
        the figure.
        """
        from .visualization import plot_hht
        return plot_hht(
            self, axes=axes, save_path=save_path, title=title, cmap=cmap,
            figsize=figsize, dpi=dpi, show=show, imf_indices=imf_indices,
            show_residual=show_residual, frequency_range=frequency_range,
            signal_components=signal_components,
            component_labels=component_labels,
            component_colors=component_colors,
            spectrum_components=spectrum_components, markers=markers,
            amplitude_max=amplitude_max, spectrum_facecolor=spectrum_facecolor,
            show_signal=show_signal, frequency_scale=frequency_scale,
            frequency_label=frequency_label,
        )

    @property
    def metadata(self):
        return {
            "method": self.method,
            "decomposition": self.decomposition,
            "time_unit": self.time_unit,
            "frequency_unit": self.frequency_unit,
            "frequency_min": self.frequency_min,
            "frequency_max": self.frequency_max,
            "frequency_step": self.frequency_step,
            "orthogonality": self.orthogonality,
            "ensemble_size": self.ensemble_size,
            "n_imfs": self.n_imfs,
            "n_observations": int(self.time.size),
        }

    def save_npz(self, path):
        output = _output_path(path, ".npz")
        np.savez_compressed(
            output,
            time=self.time,
            values=self.values,
            imfs=self.imfs,
            residual=self.residual,
            instantaneous_amplitude=self.instantaneous_amplitude,
            instantaneous_frequency=self.instantaneous_frequency,
            frequency=self.frequency,
            hilbert_spectrum=self.hilbert_spectrum,
            marginal_spectrum=self.marginal_spectrum,
            method=self.method,
            decomposition=self.decomposition,
            time_unit=self.time_unit,
            frequency_unit=self.frequency_unit,
            frequency_min=self.frequency_min,
            frequency_max=self.frequency_max,
            frequency_step=self.frequency_step,
            orthogonality=self.orthogonality,
            pairwise_orthogonality=self.pairwise_orthogonality,
            noise_amplitudes=self.noise_amplitudes,
            ensemble_size=self.ensemble_size,
        )
        return output

    @classmethod
    def load_npz(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            required = {
                "time", "values", "imfs", "residual",
                "instantaneous_amplitude", "instantaneous_frequency",
                "frequency", "hilbert_spectrum", "marginal_spectrum",
            }
            missing = required.difference(data.files)
            if missing:
                raise ValueError(f"NPZ file is missing HHT fields: {sorted(missing)}")
            return cls(
                np.asarray(data["time"], float), np.asarray(data["values"], float),
                np.asarray(data["imfs"], float), np.asarray(data["residual"], float),
                np.asarray(data["instantaneous_amplitude"], float),
                np.asarray(data["instantaneous_frequency"], float),
                np.asarray(data["frequency"], float), np.asarray(data["hilbert_spectrum"], float),
                np.asarray(data["marginal_spectrum"], float),
                str(_scalar(data, "method", "emd")), str(_scalar(data, "decomposition", "emd")),
                str(_scalar(data, "time_unit", "unknown")),
                str(_scalar(data, "frequency_unit", "1/time")),
                float(_scalar(data, "frequency_min", np.nan)),
                float(_scalar(data, "frequency_max", np.nan)),
                float(_scalar(data, "frequency_step", np.nan)),
                float(_scalar(data, "orthogonality", np.nan)),
                np.asarray(data["pairwise_orthogonality"], float)
                if "pairwise_orthogonality" in data.files else np.asarray([], dtype=float),
                np.asarray(data["noise_amplitudes"], float)
                if "noise_amplitudes" in data.files else np.asarray([], dtype=float),
                int(_scalar(data, "ensemble_size", 0)),
            )


HHTResults = HHTResult


@dataclass(frozen=True)
class LombScargleResult(ReferenceMixin):
    _reference_keys = ("lomb1976", "scargle1982", "zechmeister2009", "vanderplas2018")
    time: np.ndarray
    values: np.ndarray
    frequency: np.ndarray
    power: np.ndarray
    mode: str
    uncertainty: Optional[np.ndarray] = None
    time_unit: str = "unknown"
    time_origin: float = 0.0
    frequency_min: float = np.nan
    frequency_max: float = np.nan
    frequency_step: float = np.nan
    divide_freq_step: float = 10.0
    normalization: str = "standard"
    fit_mean: bool = True
    @property
    def period(self): return 1.0 / self.frequency
    @property
    def is_generalized(self): return self.mode == "glsp"
    @property
    def metadata(self):
        return {"mode": self.mode, "time_unit": self.time_unit, "time_origin": self.time_origin,
                "frequency_min": self.frequency_min, "frequency_max": self.frequency_max,
                "frequency_step": self.frequency_step, "divide_freq_step": self.divide_freq_step,
                "normalization": self.normalization, "fit_mean": self.fit_mean,
                "n_observations": len(self.time)}
    def find_peaks(
        self, *, top_n=3, min_period=0.0, prominence=None, distance=1,
        fit_width=5,
    ):
        """Find the strongest Lomb-Scargle peaks.

        ``top_n`` and ``min_period`` limit candidates. ``prominence``,
        ``distance`` and ``fit_width`` control detection and peak fitting.
        """
        from .algorithms.lomb_scargle import find_lomb_scargle_peaks
        return find_lomb_scargle_peaks(
            self, top_n=top_n, min_period=min_period, prominence=prominence,
            distance=distance, fit_width=fit_width,
        )
    def plot_lomb_scargle(
        self, *, ax=None, save_path=None, title=None, x_axis="frequency",
        log_x=False, figsize=(8, 4.8), dpi=200, show=False,
        show_peaks=False, peak_label_mode="annotation", peak_kwargs=None,
        extra_curves=None,
    ):
        """Plot the Lomb-Scargle periodogram.

        ``x_axis`` selects frequency or period. ``log_x`` changes the x scale;
        ``show_peaks`` and ``peak_kwargs`` control candidate labels. ``ax``,
        output, title, size, DPI, display and ``extra_curves`` customize the
        figure.
        """
        from .visualization import plot_lomb_scargle
        return plot_lomb_scargle(
            self, ax=ax, save_path=save_path, title=title, x_axis=x_axis,
            log_x=log_x, figsize=figsize, dpi=dpi, show=show,
            show_peaks=show_peaks, peak_label_mode=peak_label_mode,
            peak_kwargs=peak_kwargs, extra_curves=extra_curves,
        )
    def save_npz(self, path):
        output = _output_path(path, ".npz")
        np.savez_compressed(output, time=self.time, values=self.values, frequency=self.frequency,
                            power=self.power, mode=self.mode,
                            uncertainty=np.asarray([]) if self.uncertainty is None else self.uncertainty,
                            time_unit=self.time_unit, time_origin=self.time_origin,
                            frequency_min=self.frequency_min, frequency_max=self.frequency_max,
                            frequency_step=self.frequency_step, divide_freq_step=self.divide_freq_step,
                            normalization=self.normalization, fit_mean=self.fit_mean)
        return output
    @classmethod
    def load_npz(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            required = {"time", "values", "frequency", "power", "mode"}
            missing = required.difference(data.files)
            if missing: raise ValueError(f"NPZ file is missing LSP fields: {sorted(missing)}")
            frequency = np.asarray(data["frequency"], float)
            uncertainty = np.asarray(data["uncertainty"], float) if "uncertainty" in data.files and data["uncertainty"].size else None
            return cls(np.asarray(data["time"], float), np.asarray(data["values"], float), frequency,
                       np.asarray(data["power"], float), str(data["mode"]), uncertainty,
                       str(_scalar(data, "time_unit", "unknown")), float(_scalar(data, "time_origin", 0.0)),
                       float(_scalar(data, "frequency_min", frequency[0])), float(_scalar(data, "frequency_max", frequency[-1])),
                       float(_scalar(data, "frequency_step", np.nan)), float(_scalar(data, "divide_freq_step", 10.0)),
                       str(_scalar(data, "normalization", "standard")), bool(_scalar(data, "fit_mean", True)))


LombScargleResults = LombScargleResult


@dataclass(frozen=True)
class JurkevichResult(ReferenceMixin):
    _reference_keys = ("jurkevich1971",)
    time: np.ndarray
    values: np.ndarray
    period: np.ndarray
    v_norm: np.ndarray
    m: int
    time_unit: str = "unknown"
    time_origin: float = 0.0
    period_min: float = np.nan
    period_max: float = np.nan
    period_step: float = np.nan
    n_observations: int = 0
    total_variance: float = np.nan
    @property
    def statistic(self): return self.v_norm
    @property
    def score(self): return 1.0 - self.v_norm
    @property
    def metadata(self):
        return {"m": self.m, "time_unit": self.time_unit, "time_origin": self.time_origin,
                "period_min": self.period_min, "period_max": self.period_max,
                "period_step": self.period_step, "n_observations": self.n_observations,
                "total_variance": self.total_variance}
    def find_peaks(
        self, *, top_n=3, min_period=0.0, prominence=None, distance=1,
        fit_width=5,
    ):
        """Find candidate Jurkevich period minima.

        ``top_n`` and ``min_period`` limit candidates. ``prominence``,
        ``distance`` and ``fit_width`` control detection and peak fitting.
        """
        from .algorithms.jurkevich import find_jurkevich_peaks
        return find_jurkevich_peaks(
            self, top_n=top_n, min_period=min_period, prominence=prominence,
            distance=distance, fit_width=fit_width,
        )
    def plot_jurkevich(
        self, *, ax=None, save_path=None, title="Jurkevich", x_axis="period",
        log_x=False, figsize=(8, 4.8), dpi=200, show=False,
        show_peaks=False, peak_kwargs=None, extra_curves=None,
    ):
        """Plot the Jurkevich statistic.

        ``x_axis`` selects period or frequency. ``log_x``, peak display,
        external axes, output, title, size, DPI, display and extra curves
        customize the figure.
        """
        from .visualization import plot_jurkevich
        return plot_jurkevich(
            self, ax=ax, save_path=save_path, title=title, x_axis=x_axis,
            log_x=log_x, figsize=figsize, dpi=dpi, show=show,
            show_peaks=show_peaks, peak_kwargs=peak_kwargs,
            extra_curves=extra_curves,
        )
    def save_npz(self, path):
        output = _output_path(path, ".npz")
        np.savez_compressed(output, time=self.time, values=self.values, period=self.period,
                            v_norm=self.v_norm, m=self.m, time_unit=self.time_unit,
                            time_origin=self.time_origin, period_min=self.period_min,
                            period_max=self.period_max, period_step=self.period_step,
                            n_observations=self.n_observations, total_variance=self.total_variance)
        return output
    @classmethod
    def load_npz(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            period = np.asarray(data["period"], float)
            return cls(np.asarray(data["time"], float), np.asarray(data["values"], float), period,
                       np.asarray(data["v_norm"], float), int(data["m"]), str(_scalar(data, "time_unit", "unknown")),
                       float(_scalar(data, "time_origin", 0.0)), float(_scalar(data, "period_min", period[0])),
                       float(_scalar(data, "period_max", period[-1])), float(_scalar(data, "period_step", np.nan)),
                       int(_scalar(data, "n_observations", 0)), float(_scalar(data, "total_variance", np.nan)))


JurkevichResults = JurkevichResult


@dataclass(frozen=True)
class DCFResult(ReferenceMixin):
    _reference_keys = ("edelson1988",)
    time: np.ndarray
    values: np.ndarray
    lag: np.ndarray
    correlation: np.ndarray
    error: np.ndarray
    pair_count: np.ndarray
    delta_tau: float
    c: float
    max_tau: float
    time_unit: str = "unknown"
    time_origin: float = 0.0
    n_observations: int = 0
    sample_std: float = np.nan
    @property
    def tau(self): return self.lag
    @property
    def dcf(self): return self.correlation
    @property
    def metadata(self):
        return {"delta_tau": self.delta_tau, "c": self.c, "max_tau": self.max_tau,
                "time_unit": self.time_unit, "time_origin": self.time_origin,
                "n_observations": self.n_observations, "sample_std": self.sample_std}
    def find_peaks(
        self, *, top_n=3, min_period=0.0, prominence=None, distance=1,
    ):
        """Find positive DCF correlation peaks.

        ``top_n`` and ``min_period`` limit candidates. ``prominence`` and
        ``distance`` control the peak detector.
        """
        from .algorithms.dcf import find_dcf_peaks
        return find_dcf_peaks(
            self, top_n=top_n, min_period=min_period,
            prominence=prominence, distance=distance,
        )
    def plot_dcf(
        self, *, ax=None, save_path=None, title="DCF", figsize=(8, 4.8),
        dpi=200, show=False, show_peaks=False, peak_kwargs=None,
        extra_curves=None,
    ):
        """Plot the DCF correlation and its error bars.

        ``ax``, output, title, size, DPI, display, peak labels and
        ``extra_curves`` customize the figure.
        """
        from .visualization import plot_dcf
        return plot_dcf(
            self, ax=ax, save_path=save_path, title=title, figsize=figsize,
            dpi=dpi, show=show, show_peaks=show_peaks,
            peak_kwargs=peak_kwargs, extra_curves=extra_curves,
        )
    def save_npz(self, path):
        output = _output_path(path, ".npz")
        np.savez_compressed(output, time=self.time, values=self.values, lag=self.lag,
                            correlation=self.correlation, error=self.error, pair_count=self.pair_count,
                            delta_tau=self.delta_tau, c=self.c, max_tau=self.max_tau,
                            time_unit=self.time_unit, time_origin=self.time_origin,
                            n_observations=self.n_observations, sample_std=self.sample_std)
        return output
    @classmethod
    def load_npz(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(np.asarray(data["time"], float), np.asarray(data["values"], float),
                       np.asarray(data["lag"], float), np.asarray(data["correlation"], float),
                       np.asarray(data["error"], float), np.asarray(data["pair_count"], int),
                       float(data["delta_tau"]), float(data["c"]), float(data["max_tau"]),
                       str(_scalar(data, "time_unit", "unknown")), float(_scalar(data, "time_origin", 0.0)),
                       int(_scalar(data, "n_observations", 0)), float(_scalar(data, "sample_std", np.nan)))


DCFResults = DCFResult


@dataclass(frozen=True)
class Z2nResult(ReferenceMixin):
    _reference_keys = ("buccheri1983", "kerr2011")
    event_times: np.ndarray
    frequency: np.ndarray
    statistic: np.ndarray
    n_harmonics: int
    time_origin: float
    time_unit: str = "unknown"
    frequency_min: float = np.nan
    frequency_max: float = np.nan
    frequency_step: float = np.nan
    n_events: int = 0
    local_pvalue: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    global_pvalues: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    n_trials: float = 1.0
    @property
    def z2n(self): return self.statistic
    @property
    def period(self): return 1.0 / self.frequency
    def global_pvalue(self, n_trials=None):
        """Return trial-corrected p-values, optionally with another trial count."""
        if n_trials is None:
            return self.global_pvalues
        from .algorithms.z2n import global_pvalue_from_trials
        return global_pvalue_from_trials(self.local_pvalue, n_trials)
    def z_local_threshold(self, alpha="0.1%"):
        """Return the local Z^2_n threshold for a significance level."""
        from .algorithms.z2n import z2n_local_threshold
        return z2n_local_threshold(alpha, self.n_harmonics)
    def z_global_threshold(self, alpha="0.1%", n_trials=None):
        """Return the global Z^2_n threshold for a significance level."""
        from .algorithms.z2n import z2n_global_threshold
        return z2n_global_threshold(alpha, self.n_harmonics,
                                    self.n_trials if n_trials is None else n_trials)
    z2n_local_threshold = z_local_threshold
    z2n_global_threshold = z_global_threshold
    @property
    def metadata(self):
        return {"n_harmonics": self.n_harmonics, "time_origin": self.time_origin,
                "time_unit": self.time_unit, "frequency_min": self.frequency_min,
                "frequency_max": self.frequency_max, "frequency_step": self.frequency_step,
                "n_events": self.n_events, "n_trials": self.n_trials}
    def find_peaks(
        self, *, top_n=3, min_period=0.0, prominence=None, distance=1,
        fit_width=5,
    ):
        """Find candidate Z^2_n peaks.

        ``top_n`` and ``min_period`` limit candidates. ``prominence``,
        ``distance`` and ``fit_width`` control detection and peak fitting.
        """
        from .algorithms.z2n import find_z2n_peaks
        return find_z2n_peaks(
            self, top_n=top_n, min_period=min_period, prominence=prominence,
            distance=distance, fit_width=fit_width,
        )
    def plot_z2n(
        self, *, ax=None, save_path=None, title=None, x_axis="frequency",
        log_x=False, figsize=(8, 4.8), dpi=200, show=False,
        show_peaks=False, peak_kwargs=None, extra_curves=None,
    ):
        """Plot the Z^2_n periodogram.

        ``x_axis`` selects frequency or period. ``log_x``, peak display,
        external axes, output, title, size, DPI, display and extra curves
        customize the figure.
        """
        from .visualization import plot_z2n
        return plot_z2n(
            self, ax=ax, save_path=save_path, title=title, x_axis=x_axis,
            log_x=log_x, figsize=figsize, dpi=dpi, show=show,
            show_peaks=show_peaks, peak_kwargs=peak_kwargs,
            extra_curves=extra_curves,
        )
    def save_npz(self, path):
        output = _output_path(path, ".npz")
        np.savez_compressed(output, event_times=self.event_times, frequency=self.frequency,
                            statistic=self.statistic, n_harmonics=self.n_harmonics,
                            time_origin=self.time_origin, time_unit=self.time_unit,
                            frequency_min=self.frequency_min, frequency_max=self.frequency_max,
                            frequency_step=self.frequency_step, n_events=self.n_events,
                            local_pvalue=self.local_pvalue, global_pvalues=self.global_pvalues,
                            n_trials=self.n_trials)
        return output
    @classmethod
    def load_npz(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            frequency = np.asarray(data["frequency"], float)
            statistic = np.asarray(data["statistic"], float)
            n_harmonics = int(data["n_harmonics"])
            if "local_pvalue" in data.files or "local_pvalues" in data.files:
                local_pvalue = np.asarray(data["local_pvalue" if "local_pvalue" in data.files else "local_pvalues"], float)
                global_pvalue = np.asarray(data["global_pvalues" if "global_pvalues" in data.files else "global_pvalue"], float)
                n_trials = float(_scalar(data, "n_trials", 1.0))
            else:
                from .algorithms.z2n import (estimate_z2n_trials,
                                             global_pvalue_from_trials,
                                             z2n_single_pvalue)
                local_pvalue = z2n_single_pvalue(statistic, n_harmonics)
                n_trials = estimate_z2n_trials(data["event_times"], frequency)
                global_pvalue = global_pvalue_from_trials(local_pvalue, n_trials)
            return cls(np.asarray(data["event_times"], float), frequency, statistic,
                       n_harmonics, float(data["time_origin"]), str(_scalar(data, "time_unit", "unknown")),
                       float(_scalar(data, "frequency_min", frequency[0])), float(_scalar(data, "frequency_max", frequency[-1])),
                       float(_scalar(data, "frequency_step", np.nan)), int(_scalar(data, "n_events", len(data["event_times"]))),
                       local_pvalue, global_pvalue, n_trials)


Z2nResults = Z2nResult


@dataclass(frozen=True)
class MCMCResult(ReferenceMixin):
    _reference_keys = ("foremanmackey2013",)
    """Posterior samples and diagnostics produced by :func:`run_mcmc`.

    ``samples`` contains the flattened post-burn-in chain, with one parameter
    vector per row.  The ``posterior`` property is provided as the descriptive
    name for this array, while ``samples`` remains available for compatibility
    with the original tuple-returning implementation.
    """

    samples: np.ndarray
    log_probability: np.ndarray
    acceptance_fraction: np.ndarray
    autocorrelation_time: np.ndarray
    model_id: str = ""
    seed: Optional[int] = None
    parameter_names: tuple = ()
    initial: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    start_scale: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    sampler_config: dict = field(default_factory=dict)
    prior_metadata: dict = field(default_factory=dict)
    model_metadata: dict = field(default_factory=dict)
    likelihood_name: str = ""
    extra_metadata: dict = field(default_factory=dict)
    log_prior_values: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=float)
    )
    log_likelihood_values: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=float)
    )
    n_observations: Optional[int] = None
    time: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    counts: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    errors: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))

    @property
    def posterior(self) -> ResultNamespace:
        """Named marginal posterior summaries with central 68% intervals."""
        values = {
            name: _central_interval(self.samples[:, index])
            for index, name in enumerate(self._parameter_labels)
        }
        values.update({
            name: _central_interval(samples)
            for name, samples in _qpo_values(
                self.samples, self.model_metadata, 0, self.ndim
            ).items()
        })
        return _namespace(values)

    @property
    def posterior_samples(self):
        """Flattened posterior samples, shaped ``(n_samples, n_parameters)``."""
        return self.samples

    @property
    def map(self) -> ResultNamespace:
        """Named maximum-a-posteriori point estimate (not an interval)."""
        return _point_namespace(
            self.maximum_a_posteriori_sample, self._parameter_labels,
            self.model_metadata,
        )

    @property
    def mle(self) -> ResultNamespace:
        """Named maximum-likelihood point estimate (not an interval)."""
        return _point_namespace(
            self.maximum_likelihood_sample, self._parameter_labels,
            self.model_metadata,
        )

    @property
    def log_prob(self):
        """Short alias for :attr:`log_probability`."""
        return self.log_probability

    @property
    def log_posterior(self):
        """Alias for :attr:`log_probability`."""
        return self.log_probability

    @property
    def log_prior(self):
        """Per-sample log-prior values, when available."""
        return self.log_prior_values

    @property
    def log_likelihood(self):
        """Per-sample log-likelihood values, when available."""
        return self.log_likelihood_values

    @property
    def acceptance(self):
        """Alias for the per-walker acceptance fractions."""
        return self.acceptance_fraction

    @property
    def autocorr_time(self):
        """Short alias for :attr:`autocorrelation_time`."""
        return self.autocorrelation_time

    @property
    def mean_acceptance_fraction(self):
        """Mean acceptance fraction across walkers."""
        return float(np.mean(self.acceptance_fraction))

    @property
    def ndim(self):
        """Number of fitted parameters."""
        if self.samples.ndim != 2:
            return 0
        return self.samples.shape[1]

    @property
    def n_samples(self):
        """Number of flattened posterior samples."""
        if self.samples.ndim == 0:
            return 0
        return self.samples.shape[0]

    @property
    def n_walkers(self):
        """Number of walkers represented by :attr:`acceptance_fraction`."""
        return self.acceptance_fraction.size

    @property
    def prior(self):
        """Serializable description attached by the prior builder."""
        return self.prior_metadata

    @property
    def models(self):
        """Serializable descriptions of the likelihood model components."""
        return self.model_metadata

    @property
    def parameters(self):
        """Map parameter names to their initial values."""
        return dict(zip(self.parameter_names, self.initial.tolist()))

    @property
    def posterior_by_parameter(self):
        """Map each parameter name to its posterior sample column."""
        return {
            name: self.samples[:, index]
            for index, name in enumerate(self.parameter_names)
        }

    @property
    def posterior_means(self):
        """Map parameter names to posterior sample means."""
        return {
            name: float(value)
            for name, value in zip(
                self._parameter_labels, np.mean(self.samples, axis=0)
            )
        }

    @property
    def posterior_mean(self):
        """Alias for :attr:`posterior_means`."""
        return self.posterior_means

    @property
    def posterior_medians(self):
        """Map parameter names to posterior medians."""
        return {
            name: interval[0]
            for name, interval in self.posterior_1sigma.items()
        }

    @property
    def posterior_standard_deviations(self):
        """Map parameter names to posterior sample standard deviations."""
        return {
            name: float(value)
            for name, value in zip(
                self._parameter_labels, np.std(self.samples, axis=0)
            )
        }

    @property
    def posterior_1sigma(self):
        """Return median and asymmetric central 68% errors by parameter.

        Each value is ``(median, lower_error, upper_error)``. The lower error
        is negative, so the tuple can be displayed directly as
        ``median_{lower_error}^{+upper_error}``.
        """
        quantiles = np.quantile(self.samples, [0.158655, 0.5, 0.841345], axis=0)
        lower, median, upper = quantiles
        return {
            name: (float(center), float(low - center), float(high - center))
            for name, low, center, high in zip(
                self._parameter_labels, lower, median, upper
            )
        }

    @property
    def posterior_1sigma_values(self):
        """Central 68% summaries in parameter-column order."""
        return list(self.posterior_1sigma.values())

    @property
    def maximum_log_posterior(self):
        """Largest sampled log posterior value."""
        return float(np.max(self.log_probability))

    @property
    def maximum_a_posteriori_sample(self):
        """Sample vector with the largest sampled log posterior."""
        return self.samples[int(np.argmax(self.log_probability))].copy()

    @property
    def maximum_a_posteriori_parameters(self):
        """Named parameters at the largest sampled log posterior."""
        return dict(zip(
            self._parameter_labels, self.maximum_a_posteriori_sample.tolist()
        ))

    @property
    def maximum_log_likelihood(self):
        """Largest sampled log likelihood, or NaN for legacy results."""
        if self.log_likelihood_values.size != self.n_samples:
            return float("nan")
        return float(np.max(self.log_likelihood_values))

    @property
    def maximum_likelihood(self):
        """Largest sampled likelihood in linear space.

        This can underflow to zero for long data sets;
        :attr:`maximum_log_likelihood` is normally preferable.
        """
        return float(np.exp(self.maximum_log_likelihood))

    @property
    def maximum_log_prior(self):
        """Largest sampled log-prior value, or NaN for legacy results."""
        if self.log_prior_values.size != self.n_samples:
            return float("nan")
        return float(np.max(self.log_prior_values))

    @property
    def aic(self):
        """AIC using the largest likelihood found in the retained chain."""
        if not np.isfinite(self.maximum_log_likelihood):
            return float("nan")
        return float(2 * self.ndim - 2 * self.maximum_log_likelihood)

    @property
    def bic(self):
        """BIC using the largest retained likelihood and data size."""
        if (self.n_observations is None or self.n_observations <= 0
                or not np.isfinite(self.maximum_log_likelihood)):
            return float("nan")
        return float(
            self.ndim * np.log(self.n_observations)
            - 2 * self.maximum_log_likelihood
        )

    @property
    def maximum_likelihood_sample(self):
        """Sample vector with the largest likelihood."""
        if self.log_likelihood_values.size != self.n_samples:
            raise ValueError(
                "log-likelihood values are unavailable in this result; "
                "MLE cannot be computed"
            )
        return self.samples[int(np.argmax(self.log_likelihood_values))].copy()

    @property
    def maximum_likelihood_parameters(self):
        """Named parameters at the largest sampled likelihood."""
        return dict(zip(
            self._parameter_labels, self.maximum_likelihood_sample.tolist()
        ))

    @property
    def _parameter_labels(self):
        if len(self.parameter_names) == self.ndim:
            return self.parameter_names
        return tuple(f"theta_{index}" for index in range(self.ndim))

    def parameter(self, name):
        """Return posterior samples for one named parameter."""
        try:
            index = self.parameter_names.index(str(name))
        except ValueError as exc:
            raise KeyError(f"unknown parameter: {name}") from exc
        return self.samples[:, index]

    def summary(self):
        """Return commonly used posterior summaries as a serializable dict."""
        return _json_safe({
            "mean": self.posterior_means,
            "standard_deviation": self.posterior_standard_deviations,
            "one_sigma": self.posterior_1sigma,
            "maximum_log_posterior": self.maximum_log_posterior,
            "maximum_a_posteriori_parameters": (
                self.maximum_a_posteriori_parameters
            ),
            "maximum_log_likelihood": self.maximum_log_likelihood,
            "maximum_likelihood": self.maximum_likelihood,
            "maximum_likelihood_parameters": (
                self.maximum_likelihood_parameters
                if self.log_likelihood_values.size == self.n_samples else None
            ),
            "aic": self.aic,
            "bic": self.bic,
        })

    def plot_corner(
        self, *, parameters=None, truths=None, bins=30, max_points=5000,
        color="tab:blue", save_path=None, dpi=300, show=False, figsize=None,
        contours=True,
    ):
        """Plot one- and two-dimensional posterior projections.

        ``parameters`` selects names or indices, ``truths`` adds reference
        values, ``bins`` sets histogram resolution, and ``max_points`` limits
        plotted samples. ``color``, ``contours``, ``figsize``, ``dpi``,
        ``save_path`` and ``show`` control the figure.
        """
        from .visualization import plot_mcmc_corner

        return plot_mcmc_corner(
            self, parameters=parameters, truths=truths, bins=bins,
            max_points=max_points, color=color, save_path=save_path, dpi=dpi,
            show=show, figsize=figsize, contours=contours,
        )

    def plot_fit(
        self, mean_function=None, *, components="auto", estimate="map",
        prediction_time=None, max_samples=1500, random_state=None,
        display_offset=None, background=None, background_error=None,
        show_background=True, ax=None, residual_ax=None, show_residual=True,
        color="tab:blue", component_colors=None, xlabel="time",
        ylabel="value", title=None, figsize=(8.5, 6.5), dpi=200,
        save_path=None, show=False,
    ):
        """Plot the fitted mean model and standardized residuals.

        ``components`` controls model component overlays and ``estimate``
        selects ``map``, ``mle`` or ``median``. ``prediction_time``,
        ``max_samples`` and ``random_state`` control posterior prediction;
        background, axes, labels, colors, layout, output and display options
        customize the figure.
        """
        from .visualization import plot_mcmc_fit

        return plot_mcmc_fit(
            self, mean_function, components=components, estimate=estimate,
            prediction_time=prediction_time, max_samples=max_samples,
            random_state=random_state, display_offset=display_offset,
            background=background, background_error=background_error,
            show_background=show_background, ax=ax, residual_ax=residual_ax,
            show_residual=show_residual, color=color,
            component_colors=component_colors, xlabel=xlabel, ylabel=ylabel,
            title=title, figsize=figsize, dpi=dpi, save_path=save_path,
            show=show,
        )

    def qpo_posterior(self, qpo_index=0) -> ResultNamespace:
        """Return physical QPO quantities for every posterior sample.

        For ``a exp(-c|tau|) cos(2*pi*f*tau)``, this returns ``a``, ``c``,
        ``f``, period ``1/f``, damping time ``1/c``, coherence cycles ``f/c``,
        and quality factor ``Q=pi*f/c``.
        """
        terms = []

        def collect(value):
            if isinstance(value, dict):
                if value.get("name") == "qpo":
                    terms.append(value)
                for item in value.values():
                    collect(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    collect(item)

        collect(self.model_metadata.get("kernel_function", {}))
        if not terms:
            raise ValueError("result metadata does not contain a QPO kernel")
        try:
            indices = tuple(int(index) for index in terms[qpo_index]["parameter_indices"])
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("invalid QPO kernel metadata") from exc
        if len(indices) != 3 or max(indices) >= self.ndim:
            raise ValueError("invalid QPO parameter indices in result metadata")

        log_a, log_c, log_f = self.samples[:, indices].T
        amplitude = np.exp(log_a)
        decay_rate = np.exp(log_c)
        frequency = np.exp(log_f)
        return _namespace({
            "amplitude": amplitude,
            "decay_rate": decay_rate,
            "frequency": frequency,
            "period": 1.0 / frequency,
            "damping_time": 1.0 / decay_rate,
            "coherence_cycles": frequency / decay_rate,
            "quality_factor": np.pi * frequency / decay_rate,
        })


    def gp_predict_qpo(
        self,
        time,
        counts,
        errors,
        mean_function=None,
        kernel_function=None,
        qpo_kernel=None,
        *,
        prediction_time=None,
        max_samples=256,
        random_state=None,
        progress=True,
    ):
        """Return the posterior predictive latent QPO component.

        The returned mapping contains ``time``, ``mean``, ``std`` and
        ``covariance``. ``mean`` and ``std`` include uncertainty from both the
        conditional GP and variation of parameters across the retained chain.
        ``qpo_kernel`` must be the QPO component, while ``kernel_function`` is
        the full covariance used in the likelihood.
        """
        if not callable(mean_function) or not callable(kernel_function) or not callable(qpo_kernel):
            raise TypeError(
                "Loaded results do not contain executable model functions. "
                "Pass mean_function, kernel_function, and qpo_kernel explicitly."
            )
        if not callable(qpo_kernel):
            raise TypeError("qpo_kernel must be callable")
        training_time = np.asarray(time, dtype=float)
        if prediction_time is None:
            prediction_time = training_time
        else:
            prediction_time = np.asarray(prediction_time, dtype=float)
        if training_time.ndim != 1 or not training_time.size:
            raise ValueError("time must be a non-empty one-dimensional array")
        if prediction_time.ndim != 1 or not prediction_time.size:
            raise ValueError(
                "prediction_time must be a non-empty one-dimensional array"
            )
        if max_samples is None or self.n_samples <= int(max_samples):
            indices = np.arange(self.n_samples)
        else:
            max_samples = int(max_samples)
            if max_samples <= 0:
                raise ValueError("max_samples must be positive or None")
            rng = np.random.default_rng(random_state)
            indices = rng.choice(self.n_samples, max_samples, replace=False)

        from .bayesian.gp import qpo_conditional

        conditional_means = []
        conditional_covariances = []
        for row, index in enumerate(indices):
            conditional_mean, conditional_covariance = qpo_conditional(
                self.samples[index],
                training_time,
                counts,
                errors,
                mean_function,
                kernel_function,
                qpo_kernel,
                prediction_time,
            )
            conditional_means.append(conditional_mean)
            conditional_covariances.append(conditional_covariance)
            _show_progress("GP QPO prediction", row, len(indices), progress)

        means = np.asarray(conditional_means, dtype=float)
        covariances = np.asarray(conditional_covariances, dtype=float)
        posterior_mean = np.mean(means, axis=0)
        posterior_covariance = np.mean(covariances, axis=0)
        centered = means - posterior_mean
        posterior_covariance = posterior_covariance + (
            centered.T @ centered / len(means)
        )
        posterior_covariance = 0.5 * (
            posterior_covariance + posterior_covariance.T
        )
        return _namespace({
            "time": prediction_time.copy(),
            "mean": posterior_mean,
            "std": np.sqrt(np.maximum(np.diag(posterior_covariance), 0.0)),
            "covariance": posterior_covariance,
            "sample_indices": np.asarray(indices, dtype=int),
        })

    def gp_predict_component(
        self, time, counts, errors, mean_function, kernel_function,
        component_kernel, *, prediction_time=None, max_samples=256,
        random_state=None, progress=True,
    ):
        """Return a posterior predictive latent GP component.

        ``time``, ``counts`` and ``errors`` are the training arrays.
        ``mean_function``, ``kernel_function`` and ``component_kernel`` are
        callable model functions. ``prediction_time`` selects the output grid;
        ``max_samples``, ``random_state`` and ``progress`` control sampling and
        progress reporting.
        """
        return self.gp_predict_qpo(
            time, counts, errors, mean_function, kernel_function,
            component_kernel, prediction_time=prediction_time,
            max_samples=max_samples, random_state=random_state,
            progress=progress,
        )

    def gp_predict(
        self,
        time,
        counts,
        errors,
        mean_function=None,
        kernel_function=None,
        *,
        prediction_time=None,
        max_samples=256,
        random_state=None,
        prediction_errors=None,
        progress=True,
    ):
        """Return the posterior predictive complete latent GP light curve."""
        if not callable(mean_function) or not callable(kernel_function):
            raise TypeError(
                "Loaded results do not contain executable model functions. "
                "Pass mean_function and kernel_function explicitly."
            )
        training_time = np.asarray(time, dtype=float)
        counts = np.asarray(counts, dtype=float)
        errors = np.asarray(errors, dtype=float)
        prediction_time = training_time if prediction_time is None else np.asarray(prediction_time, dtype=float)
        if (training_time.ndim != 1 or not training_time.size
                or counts.shape != training_time.shape or errors.shape != training_time.shape
                or prediction_time.ndim != 1 or not prediction_time.size):
            raise ValueError("time, counts, errors and prediction_time must be matching 1D arrays")
        if not self.n_samples:
            raise ValueError("posterior contains no samples")
        indices = _posterior_indices(self.n_samples, max_samples, random_state)
        from .bayesian.gp import gp_predictive
        means = []
        covariances = []
        for row, index in enumerate(indices):
            mean, covariance = gp_predictive(
                self.samples[index], training_time, counts, errors,
                mean_function, kernel_function, prediction_time,
                prediction_errors=prediction_errors,
            )
            means.append(mean)
            covariances.append(covariance)
            _show_progress("GP prediction", row, len(indices), progress)
        means = np.asarray(means, dtype=float)
        covariances = np.asarray(covariances, dtype=float)
        posterior_mean = np.mean(means, axis=0)
        centered = means - posterior_mean
        posterior_covariance = np.mean(covariances, axis=0) + centered.T @ centered / len(means)
        posterior_covariance = 0.5 * (posterior_covariance + posterior_covariance.T)
        return _namespace({
            "time": prediction_time.copy(),
            "mean": posterior_mean,
            "std": np.sqrt(np.maximum(np.diag(posterior_covariance), 0.0)),
            "covariance": posterior_covariance,
            "sample_indices": np.asarray(indices, dtype=int),
        })

    def __iter__(self):
        """Allow legacy four-value unpacking of an MCMC result."""
        yield self.samples
        yield self.log_probability
        yield self.mean_acceptance_fraction
        yield self.autocorrelation_time

    @property
    def metadata(self):
        return _json_safe({
            "model_id": self.model_id,
            "seed": self.seed,
            "ndim": self.ndim,
            "n_samples": self.n_samples,
            "n_walkers": self.n_walkers,
            "n_observations": self.n_observations,
            "parameter_names": list(self.parameter_names),
            "initial": self.initial.tolist(),
            "start_scale": self.start_scale.tolist(),
            "sampler_config": dict(self.sampler_config),
            "prior": dict(self.prior_metadata),
            "models": dict(self.model_metadata),
            "likelihood": self.likelihood_name,
            "extra": dict(self.extra_metadata),
            "mean_acceptance_fraction": self.mean_acceptance_fraction,
            "autocorrelation_time": self.autocorrelation_time.tolist(),
            "posterior_summary": self.summary(),
            "has_log_prior_values": (
                self.log_prior_values.size == self.n_samples
            ),
            "has_log_likelihood_values": (
                self.log_likelihood_values.size == self.n_samples
            ),
            "has_observations": (
                self.time.ndim == self.counts.ndim == self.errors.ndim == 1
                and self.time.size > 0
                and self.time.size == self.counts.size == self.errors.size
            ),
        })

    def save_metadata_json(self, path):
        """Write metadata as JSON and return the output path."""
        output = _output_path(path, ".json")
        output.write_text(
            json.dumps(
                self.metadata, indent=2, ensure_ascii=False, allow_nan=False
            ),
            encoding="utf-8",
        )
        return output

    def save_metadata_txt(self, path):
        """Write human-readable metadata and return the output path."""
        output = _output_path(path, ".txt")
        lines = ["MCMC result metadata", "===================="]
        for key, value in self.metadata.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(
                    value, indent=2, ensure_ascii=False, allow_nan=False
                )
            lines.append(f"{key}: {value}")
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return output

    def save_metadata(self, path):
        """Write metadata as JSON, or TXT when the path ends in ``.txt``."""
        return (
            self.save_metadata_txt(path)
            if Path(path).suffix.lower() == ".txt"
            else self.save_metadata_json(path)
        )

    def save_npz(self, path):
        """Save this result to a compressed NPZ file and return its path."""
        output = _output_path(path, ".npz")
        np.savez_compressed(
            output,
            samples=self.samples,
            log_probability=self.log_probability,
            acceptance_fraction=self.acceptance_fraction,
            autocorrelation_time=self.autocorrelation_time,
            model_id=self.model_id,
            seed=-1 if self.seed is None else int(self.seed),
            parameter_names=np.asarray(self.parameter_names, dtype=str),
            initial=self.initial,
            start_scale=self.start_scale,
            log_prior_values=self.log_prior_values,
            log_likelihood_values=self.log_likelihood_values,
            n_observations=(
                -1 if self.n_observations is None else self.n_observations
            ),
            time=self.time,
            counts=self.counts,
            errors=self.errors,
            metadata_json=json.dumps(
                self.metadata, ensure_ascii=False, allow_nan=False
            ),
        )
        return output

    @classmethod
    def load_npz(cls, path):
        """Load an :class:`MCMCResult` from a compressed NPZ file."""
        with np.load(Path(path), allow_pickle=False) as data:
            required = {
                "samples",
                "log_probability",
                "acceptance_fraction",
                "autocorrelation_time",
            }
            missing = required.difference(data.files)
            if missing:
                raise ValueError(
                    f"NPZ file is missing MCMC fields: {sorted(missing)}"
                )

            seed = _scalar(data, "seed", -1)
            seed = None if int(seed) < 0 else int(seed)
            metadata = {}
            if "metadata_json" in data.files:
                metadata = json.loads(str(data["metadata_json"].item()))
            parameter_names = tuple(
                str(name) for name in (
                    data["parameter_names"] if "parameter_names" in data.files
                    else metadata.get("parameter_names", [])
                )
            )
            return cls(
                np.asarray(data["samples"], dtype=float),
                np.asarray(data["log_probability"], dtype=float),
                np.asarray(data["acceptance_fraction"], dtype=float),
                np.asarray(data["autocorrelation_time"], dtype=float),
                str(_scalar(data, "model_id", "")),
                seed,
                parameter_names,
                np.asarray(data["initial"], dtype=float) if "initial" in data.files else np.asarray(metadata.get("initial", []), dtype=float),
                np.asarray(data["start_scale"], dtype=float) if "start_scale" in data.files else np.asarray(metadata.get("start_scale", []), dtype=float),
                dict(metadata.get("sampler_config", {})),
                dict(metadata.get("prior", {})),
                dict(metadata.get("models", {})),
                str(metadata.get("likelihood", "")),
                dict(metadata.get("extra", {})),
                np.asarray(data["log_prior_values"], dtype=float)
                if "log_prior_values" in data.files else np.asarray([], dtype=float),
                np.asarray(data["log_likelihood_values"], dtype=float)
                if "log_likelihood_values" in data.files else np.asarray([], dtype=float),
                (lambda value: None if value < 0 else value)(
                    int(_scalar(
                        data, "n_observations",
                        metadata.get("n_observations", -1),
                    ))
                ),
                np.asarray(data["time"], dtype=float)
                if "time" in data.files else np.asarray([], dtype=float),
                np.asarray(data["counts"], dtype=float)
                if "counts" in data.files else np.asarray([], dtype=float),
                np.asarray(data["errors"], dtype=float)
                if "errors" in data.files else np.asarray([], dtype=float),
            )


MCMCResults = MCMCResult


@dataclass(frozen=True)
class NestedResult(ReferenceMixin):
    """Evidence and posterior samples produced by :func:`run_nested`.

    ``raw_samples`` are the points generated by nested sampling and are not
    equally weighted. ``posterior_samples`` are equal-weight samples obtained
    from their nested posterior weights. ``samples`` is an alias for the
    latter so posterior-predictive utilities can consume MCMC and nested
    results through the same small interface.
    """

    _reference_keys = ("skilling2006", "speagle2020")
    raw_samples: np.ndarray
    raw_log_likelihood: np.ndarray
    raw_log_weight: np.ndarray
    posterior_samples: np.ndarray
    posterior_weights: np.ndarray
    log_evidence: float
    log_evidence_error: float
    log_evidence_history: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    log_evidence_error_history: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    nlive: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=int))
    model_id: str = ""
    seed: Optional[int] = None
    parameter_names: tuple = ()
    sampler_config: dict = field(default_factory=dict)
    prior_metadata: dict = field(default_factory=dict)
    model_metadata: dict = field(default_factory=dict)
    likelihood_name: str = ""
    extra_metadata: dict = field(default_factory=dict)
    n_observations: Optional[int] = None
    time: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    counts: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    errors: np.ndarray = field(default_factory=lambda: np.asarray([], dtype=float))
    sampler_result: object = field(default=None, repr=False, compare=False)
    raw_log_prior: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=float), repr=False
    )

    @property
    def samples(self):
        """Equal-weight posterior samples, compatible with ``MCMCResult``."""
        return self.posterior_samples

    @property
    def posterior(self) -> ResultNamespace:
        names = self.parameter_names or tuple(f"theta_{i}" for i in range(self.ndim))
        values = {
            name: _central_interval(self.posterior_samples[:, index])
            for index, name in enumerate(names)
        } if self.n_samples else {}
        values.update({
            name: _central_interval(samples)
            for name, samples in _qpo_values(
                self.posterior_samples, self.model_metadata, 0, self.ndim
            ).items()
        })
        return _namespace(values)

    @property
    def posterior_samples_equal(self):
        return self.posterior_samples

    @property
    def logz(self):
        """Compatibility alias for dynesty's evidence history."""
        return self.log_evidence_history

    @property
    def logzerr(self):
        """Compatibility alias for dynesty's evidence-error history."""
        return self.log_evidence_error_history

    @property
    def ndim(self):
        return int(self.posterior_samples.shape[1]) if self.posterior_samples.ndim == 2 else 0

    @property
    def _parameter_labels(self):
        if len(self.parameter_names) == self.ndim:
            return self.parameter_names
        return tuple(f"theta_{index}" for index in range(self.ndim))

    @property
    def n_samples(self):
        return int(self.posterior_samples.shape[0])

    @property
    def log_likelihood_values(self):
        """Raw nested likelihood values, retained for compatibility."""
        return self.raw_log_likelihood

    @property
    def maximum_log_likelihood(self):
        return float(np.max(self.raw_log_likelihood)) if self.raw_log_likelihood.size else float("-inf")

    @property
    def maximum_likelihood_sample(self):
        if not self.raw_log_likelihood.size:
            raise ValueError("nested result contains no likelihood values")
        return self.raw_samples[int(np.argmax(self.raw_log_likelihood))]

    @property
    def map(self) -> ResultNamespace:
        """Named maximum-a-posteriori point among the nested samples."""
        if self.raw_log_prior.size != self.raw_samples.shape[0]:
            raise ValueError(
                "nested result has no stored log-prior values for MAP; "
                "rerun nested sampling with the current burstqpo version"
            )
        names = self.parameter_names or tuple(f"theta_{i}" for i in range(self.ndim))
        index = int(np.argmax(self.raw_log_likelihood + self.raw_log_prior))
        return _point_namespace(self.raw_samples[index], names, self.model_metadata)

    @property
    def mle(self) -> ResultNamespace:
        """Named maximum-likelihood point among the nested samples."""
        names = self.parameter_names or tuple(f"theta_{i}" for i in range(self.ndim))
        return _point_namespace(self.maximum_likelihood_sample, names, self.model_metadata)

    @property
    def posterior_means(self):
        if self.n_samples == 0:
            return {}
        names = self.parameter_names or tuple(f"theta_{i}" for i in range(self.ndim))
        return {name: float(value) for name, value in zip(names, np.mean(self.posterior_samples, axis=0))}

    @property
    def posterior_samples_equal(self):
        """Equal-weight samples used for posterior calculations."""
        return self.posterior_samples

    @property
    def posterior_1sigma_values(self):
        if self.n_samples == 0:
            return np.asarray([], dtype=float)
        return 0.5 * (
            np.percentile(self.posterior_samples, 84.1344746, axis=0)
            - np.percentile(self.posterior_samples, 15.8655254, axis=0)
        )

    @property
    def posterior_1sigma(self):
        names = self.parameter_names or tuple(f"theta_{i}" for i in range(self.ndim))
        return {name: float(value) for name, value in zip(names, self.posterior_1sigma_values)}

    def parameter(self, name):
        if name not in self.parameter_names:
            raise KeyError(f"unknown parameter: {name}")
        return self.posterior_samples[:, self.parameter_names.index(name)]

    def qpo_posterior(self, qpo_index=0) -> ResultNamespace:
        """Return physical QPO quantities for every nested posterior sample."""
        values = _qpo_values(self.samples, self.model_metadata, qpo_index, self.ndim)
        if not values:
            raise ValueError("result metadata does not contain a QPO kernel")
        return _namespace(values)

    def plot_corner(
        self, *, parameters=None, truths=None, bins=30, max_points=5000,
        color="tab:blue", save_path=None, dpi=300, show=False, figsize=None,
        contours=True,
    ):
        """Plot marginal and pairwise projections of nested posterior samples.

        ``parameters`` selects names or indices, ``truths`` adds reference
        values, ``bins`` sets histogram resolution, and ``max_points`` limits
        plotted samples. ``color``, ``contours``, ``figsize``, ``dpi``,
        ``save_path`` and ``show`` control the figure.
        """
        from .visualization import plot_mcmc_corner
        return plot_mcmc_corner(
            self, parameters=parameters, truths=truths, bins=bins,
            max_points=max_points, color=color, save_path=save_path, dpi=dpi,
            show=show, figsize=figsize, contours=contours,
        )

    def plot_fit(
        self, mean_function=None, *, components="auto", estimate="map",
        prediction_time=None, max_samples=1500, random_state=None,
        display_offset=None, background=None, background_error=None,
        show_background=True, ax=None, residual_ax=None, show_residual=True,
        color="tab:blue", component_colors=None, xlabel="time",
        ylabel="value", title=None, figsize=(8.5, 6.5), dpi=200,
        save_path=None, show=False,
    ):
        """Plot the fitted mean model and standardized residuals.

        ``components`` controls model component overlays and ``estimate``
        selects ``map``, ``mle`` or ``median``. ``prediction_time``,
        ``max_samples`` and ``random_state`` control posterior prediction;
        background, axes, labels, colors, layout, output and display options
        customize the figure.
        """
        from .visualization import plot_mcmc_fit
        return plot_mcmc_fit(
            self, mean_function, components=components, estimate=estimate,
            prediction_time=prediction_time, max_samples=max_samples,
            random_state=random_state, display_offset=display_offset,
            background=background, background_error=background_error,
            show_background=show_background, ax=ax, residual_ax=residual_ax,
            show_residual=show_residual, color=color,
            component_colors=component_colors, xlabel=xlabel, ylabel=ylabel,
            title=title, figsize=figsize, dpi=dpi, save_path=save_path,
            show=show,
        )

    def gp_predict_qpo(
        self,
        time,
        counts,
        errors,
        mean_function=None,
        kernel_function=None,
        qpo_kernel=None,
        *,
        prediction_time=None,
        max_samples=256,
        random_state=None,
        progress=True,
    ):
        """Return the posterior-predictive latent QPO component."""
        if not callable(mean_function) or not callable(kernel_function) or not callable(qpo_kernel):
            raise TypeError(
                "Loaded results do not contain executable model functions. "
                "Pass mean_function, kernel_function, and qpo_kernel explicitly."
            )
        if not callable(qpo_kernel):
            raise TypeError("qpo_kernel must be callable")
        training_time = np.asarray(time, dtype=float)
        counts = np.asarray(counts, dtype=float)
        errors = np.asarray(errors, dtype=float)
        if training_time.ndim != 1 or not training_time.size:
            raise ValueError("time must be a non-empty one-dimensional array")
        if counts.shape != training_time.shape or errors.shape != training_time.shape:
            raise ValueError("counts and errors must match time")
        if prediction_time is None:
            prediction_time = training_time
        else:
            prediction_time = np.asarray(prediction_time, dtype=float)
        if prediction_time.ndim != 1 or not prediction_time.size:
            raise ValueError("prediction_time must be a non-empty one-dimensional array")
        if not self.n_samples:
            raise ValueError("nested result contains no posterior samples")
        indices = _posterior_indices(self.n_samples, max_samples, random_state)
        from .bayesian.gp import qpo_conditional
        means = []
        covariances = []
        for row, index in enumerate(indices):
            conditional_mean, conditional_covariance = qpo_conditional(
                self.samples[index], training_time, counts, errors,
                mean_function, kernel_function, qpo_kernel, prediction_time,
            )
            means.append(conditional_mean)
            covariances.append(conditional_covariance)
            _show_progress("GP QPO prediction", row, len(indices), progress)
        means = np.asarray(means, dtype=float)
        covariances = np.asarray(covariances, dtype=float)
        posterior_mean = np.mean(means, axis=0)
        centered = means - posterior_mean
        posterior_covariance = np.mean(covariances, axis=0) + (
            centered.T @ centered / len(means)
        )
        posterior_covariance = 0.5 * (posterior_covariance + posterior_covariance.T)
        return _namespace({
            "time": prediction_time.copy(),
            "mean": posterior_mean,
            "std": np.sqrt(np.maximum(np.diag(posterior_covariance), 0.0)),
            "covariance": posterior_covariance,
            "sample_indices": np.asarray(indices, dtype=int),
        })

    def gp_predict_component(
        self, time, counts, errors, mean_function, kernel_function,
        component_kernel, *, prediction_time=None, max_samples=256,
        random_state=None, progress=True,
    ):
        """Return a posterior predictive latent GP component.

        ``time``, ``counts`` and ``errors`` are the training arrays.
        ``mean_function``, ``kernel_function`` and ``component_kernel`` are
        callable model functions. ``prediction_time`` selects the output grid;
        ``max_samples``, ``random_state`` and ``progress`` control sampling and
        progress reporting.
        """
        return self.gp_predict_qpo(
            time, counts, errors, mean_function, kernel_function,
            component_kernel, prediction_time=prediction_time,
            max_samples=max_samples, random_state=random_state,
            progress=progress,
        )

    def gp_predict(
        self,
        time,
        counts,
        errors,
        mean_function=None,
        kernel_function=None,
        *,
        prediction_time=None,
        max_samples=256,
        random_state=None,
        prediction_errors=None,
        progress=True,
    ):
        """Return the posterior predictive complete latent GP light curve."""
        if not callable(mean_function) or not callable(kernel_function):
            raise TypeError(
                "Loaded results do not contain executable model functions. "
                "Pass mean_function and kernel_function explicitly."
            )
        training_time = np.asarray(time, dtype=float)
        counts = np.asarray(counts, dtype=float)
        errors = np.asarray(errors, dtype=float)
        prediction_time = training_time if prediction_time is None else np.asarray(prediction_time, dtype=float)
        if (training_time.ndim != 1 or not training_time.size
                or counts.shape != training_time.shape or errors.shape != training_time.shape
                or prediction_time.ndim != 1 or not prediction_time.size):
            raise ValueError("time, counts, errors and prediction_time must be matching 1D arrays")
        if not self.n_samples:
            raise ValueError("nested result contains no posterior samples")
        indices = _posterior_indices(self.n_samples, max_samples, random_state)
        from .bayesian.gp import gp_predictive
        means = []
        covariances = []
        for row, index in enumerate(indices):
            mean, covariance = gp_predictive(
                self.samples[index], training_time, counts, errors,
                mean_function, kernel_function, prediction_time,
                prediction_errors=prediction_errors,
            )
            means.append(mean)
            covariances.append(covariance)
            _show_progress("GP prediction", row, len(indices), progress)
        means = np.asarray(means, dtype=float)
        covariances = np.asarray(covariances, dtype=float)
        posterior_mean = np.mean(means, axis=0)
        centered = means - posterior_mean
        posterior_covariance = np.mean(covariances, axis=0) + centered.T @ centered / len(means)
        posterior_covariance = 0.5 * (posterior_covariance + posterior_covariance.T)
        return _namespace({
            "time": prediction_time.copy(),
            "mean": posterior_mean,
            "std": np.sqrt(np.maximum(np.diag(posterior_covariance), 0.0)),
            "covariance": posterior_covariance,
            "sample_indices": np.asarray(indices, dtype=int),
        })

    @property
    def metadata(self):
        return _json_safe({
            "model_id": self.model_id,
            "seed": self.seed,
            "parameter_names": list(self.parameter_names),
            "sampler_config": self.sampler_config,
            "prior": self.prior_metadata,
            "models": self.model_metadata,
            "likelihood": self.likelihood_name,
            "extra": self.extra_metadata,
            "n_observations": self.n_observations,
            "log_evidence": self.log_evidence,
            "log_evidence_error": self.log_evidence_error,
        })

    def save_npz(self, path):
        output = _output_path(path, ".npz")
        np.savez_compressed(
            output,
            raw_samples=self.raw_samples,
            raw_log_likelihood=self.raw_log_likelihood,
            raw_log_weight=self.raw_log_weight,
            raw_log_prior=self.raw_log_prior,
            posterior_samples=self.posterior_samples,
            posterior_weights=self.posterior_weights,
            log_evidence=self.log_evidence,
            log_evidence_error=self.log_evidence_error,
            log_evidence_history=self.log_evidence_history,
            log_evidence_error_history=self.log_evidence_error_history,
            nlive=self.nlive,
            model_id=self.model_id,
            seed=-1 if self.seed is None else int(self.seed),
            parameter_names=np.asarray(self.parameter_names, dtype=str),
            n_observations=-1 if self.n_observations is None else int(self.n_observations),
            time=self.time,
            counts=self.counts,
            errors=self.errors,
            metadata_json=json.dumps(self.metadata, ensure_ascii=False, allow_nan=False),
        )
        return output

    @classmethod
    def load_npz(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            required = {
                "raw_samples", "raw_log_likelihood", "raw_log_weight",
                "posterior_samples", "posterior_weights", "log_evidence",
                "log_evidence_error",
            }
            missing = required.difference(data.files)
            if missing:
                raise ValueError(f"NPZ file is missing nested fields: {sorted(missing)}")
            metadata = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data.files else {}
            seed = int(_scalar(data, "seed", -1))
            n_obs = int(_scalar(data, "n_observations", -1))
            return cls(
                np.asarray(data["raw_samples"], dtype=float),
                np.asarray(data["raw_log_likelihood"], dtype=float),
                np.asarray(data["raw_log_weight"], dtype=float),
                np.asarray(data["posterior_samples"], dtype=float),
                np.asarray(data["posterior_weights"], dtype=float),
                float(data["log_evidence"]),
                float(data["log_evidence_error"]),
                np.asarray(data["log_evidence_history"], dtype=float) if "log_evidence_history" in data.files else np.asarray([], dtype=float),
                np.asarray(data["log_evidence_error_history"], dtype=float) if "log_evidence_error_history" in data.files else np.asarray([], dtype=float),
                np.asarray(data["nlive"], dtype=int) if "nlive" in data.files else np.asarray([], dtype=int),
                str(_scalar(data, "model_id", metadata.get("model_id", ""))),
                None if seed < 0 else seed,
                tuple(str(name) for name in (data["parameter_names"] if "parameter_names" in data.files else metadata.get("parameter_names", []))),
                dict(metadata.get("sampler_config", {})),
                dict(metadata.get("prior", {})),
                dict(metadata.get("models", {})),
                str(metadata.get("likelihood", "")),
                dict(metadata.get("extra", {})),
                None if n_obs < 0 else n_obs,
                np.asarray(data["time"], dtype=float) if "time" in data.files else np.asarray([], dtype=float),
                np.asarray(data["counts"], dtype=float) if "counts" in data.files else np.asarray([], dtype=float),
                np.asarray(data["errors"], dtype=float) if "errors" in data.files else np.asarray([], dtype=float),
                raw_log_prior=np.asarray(data["raw_log_prior"], dtype=float)
                if "raw_log_prior" in data.files else np.asarray([], dtype=float),
            )


NestedResults = NestedResult
