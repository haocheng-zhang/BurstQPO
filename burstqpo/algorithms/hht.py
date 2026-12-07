"""Hilbert-Huang transform and parameter-optimized HHT.

The implementation keeps the decomposition and Hilbert spectral analysis
explicit so that the numerical choices used for astronomical light curves are
visible in the public API.  ``phht`` follows Yan et al. (2024): it uses an
ensemble adaptive-noise decomposition and chooses the noise amplitude at each
stage by the orthogonality objective described in that paper.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.signal import hilbert
from PyEMD import CEEMDAN, EMD

from ..references import cited_by
from ..results import HHTResult

__all__ = ["HHTResult", "hht", "phht"]


def _clean_inputs(time, values):
    t = np.asarray(time, dtype=float)
    y = np.asarray(values, dtype=float)
    if t.ndim != 1 or y.ndim != 1 or t.size != y.size:
        raise ValueError("time and values must be one-dimensional arrays of equal length")
    finite = np.isfinite(t) & np.isfinite(y)
    t, y = t[finite], y[finite]
    if t.size < 8:
        raise ValueError("HHT requires at least eight finite observations")
    order = np.argsort(t, kind="mergesort")
    t, y = t[order], y[order]
    delta = np.diff(t)
    if np.any(delta <= 0):
        raise ValueError("time must be strictly increasing after finite-value filtering")
    if not np.allclose(delta, delta[0], rtol=1e-6, atol=max(1e-12, abs(delta[0]) * 1e-9)):
        raise ValueError("HHT and CEEMDAN require uniformly sampled time values")
    if not np.isfinite(np.var(y)) or np.var(y) <= 0:
        raise ValueError("values must have finite, non-zero variance")
    return np.ascontiguousarray(t), np.ascontiguousarray(y)


def _validate_common(max_imfs, max_siftings, sift_sd_threshold):
    if max_imfs is not None and (int(max_imfs) != max_imfs or int(max_imfs) < 1):
        raise ValueError("max_imfs must be a positive integer or None")
    if int(max_siftings) != max_siftings or int(max_siftings) < 1:
        raise ValueError("max_siftings must be a positive integer")
    if not np.isfinite(sift_sd_threshold) or sift_sd_threshold <= 0:
        raise ValueError("sift_sd_threshold must be finite and greater than zero")


def _emd(time, values, max_imfs, max_siftings, sift_sd_threshold):
    """Decompose with the reference PyEMD implementation."""
    limit = -1 if max_imfs is None else int(max_imfs)
    engine = EMD(
        spline_kind="cubic",
        MAX_ITERATION=int(max_siftings),
        std_thr=float(sift_sd_threshold),
    )
    engine.emd(values, time, max_imf=limit)
    components, residual = engine.get_imfs_and_residue()
    components = np.asarray(components, dtype=float)
    residual = np.asarray(residual, dtype=float)
    if components.ndim != 2 or components.shape[0] == 0:
        raise ValueError("EMD could not extract an IMF; provide a longer or more oscillatory series")
    if residual.shape != values.shape:
        raise ValueError("EMD returned a residue with an unexpected shape")
    # Compute the residue from the returned modes to minimize reconstruction
    # error in floating-point arithmetic.
    residual = values - np.sum(components, axis=0)
    return components, residual


def _ceemdan(time, values, ensemble_size, noise_scale, max_imfs,
             max_siftings, sift_sd_threshold, rng):
    """Decompose with PyEMD's noise-assisted CEEMDAN implementation."""
    seed = int(rng.integers(0, np.iinfo(np.int32).max))
    engine = CEEMDAN(
        trials=int(ensemble_size),
        epsilon=float(noise_scale),
        parallel=False,
        seed=seed,
        MAX_ITERATION=int(max_siftings),
        std_thr=float(sift_sd_threshold),
    )
    limit = -1 if max_imfs is None else int(max_imfs)
    modes = np.asarray(engine.ceemdan(values, time, max_imf=limit, progress=False), dtype=float)
    if modes.ndim != 2 or modes.shape[0] < 2:
        raise ValueError("CEEMDAN could not extract an IMF; adjust noise_scale or input length")
    components = modes[:-1]
    residual = values - np.sum(components, axis=0)
    return components, residual


def _orthogonality(components, signal):
    denominator = float(np.sum(np.asarray(signal, dtype=float) ** 2))
    if denominator <= np.finfo(float).eps:
        return np.nan
    cross = np.zeros_like(np.asarray(signal, dtype=float))
    for j in range(components.shape[0]):
        for k in range(components.shape[0]):
            if j != k:
                cross += components[j] * components[k]
    return float(np.sum(cross) / denominator)


def _pairwise_orthogonality(components):
    pairs = []
    for j in range(max(0, components.shape[0] - 1)):
        left, right = components[j], components[j + 1]
        denominator = float(np.sum(left * left) + np.sum(right * right))
        pairs.append(float(np.sum(left * right) / denominator) if denominator else np.nan)
    return np.asarray(pairs, dtype=float)


def _optimized_ceemdan(time, values, ensemble_size, noise_scales, max_imfs,
                       max_siftings, sift_sd_threshold, rng,
                       negative_frequency_fraction):
    residual = np.asarray(values, dtype=float).copy()
    components = []
    selected_scales = []
    limit = max_imfs if max_imfs is not None else values.size // 2
    for _ in range(int(limit)):
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        candidates = []
        candidate_scales = []
        for scale in noise_scales:
            try:
                modes, _ = _ceemdan(
                    time, residual, ensemble_size, scale, 1, max_siftings,
                    sift_sd_threshold, np.random.default_rng(seed),
                )
            except ValueError:
                continue
            imf = modes[0]
            candidate_scales.append(float(scale))
            amplitude, _, frequency = _hilbert_analysis(imf[None, :], time)
            effective = np.isfinite(amplitude[0]) & np.isfinite(frequency[0])
            peak = float(np.nanmax(amplitude[0])) if np.any(effective) else 0.0
            if peak > 0.0:
                effective &= amplitude[0] >= 0.15 * peak
            negative_fraction = (
                float(np.mean(frequency[0][effective] < 0.0))
                if np.any(effective) else 1.0
            )
            if negative_fraction > negative_frequency_fraction:
                candidates.append((np.inf, imf))
                continue
            trial_components = np.vstack([*components, imf])
            objective = abs(_orthogonality(trial_components, values))
            candidates.append((objective, imf))
        finite_indices = [index for index, item in enumerate(candidates) if np.isfinite(item[0])]
        if finite_indices:
            selected_index = min(finite_indices, key=lambda index: candidates[index][0])
            objective, imf = candidates[selected_index]
        else:
            # Negative-frequency rejection is a PHHT physicality filter.  If
            # every candidate is rejected, retaining the least-bad candidate
            # gives a reproducible result that can still be inspected.
            if not candidates:
                break
            fallback = [(item[0], index) for index, item in enumerate(candidates)]
            _, selected_index = min(fallback, key=lambda item: item[0])
            objective, imf = candidates[selected_index]
        # Failed candidates are omitted, so keep each score paired with its scale.
        selected_scales.append(candidate_scales[selected_index])
        components.append(imf)
        residual = residual - imf
    if not components:
        raise ValueError("PHHT could not extract an IMF; adjust noise_scales or input length")
    return np.asarray(components, dtype=float), residual, np.asarray(selected_scales, dtype=float)


def _hilbert_analysis(components, time):
    """Compute analytic signal, amplitude, phase, and frequency for IMFs."""
    values = np.asarray(components, dtype=float)
    sample_time = np.asarray(time, dtype=float)
    if values.ndim != 2:
        raise ValueError("components must have shape (n_components, n_time)")
    if sample_time.ndim != 1 or values.shape[1] != sample_time.size:
        raise ValueError("components and time must have matching time dimensions")
    analytic = hilbert(values, axis=1)
    amplitude = np.abs(analytic)
    phase = np.unwrap(np.angle(analytic), axis=1)
    frequency = np.gradient(phase, sample_time, axis=1) / (2.0 * np.pi)
    return amplitude, phase, frequency


def _spectrum(amplitude, frequency, time, frequency_bins):
    if frequency_bins is None:
        nyquist = 0.5 / float(np.median(np.diff(time)))
        # Use a dense grid inside the physically sampled frequency range.  A
        # Hilbert derivative can overshoot near the boundaries, but those
        # values are edge artifacts and must not extend the returned grid.
        count = min(512, max(128, 2 * time.size))
        grid = np.linspace(0.0, nyquist, count)
    else:
        grid = np.asarray(frequency_bins, dtype=float)
        if grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
            raise ValueError("frequency_bins must be a finite, strictly increasing array with at least two values")
        if np.any(grid < 0):
            raise ValueError("frequency_bins must be non-negative")
    edges = np.empty(grid.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (grid[:-1] + grid[1:])
    edges[0] = grid[0] - 0.5 * (grid[1] - grid[0])
    edges[-1] = grid[-1] + 0.5 * (grid[-1] - grid[-2])
    spectrum = np.zeros((grid.size, time.size), dtype=float)
    for column in range(time.size):
        values = frequency[:, column]
        weights = amplitude[:, column]
        # Negative instantaneous frequencies are not part of the analytic
        # signal spectrum.  In particular, do not let the first bin's half
        # width collect them around 0 Hz.
        mask = (
            np.isfinite(values) & np.isfinite(weights)
            & (values >= 0.0) & (values >= edges[0]) & (values <= edges[-1])
        )
        if np.any(mask):
            bins = np.clip(np.searchsorted(edges, values[mask], side="right") - 1, 0, grid.size - 1)
            np.add.at(spectrum[:, column], bins, weights[mask])
    marginal = np.mean(spectrum, axis=1)
    return grid, spectrum, marginal


def _frequency_unit(time_unit):
    """Return a conventional label for the reciprocal of ``time_unit``."""
    unit = str(time_unit).strip().lower()
    if unit in {"s", "sec", "second", "seconds"}:
        return "Hz"
    if unit in {"ms", "millisecond", "milliseconds"}:
        return "kHz"
    if unit in {"us", "microsecond", "microseconds"}:
        return "MHz"
    if unit == "unknown":
        return "1/time"
    return "1/" + str(time_unit)


def _result(time, values, components, residual, method, decomposition,
            frequency_bins, time_unit, orthogonality, pairwise,
            noise_amplitudes, ensemble_size):
    amplitude, _, instantaneous_frequency = _hilbert_analysis(components, time)
    frequency, spectrum, marginal = _spectrum(
        amplitude, instantaneous_frequency, time, frequency_bins,
    )
    delta = float(np.median(np.diff(time)))
    return HHTResult(
        time.copy(), values.copy(), components, residual, amplitude,
        instantaneous_frequency, frequency, spectrum, marginal,
        method, decomposition, str(time_unit),
        _frequency_unit(time_unit),
        float(frequency[0]), float(frequency[-1]),
        float(np.median(np.diff(frequency))) if frequency.size > 1 else np.nan,
        float(orthogonality), np.asarray(pairwise, dtype=float),
        np.asarray(noise_amplitudes, dtype=float), int(ensemble_size),
    )
@cited_by("huang1998")
def hht(time, values, *, decomposition="emd", max_imfs=None,
        max_siftings=100, sift_sd_threshold=0.2, ensemble_size=100,
        noise_scale=0.01, frequency_bins=None, random_state=None,
        time_unit="unknown"):
    """Compute HHT using EMD or CEEMDAN followed by Hilbert analysis.

    ``time`` must be uniformly sampled.  The returned ``HHTResult`` stores
    IMFs, residual, instantaneous amplitude/frequency, and an amplitude
    weighted binned Hilbert spectrum.
    """
    t, y = _clean_inputs(time, values)
    _validate_common(max_imfs, max_siftings, sift_sd_threshold)
    decomposition = str(decomposition).lower()
    if decomposition not in {"emd", "ceemdan"}:
        raise ValueError("decomposition must be 'emd' or 'ceemdan'")
    if int(ensemble_size) != ensemble_size or int(ensemble_size) < 1:
        raise ValueError("ensemble_size must be a positive integer")
    if not np.isfinite(noise_scale) or noise_scale < 0:
        raise ValueError("noise_scale must be finite and non-negative")
    rng = np.random.default_rng(random_state)
    if decomposition == "emd":
        components, residual = _emd(t, y, max_imfs, max_siftings, sift_sd_threshold)
        scales, size = np.asarray([], dtype=float), 0
    else:
        components, residual = _ceemdan(
            t, y, int(ensemble_size), float(noise_scale), max_imfs,
            max_siftings, sift_sd_threshold, rng,
        )
        scales, size = np.full(components.shape[0], float(noise_scale)), int(ensemble_size)
    return _result(
        t, y, components, residual, "hht", decomposition, frequency_bins,
        time_unit, _orthogonality(components, y),
        _pairwise_orthogonality(components), scales, size,
    )


@cited_by("huang1998", "yan2024")
def phht(time, values, *, ensemble_size=100, noise_scales=None,
         noise_scale_min=0.001, noise_scale_max=0.02, noise_scale_count=8,
         max_imfs=None, max_siftings=100, delta_small=0.05,
         delta_large=0.5, delta_fraction=0.95,
         negative_frequency_fraction=0.05, frequency_bins=None,
         random_state=None, time_unit="unknown"):
    """Compute Yan et al. (2024) parameter-optimized HHT (PHHT).

    PHHT uses CEEMDAN-style adaptive noise.  At each decomposition stage the
    candidate noise amplitudes are evaluated with the overall orthogonality
    objective; candidates with excessive negative instantaneous frequency are
    rejected.  The paper does not prescribe a unique amplitude search grid,
    so ``noise_scales`` (or its min/max/count defaults) is explicit and saved
    in the returned result through the selected stage amplitudes.
    """
    t, y = _clean_inputs(time, values)
    _validate_common(max_imfs, max_siftings, 0.2)
    if int(ensemble_size) != ensemble_size or int(ensemble_size) < 2:
        raise ValueError("ensemble_size must be an integer greater than or equal to two")
    if not np.isfinite(negative_frequency_fraction) or not 0 <= negative_frequency_fraction <= 1:
        raise ValueError("negative_frequency_fraction must be between zero and one")
    if (not np.isfinite(delta_small) or not np.isfinite(delta_large)
            or not np.isfinite(delta_fraction) or delta_small <= 0
            or delta_large <= delta_small or not 0 < delta_fraction <= 1):
        raise ValueError("delta_small, delta_large, and delta_fraction must satisfy 0 < delta_small < delta_large and 0 < delta_fraction <= 1")
    if noise_scales is None:
        if (not np.isfinite(noise_scale_min) or not np.isfinite(noise_scale_max)
                or noise_scale_min < 0 or noise_scale_max < noise_scale_min
                or int(noise_scale_count) != noise_scale_count or int(noise_scale_count) < 2):
            raise ValueError("noise scale bounds must be finite, ordered, and have at least two grid points")
        scales = np.linspace(float(noise_scale_min), float(noise_scale_max), int(noise_scale_count))
    else:
        scales = np.asarray(noise_scales, dtype=float)
        if scales.ndim != 1 or scales.size < 2 or not np.all(np.isfinite(scales)) or np.any(scales < 0):
            raise ValueError("noise_scales must be a one-dimensional finite non-negative array with at least two values")
        if np.any(np.diff(scales) <= 0):
            raise ValueError("noise_scales must be strictly increasing")
    if (delta_small, delta_large, delta_fraction) != (0.05, 0.5, 0.95):
        warnings.warn(
            "delta_small, delta_large, and delta_fraction are retained for call compatibility; "
            "PyEMD controls sifting with max_siftings and its standard-deviation criterion.",
            DeprecationWarning,
            stacklevel=2,
        )
    components, residual, selected = _optimized_ceemdan(
        t, y, int(ensemble_size), scales, max_imfs, max_siftings,
        0.2, np.random.default_rng(random_state),
        float(negative_frequency_fraction),
    )
    return _result(
        t, y, components, residual, "phht", "ceemdan", frequency_bins,
        time_unit, _orthogonality(components, y),
        _pairwise_orthogonality(components), selected, int(ensemble_size),
    )
