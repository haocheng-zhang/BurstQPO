"""Optional Matplotlib plots for the five independent search methods."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Polygon
from matplotlib.text import Text
from scipy.signal import hilbert

from .algorithms.wwz import project_wwz
from .results import (DCFResult, JurkevichResult, LombScargleResult,
                      HHTResult, MCMCResult, NestedResult, WWZResult, Z2nResult)
from .references import cited_by


def _finish(figure, save_path, dpi, show, *, font_family="Times New Roman"):
    for text in figure.findobj(match=Text):
        text.set_fontfamily(font_family)
        if hasattr(text, "set_math_fontfamily"):
            text.set_math_fontfamily("stix")
    if save_path is not None:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return figure


def _kde_1d(values, grid):
    """Evaluate a smooth 1-D KDE when the sample has enough variation."""
    try:
        from scipy.stats import gaussian_kde
        values = np.asarray(values, dtype=float)
        if values.size < 4 or np.unique(values).size < 2:
            return None
        return gaussian_kde(values)(grid)
    except (ImportError, np.linalg.LinAlgError, ValueError):
        return None


def _kde_2d(x, y, x_grid, y_grid):
    """Evaluate a smooth 2-D KDE; return ``None`` for degenerate samples."""
    try:
        from scipy.stats import gaussian_kde
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if (x.size < 8 or np.unique(x).size < 2 or np.unique(y).size < 2):
            return None
        estimator = gaussian_kde(np.vstack((x, y)))
        xx, yy = np.meshgrid(x_grid, y_grid)
        density = estimator(np.vstack((xx.ravel(), yy.ravel())))
        return density.reshape(xx.shape)
    except (ImportError, np.linalg.LinAlgError, ValueError):
        return None


def _credible_levels(density, fractions=(0.68, 0.95)):
    """Return density levels enclosing the requested probability masses."""
    flat = np.asarray(density, dtype=float)
    flat = flat[np.isfinite(flat) & (flat > 0)]
    if flat.size == 0 or not np.sum(flat):
        return np.asarray([])
    ordered = np.sort(flat)[::-1]
    cumulative = np.cumsum(ordered) / np.sum(ordered)
    levels = [ordered[min(np.searchsorted(cumulative, fraction), ordered.size - 1)]
              for fraction in fractions]
    return np.unique(np.sort(levels))


@cited_by("foremanmackey2013")
def plot_mcmc_corner(result, *, parameters=None, truths=None,
                     bins=30, max_points=5000, color="tab:blue",
                     save_path=None, dpi=300, show=False, figsize=None,
                     contours=True):
    """Plot marginal and pairwise posterior projections.

    ``parameters`` may contain parameter names or integer column indices.
    This implementation does not require the optional third-party ``corner``
    package.
    """
    if not isinstance(result, (MCMCResult, NestedResult)):
        raise TypeError("result must be an MCMCResult or NestedResult")
    if result.samples.ndim != 2 or not result.n_samples or not result.ndim:
        raise ValueError("result must contain a non-empty 2D posterior")

    labels = result._parameter_labels
    if parameters is None:
        indices = tuple(range(result.ndim))
    else:
        if isinstance(parameters, (str, int)):
            parameters = (parameters,)
        else:
            parameters = tuple(parameters)
        selected = []
        for parameter in parameters:
            if isinstance(parameter, str):
                try:
                    index = labels.index(parameter)
                except ValueError as exc:
                    raise KeyError(f"unknown parameter: {parameter}") from exc
            else:
                index = int(parameter)
                if not 0 <= index < result.ndim:
                    raise IndexError("parameter index is outside the posterior")
            selected.append(index)
        indices = tuple(selected)
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("parameters must select unique posterior columns")

    selected_labels = tuple(labels[index] for index in indices)
    values = result.samples[:, indices]
    if max_points is not None and len(values) > int(max_points):
        if int(max_points) <= 0:
            raise ValueError("max_points must be positive or None")
        positions = np.linspace(
            0, len(values) - 1, int(max_points), dtype=int
        )
        scatter_values = values[positions]
    else:
        scatter_values = values

    if truths is None:
        truth_values = [None] * len(indices)
    elif isinstance(truths, Mapping):
        truth_values = [truths.get(label) for label in selected_labels]
    else:
        truth_values = list(truths)
        if len(truth_values) != len(indices):
            raise ValueError("truths must match the selected parameters")

    count = len(indices)
    if figsize is None:
        side = max(4.8, min(24.0, 2.35 * count))
        figsize = (side, side)
    figure, axes = plt.subplots(
        count, count, figsize=figsize, squeeze=False
    )
    summaries = result.posterior

    for row in range(count):
        for column in range(count):
            axis = axes[row, column]
            if column > row:
                axis.set_visible(False)
                continue
            if row == column:
                column_values = values[:, column]
                axis.hist(column_values, bins=bins, color=color, alpha=.20,
                          histtype="stepfilled", density=True)
                finite = column_values[np.isfinite(column_values)]
                if finite.size > 1 and np.ptp(finite) > 0:
                    grid = np.linspace(finite.min(), finite.max(), 250)
                    density = _kde_1d(finite, grid)
                    if density is not None:
                        axis.plot(grid, density, color=color, lw=1.6)
                center, lower, upper = vars(summaries)[selected_labels[column]]
                axis.set_title(
                    f"{selected_labels[column]} = {center:.4g} {lower:.2g}/+{upper:.2g}",
                    fontsize=9,
                )
            else:
                x_values = values[:, column]
                y_values = values[:, row]
                finite = np.isfinite(x_values) & np.isfinite(y_values)
                x_values, y_values = x_values[finite], y_values[finite]
                if contours and x_values.size:
                    x_grid = np.linspace(x_values.min(), x_values.max(), 80)
                    y_grid = np.linspace(y_values.min(), y_values.max(), 80)
                    density = _kde_2d(x_values, y_values, x_grid, y_grid)
                else:
                    density = None
                if density is not None:
                    levels = _credible_levels(density)
                    if levels.size:
                        axis.contourf(x_grid, y_grid, density, levels=levels,
                                      colors=(color,), alpha=.12)
                        axis.contour(x_grid, y_grid, density, levels=levels,
                                     colors=(color,), linewidths=(1.0, 1.35))
                axis.scatter(scatter_values[:, column], scatter_values[:, row],
                             s=2.0, alpha=.08, color=color, rasterized=True,
                             linewidths=0)
            if truth_values[column] is not None:
                axis.axvline(
                    truth_values[column], color="tab:red",
                    linestyle="--", linewidth=1,
                )
            if row != column and truth_values[row] is not None:
                axis.axhline(
                    truth_values[row], color="tab:red",
                    linestyle="--", linewidth=1,
                )
            if row != count - 1:
                axis.tick_params(labelbottom=False)
            if column > 0:
                axis.tick_params(labelleft=False)
            axis.tick_params(
                which="both", direction="in", top=True, right=True
            )

    figure.tight_layout(h_pad=.15, w_pad=.15)
    return _finish(figure, save_path, dpi, show), axes


def _estimate_theta(result, estimate):
    estimate = str(estimate).lower()
    if estimate == "map":
        return result.map
    if estimate == "mle":
        return result.mle
    if estimate in {"median", "posterior_median"}:
        return np.median(result.posterior_samples, axis=0)
    raise ValueError("estimate must be 'map', 'mle', or 'median'")


def _theta_array(result, estimate):
    point = _estimate_theta(result, estimate)
    names = result.parameter_names or tuple(f"theta_{i}" for i in range(result.ndim))
    if estimate in {"median", "posterior_median"}:
        return np.asarray(point, dtype=float)
    return np.asarray([getattr(point, name) for name in names], dtype=float)


def _model_from_metadata(metadata):
    """Rebuild a supported mean model from its serialized metadata."""
    if not isinstance(metadata, Mapping):
        raise ValueError("mean model metadata must be a mapping")
    name = metadata.get("name")
    indices = metadata.get("parameter_indices")
    from .models import (
        add_mean_models,
        background_function,
        constant_background,
        ercod,
        fred,
        gaussian,
        linear_background,
        polynomial_background,
    )

    if name == "sum":
        terms = metadata.get("terms")
        if not isinstance(terms, (list, tuple)) or not terms:
            raise ValueError("sum mean model metadata must contain terms")
        return add_mean_models(*(_model_from_metadata(term) for term in terms))
    if name == "gaussian":
        return gaussian(tuple(indices))
    if name == "fred":
        return fred(tuple(indices))
    if name == "ercod":
        return ercod(tuple(indices))
    if name == "constant_background":
        return constant_background(int(indices[0]))
    if name == "linear_background":
        return linear_background(
            tuple(indices), time_origin=float(metadata.get("time_origin", 0.0))
        )
    if name == "polynomial_background":
        return polynomial_background(
            tuple(indices), time_origin=float(metadata.get("time_origin", 0.0))
        )
    if isinstance(name, str) and name.startswith("background_"):
        try:
            degree = int(name.split("_", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"unsupported mean model metadata name: {name}") from exc
        return background_function(
            degree, tuple(indices), time_origin=float(metadata.get("time_origin", 0.0))
        )
    raise ValueError(f"unsupported mean model metadata name: {name!r}")


def _metadata_component_entries(metadata):
    """Return ``(label, callable)`` pairs for a serialized mean model."""
    if not isinstance(metadata, Mapping):
        return []
    if metadata.get("name") != "sum":
        return [(str(metadata.get("name", "model")), _model_from_metadata(metadata))]
    entries = []
    counts = {}
    for term in metadata.get("terms", ()):
        for label, model in _metadata_component_entries(term):
            counts[label] = counts.get(label, 0) + 1
            display_label = label if counts[label] == 1 else f"{label} {counts[label]}"
            entries.append((display_label, model))
    return entries


def _component_entries(result, components):
    if components is None:
        return []
    if isinstance(components, str) and components == "auto":
        metadata = result.model_metadata.get("mean_function", {})
        if metadata.get("name") != "sum":
            return []
        try:
            return _metadata_component_entries(metadata)
        except (TypeError, ValueError):
            return []
    if isinstance(components, Mapping):
        entries = list(components.items())
    elif callable(components):
        entries = [(getattr(components, "__name__", "component"), components)]
    else:
        entries = []
        for item in components:
            if callable(item):
                entries.append((getattr(item, "__name__", "component"), item))
            elif (isinstance(item, (tuple, list)) and len(item) == 2
                  and callable(item[1])):
                entries.append((str(item[0]), item[1]))
            else:
                raise TypeError(
                    "components must be 'auto', None, a callable, a mapping, "
                    "or (label, callable) pairs"
                )
    if any(not callable(model) for _, model in entries):
        raise TypeError("every component must be callable")
    return [(str(label), model) for label, model in entries]


def _evaluate_display_offset(offset, time, result_time):
    if offset is None:
        return np.zeros_like(time, dtype=float)
    if callable(offset):
        values = offset(time)
    else:
        values = np.asarray(offset, dtype=float)
        if values.ndim == 0:
            return np.full_like(time, float(values), dtype=float)
        if (values.shape == result_time.shape and time.shape == result_time.shape
                and np.array_equal(time, result_time)):
            return values.copy()
        if values.shape == result_time.shape:
            order = np.argsort(result_time)
            return np.interp(time, result_time[order], values[order])
        if values.shape == time.shape:
            return values.copy()
        raise ValueError("display_offset must be scalar, callable, or match result.time")
    values = np.asarray(values, dtype=float)
    if values.shape != time.shape:
        raise ValueError("display_offset callable must return values matching time")
    return values


def plot_mcmc_fit(result, mean_function=None, *, components="auto",
                  estimate="map", prediction_time=None, max_samples=1500,
                  random_state=None, display_offset=None, background=None,
                  background_error=None, show_background=True, ax=None,
                  residual_ax=None,
                  show_residual=True, color="tab:blue", component_colors=None,
                  xlabel="time", ylabel="value", title=None,
                  figsize=(8.5, 6.5), dpi=200,
                  save_path=None, show=False):
    """Plot a posterior mean-model fit with an optional standardized residual panel.

    ``mean_function`` may be omitted when the result contains supported
    serialized mean-model metadata.  ``components="auto"`` overlays the
    serialized terms of a sum model.  Components are evaluated at the point
    selected by ``estimate`` and the posterior band includes the full model.
    """
    if not isinstance(result, (MCMCResult, NestedResult)):
        raise TypeError("result must be an MCMCResult or NestedResult")
    time = np.asarray(result.time, dtype=float)
    counts = np.asarray(result.counts, dtype=float)
    errors = np.asarray(result.errors, dtype=float)
    if (time.ndim != 1 or not time.size or counts.shape != time.shape
            or errors.shape != time.shape):
        raise ValueError("result must contain matching non-empty time, counts, and errors")
    if np.any(~np.isfinite(time)) or np.any(~np.isfinite(counts)):
        raise ValueError("result observations must be finite")
    if np.any(~np.isfinite(errors)) or np.any(errors <= 0):
        raise ValueError("result errors must be finite and positive")
    if result.samples.ndim != 2 or not result.n_samples:
        raise ValueError("result must contain a non-empty 2D posterior")

    metadata = result.model_metadata.get("mean_function", {})
    if mean_function is None:
        try:
            mean_function = _model_from_metadata(metadata)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "mean_function is required when result metadata cannot rebuild the model"
            ) from exc
    if not callable(mean_function):
        raise TypeError("mean_function must be callable")

    if prediction_time is None:
        prediction_time = np.linspace(time.min(), time.max(), 800)
    else:
        prediction_time = np.asarray(prediction_time, dtype=float)
        if prediction_time.ndim != 1 or not prediction_time.size:
            raise ValueError("prediction_time must be a non-empty 1D array")
    if np.any(~np.isfinite(prediction_time)):
        raise ValueError("prediction_time must contain only finite values")
    if max_samples is None:
        sample_indices = np.arange(result.n_samples)
    else:
        max_samples = int(max_samples)
        if max_samples <= 0:
            raise ValueError("max_samples must be positive or None")
        if max_samples >= result.n_samples:
            sample_indices = np.arange(result.n_samples)
        else:
            rng = np.random.default_rng(random_state)
            sample_indices = rng.choice(result.n_samples, max_samples, replace=False)

    theta = _theta_array(result, estimate)
    map_curve = np.asarray(mean_function(prediction_time, theta), dtype=float)
    if map_curve.shape != prediction_time.shape or np.any(~np.isfinite(map_curve)):
        raise ValueError("mean_function must return values matching time")
    posterior_curves = np.asarray([
        mean_function(prediction_time, result.samples[index])
        for index in sample_indices
    ], dtype=float)
    if (posterior_curves.ndim != 2
            or posterior_curves.shape[1] != prediction_time.size
            or np.any(~np.isfinite(posterior_curves))):
        raise ValueError("mean_function must return values matching time")
    curve16, curve50, curve84 = np.quantile(
        posterior_curves, [0.16, 0.50, 0.84], axis=0
    )
    observed_offset = _evaluate_display_offset(display_offset, time, time)
    prediction_offset = _evaluate_display_offset(
        display_offset, prediction_time, time
    )
    if background_error is not None and background is None:
        raise ValueError("background_error requires background")
    if show_background and background is not None:
        observed_background = _evaluate_display_offset(background, time, time)
        prediction_background = _evaluate_display_offset(
            background, prediction_time, time
        )
        observed_background_error = _evaluate_display_offset(
            background_error, time, time
        ) if background_error is not None else None
        prediction_background_error = _evaluate_display_offset(
            background_error, prediction_time, time
        ) if background_error is not None else None
        for name, values in (
            ("background", observed_background),
            ("background", prediction_background),
            ("background_error", observed_background_error),
            ("background_error", prediction_background_error),
        ):
            if values is not None and np.any(~np.isfinite(values)):
                raise ValueError(f"{name} must contain finite values")
        if (observed_background_error is not None
                and (np.any(observed_background_error < 0)
                     or np.any(prediction_background_error < 0))):
            raise ValueError("background_error must be non-negative")
    else:
        observed_background = prediction_background = None
        observed_background_error = prediction_background_error = None
    entries = _component_entries(result, components)
    if residual_ax is not None and ax is None:
        raise ValueError("residual_ax requires an external ax")
    if ax is None:
        if show_residual:
            figure, (fit_axis, residual_axis) = plt.subplots(
                2, 1, figsize=figsize, sharex=True,
                gridspec_kw={"height_ratios": (3, 1)}, constrained_layout=True,
            )
        else:
            figure, fit_axis = plt.subplots(figsize=figsize, constrained_layout=True)
            residual_axis = None
    else:
        fit_axis = ax
        figure = fit_axis.figure
        if show_residual and residual_ax is None:
            raise ValueError(
                "residual_ax must be provided with an external ax when "
                "show_residual=True"
            )
        if not show_residual and residual_ax is not None:
            raise ValueError(
                "residual_ax cannot be provided when show_residual=False"
            )
        residual_axis = residual_ax
        if residual_axis is not None and residual_axis.figure is not figure:
            raise ValueError("ax and residual_ax must belong to the same figure")

    fit_axis.fill_between(
        prediction_time, curve16 + prediction_offset, curve84 + prediction_offset,
        color=color, alpha=0.22, label="68% parameter-posterior band", zorder=1,
    )
    fit_axis.plot(
        prediction_time, curve50 + prediction_offset, color=color, lw=2,
        label="posterior median curve", zorder=4,
    )
    fit_axis.plot(
        prediction_time, map_curve + prediction_offset, color="tab:red", lw=1.4,
        ls="--", label=f"{str(estimate).upper()} curve", zorder=5,
    )
    colors = component_colors or {}
    if not isinstance(colors, Mapping):
        raise TypeError("component_colors must be a mapping from labels to colors")
    for index, (label, component) in enumerate(entries):
        component_curve = np.asarray(component(prediction_time, theta), dtype=float)
        if (component_curve.shape != prediction_time.shape
                or np.any(~np.isfinite(component_curve))):
            raise ValueError("component must return values matching time")
        fit_axis.plot(
            prediction_time, component_curve + prediction_offset,
            color=colors.get(label, f"C{index + 2}"), ls="--", lw=1.2,
            label=label, zorder=3,
        )
    if prediction_background is not None:
        if prediction_background_error is not None:
            fit_axis.fill_between(
                prediction_time,
                prediction_background - prediction_background_error,
                prediction_background + prediction_background_error,
                color="tab:orange", alpha=0.20, linewidth=0,
                label="background $\\pm 1\\sigma$", zorder=1,
            )
        fit_axis.plot(
            prediction_time, prediction_background, color="tab:orange",
            ls=":", lw=1.2, label="background", zorder=2,
        )
    fit_axis.step(
        time, counts + observed_offset, where="mid", color="black", lw=0.8,
        alpha=0.85, label="data", zorder=3,
    )
    fit_axis.errorbar(
        time, counts + observed_offset, yerr=errors, fmt="none", ecolor="black",
        alpha=0.45, elinewidth=0.7, capsize=0, zorder=2,
    )
    fit_axis.set_ylabel(ylabel)
    if title is not None:
        fit_axis.set_title(title)
    fit_axis.legend(frameon=False, fontsize=8, ncol=2)
    fit_axis.tick_params(axis="both", which="both", direction="in", top=True, right=True)

    if residual_axis is not None:
        posterior_at_data = np.asarray([
            mean_function(time, result.samples[index])
            for index in sample_indices
        ], dtype=float)
        if (posterior_at_data.shape != (sample_indices.size, time.size)
                or np.any(~np.isfinite(posterior_at_data))):
            raise ValueError("mean_function must return finite values matching time")
        median_at_data = np.median(posterior_at_data, axis=0)
        residual_values = (counts - median_at_data) / errors
        residual_axis.axhline(0.0, color="0.3", lw=1)
        # residual_axis.axhline(2.0, color="tab:red", ls="--", lw=1, label="+2 sigma")
        # residual_axis.axhline(-2.0, color="tab:red", ls="--", lw=1, label="-2 sigma")
        residual_axis.axhline(2.0, color="tab:red", ls="--", lw=1)
        residual_axis.axhline(-2.0, color="tab:red", ls="--", lw=1)
        residual_axis.step(time, residual_values, where="mid", color="black", lw=0.8,
                           alpha=0.85, zorder=3)
        residual_axis.errorbar(time, residual_values, yerr=np.ones_like(errors),
                               fmt="none", ecolor="black", alpha=0.45,
                               elinewidth=0.7, capsize=0, zorder=2)
        residual_axis.set_xlabel(xlabel)
        residual_axis.set_ylabel("resid. / error")
        residual_axis.legend(frameon=False, fontsize=8)
        residual_axis.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    else:
        fit_axis.set_xlabel(xlabel)

    fit_axis.set_xlim(float(time.min()), float(time.max()))
    if residual_axis is not None:
        residual_axis.set_xlim(float(time.min()), float(time.max()))
    return _finish(figure, save_path, dpi, show), (fit_axis, residual_axis)


def plot_gp_fit(result, mean_function, kernel_function, *, estimate="map",
                ax=None, save_path=None, dpi=300, show=False, title=None,
                color="tab:blue"):
    """Plot binned observations and one GP conditional mean with a 1-sigma band.

    The observations are drawn as a ``steps-mid`` curve, which treats each
    input time as the centre of a bin.  Their measurement errors remain as
    vertical error bars at the bin centres.
    """
    from .bayesian.gp import gp_predictive

    if result.time.size == 0 or result.counts.size == 0:
        raise ValueError("result must contain time, counts, and errors")
    theta = _theta_array(result, estimate)
    prediction_time = np.linspace(result.time.min(), result.time.max(), 500)
    mean, covariance = gp_predictive(
        theta, result.time, result.counts, result.errors,
        mean_function, kernel_function, prediction_time,
    )
    std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    if ax is None:
        figure, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    else:
        figure = ax.figure
    ax.step(result.time, result.counts, where="mid", color="0.18", lw=1.0,
            alpha=.82, label="Observed", zorder=3)
    ax.errorbar(result.time, result.counts, yerr=result.errors, fmt="none",
                ecolor="0.18", alpha=.45, elinewidth=.7, capsize=0, zorder=2)
    ax.plot(prediction_time, mean, color=color, lw=1.8,
            label=f"GP ({estimate.upper()})")
    ax.fill_between(prediction_time, mean - std, mean + std,
                    color=color, alpha=0.16, label=r"GP $1\sigma$")
    ax.set_xlabel("time")
    ax.set_ylabel("value")
    ax.set_title(title if title is not None else f"GP fit ({estimate})")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.legend(frameon=False)
    ax.grid(alpha=0.18, linewidth=.7)
    return _finish(figure, save_path, dpi, show), ax


def plot_gp_model_comparison(comparison, models, *, model_names=None,
                             estimate="map", prediction_time=None, ax=None,
                             save_path=None, dpi=300, show=False,
                             title="GP model comparison", colors=None):
    """Plot conditional GP curves for any named models in a comparison."""
    from .bayesian.gp import gp_predictive
    names = list(comparison.results) if model_names is None else list(model_names)
    if not names:
        raise ValueError("model_names must contain at least one model")
    missing = [name for name in names if name not in comparison.results or name not in models]
    if missing:
        raise KeyError("missing model definitions: " + ", ".join(map(str, missing)))
    first = comparison.results[names[0]]
    if first.time.size == 0 or first.counts.size == 0:
        raise ValueError("comparison results must contain observations")
    prediction_time = (np.linspace(first.time.min(), first.time.max(), 500)
                       if prediction_time is None else np.asarray(prediction_time, dtype=float))
    if prediction_time.ndim != 1 or not prediction_time.size:
        raise ValueError("prediction_time must be a non-empty one-dimensional array")
    if ax is None:
        figure, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    else:
        figure = ax.figure
    colors = colors or {}
    for index, name in enumerate(names):
        spec = models[name]
        if hasattr(spec, "mean"):
            mean_function, kernel_function = spec.mean, spec.kernel
        else:
            mean_function = spec.get("mean", spec.get("mean_function"))
            kernel_function = spec.get("kernel", spec.get("kernel_function"))
        result = comparison.results[name]
        mean, covariance = gp_predictive(
            _theta_array(result, estimate), result.time, result.counts,
            result.errors, mean_function, kernel_function, prediction_time,
        )
        color = colors.get(name, f"C{index}")
        ax.plot(prediction_time, mean, color=color, label=f"{name} ({estimate})")
        std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        ax.fill_between(prediction_time, mean - std, mean + std, color=color, alpha=0.12)
    ax.step(first.time, first.counts, where="mid", color="black", lw=1.0,
            label="data", zorder=3)
    ax.errorbar(first.time, first.counts, yerr=first.errors, fmt="none",
                ecolor="black", alpha=.45, elinewidth=.7, capsize=0, zorder=2)
    ax.set(xlabel="time", ylabel="value", title=title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    return _finish(figure, save_path, dpi, show), ax


def plot_gp_decomposition(predictions, time=None, counts=None, errors=None, *,
                          ax=None, save_path=None, dpi=300, show=False,
                          title="GP component decomposition"):
    """Plot named GP predictive components supplied by the caller."""
    if not hasattr(predictions, "items") or not predictions:
        raise TypeError("predictions must be a non-empty mapping")
    first = next(iter(predictions.values()))
    prediction_time = np.asarray(
        first.time if hasattr(first, "time") else first["time"],
        dtype=float,
    )
    if prediction_time.ndim != 1 or not prediction_time.size:
        raise ValueError("predictions must contain a non-empty time array")
    observation_time = None if time is None else np.asarray(time, dtype=float)
    if counts is not None:
        counts = np.asarray(counts, dtype=float)
        if observation_time is None:
            if counts.shape != prediction_time.shape:
                raise ValueError(
                    "time must be supplied when observations and predictions "
                    "have different lengths"
                )
            observation_time = prediction_time
        if observation_time.shape != counts.shape:
            raise ValueError("time and counts must have the same shape")
        if errors is not None:
            errors = np.asarray(errors, dtype=float)
            if errors.shape != counts.shape:
                raise ValueError("errors and counts must have the same shape")
    if ax is None:
        figure, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    else:
        figure = ax.figure
    if counts is not None:
        ax.step(observation_time, counts, where="mid", color="black", lw=1.0,
                label="data", zorder=3)
        if errors is not None:
            ax.errorbar(
                observation_time, counts, yerr=errors, fmt="none",
                ecolor="black", alpha=.45, elinewidth=.7, capsize=0, zorder=2,
            )
    for name, prediction in predictions.items():
        mean = np.asarray(prediction.mean if hasattr(prediction, "mean") else prediction["mean"], dtype=float)
        if mean.shape != prediction_time.shape:
            raise ValueError("all prediction means must match prediction time")
        std = getattr(prediction, "std", None)
        if std is None and isinstance(prediction, Mapping):
            std = prediction.get("std")
        ax.plot(prediction_time, mean, label=str(name))
        if std is not None:
            std = np.asarray(std, dtype=float)
            if std.shape != prediction_time.shape:
                raise ValueError("all prediction standard deviations must match prediction time")
            ax.fill_between(
                prediction_time, mean - std, mean + std, alpha=0.12,
            )
    ax.set(xlabel="time", ylabel="value", title=title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    return _finish(figure, save_path, dpi, show), ax


def _peak_label(peak, coordinate="frequency"):
    value = peak[coordinate]
    error = peak.get(f"{coordinate}_err")
    return (f"{coordinate[0]} = {value:.5g} +/- {error:.3g}"
            if error is not None and np.isfinite(error)
            else f"{coordinate[0]} = {value:.5g}")


def _remove_joining_y_ticks(upper_ax, lower_ax):
    upper_min, upper_max = sorted(upper_ax.get_ylim())
    upper_ticks = upper_ax.get_yticks()
    upper_ticks = upper_ticks[(upper_ticks >= upper_min) & (upper_ticks <= upper_max)]
    if len(upper_ticks) > 1:
        upper_ax.set_yticks(upper_ticks[1:])

    lower_min, lower_max = sorted(lower_ax.get_ylim())
    lower_ticks = lower_ax.get_yticks()
    lower_ticks = lower_ticks[(lower_ticks >= lower_min) & (lower_ticks <= lower_max)]
    if len(lower_ticks) > 1:
        lower_ax.set_yticks(lower_ticks[:-1])


def _remove_leftmost_x_tick(axis):
    x_min, x_max = sorted(axis.get_xlim())
    ticks = axis.get_xticks()
    ticks = ticks[(ticks >= x_min) & (ticks <= x_max)]
    if len(ticks) > 1:
        axis.set_xticks(ticks[1:])


def _set_exact_limits(axis, *, x=None, y=None):
    for values, setter in ((x, axis.set_xlim), (y, axis.set_ylim)):
        if values is None:
            continue
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size and finite.min() < finite.max():
            setter(finite.min(), finite.max())


def _style_axis(axis, *, x=None, y=None, legend_loc="upper right"):
    """Apply the shared publication-style axes without changing plotted data."""
    _set_exact_limits(axis, x=x, y=y)
    axis.minorticks_on()
    axis.tick_params(which="both", direction="in", top=True, right=True)
    axis.tick_params(which="major", length=6, width=1.1)
    axis.tick_params(which="minor", length=3, width=.9)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.1)
    axis.grid(False)
    handles, labels = axis.get_legend_handles_labels()
    if labels:
        axis.legend(handles, labels, loc=legend_loc, frameon=False)


def _draw_peak_line(axis, position, *, horizontal=False, color="red",
                    label="_nolegend_"):
    method = axis.axhline if horizontal else axis.axvline
    return method(position, color=color, linestyle="--", linewidth=1.2,
                  label=label)


def _plot_extra_curves(axis, coordinate, extra_curves, *, values_on_x=False,
                       coordinate_name="the x-axis"):
    """Plot user-supplied values against an existing coordinate grid."""
    if extra_curves is None:
        return
    curves = [extra_curves] if isinstance(extra_curves, Mapping) else extra_curves
    if isinstance(curves, (str, bytes)):
        raise TypeError("extra_curves must be a mapping or an iterable of mappings")
    try:
        curves = list(curves)
    except TypeError as exc:
        raise TypeError("extra_curves must be a mapping or an iterable of mappings") from exc

    coordinate = np.asarray(coordinate)
    for index, curve in enumerate(curves):
        if not isinstance(curve, Mapping):
            raise TypeError(f"extra_curves[{index}] must be a mapping")
        if "values" not in curve:
            raise ValueError(f"extra_curves[{index}] must contain 'values'")
        values = np.asarray(curve["values"])
        if values.ndim == 0:
            values = np.full(len(coordinate), values.item())
        elif values.ndim != 1:
            raise ValueError(f"extra_curves[{index}]['values'] must be one-dimensional")
        if len(values) != len(coordinate):
            raise ValueError(
                f"extra_curves[{index}]['values'] must have the same length as "
                f"{coordinate_name} ({len(coordinate)}), got {len(values)}"
            )
        plot_kwargs = {key: value for key, value in curve.items() if key != "values"}
        if values_on_x:
            axis.plot(values, coordinate, **plot_kwargs)
        else:
            axis.plot(coordinate, values, **plot_kwargs)


@cited_by("foster1996")
def plot_wwz(result: WWZResult, *, ax=None, projection_ax=None, light_curve_ax=None,
             show_coi=True, mask_coi=False, projection_use_coi=True, coi_alpha=0.18,
             show_projection=True, show_light_curve=False,
             show_colorbar=True, show_colorbar_label=True,
             save_path=None, title="WWZ", cmap="Greys", power_scale="auto",
             figsize=(12, 7),
             dpi=200, show=False, show_peaks=False, peak_kwargs=None,
             extra_curves=None):
    """Plot a WWZ time-frequency map and its optional projections.

    When ``mask_coi`` is true, power outside the cone of influence is removed
    before plotting. Matplotlib therefore derives the color scale exclusively
    from finite power values inside the COI.
    """
    if not isinstance(result, WWZResult):
        raise TypeError("result must be a WWZResult")
    if not isinstance(power_scale, str) or power_scale not in ("auto", "linear", "log"):
        raise ValueError("power_scale must be 'auto', 'linear', or 'log'")
    if (projection_ax is not None or light_curve_ax is not None) and ax is None:
        raise ValueError("ax must be provided with projection_ax or light_curve_ax")
    if ax is not None and show_light_curve and light_curve_ax is None:
        raise ValueError("light_curve_ax is required with an external ax when show_light_curve=True")
    if show_light_curve and (len(result.time) == 0 or len(result.values) == 0):
        raise ValueError("light-curve data are unavailable; recompute WWZ with the current version")
    if extra_curves is not None and (not show_projection if ax is None else projection_ax is None):
        raise ValueError("WWZ extra_curves require the projection panel")
    colorbar_ax = None
    if ax is None:
        figure = plt.figure(figsize=figsize)
        row_count = 2 if show_light_curve else 1
        main_row = row_count - 1
        width_ratios = [5, 1] if show_projection else [1]
        if show_colorbar:
            width_ratios.append(.16 if show_projection else .035)
        grid = figure.add_gridspec(
            row_count, len(width_ratios), width_ratios=width_ratios,
            height_ratios=(1.2, 4) if show_light_curve else None,
            wspace=0, hspace=0 if show_light_curve else None,
            left=.08, right=.98, bottom=.1, top=.93,
        )
        if show_light_curve:
            light_curve_ax = figure.add_subplot(grid[0, 0])
            ax = figure.add_subplot(grid[main_row, 0], sharex=light_curve_ax)
        else:
            ax = figure.add_subplot(grid[main_row, 0])
        projection_ax = figure.add_subplot(grid[main_row, 1], sharey=ax) if show_projection else None
        if show_colorbar:
            colorbar_ax = figure.add_subplot(grid[main_row, -1])
    else:
        figure = ax.figure
    plot_power = result.power
    if mask_coi:
        if result.coi.shape != (2, len(result.frequency)):
            raise ValueError("result.coi must have shape (2, len(result.frequency))")
        tau_grid = result.tau[:, np.newaxis]
        inside_coi = ((tau_grid >= result.coi[0][np.newaxis, :])
                      & (tau_grid <= result.coi[1][np.newaxis, :]))
        plot_power = np.where(inside_coi, result.power, np.nan)
        if not np.any(np.isfinite(plot_power)):
            raise ValueError("no finite WWZ power remains inside the COI")
    plot_power = np.asarray(plot_power, dtype=float)
    positive_power = plot_power[np.isfinite(plot_power) & (plot_power > 0)]
    selected_power_scale = power_scale
    if power_scale == "auto" and positive_power.size:
        if np.percentile(positive_power, 95) < 0.1 * positive_power.max():
            selected_power_scale = "log"
            warnings.warn(
                "WWZ power spans a wide dynamic range. Switched to logarithmic "
                "color scaling. Set power_scale='linear' to force linear scaling.",
                UserWarning,
                stacklevel=2,
            )
    if selected_power_scale == "log" and not positive_power.size:
        raise ValueError("log power scaling requires at least one finite, positive WWZ power value")
    masked_power = np.ma.masked_where(
        ~np.isfinite(plot_power) | (plot_power <= 0), plot_power,
    )
    power_cmap = plt.get_cmap(cmap).with_extremes(bad="white")
    if selected_power_scale == "log":
        lower, upper = float(positive_power.min()), float(positive_power.max())
        if lower == upper:
            padding = np.sqrt(10.0)
            lower, upper = lower / padding, upper * padding
        power_norm = LogNorm(vmin=lower, vmax=upper)
    elif positive_power.size:
        power_norm = Normalize(
            vmin=float(positive_power.min()), vmax=float(positive_power.max()),
        )
    else:
        power_norm = Normalize(vmin=0.0, vmax=1.0)
    image = ax.pcolormesh(
        result.tau, result.frequency, masked_power.T, shading="auto",
        cmap=power_cmap, norm=power_norm,
    )
    ax.set(xlabel="Time", ylabel="Frequency", title=title)
    if show_light_curve:
        light_curve_ax.step(result.time, result.values, where="mid", color="blue", linewidth=1.3)
        if result.uncertainty is not None:
            light_curve_ax.errorbar(
                result.time, result.values, yerr=result.uncertainty, fmt="none",
                ecolor="0.45", elinewidth=.8, alpha=.65, capsize=0,
            )
        light_curve_ax.set(ylabel="Value")
        light_curve_ax.tick_params(axis="x", which="both", labelbottom=False)
        _remove_joining_y_ticks(light_curve_ax, ax)
        ax.set_title("")
        light_curve_ax.set_title(title)
    if show_colorbar:
        label = "WWZ power" if show_colorbar_label else ""
        figure.colorbar(image, ax=ax, cax=colorbar_ax, label=label)
    if show_coi and result.coi.shape == (2, len(result.frequency)):
        left, right = result.coi
        # A light neutral overlay keeps the edge regions visibly shaded on the
        # default grayscale power map without hiding the underlying structure.
        frequency = result.frequency
        time_min, time_max = result.tau.min(), result.tau.max()
        if np.isclose(left[0], right[0]):
            outside_vertices = np.column_stack((
                np.concatenate(([time_min, time_min, left[-1]], left[::-1], right[1:],
                                [time_max, time_max])),
                np.concatenate(([frequency[0], frequency[-1], frequency[-1]],
                                frequency[::-1], frequency[1:],
                                [frequency[-1], frequency[0]])),
            ))
            ax.add_patch(Polygon(
                outside_vertices, closed=True, facecolor="0.35", edgecolor="none",
                linewidth=0, alpha=coi_alpha, antialiased=False,
            ))
        else:
            ax.fill_betweenx(frequency, time_min, left, color="0.35", alpha=coi_alpha,
                             linewidth=0, edgecolor="none", antialiased=False)
            ax.fill_betweenx(frequency, right, time_max, color="0.35", alpha=coi_alpha,
                             linewidth=0, edgecolor="none", antialiased=False)
        separated = ~np.isclose(left, right)
        ax.plot(np.where(separated, left, np.nan), frequency, color="white", linewidth=.8)
        ax.plot(np.where(separated, right, np.nan), frequency, color="white", linewidth=.8)
    if projection_ax is not None:
        bounds = (result.time[0], result.time[-1]) if result.time.size else None
        projection = project_wwz(
            result.power, result.tau, result.frequency, result.c,
            use_coi=projection_use_coi, time_bounds=bounds,
        )
        projection_ax.plot(
            projection, result.frequency, color="blue", linewidth=1.3,
            label="Mean WWZ power",
        )
        _plot_extra_curves(
            projection_ax, result.frequency, extra_curves,
            values_on_x=True, coordinate_name="frequency",
        )
        projection_ax.set(xlabel="Mean WWZ power")
        projection_ax.tick_params(axis="y", labelleft=False)
        _remove_leftmost_x_tick(projection_ax)
        if show_peaks:
            for peak in result.find_peaks(use_coi=projection_use_coi, **(peak_kwargs or {})):
                _draw_peak_line(projection_ax, peak["frequency"], horizontal=True)
                projection_ax.annotate(
                    _peak_label(peak),
                    (projection[peak["index"]], peak["frequency"]),
                    xytext=(-4, 3), textcoords="offset points",
                    ha="right", va="bottom", clip_on=True,
                )
        _style_axis(projection_ax, y=result.frequency)
    _style_axis(ax, x=result.tau, y=result.frequency)
    if light_curve_ax is not None:
        _style_axis(light_curve_ax, x=result.tau)
    return _finish(figure, save_path, dpi, show), (ax, projection_ax)


def _plot_periodogram(result, *, ax, x_axis, log_x, title, ylabel, show_peaks,
                      peak_kwargs, extra_curves, series_label,
                      peak_label_mode="annotation"):
    if x_axis not in {"frequency", "period"}:
        raise ValueError("x_axis must be 'frequency' or 'period'")
    x = result.frequency if x_axis == "frequency" else result.period
    ax.plot(
        x, result.power if hasattr(result, "power") else result.statistic,
        color="blue", linewidth=1.2, label=series_label,
    )
    _plot_extra_curves(ax, x, extra_curves)
    if show_peaks:
        peaks = result.find_peaks(**(peak_kwargs or {}))
        peak_colors = (plt.get_cmap("turbo", len(peaks) + 1)
                       if peak_label_mode == "legend" and peaks else None)
        for index, peak in enumerate(peaks):
            px = peak["frequency"] if x_axis == "frequency" else peak["period"]
            peak_height = peak.get("power", peak.get("statistic", 0))
            label = _peak_label(peak, "frequency" if x_axis == "frequency" else "period")
            if peak_label_mode == "legend":
                _draw_peak_line(ax, px, color=peak_colors(index + 1), label=label)
            else:
                _draw_peak_line(ax, px)
                ax.annotate(label, (px, peak_height * .5))
    if log_x: ax.set_xscale("log")
    ax.set(xlabel=x_axis.title(), ylabel=ylabel, title=title)
    _style_axis(
        ax, x=x,
        legend_loc=("best" if show_peaks and peak_label_mode == "legend"
                    else "upper right"),
    )


@cited_by("lomb1976", "scargle1982", "vanderplas2018")
def plot_lomb_scargle(result: LombScargleResult, *, ax=None, save_path=None, title=None,
                       x_axis="frequency", log_x=False, figsize=(8, 4.8), dpi=200,
                       show=False, show_peaks=False, peak_label_mode="annotation",
                       peak_kwargs=None,
                       extra_curves=None):
    if not isinstance(result, LombScargleResult): raise TypeError("result must be a LombScargleResult")
    if (not isinstance(peak_label_mode, str)
            or peak_label_mode not in {"annotation", "legend"}):
        raise ValueError("peak_label_mode must be 'annotation' or 'legend'")
    figure, axis = (plt.subplots(figsize=figsize) if ax is None else (ax.figure, ax))
    _plot_periodogram(
        result, ax=axis, x_axis=x_axis, log_x=log_x,
        title=title if title is not None else (
            "Generalized Lomb-Scargle" if result.is_generalized else "Lomb-Scargle"
        ),
        ylabel="Power", show_peaks=show_peaks, peak_kwargs=peak_kwargs,
        extra_curves=extra_curves, series_label="Lomb-Scargle power",
        peak_label_mode=peak_label_mode,
    )
    return _finish(figure, save_path, dpi, show), axis


@cited_by("jurkevich1971")
def plot_jurkevich(result: JurkevichResult, *, ax=None, save_path=None, title="Jurkevich",
                   x_axis="period", log_x=False, figsize=(8, 4.8), dpi=200,
                   show=False, show_peaks=False, peak_kwargs=None,
                   extra_curves=None):
    if not isinstance(result, JurkevichResult): raise TypeError("result must be a JurkevichResult")
    figure, axis = (plt.subplots(figsize=figsize) if ax is None else (ax.figure, ax))
    x = result.period
    axis.plot(x, result.v_norm, color="blue", linewidth=1.2, label="Normalized variance")
    _plot_extra_curves(axis, x, extra_curves)
    if log_x: axis.set_xscale("log")
    if show_peaks:
        for peak in result.find_peaks(**(peak_kwargs or {})):
            _draw_peak_line(axis, peak["period"])
    axis.set(xlabel="Period", ylabel="Normalized variance", title=title)
    _style_axis(axis, x=x)
    return _finish(figure, save_path, dpi, show), axis


@cited_by("edelson1988")
def plot_dcf(result: DCFResult, *, ax=None, save_path=None, title="DCF",
             figsize=(8, 4.8), dpi=200, show=False, show_peaks=False, peak_kwargs=None,
             extra_curves=None):
    if not isinstance(result, DCFResult): raise TypeError("result must be a DCFResult")
    figure, axis = (plt.subplots(figsize=figsize) if ax is None else (ax.figure, ax))
    axis.errorbar(result.lag, result.correlation, yerr=result.error, fmt=".", color="0.55", alpha=.5)
    axis.plot(result.lag, result.correlation, color="blue", linewidth=1.1, label="DCF coefficient")
    _plot_extra_curves(axis, result.lag, extra_curves)
    if show_peaks:
        for peak in result.find_peaks(**(peak_kwargs or {})):
            _draw_peak_line(axis, peak["lag"])
    axis.set(xlabel="Lag tau", ylabel="DCF coefficient", title=title)
    _style_axis(axis, x=result.lag)
    return _finish(figure, save_path, dpi, show), axis


@cited_by("buccheri1983", "kerr2011")
def plot_z2n(result: Z2nResult, *, ax=None, save_path=None, title=None,
             x_axis="frequency", log_x=False, figsize=(8, 4.8), dpi=200,
             show=False, show_peaks=False, peak_kwargs=None,
             extra_curves=None):
    if not isinstance(result, Z2nResult): raise TypeError("result must be a Z2nResult")
    figure, axis = (plt.subplots(figsize=figsize) if ax is None else (ax.figure, ax))
    _plot_periodogram(result, ax=axis, x_axis=x_axis, log_x=log_x,
                      title=title if title is not None else rf"$Z^2_{{{result.n_harmonics}}}$ periodogram",
                      ylabel=rf"$Z^2_{{{result.n_harmonics}}}$",
                      show_peaks=show_peaks, peak_kwargs=peak_kwargs, extra_curves=extra_curves,
                      series_label=rf"$Z^2_{{{result.n_harmonics}}}$ statistics")
    return _finish(figure, save_path, dpi, show), axis


@cited_by("huang1998", "yan2024")
def plot_hht(result: HHTResult, *, axes=None, save_path=None,
             title=None, cmap="viridis", figsize=(7, 5), dpi=300,
             show=False, imf_indices=None, show_residual=False,
             frequency_range=None, signal_components=None,
             component_labels=None, component_colors=None,
             spectrum_components=None, markers=None, amplitude_max=None,
             spectrum_facecolor="#402ca8", show_signal=False,
             frequency_scale=1.0, frequency_label=None):
    """Plot an amplitude-coloured Hilbert time-frequency diagram.

    The default figure contains one spectrum axis.  It uses the instantaneous
    amplitudes and frequencies stored in ``result`` directly, so the plotted
    data always match the analysis result.  Set ``show_signal=True`` to add a
    signal/IMF panel above it.  ``signal_components`` and
    ``spectrum_components`` remain available for compatibility with synthetic
    component comparisons.
    """
    if not isinstance(result, HHTResult):
        raise TypeError("result must be an HHTResult")
    if result.imfs.ndim != 2 or result.imfs.shape[1] != result.time.size:
        raise ValueError("result.imfs must have shape (n_imfs, len(result.time))")
    if result.hilbert_spectrum.shape != (result.frequency.size, result.time.size):
        raise ValueError("result.hilbert_spectrum shape must be (len(frequency), len(time))")
    if not np.isfinite(frequency_scale) or frequency_scale <= 0:
        raise ValueError("frequency_scale must be finite and positive")
    if imf_indices is None:
        indices = tuple(range(result.n_imfs))
    else:
        indices = tuple(int(index) for index in imf_indices)
        if not indices or any(index < 0 or index >= result.n_imfs for index in indices):
            raise ValueError("imf_indices must contain valid IMF indices")
    show_signal = bool(show_signal or show_residual or signal_components is not None)

    def _curves(value, default_labels):
        if value is None:
            return [], tuple(default_labels)
        if isinstance(value, Mapping):
            labels = tuple(str(label) for label in value)
            curves = [value[label] for label in value]
        else:
            curves = list(value) if not isinstance(value, np.ndarray) else list(value)
            labels = tuple(default_labels[:len(curves)])
        array_curves = []
        for curve in curves:
            array = np.asarray(curve, dtype=float)
            if array.shape != result.time.shape or not np.all(np.isfinite(array)):
                raise ValueError("each HHT plot curve must match result.time and be finite")
            array_curves.append(array)
        if component_labels is not None:
            labels = tuple(str(label) for label in component_labels)
        if len(labels) != len(array_curves):
            raise ValueError("component_labels must match the number of curves")
        return array_curves, labels

    if signal_components is None:
        source_curves = [np.asarray(result.imfs[index], dtype=float) for index in indices]
        source_labels = tuple(f"IMF {index + 1}" for index in indices)
    else:
        source_curves, source_labels = _curves(
            signal_components, tuple(f"IMF {index + 1}" for index in indices),
        )

    spectrum_curves, _ = _curves(
        spectrum_components,
        tuple(f"IMF {index + 1}" for index in indices),
    )
    if spectrum_curves:
        spectrum_amplitudes = []
        spectrum_frequencies = []
        for curve in spectrum_curves:
            analytic = hilbert(curve)
            spectrum_amplitudes.append(np.abs(analytic))
            spectrum_frequencies.append(
                np.gradient(np.unwrap(np.angle(analytic)), result.time) / (2.0 * np.pi)
            )
    else:
        spectrum_amplitudes = [np.asarray(result.instantaneous_amplitude[index], dtype=float)
                               for index in indices]
        spectrum_frequencies = [np.asarray(result.instantaneous_frequency[index], dtype=float)
                                for index in indices]

    scaled_frequencies = [frequency * float(frequency_scale)
                          for frequency in spectrum_frequencies]
    if frequency_range is None:
        finite_values = [
            values[np.isfinite(values) & (values >= 0)]
            for values in scaled_frequencies
            if np.any(np.isfinite(values) & (values >= 0))
        ]
        finite = np.concatenate(finite_values) if finite_values else np.asarray([], dtype=float)
        limits = np.asarray((0.0, float(np.max(finite)) if finite.size else 1.0), dtype=float)
        if limits[1] <= limits[0]:
            limits[1] = 1.0
    else:
        limits = np.asarray(frequency_range, dtype=float)
        if limits.shape != (2,) or not np.all(np.isfinite(limits)) or limits[1] <= limits[0]:
            raise ValueError("frequency_range must be two finite, increasing values")

    if axes is None:
        if show_signal:
            figure, axis_array = plt.subplots(
                2, 1, figsize=figsize, sharex=True, constrained_layout=True,
                gridspec_kw={"height_ratios": (1.0, 2.0)},
            )
            signal_ax, spectrum_ax = axis_array
        else:
            figure, spectrum_ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
            signal_ax = None
    else:
        try:
            axis_array = tuple(axes) if not hasattr(axes, "plot") else (axes,)
        except TypeError as exc:
            raise TypeError("axes must be a matplotlib axis or an iterable of axes") from exc
        if len(axis_array) == 1:
            if show_signal:
                raise ValueError("show_signal requires two axes when axes is supplied")
            signal_ax, spectrum_ax = None, axis_array[0]
        elif len(axis_array) == 2:
            signal_ax, spectrum_ax = axis_array
            show_signal = True
        else:
            raise ValueError("axes must contain one or two matplotlib axes")
        figure = spectrum_ax.figure
        if any(axis.figure is not figure for axis in axis_array):
            raise ValueError("all axes must belong to the same figure")

    if show_signal:
        signal_ax.plot(result.time, result.values, color="tab:blue", linewidth=0.9,
                       label="Observed")
        colors = component_colors or tuple(f"C{index}" for index in range(len(source_curves)))
        if isinstance(colors, Mapping):
            curve_colors = [colors.get(label, f"C{index}")
                            for index, label in enumerate(source_labels)]
        else:
            curve_colors = [colors[index % len(colors)] for index in range(len(source_curves))]
        for curve, label, color in zip(source_curves, source_labels, curve_colors):
            signal_ax.plot(result.time, curve, color=color, linewidth=0.8, label=label)
        if show_residual:
            signal_ax.plot(result.time, result.residual, color="tab:orange", linewidth=1.0,
                           linestyle="--", label="Residual")
        signal_ax.set_ylabel("Intensity")
        signal_ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.2")
        signal_ax.tick_params(axis="x", which="both", labelbottom=False)

    all_amplitudes = np.concatenate([
        values[np.isfinite(values)] for values in spectrum_amplitudes
        if np.any(np.isfinite(values))
    ])
    if amplitude_max is not None:
        vmax = float(amplitude_max)
        if not np.isfinite(vmax) or vmax <= 0:
            raise ValueError("amplitude_max must be finite and positive")
    else:
        vmax = float(np.nanmax(all_amplitudes)) if all_amplitudes.size else 0.0
        # A manually assembled result may contain no amplitude values yet.
        # Keep the panel plottable with an explicit, stable colour range.
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0
    norm = Normalize(vmin=0.0, vmax=vmax, clip=True)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    marker = markers[0] if isinstance(markers, (tuple, list)) and markers else (markers or ".")
    for amplitude, frequency in zip(spectrum_amplitudes, scaled_frequencies):
        finite_amplitude = np.isfinite(amplitude)
        if not np.any(finite_amplitude):
            continue
        amplitude_cutoff = 0.15 * float(np.max(amplitude[finite_amplitude]))
        valid = (finite_amplitude & (amplitude >= amplitude_cutoff)
                 & np.isfinite(frequency) & (frequency >= limits[0])
                 & (frequency <= limits[1]))
        spectrum_ax.scatter(
            result.time[valid], frequency[valid], c=amplitude[valid],
            cmap=cmap, norm=norm, marker=marker, s=8, linewidths=0,
            rasterized=True,
        )
    spectrum_ax.set_facecolor(spectrum_facecolor)
    time_unit = str(result.time_unit)
    frequency_text = frequency_label or f"Frequency ({result.frequency_unit})"
    spectrum_ax.set(
        xlabel=f"Time ({time_unit})" if time_unit != "unknown" else "Time",
        ylabel=frequency_text,
    )
    spectrum_ax.set_ylim(float(limits[0]), float(limits[1]))
    display_title = title if title is not None else str(result.method).upper()
    if display_title:
        spectrum_ax.text(
            0.98, 0.95, display_title, transform=spectrum_ax.transAxes,
            ha="right", va="top", color="white", fontweight="bold",
        )
    figure.colorbar(mappable, ax=spectrum_ax, label="Amplitude", pad=0.02)

    styled_axes = ((signal_ax, None), (spectrum_ax, limits)) if signal_ax is not None else ((spectrum_ax, limits),)
    for axis, y_limits in styled_axes:
        _set_exact_limits(axis, x=result.time, y=y_limits)
        axis.minorticks_on()
        axis.tick_params(which="both", direction="in", top=True, right=True)
        axis.tick_params(which="major", length=5, width=0.8)
        axis.tick_params(which="minor", length=2.5, width=0.7)
        for spine in axis.spines.values():
            spine.set_linewidth(0.8)
        axis.grid(False)
    return _finish(figure, save_path, dpi, show, font_family="sans-serif"), (
        (signal_ax, spectrum_ax) if signal_ax is not None else spectrum_ax
    )
