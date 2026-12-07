"""Small, high-level entry points for Gaussian-process inference."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..references import cited_by
from ..results import NestedResult
from .evidence import bayes_factor
from .likelihood import gp_likelihood
from .mcmc import run_mcmc
from .evidence import run_nested

__all__ = ["gp_fit", "gp_compare", "GPComparisonResult"]


@dataclass(frozen=True)
class GPComparisonResult:
    """Attribute-based results from independent H0 and H1 fits."""

    h0: NestedResult
    h1: NestedResult
    logz_h0: float
    logz_h1: float
    logzerr_h0: float
    logzerr_h1: float
    log_bf10: float
    log_bf10_error: float
    bf10: float
    _mean_function: object = field(default=None, repr=False, compare=False)
    _kernel_h0: object = field(default=None, repr=False, compare=False)
    _kernel_h1: object = field(default=None, repr=False, compare=False)

    @property
    def posterior(self):
        """Both model posteriors, addressable as ``.posterior.h0/h1``."""
        from ..results import ResultNamespace
        return ResultNamespace(h0=self.h0.posterior, h1=self.h1.posterior)

    def plot_h0(self, *, estimate="map", save_path=None, show=False, **kwargs):
        """Plot observations and the H0 conditional GP curve."""
        from ..visualization import plot_gp_fit
        return plot_gp_fit(
            self.h0, self._mean_function, self._kernel_h0,
            estimate=estimate, save_path=save_path, show=show, **kwargs,
        )

    def plot_h1(self, *, estimate="map", save_path=None, show=False, **kwargs):
        """Plot observations and the H1 conditional GP curve."""
        from ..visualization import plot_gp_fit
        return plot_gp_fit(
            self.h1, self._mean_function, self._kernel_h1,
            estimate=estimate, save_path=save_path, show=show, **kwargs,
        )

    def plot_h0h1(self, *, estimate="map", save_path=None, show=False, **kwargs):
        """Plot H0 and H1 conditional GP curves against the same data."""
        from ..visualization import plot_gp_comparison
        return plot_gp_comparison(
            self, self._mean_function, self._kernel_h0, self._kernel_h1,
            estimate=estimate, save_path=save_path, show=show, **kwargs,
        )

    def plot_h0_corner(self, **kwargs):
        """Plot the H0 nested posterior corner projection."""
        return self.h0.plot_corner(**kwargs)

    def plot_h1_corner(self, **kwargs):
        """Plot the H1 nested posterior corner projection."""
        return self.h1.plot_corner(**kwargs)


def _validate_backend(backend):
    backend = str(backend).lower()
    if backend not in {"dense", "celerite"}:
        raise ValueError("backend must be 'dense' or 'celerite'")
    return backend


def _bound_likelihood(backend):
    def likelihood(theta, time, counts, errors, mean_function, kernel_function):
        return gp_likelihood(
            theta, time, counts, errors, mean_function, kernel_function,
            backend=backend,
        )

    likelihood.__name__ = "gp_likelihood"
    likelihood.metadata = {"name": "gp_likelihood", "backend": backend}
    return likelihood


@cited_by("hubner2022_apjs", "foremanmackey2017")
def gp_fit(
    time,
    counts,
    errors,
    prior,
    mean_function,
    kernel_function,
    *,
    sampler="nested",
    backend="dense",
    sampler_config=None,
    output_path=None,
    seed=None,
    model_id=None,
    parameter_names=None,
    metadata=None,
    progress=True,
):
    """Fit one GP model with either MCMC or nested sampling.

    ``gp_fit`` is the GP-facing entry point. ``run_mcmc`` and ``run_nested``
    remain the lower-level generic samplers; this function only binds the GP
    likelihood and chooses one of them.
    """
    backend = _validate_backend(backend)
    sampler = str(sampler).lower()
    if sampler not in {"mcmc", "nested"}:
        raise ValueError("sampler must be 'mcmc' or 'nested'")
    if not callable(mean_function) or not callable(kernel_function):
        raise TypeError("mean_function and kernel_function must be callable")
    config = {} if sampler_config is None else dict(sampler_config)
    config.pop("progress", None)
    config.pop("print_progress", None)
    model_group = {
        "mean_function": mean_function,
        "kernel_function": kernel_function,
    }
    likelihood = _bound_likelihood(backend)
    common = dict(
        time=time,
        counts=counts,
        errors=errors,
        prior=prior,
        likelihood_function=likelihood,
        model_group=model_group,
        output_path=output_path,
        seed=seed,
        model_id=model_id,
        parameter_names=parameter_names,
        metadata={"backend": backend, **({} if metadata is None else dict(metadata))},
    )
    if sampler == "mcmc":
        return run_mcmc(mcmc_config=config, progress=progress, **common)
    return run_nested(nested_config=config, progress=progress, **common)


@cited_by("vaughan2010", "hubner2022_apjs")
def gp_compare(
    time,
    counts,
    errors,
    prior_h0,
    prior_h1,
    mean_function,
    kernel_h0,
    kernel_h1,
    *,
    backend="dense",
    nested_config=None,
    output_dir=None,
    seed=None,
    parameter_names_h0=None,
    parameter_names_h1=None,
    metadata=None,
    progress=True,
):
    """Fit H0/H1 with nested sampling and return their BF10 comparison.

    H0 and H1 are independent nested runs. Their results and evidence values
    are returned as named attributes.
    """
    backend = _validate_backend(backend)
    config = {} if nested_config is None else dict(nested_config)
    output_dir = None if output_dir is None else Path(output_dir)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    h0_path = None if output_dir is None else output_dir / "h0_nested.npz"
    h1_path = None if output_dir is None else output_dir / "h1_nested.npz"
    h0 = gp_fit(
        time, counts, errors, prior_h0, mean_function, kernel_h0,
        sampler="nested", backend=backend, sampler_config=config,
        output_path=h0_path, seed=seed, model_id="H0",
        parameter_names=parameter_names_h0, metadata=metadata, progress=progress,
    )
    h1 = gp_fit(
        time, counts, errors, prior_h1, mean_function, kernel_h1,
        sampler="nested", backend=backend, sampler_config=config,
        output_path=h1_path,
        seed=None if seed is None else int(seed) + 1,
        model_id="H1", parameter_names=parameter_names_h1, metadata=metadata,
        progress=progress,
    )
    log_bf10 = float(h1.log_evidence - h0.log_evidence)
    comparison = GPComparisonResult(
        h0=h0,
        h1=h1,
        logz_h0=float(h0.log_evidence),
        logz_h1=float(h1.log_evidence),
        logzerr_h0=float(h0.log_evidence_error),
        logzerr_h1=float(h1.log_evidence_error),
        log_bf10=log_bf10,
        log_bf10_error=float(np.hypot(
            h0.log_evidence_error, h1.log_evidence_error
        )),
        bf10=bayes_factor(h1.log_evidence, h0.log_evidence, log_input=True),
        _mean_function=mean_function,
        _kernel_h0=kernel_h0,
        _kernel_h1=kernel_h1,
    )
    if output_dir is not None:
        summary = {
            "logz_h0": comparison.logz_h0,
            "logz_h1": comparison.logz_h1,
            "logzerr_h0": comparison.logzerr_h0,
            "logzerr_h1": comparison.logzerr_h1,
            "log_bf10": comparison.log_bf10,
            "log_bf10_error": comparison.log_bf10_error,
            "bf10": comparison.bf10,
        }
        (output_dir / "gp_comparison.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return comparison
