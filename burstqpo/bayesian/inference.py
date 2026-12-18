"""Small, high-level entry points for Gaussian-process inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..references import cited_by
from .evidence import bayes_factor
from .likelihood import gp_likelihood
from .mcmc import run_mcmc
from .evidence import run_nested

__all__ = [
    "GPModelSpec", "GPModelComparisonResult", "gp_fit", "gp_compare_models",
]


@dataclass(frozen=True)
class GPModelSpec:
    """Configuration for one model in :func:`gp_compare_models`."""

    prior: object
    mean: object
    kernel: object
    parameter_names: object = None
    metadata: object = None

    def __post_init__(self):
        if not callable(self.prior):
            raise TypeError("GPModelSpec.prior must be callable")
        if not callable(self.mean):
            raise TypeError("GPModelSpec.mean must be callable")
        if not callable(self.kernel):
            raise TypeError("GPModelSpec.kernel must be callable")
        if self.parameter_names is not None:
            object.__setattr__(self, "parameter_names", tuple(self.parameter_names))
        if self.metadata is not None:
            object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class GPModelComparisonResult:
    """Results and evidence comparisons for any named collection of models."""

    results: dict
    log_evidence: dict
    log_evidence_error: dict
    model_priors: dict
    output_dir: object = None

    def log_bayes_factor(self, numerator, denominator):
        """Return ``log(Z(numerator) / Z(denominator))``."""
        try:
            return float(self.log_evidence[numerator] - self.log_evidence[denominator])
        except KeyError as exc:
            raise KeyError(f"unknown model: {exc.args[0]}") from exc

    def bayes_factor(self, numerator, denominator):
        return bayes_factor(
            self.log_evidence[numerator], self.log_evidence[denominator],
            log_input=True,
        )

    def evidence_table(self):
        return {
            name: {
                "logz": float(self.log_evidence[name]),
                "logzerr": float(self.log_evidence_error[name]),
            }
            for name in self.results
        }

    def model_probabilities(self, model_priors=None):
        priors = self.model_priors if model_priors is None else dict(model_priors)
        if set(priors) != set(self.results):
            raise ValueError("model_priors must contain exactly all model names")
        values = np.asarray([float(priors[name]) for name in self.results])
        if np.any(~np.isfinite(values)) or np.any(values < 0) or not np.sum(values) > 0:
            raise ValueError("model_priors must be non-negative finite values with positive sum")
        log_values = np.asarray([self.log_evidence[name] for name in self.results])
        scaled = np.exp(log_values - np.max(log_values)) * values
        scaled /= np.sum(scaled)
        return {name: float(value) for name, value in zip(self.results, scaled)}

    def __getitem__(self, name):
        return self.results[name]

    def save_summary(self, path):
        """Save comparison JSON and compact evidence arrays to a directory."""
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "models": list(self.results),
            "log_evidence": self.log_evidence,
            "log_evidence_error": self.log_evidence_error,
            "model_priors": self.model_priors,
            "model_probabilities": self.model_probabilities(),
            "log_bayes_factors": {
                numerator: {
                    denominator: self.log_bayes_factor(numerator, denominator)
                    for denominator in self.results if denominator != numerator
                }
                for numerator in self.results
            },
        }
        (output_dir / "gp_comparison.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        np.savez_compressed(
            output_dir / "gp_comparison.npz",
            model_names=np.asarray(list(self.results), dtype=str),
            log_evidence=np.asarray(list(self.log_evidence.values()), dtype=float),
            log_evidence_error=np.asarray(list(self.log_evidence_error.values()), dtype=float),
        )
        return output_dir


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


def _resolve_output_dir(output_dir, filenames, output_policy="prompt"):
    if output_dir is None:
        return None
    output_dir = Path(output_dir)
    policy = str(output_policy).lower()
    if policy not in {"prompt", "overwrite", "error"}:
        raise ValueError("output_policy must be 'prompt', 'overwrite', or 'error'")
    output_dir.mkdir(parents=True, exist_ok=True)
    conflicts = [output_dir / name for name in filenames if (output_dir / name).exists()]
    if not conflicts:
        return output_dir
    if policy == "overwrite":
        return output_dir
    if policy == "error":
        raise FileExistsError(
            "output files already exist: " + ", ".join(path.name for path in conflicts)
        )
    print("Output files already exist:")
    for path in conflicts:
        print(f"  {path}")
    print("1. Overwrite existing files")
    print("2. Use another output directory")
    while True:
        try:
            choice = input("Enter 1 or 2: ").strip()
        except EOFError as exc:
            raise RuntimeError(
                "output_policy='prompt' requires an interactive input; "
                "use 'overwrite' or 'error' for batch runs"
            ) from exc
        if choice == "1":
            return output_dir
        if choice == "2":
            while True:
                new_dir = input("Enter a new output directory: ").strip()
                if not new_dir:
                    print("The output directory cannot be empty.")
                    continue
                return _resolve_output_dir(new_dir, filenames, "prompt")
        print("Please enter 1 or 2.")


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


def gp_compare_models(
    time,
    counts,
    errors,
    models,
    *,
    backend="dense",
    nested_config=None,
    output_dir=None,
    output_policy="prompt",
    seed=None,
    model_priors=None,
    progress=True,
):
    """Fit and compare any named collection of GP models with nested sampling.

    ``models`` maps names to :class:`GPModelSpec` instances. For convenience,
    each value may also be a mapping with ``prior``, ``mean``/``mean_function``
    and ``kernel``/``kernel_function`` keys.
    """
    backend = _validate_backend(backend)
    if not hasattr(models, "items") or not models:
        raise TypeError("models must be a non-empty mapping")
    normalized = {}
    for name, spec in models.items():
        name = str(name)
        if (not name or Path(name).name != name
                or name in {".", ".."}
                or any(char in name for char in '<>:"/\\|?*')):
            raise ValueError("model names must be non-empty file-name-safe strings")
        if name in normalized:
            raise ValueError(f"duplicate model name after string conversion: {name!r}")
        if isinstance(spec, GPModelSpec):
            normalized[name] = spec
        elif hasattr(spec, "items"):
            values = dict(spec)
            normalized[name] = GPModelSpec(
                prior=values["prior"],
                mean=values.get("mean", values.get("mean_function")),
                kernel=values.get("kernel", values.get("kernel_function")),
                parameter_names=values.get("parameter_names"),
                metadata=values.get("metadata"),
            )
        else:
            raise TypeError(f"model {name!r} must be a GPModelSpec or mapping")
    output_dir = _resolve_output_dir(
        output_dir,
        tuple(f"{name}_nested.npz" for name in normalized)
        + ("gp_comparison.json", "gp_comparison.npz"),
        output_policy,
    )
    supplied_priors = ({name: 1.0 for name in normalized}
                       if model_priors is None else dict(model_priors))
    if set(supplied_priors) != set(normalized):
        raise ValueError("model_priors must contain exactly all model names")
    config = {} if nested_config is None else dict(nested_config)
    results = {}
    for index, (name, spec) in enumerate(normalized.items()):
        metadata = {} if spec.metadata is None else dict(spec.metadata)
        metadata.setdefault("model_name", name)
        results[name] = gp_fit(
            time, counts, errors, spec.prior, spec.mean, spec.kernel,
            sampler="nested", backend=backend, sampler_config=config,
            output_path=None if output_dir is None else output_dir / f"{name}_nested.npz",
            seed=None if seed is None else int(seed) + index,
            model_id=name, parameter_names=spec.parameter_names,
            metadata=metadata, progress=progress,
        )
    log_evidence = {name: float(result.log_evidence) for name, result in results.items()}
    log_evidence_error = {name: float(result.log_evidence_error) for name, result in results.items()}
    comparison = GPModelComparisonResult(
        results=results,
        log_evidence=log_evidence,
        log_evidence_error=log_evidence_error,
        model_priors=supplied_priors,
        output_dir=output_dir,
    )
    if output_dir is not None:
        comparison.save_summary(output_dir)
    return comparison
