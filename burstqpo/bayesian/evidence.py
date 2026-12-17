"""Nested sampling and evidence helpers."""

from __future__ import annotations

import numpy as np

from ..references import cited_by
from ..results import NestedResult

__all__ = [
    "bayes_factor", "run_nested", "run_nested_sampling",
    "calculate_log_evidence", "NestedResult", "NestedResults",
]

NestedResults = NestedResult


@cited_by("vaughan2010")
def bayes_factor(z_h1, z_h0, *, log_input=False):
    """Return ``BF10 = Z(H1) / Z(H0)``."""
    try:
        first = float(z_h1)
        second = float(z_h0)
    except (TypeError, ValueError) as exc:
        raise TypeError("z_h1 and z_h0 must be scalar finite numbers") from exc
    if not np.isfinite(first) or not np.isfinite(second):
        raise ValueError("z_h1 and z_h0 must be finite")
    if log_input:
        difference = first - second
        if difference >= np.log(np.finfo(float).max):
            return float("inf")
        return float(np.exp(difference))
    if first < 0.0 or second <= 0.0:
        raise ValueError("ordinary evidences must satisfy z_h1 >= 0 and z_h0 > 0")
    return float(first / second)


def _callable_metadata(function):
    metadata = getattr(function, "metadata", None)
    if metadata is not None:
        return dict(metadata)
    return {
        "name": getattr(function, "__name__", type(function).__name__),
        "module": getattr(function, "__module__", ""),
    }


def _nested_config(config, progress=True):
    config = {} if config is None else dict(config)
    nlive = int(config.pop("nlive", 500))
    dlogz = float(config.pop("dlogz", 0.1))
    bound = config.pop("bound", "multi")
    sample = config.pop("sample", "rwalk")
    config.pop("print_progress", None)  # legacy setting; use progress instead
    print_progress = bool(progress)
    if config:
        raise TypeError("unknown nested_config keys: " + ", ".join(sorted(config)))
    if nlive <= 0 or dlogz <= 0:
        raise ValueError("nested_config nlive and dlogz must be positive")
    return nlive, dlogz, bound, sample, print_progress


def _nested_progress(nlive):
    """Build a compact dynesty callback with an immediate first update."""
    last_ncall = [None]

    def update(results, iteration, ncall, **kwargs):
        remaining = float(np.asarray(getattr(results, "delta_logz", np.inf)))
        if (last_ncall[0] is not None
                and ncall - last_ncall[0] < max(10, nlive)
                and remaining > 0.0):
            return
        last_ncall[0] = ncall
        logz = float(np.asarray(results.logz).reshape(-1)[-1])
        print(
            f"\r[nested] iter={iteration + 1} calls={ncall} "
            f"logZ={logz:.3f} remaining={remaining:.3g}",
            end="", flush=True,
        )

    return update


@cited_by("skilling2006", "speagle2020")
def run_nested(
    time,
    counts,
    errors,
    prior,
    nested_config,
    likelihood_function,
    model_group=None,
    output_path=None,
    seed=None,
    model_id=None,
    parameter_names=None,
    ndim=None,
    metadata=None,
    progress=True,
):
    """Run dynesty and return evidence plus posterior samples.

    ``prior`` must be the callable returned by :func:`set_prior` or another
    callable with a ``prior_transform(unit_cube)`` attribute. The returned
    :class:`NestedResult` stores both raw nested weighted samples and an
    equal-weight posterior sample array.
    """
    try:
        import dynesty
        try:
            from dynesty import utils as dynesty_utils
        except ImportError:
            dynesty_utils = None
    except ImportError as exc:
        raise ImportError(
            "run_nested requires the 'dynesty' dependency; "
            "install it with `pip install dynesty`"
        ) from exc
    if not callable(prior):
        raise TypeError("prior must be callable")
    prior_transform = getattr(prior, "prior_transform", None)
    if not callable(prior_transform):
        raise TypeError(
            "nested requires a prior with an exact prior_transform. "
            "Define prior_transform when using a custom prior."
        )
    if not callable(likelihood_function):
        raise TypeError("likelihood_function must be callable")
    model_group = {} if model_group is None else dict(model_group)
    time = np.asarray(time, dtype=float)
    counts = np.asarray(counts, dtype=float)
    errors = np.asarray(errors, dtype=float)
    if (time.ndim != 1 or counts.ndim != 1 or errors.ndim != 1
            or not (time.size == counts.size == errors.size)
            or not time.size):
        raise ValueError("time, counts and errors must be non-empty 1D arrays of equal length")
    if (np.any(~np.isfinite(time)) or np.any(~np.isfinite(counts))
            or np.any(~np.isfinite(errors)) or np.any(errors <= 0)):
        raise ValueError("data arrays must be finite and errors must be positive")
    nlive, dlogz, bound, sample, print_progress = _nested_config(
        nested_config, progress=progress,
    )
    prior_ndim = getattr(prior, "ndim", None)
    if ndim is None:
        ndim = prior_ndim
    elif prior_ndim is not None and int(ndim) != int(prior_ndim):
        raise ValueError("ndim does not match prior.ndim")
    if ndim is None:
        raise TypeError("ndim is required for a custom prior")
    ndim = int(ndim)
    if ndim <= 0:
        raise ValueError("ndim must be positive")
    probe = np.asarray(prior_transform(np.full(ndim, 0.5)), dtype=float)
    if probe.ndim != 1 or probe.size != ndim or np.any(~np.isfinite(probe)):
        raise ValueError("prior_transform must return a finite vector of length ndim")
    if parameter_names is None:
        parameter_names = tuple(f"theta_{index}" for index in range(ndim))
    else:
        parameter_names = tuple(str(name) for name in parameter_names)
        if len(parameter_names) != ndim or len(set(parameter_names)) != ndim:
            raise ValueError("parameter_names must be unique and match prior dimension")

    def loglike(theta):
        try:
            value = likelihood_function(
                np.asarray(theta, dtype=float), time, counts, errors,
                **model_group,
            )
            value = float(value)
        except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError):
            return -np.inf
        return value if np.isfinite(value) else -np.inf

    sampler_kwargs = {"nlive": nlive, "bound": bound, "sample": sample}
    if seed is not None:
        sampler_kwargs["rstate"] = np.random.default_rng(seed)
    if print_progress:
        print(f"[nested] initializing: nlive={nlive}, dlogz={dlogz:g}", flush=True)
    sampler = dynesty.NestedSampler(loglike, prior_transform, ndim, **sampler_kwargs)
    if print_progress:
        print("[nested] sampling started", flush=True)
    sampler.run_nested(
        dlogz=dlogz,
        print_progress=print_progress,
        print_func=_nested_progress(nlive) if print_progress else None,
    )
    if print_progress:
        print()
    nested = sampler.results

    raw_samples = np.asarray(getattr(nested, "samples", np.empty((0, ndim))), dtype=float)
    raw_log_likelihood = np.asarray(getattr(nested, "logl", np.empty(0)), dtype=float)
    raw_log_prior_values = []
    for theta in raw_samples:
        try:
            value = float(prior(theta))
        except (TypeError, ValueError, FloatingPointError):
            value = -np.inf
        raw_log_prior_values.append(value if np.isfinite(value) else -np.inf)
    raw_log_prior = np.asarray(raw_log_prior_values, dtype=float)
    raw_log_weight = np.asarray(getattr(nested, "logwt", np.empty(0)), dtype=float)
    logz_history = np.asarray(getattr(nested, "logz", np.asarray([np.nan])), dtype=float)
    logzerr_history = np.asarray(getattr(nested, "logzerr", np.asarray([np.nan])), dtype=float)
    logz = float(logz_history[-1])
    logzerr = float(logzerr_history[-1])
    if raw_samples.size and raw_log_weight.size:
        log_weights = raw_log_weight - logz
        log_weights -= np.max(log_weights)
        posterior_weights = np.exp(log_weights)
        posterior_weights /= np.sum(posterior_weights)
        if dynesty_utils is None:
            raise ImportError("dynesty.utils.resample_equal is required for posterior samples")
        posterior_samples = np.asarray(
            dynesty_utils.resample_equal(
                raw_samples, posterior_weights,
                rstate=np.random.default_rng(None if seed is None else int(seed) + 1),
            ),
            dtype=float,
        )
    else:
        posterior_weights = np.asarray([], dtype=float)
        posterior_samples = np.empty((0, ndim), dtype=float)
    metadata = {} if metadata is None else dict(metadata)
    result = NestedResult(
        raw_samples=raw_samples,
        raw_log_likelihood=raw_log_likelihood,
        raw_log_weight=raw_log_weight,
        posterior_samples=posterior_samples,
        posterior_weights=posterior_weights,
        log_evidence=logz,
        log_evidence_error=logzerr,
        log_evidence_history=logz_history,
        log_evidence_error_history=logzerr_history,
        nlive=np.asarray(getattr(nested, "nlive", np.empty(0)), dtype=int),
        model_id="" if model_id is None else str(model_id),
        seed=None if seed is None else int(seed),
        parameter_names=parameter_names,
        sampler_config={"nlive": nlive, "dlogz": dlogz, "bound": bound,
                        "sample": sample, "print_progress": print_progress},
        prior_metadata=_callable_metadata(prior),
        model_metadata={
            name: _callable_metadata(component)
            for name, component in model_group.items() if callable(component)
        },
        likelihood_name=getattr(likelihood_function, "__name__", type(likelihood_function).__name__),
        extra_metadata=metadata,
        n_observations=int(time.size),
        time=time.copy(), counts=counts.copy(), errors=errors.copy(),
        sampler_result=nested,
        raw_log_prior=raw_log_prior,
    )
    if output_path is not None:
        result.save_npz(output_path)
    return result


def calculate_log_evidence(
    time,
    counts,
    errors,
    likelihood_function,
    model_group,
    prior_transform=None,
    ndim=None,
    *,
    nlive=500,
    dlogz=0.1,
    seed=None,
    bound="multi",
    sample="rwalk",
    print_progress=True,
):
    """Compatibility wrapper returning ``(logZ, logZerr, dynesty_result)``.

    New code should use :func:`run_nested` to retain posterior samples and
    metadata in a :class:`NestedResult`.
    """
    if prior_transform is None or not callable(prior_transform):
        raise TypeError("prior_transform must be supplied and callable")

    class PriorAdapter:
        def __call__(self, theta):
            return 0.0

        @staticmethod
        def prior_transform(unit_cube):
            return prior_transform(unit_cube)

    prior_adapter = PriorAdapter()
    prior_adapter.ndim = None if ndim is None else int(ndim)

    result = run_nested(
        time, counts, errors, prior_adapter,
        {"nlive": nlive, "dlogz": dlogz, "bound": bound,
         "sample": sample, "print_progress": print_progress},
        likelihood_function, model_group=model_group, seed=seed,
        progress=print_progress,
        parameter_names=None if ndim is None else tuple(f"theta_{i}" for i in range(int(ndim))),
        ndim=ndim,
    )
    # Preserve the historical third return value (dynesty's raw result).
    # New code should call run_nested and keep the richer NestedResult.
    return result.log_evidence, result.log_evidence_error, result.sampler_result


# Historical API: this name returned the legacy three-value tuple.
run_nested_sampling = calculate_log_evidence
