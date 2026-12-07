"""Gaussian-process likelihoods."""

import numpy as np
from ..references import cited_by

__all__ = ["gp_likelihood", "gp_log_likelihood"]


def _validate_inputs(time, counts, errors):
    time = np.asarray(time, dtype=float)
    counts = np.asarray(counts, dtype=float)
    errors = np.asarray(errors, dtype=float)
    if time.ndim != 1 or counts.ndim != 1 or errors.ndim != 1 or not (time.size == counts.size == errors.size):
        return None
    if not time.size or np.any(~np.isfinite(time)) or np.any(~np.isfinite(counts)) or np.any(~np.isfinite(errors)) or np.any(errors <= 0):
        return None
    return time, counts, errors


def _dense_gp_log_likelihood(theta, time, counts, errors, mean_function, kernel_function):
    try:
        mean = np.asarray(mean_function(time, theta), dtype=float)
        covariance = np.asarray(kernel_function(time, theta), dtype=float)
    except (ValueError, TypeError, FloatingPointError, OverflowError):
        return -np.inf
    if mean.shape != counts.shape or covariance.shape != (counts.size, counts.size) or np.any(~np.isfinite(mean)) or np.any(~np.isfinite(covariance)):
        return -np.inf
    covariance = 0.5 * (covariance + covariance.T)
    covariance = covariance.copy()
    covariance[np.diag_indices_from(covariance)] += errors ** 2
    try:
        cholesky = np.linalg.cholesky(covariance)
        whitened = np.linalg.solve(cholesky, counts - mean)
    except np.linalg.LinAlgError:
        return -np.inf
    log_determinant = 2.0 * np.sum(np.log(np.diag(cholesky)))
    return float(-0.5 * (np.dot(whitened, whitened) + log_determinant + counts.size * np.log(2.0 * np.pi)))


def _celerite_gp_log_likelihood(theta, time, counts, errors, mean_function, kernel_function):
    try:
        from celerite2 import GaussianProcess
        mean = np.asarray(mean_function(time, theta), dtype=float)
        kernel = kernel_function(time, theta)
        if not hasattr(kernel, "get_value"):
            return -np.inf
        gp = GaussianProcess(kernel)
        gp.compute(time, diag=errors ** 2)
        value = float(gp.log_likelihood(counts - mean))
    except (ImportError, ValueError, TypeError, FloatingPointError,
            OverflowError, np.linalg.LinAlgError):
        return -np.inf
    return value if np.isfinite(value) else -np.inf


@cited_by("foremanmackey2017", "hubner2022_apjs")
def gp_log_likelihood(
    theta,
    time,
    counts,
    errors,
    mean_function,
    kernel_function,
    *,
    backend="dense",
):
    """Return a GP log likelihood using the dense or celerite backend.

    The kernel factory must match ``backend``: dense factories return an
    ``(n, n)`` covariance matrix and celerite factories return a celerite2
    term. The default remains ``"dense"`` for backward compatibility.
    """
    validated = _validate_inputs(time, counts, errors)
    if validated is None:
        return -np.inf
    time, counts, errors = validated
    backend = str(backend).lower()
    if backend == "dense":
        return _dense_gp_log_likelihood(
            theta, time, counts, errors, mean_function, kernel_function
        )
    if backend == "celerite":
        return _celerite_gp_log_likelihood(
            theta, time, counts, errors, mean_function, kernel_function
        )
    raise ValueError("backend must be 'dense' or 'celerite'")


# ``gp_likelihood`` is the short public name.  Keep the old verbose name as
# an alias because it is already used by saved workflows and examples.
gp_likelihood = gp_log_likelihood
