"""Stationary covariance kernels for Gaussian-process inference."""

import numpy as np
from ..references import cited_by

__all__ = [
    "gp_red_noise", "gp_qpo", "gp_add_kernels", "gp_qpo_conditional",
    "gp_predictive",
    # 兼容旧名称
    "k_red_noise", "k_qpo", "add_kernels", "qpo_conditional",
]


def _validate_backend(backend):
    backend = str(backend).lower()
    if backend not in {"dense", "celerite"}:
        raise ValueError("backend must be 'dense' or 'celerite'")
    return backend


def _celerite_terms():
    try:
        from celerite2 import terms
    except ImportError as exc:
        raise ImportError(
            "the celerite backend requires 'celerite2'; "
            "install it with `pip install celerite2`"
        ) from exc
    return terms


def _indices(parameter_indices, expected, kernel_name):
    indices = tuple(int(index) for index in parameter_indices)
    if len(indices) != expected:
        raise ValueError(
            f"{kernel_name} requires exactly {expected} parameter indices"
        )
    if len(set(indices)) != len(indices) or any(index < 0 for index in indices):
        raise ValueError("parameter_indices must contain unique non-negative indices")
    return indices


def _inputs(time, theta, indices):
    time = np.asarray(time, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if time.ndim != 1:
        raise ValueError("time must be one-dimensional")
    if theta.ndim != 1:
        raise ValueError("theta must be one-dimensional")
    if indices and max(indices) >= theta.size:
        raise ValueError("parameter_indices refer outside theta")
    if np.any(~np.isfinite(time)) or np.any(~np.isfinite(theta)):
        raise ValueError("time and theta must contain only finite values")
    return time, theta


@cited_by("vaughan2005", "foremanmackey2017")
def gp_red_noise(parameter_indices, *, backend="dense"):
    """Create an exponential red-noise kernel.

    ``backend="dense"`` returns an ``(time, theta) -> covariance`` callable.
    ``backend="celerite"`` returns an ``(time, theta) -> celerite2 term``
    callable using the same log-amplitude/log-rate parameterization.
    """
    backend = _validate_backend(backend)
    indices = _indices(parameter_indices, 2, "k_red_noise")
    log_a_index, log_c_index = indices

    def kernel(time, theta):
        if backend == "celerite":
            theta = np.asarray(theta, dtype=float)
            if theta.ndim != 1 or max(indices) >= theta.size or np.any(~np.isfinite(theta)):
                raise ValueError("theta must contain finite values for celerite")
            terms = _celerite_terms()
            return terms.RealTerm(
                a=float(np.exp(theta[log_a_index])),
                c=float(np.exp(theta[log_c_index])),
            )
        time, theta = _inputs(time, theta, indices)
        amplitude = np.exp(theta[log_a_index])
        decay_rate = np.exp(theta[log_c_index])
        lag = np.abs(time[:, None] - time[None, :])
        return amplitude * np.exp(-decay_rate * lag)

    # The callable itself uses the public kernel vocabulary; the historical
    # factory name remains only in this low-level module.
    kernel.__name__ = "red_noise_kernel"
    kernel.metadata = {
        "type": "kernel",
        "name": "red_noise",
        "backend": backend,
        "parameter_indices": list(indices),
        "parameterization": ["log_amplitude", "log_decay_rate"],
    }
    return kernel


@cited_by("hubner2022_apjs", "foremanmackey2017")
def gp_qpo(parameter_indices, *, backend="dense"):
    """Create an exponentially damped cosine QPO covariance kernel.

    ``backend="dense"`` returns a covariance-matrix callable and
    ``backend="celerite"`` returns a celerite2 ``ComplexTerm`` factory.
    Both use ``(log_amplitude, log_decay_rate, log_frequency)``.
    """
    backend = _validate_backend(backend)
    indices = _indices(parameter_indices, 3, "k_qpo")
    log_a_index, log_c_index, log_f_index = indices

    def kernel(time, theta):
        if backend == "celerite":
            theta = np.asarray(theta, dtype=float)
            if theta.ndim != 1 or max(indices) >= theta.size or np.any(~np.isfinite(theta)):
                raise ValueError("theta must contain finite values for celerite")
            terms = _celerite_terms()
            return terms.ComplexTerm(
                a=float(np.exp(theta[log_a_index])),
                b=0.0,
                c=float(np.exp(theta[log_c_index])),
                d=float(2.0 * np.pi * np.exp(theta[log_f_index])),
            )
        time, theta = _inputs(time, theta, indices)
        amplitude = np.exp(theta[log_a_index])
        decay_rate = np.exp(theta[log_c_index])
        frequency = np.exp(theta[log_f_index])
        lag = np.abs(time[:, None] - time[None, :])
        return (
            amplitude
            * np.exp(-decay_rate * lag)
            * np.cos(2.0 * np.pi * frequency * lag)
        )

    kernel.__name__ = "qpo_kernel"
    kernel.metadata = {
        "type": "kernel",
        "name": "qpo",
        "backend": backend,
        "parameter_indices": list(indices),
        "parameterization": [
            "log_amplitude",
            "log_decay_rate",
            "log_frequency",
        ],
    }
    return kernel


@cited_by("foremanmackey2017")
def gp_add_kernels(*kernels, backend=None):
    """Return the sum of dense covariance or celerite kernel callables."""
    if not kernels:
        raise ValueError("at least one kernel is required")
    if not all(callable(kernel) for kernel in kernels):
        raise TypeError("every kernel must be callable")

    inferred = [getattr(kernel, "metadata", {}).get("backend") for kernel in kernels]
    if backend is None:
        backend = inferred[0] or "dense"
    backend = _validate_backend(backend)
    if any(value not in {None, backend} for value in inferred):
        raise ValueError("all kernels passed to add_kernels must use one backend")

    def combined_kernel(time, theta):
        if backend == "celerite":
            output = kernels[0](time, theta)
            for kernel in kernels[1:]:
                output = output + kernel(time, theta)
            return output
        terms = [np.asarray(kernel(time, theta), dtype=float) for kernel in kernels]
        expected_shape = terms[0].shape
        if any(term.shape != expected_shape for term in terms[1:]):
            raise ValueError("all kernels must return covariance matrices of one shape")
        return np.sum(terms, axis=0)

    combined_kernel.__name__ = "sum_kernel"
    combined_kernel.metadata = {
        "type": "kernel",
        "name": "sum",
        "backend": backend,
        "terms": [
            getattr(kernel, "metadata", {"name": getattr(kernel, "__name__", type(kernel).__name__)})
            for kernel in kernels
        ],
    }
    return combined_kernel


def _kernel_covariance(time, theta, kernel_function):
    """Evaluate either a dense kernel or a celerite term as a matrix."""
    value = kernel_function(time, theta)
    if hasattr(value, "get_value"):
        lag = np.abs(np.asarray(time)[:, None] - np.asarray(time)[None, :])
        value = value.get_value(lag)
    value = np.asarray(value, dtype=float)
    expected = (len(time), len(time))
    if value.shape != expected or np.any(~np.isfinite(value)):
        raise ValueError("kernel must return a finite square covariance matrix")
    return 0.5 * (value + value.T)


@cited_by("hubner2022_apjs", "foremanmackey2017")
def gp_qpo_conditional(
    theta,
    training_time,
    counts,
    errors,
    mean_function,
    kernel_function,
    qpo_kernel,
    prediction_time=None,
):
    """Condition the latent QPO GP component on observed data.

    The model is ``y = mean + red_noise + qpo + measurement_noise``. This
    returns the conditional mean and covariance of ``qpo`` at
    ``prediction_time``. The QPO kernel must be supplied separately from the
    total kernel because the latent component is not identifiable from the
    total covariance alone.
    """
    training_time = np.asarray(training_time, dtype=float)
    counts = np.asarray(counts, dtype=float)
    errors = np.asarray(errors, dtype=float)
    if prediction_time is None:
        prediction_time = training_time
    prediction_time = np.asarray(prediction_time, dtype=float)
    if (training_time.ndim != 1 or counts.ndim != 1 or errors.ndim != 1
            or prediction_time.ndim != 1
            or not (training_time.size == counts.size == errors.size)):
        raise ValueError("training data and prediction_time must be 1D arrays")
    if not training_time.size or np.any(~np.isfinite(training_time)):
        raise ValueError("training_time must contain finite values")
    if (np.any(~np.isfinite(counts)) or np.any(~np.isfinite(errors))
            or np.any(errors <= 0) or np.any(~np.isfinite(prediction_time))):
        raise ValueError("data arrays must contain finite values and positive errors")

    mean = np.asarray(mean_function(training_time, theta), dtype=float)
    total_covariance = _kernel_covariance(training_time, theta, kernel_function)
    joint_time = np.concatenate([prediction_time, training_time])
    qpo_joint = _kernel_covariance(joint_time, theta, qpo_kernel)
    n_prediction = prediction_time.size
    qpo_cross = qpo_joint[:n_prediction, n_prediction:]
    qpo_prediction = qpo_joint[:n_prediction, :n_prediction]
    total_covariance = total_covariance.copy()
    total_covariance[np.diag_indices_from(total_covariance)] += errors ** 2
    try:
        chol = np.linalg.cholesky(total_covariance)
        residual = counts - mean
        solved_residual = np.linalg.solve(chol.T, np.linalg.solve(chol, residual))
        solved_cross = np.linalg.solve(chol.T, np.linalg.solve(chol, qpo_cross.T))
    except np.linalg.LinAlgError as exc:
        raise ValueError("total GP covariance is not positive definite") from exc
    conditional_mean = qpo_cross @ solved_residual
    conditional_covariance = qpo_prediction - qpo_cross @ solved_cross
    conditional_covariance = 0.5 * (
        conditional_covariance + conditional_covariance.T
    )
    return conditional_mean, conditional_covariance


@cited_by("hubner2022_apjs", "foremanmackey2017")
def gp_predictive(
    theta,
    training_time,
    counts,
    errors,
    mean_function,
    kernel_function,
    prediction_time=None,
    *,
    prediction_errors=None,
):
    """Condition the complete latent GP (mean plus kernel process) on data.

    Unlike :func:`gp_qpo_conditional`, this returns the complete latent light
    curve, so its mean can be compared directly with the observed flux.  The
    prediction errors can be supplied to include measurement noise in the
    returned predictive covariance.
    """
    training_time = np.asarray(training_time, dtype=float)
    counts = np.asarray(counts, dtype=float)
    errors = np.asarray(errors, dtype=float)
    if prediction_time is None:
        prediction_time = training_time
    prediction_time = np.asarray(prediction_time, dtype=float)
    if (training_time.ndim != 1 or counts.ndim != 1 or errors.ndim != 1
            or prediction_time.ndim != 1
            or not (training_time.size == counts.size == errors.size)
            or not training_time.size):
        raise ValueError("training data and prediction_time must be 1D arrays")
    if (np.any(~np.isfinite(training_time))
            or np.any(~np.isfinite(prediction_time))
            or np.any(~np.isfinite(counts))
            or np.any(~np.isfinite(errors)) or np.any(errors <= 0)):
        raise ValueError("data arrays must be finite and errors must be positive")

    mean_training = np.asarray(mean_function(training_time, theta), dtype=float)
    mean_prediction = np.asarray(mean_function(prediction_time, theta), dtype=float)
    if mean_training.shape != training_time.shape or mean_prediction.shape != prediction_time.shape:
        raise ValueError("mean_function must return one value per time")
    total_time = np.concatenate([prediction_time, training_time])
    joint_covariance = _kernel_covariance(total_time, theta, kernel_function)
    n_prediction = prediction_time.size
    kernel_prediction = joint_covariance[:n_prediction, :n_prediction]
    kernel_cross = joint_covariance[:n_prediction, n_prediction:]
    training_covariance = joint_covariance[n_prediction:, n_prediction:].copy()
    training_covariance[np.diag_indices_from(training_covariance)] += errors ** 2
    try:
        chol = np.linalg.cholesky(training_covariance)
        residual = counts - mean_training
        solved_residual = np.linalg.solve(chol.T, np.linalg.solve(chol, residual))
        solved_cross = np.linalg.solve(chol.T, np.linalg.solve(chol, kernel_cross.T))
    except np.linalg.LinAlgError as exc:
        raise ValueError("total GP covariance is not positive definite") from exc
    conditional_mean = mean_prediction + kernel_cross @ solved_residual
    conditional_covariance = kernel_prediction - kernel_cross @ solved_cross
    if prediction_errors is not None:
        prediction_errors = np.asarray(prediction_errors, dtype=float)
        if (prediction_errors.shape != prediction_time.shape
                or np.any(~np.isfinite(prediction_errors))
                or np.any(prediction_errors < 0.0)):
            raise ValueError("prediction_errors must be finite, non-negative, and match prediction_time")
        conditional_covariance = conditional_covariance.copy()
        conditional_covariance[np.diag_indices_from(conditional_covariance)] += prediction_errors ** 2
    conditional_covariance = 0.5 * (conditional_covariance + conditional_covariance.T)
    return conditional_mean, conditional_covariance


# Historical aliases remain available for existing analysis scripts.
k_red_noise = gp_red_noise
k_qpo = gp_qpo
add_kernels = gp_add_kernels
qpo_conditional = gp_qpo_conditional
