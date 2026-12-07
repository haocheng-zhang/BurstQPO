"""Stationary covariance kernels used by Gaussian-process models.

The public kernel namespace is intentionally independent from the GP inference
namespace so new kernels can be added without making their names look like
samplers or fitting routines.
"""

from .bayesian.gp import (
    gp_add_kernels as _gp_add_kernels,
    gp_qpo as _gp_qpo,
    gp_red_noise as _gp_red_noise,
)


def red_noise_kernels(parameter_indices, *, backend="dense"):
    """Return an exponentially damped red-noise covariance kernel."""
    return _gp_red_noise(parameter_indices, backend=backend)


def qpo_kernels(parameter_indices, *, backend="dense"):
    """Return an exponentially damped cosine QPO covariance kernel."""
    return _gp_qpo(parameter_indices, backend=backend)


def sum_kernels(*kernels, backend=None):
    """Return the sum of covariance kernels."""
    return _gp_add_kernels(*kernels, backend=backend)


# Singular forms are convenient in normal Python prose; the plural forms above
# are the documented public names requested for the extensible kernel module.
red_noise_kernel = red_noise_kernels
qpo_kernel = qpo_kernels

__all__ = [
    "red_noise_kernels", "qpo_kernels", "sum_kernels",
    "red_noise_kernel", "qpo_kernel",
]
