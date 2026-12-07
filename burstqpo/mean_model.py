"""Backward-compatible mean-model factories."""

from .models import (
    add_mean_models, background_function, background_0_function, background_0_model,
    background_1_function, background_1_model, background_2_function, background_2_model,
    background_3_function, background_3_model, constant_background, constant_background_function,
    constant_background_model, ercod,
    ercod_model, ercod_function, fred, fred_model, fred_function,
    gaussian, gaussian_model, gaussian_function, linear_background,
    linear_background_function, linear_background_model, polynomial_background,
    polynomial_background_function, polynomial_background_model,
)

__all__ = [
    "add_mean_models", "constant_background",
    "background_function", "background_0_function", "background_0_model",
    "background_1_function", "background_1_model", "background_2_function", "background_2_model",
    "background_3_function", "background_3_model",
    "constant_background_model", "ercod", "ercod_model", "fred",
    "fred_model", "linear_background", "linear_background_model",
    "fred_function", "ercod_function", "gaussian", "gaussian_model",
    "gaussian_function", "constant_background_function",
    "linear_background_function", "polynomial_background_function",
    "polynomial_background", "polynomial_background_model",
]
