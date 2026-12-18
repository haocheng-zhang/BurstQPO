"""Reusable QPO period-search algorithms for plain time-series arrays."""

from .algorithms.wwz import compute_wwz, find_wwz_peaks, project_wwz, wwz
from .algorithms.lomb_scargle import compute_lomb_scargle, compute_lsp, find_lomb_scargle_peaks, lomb_scargle, lsp
from .algorithms.jurkevich import compute_jurkevich, find_jurkevich_peaks, jurkevich
from .algorithms.dcf import compute_dcf, dcf, find_dcf_peaks
from .algorithms.z2n import (compute_z2n, estimate_z2n_trials, find_z2n_peaks,
                             global_pvalue_from_trials, z2n, z2n_global_threshold,
                             z2n_local_threshold, z2n_single_pvalue)
from .algorithms.hht import hht, phht
from .results import (JurkevichResult, JurkevichResults, LombScargleResult,
                      LombScargleResults, DCFResult, DCFResults, Z2nResult,
                      Z2nResults, WWZResult, WWZResults, HHTResult, HHTResults, MCMCResult,
                      MCMCResults, NestedResult, NestedResults)
from .mcmc import run_mcmc
from .significance import (LightCurveSimulationResult, PeakSignificance,
                           SignificanceResult, SignificanceResults,
                           calculate_significance,
                           simulate_light_curves)
from .bayesian.evidence import (bayes_factor, calculate_log_evidence,
                                run_nested, run_nested_sampling)
from .bayesian.inference import (
    GPModelComparisonResult, GPModelSpec, gp_compare_models, gp_fit,
)
from .bayesian.likelihood import gp_likelihood
from .kernels import (qpo_kernel, qpo_kernels, red_noise_kernel,
                       red_noise_kernels, sum_kernels)
from .models import (add_mean_models, background_function,
                     background_0_function, background_0_model,
                     background_1_function, background_1_model,
                     background_2_function, background_2_model,
                     background_3_function, background_3_model,
                     constant_background,
                     constant_background_model, ercod, ercod_model, fred,
                     fred_model, fred_function, gaussian, gaussian_model,
                     gaussian_function, linear_background,
                     linear_background_function, linear_background_model,
                     ercod_function, constant_background_function,
                     polynomial_background_function,
                     polynomial_background, polynomial_background_model)
from .visualization import (plot_dcf, plot_jurkevich, plot_lomb_scargle,
                            plot_wwz, plot_z2n, plot_mcmc_corner, plot_mcmc_fit,
                            plot_gp_fit, plot_gp_model_comparison,
                            plot_gp_decomposition, plot_hht)
from .references import REFERENCES, Reference, cite_for, cited_by, references_for

__all__ = [
    "WWZResult", "WWZResults", "wwz", "compute_wwz",
    "find_wwz_peaks", "plot_wwz", "project_wwz",
    "LombScargleResult", "LombScargleResults", "lomb_scargle", "lsp",
    "compute_lomb_scargle", "compute_lsp", "find_lomb_scargle_peaks", "plot_lomb_scargle",
    "JurkevichResult", "JurkevichResults", "jurkevich", "compute_jurkevich",
    "find_jurkevich_peaks", "plot_jurkevich",
    "DCFResult", "DCFResults", "dcf", "compute_dcf", "find_dcf_peaks", "plot_dcf",
    "Z2nResult", "Z2nResults", "z2n", "compute_z2n", "find_z2n_peaks", "plot_z2n",
    "z2n_single_pvalue", "global_pvalue_from_trials", "estimate_z2n_trials",
    "z2n_local_threshold", "z2n_global_threshold",
    "HHTResult", "HHTResults", "hht", "phht",
    "plot_hht",
    "MCMCResult", "MCMCResults", "run_mcmc",
    "plot_mcmc_corner", "plot_mcmc_fit", "plot_gp_fit",
    "plot_gp_model_comparison", "plot_gp_decomposition",
    "LightCurveSimulationResult", "PeakSignificance", "SignificanceResult",
    "SignificanceResults",
    "simulate_light_curves", "calculate_significance",
    "bayes_factor",
    "calculate_log_evidence", "run_nested", "run_nested_sampling",
    "gp_fit", "gp_compare_models", "gp_likelihood",
    "GPModelComparisonResult", "GPModelSpec",
    "qpo_kernels", "red_noise_kernels", "sum_kernels",
    "qpo_kernel", "red_noise_kernel",
    "NestedResult", "NestedResults",
    "fred_model", "ercod_model",
    "fred", "ercod",
    "fred_function", "ercod_function",
    "gaussian", "gaussian_model", "gaussian_function",
    "add_mean_models", "constant_background",
    "background_function", "background_0_function", "background_0_model",
    "background_1_function", "background_1_model", "background_2_function",
    "background_2_model", "background_3_function", "background_3_model",
    "constant_background_function",
    "constant_background_model", "linear_background",
    "linear_background_function",
    "linear_background_model", "polynomial_background",
    "polynomial_background_function",
    "polynomial_background_model",
    "Reference", "REFERENCES", "references_for", "cite_for", "cited_by",

]
