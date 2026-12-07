"""End-to-end posterior-predictive LSP significance example.

Run from the BurstQPO repository root::

    python examples/lsp_significance_tutorial.py

This tutorial creates a small synthetic data set with an injected sinusoidal
signal and runs a short H0 MCMC fit for the FRED+red-noise (no-QPO) model.
Increase the chain settings for a real analysis; the short chain here is
intended to keep the example runnable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow running this file directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from burstqpo import MCMCResult, lsp
from burstqpo.kernels import red_noise_kernels
from burstqpo.bayesian.likelihood import gp_log_likelihood
from burstqpo.bayesian.prior import set_prior
from burstqpo.mcmc import run_mcmc
from burstqpo.models import add_mean_models, constant_background, fred
from burstqpo.significance import (
    LightCurveSimulationResult,
    calculate_significance,
)


def build_demo_posterior(output_path: Path) -> MCMCResult:
    """Fit a compact synthetic FRED+red-noise H0 posterior with MCMC."""
    rng = np.random.default_rng(20260903)
    time = np.linspace(-0.25, 0.55, 48)
    errors = np.full(time.size, 0.08)
    mean_function = add_mean_models(
        fred(parameter_indices=(0, 1, 2, 3, 4)),
        constant_background(parameter_index=5),
    )
    kernel_function = red_noise_kernels(parameter_indices=(6, 7))
    center = np.asarray([
        2.4, 0.04, 0.09, 0.20, 2.0, 0.35,
        np.log(0.035), np.log(3.5),
    ])
    covariance = kernel_function(time, center) + np.diag(errors ** 2)
    counts = rng.multivariate_normal(mean_function(time, center), covariance)
    injected_frequency = 8.0
    injected_amplitude = 0.18
    injected_phase = 0.4
    counts += injected_amplitude * np.sin(
        2.0 * np.pi * injected_frequency * time + injected_phase
    )
    parameter_names = (
        "amplitude", "t_max", "sigma_rise", "sigma_decay", "nu",
        "background", "log_a_red", "log_c_red",
    )
    prior = set_prior([
        ("uniform", 0.1, 8.0),
        ("uniform", -0.2, 0.2),
        ("uniform", 0.03, 0.4),
        ("uniform", 0.05, 0.8),
        ("uniform", 0.5, 4.0),
        ("uniform", 0.1, 3.0),
        ("uniform", np.log(1e-4), np.log(2.0)),
        ("uniform", np.log(0.1), np.log(20.0)),
    ])
    result = run_mcmc(
        time=time,
        counts=counts,
        errors=errors,
        prior=prior,
        mcmc_config={
            "initial": center,
            "start_scale": np.asarray([
                0.05, 0.005, 0.005, 0.008, 0.03, 0.03, 0.03, 0.03,
            ]),
            "parameter_names": parameter_names,
            "n_walkers": 24,
            "n_steps": 120,
            "burn_in": 40,
            "thin": 2,
        },
        likelihood_function=gp_log_likelihood,
        model_group={
            "mean_function": mean_function,
            "kernel_function": kernel_function,
        },
        output_path=output_path,
        seed=20260903,
        model_id="tutorial_fred_red_noise_h0",
        metadata={
            "purpose": "real MCMC H0 posterior for LSP tutorial",
            "injected_periodic_signal": {
                "frequency": injected_frequency,
                "amplitude": injected_amplitude,
                "phase": injected_phase,
            },
        },
    )
    return result


def run_tutorial(output_dir=None):
    output_dir = Path(output_dir or Path(__file__).resolve().parent / "significance_output")
    output_dir.mkdir(parents=True, exist_ok=True)
    posterior_path = output_dir / "fred_red_noise_h0_posterior.npz"
    simulated_path = output_dir / "fred_red_noise_h0_simulated_lc.npz"
    significance_path = output_dir / "fred_red_noise_h0_lsp_significance.npz"
    lsp_plot_path = output_dir / "fred_red_noise_h0_lsp_significance.png"

    posterior = build_demo_posterior(posterior_path)
    frequencies = np.arange(2.0, 25.0 + 0.05, 0.05)
    significance = calculate_significance(
        posterior,
        method=lsp,
        method_kwargs={
            "frequencies": frequencies,
            "mode": "auto",
        },
        n_simulations=10000,
        residual=True,
        random_state=42,
        progress=True,
        save_path=significance_path,
        simulation_save_path=simulated_path,

    )
    simulations = LightCurveSimulationResult.load_npz(simulated_path)
    peak_index = int(np.nanargmax(significance.observed_statistic))
    peak = significance.at(index=peak_index)
    observed_lsp = lsp(
        posterior.time,
        posterior.counts - significance.reference_mean,
        uncertainty=posterior.errors,
        frequencies=frequencies,
        mode="auto",
    )
    observed_lsp.plot_lomb_scargle(
        extra_curves=[
            {
                "values": significance.local_1sigma,
                "label": "local 1 sigma",
                "color": "tab:green",
                "linestyle": "--",
            },
            {
                "values": significance.local_2sigma,
                "label": "local 2 sigma",
                "color": "tab:orange",
                "linestyle": "--",
            },
            {
                "values": significance.local_3sigma,
                "label": "local 3 sigma",
                "color": "tab:red",
                "linestyle": "--",
            },
            {
                "values": significance.global_1sigma,
                "label": "global 1 sigma",
                "color": "tab:blue",
                "linestyle": ":",
            },
            {
                "values": significance.global_2sigma,
                "label": "global 2 sigma",
                "color": "tab:purple",
                "linestyle": ":",
            },
            {
                "values": significance.global_3sigma,
                "label": "global 3 sigma",
                "color": "black",
                "linestyle": ":",
            },
        ],
        save_path=lsp_plot_path,
        show_peaks=True,
        peak_kwargs={"top_n":1}

    )
    print("\nPosterior:", posterior_path)
    print("Significance simulation curves:", simulated_path)
    print("Significance result:", significance_path)
    print("LSP significance plot:", lsp_plot_path)
    print(f"Peak frequency: {peak.coordinate:.4f}")
    print(f"Observed LSP power: {peak.observed_statistic:.6g}")
    print(f"Local p-value / sigma: {peak.local_pvalue:.6g} / "
          f"{peak.local_significance_sigma:.3f}")
    print(f"Global p-value / sigma: {peak.global_pvalue:.6g} / "
          f"{peak.global_significance_sigma:.3f}")
    print("Local 1/2/3 sigma thresholds at peak:", peak.local_thresholds)
    print("Global 1/2/3 sigma thresholds:", peak.global_thresholds)
    return posterior, simulations, significance


if __name__ == "__main__":
    run_tutorial()
