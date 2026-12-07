import sys
import types

import numpy as np
import pytest
import matplotlib.pyplot as plt

from burstqpo import MCMCResult
from burstqpo.bayesian.gp import add_kernels, k_qpo, k_red_noise
from burstqpo.mcmc import run_mcmc
from burstqpo.models import add_mean_models, gaussian


def _result():
    return MCMCResult(
        np.arange(6.0).reshape(3, 2),
        np.array([-1.0, -0.5, -0.25]),
        np.array([0.4, 0.5, 0.6, 0.7]),
        np.array([1.2, 1.3]),
        "test-model",
        12,
        parameter_names=("alpha", "beta"),
        log_prior_values=np.array([-0.5, -0.4, -0.3]),
        log_likelihood_values=np.array([-0.5, -0.1, 0.05]),
        n_observations=10,
    )


def test_mcmc_result_exposes_posterior_and_diagnostics():
    result = _result()

    assert result.posterior.alpha == pytest.approx((2.0, -1.36538, 1.36538))
    np.testing.assert_array_equal(result.posterior_samples, result.samples)
    np.testing.assert_array_equal(result.posterior_samples, result.samples)
    np.testing.assert_array_equal(result.log_prob, result.log_probability)
    np.testing.assert_array_equal(result.acceptance, result.acceptance_fraction)
    np.testing.assert_array_equal(result.autocorr_time, result.autocorrelation_time)
    assert result.mean_acceptance_fraction == pytest.approx(0.55)
    assert result.ndim == 2
    assert result.n_samples == 3
    assert result.posterior_means == {"alpha": 2.0, "beta": 3.0}
    assert result.maximum_log_posterior == pytest.approx(-0.25)
    assert result.maximum_log_likelihood == pytest.approx(0.05)
    assert result.map.beta == pytest.approx(5.0)
    assert result.mle.beta == pytest.approx(5.0)
    np.testing.assert_array_equal(result.maximum_likelihood_sample, [4.0, 5.0])
    assert result.aic == pytest.approx(3.9)
    assert result.bic == pytest.approx(2 * np.log(10) - 0.1)
    assert list(result.posterior_1sigma) == ["alpha", "beta"]
    assert len(result.posterior_1sigma_values) == 2


def test_mcmc_result_round_trips_through_npz(tmp_path):
    result = _result()

    path = result.save_npz(tmp_path / "nested" / "chain")
    restored = MCMCResult.load_npz(path)

    assert path.name == "chain.npz"
    np.testing.assert_array_equal(restored.samples, result.samples)
    np.testing.assert_array_equal(restored.log_probability, result.log_probability)
    np.testing.assert_array_equal(restored.acceptance_fraction, result.acceptance_fraction)
    np.testing.assert_array_equal(restored.autocorrelation_time, result.autocorrelation_time)
    np.testing.assert_array_equal(
        restored.log_likelihood_values, result.log_likelihood_values
    )
    assert restored.n_observations == 10
    assert restored.model_id == result.model_id
    assert restored.seed == result.seed


def test_mcmc_result_loads_legacy_npz_without_observations(tmp_path):
    result = _result()
    path = tmp_path / "legacy.npz"
    np.savez_compressed(
        path,
        samples=result.samples,
        log_probability=result.log_probability,
        acceptance_fraction=result.acceptance_fraction,
        autocorrelation_time=result.autocorrelation_time,
    )

    restored = MCMCResult.load_npz(path)

    assert restored.time.size == 0
    assert restored.counts.size == 0
    assert restored.errors.size == 0


def test_mcmc_result_load_rejects_incomplete_npz(tmp_path):
    path = tmp_path / "invalid.npz"
    np.savez(path, samples=np.zeros((1, 1)))

    with pytest.raises(ValueError, match="missing MCMC fields"):
        MCMCResult.load_npz(path)


def test_mcmc_result_corner_plot_and_qpo_summary(tmp_path):
    samples = np.array([
        [0.0, np.log(2.0), np.log(4.0)],
        [np.log(2.0), np.log(1.0), np.log(8.0)],
        [np.log(4.0), np.log(0.5), np.log(16.0)],
    ])
    result = MCMCResult(
        samples=samples,
        log_probability=np.array([-3.0, -2.0, -1.0]),
        acceptance_fraction=np.array([0.4, 0.5]),
        autocorrelation_time=np.full(3, np.nan),
        parameter_names=("log_a_qpo", "log_c_qpo", "log_f_qpo"),
        model_metadata={
            "kernel_function": {
                "name": "qpo",
                "parameter_indices": [0, 1, 2],
            }
        },
    )

    qpo = result.qpo_posterior()
    np.testing.assert_allclose(qpo.frequency, [4.0, 8.0, 16.0])
    np.testing.assert_allclose(qpo.period, [0.25, 0.125, 0.0625])
    np.testing.assert_allclose(
        qpo.quality_factor, np.pi * qpo.frequency / qpo.decay_rate
    )
    assert set(vars(result.posterior)) >= {
        "amplitude", "decay_rate", "frequency", "period",
        "damping_time", "coherence_cycles", "quality_factor",
    }
    assert result.posterior.frequency[0] > 0.0
    assert result.map.frequency > 0.0

    figure, axes = result.plot_corner(
        parameters=("log_a_qpo", "log_f_qpo"),
        truths={"log_f_qpo": np.log(8.0)},
        save_path=tmp_path / "corner.png",
    )
    assert axes.shape == (2, 2)
    assert (tmp_path / "corner.png").exists()
    plt.close(figure)


def test_mcmc_plot_fit_rebuilds_model_and_components_from_metadata(tmp_path):
    samples = np.array([
        [2.0, 0.0, 0.4, 1.0, 0.8, 0.6],
        [2.2, 0.02, 0.42, 0.9, 0.82, 0.62],
        [1.8, -0.02, 0.38, 1.1, 0.78, 0.58],
    ])
    mean = add_mean_models(gaussian((0, 1, 2)), gaussian((3, 4, 5)))
    time = np.linspace(-1.0, 2.0, 20)
    errors = np.full(time.size, 0.1)
    counts = mean(time, samples[0]) + 0.03
    result = MCMCResult(
        samples=samples,
        log_probability=np.array([-2.0, -1.0, -3.0]),
        acceptance_fraction=np.array([0.4, 0.5]),
        autocorrelation_time=np.full(samples.shape[1], np.nan),
        parameter_names=("a1", "mu1", "sigma1", "a2", "mu2", "sigma2"),
        model_metadata={"mean_function": mean.metadata},
        time=time,
        counts=counts,
        errors=errors,
    )

    figure, (fit_axis, residual_axis) = result.plot_fit(
        display_offset=0.25,
        background=np.linspace(0.1, 0.2, time.size),
        background_error=np.full(time.size, 0.02),
        save_path=tmp_path / "fit.png",
        random_state=4,
    )

    assert (tmp_path / "fit.png").exists()
    assert {line.get_label() for line in fit_axis.lines} >= {
        "gaussian", "gaussian 2", "posterior median curve", "MAP curve",
        "background",
    }
    assert any(
        collection.get_label() == r"background $\pm 1\sigma$"
        for collection in fit_axis.collections
    )
    residual_line = next(
        line for line in residual_axis.lines
        if line.get_drawstyle() == "steps-mid"
    )
    assert residual_line.get_ydata().shape == time.shape
    assert np.all(np.isfinite(residual_line.get_ydata()))
    plt.close(figure)

    figure, (fit_axis, _) = result.plot_fit(
        background=np.linspace(0.1, 0.2, time.size),
        background_error=np.full(time.size, 0.02),
        show_background=False,
    )
    assert "background" not in {line.get_label() for line in fit_axis.lines}
    assert not any(
        collection.get_label() == r"background $\pm 1\sigma$"
        for collection in fit_axis.collections
    )
    plt.close(figure)


def test_mcmc_plot_fit_accepts_custom_model_and_optional_residual():
    time = np.linspace(0.0, 1.0, 8)
    samples = np.array([[1.0], [1.1], [0.9]])
    result = MCMCResult(
        samples=samples,
        log_probability=np.array([-1.0, -0.5, -2.0]),
        acceptance_fraction=np.array([0.5, 0.5]),
        autocorrelation_time=np.array([np.nan]),
        time=time,
        counts=np.ones_like(time),
        errors=np.full_like(time, 0.1),
    )
    figure, axis = result.plot_fit(
        lambda t, theta: np.full_like(t, theta[0]),
        components=None,
        show_residual=False,
    )
    fit_axis, residual_axis = axis
    assert fit_axis.get_xlabel() == "time"
    assert residual_axis is None
    plt.close(figure)


def test_mcmc_plot_fit_accepts_external_axes():
    time = np.linspace(0.0, 1.0, 8)
    result = MCMCResult(
        samples=np.array([[1.0], [1.1], [0.9]]),
        log_probability=np.array([-1.0, -0.5, -2.0]),
        acceptance_fraction=np.array([0.5, 0.5]),
        autocorrelation_time=np.array([np.nan]),
        time=time,
        counts=np.ones_like(time),
        errors=np.full_like(time, 0.1),
    )
    figure, (fit_axis, residual_axis) = plt.subplots(2, 1)
    returned_figure, returned_axes = result.plot_fit(
        lambda t, theta: np.full_like(t, theta[0]),
        components=None,
        ax=fit_axis,
        residual_ax=residual_axis,
    )
    assert returned_figure is figure
    assert returned_axes == (fit_axis, residual_axis)
    plt.close(figure)


def test_mcmc_plot_fit_requires_explicit_model_for_unsupported_metadata():
    result = MCMCResult(
        samples=np.ones((2, 1)),
        log_probability=np.zeros(2),
        acceptance_fraction=np.array([0.5, 0.5]),
        autocorrelation_time=np.array([np.nan]),
        time=np.array([0.0, 1.0]),
        counts=np.array([1.0, 1.0]),
        errors=np.array([0.1, 0.1]),
    )
    with pytest.raises(ValueError, match="mean_function is required"):
        result.plot_fit()


def test_mcmc_result_predicts_latent_qpo_component():
    result = MCMCResult(
        samples=np.tile(
            [1.0, 0.0, 0.0], (4, 1)
        ),
        log_probability=np.zeros(4),
        acceptance_fraction=np.array([0.5, 0.5]),
        autocorrelation_time=np.full(3, np.nan),
    )
    time = np.linspace(0.0, 1.0, 4)
    counts = np.zeros(4)
    errors = np.full(4, 0.1)
    red = k_red_noise((0, 1))
    qpo = k_qpo((0, 1, 2))
    total = add_kernels(red, qpo)
    prediction = result.gp_predict_qpo(
        time,
        counts,
        errors,
        lambda t, theta: np.zeros_like(t),
        total,
        qpo,
    )
    assert prediction.time.shape == time.shape
    assert prediction.mean.shape == time.shape
    assert prediction.std.shape == time.shape
    assert prediction.covariance.shape == (time.size, time.size)
    assert np.all(np.isfinite(prediction.mean))
    assert np.all(prediction.std >= 0.0)


def test_run_mcmc_returns_result_and_saves_it(monkeypatch, tmp_path):
    class AutocorrError(Exception):
        pass

    class FakeSampler:
        acceptance_fraction = np.array([0.25, 0.5, 0.75, 1.0])

        def __init__(self, n_walkers, ndim, log_probability, blobs_dtype=None):
            self.n_walkers = n_walkers
            self.ndim = ndim
            self.log_probability = log_probability
            self.blobs_dtype = blobs_dtype

        def run_mcmc(self, walkers, n_steps, progress=False):
            assert progress is True
            self.walkers = walkers
            self.n_steps = n_steps

        def get_chain(self, discard, thin, flat):
            assert (discard, thin, flat) == (1, 1, True)
            return np.arange(6.0).reshape(3, 2)

        def get_log_prob(self, discard, thin, flat):
            assert (discard, thin, flat) == (1, 1, True)
            return np.array([-1.0, -0.5, -0.25])

        def get_blobs(self, discard, thin, flat):
            assert (discard, thin, flat) == (1, 1, True)
            return np.array(
                [(0.0, -1.0), (0.0, -0.5), (0.0, -0.25)],
                dtype=[("log_prior", float), ("log_likelihood", float)],
            )

        def get_autocorr_time(self, tol):
            raise AutocorrError()

    fake_emcee = types.ModuleType("emcee")
    fake_emcee.EnsembleSampler = FakeSampler
    fake_emcee.autocorr = types.SimpleNamespace(AutocorrError=AutocorrError)
    monkeypatch.setitem(sys.modules, "emcee", fake_emcee)

    output = tmp_path / "run" / "result"
    result = run_mcmc(
        [0.0, 1.0], [1.0, 2.0], [0.1, 0.1],
        prior=lambda theta: True,
        mcmc_config={
            "initial": [0.0, 0.0], "start_scale": [0.1, 0.1],
            "n_walkers": 4, "n_steps": 4, "burn_in": 1,
        },
        likelihood_function=lambda theta, time, counts, errors: -1.0,
        output_path=output,
        seed=3,
    )

    assert isinstance(result, MCMCResult)
    assert output.with_suffix(".npz").exists()
    assert result.mean_acceptance_fraction == pytest.approx(0.625)
    np.testing.assert_array_equal(
        MCMCResult.load_npz(output.with_suffix(".npz")).posterior,
        result.posterior,
    )
