import numpy as np

from burstqpo.bayesian import (
    gp_fit,
    gp_predictive,
    gp_likelihood,
    set_prior,
)
from burstqpo.kernels import qpo_kernels, red_noise_kernels, sum_kernels
from burstqpo.results import NestedResult
from burstqpo.significance import simulate_light_curves


def test_dense_and_celerite_kernel_and_likelihood_match():
    time = np.linspace(0.0, 2.0, 12)
    theta = np.array([
        np.log(0.3), np.log(1.4), np.log(0.2), np.log(2.0), np.log(3.5),
    ])
    dense = sum_kernels(red_noise_kernels((0, 1)), qpo_kernels((2, 3, 4)))
    fast = sum_kernels(
        red_noise_kernels((0, 1), backend="celerite"),
        qpo_kernels((2, 3, 4), backend="celerite"),
    )
    lag = np.abs(time[:, None] - time[None, :])
    np.testing.assert_allclose(dense(time, theta), fast(time, theta).get_value(lag))
    values = np.sin(time)
    errors = np.full(time.size, 0.1)
    mean = lambda t, _: np.zeros_like(t)
    np.testing.assert_allclose(
        gp_likelihood(theta, time, values, errors, mean, dense),
        gp_likelihood(theta, time, values, errors, mean, fast, backend="celerite"),
        rtol=1e-12,
        atol=1e-12,
    )
    assert red_noise_kernels is not None and qpo_kernels is not None
    assert sum_kernels is not None


def test_gp_predictive_includes_background_and_has_progress_switch(capsys):
    time = np.linspace(0.0, 1.0, 8)
    theta = np.array([1.25, np.log(1e-10), np.log(1.0)])
    mean = lambda t, _: np.full_like(t, 1.25)
    kernel = red_noise_kernels((1, 2), backend="celerite")
    counts = mean(time, theta)
    errors = np.full(time.size, 0.05)
    predicted, covariance = gp_predictive(
        theta, time, counts, errors, mean, kernel, time,
    )
    np.testing.assert_allclose(predicted, 1.25, atol=1e-8)
    assert covariance.shape == (time.size, time.size)
    observed_mean, observed_covariance = gp_predictive(
        theta, time, counts, errors, mean, kernel, time,
        prediction_errors=np.full(time.size, 0.2),
    )
    np.testing.assert_allclose(observed_mean, predicted)
    np.testing.assert_allclose(
        np.diag(observed_covariance - covariance), 0.2**2,
    )
    assert capsys.readouterr().out == ""


def test_fit_gp_nested_result_supports_qpo_and_simulation(tmp_path):
    time = np.linspace(0.0, 1.5, 16)
    errors = np.full(time.size, 0.1)
    values = np.random.default_rng(4).normal(0.0, 0.2, time.size)
    mean = lambda t, _: np.zeros_like(t)
    red = red_noise_kernels((0, 1), backend="celerite")
    qpo = qpo_kernels((2, 3, 4), backend="celerite")
    kernel = sum_kernels(red, qpo)
    prior = set_prior([
        ("log_uniform", 1e-3, 1.0),
        ("log_uniform", 0.1, 8.0),
        ("log_uniform", 1e-3, 1.0),
        ("log_uniform", 0.1, 8.0),
        ("uniform", np.log(1.0), np.log(8.0)),
    ])
    result = gp_fit(
        time, values, errors, prior, mean, kernel,
        backend="celerite", sampler="nested",
        sampler_config={"nlive": 16, "dlogz": 1.0},
        parameter_names=("log_a_red", "log_c_red", "log_a_qpo", "log_c_qpo", "log_f_qpo"),
        output_path=tmp_path / "nested.npz", seed=5,
    )
    assert isinstance(result, NestedResult)
    assert result.posterior_samples.ndim == 2
    assert np.isclose(np.sum(result.posterior_weights), 1.0)
    assert result.posterior.frequency[0] > 0.0
    assert result.map.frequency > 0.0
    assert result.mle.frequency > 0.0
    assert result.posterior.frequency[0] > 0.0
    restored = NestedResult.load_npz(tmp_path / "nested.npz")
    np.testing.assert_allclose(restored.raw_log_prior, result.raw_log_prior)
    assert restored.map.frequency > 0.0
    prediction = result.gp_predict_qpo(
        time, values, errors, mean, kernel, qpo, max_samples=8, random_state=2,
    )
    assert prediction.mean.shape == time.shape
    full_prediction = result.gp_predict(
        time, values, errors, mean, kernel,
        max_samples=4, random_state=8, progress=False,
    )
    assert full_prediction.mean.shape == time.shape
    assert np.all(np.isfinite(full_prediction.mean))
    simulated = simulate_light_curves(
        result, 3, mean_function=mean, kernel_function=kernel,
        random_state=3,
    )
    assert simulated.values.shape == (3, time.size)
    restored = NestedResult.load_npz(tmp_path / "nested.npz")
    assert restored.n_samples == result.n_samples
