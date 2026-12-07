import numpy as np
import pytest

from burstqpo import (add_mean_models, constant_background,
                      constant_background_model, ercod, ercod_model, fred, fred_model,
                      linear_background, linear_background_model,
                      polynomial_background, polynomial_background_model)


def test_fred_model_uses_separate_rise_and_decay_scales():
    time = np.array([-1.0, 0.0, 1.0, 2.0])
    theta = (10.0, 0.0, 1.0, 2.0, 2.0)

    result = fred_model(time, theta)
    expected = np.array([
        10.0 * np.exp(-1.0),
        10.0,
        10.0 * np.exp(-0.25),
        10.0 * np.exp(-1.0),
    ])

    np.testing.assert_allclose(result, expected)


def test_ercod_model_is_continuous_at_peak_and_zeroes_pulse_after_cutoff():
    time = np.array([0.0, 1.0, 2.0, 3.0])
    theta = (10.0, 1.0, 0.5, 1.0, 2.0, 2.0)

    result = ercod_model(time, theta)

    assert result[1] == 10.0
    assert result[2] == 0.0
    assert result[3] == 0.0
    np.testing.assert_allclose(
        ercod_model([1.0 - 1e-8], theta),
        ercod_model([1.0 + 1e-8], theta),
        rtol=1e-6,
        atol=1e-6,
    )


def test_add_mean_models_sums_ercod_and_constant_background():
    time = np.array([0.0, 1.0, 2.0, 3.0])
    theta = np.array([10.0, 1.0, 0.5, 1.0, 2.0, 2.0, 3.0])
    pulse = ercod(parameter_indices=(0, 1, 2, 3, 4, 5))
    background = constant_background(parameter_index=6)
    combined = add_mean_models(pulse, background)

    np.testing.assert_allclose(
        combined(time, theta),
        ercod_model(time, theta[:6]) + 3.0,
    )
    assert [term["name"] for term in combined.metadata["terms"]] == [
        "ercod", "constant_background"
    ]


def test_constant_linear_and_polynomial_background_models():
    time = np.array([9.0, 10.0, 11.0])

    np.testing.assert_allclose(
        constant_background_model(time, [2.5]), [2.5, 2.5, 2.5]
    )
    np.testing.assert_allclose(
        linear_background_model(time, [2.0, 0.5], time_origin=10.0),
        [1.5, 2.0, 2.5],
    )
    np.testing.assert_allclose(
        polynomial_background_model(
            time, [1.0, 2.0, 3.0], time_origin=10.0
        ),
        [2.0, 1.0, 6.0],
    )


def test_add_mean_models_sums_fred_and_constant_background():
    time = np.array([-1.0, 0.0, 1.0])
    theta = np.array([10.0, 0.0, 1.0, 2.0, 2.0, 3.0])
    pulse = fred(parameter_indices=(0, 1, 2, 3, 4))
    background = constant_background(parameter_index=5)
    combined = add_mean_models(pulse, background)

    np.testing.assert_allclose(
        combined(time, theta),
        fred_model(time, theta[:5]) + 3.0,
    )
    assert combined.metadata["name"] == "sum"
    assert [term["name"] for term in combined.metadata["terms"]] == [
        "fred", "constant_background"
    ]


def test_background_factories_select_global_parameters():
    time = np.array([1.0, 2.0, 3.0])
    theta = np.array([99.0, 4.0, 0.5, 2.0, -1.0, 0.25])

    np.testing.assert_allclose(
        linear_background((1, 2), time_origin=2.0)(time, theta),
        [3.5, 4.0, 4.5],
    )
    np.testing.assert_allclose(
        polynomial_background((3, 4, 5), time_origin=2.0)(time, theta),
        [3.25, 2.0, 1.25],
    )


def test_add_mean_models_rejects_invalid_components_and_shapes():
    with pytest.raises(ValueError, match="at least one"):
        add_mean_models()
    with pytest.raises(TypeError, match="callable"):
        add_mean_models(None)

    combined = add_mean_models(lambda time, theta: np.ones(2))
    with pytest.raises(ValueError, match="matching time"):
        combined(np.arange(3.0), np.array([]))


@pytest.mark.parametrize("time", [0.0, [-1.0, 0.0, 1.0], [[0.0, 1.0]], []])
def test_gaussian_shape_peak_and_width(time):
    from burstqpo import gaussian_model
    result = gaussian_model(time, [4.0, 0.0, 1.0])
    assert isinstance(result, np.ndarray)
    assert result.shape == np.asarray(time).shape
    np.testing.assert_allclose(result, 4 * np.exp(-np.asarray(time) ** 2 / 2))
    assert gaussian_model(0, [-4, 0, 1]) == -4


@pytest.mark.parametrize("theta", [[1, 0, 0], [1, 0, -1], [1, 0],
                                    [[1, 0, 1]], [np.nan, 0, 1], [1, 0, np.inf]])
def test_gaussian_rejects_invalid_parameters(theta):
    from burstqpo import gaussian_model
    with pytest.raises(ValueError):
        gaussian_model([0, 1], theta)


def test_gaussian_factories_exports_and_errors():
    from burstqpo import gaussian, gaussian_function, gaussian_model
    from burstqpo.mean_model import gaussian as legacy_gaussian
    assert legacy_gaussian is gaussian
    assert gaussian_function is gaussian
    np.testing.assert_allclose(gaussian((3, 1, 2))([0, 1], [99, 0, 1, 4]),
                               gaussian_model([0, 1], [4, 0, 1]))
    for indices in [(0, 1), (0, 0, 1), (-1, 0, 1)]:
        with pytest.raises(ValueError):
            gaussian(indices)
    for theta in [[1, 0], [[1, 0, 1]]]:
        with pytest.raises(ValueError):
            gaussian()([0], theta)
    with pytest.raises(ValueError, match="finite"):
        gaussian_model([np.inf], [1, 0, 1])


def test_explicit_function_factory_names_match_legacy_aliases():
    from burstqpo import (
        constant_background, constant_background_function,
        ercod, ercod_function, fred, fred_function,
        linear_background, linear_background_function,
        polynomial_background, polynomial_background_function,
    )
    assert fred_function is fred
    assert ercod_function is ercod
    assert constant_background_function is constant_background
    assert linear_background_function is linear_background
    assert polynomial_background_function is polynomial_background


def test_degree_named_background_models_and_factories():
    from burstqpo import (
        background_0_model, background_0_function,
        background_1_model, background_1_function,
        background_2_model, background_2_function,
        background_3_model, background_3_function,
    )
    time = np.array([-1.0, 0.0, 1.0])
    np.testing.assert_allclose(background_0_model(time, [2.0]), [2, 2, 2])
    np.testing.assert_allclose(background_1_model(time, [2.0, .5]), [1.5, 2, 2.5])
    np.testing.assert_allclose(background_2_model(time, [2.0, .5, 1.0]), [2.5, 2, 3.5])
    np.testing.assert_allclose(background_3_model(time, [2.0, .5, 1.0, .25]), [2.25, 2, 3.75])
    theta = [99, 2.0, .5, 1.0, .25]
    np.testing.assert_allclose(background_3_function((1, 2, 3, 4))(time, theta), [2.25, 2, 3.75])


def test_multiple_gaussians_fit_synthetic_data():
    from scipy.optimize import least_squares
    from burstqpo import gaussian
    time = np.linspace(-3, 4, 100)
    mean = add_mean_models(gaussian(), gaussian((3, 4, 5)), constant_background(6))
    truth = np.array([4, -1, 0.4, 2, 2, 0.6, 0.3])
    data = mean(time, truth)
    fit = least_squares(lambda theta: mean(time, theta) - data,
                        truth + 0.03,
                        bounds=([0, -2, 0.1, 0, 1, 0.1, 0],
                                [8, 0, 2, 8, 3, 2, 2]))
    assert fit.success
    np.testing.assert_allclose(fit.x, truth, atol=1e-6)
    shared = add_mean_models(gaussian((0, 1, 2)), gaussian((3, 4, 2)))
    np.testing.assert_allclose(shared(time, truth),
        4*np.exp(-0.5*((time+1)/0.4)**2) + 2*np.exp(-0.5*((time-2)/0.4)**2))
