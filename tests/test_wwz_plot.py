import matplotlib
import warnings
from matplotlib.colors import LogNorm, Normalize
import numpy as np
import pytest

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from burstqpo import WWZResult, project_wwz, wwz


def _result():
    time = np.linspace(10.0, 12.0, 30)
    values = np.sin(2 * np.pi * time)
    uncertainty = np.linspace(0.1, 0.2, len(time))
    return wwz(
        time, values, frequencies=np.linspace(0.5, 2.0, 8),
        uncertainty=uncertainty, tau_number=12,
    )


def test_wwz_plot_can_add_light_curve_panel():
    result = _result()

    figure, axes = result.plot_wwz(show_light_curve=True)
    figure.canvas.draw()

    assert len(figure.axes) == 4
    assert len(axes) == 2
    assert figure.axes[0].get_ylabel() == "Value"
    assert figure.axes[0].get_shared_x_axes().joined(figure.axes[0], axes[0])
    assert len(figure.axes[0].lines) == 1
    assert len(figure.axes[0].collections) > 0
    assert all(spine.get_visible() for spine in figure.axes[0].spines.values())
    assert all(spine.get_visible() for spine in axes[0].spines.values())
    assert any(tick.tick2line.get_visible() for tick in axes[0].xaxis.majorTicks)
    assert figure.axes[0].get_position().y0 == pytest.approx(axes[0].get_position().y1)
    assert min(figure.axes[0].get_yticks()) > figure.axes[0].get_ylim()[0]
    assert max(axes[0].get_yticks()) < axes[0].get_ylim()[1]
    assert min(axes[1].get_xticks()) > axes[1].get_xlim()[0]
    assert axes[1].get_position().width < axes[0].get_position().width / 4


def test_wwz_light_curve_round_trips_through_npz(tmp_path):
    result = _result()

    restored = WWZResult.load_npz(result.save_npz(tmp_path / "result.npz"))

    np.testing.assert_allclose(restored.time, result.time)
    np.testing.assert_allclose(restored.values, result.values)
    np.testing.assert_allclose(restored.uncertainty, result.uncertainty)
    restored.plot_wwz(show_light_curve=True)


def test_wwz_tau_and_plot_keep_the_input_time_coordinates():
    time = np.linspace(-0.1, 0.1, 30)
    result = wwz(
        time, np.sin(2 * np.pi * 10 * time),
        frequencies=np.linspace(5.0, 15.0, 8), tau_number=12,
    )

    np.testing.assert_allclose(result.tau[[0, -1]], [-0.1, 0.1])
    np.testing.assert_allclose(result.time, time)
    assert np.all(result.coi >= time.min())
    assert np.all(result.coi <= time.max())

    figure, (axis, _) = result.plot_wwz(show_coi=False, show_projection=False)
    np.testing.assert_allclose(axis.get_xlim(), [-0.1, 0.1])
    figure.clear()


def test_wwz_default_heatmap_uses_grayscale():
    result = _result()
    figure, (axis, _) = result.plot_wwz(show_coi=False, show_projection=False)
    assert axis.collections[0].cmap.name == "Greys"
    figure.clear()


@pytest.mark.parametrize("layout", ["projection", "heatmap", "external"])
@pytest.mark.parametrize("options, expected_label", [
    ({}, "WWZ power"),
    ({"show_colorbar_label": False}, ""),
    ({"show_colorbar": False}, None),
])
def test_wwz_plot_colorbar_options(layout, options, expected_label):
    external_ax = plt.subplots()[1] if layout == "external" else None
    figure, (axis, projection_ax) = _result().plot_wwz(
        ax=external_ax, show_projection=layout == "projection", **options,
    )
    try:
        colorbar = axis.collections[0].colorbar
        plot_axis_count = 2 if projection_ax is not None else 1
        assert len(figure.axes) == plot_axis_count + (expected_label is not None)
        if layout != "external":
            assert axis.get_subplotspec().get_gridspec().ncols == len(figure.axes)
        if expected_label is None:
            assert colorbar is None
        else:
            assert colorbar.ax.get_ylabel() == expected_label
            assert colorbar.get_ticks().size > 0
    finally:
        plt.close(figure)


def test_wwz_plot_shades_the_regions_outside_coi():
    result = _result()
    figure, (axis, _) = result.plot_wwz(show_coi=True, show_projection=False)

    assert len(axis.patches) == 1
    facecolor = axis.patches[0].get_facecolor()
    assert facecolor[:3] == pytest.approx([0.35, 0.35, 0.35])
    assert facecolor[3] == pytest.approx(0.18)
    figure.clear()


def test_wwz_plot_hides_boundary_lines_when_coi_boundaries_meet():
    result = WWZResult(
        np.arange(4.0), np.array([1.0, 2.0, 3.0]), np.ones((4, 3)),
        np.array([[1.0, 1.0, 1.5], [1.0, 1.5, 2.0]]),
        0.0, np.ones((4, 3)), np.ones((4, 3)),
    )

    figure, (axis, _) = result.plot_wwz(show_coi=True, show_projection=False)

    assert np.isnan(axis.lines[-2].get_xdata()[0])
    assert np.isnan(axis.lines[-1].get_xdata()[0])
    figure.clear()


def test_wwz_plot_masks_zero_and_nonfinite_power_as_white():
    result = WWZResult(
        np.arange(3.0), np.array([1.0, 2.0]),
        np.array([[0.0, 1.0], [np.nan, np.inf], [2.0, 0.0]]),
        np.array([[0.0, 0.0], [2.0, 2.0]]),
        0.0, np.ones((3, 2)), np.ones((3, 2)),
    )

    figure, (axis, _) = result.plot_wwz(
        power_scale="linear", show_coi=False, show_projection=False,
    )
    image = axis.collections[0]

    assert np.ma.count_masked(image.get_array()) == 4
    np.testing.assert_allclose(image.cmap.get_bad(), [1.0, 1.0, 1.0, 1.0])
    assert isinstance(image.norm, Normalize)
    figure.clear()


def test_wwz_plot_auto_switches_to_log_scale_and_warns():
    power = np.ones((5, 4))
    power[2, 2] = 1000.0
    result = WWZResult(
        np.arange(5.0), np.arange(1.0, 5.0), power,
        np.array([[0.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 4.0]]),
        0.0, np.ones_like(power), np.ones_like(power),
    )

    with pytest.warns(UserWarning, match="Switched to logarithmic"):
        figure, (axis, _) = result.plot_wwz(
            show_coi=False, show_projection=False,
        )

    assert isinstance(axis.collections[0].norm, LogNorm)
    figure.clear()


def test_wwz_plot_can_force_linear_or_log_scale():
    power = np.ones((5, 4))
    power[2, 2] = 1000.0
    result = WWZResult(
        np.arange(5.0), np.arange(1.0, 5.0), power,
        np.array([[0.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 4.0]]),
        0.0, np.ones_like(power), np.ones_like(power),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        linear_figure, (linear_axis, _) = result.plot_wwz(
            power_scale="linear", show_coi=False, show_projection=False,
        )
    log_figure, (log_axis, _) = result.plot_wwz(
        power_scale="log", show_coi=False, show_projection=False,
    )

    assert isinstance(linear_axis.collections[0].norm, Normalize)
    assert not isinstance(linear_axis.collections[0].norm, LogNorm)
    assert isinstance(log_axis.collections[0].norm, LogNorm)
    linear_figure.clear()
    log_figure.clear()


def test_wwz_plot_rejects_log_scale_without_positive_power():
    result = WWZResult(
        np.arange(3.0), np.array([1.0, 2.0]), np.zeros((3, 2)),
        np.array([[0.0, 0.0], [2.0, 2.0]]),
        0.0, np.zeros((3, 2)), np.ones((3, 2)),
    )

    with pytest.raises(ValueError, match="finite, positive WWZ power"):
        result.plot_wwz(power_scale="log", show_coi=False, show_projection=False)


def test_wwz_plot_rejects_unknown_power_scale():
    with pytest.raises(ValueError, match="power_scale"):
        _result().plot_wwz(power_scale="symlog")


def test_wwz_rejects_misaligned_uncertainty():
    with pytest.raises(ValueError, match="same length"):
        wwz(np.arange(4.0), np.arange(4.0), frequencies=[1.0], uncertainty=[0.1])


def test_wwz_uncertainty_changes_weighted_calculation_and_requires_positive_values():
    time = np.linspace(0.0, 10.0, 30)
    values = np.sin(2 * np.pi * 0.8 * time) + 0.15 * np.cos(2 * np.pi * 2.2 * time)
    frequencies = np.linspace(0.4, 2.5, 8)
    unweighted = wwz(time, values, frequencies=frequencies, tau_number=12)
    weighted = wwz(
        time, values, frequencies=frequencies, tau_number=12,
        uncertainty=np.linspace(0.05, 0.5, time.size),
    )
    assert not np.allclose(unweighted.power, weighted.power, equal_nan=True)
    with pytest.raises(ValueError, match="strictly positive"):
        wwz(time, values, frequencies=frequencies, uncertainty=np.zeros(time.size))


def test_wwz_result_projection_uses_observation_bounds_for_partial_tau():
    time = np.linspace(0.0, 10.0, 30)
    result = wwz(
        time, np.sin(2 * np.pi * 0.8 * time),
        frequencies=np.array([0.4]), tau=np.linspace(4.0, 6.0, 8), c=0.0125,
    )
    expected = project_wwz(
        result.power, result.tau, result.frequency, result.c,
        time_bounds=(time[0], time[-1]),
    )
    np.testing.assert_allclose(result.project(), expected, equal_nan=True)
    legacy = project_wwz(
        result.power, result.tau, result.frequency, result.c,
        use_coi=True,
    )
    assert np.isfinite(result.project()[0])
    assert np.isnan(legacy[0])


def test_wwz_plot_can_mask_coi_and_scale_colors_from_inside_power():
    tau = np.arange(4.0)
    frequency = np.array([1.0, 2.0])
    power = np.array([
        [1000.0, 2000.0],
        [1.0, 2.0],
        [3.0, 4.0],
        [3000.0, 4000.0],
    ])
    result = WWZResult(
        tau, frequency, power, np.array([[1.0, 1.0], [2.0, 2.0]]),
        0.0, np.zeros_like(power), np.ones_like(power),
    )

    figure, (axis, _) = result.plot_wwz(
        mask_coi=True, show_coi=False, show_projection=False,
    )
    image = axis.collections[0]

    assert image.get_clim() == pytest.approx((1.0, 4.0))
    assert np.ma.count_masked(image.get_array()) == 4
    figure.clear()


def test_wwz_plot_keeps_full_color_range_when_coi_mask_is_disabled():
    result = WWZResult(
        np.arange(3.0), np.array([1.0]), np.array([[1000.0], [2.0], [2000.0]]),
        np.array([[1.0], [1.0]]), 0.0, np.zeros((3, 1)), np.ones((3, 1)),
    )

    figure, (axis, _) = result.plot_wwz(
        mask_coi=False, show_coi=False, show_projection=False,
    )

    assert axis.collections[0].get_clim() == pytest.approx((2.0, 2000.0))
    figure.clear()
