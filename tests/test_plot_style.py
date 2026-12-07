import matplotlib
import numpy as np
from types import SimpleNamespace
import pytest

matplotlib.use("Agg")

from burstqpo import LombScargleResult, Z2nResult
from burstqpo.visualization import plot_gp_fit


def test_default_plot_uses_exact_range_full_ticks_font_and_frameless_legend():
    frequency = np.linspace(10.0, 60.0, 101)
    result = Z2nResult(frequency, frequency, np.sin(frequency) + 2.0, 1, 0.0)

    figure, axis = result.plot_z2n(
        extra_curves={"values": 3.0, "label": "0.1%",
                      "color": "red", "linestyle": "--"},
    )
    figure.canvas.draw()

    np.testing.assert_allclose(axis.get_xlim(), [frequency.min(), frequency.max()])
    assert all(spine.get_visible() for spine in axis.spines.values())
    assert any(tick.tick2line.get_visible() for tick in axis.xaxis.majorTicks)
    assert any(tick.tick2line.get_visible() for tick in axis.yaxis.majorTicks)
    assert len(axis.xaxis.get_minorticklocs()) > 0
    assert len(axis.yaxis.get_minorticklocs()) > 0
    assert axis.get_legend() is not None
    assert not axis.get_legend().get_frame_on()
    assert [text.get_text() for text in axis.get_legend().get_texts()] == [
        "$Z^2_{1}$ statistics", "0.1%",
    ]
    assert all(text.get_fontfamily()[0] == "Times New Roman"
               for text in figure.findobj(match=matplotlib.text.Text))
    figure.clear()


def test_peak_markers_are_opaque_red_dashed_lines(monkeypatch):
    frequency = np.linspace(1.0, 3.0, 5)
    result = LombScargleResult(frequency, frequency, frequency, frequency, "lsp")
    monkeypatch.setattr(
        LombScargleResult, "find_peaks",
        lambda self, **kwargs: [{"frequency": 2.0, "period": .5,
                                "power": 2.0, "index": 2}],
    )

    figure, axis = result.plot_lomb_scargle(show_peaks=True)
    peak_line = axis.lines[-1]

    assert peak_line.get_color() == "red"
    assert peak_line.get_linestyle() == "--"
    assert peak_line.get_alpha() is None
    figure.clear()


def test_peak_label_is_positioned_at_half_peak_height(monkeypatch):
    frequency = np.linspace(1.0, 3.0, 5)
    result = LombScargleResult(frequency, frequency, frequency, frequency, "lsp")
    monkeypatch.setattr(
        LombScargleResult, "find_peaks",
        lambda self, **kwargs: [{"frequency": 2.0, "period": .5,
                                "power": 4.0, "index": 2}],
    )

    figure, axis = result.plot_lomb_scargle(show_peaks=True)

    assert axis.texts[-1].xy == (2.0, 2.0)
    figure.clear()


def test_peak_labels_can_use_distinct_legend_lines(monkeypatch):
    frequency = np.linspace(1.0, 3.0, 5)
    result = LombScargleResult(frequency, frequency, frequency, frequency, "lsp")
    peaks = [
        {"frequency": 1.5, "period": 2 / 3, "power": 3.0, "index": 1},
        {"frequency": 2.5, "period": .4, "power": 4.0, "index": 3},
    ]
    monkeypatch.setattr(LombScargleResult, "find_peaks", lambda self, **kwargs: peaks)

    figure, axis = result.plot_lomb_scargle(
        show_peaks=True, peak_label_mode="legend",
    )

    _, labels = axis.get_legend_handles_labels()
    peak_lines = axis.lines[-len(peaks):]
    assert labels == ["Lomb-Scargle power", "f = 1.5", "f = 2.5"]
    assert len({line.get_color() for line in peak_lines}) == len(peaks)
    assert all(line.get_linestyle() == "--" for line in peak_lines)
    assert not axis.texts
    assert [text.get_text() for text in axis.get_legend().get_texts()] == labels
    assert axis.get_legend()._loc == 0

    figure.clear()


def test_peak_label_mode_rejects_unknown_values():
    result = LombScargleResult(
        np.arange(3.0), np.arange(3.0), np.arange(1.0, 4.0),
        np.arange(1.0, 4.0), "lsp",
    )

    with pytest.raises(ValueError, match="peak_label_mode"):
        result.plot_lomb_scargle(peak_label_mode="inline")


@pytest.mark.parametrize(
    ("plot_method", "result", "default_title"),
    [
        (
            "plot_lomb_scargle",
            LombScargleResult(
                np.arange(3.0), np.arange(3.0), np.arange(1.0, 4.0),
                np.arange(1.0, 4.0), "lsp",
            ),
            "Lomb-Scargle",
        ),
        (
            "plot_z2n",
            Z2nResult(np.arange(1.0, 4.0), np.arange(1.0, 4.0),
                      np.arange(1.0, 4.0), 1, 0.0),
            r"$Z^2_{1}$ periodogram",
        ),
    ],
)
def test_empty_title_hides_default_periodogram_title(
    plot_method, result, default_title
):
    figure, axis = getattr(result, plot_method)(title="")
    assert axis.get_title() == ""
    figure.clear()

    figure, axis = getattr(result, plot_method)()
    assert axis.get_title() == default_title
    figure.clear()


def test_gp_fit_empty_title_hides_generated_title(monkeypatch):
    import burstqpo.bayesian.gp as gp_module

    monkeypatch.setattr(
        gp_module,
        "gp_predictive",
        lambda theta, time, counts, errors, mean, kernel, prediction_time:
            (np.zeros(prediction_time.size), np.eye(prediction_time.size)),
    )
    result = SimpleNamespace(
        time=np.array([0.0, 1.0]),
        counts=np.array([1.0, 1.0]),
        errors=np.array([0.1, 0.1]),
        parameter_names=("amplitude",),
        ndim=1,
        map=SimpleNamespace(amplitude=1.0),
    )

    figure, axis = plot_gp_fit(result, lambda time, theta: np.zeros_like(time),
                               lambda time, theta: np.eye(time.size), title="")
    assert axis.get_title() == ""
    figure.clear()

    figure, axis = plot_gp_fit(result, lambda time, theta: np.zeros_like(time),
                               lambda time, theta: np.eye(time.size))
    assert axis.get_title() == "GP fit (map)"
    figure.clear()
