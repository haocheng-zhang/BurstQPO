"""Behavioral tests for HHT and parameter-optimized HHT."""

import numpy as np
import pytest
import matplotlib

matplotlib.use("Agg")

from burstqpo import HHTResult, hht, phht
from burstqpo.algorithms.hht import _hilbert_analysis, _spectrum
from burstqpo.visualization import plot_hht


def _signal():
    time = np.linspace(0.0, 2000.0, 256)
    offset = time - 1000.0
    envelope = np.exp(-0.5 * (offset / 150.0) ** 2)
    phase_main = 2.0 * np.pi * (0.035 * time - 7.5e-6 * offset ** 2)
    phase_slow = 2.0 * np.pi * (0.010 * time + 3.0e-6 * offset ** 2)
    values = envelope * (
        100.0
        + 10.0 * np.sin(phase_main)
        + 5.0 * np.sin(phase_slow)
    )
    return time, values


def test_hht_emd_reconstructs_and_returns_hilbert_spectrum():
    time, values = _signal()
    result = hht(time, values, decomposition="emd", max_imfs=2,
                 max_siftings=30, frequency_bins=np.linspace(0.0, 4.0, 32))
    assert isinstance(result, HHTResult)
    assert result.imfs.shape == result.instantaneous_frequency.shape
    assert result.hilbert_spectrum.shape == (32, time.size)
    np.testing.assert_allclose(
        result.values, result.imfs.sum(axis=0) + result.residual, atol=1e-14,
    )
    assert result.reference_keys == ("huang1998",)


def test_emd_residue_is_not_an_imf_and_hilbert_recovers_sine():
    time = np.linspace(0.0, 20.0, 500)
    values = np.sin(2.0 * np.pi * 0.8 * time)

    amplitude, phase, frequency = _hilbert_analysis(values[None, :], time)
    assert amplitude.shape == phase.shape == frequency.shape == (1, time.size)
    assert np.median(frequency[0, 10:-10]) == pytest.approx(0.8, abs=0.01)

    result = hht(time, values, decomposition="emd", max_imfs=1)
    assert result.n_imfs == 1
    assert result.frequency_unit == "1/time"
    assert result.orthogonality == pytest.approx(0.0)
    assert result.pairwise_orthogonality.size == 0
    assert np.std(result.residual) < 0.01
    np.testing.assert_allclose(
        result.values, result.imfs.sum(axis=0) + result.residual, atol=1e-14,
    )


def test_hht_ceemdan_is_reproducible_with_seed():
    time, values = _signal()
    first = hht(time, values, decomposition="ceemdan", ensemble_size=4,
                noise_scale=0.1, max_imfs=1, max_siftings=15, random_state=4)
    second = hht(time, values, decomposition="ceemdan", ensemble_size=4,
                 noise_scale=0.1, max_imfs=1, max_siftings=15, random_state=4)
    np.testing.assert_allclose(first.imfs, second.imfs)
    np.testing.assert_allclose(first.instantaneous_frequency, second.instantaneous_frequency)


def test_noise_assisted_hht_extracts_a_clean_sinusoid():
    time = np.linspace(0.0, 20.0, 500)
    values = np.sin(2.0 * np.pi * 0.8 * time)
    frequency_bins = np.linspace(0.0, 12.5, 128)

    ceemdan = hht(
        time, values, decomposition="ceemdan", ensemble_size=8,
        max_imfs=1, random_state=2, frequency_bins=frequency_bins,
    )
    optimized = phht(
        time, values, ensemble_size=8, max_imfs=1, random_state=2,
        frequency_bins=frequency_bins,
    )

    for result in (ceemdan, optimized):
        assert np.std(result.imfs[0]) > 0.6
        assert np.std(result.residual) < 0.2
        assert np.median(result.instantaneous_frequency[0, 10:-10]) == pytest.approx(
            0.8, abs=0.05,
        )


def test_pyemd_ceemdan_keeps_sinusoid_in_first_imf_with_short_sifting():
    time = np.linspace(0.0, 20.0, 500)
    values = np.sin(2.0 * np.pi * 0.8 * time)
    result = hht(
        time, values, decomposition="ceemdan", ensemble_size=8,
        noise_scale=0.01, max_imfs=1, max_siftings=15,
        random_state=2,
    )

    assert result.n_imfs == 1
    assert np.std(result.imfs[0]) > 0.6
    assert np.std(result.residual) < 0.2
    assert np.median(result.instantaneous_frequency[0, 10:-10]) == pytest.approx(
        0.8, abs=0.05,
    )


def test_hht_seconds_report_hz():
    time = np.linspace(0.0, 20.0, 500)
    values = np.sin(2.0 * np.pi * 0.8 * time)
    result = hht(time, values, max_imfs=1, time_unit="s")
    assert result.frequency_unit == "Hz"
    figure, axis = plot_hht(result, frequency_range=(0.0, 1.0))
    assert axis.get_ylabel() == "Frequency (Hz)"
    figure.clf()


def test_phht_selects_stage_noise_and_round_trips(tmp_path):
    time, values = _signal()
    result = phht(time, values, ensemble_size=4, noise_scales=[0.05, 0.15],
                  max_imfs=1, max_siftings=15, random_state=7)
    assert result.method == "phht"
    assert result.decomposition == "ceemdan"
    assert result.noise_amplitudes.shape == (result.n_imfs,)
    assert result.reference_keys == ("huang1998", "yan2024")
    path = result.save_npz(tmp_path / "phht")
    restored = HHTResult.load_npz(path)
    np.testing.assert_allclose(restored.imfs, result.imfs)
    np.testing.assert_allclose(restored.hilbert_spectrum, result.hilbert_spectrum)


def test_hht_rejects_nonuniform_sampling():
    time, values = _signal()
    time = time.copy()
    time[10] += 0.01
    with pytest.raises(ValueError, match="uniformly sampled"):
        hht(time, values)


def test_hilbert_spectrum_drops_negative_frequencies():
    time = np.arange(16, dtype=float)
    amplitude = np.ones((1, time.size))
    frequency = -0.2 * np.ones_like(amplitude)
    grid, spectrum, _ = _spectrum(amplitude, frequency, time, np.linspace(0.0, 0.5, 8))
    assert grid[0] == 0.0
    assert np.all(spectrum == 0.0)


def test_plot_hht_saves_two_panel_figure(tmp_path):
    time, values = _signal()
    result = hht(time, values, max_imfs=2, max_siftings=20)
    path = tmp_path / "hht.png"
    figure, axis = plot_hht(
        result, save_path=path, frequency_range=(0.0, 0.05),
    )
    assert path.exists() and path.stat().st_size > 0
    assert len(figure.axes) >= 2  # spectrum plus the colorbar
    assert len(axis.lines) == 0
    collection = axis.collections[0]
    assert collection.__class__.__name__ == "PathCollection"
    assert collection.cmap.name == "viridis"
    assert np.allclose(axis.get_facecolor()[:3], (0x40 / 255, 0x2c / 255, 0xa8 / 255))
    assert axis.get_ylim() == pytest.approx((0.0, 0.05))
    tracks = axis.collections
    assert len(tracks) == result.n_imfs
    for track in tracks:
        offsets = np.asarray(track.get_offsets())
        assert offsets.size > 0
        assert np.all((offsets[:, 1] >= 0.0) & (offsets[:, 1] <= 0.05))
    figure.clf()

    figure, axes = plot_hht(result, show_signal=True, frequency_range=(0.0, 0.05))
    assert len(axes) == 2
    assert len(axes[0].lines) == result.n_imfs + 1
    figure.clf()


def test_plot_hht_suppresses_low_amplitude_s2_frequency_tail():
    time = np.linspace(0.0, 2000.0, 1200)
    offset = time - 1000.0
    envelope = np.exp(-0.5 * (offset / 150.0) ** 2)
    s1 = 100.0 * envelope
    s2 = 15.0 * envelope * np.sin(
        2.0 * np.pi * (0.020 * time + 0.015 * offset ** 3 / (3.0 * 300.0 ** 2))
    )
    s3 = 10.0 * envelope * np.sin(2.0 * np.pi * 0.010 * time)
    components = np.vstack((s1, s2, s3))
    zeros = np.zeros_like(components)
    frequency = np.linspace(0.0, 0.05, 32)
    result = HHTResult(
        time, components.sum(axis=0), components, np.zeros_like(time),
        zeros, zeros, frequency, np.zeros((frequency.size, time.size)),
        np.zeros(frequency.size),
    )

    figure, axes = plot_hht(
        result, signal_components=(s1, s2, s3),
        spectrum_components=(s1, s2, s3), component_labels=("S1", "S2", "S3"),
        frequency_range=(0.0, 0.05), amplitude_max=7.0,
    )
    s2_frequency = np.asarray(axes[1].collections[1].get_offsets())[:, 1]
    assert s2_frequency.min() == pytest.approx(0.02, abs=0.001)
    assert s2_frequency.max() == pytest.approx(0.034, abs=0.001)
    figure.clf()

    figure, axis = plot_hht(result, title="")
    assert len(axis.texts) == 0
    figure.clf()
