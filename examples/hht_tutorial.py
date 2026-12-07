"""HHT/PHHT example on a deterministic synthetic burst light curve."""

import numpy as np
import matplotlib.pyplot as plt

from burstqpo import hht, phht
from burstqpo.visualization import plot_hht


time = np.linspace(0.0, 2000.0, 1200)
offset = time - 1000.0
envelope = np.exp(-0.5 * (offset / 150.0) ** 2)
phase_main = 2.0 * np.pi * (
    0.020 * time + 0.015 * offset ** 3 / (3.0 * 300.0 ** 2)
)
phase_slow = 2.0 * np.pi * 0.010 * time
s1 = 100.0 * envelope
s2 = 15.0 * envelope * np.sin(phase_main)
s3 = 10.0 * envelope * np.sin(phase_slow)
values = s1 + s2 + s3

emd_result = hht(
    time, values, decomposition="emd", max_imfs=4,
    max_siftings=60, random_state=2, time_unit="s",
)
ceemdan_result = hht(
    time, values, decomposition="ceemdan", ensemble_size=16,
    noise_scale=0.01, max_imfs=4, max_siftings=60, random_state=2,
    time_unit="s",
)
phht_result = phht(
    time, values, ensemble_size=16,
    noise_scales=np.linspace(0.001, 0.02, 5), max_imfs=4,
    max_siftings=60, random_state=2, time_unit="s",
)

print("EMD IMFs:", emd_result.n_imfs)
print("CEEMDAN IMFs:", ceemdan_result.n_imfs)
print("PHHT selected noise amplitudes:", phht_result.noise_amplitudes)
print("PHHT marginal-spectrum bins:", phht_result.frequency.size)

for result, output in (
    (emd_result, "hht_emd.png"),
    (ceemdan_result, "hht_ceemdan.png"),
    (phht_result, "hht_phht.png"),
):
    figure, _ = plot_hht(
        result,
        frequency_range=(0.0, 0.04),
        frequency_scale=1.0,
        frequency_label="Frequency (Hz)",
        amplitude_max=7.0,
        save_path=output,
        show=False,
    )
    plt.close(figure)
    print(f"Saved: {output}")
