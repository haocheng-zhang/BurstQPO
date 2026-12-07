"""红噪声零假设下的 QPO 假阳性与 GP 模型比较示例。

这个脚本不把周期图峰值当成检测结果，而是做一次完整的生成—推断实验：

1. 用 ``burstqpo`` 的红噪声核和多元高斯分布生成没有 QPO 的数据；
2. 对同一份数据分别运行 H0（红噪声）和 H1（红噪声 + QPO）的 nested sampling；
3. 用 ``log Z_H1 - log Z_H0`` 计算 BF10；
4. 展示 H1 最大似然点可能出现的“看起来像 QPO”的振荡，并与 BF10 对照；
5. 对若干个独立的红噪声数据重复实验，检查假阳性是否被模型比较抑制。

运行（仓库根目录）：

    uv run python examples/gp_false_positive_model_comparison.py

默认设置用于教学和可复现演示，不是发表级收敛设置。增加 ``nlive``、减小
``dlogz``、增加 null simulations，并用多个 seed 重复，是实际分析的必要步骤。
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from burstqpo.bayesian.evidence import bayes_factor, calculate_log_evidence
from burstqpo.bayesian.gp import qpo_conditional
from burstqpo.kernels import qpo_kernels, red_noise_kernels, sum_kernels
from burstqpo.bayesian.likelihood import gp_log_likelihood
from burstqpo.bayesian.prior import set_prior
from burstqpo.models import add_mean_models, constant_background


PARAMETER_NAMES_H0 = ("background", "log_a_red", "log_c_red")
PARAMETER_NAMES_H1 = PARAMETER_NAMES_H0 + ("log_a_qpo", "log_c_qpo", "log_f_qpo")

# theta 中保存的是 log 核参数，因此这里对 log_a/log_c/log_f 使用普通均匀先验。
H0_PRIOR_SPECS = (
    ("uniform", 0.5, 1.5),
    ("uniform", np.log(0.001), np.log(0.5)),
    ("uniform", np.log(0.05), np.log(4.0)),
)
H1_PRIOR_SPECS = H0_PRIOR_SPECS + (
    ("uniform", np.log(1.0e-4), np.log(0.3)),
    ("uniform", np.log(0.05), np.log(4.0)),
    # 观测时长为 12，因此最低搜索频率取 0.05，覆盖约 0.16 的示意峰。
    ("uniform", np.log(0.05), np.log(3.5)),
)


def build_models():
    """构造 H0/H1 共用的均值、核和先验。"""
    mean_function = add_mean_models(constant_background(parameter_index=0))
    red_kernel = red_noise_kernels(parameter_indices=(1, 2))
    qpo_kernel = qpo_kernels(parameter_indices=(3, 4, 5))
    return {
        "mean_function": mean_function,
        "red_kernel": red_kernel,
        "qpo_kernel": qpo_kernel,
        "kernel_h0": red_kernel,
        "kernel_h1": sum_kernels(red_kernel, qpo_kernel),
        "prior_h0": set_prior(H0_PRIOR_SPECS),
        "prior_h1": set_prior(H1_PRIOR_SPECS),
    }


def generate_red_noise_data(seed, *, n_time=112):
    """从严格的 H0 GP 生成一份没有 QPO 的观测数据。"""
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, 12.0, n_time)
    errors = np.full(n_time, 0.04)
    models = build_models()

    # 真值属于 H0：背景为 1，只有较弱红噪声；H1 的三个 QPO 参数根本没有参与生成。
    theta_h0_true = np.array([1.0, np.log(0.025), np.log(0.65)])
    mean = models["mean_function"](time, theta_h0_true)
    covariance = models["kernel_h0"](time, theta_h0_true) + np.diag(errors**2)
    counts = rng.multivariate_normal(mean, covariance)
    return time, counts, errors, theta_h0_true, models


def run_comparison(time, counts, errors, models, *, seed, nlive, dlogz):
    """对一份数据分别进行 H0/H1 nested sampling，并计算 BF10。"""
    common = {
        "mean_function": models["mean_function"],
    }
    logz_h0, logzerr_h0, result_h0 = calculate_log_evidence(
        time,
        counts,
        errors,
        gp_log_likelihood,
        {**common, "kernel_function": models["kernel_h0"]},
        models["prior_h0"].prior_transform,
        ndim=len(PARAMETER_NAMES_H0),
        nlive=nlive,
        dlogz=dlogz,
        seed=seed,
        print_progress=False,
    )
    logz_h1, logzerr_h1, result_h1 = calculate_log_evidence(
        time,
        counts,
        errors,
        gp_log_likelihood,
        {**common, "kernel_function": models["kernel_h1"]},
        models["prior_h1"].prior_transform,
        ndim=len(PARAMETER_NAMES_H1),
        nlive=nlive,
        dlogz=dlogz,
        seed=seed + 1,
        print_progress=False,
    )
    log_bf10 = logz_h1 - logz_h0
    return SimpleNamespace(
        logz_h0=logz_h0,
        logzerr_h0=logzerr_h0,
        logz_h1=logz_h1,
        logzerr_h1=logzerr_h1,
        log_bf10=log_bf10,
        bf10=bayes_factor(logz_h1, logz_h0, log_input=True),
        h0=result_h0,
        h1=result_h1,
    )


def normalized_nested_weights(nested_result):
    """把 dynesty 的 log 权重归一化，得到 H1 后验近似权重。"""
    log_weights = np.asarray(nested_result.logwt, dtype=float)
    log_weights = log_weights - float(np.asarray(nested_result.logz)[-1])
    weights = np.exp(log_weights - np.max(log_weights))
    return weights / np.sum(weights)


def weighted_quantile(values, weights, probabilities=(0.16, 0.50, 0.84)):
    """计算 nested posterior 的加权分位数。"""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= np.sum(weights)
    return np.interp(probabilities, cumulative, values)


def h1_posterior_summary(nested_h1):
    """返回 H1 QPO 参数和派生量的加权后验摘要及最大似然值。"""
    weights = normalized_nested_weights(nested_h1)
    samples = np.asarray(nested_h1.samples, dtype=float)
    amplitude = np.exp(samples[:, 3])
    decay_rate = np.exp(samples[:, 4])
    frequency = np.exp(samples[:, 5])
    quantities = {
        "amplitude": amplitude,
        "decay_rate": decay_rate,
        "frequency": frequency,
        "period": 1.0 / frequency,
        "damping_time": 1.0 / decay_rate,
        "coherence_cycles": frequency / decay_rate,
        "quality_factor": np.pi * frequency / decay_rate,
    }
    map_index = int(np.argmax(np.asarray(nested_h1.logl)))
    summary = {}
    for name, values in quantities.items():
        q16, q50, q84 = weighted_quantile(values, weights)
        summary[name] = {
            "median": float(q50),
            "lower_68": float(q16),
            "upper_68": float(q84),
            "minus_1sigma": float(q50 - q16),
            "plus_1sigma": float(q84 - q50),
            "maximum_likelihood": float(values[map_index]),
        }
    return summary


def _credible_density_levels(density, probabilities=(0.95, 0.68)):
    """返回包围指定后验概率质量的二维密度阈值。"""
    flat = np.asarray(density, dtype=float).ravel()
    ordered = np.sort(flat)[::-1]
    cumulative = np.cumsum(ordered)
    cumulative /= cumulative[-1]
    levels = [ordered[min(np.searchsorted(cumulative, p), ordered.size - 1)] for p in probabilities]
    return np.unique(np.sort(levels))


def make_h1_corner_figure(nested_h1, output_path, qpo_summary):
    """用原始 nested 权重绘制三个 QPO 参数的对数角图。"""
    from scipy.stats import gaussian_kde

    weights = normalized_nested_weights(nested_h1)
    samples = np.asarray(nested_h1.samples, dtype=float)
    # theta 保存自然对数参数；除以 ln(10) 后得到适合跨数量级展示的 log10 坐标。
    values = samples[:, 3:6] / np.log(10.0)
    labels = (
        r"$\log_{10} a_{\rm QPO}$",
        r"$\log_{10} c_{\rm QPO}$",
        r"$\log_{10} f_0$",
    )
    names = ("amplitude", "decay_rate", "frequency")
    ndim = 3
    fig, axes = plt.subplots(ndim, ndim, figsize=(8.4, 8.0), constrained_layout=True)
    for row in range(ndim):
        for column in range(ndim):
            ax = axes[row, column]
            if column > row:
                ax.axis("off")
                continue
            if row == column:
                x_grid = np.linspace(values[:, column].min(), values[:, column].max(), 300)
                density_1d = gaussian_kde(values[:, column], weights=weights)(x_grid)
                ax.fill_between(x_grid, density_1d, color="C0", alpha=0.35)
                ax.plot(x_grid, density_1d, color="C0", lw=1.6)
                physical_summary = qpo_summary[names[column]]
                q50_log = np.log10(physical_summary["median"])
                ax.axvline(q50_log, color="C3", lw=1.3)
                ax.set_title(
                    rf"${physical_summary['median']:.3g}^{{+{physical_summary['plus_1sigma']:.2g}}}_{{-{physical_summary['minus_1sigma']:.2g}}}$",
                    fontsize=10,
                )
            else:
                x_grid = np.linspace(values[:, column].min(), values[:, column].max(), 100)
                y_grid = np.linspace(values[:, row].min(), values[:, row].max(), 100)
                grid_x, grid_y = np.meshgrid(x_grid, y_grid)
                kde = gaussian_kde(
                    np.vstack([values[:, column], values[:, row]]),
                    weights=weights,
                )
                density = kde(np.vstack([grid_x.ravel(), grid_y.ravel()])).reshape(grid_x.shape)
                ax.pcolormesh(grid_x, grid_y, density, cmap="Blues", shading="auto")
                levels = _credible_density_levels(density)
                if levels.size:
                    ax.contour(grid_x, grid_y, density, levels=levels, colors=("C0", "C3")[-levels.size:], linewidths=1.2)
            ax.tick_params(labelsize=8, direction="in")
            if row == ndim - 1:
                ax.set_xlabel(labels[column], fontsize=11)
            else:
                ax.set_xticklabels([])
            if column == 0 and row > 0:
                ax.set_ylabel(labels[row], fontsize=11)
            elif column > 0:
                ax.set_yticklabels([])
    fig.suptitle("H1 QPO posterior from nested sampling\nweighted 68% intervals; logarithmic plotting coordinates", fontsize=15)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_demo_figure(time, counts, errors, models, comparison, qpo_summary, output_path):
    """画出周期图峰、H1 假 QPO 和 H0/H1 evidence 对照。"""
    nested_h1 = comparison.h1
    weights = normalized_nested_weights(nested_h1)
    samples = np.asarray(nested_h1.samples)
    map_index = int(np.argmax(np.asarray(nested_h1.logl)))
    theta_map = samples[map_index]

    # FFT 周期图只用于展示“候选峰”，不参与 BF 计算。
    centered = counts - np.mean(counts)
    frequency = np.fft.rfftfreq(time.size, time[1] - time[0])[1:]
    power = np.abs(np.fft.rfft(centered)[1:]) ** 2 / time.size
    peak_index = int(np.argmax(power))

    prediction_time = np.linspace(time.min(), time.max(), 400)
    qpo_mean, qpo_cov = qpo_conditional(
        theta_map,
        time,
        counts,
        errors,
        models["mean_function"],
        models["kernel_h1"],
        models["qpo_kernel"],
        prediction_time=prediction_time,
    )
    qpo_std = np.sqrt(np.maximum(np.diag(qpo_cov), 0.0))
    fitted_background = models["mean_function"](prediction_time, theta_map)

    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)
    ln_bf_error = float(np.hypot(comparison.logzerr_h0, comparison.logzerr_h1))
    fig.suptitle(
        "Red-noise-only data: apparent QPO under H1, but model comparison is required\n"
        f"$\\ln BF_{{10}}={comparison.log_bf10:.2f}\\pm{ln_bf_error:.2f}$, "
        f"$BF_{{10}}={comparison.bf10:.3g}$",
        fontsize=15,
    )
    ax = axes[0, 0]
    ax.errorbar(time, counts, yerr=errors, fmt="o", ms=2.5, alpha=0.58, label="simulated H0 data")
    ax.axhline(1.0, color="0.25", lw=1.0, label="true background")
    ax.plot(prediction_time, fitted_background + qpo_mean, color="C3", lw=1.8, label="H1 background + conditional QPO")
    ax.fill_between(
        prediction_time,
        fitted_background + qpo_mean - qpo_std,
        fitted_background + qpo_mean + qpo_std,
        color="C3",
        alpha=0.16,
        label="conditional 1σ",
    )
    ax.set(xlabel="time", ylabel="count rate", title="The H1 QPO can look plausible on the light curve")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    ax.plot(frequency, power, color="C0", lw=1.6)
    ax.axvline(frequency[peak_index], color="C3", ls="--", label=f"largest periodogram peak = {frequency[peak_index]:.2f}")
    ax.set(xlabel="frequency [1 / time]", ylabel="raw FFT power", title="A red-noise fluctuation can look periodic")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    scatter = ax.scatter(
        np.exp(samples[:, 5]),
        np.exp(samples[:, 3]),
        c=weights,
        s=7,
        alpha=0.45,
        cmap="viridis",
        rasterized=True,
    )
    ax.axvline(frequency[peak_index], color="C3", ls="--", lw=1.0, label="periodogram peak")
    ax.set(xlabel=r"QPO frequency $f_0$ [1 / time]", ylabel=r"QPO amplitude $a_{QPO}$", title="H1 posterior can assign a nonzero QPO")
    ax.set_yscale("log")
    amplitude = qpo_summary["amplitude"]
    qpo_frequency = qpo_summary["frequency"]
    decay_rate = qpo_summary["decay_rate"]
    ax.text(
        0.98,
        0.97,
        rf"$a_{{\rm QPO}}={amplitude['median']:.3g}^{{+{amplitude['plus_1sigma']:.2g}}}_{{-{amplitude['minus_1sigma']:.2g}}}$" "\n"
        rf"$c_{{\rm QPO}}={decay_rate['median']:.3g}^{{+{decay_rate['plus_1sigma']:.2g}}}_{{-{decay_rate['minus_1sigma']:.2g}}}$" "\n"
        rf"$f_0={qpo_frequency['median']:.3g}^{{+{qpo_frequency['plus_1sigma']:.2g}}}_{{-{qpo_frequency['minus_1sigma']:.2g}}}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78},
    )
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.colorbar(scatter, ax=ax, label="normalized nested weight")

    ax = axes[1, 1]
    logz_values = np.array([comparison.logz_h0, comparison.logz_h1])
    logz_errors = np.array([comparison.logzerr_h0, comparison.logzerr_h1])
    bars = ax.bar(["H0: red noise", "H1: red noise + QPO"], logz_values, yerr=logz_errors, color=["C0", "C3"], alpha=0.8, capsize=4)
    for bar, value in zip(bars, logz_values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"  {value:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set(
        ylabel=r"$\ln Z$",
        title=rf"Model comparison: $\ln BF_{{10}}={comparison.log_bf10:.2f}\pm{ln_bf_error:.2f}$",
    )
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_null_bf_figure(null_records, output_path):
    """画出多个 H0 数据集上的 BF10，展示证据的 null 校准作用。"""
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix"})
    values = np.asarray([record["lnBF10"] for record in null_records], dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    colors = np.where(values > 0.0, "C3", "C0")
    ax.axhline(0.0, color="0.25", lw=1.0, label=r"$BF_{10}=1$")
    ax.scatter(np.arange(1, values.size + 1), values, s=55, c=colors, zorder=3)
    for index, value in enumerate(values, start=1):
        ax.text(index, value, f"  {value:.2f}", va="center", fontsize=9)
    ax.set(
        xlabel="independent red-noise realization",
        ylabel=r"$\log BF_{10}=\log Z_{H1}-\log Z_{H0}$",
        title="Null calibration: all datasets were generated without a QPO",
        xticks=np.arange(1, values.size + 1),
    )
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main(output_dir=None, *, seed=20261923, n_null=3):
    """运行一次详细演示和少量 H0 null simulations。"""
    output_dir = Path(__file__).resolve().parent / "gp_false_positive_output" if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 详细演示：较高 nlive，保留 H1 nested samples 用来画后验假 QPO。
    time, counts, errors, theta_true, models = generate_red_noise_data(seed)
    comparison = run_comparison(time, counts, errors, models, seed=seed, nlive=60, dlogz=0.50)
    qpo_summary = h1_posterior_summary(comparison.h1)
    make_demo_figure(
        time,
        counts,
        errors,
        models,
        comparison,
        qpo_summary,
        output_dir / "red_noise_false_positive.png",
    )
    make_h1_corner_figure(
        comparison.h1,
        output_dir / "h1_nested_posterior_corner.png",
        qpo_summary,
    )

    np.savez_compressed(
        output_dir / "red_noise_data_and_nested_results.npz",
        time=time,
        counts=counts,
        errors=errors,
        theta_h0_true=theta_true,
        h0_samples=np.asarray(comparison.h0.samples),
        h0_logwt=np.asarray(comparison.h0.logwt),
        h0_logl=np.asarray(comparison.h0.logl),
        h0_logz=np.asarray(comparison.h0.logz),
        h0_logzerr=np.asarray(comparison.h0.logzerr),
        h1_samples=np.asarray(comparison.h1.samples),
        h1_logwt=np.asarray(comparison.h1.logwt),
        h1_logl=np.asarray(comparison.h1.logl),
        h1_logz=np.asarray(comparison.h1.logz),
        h1_logzerr=np.asarray(comparison.h1.logzerr),
    )

    # Null ensemble：每份数据都是真实 H0，但 H1 仍会被允许寻找 QPO。
    null_records = []
    for index in range(int(n_null)):
        null_seed = seed + 1000 + index
        t_i, y_i, dy_i, _, m_i = generate_red_noise_data(null_seed)
        result_i = run_comparison(t_i, y_i, dy_i, m_i, seed=null_seed, nlive=25, dlogz=0.90)
        null_records.append(
            {
                "seed": null_seed,
                "lnBF10": result_i.log_bf10,
                "logBF10": result_i.log_bf10,
                "BF10": result_i.bf10,
                "logZ_H0": result_i.logz_h0,
                "logZ_H1": result_i.logz_h1,
                "logZerr_H0": result_i.logzerr_h0,
                "logZerr_H1": result_i.logzerr_h1,
                "lnBF10_error": float(np.hypot(result_i.logzerr_h0, result_i.logzerr_h1)),
            }
        )
    make_null_bf_figure(null_records, output_dir / "null_ensemble_logbf10.png")
    summary = {
        "data_generating_model": "H0: constant mean + exponential red-noise GP; QPO amplitude exactly zero",
        "parameter_names_H0": PARAMETER_NAMES_H0,
        "parameter_names_H1": PARAMETER_NAMES_H1,
        "prior_specs_H0": H0_PRIOR_SPECS,
        "prior_specs_H1": H1_PRIOR_SPECS,
        "demo": {
            "seed": seed,
            "logZ_H0": comparison.logz_h0,
            "logZerr_H0": comparison.logzerr_h0,
            "logZ_H1": comparison.logz_h1,
            "logZerr_H1": comparison.logzerr_h1,
            "lnBF10": comparison.log_bf10,
            "logBF10": comparison.log_bf10,
            "lnBF10_error": float(np.hypot(comparison.logzerr_h0, comparison.logzerr_h1)),
            "BF10": comparison.bf10,
            "nlive": 60,
            "dlogz": 0.50,
            "H1_QPO_posterior": qpo_summary,
        },
        "null_ensemble": null_records,
    }
    (output_dir / "model_comparison_summary.json").write_text(
        json.dumps(summary, indent=2, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else value),
        encoding="utf-8",
    )

    print("H0 truth: red noise only; no QPO was used to generate the data.")
    print(f"demo logZ(H0) = {comparison.logz_h0:.3f} +/- {comparison.logzerr_h0:.3f}")
    print(f"demo logZ(H1) = {comparison.logz_h1:.3f} +/- {comparison.logzerr_h1:.3f}")
    ln_bf_error = float(np.hypot(comparison.logzerr_h0, comparison.logzerr_h1))
    print(f"demo lnBF10   = {comparison.log_bf10:.3f} +/- {ln_bf_error:.3f}; BF10 = {comparison.bf10:.4g}")
    print("H1 QPO weighted posterior median and 68% interval:")
    for name in ("amplitude", "decay_rate", "frequency", "period", "damping_time", "quality_factor"):
        item = qpo_summary[name]
        print(
            f"  {name}: {item['median']:.6g} "
            f"(-{item['minus_1sigma']:.3g}, +{item['plus_1sigma']:.3g}); "
            f"maximum-likelihood={item['maximum_likelihood']:.6g}"
        )
    print("Null-ensemble lnBF10:", [round(record["lnBF10"], 3) for record in null_records])
    print("Outputs:", output_dir.resolve())
    return summary


if __name__ == "__main__":
    main()
