"""用 celerite GP、nested sampling 和模拟数据搜索 QPO。

从项目根目录运行：

    uv run python examples/gp_celerite_tutorial.py

示例会真实运行 H0/H1 两次 nested sampling。默认参数适合教学和测试；
正式分析应提高 ``nlive`` 并降低 ``dlogz``，然后检查多次随机种子的稳定性。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from burstqpo.bayesian import GPModelSpec, gp_compare_models, set_prior
from burstqpo.kernels import qpo_kernels, red_noise_kernels, sum_kernels
from burstqpo.models import constant_background


def run_demo(output_dir=None, *, nlive=48, dlogz=0.5):
    """Generate one H1 light curve, compare H0/H1, and save posterior curves."""
    output_dir = Path(__file__).resolve().parent / "gp_celerite_output" \
        if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 定义参数顺序：背景、红噪声，再加 H1 的 QPO 三个参数。
    time = np.linspace(0.0, 4.0, 200)
    errors = np.full(time.size, 0.08)
    mean = constant_background(0)
    red = red_noise_kernels((1, 2), backend="celerite")
    qpo = qpo_kernels((3, 4, 5), backend="celerite")
    h0_kernel = red
    h1_kernel = sum_kernels(red, qpo)

    truth = np.array([
        1.0, np.log(0.18), np.log(1.4),
        np.log(0.12), np.log(1.8), np.log(7.0),
    ])

    # 2. 用 celerite 核的协方差矩阵生成一条真实的 H1 模拟光变曲线。
    lag = np.abs(time[:, None] - time[None, :])
    covariance = h1_kernel(time, truth).get_value(lag)
    covariance[np.diag_indices_from(covariance)] += errors**2
    rng = np.random.default_rng(20260922)
    counts = rng.multivariate_normal(mean(time, truth), covariance)
    np.savez_compressed(
        output_dir / "simulated_light_curve.npz",
        time=time, counts=counts, errors=errors, truth=truth,
    )

    # 3. H0 只有背景+红噪声，H1 再增加 QPO；两者使用各自完整先验空间。
    prior_h0 = set_prior([
        ("uniform", 0.5, 1.5),
        ("log_uniform", 1e-3, 1.0),
        ("log_uniform", 0.1, 8.0),
    ])
    prior_h1 = set_prior([
        ("uniform", 0.5, 1.5),
        ("log_uniform", 1e-3, 1.0),
        ("log_uniform", 0.1, 8.0),
        ("log_uniform", 1e-3, 1.0),
        ("log_uniform", 0.1, 8.0),
        ("uniform", np.log(4.0), np.log(12.0)),
    ])
    comparison = gp_compare_models(
        time, counts, errors, models={
            "H0": GPModelSpec(prior_h0, mean, h0_kernel,
                               ("background", "log_a_red", "log_c_red")),
            "H1": GPModelSpec(prior_h1, mean, h1_kernel, (
                "background", "log_a_red", "log_c_red",
                "log_a_qpo", "log_c_qpo", "log_f_qpo",
            )),
        },
        backend="celerite",
        nested_config={"nlive": nlive, "dlogz": dlogz},
        output_dir=output_dir,
        seed=20260922,
        progress=True,
    )

    # 4. nested posterior 是有证据权重的；NestedResult 已经转成等权样本，
    #    因此可直接用同一个 predict_qpo 接口生成潜在 QPO 曲线。
    h0 = comparison.results["H0"]
    h1 = comparison.results["H1"]
    prediction_time = np.linspace(time.min(), time.max(), 256)
    qpo_curve = h1.gp_predict_qpo(
        time, counts, errors, mean, h1_kernel, qpo,
        prediction_time=prediction_time, max_samples=128, random_state=7,
        progress=True,
    )
    total_curve = h1.gp_predict(
        time, counts, errors, mean, h1_kernel,
        prediction_time=prediction_time, max_samples=128, random_state=7,
        progress=True,
    )
    np.savez_compressed(
        output_dir / "qpo_posterior_predictive.npz",
        time=qpo_curve.time, mean=qpo_curve.mean,
        std=qpo_curve.std, covariance=qpo_curve.covariance,
    )
    np.savez_compressed(
        output_dir / "gp_posterior_predictive.npz",
        time=total_curve.time, mean=total_curve.mean,
        std=total_curve.std, covariance=total_curve.covariance,
    )

    # 5. 保存模型拟合、H0/H1 对照和两个模型的后验角图。
    #    estimate 还可以选择 "mle" 或 "median"；show 默认关闭，适合批处理。
    from burstqpo.visualization import plot_gp_fit
    plot_outputs = (
        (h0, h0_kernel, "gp_h0_map.png", {"estimate": "map"}),
        (h1, h1_kernel, "gp_h1_map.png", {"estimate": "map"}),
        (h0, h0_kernel, "gp_h0_mle.png", {"estimate": "mle"}),
        (h1, h1_kernel, "gp_h1_median.png", {"estimate": "median"}),
    )
    for result, kernel, filename, options in plot_outputs:
        figure, _ = plot_gp_fit(result, mean, kernel,
                                save_path=output_dir / filename, **options)
        plt.close(figure)
    for result, filename, parameters in (
            (h0, "gp_h0_corner.png", ("background", "log_a_red", "log_c_red")),
            (h1, "gp_h1_corner.png", ("log_a_qpo", "log_c_qpo", "log_f_qpo")),
    ):
        figure, _ = result.plot_corner(parameters=parameters,
                                       save_path=output_dir / filename)
        plt.close(figure)

    # QPO 分量是完整信号中的一部分，不能单独拿来贴合原始数据。
    # 上图展示包含背景、红噪声、QPO 的总 GP 条件预测；下图单独展示 QPO。
    figure, (total_axis, qpo_axis) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True,
    )
    total_axis.errorbar(time, counts, yerr=errors, fmt=".", color="black", label="data")
    total_axis.plot(prediction_time, total_curve.mean, color="tab:blue", label="total latent GP")
    total_axis.fill_between(
        prediction_time,
        total_curve.mean - total_curve.std,
        total_curve.mean + total_curve.std,
        color="tab:blue", alpha=0.2, label="total GP 1-sigma",
    )
    total_axis.set_ylabel("flux")
    total_axis.legend()
    qpo_axis.plot(prediction_time, qpo_curve.mean, color="tab:orange", label="latent QPO component")
    qpo_axis.fill_between(
        prediction_time,
        qpo_curve.mean - qpo_curve.std,
        qpo_curve.mean + qpo_curve.std,
        color="tab:orange", alpha=0.2,
    )
    qpo_axis.axhline(0.0, color="0.5", linewidth=0.8)
    qpo_axis.set(xlabel="time", ylabel="QPO flux")
    qpo_axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "qpo_posterior_predictive.png", dpi=300,
                   bbox_inches="tight")
    plt.close(figure)

    print(f"logZ(H0) = {comparison.log_evidence['H0']:.3f}")
    print(f"logZ(H1) = {comparison.log_evidence['H1']:.3f}")
    print(f"logBF10 = {comparison.log_bayes_factor('H1', 'H0'):.3f}")
    print(f"BF10 = {comparison.bayes_factor('H1', 'H0'):.3g}")
    print(f"结果目录：{output_dir.resolve()}")
    print(f"QPO(H1) = {h1.posterior.frequency}")
    return comparison


if __name__ == "__main__":
    run_demo()
