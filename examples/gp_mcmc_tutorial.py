"""GP、MCMC 和 Bayes factor 的完整中文教学示例。

在 BurstQPO 项目根目录运行：

    python examples/gp_mcmc_tutorial.py

这个示例故意把两种推断任务分开：

1. H1 的 ``run_mcmc`` 使用 emcee，得到参数后验和 QPO 重建；
2. H0/H1 的 ``compare_gp`` 使用 dynesty nested sampling，
   得到 evidence 和 ``BF10``。

``BF10`` 的计算不会偷偷调用 emcee。两种方法都会反复调用 GP 对数似然，
但它们的采样目标不同，因此一个方法的结果不能替代另一个方法的结果。
示例使用短链和较小的 ``nlive``，只用于展示调用顺序和文件保存方式，
不用于统计收敛判断或宣称 QPO 检测。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# 允许从源码目录直接运行；安装 burstqpo 后也不会影响导入。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from burstqpo.bayesian import GPModelSpec, gp_compare_models, gp_fit, set_prior
from burstqpo.kernels import qpo_kernels, red_noise_kernels, sum_kernels
from burstqpo.mean_model import add_mean_models, constant_background, fred
from burstqpo.mcmc import MCMCResult


PARAMETER_NAMES = (
    "amplitude", "t_max", "sigma_rise", "sigma_decay", "nu",
    "background", "log_a_red", "log_c_red", "log_a_qpo", "log_c_qpo",
    "log_f_qpo",
)
H0_PARAMETER_NAMES = PARAMETER_NAMES[:8]

# 先验顺序必须与参数向量顺序完全一致。H1 的前三个 QPO 参数是
# log(振幅)、log(衰减率)、log(频率)。
H0_PRIOR_SPECS = (
    ("uniform", 0.1, 8.0), ("uniform", -0.2, 0.2),
    ("uniform", 0.03, 0.4), ("uniform", 0.05, 0.8),
    ("uniform", 0.5, 4.0), ("uniform", 0.1, 3.0),
    ("uniform", np.log(1e-4), np.log(2.0)),
    ("uniform", np.log(0.1), np.log(20.0)),
)
H1_PRIOR_SPECS = H0_PRIOR_SPECS + (
    ("uniform", np.log(1e-4), np.log(2.0)),
    ("uniform", np.log(0.1), np.log(5.0)),
    ("uniform", np.log(8.0), np.log(20.0)),
)


def _build_problem():
    """构造一次确定性的合成数据，并返回 H0/H1 共用的模型组件。"""
    rng = np.random.default_rng(20260826)
    time = np.linspace(-0.4, 0.6, 20)
    errors = np.full(time.size, 0.12)

    # 均值是 FRED 脉冲加常数背景；协方差是红噪声，可选地加 QPO 核。
    mean_function = add_mean_models(
        fred(parameter_indices=(0, 1, 2, 3, 4)),
        constant_background(parameter_index=5),
    )
    red_kernel = red_noise_kernels(parameter_indices=(6, 7))
    qpo_kernel = qpo_kernels(parameter_indices=(8, 9, 10))
    kernel_h0 = red_kernel
    kernel_h1 = sum_kernels(red_kernel, qpo_kernel)

    # 用 H1 的一组参数生成数据；真实分析中这里应替换成观测数据。
    initial_h1 = np.array([
        3.0, 0.0, 0.12, 0.25, 2.0, 1.0,
        np.log(0.08), np.log(3.0), np.log(0.03), np.log(2.0), np.log(8.0),
    ])
    covariance_h1 = kernel_h1(time, initial_h1) + np.diag(errors**2)
    counts = rng.multivariate_normal(mean_function(time, initial_h1), covariance_h1)
    return {
        "time": time, "counts": counts, "errors": errors,
        "mean_function": mean_function, "qpo_kernel": qpo_kernel,
        "kernel_h0": kernel_h0, "kernel_h1": kernel_h1,
        "initial_h1": initial_h1,
    }


def run_tutorial(output_dir=None, problem=None):
    """运行 H1 MCMC 教程，保存后验、元数据、角图和 QPO 重建。

    ``run_mcmc`` 在这里才真正启动 emcee。GP 不是一个需要单独保存的
    “运行结果”，而是每次计算 likelihood 时被调用的均值/协方差模型。

    Parameters
    ----------
    output_dir : path-like or None
        输出目录；默认是 ``examples/gp_mcmc_output``。
    problem : dict or None
        ``_build_problem`` 返回的模型和数据。留空时自动构造一次。

    Returns
    -------
    tuple
        ``(result, restored, posterior_path)``，分别是内存中的结果、
        从 NPZ 重新读取的结果和后验文件路径。
    """
    # 第 1 步：准备数据、H1 模型和 H1 先验。
    problem = _build_problem() if problem is None else problem
    time, counts, errors = problem["time"], problem["counts"], problem["errors"]
    mean_function = problem["mean_function"]
    kernel_function = problem["kernel_h1"]
    qpo_kernel = problem["qpo_kernel"]
    prior = set_prior(H1_PRIOR_SPECS)

    output_dir = (Path(__file__).resolve().parent / "gp_mcmc_output"
                  if output_dir is None else Path(output_dir)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    posterior_path = output_dir / "fred_red_noise_qpo_posterior.npz"
    corner_path = output_dir / "fred_red_noise_qpo_corner.png"
    metadata_json_path = output_dir / "fred_red_noise_qpo_metadata.json"
    metadata_txt_path = output_dir / "fred_red_noise_qpo_metadata.txt"
    qpo_path = output_dir / "fred_red_noise_qpo_reconstruction.npz"

    # 第 2 步：只对 H1 做一次 emcee MCMC，获得参数后验样本。
    # 这一步不是 evidence，也不会产生 BF10。
    result = gp_fit(
        time=time, counts=counts, errors=errors, prior=prior,
        sampler="mcmc", backend="dense", sampler_config={
            "initial": problem["initial_h1"],
            "start_scale": np.array([
                0.05, 0.005, 0.005, 0.008, 0.03, 0.03,
                0.03, 0.03, 0.03, 0.03, 0.02,
            ]),
            "parameter_names": PARAMETER_NAMES,
            "n_walkers": 24, "n_steps": 40, "burn_in": 10, "thin": 2,
        },
        mean_function=mean_function, kernel_function=kernel_function,
        output_path=posterior_path, seed=20260826,
        model_id="fred_red_noise_qpo",
        metadata={"purpose": "GP-MCMC tutorial short chain"},
    )
    print("[1/2] H1 MCMC 后验已保存：", posterior_path)

    # 第 3 步：验证磁盘文件可恢复；NPZ 包含样本、数据、模型元数据和诊断量。
    restored = MCMCResult.load_npz(posterior_path)
    np.testing.assert_allclose(restored.posterior_samples, result.posterior_samples)
    np.testing.assert_allclose(restored.log_probability, result.log_probability)
    if restored.parameter_names != PARAMETER_NAMES:
        raise RuntimeError("保存并读取后，参数名称发生了变化")
    print("频率后验（中位数、下/上 1σ）：", restored.posterior.frequency)

    # 第 4 步：导出人类可读诊断和角图。
    restored.save_metadata_json(metadata_json_path)
    restored.save_metadata_txt(metadata_txt_path)
    restored.plot_corner(save_path=corner_path)

    # 第 5 步：用后验样本逐次条件化 QPO 核，得到潜在 QPO 曲线及不确定度。
    qpo_curve = restored.gp_predict_qpo(
        time=time, counts=counts, errors=errors,
        mean_function=mean_function, kernel_function=kernel_function,
        qpo_kernel=qpo_kernel,
        prediction_time=np.linspace(time.min(), time.max(), 200),
        max_samples=64, random_state=20260826,
    )
    np.savez_compressed(
        qpo_path, time=qpo_curve.time, mean=qpo_curve.mean,
        std=qpo_curve.std, covariance=qpo_curve.covariance,
    )
    print("角图、元数据和 QPO 重建分别保存到：")
    print("  ", corner_path)
    print("  ", metadata_json_path)
    print("  ", metadata_txt_path)
    print("  ", qpo_path)
    return result, restored, posterior_path


def run_nested_hypothesis_comparison(output_dir=None, problem=None):
    """用 nested sampling 比较 H0/H1，并保存 evidence、误差和 BF10。

    这里调用的是 dynesty，不是 emcee。nested sampler 会在 H0、H1 的
    先验空间中分别积分 likelihood，因此必须各跑一次；H1 MCMC 后验
    不能直接拿来替代 H1 evidence。
    """
    # 第 1 步：准备与 MCMC 完全相同的数据和均值模型，但分别定义 H0/H1 核。
    problem = _build_problem() if problem is None else problem
    output_dir = (Path(__file__).resolve().parent / "gp_mcmc_output"
                  if output_dir is None else Path(output_dir)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    time, counts, errors = problem["time"], problem["counts"], problem["errors"]
    # 第 2 步：compare_gp 内部独立运行 H0/H1 两次 nested sampling。
    # 它不是第三种采样器，而是把两个 fit_gp 调用和 BF10 计算集中起来。
    comparison = gp_compare_models(
        time, counts, errors, models={
            "H0": GPModelSpec(
                set_prior(H0_PRIOR_SPECS), problem["mean_function"],
                problem["kernel_h0"], H0_PARAMETER_NAMES,
            ),
            "H1": GPModelSpec(
                set_prior(H1_PRIOR_SPECS), problem["mean_function"],
                problem["kernel_h1"], PARAMETER_NAMES,
            ),
        },
        backend="dense",
        nested_config={"nlive": 60, "dlogz": 0.5},
        output_dir=output_dir,
        seed=20260826,
        progress=False,
    )
    nested_h0, nested_h1 = comparison.results["H0"], comparison.results["H1"]
    logz_h0, logz_h1 = nested_h0.log_evidence, nested_h1.log_evidence
    logzerr_h0 = nested_h0.log_evidence_error
    logzerr_h1 = nested_h1.log_evidence_error
    comparison_path = output_dir / "fred_red_noise_vs_qpo_evidence.json"
    summary = {
        "logz_h0": comparison.log_evidence["H0"],
        "logz_h1": comparison.log_evidence["H1"],
        "logzerr_h0": comparison.log_evidence_error["H0"],
        "logzerr_h1": comparison.log_evidence_error["H1"],
        "log_bf10": comparison.log_bayes_factor("H1", "H0"),
        "log_bf10_error": float(np.hypot(
            comparison.log_evidence_error["H0"],
            comparison.log_evidence_error["H1"],
        )),
        "bf10": comparison.bayes_factor("H1", "H0"),
    }
    summary.update({
        "H0": {"logZ": logz_h0, "logZ_error": logzerr_h0},
        "H1": {"logZ": logz_h1, "logZ_error": logzerr_h1},
        "n_live": 60, "dlogz": 0.5,
        "parameter_names_H0": list(H0_PARAMETER_NAMES),
        "parameter_names_H1": list(PARAMETER_NAMES),
    })
    comparison_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # dynesty 的完整数组另存为 NPZ；JSON 只保存摘要，不是完整 nested 结果。
    nested_paths = []
    for label, nested in (("h0", nested_h0), ("h1", nested_h1)):
        path = output_dir / f"fred_red_noise_{label}_nested_result.npz"
        nested.save_npz(path)
        nested_paths.append(path)

    print("[2/2] Nested evidence 已保存：", comparison_path)
    print("H0: logZ =", logz_h0, "+/-", logzerr_h0)
    print("H1: logZ =", logz_h1, "+/-", logzerr_h1)
    print("BF10 =", comparison.bayes_factor("H1", "H0"),
          "（logBF10 =", comparison.log_bayes_factor("H1", "H0"), ")")
    print("H1 frequency posterior =", nested_h1.posterior.frequency)
    print("Nested 完整数组：", nested_paths[0], "和", nested_paths[1])
    from burstqpo.visualization import plot_gp_fit
    plot_outputs = (
        (nested_h0, problem["mean_function"], problem["kernel_h0"],
         "comparison_h0_map.png", {"estimate": "map"}),
        (nested_h1, problem["mean_function"], problem["kernel_h1"],
         "comparison_h1_map.png", {"estimate": "map"}),
    )
    for result, mean_function, kernel, filename, options in plot_outputs:
        figure, _ = plot_gp_fit(result, mean_function, kernel,
                                save_path=output_dir / filename, **options)
        plt.close(figure)
    for result, filename in (
            (nested_h0, "comparison_h0_corner.png"),
            (nested_h1, "comparison_h1_corner.png"),
    ):
        figure, _ = result.plot_corner(save_path=output_dir / filename)
        plt.close(figure)
    return comparison, nested_h0, nested_h1


def main():
    # 同一份数据只构造一次；MCMC 和 nested sampling 仍是两个独立推断阶段。
    problem = _build_problem()
    output_dir = Path(__file__).resolve().parent / "gp_mcmc_output"
    run_tutorial(output_dir, problem)
    run_nested_hypothesis_comparison(output_dir, problem)


if __name__ == "__main__":
    main()
