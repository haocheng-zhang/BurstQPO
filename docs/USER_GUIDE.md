# BurstQPO 详细使用指南（唯一完整说明文档）

这份文档是 BurstQPO 的主说明文档，按“数据准备 → 周期搜索 → 候选峰 → 统计显著性 → 贝叶斯建模 → 绘图和保存”的顺序介绍全部用户功能。目标是让第一次接触 QPO 分析的用户也能知道：每个函数需要什么输入、每个参数改变什么、返回值怎样读取、怎样保存和画图，以及什么时候不能把一个数值解释成“发现”。

文档针对当前仓库版本。函数名以下划线开头（例如 `_clean_inputs`）的是内部实现，不属于稳定的用户 API；本文完整覆盖 `burstqpo`、`burstqpo.algorithms`、`burstqpo.bayesian`、`burstqpo.models`、`burstqpo.significance`、`burstqpo.visualization` 和 `burstqpo.results` 中的公开函数、公开类、兼容别名和结果对象入口。第 19 章集中提供按模块组织、可以复制修改的完整例子。

> **同步维护要求：** 以后凡是新增、删除、改名或改变公开函数/类/参数/返回值/异常/保存字段，都必须在同一个提交中更新本文对应章节；新增功能必须增加新小节和示例。仓库根目录的 `AGENTS.md` 记录了这条规则，`tests/test_documentation.py` 会检查公开 API 是否仍被本文覆盖。详细流程见第 20 章。

## 目录

1. [先建立整体概念](#1-先建立整体概念)
2. [安装和导入](#2-安装和导入)
   - [引用和文献元信息](#24-引用和文献元信息)
3. [第一个完整例子：Lomb-Scargle](#3-第一个完整例子lomb-scargle)
4. [周期搜索函数：LSP、WWZ、Jurkevich、DCF、Z2n](#4-周期搜索函数)
   - [HHT 和 PHHT](#47-hht-和-phht)
5. [候选峰函数](#5-候选峰函数)
6. [周期搜索结果对象](#6-结果对象字段属性和保存)
7. [Z2n 的 p 值和阈值工具](#7-z2n-的-p-值和阈值工具)
8. [均值模型：FRED、ERCOD、高斯和背景](#8-均值模型fredercod高斯和背景)
   - [高斯、多分量与已知 theta 求值](#83-一维高斯与多分量求值)
   - [手动添加模型及每步目的](#84-手动添加模型及每步目的)
9. [Gaussian Process、先验和 MCMC](#9-gaussian-process先验和-mcmc)
10. [Nested sampling 和 evidence](#10-nested-sampling-和-evidence)
11. [后验预测光变曲线和显著性](#11-后验预测光变曲线和显著性)
12. [绘图函数](#12-绘图函数)
13. [保存格式和兼容性](#13-保存格式和兼容性)
14. [从数据到结论的推荐工作流](#14-从数据到结论的推荐工作流)
15. [常见错误和排查](#15-常见错误和排查)
16. [仓库教程和测试](#16-示例和测试)
17. [下一步完善建议](#17-下一步完善建议)
18. [API 快速索引](#18-api-快速索引)
19. [全部功能的分模块完整示例](#19-全部功能的分模块完整示例)
20. [文档同步维护规范](#20-文档同步维护规范)

如果你只想立即搜索周期，先看第 3、4、5 章；如果要拟合 QPO，阅读第 8 至 11 章；如果正在开发或增加功能，必须阅读第 20 章。

阅读本文时建议把“计算结果”和“科学结论”分开记录。计算结果是函数实际返回的数组、元数据和随机种子；科学结论还需要说明零假设、搜索范围、预处理、试验次数和不确定度来源。下面的示例默认使用浮点数组和高斯测量误差，不能自动替代低计数 Poisson 数据的事件级似然。

## 1. 先建立整体概念

一次典型分析可以拆成以下步骤：

```text
原始事件/光变曲线
        │
        ├── 数据质量检查、统一时间单位、确定搜索范围
        │
        ├── 周期搜索：LSP / WWZ / Jurkevich / DCF / Z2n
        │             │
        │             └── result.find_peaks() 得到候选频率或周期
        │
        ├── 画图、保存 NPZ、检查窗口效应和峰宽
        │
        ├── 对 GRB 光变曲线：H0（背景+红噪声）与 H1（再加 QPO）建模
        │             │
        │             ├── MCMC：参数后验、诊断、QPO 物理量
        │             └── nested sampling：evidence 与 BF10
        │
        └── 使用不含 QPO 的 H0 后验做 posterior-predictive 显著性模拟
```

最重要的区别是：周期图回答“哪里有一个强的周期结构”，而模型比较和模拟回答“这个结构在合理的零假设下有多罕见”。不要把周期图上的最大值、MCMC 中的高频率后验或单个局部 p 值直接等同于 QPO 探测。

还要区分三个常被混淆的时间尺度：采样间隔决定可搜索的短周期上限，观测总时长决定独立频率分辨率（约为 `1 / (t.max()-t.min())`），而信号实际持续时间决定 QPO 是否能保持相干。把频率网格设得非常密只会增加计算量，不会创造超出时间基线的信息；同样，边界附近的峰、缺口造成的窗口旁瓣和趋势残差都应在模拟中重复。

## 2. 安装和导入

### 2.1 安装

```bash
git clone https://github.com/LaoHTui/BurstQPO.git
cd BurstQPO
python -m pip install -e .
```

开发和 WWZ 加速依赖：

```bash
python -m pip install -e ".[dev,accelerated]"
```

核心依赖是 NumPy、SciPy、Matplotlib、Astropy、emcee、dynesty、celerite2 和 `EMD-signal`。后者安装后提供 `PyEMD` 模块，作为 HHT/PHHT 的 EMD、CEEMDAN 分解引擎。Numba 是 WWZ 的可选加速器；没有 Numba 时，库使用 NumPy 参考实现，API 不变。

### 2.2 推荐导入方式

常用入口可以从顶层导入：

```python
from burstqpo import (
    dcf, jurkevich, lomb_scargle, lsp, wwz, z2n,
    calculate_significance, run_mcmc,
)
```

按主题导入时可以使用：

```python
from burstqpo.algorithms.peaks import find_periodogram_peaks
from burstqpo.bayesian import (
    bayes_factor, calculate_log_evidence, gp_compare_models, gp_fit,
    gp_likelihood, gp_predictive, gp_qpo_conditional, set_prior,
)
from burstqpo.kernels import qpo_kernels, red_noise_kernels, sum_kernels
from burstqpo.models import fred, constant_background
from burstqpo.significance import simulate_light_curves
from burstqpo.visualization import plot_mcmc_corner, plot_mcmc_fit
```

`burstqpo.methods.*` 是保留的兼容导入路径，重新导出对应的算法；`burstqpo.significant` 是旧的显著性模块别名。新代码可直接使用 `burstqpo`、`burstqpo.algorithms` 或主题模块。

### 2.4 引用和文献元信息

算法函数、绘图函数、Bayesian helper 和结果对象都提供离线引用信息。对函数使用：

```python
from burstqpo import lsp

references = lsp.references()       # tuple[Reference, ...]
print(references[0].title, references[0].doi)
print(lsp.cite())                    # 人类可读条目
print(lsp.refer_paper())             # references() 的兼容别名
print(lsp.cite(style="bibtex"))
```

结果对象也支持 `result.references()`、`result.cite(style="text")` 和 `result.refer_paper()`；`reference_keys` 返回注册表键。`references_for(keys)` 返回 `Reference` 元组，`cite_for(keys, style="text"|"bibtex")` 格式化任意键集合。未知键抛出 `KeyError`，未知格式抛出 `ValueError`。`Reference` 的公开字段是 `key`、`title`、`authors`、`year`、`journal`、`volume`、`pages`、`doi`、`url`、`bibcode`、`roles`、`methods`、`note` 和 `entry_type`，另有 `to_text()`、`to_bibtex()`。`cited_by(*keys)` 是给自定义 callable 附加同一套引用接口的装饰器。

当前注册的主要文献如下：

| 键 | 文献 | DOI |
| --- | --- | --- |
| `lomb1976` | Lomb (1976), *Least-squares frequency analysis of unequally spaced data* | `10.1007/BF00648343` |
| `scargle1982` | Scargle (1982), *Studies in astronomical time series analysis. II* | `10.1086/160554` |
| `zechmeister2009` | Zechmeister & Kürster (2009), *The generalised Lomb-Scargle periodogram* | `10.1051/0004-6361:200811296` |
| `vanderplas2018` | VanderPlas (2018), *Understanding the Lomb-Scargle Periodogram* | `10.3847/1538-4365/aab766` |
| `baluev2008` | Baluev (2008), *Assessing the statistical significance of periodogram peaks* | `10.1111/j.1365-2966.2008.12689.x` |
| `foster1996` | Foster (1996), *Wavelets for period analysis of unevenly sampled time series* | `10.1086/118137` |
| `huang1998` | Huang et al. (1998), *The empirical mode decomposition and the Hilbert spectrum for nonlinear and non-stationary time series* | `10.1098/rspa.1998.0193` |
| `yan2024` | Yan et al. (2024), *A promising method for breaking the logjam of time-frequency analysis in astronomy* | `10.1093/rasti/rzae001` |
| `jurkevich1971` | Jurkevich (1971), *A method of computing periods of cyclic phenomena* | `10.1007/BF00656321` |
| `edelson1988` | Edelson & Krolik (1988), *The discrete correlation function* | `10.1086/166773` |
| `buccheri1983` | Buccheri et al. (1983), *Search for pulsed gamma-ray emission from selected COS-B sources* | not registered |
| `burstqpo_software` | BurstQPO software implementation | repository URL in metadata |
| `kerr2011` | Kerr (2011), *Improving sensitivity to weak pulsations with photon probability weighting* | `10.1088/0004-637X/732/1/38` |
| `norris1996` | Norris et al. (1996), *Attributes of Pulses in Long Bright Gamma-Ray Bursts* | `10.1086/176902` |
| `vaughan2005` | Vaughan (2005), *A simple test for periodic signals in red noise* | `10.1051/0004-6361:20041453` |
| `vaughan2010` | Vaughan (2010), *A Bayesian test for periodic signals in red noise* | `10.1111/j.1365-2966.2009.15868.x` |
| `huppenkothen2013` | Huppenkothen et al. (2013), *Quasi-periodic oscillations and broadband variability in short magnetar bursts* | `10.1088/0004-637X/768/1/87` |
| `hubner2022_apjs` | Hübner et al. (2022), *Pitfalls of Periodograms* | `10.3847/1538-4365/ac49ec` |
| `hubner2022_apj` | Hübner et al. (2022), *Searching for Quasi-periodic Oscillations in Astrophysical Transients Using Gaussian Processes* | `10.3847/1538-4357/ac7959` |
| `foremanmackey2013` | Foreman-Mackey et al. (2013), *emcee: The MCMC Hammer* | `10.1086/670067` |
| `foremanmackey2017` | Foreman-Mackey et al. (2017), *Fast and scalable Gaussian process modeling* | `10.3847/1538-3881/aa9332` |
| `skilling2006` | Skilling (2006), *Nested sampling for general Bayesian computation* | `10.1214/06-BA127` |
| `speagle2020` | Speagle (2020), *dynesty* | `10.1093/mnras/staa278` |
| `phipson2010` | Phipson & Smyth (2010), *Permutation p-values should never be zero* | `10.2202/1544-6115.1585` |

### 2.3 所有函数的共同约定

| 约定 | 说明 |
| --- | --- |
| `time` | 一维、有限的浮点数组。单位由用户决定，秒、天等都可以，但必须与频率或周期一致。 |
| `values` / `counts` | 与 `time` 等长的一维观测数组。周期搜索通常会删除 `time` 或 `values` 中的非有限行。 |
| `errors` / `uncertainty` | 一维正数测量误差。GP、GLSP、WWZ 和显著性模拟要求严格为正；不传入 WWZ 的 `uncertainty` 时不做测量误差加权。 |
| 频率 | `f` 的单位是 `1 / time_unit`。若 `time` 用秒，频率就是 Hz；若 `time` 用天，频率就是 day⁻¹。 |
| 周期 | `period = 1 / frequency`，单位与 `time` 相同。 |
| 输出文件 | `save_npz("name")` 会自动使用 `name.npz`；父目录不存在时会自动创建。 |
| 数组顺序 | LSP、WWZ、Jurkevich、Z2n 会把时间/频率/周期按升序整理；DCF 要求整理后时间严格递增。 |
| 异常 | 输入形状、有限性、正值条件不满足时通常抛出 `ValueError`；对象类型错误通常抛出 `TypeError`。 |

**输入清洁的实际建议：** 库会删除时间和值同时有限性不满足的行，但不会替用户判断异常值、背景跃迁、曝光缺口或重复时间是否具有物理意义。建议在调用前保存原始数组的行数、删除掩码和筛选条件；若手工删除行，也要对 `errors`、能段标签和事件权重使用同一掩码。排序是稳定排序，但排序不会合并重复时间点；重复点在 LSP/WWZ 中可能仍然有效，在 DCF 中则会触发严格递增检查。

**数值和内存：** 周期图主要占用 `O(N_f)` 数组，WWZ 的 `power`、`amplitude` 和 `n_eff` 共同占用 `O(N_tau N_f)` 内存；GP likelihood 每次需要 `N×N` 协方差和 dense Cholesky，时间复杂度约为 `O(N^3)`、内存约为 `O(N^2)`。长光变曲线应先降采样或分段验证，确认方法和网格后再提高分辨率。

## 3. 第一个完整例子：Lomb-Scargle

下面的例子生成一个频率为 1.5 Hz 的非均匀采样信号。给出误差后，`mode="auto"` 会选择广义 Lomb-Scargle（GLSP）。

```python
import numpy as np
from burstqpo import lomb_scargle

rng = np.random.default_rng(42)
time = np.sort(rng.uniform(0.0, 20.0, 500))
uncertainty = 0.45 + 0.2 * rng.random(time.size)
values = 3.0 * np.sin(2.0 * np.pi * 1.5 * time)
values += rng.normal(0.0, uncertainty)

result = lomb_scargle(
    time, values, uncertainty=uncertainty,
    frequency_min=0.1, frequency_max=5.0, frequency_step=0.002,
    mode="auto", time_unit="s",
)

peak = result.find_peaks(top_n=1)[0]
print(result.mode)                  # glsp
print(peak["frequency"], peak["period"])
result.plot_lomb_scargle(show_peaks=True, save_path="lsp.png")
```

![广义 Lomb-Scargle 示例](figures/lomb_scargle_example.png)

图中的蓝线是功率谱，红色虚线是 `show_peaks=True` 标出的候选峰。峰的误差来自局部高斯拟合宽度，适合描述网格上的峰宽，不等价于完整的噪声后验区间。

## 4. 周期搜索函数

### 4.1 `lomb_scargle`、`lsp`、`compute_lomb_scargle`、`compute_lsp`

四个名称指向同一个函数：

```python
lomb_scargle(
    time, values, uncertainty=None, *,
    frequencies=None,
    frequency_min=None, frequency_max=None, frequency_step=None,
    divide_freq_step=10.0,
    mode="auto", fit_mean=True, center_data=True,
    normalization="standard", time_unit="unknown",
)
```

参数：

| 参数 | 类型/默认值 | 用途 |
| --- | --- | --- |
| `time` | array-like | 观测时间，一维。非有限行会和对应观测一起删除，最后按时间升序排列。至少需要 3 个有限点。 |
| `values` | array-like | 光变曲线值，与 `time` 等长。 |
| `uncertainty` | `None` | 每个观测的 1-sigma 误差。给出并且所有值有限、严格大于 0 时才能做 GLSP。 |
| `frequencies` | 一维数组或 `None` | 自定义严格递增的正频率网格。使用它时不能同时给 `frequency_min/max/step`。 |
| `frequency_min` | 浮点数或 `None` | 自动网格下限。省略时为 `1 / (最大时间 - 最小时间)`。 |
| `frequency_max` | 浮点数或 `None` | 自动网格上限。省略时约为 `frequency_min * n_observation / 2`。 |
| `frequency_step` | 浮点数或 `None` | 自动网格步长。省略时使用 `frequency_min / divide_freq_step`。 |
| `divide_freq_step` | 正数，默认 `10.0` | 只有 `frequency_step=None` 时生效；值越大，网格越密。 |
| `mode` | `"auto"`、`"lsp"`、`"glsp"` | `auto` 根据误差是否有效自动选择；强制 `glsp` 时误差无效会抛出 `ValueError`。 |
| `fit_mean` | 布尔值，默认 `True` | 是否在 Astropy LombScargle 中拟合常数均值项。 |
| `center_data` | 布尔值，默认 `True` | 是否先对数据中心化，直接传给 Astropy。 |
| `normalization` | 字符串，默认 `"standard"` | Astropy 支持的功率归一化名称，例如 `"standard"`、`"model"`、`"log"`、`"psd"`。 |
| `time_unit` | 字符串，默认 `"unknown"` | 仅用于结果元数据和图表语义，不会自动换算单位。 |

返回 `LombScargleResult`，主要字段为 `time`、`values`、`frequency`、`power`、`mode`、`uncertainty` 和网格元数据。`result.is_generalized` 可快速判断是否为 GLSP。

**如何选择网格：** 如果你已知道要搜索的频率范围，显式给 `frequency_min/max/step`，这样不同数据或不同假设之间可复现地使用同一网格。若传 `frequencies`，它必须严格递增、正且无 NaN。

`frequency_step` 是数值评估间隔，不是统计意义上的“频率误差”。步长至少应明显小于预期峰宽（通常小于观测基线倒数的几分之一），但过密网格会增加多重试验和计算时��。若要比较两次分析的峰高，必须保持 `normalization`、`fit_mean`、`center_data`、频率网格和缺失值处理一致；不同归一化下的 power 数值不能直接比较。

### 4.2 `wwz` 和 `compute_wwz`

`compute_wwz` 是 `wwz` 的兼容别名。

```python
wwz(
    time, values, frequencies=None, *,
    uncertainty=None, frequency_parameters=None,
    tau=None, tau_number=1000, c=0.0125,
    time_unit="unknown",
)
```

参数：

| 参数 | 类型/默认值 | 用途 |
| --- | --- | --- |
| `time`、`values` | 一维数组 | 至少 4 个有限观测；按时间升序整理。 |
| `frequencies` | 一维正数组 | 频率网格。必须和 `frequency_parameters` 二选一。 |
| `uncertainty` | `None` | `None` 或与数据等长的有限严格正数数组。传入后按 `1 / uncertainty**2` 乘到 Foster 局部时间权重中，并参与 `n_eff` 和局部拟合；省略时不做测量误差加权。 |
| `frequency_parameters` | `(fmin, fmax, step)` | 不想手工创建网格时使用；要求 `0 < fmin <= fmax` 且 `step > 0`。 |
| `tau` | 一维数组或 `None` | 自定义时间中心网格。省略时在数据时间范围内生成 `tau_number` 个等间隔点。 |
| `tau_number` | 正整数，默认 `1000` | 仅在 `tau=None` 时生效；决定时频图的时间分辨率。 |
| `c` | 正数，默认 `0.0125` | WWZ 时间局部化参数。增大它会让权重随时间距离衰减更快，局部性增强但有效样本数下降。 |
| `time_unit` | 字符串 | 记录时间单位，不做自动换算。 |

返回 `WWZResult`。`power` 形状为 `(len(tau), len(frequency))`；`coi` 形状为 `(2, len(frequency))`，两行分别是 COI 左右边界；`n_eff` 是局部有效样本数，`amplitude` 是局部正弦拟合振幅，`p_max` 是 $π\sqrt{c}\,T$ 形式的参考量。

注意：`tau` 会和内部时间起点一起处理，返回结果会恢复到调用者的时间坐标。输入时间和频率仍然必须使用一致单位。

![WWZ 时频图示例](figures/wwz_example.png)

图中的彩色区域是时间-频率功率，顶部是光变曲线，右侧是对时间投影后的平均功率。靠近边缘的区域受 COI 影响，不能像中间区域一样直接解释。

WWZ 的 `n_eff` 不是原始观测数，而是局部权重平方和定义的有效样本数；在边缘或高频处它可能很小。使用 `mask_coi=True` 只影响绘图显示，不会修改结果对象中的 `power`。如果需要发表图，建议同时保存未遮罩的 NPZ 和标注 COI 的 PNG，避免只留下无法复核的色彩图。

### 4.3 `project_wwz`

```python
project_wwz(power, tau, frequency, c=0.0125, use_coi=True, time_bounds=None)
```

| 参数 | 用途 |
| --- | --- |
| `power` | WWZ 功率矩阵，形状必须为 `(len(tau), len(frequency))`。 |
| `tau` | 时间中心数组。 |
| `frequency` | 频率数组。 |
| `c` | 与计算 WWZ 时相同的局部化参数；`use_coi=True` 时用于计算边界。 |
| `use_coi` | 为 `True` 时，COI 外的功率不参与均值；为 `False` 时只排除非法频率。 |
| `time_bounds` | `None` 或 `(start, end)`。指定观测起止时间来计算 COI；省略时为兼容旧逻辑使用 `tau` 的起止时间。 |

返回长度为 `len(frequency)` 的一维数组。每个元素是该频率在有效时间点上的平均 WWZ 功率；如果这一列没有有效点，则是 `NaN`。`time_bounds=None` 时为兼容旧行为使用 `tau` 的最小/最大值；`WWZResult.project()`、`find_wwz_peaks()` 和绘图内部使用原始观测时间边界，即使自定义 `tau` 只覆盖部分观测区间也不会改变物理 COI。手工调用时要保证 `c` 和生成矩阵时使用的 `c` 一致。

### 4.4 `jurkevich` 和 `compute_jurkevich`

```python
jurkevich(time, values, periods, *, m=10, time_unit="unknown")
```

`compute_jurkevich` 是别名。参数：

| 参数 | 用途 |
| --- | --- |
| `time`、`values` | 至少 3 个有限观测，按时间升序排列。 |
| `periods` | 严格递增的正周期网格，不能为 `None`。 |
| `m` | 相位分箱数，必须是大于等于 2 的整数。分箱过少会丢失形状，过多会产生很多单点箱。 |
| `time_unit` | 周期单位的说明字符串。 |

输出 `JurkevichResult`，其中 `v_norm` 是相位内方差与总方差的归一化比值。与 LSP 相反，**越小越像周期**；库在 `find_peaks` 中用 `1 - v_norm` 转成“越大越强”的内部 score。若输入值方差为零会抛出 `ValueError`。

`m` 决定相位折叠后的分箱数，不是时间 bin 数。对于观测点很少的曲线，增大 `m` 会产生大量空箱或单点箱，使方差估计变得离散；应检查不同 `m` 和不同周期网格下候选是否稳定。Jurkevich 的低谷可能来自趋势、谐波或采样别名，因此应与 LSP/WWZ 和模拟结果交叉验证。

### 4.5 `dcf` 和 `compute_dcf`

```python
dcf(time, values, delta_tau, c, max_tau, *, time_unit="unknown")
```

`compute_dcf` 是别名。这是单条不均匀采样序列的 Edelson-Krolik 离散自相关函数，不是两条序列之间的 cross-DCF。

| 参数 | 用途 |
| --- | --- |
| `time`、`values` | 至少 3 个有限观测；时间排序后必须严格递增；值的样本标准差必须大于 0。 |
| `delta_tau` | 输出 lag 网格步长，必须为正。 |
| `c` | 每个 lag 中心使用的 bin 宽度，必须为正。它不是 WWZ 的 `c`，两者含义不同。 |
| `max_tau` | 最大非负 lag，允许为 0。输出网格从 0 开始，以 `delta_tau` 递增。 |
| `time_unit` | lag 的单位说明。 |

返回 `DCFResult`：`lag`、`correlation`、`error` 和 `pair_count` 都与 lag 网格等长。`error` 按 Edelson & Krolik (1988) 的均值标准误计算：`sqrt(sum((UDCF_i - DCF)^2) / (M * (M - 1)))`，其中 `M` 是该 bin 的 pair 数。没有足够配对的 bin 会得到 `NaN`；不要先把 NaN 当作零再找峰。

![DCF 示例](figures/dcf_example.png)

### 4.7 `hht` 和 `phht`

HHT 适用于**均匀采样**的一维非线性、非平稳序列。它先进行模态分解，再对每个 IMF 使用解析信号计算瞬时振幅和瞬时频率。`hht` 的 `decomposition` 可以选择经典 EMD 或自适应噪声 CEEMDAN：

```python
hht(
    time, values, *, decomposition="emd", max_imfs=None,
    max_siftings=100, sift_sd_threshold=0.2, ensemble_size=100,
    noise_scale=0.01, frequency_bins=None, random_state=None,
    time_unit="unknown",
)
```

`time` 和 `values` 必须是一维、有限、等长数组；有限行会稳定排序，但时间间隔必须相等。`decomposition` 只能是 `"emd"` 或 `"ceemdan"`。实际分解由 `EMD-signal` 包提供的 PyEMD `EMD` 和 `CEEMDAN` 引擎执行。PyEMD 返回的 IMF 与 residue 会被明确分开，只有 IMF 进入 Hilbert 分析，重构恒等式为 `values == imfs.sum(axis=0) + residual`。`max_imfs=None` 让引擎自动停止；`max_siftings` 传给 PyEMD 的单个 IMF 最大筛分次数；`sift_sd_threshold` 传给 PyEMD 的标准差停止阈值。选择 CEEMDAN 时，`ensemble_size` 是噪声实现数，`noise_scale` 对应 PyEMD 的 `epsilon`，表示相对于输入尺度的噪声幅度，默认值为 `0.01`。过大的噪声幅度会让白噪声主导第一阶 IMF，导致低频真实振荡被推迟到后阶 IMF，这属于 CEEMDAN 的参数效应，不应通过绘图或重排 IMF 掩盖；应结合采样率和目标振荡尺度检查 IMF 与 residual。`random_state` 控制传给 PyEMD 的随机种子。`frequency_bins` 是非负且严格递增的频率中心；省略时使用覆盖 Nyquist 范围的自动频率网格（最多 512 个 bin）。瞬时频率为负的样本不会进入 Hilbert 谱，自动频率网格也不会因边缘瞬时频率过冲而扩展到 Nyquist 以上。增加 bin 数可减少谱图分箱块状感，但不会增加原始采样提供的物理信息。频率单位是 `1 / time_unit`。Hilbert 阶段对每个 IMF 计算解析信号 `z(t)=x(t)+iH{x(t)}`、振幅 `|z(t)|`、展开相位和 `d phase / (2π dt)`。对 `sin(2π f t)` 的中间采样点应恢复 `f`，但边缘点和低振幅点不具有同等可靠性。

`phht` 固定使用 Yan et al. (2024) 描述的参数优化 CEEMDAN：每个分解阶段在候选噪声幅度中选择使 IMF 之间正交性指标最小的结果，并过滤有效振幅区内负瞬时频率过多的候选：

```python
phht(
    time, values, *, ensemble_size=100, noise_scales=None,
    noise_scale_min=0.001, noise_scale_max=0.02, noise_scale_count=8,
    max_imfs=None, max_siftings=100, delta_small=0.05,
    delta_large=0.5, delta_fraction=0.95,
    negative_frequency_fraction=0.05, frequency_bins=None,
    random_state=None, time_unit="unknown",
)
```

`noise_scales` 传入至少两个严格递增的非负候选值；省略时使用 `noise_scale_min`、`noise_scale_max` 和 `noise_scale_count` 生成等间距网格，默认范围为 `0.001` 到 `0.02`。每个候选值由 PyEMD CEEMDAN 引擎重新分解当前残差并提取首个 IMF，再按已提取 IMF 之间的整体正交性和有效振幅区内的负频率比例选择，residue 不参与 Hilbert 分析或正交性计算。过大的候选噪声幅度可能使白噪声主导第一阶 IMF，默认网格因此覆盖较低幅度；不同数据仍应检查分解结果。`delta_small`、`delta_large` 和 `delta_fraction` 为兼容保留参数，当前 PyEMD 引擎使用 `max_siftings` 和 `sift_sd_threshold` 控制筛分停止，传入非默认值会发出弃用提示。论文给出了正交性公式和筛分阈值，但没有规定唯一的噪声网格搜索器，也没有把“偶发时频特征”形式化为自动判据。因此本实现把候选网格、负频率比例和随机种子显式暴露，保证结果可复现；不能把某个默认网格解释成论文唯一标准。

两个函数都返回 `HHTResult`，字段如下：

| 字段 | 含义 |
| --- | --- |
| `time`, `values` | 清洁并排序后的输入序列 |
| `imfs` | IMF 数组，形状 `(n_imfs, n_time)` |
| `residual` | 残差，满足 `values = imfs.sum(axis=0) + residual` |
| `instantaneous_amplitude` | 每个 IMF 的 Hilbert 振幅，形状 `(n_imfs, n_time)` |
| `instantaneous_frequency` | 每个 IMF 的瞬时频率，单位为 `1 / time_unit` |
| `time_unit`, `frequency_unit` | 输入时间单位和对应的频率单位；秒对应 Hz，毫秒对应 kHz，其他单位以 `1/<time_unit>` 表示 |
| `frequency`, `hilbert_spectrum` | 频率中心和按振幅加权的谱，形状分别为 `(n_frequency,)`、`(n_frequency, n_time)` |
| `marginal_spectrum` | 对时间平均后的 Hilbert 谱 |
| `method`, `decomposition` | `"hht"`/`"phht"` 和 `"emd"`/`"ceemdan"` |
| `orthogonality`, `pairwise_orthogonality` | 只基于 IMF 的整体和相邻分量正交性指标，不包含 residue |
| `noise_amplitudes`, `ensemble_size` | CEEMDAN/PHHT 的噪声幅度和集成规模 |

`HHTResult.n_imfs`、`amplitude`、`instantaneous_freq` 和 `spectrum` 是便捷别名；`HHTResults` 是 `HHTResult` 的兼容别名；`metadata` 返回可序列化的分析配置。`save_npz(path)` 和 `HHTResult.load_npz(path)` 支持压缩保存和恢复。IMF 边缘的瞬时频率容易受样条包络和 Hilbert 边界效应影响，不能把边缘尖峰直接当作物理 QPO；PHHT 的正交性较小也不能替代独立的噪声显著性检验。

绘图入口为：

```python
plot_hht(
    result, *, axes=None, save_path=None, title=None, cmap="viridis",
    figsize=(7, 5), dpi=300, show=False, imf_indices=None,
    show_residual=False, frequency_range=None,
    signal_components=None, component_labels=None,
    component_colors=None, spectrum_components=None, markers=None,
    amplitude_max=None, spectrum_facecolor="#402ca8", show_signal=False,
    frequency_scale=1.0, frequency_label=None,
)
```

默认返回 `(figure, spectrum_ax)`，只绘制一个深色背景的 Hilbert 时频面板。每个 IMF 的瞬时频率作为散点纵坐标，瞬时振幅作为颜色，低于该 IMF 峰值振幅 15% 的点会隐藏，以减弱 Hilbert 边缘效应。数据直接来自 `HHTResult.instantaneous_amplitude` 和 `HHTResult.instantaneous_frequency`，不会在默认绘图路径中重复计算。`title=None` 时使用 `HHT` 或 `PHHT`，标题写在谱面右上角；传入 `title=""` 可隐藏标题。`frequency_range=None` 自动覆盖当前所选 IMF 的非负瞬时频率范围；显式范围只改变显示。`frequency_scale` 在显示时乘到频率值上，`frequency_label` 设置纵轴文字。时间以秒采样时，直接使用 `frequency_scale=1.0` 和 `frequency_label="Frequency (Hz)"`。

传入 `show_signal=True`，或传入 `signal_components` / `show_residual=True`，会在谱面上方增加观测曲线和 IMF 分量，此时返回 `(figure, (signal_ax, spectrum_ax))`。`imf_indices` 使用从零开始的 IMF 行号；`amplitude_max` 固定颜色条上限；`spectrum_facecolor` 设置谱面背景，默认是紫蓝色 `#402ca8`。`spectrum_components` 和 `markers` 保留给旧的合成信号对照脚本，前者会对给定曲线重新计算 Hilbert 瞬时量，不能把它当作算法结果。传入 `axes` 时可以给一个谱面轴，或按 `(signal_ax, spectrum_ax)` 给两个同一 Figure 的轴。`HHTResult.plot_hht(...)` 是同一入口的便捷方法。

### 4.6 `z2n` 和 `compute_z2n`

$Z_n^2$ 面向未分箱的事件到达时刻，而不是 `(time, values)` 光变曲线：

```python
z2n(
    event_times, frequencies=None, *,
    frequency_min=None, frequency_max=None, frequency_step=None,
    n_harmonics=1, t0=None, time_unit="unknown",
)
```

| 参数 | 用途 |
| --- | --- |
| `event_times` | 一维事件时刻。非有限值会删除，至少需要 2 个有限事件；库会排序。 |
| `frequencies` | 自定义严格递增正频率网格。和三个 `frequency_*` 参数二选一。 |
| `frequency_min/max/step` | 在不传 `frequencies` 时一起提供，构造包含端点附近的等间隔网格。 |
| `n_harmonics` | 使用的谐波数，必须为正整数。固定频率的渐近自由度是 `2 * n_harmonics`。 |
| `t0` | 相位参考时刻，默认第一个事件时刻。改变它不会改变理想情况下的统计量，但会改变相位表达。 |
| `time_unit` | 事件时刻单位说明。 |

返回 `Z2nResult`，含 `statistic`、`local_pvalue`、`global_pvalues` 和估计的 `n_trials`。调用 `z2n` 会发出 `RuntimeWarning`：默认全局 p 值使用均匀相位卡方零假设、估计有效试验次数和 Sidak 校正，对一般 burst 事件序列只是近似值，不替代保留非平稳速率、曝光/GTI、背景和死时间的事件模拟。

`event_times` 的单位只通过 `time_unit` 记录，不会自动把秒转换为天；因此 `frequencies` 必须使用相同的倒数单位。`t0` 只改变相位参考，理论上不改变 `statistic`，但固定并记录它有助于复现实验。`n_harmonics>1` 能描述非正弦脉冲形状，同时增加自由度和噪声波动，不能把更高的统计量直接解释为更强的基频信号。

![Z2n 示例](figures/z2n_example.png)

## 5. 候选峰函数

### 5.1 统一的 `find_periodogram_peaks`

```python
from burstqpo.algorithms.peaks import find_periodogram_peaks

find_periodogram_peaks(
    frequency, power, *, top_n=3, min_period=0.0,
    prominence=None, distance=1, fit_width=5,
    coordinate_is_frequency=True,
)
```

这个函数是 LSP、WWZ 投影、Z2n 以及 Jurkevich 的共用实现。它使用 `scipy.signal.find_peaks` 找候选，再用局部高斯曲线拟合峰中心和宽度。

| 参数 | 用途 |
| --- | --- |
| `frequency` | 实际上是横坐标数组；当 `coordinate_is_frequency=False` 时也可以是周期或 lag。必须严格递增。 |
| `power` | 与横坐标同长的一维 score；NaN 会被跳过。 |
| `top_n` | 返回的最多候选数，正整数，按 score 从大到小排序。 |
| `min_period` | 周期下限过滤。频率坐标时过滤 `1 / frequency < min_period`；周期坐标时过滤坐标本身小于该值。 |
| `prominence` | 峰突出度。省略时使用约为最大有限 score 的 5% 的下限；数据尺度很特殊时应显式给值。 |
| `distance` | 两个离散峰至少相隔多少个网格点，正整数。 |
| `fit_width` | 峰中心左右各取多少个点进行高斯拟合，正整数；点太少或拟合失败时回退到网格值和网格步长。 |
| `coordinate_is_frequency` | `True` 时按频率处理并计算倒数周期；`False` 时按普通递增坐标处理。 |

基础返回字典包含：

```python
{
    "frequency": ...,      # 拟合后的中心；普通坐标时仍使用这个键保存中心
    "frequency_err": ...,  # 高斯 sigma 或网格步长
    "period": ...,         # 1 / frequency
    "period_err": ...,
    "power": ...,           # 原始峰处的 score
    "index": ...,           # 原始数组中的整数下标
}
```

名称保留是为了让不同周期图可以共用代码；DCF 和 Jurkevich 会补充自己的语义字段。峰值误差是“峰形/网格误差”，不是完整统计显著性，也不是仪器测量误差。

峰检测先在离散网格上找局部极大值，再对邻域做高斯拟合。拟合失败、峰靠近边界或有效点少时会回退到网格中心和中位步长；因此应同时报告 `index`、原始 `power` 和网格步长。`prominence`、`distance` 和 `fit_width` 改变的是候选定义，任何一次改变都应在 H0 模拟中同步改变。

### 5.2 各结果对象的 `find_peaks`

```python
lsp_result.find_peaks(top_n=3, min_period=0.0, prominence=None,
                      distance=1, fit_width=5)
wwz_result.find_peaks(use_coi=True, top_n=3, min_period=0.0,
                      prominence=None, distance=1, fit_width=5)
jurkevich_result.find_peaks(top_n=3, min_period=0.0, prominence=None,
                            distance=1, fit_width=5)
dcf_result.find_peaks(top_n=3, min_period=0.0, prominence=None, distance=1)
z2n_result.find_peaks(top_n=3, min_period=0.0, prominence=None,
                      distance=1, fit_width=5)
```

- `WWZResult.find_peaks` 的 `use_coi=True` 会先排除 COI 外的时间点。
- `JurkevichResult.find_peaks` 寻找低 `v_norm` 对应的高 `1-v_norm` 候选。
- `DCFResult.find_peaks` 只返回正相关峰，并同时返回 `fwhm` 和 `hwhm`。兼容字段 `lag_err`/`period_err` 保留为 HWHM；它们是峰宽描述，不是 1-sigma 参数不确定度。单网格点峰使用 `fwhm=2*delta_tau`、`hwhm=delta_tau`；它没有 `fit_width` 参数。
- `Z2nResult.find_peaks` 在基础字段上增加 `local_pvalue` 和 `global_pvalue`。

## 6. 结果对象：字段、属性和保存

结果类使用 `@dataclass(frozen=True)`，不能重新给字段赋值；数组内容最好视为只读。`WWZResults`、`LombScargleResults`、`JurkevichResults`、`DCFResults`、`Z2nResults` 和 `MCMCResults` 都是对应单数结果类的兼容别名。

不可变 dataclass 只保证不能把 `result.frequency` 重新绑定为另一对象；NumPy 数组本身仍可能被用户原地修改。为了避免后续绘图和保存出现隐蔽差异，建议把结果数组当作只读副本，或在分析脚本中使用 `np.array(array, copy=True)`。`metadata` 是轻量字典，不包含大矩阵；需要完整复现时必须同时保存 NPZ。

结果对象的 `find_peaks`、各方法的绘图以及 MCMC/Nested 的 `plot_corner`、`plot_fit` 和 `gp_predict_component` 便捷入口都使用显式参数签名。IDE 悬停时会显示每个可调参数及其默认值，参数说明与同名底层函数保持一致。

### 6.1 `WWZResult`

主要字段：

| 字段 | 内容 |
| --- | --- |
| `tau` | 时间中心网格，一维。 |
| `frequency` | 频率网格，一维。 |
| `power` | WWZ 功率矩阵，形状 `(len(tau), len(frequency))`。 |
| `coi` | COI 边界，形状 `(2, len(frequency))`。 |
| `p_max` | 参考最大有效周期数尺度。 |
| `amplitude` | 局部正弦拟合振幅矩阵。 |
| `n_eff` | 局部有效样本数矩阵。 |
| `c` | `_c` 的只读别名，局部化参数。 |
| `time`、`values`、`uncertainty` | 当前版本保存的原始清洁数据，供 `show_light_curve` 使用。旧文件可能为空。 |

常用属性和方法：

| 调用 | 得到什么 |
| --- | --- |
| `result.period` | `1 / frequency`。 |
| `result.wwz`、`result.Z` | `power` 的兼容别名。 |
| `result.z_projection` | `project(use_coi=True)` 的快捷属性。 |
| `result.project(use_coi=True)` | 一维频率投影。 |
| `result.find_peaks(...)` | 频率候选列表。 |
| `result.plot_wwz(...)` | 绘图返回值，见第 12.3 节。 |
| `result.metadata` | 不含大数组的参数字典。 |
| `result.save_npz(path)` | 压缩 NPZ 路径。 |
| `WWZResult.load_npz(path)` | 新的结果对象。缺少必需字段会报错。 |

### 6.2 `LombScargleResult`

字段包括 `time`、`values`、`frequency`、`power`、`mode`、`uncertainty`、`time_unit`、`time_origin`、`frequency_min`、`frequency_max`、`frequency_step`、`divide_freq_step`、`normalization` 和 `fit_mean`。

| 调用 | 得到什么 |
| --- | --- |
| `period` | 频率倒数数组。 |
| `is_generalized` | `mode == "glsp"` 的布尔值。 |
| `metadata` | 搜索模式、网格、归一化和观测数。 |
| `find_peaks(...)` | LSP/GLSP 候选列表。 |
| `plot_lomb_scargle(...)` | `(figure, axis)`。 |
| `save_npz` / `load_npz` | 压缩保存和恢复。 |

### 6.3 `JurkevichResult`

字段包括 `time`、`values`、`period`、`v_norm`、`m`、`time_unit`、`time_origin`、`period_min`、`period_max`、`period_step`、`n_observations` 和 `total_variance`。

- `statistic` 是 `v_norm` 的别名。
- `score` 是 `1 - v_norm`，用于统一的“越大越强”峰搜索。
- `find_peaks` 返回字段 `period`、`period_err`、`v_norm`、`statistic`、`power`、`score` 和基础频率兼容字段。
- `plot_jurkevich` 返回 `(figure, axis)`。
- `metadata`、`save_npz`、`load_npz` 用法与其他结果对象一致。

### 6.4 `DCFResult`

字段包括 `time`、`values`、`lag`、`correlation`、`error`、`pair_count`、`delta_tau`、`c`、`max_tau`、`time_unit`、`time_origin`、`n_observations` 和 `sample_std`。

- `tau` 是 `lag` 的别名；`dcf` 是 `correlation` 的别名。
- `find_peaks` 返回 `lag`、`period`、`correlation`、`power`、`index`、`fwhm` 和 `hwhm`；兼容字段 `lag_err`/`period_err` 等于 `hwhm`。
- `plot_dcf` 返回 `(figure, axis)`，会同时画点误差条和连接线。

### 6.5 `Z2nResult`

字段包括 `event_times`、`frequency`、`statistic`、`n_harmonics`、`time_origin`、`time_unit`、`frequency_min`、`frequency_max`、`frequency_step`、`n_events`、`local_pvalue`、`global_pvalues` 和 `n_trials`。

| 调用 | 说明 |
| --- | --- |
| `z2n` | `statistic` 的别名。 |
| `period` | 频率倒数。 |
| `global_pvalue()` | 返回计算时使用的全局 p 值数组。 |
| `global_pvalue(n_trials=100)` | 不改变统计量，临时使用新试验次数做 Sidak 校正。 |
| `z_local_threshold(alpha="0.1%")` | 固定频率的 $Z_n^2$ 阈值。 |
| `z_global_threshold(alpha="0.1%", n_trials=None)` | 按有效试验次数校正后的阈值。 |
| `z2n_local_threshold`、`z2n_global_threshold` | 上面两个方法的兼容别名。 |

## 7. Z2n 的 p 值和阈值工具

### 7.1 `z2n_single_pvalue(z_value, n_harmonics=1)`

在均匀相位零假设下计算固定频率的右尾概率：

```python
from burstqpo.algorithms.z2n import z2n_single_pvalue

p = z2n_single_pvalue(25.0, n_harmonics=2)
array_p = z2n_single_pvalue([10.0, 20.0, 30.0], n_harmonics=1)
```

`z_value` 可以是标量或数组，必须有限且非负；`n_harmonics` 必须是正整数。返回值保持标量或数组形状。它只表达“一个预先指定的频率点”的尾概率，不包含扫频试验次数。

### 7.2 `global_pvalue_from_trials(p_single, n_trials)`

```python
from burstqpo.algorithms.z2n import global_pvalue_from_trials

p_global = global_pvalue_from_trials(p_single=0.001, n_trials=100)
```

`p_single` 必须在 `[0, 1]` 内，`n_trials` 必须有限且至少为 1。计算的是

```text
p_global = 1 - (1 - p_single) ** n_trials
```

函数内部使用稳定的 `log1p/expm1` 形式并把结果裁剪到 `[0, 1]`。

### 7.3 `z2n_local_threshold(alpha="0.1%", n_harmonics=1)`

`alpha` 是右尾概率，可以写成 `"0.1%"` 或 `0.001`。返回满足 `P(Z²_n >= threshold) = alpha` 的固定频率阈值。`alpha` 必须严格在 0 和 1 之间。

### 7.4 `z2n_global_threshold(alpha="0.1%", n_harmonics=1, n_trials=1)`

先把全局目标概率反解为每次试验的局部概率，再计算卡方分位点。`n_trials=1` 时与局部阈值相同；试验次数越多，同样的全局 alpha 对应的阈值越高。

### 7.5 `estimate_z2n_trials(event_times, frequencies)`

该函数给出粗略有效试验次数：时间跨度为 `T` 时独立 Fourier 间隔约为 `1/T`，网格步长为 `df` 时过采样因子约为 `1/(df*T)`，最后把网格点数除以过采样因子并限制在 `[1, len(frequencies)]`。

```python
from burstqpo.algorithms.z2n import estimate_z2n_trials

n_eff = estimate_z2n_trials(events, frequencies)
```

这不是对任意曝光窗都可靠的独立试验数估计。存在缺口、死时间、非平稳背景或复杂预处理时，应使用事件级 Monte Carlo。

## 8. 均值模型：FRED、ERCOD、高斯和背景

### 8.1 直接模型函数

这些函数接受完整参数向量，不做参数索引绑定。

```python
from burstqpo.models import (
    ercod_model, fred_model,
    constant_background_model, linear_background_model,
    polynomial_background_model,
)

time = np.linspace(-1.0, 3.0, 100)
fred_values = fred_model(time, [3.0, 0.2, 0.1, 0.5, 2.0])
ercod_values = ercod_model(time, [3.0, 0.2, 0.1, 0.5, 2.0, 2.0])
constant = constant_background_model(time, [0.4])
linear = linear_background_model(time, [0.4, 0.02], time_origin=0.0)
quadratic = polynomial_background_model(time, [0.4, 0.02, -0.01], time_origin=0.0)
```

| 函数 | `theta` 参数顺序 | 输出 |
| --- | --- | --- |
| `fred_model(time, theta)` | `(amplitude, t_max, sigma_1, sigma_2, nu)` | 背景无关 FRED 脉冲数组。`sigma_1/2` 是峰前/峰后尺度。 |
| `ercod_model(time, theta)` | `(amplitude, t_max, sigma_1, sigma_2, nu, t_cut)` | 在 `t_cut` 后截断的 ERCOD 脉冲数组。 |
| `constant_background_model(time, theta)` | `(level,)` | 与 time 同形状的常数数组。 |
| `linear_background_model(time, theta, time_origin=0.0)` | `(intercept, slope)` | `intercept + slope * (time - time_origin)`。 |
| `polynomial_background_model(time, theta, time_origin=0.0)` | `(c0, c1, ..., cn)` | `c0 + c1*dt + ... + cn*dt**n`，系数按升幂排列。 |

模型返回的数组必须能与 `time` 形状一致。物理边界（振幅、尺度、截断时间等）应由先验负责；模型函数本身不会替用户做科学上的边界选择。

### 8.2 参数索引工厂

MCMC 的 `theta` 通常同时包含脉冲、背景和核参数。工厂函数让每个组件读取全局向量的指定位置：

```python
from burstqpo.models import (
    add_mean_models, constant_background, ercod, fred,
    linear_background, polynomial_background,
)

mean = add_mean_models(
    fred(parameter_indices=(0, 1, 2, 3, 4)),
    constant_background(parameter_index=5),
)
```

| 函数 | 参数 | 说明 |
| --- | --- | --- |
| `fred_function(parameter_indices=(0,1,2,3,4))` | 5 个唯一非负下标 | 返回读取这 5 个位置的 FRED callable；旧名 `fred` 保留为兼容别名。 |
| `ercod_function(parameter_indices=(0,1,2,3,4,5))` | 6 个唯一非负下标 | 返回 ERCOD callable；旧名 `ercod` 保留为兼容别名。 |
| `constant_background_function(parameter_index)` | 1 个下标 | 返回常数背景 callable；旧名 `constant_background` 保留为兼容别名。 |
| `linear_background_function(parameter_indices, time_origin=0.0)` | 2 个下标 | 返回线性背景 callable；旧名 `linear_background` 保留为兼容别名。 |
| `polynomial_background_function(parameter_indices, time_origin=0.0)` | 至少 1 个下标 | 返回多项式背景 callable；旧名 `polynomial_background` 保留为兼容别名。 |
| `add_mean_models(*models)` | 一个或多个 callable | 按顺序相加，并要求每个组件输出可广播到 time 的形状。 |

索引重复、为负数或超出 `theta` 会抛出 `ValueError`。组合模型的 `.metadata` 会记录每个组件和索引，供 NPZ 恢复。

### 8.2.1 按阶数命名的背景模型

背景模型也提供统一的数字命名：`background_0_model` 是零阶常数，
`background_1_model` 是一阶线性，`background_2_model` 是二阶，
`background_3_model` 是三阶。对应的 `background_0_function`、
`background_1_function`、`background_2_function`、`background_3_function`
返回绑定全局 `theta` 的 callable；它们都接受升幂系数 `(c0, c1, ..., cn)`。
例如 `background_2_model(time, [c0, c1, c2], time_origin=0)` 返回
`c0+c1*time+c2*time**2`。也可使用通用 `background_function(degree,
parameter_indices, time_origin=0.0)` 创建任意阶数。旧的
`constant_background_*`、`linear_background_*` 和 `polynomial_background_*`
名称继续保留为兼容别名。数字命名的目的，是让模型阶数直接出现在函数名中，
避免仅凭 “linear/polynomial” 猜测参数数量。

### 8.3 一维高斯与多分量求值

精确签名：`gaussian_model(time, theta)` 和 `gaussian(parameter_indices=(0, 1, 2))`。
两者可从 `burstqpo.models`、顶层 `burstqpo` 及兼容模块 `burstqpo.mean_model` 导入。

高斯公式为 `A * exp(-0.5 * ((time - center) / sigma)**2)`，不含背景。
`theta=(amplitude, center, sigma)` 必须为形状 `(3,)` 的有限实数序列，无默认值。
`amplitude` 是峰高（与观测量同单位），不是面积；面积为 `A*sigma*sqrt(2*pi)`。
`center` 和 `sigma` 与 time 同单位，`sigma>0`，半高全宽为
`2*sqrt(2*log(2))*sigma ≈ 2.35482*sigma`。允许负振幅表示凹陷；正脉冲应在先验中限制 `A>0`。
`time` 无默认值，接受有限实数标量或任意形状数组；返回同形状浮点 `numpy.ndarray`，
标量输入返回零维数组，空输入返回空数组。用于拟合时，time、counts、errors 应为同长一维数组。
参数形状错误、参数或时间非有限、sigma 非正时抛出 `ValueError`；无法转换成实数的对象可能触发 `TypeError` 或 `ValueError`。
高斯脉冲是确定性均值形状，不是归一化概率密度，也不是 Gaussian Process 核。

`gaussian_function` 不计算数据：它返回 `model(time, theta)` callable；旧名 `gaussian` 保留为兼容别名。
`parameter_indices` 按峰高、中心、宽度顺序指定三个唯一非负整数下标，默认 `(0,1,2)`；
调用时 theta 为完整一维参数向量，可含其他模型参数。下标数不是 3、重复或为负、
求值时 theta 非一维或索引越界均抛出 `ValueError`，选出的参数还需通过上面的高斯检查。
返回 callable 的 `.metadata` 为
`{"type": "mean_model", "name": "gaussian", "parameter_indices": [0,1,2]}`
（下标按实际绑定记录）；保存到后验 NPZ 后，`simulate_light_curves` 和
`calculate_significance` 可恢复单高斯及其相加组合，无需手工重新传模型。

多高斯原生复用 `add_mean_models(*models)`，无需新建一套采样器。N 个独立高斯需要
3N 个脉冲参数；常数背景再加 1 个，GP 核参数另加。不同分量可以共享下标，例如
`gaussian((0,1,2))` 和 `gaussian((3,4,2))` 共用 sigma；同一分量内不能重复下标。
分量交换会产生相同总曲线，拟合时可给不同中心设互不重叠的物理区间以固定标识，
或给 MCMC 加中心排序约束。联合约束不能直接用于需要归一化 prior_transform 的 nested sampling；
详见第 9 章。重叠峰容易造成振幅和宽度退化；增加峰数不自动证明新增物理成分存在。

已知 theta 时直接 `gaussian_model(time, theta)` 即可，无需先拟合。
全局 theta 则用 `gaussian(indices)(time, theta)`；组合模型用 `mean(time, theta)`。
这得到确定性均值，不含随机噪声或 GP 条件预测；后者用 `gp_predictive`。
多个后验样本需逐行调用，例如 `np.stack([mean(time, row) for row in samples])`，
不能将二维 samples 直接作为一个 theta。

`fred_model` 和 `fred` 同样分工，不是重复的公式实现：
`fred_model(t, local_theta)` 直接接收 5 个 FRED 参数并求值；
`fred_function(indices)` 只创建从全局 theta 提取这 5 个参数的包装函数，再委托 `fred_model` 计算；旧名称 `fred` 是它的兼容别名。
因此 `fred_function()(t, theta5)` 与 `fred_model(t, theta5)` 相同；
若有背景或核参数，必须正确切片或使用工厂，不能把完整向量传给只解包 5 个参数的 `fred_model`。
也不要将工厂 `fred_function` 本身传为 mean_function，应传 `fred_function()` 的返回值。

### 8.4 手动添加模型及每步目的

下面以新增 `my_pulse_model` / `my_pulse` 为例。仅在自己的脚本中试验时，定义
`my_mean(time, theta)` 并传给 `mean_function` 即可，不需要修改库或注册表；
目的是把物理模型与采样器解耦。正式作为内置模型时按下面顺序操作。

1. 明确公式、局部参数顺序、单位、边界、背景是否独立和输出形状。
   **目的：** 让求值、先验和结果解释使用同一参数约定。
2. 在 `burstqpo/models.py` 添加 `my_pulse_model(time, theta)`，用 NumPy 实现公式，
   检查必要的形状/有限性/数学定义域，返回与 time 同形状的值。写清 docstring。
   可以添加 `@cited_by("burstqpo_software")`；有专门文献时先在 references.py 登记真实文献。
   **目的：** 集中保留一份公式，可独立求值、测试和引用。
3. 在同文件添加工厂 `my_pulse(parameter_indices=(0,1,2))`，先检查索引数量，
   再 `return _parameterized_model(my_pulse_model, indices, "my_pulse")`。
   这里的 3 个参数仅作示意，按实际模型调整；`indices=tuple(parameter_indices)`。
   **目的：** 复用索引校验和 metadata，让模型支持全局参数、多个分量及共享参数。
   `_parameterized_model` 是库内部助手，只建议在库内开发时使用。
4. 将两个名字加入 models.py 的 `__all__`，再更新 `burstqpo/__init__.py` 和
   `burstqpo/mean_model.py` 的导入及 `__all__`。
   **目的：** 保持规范入口、顶层入口和兼容入口一致，不需要额外安装插件。
5. 在 `burstqpo/significance.py` 导入新工厂，并在 `_mean_from_metadata` 添加
   `if name == "my_pulse": return my_pulse(indices)`；额外固定配置也需写入并恢复 metadata。
   **目的：** 后验文件只保存数据和描述，不保存 Python 闭包，必须定义恢复规则。
   未增加该分支的自定义模型应在模拟时显式传 `mean_function`。
6. 用 `add_mean_models` 组合，画出初始曲线，按全局索引设置 initial、先验、
   start_scale、parameter_names，再传给 `gp_fit` 或 `run_mcmc`。
   **目的：** 让每个参数由正确的模型读取，让采样从合法位置开始。
   普通独立误差拟合不必加 GP，可用第 19.14 节的 least_squares 或自定义 likelihood。
7. 在 tests/test_models.py 测试峰值、宽度、极限、形状、异常、索引和叠加；
   加一项 NPZ 保存加载后的自动模拟测试。
   **目的：** 验证公式正确，也验证拟合与持久化链路可用。
8. 同次更新本文第 8、18、19、20 章；新主题加入目录，高层功能变化更新 README。
   运行 `uv run python -m pytest -q`（其中包含 tests/test_documentation.py）。
   **目的：** 保证用户能查到准确接口，并防止新增能力破坏既有分析。
9. 本地使用 editable install：`python -m pip install -e .`，或在项目中用 `uv run python`。
   在正在运行的 notebook 中重启内核，并用 `import burstqpo; print(burstqpo.__file__)` 检查路径。
   **目的：** 确认加载的是修改后的源码，避免旧环境或导入缓存造成“模型不存在”。

## 9. Gaussian Process、先验和 MCMC

GP 拟合入口使用 `gp_fit` 和 `gp_compare_models`，但核构造器单独位于
`burstqpo.kernels`，这样新增核不会和采样器名称混在一起。推荐的核 API 是
`red_noise_kernels`、`qpo_kernels` 和 `sum_kernels`；条件预测仍使用
`gp_qpo_conditional`、`gp_predictive`，似然仍使用 `gp_likelihood`。

### 9.1 核函数模块：`burstqpo.kernels`

```python
from burstqpo.kernels import qpo_kernels, red_noise_kernels, sum_kernels

red = red_noise_kernels((6, 7), backend="celerite")
qpo = qpo_kernels((8, 9, 10), backend="celerite")
kernel = sum_kernels(red, qpo)
```

`red_noise_kernels(parameter_indices, *, backend="dense")` 返回指数衰减红噪声核，
`qpo_kernels(parameter_indices, *, backend="dense")` 返回指数阻尼余弦 QPO 核，
`sum_kernels(*kernels, backend=None)` 返回逐项相加的组合核。三个函数都返回
可调用对象，调用形式为 `kernel(time, theta)`；`parameter_indices` 指向
`theta` 中的对数振幅、对数衰减率（以及 QPO 的对数频率）。`backend="dense"`
返回协方差矩阵，`backend="celerite"` 返回 celerite2 项，必须交给
`gp_likelihood(..., backend="celerite")` 或 GP 预测函数处理。组合不同 backend
会抛出 `ValueError`。
顶层也提供单数拼写别名 `red_noise_kernel` 和 `qpo_kernel`，但新代码建议使用
复数形式，以便和未来的核族扩展保持一致。
`gp_red_noise`、`gp_qpo`、`gp_add_kernels`、`k_red_noise`、`k_qpo`、
`add_kernels` 和 `qpo_conditional` 仅保留在 `burstqpo.bayesian.gp` 的低层兼容
命名空间；新代码不要再从那里构造核，条件预测请使用 `gp_qpo_conditional`。

### 9.2 `red_noise_kernels(parameter_indices, *, backend="dense")`

```python
red_kernel = red_noise_kernels((6, 7), backend="dense")
covariance = red_kernel(time, theta)
```

它返回矩阵

```text
K(dt) = exp(theta[log_a]) * exp(-exp(theta[log_c]) * |dt|)
```

因此两个索引依次是 `log_amplitude` 和 `log_decay_rate`，不是线性振幅和线性衰减率。返回矩阵形状为 `(n_time, n_time)`，并带有可序列化 `.metadata`。

`backend="celerite"` 时返回 celerite2 的 `RealTerm(a, c)`，仍然使用相同的 log 参数；它不返回矩阵，只有在 `gp_likelihood(..., backend="celerite")` 或 posterior-predictive 计算时才进行递推分解。

### 9.3 `qpo_kernels(parameter_indices, *, backend="dense")`

```python
qpo_kernel = qpo_kernels((8, 9, 10))
```

返回指数阻尼余弦核：

```text
K(dt) = exp(log_a) * exp(-exp(log_c) * |dt|)
        * cos(2*pi*exp(log_f)*|dt|)
```

三个索引依次是 `log_amplitude`、`log_decay_rate` 和 `log_frequency`。由此可得 `frequency = exp(log_f)`、`damping_time = 1 / exp(log_c)`。QPO 核也会记录 `name="qpo"`，显著性流程用它拒绝把 H1 后验误当成 H0。

`backend="celerite"` 时对应 `ComplexTerm(a=exp(log_a), b=0, c=exp(log_c), d=2*pi*exp(log_f))`；因此 dense 和 celerite 不是两个不同的统计模型。

### 9.4 `sum_kernels(*kernels, backend=None)`

```python
kernel = sum_kernels(red_kernel, qpo_kernel)
```

至少需要一个 callable；每个 callable 必须返回相同形状的协方差矩阵。组合核返回逐项求和的矩阵，`.metadata` 中 `name="sum"` 并保存 `terms`。常见模型是：

```text
y = mean(theta) + red_noise(theta) + qpo(theta) + measurement_noise
```

测量误差不是核的一部分，而是在 likelihood 中加到协方差对角线。

### 9.5 `gp_qpo_conditional(...)`

`gp_qpo_conditional` 在已经拟合好的“均值 + 红噪声 + QPO + 测量噪声”模型下，计算潜在 QPO 分量在指定时间网格上的条件均值和条件协方差。它是 posterior result 的 `gp_predict_qpo` 内部逐后验样本调用的底层函数，也可以独立用于检查某一组参数。

```python
gp_qpo_conditional(
    theta, training_time, counts, errors,
    mean_function, kernel_function, qpo_kernel,
    prediction_time=None,
)
```

| 参数 | 用途 |
| --- | --- |
| `theta` | 一组完整模型参数；参数位置必须与三个模型 callable 的索引绑定一致。 |
| `training_time` | 拟合数据的一维时间数组。 |
| `counts` | 与训练时间等长的观测值。 |
| `errors` | 与训练时间等长、有限且严格为正的 1-sigma 测量误差。 |
| `mean_function` | 完整均值模型，调用形式为 `mean_function(training_time, theta)`。 |
| `kernel_function` | 完整潜在协方差，通常是 `sum_kernels(red_kernel, qpo_kernel)`，不要只传 QPO 核。 |
| `qpo_kernel` | 单独的 QPO 协方差分量，用于从总协方差中提取潜在 QPO。 |
| `prediction_time` | 预测时间网格；`None` 时使用 `training_time`。 |

返回 `(conditional_mean, conditional_covariance)`：前者形状为 `(n_prediction,)`，后者形状为 `(n_prediction, n_prediction)`。该函数返回的是单个 `theta` 条件下的潜在 QPO，不包含后验参数不确定性；要综合许多后验样本，应使用 `MCMCResult.gp_predict_qpo` 或 `NestedResult.gp_predict_qpo`。数据不是对齐的一维数组、误差非正或协方差不能 Cholesky 分解时会抛出 `ValueError`。

```python
from burstqpo.bayesian import gp_qpo_conditional
from burstqpo.kernels import qpo_kernels, red_noise_kernels, sum_kernels
from burstqpo.models import add_mean_models, constant_background, fred

mean = add_mean_models(fred((0, 1, 2, 3, 4)), constant_background(5))
red = red_noise_kernels((6, 7))
qpo = qpo_kernels((8, 9, 10))
total_kernel = sum_kernels(red, qpo)
prediction_time = np.linspace(time.min(), time.max(), 500)

qpo_mean, qpo_cov = gp_qpo_conditional(
    theta, time, counts, errors, mean, total_kernel, qpo, prediction_time
)
qpo_std = np.sqrt(np.maximum(np.diag(qpo_cov), 0.0))
```

### 9.6 `gp_likelihood(...)`

这是一个可直接传给 MCMC 或 nested sampling 的高斯过程对数似然：

```python
from burstqpo.bayesian import gp_likelihood

log_l = gp_likelihood(
    theta, time, counts, errors,
    mean_function=mean, kernel_function=kernel,
)
```

参数中的两个函数都必须接受 `(time, theta)`。`gp_log_likelihood` 是兼容别名。`backend="dense"` 使用 Cholesky 分解，`backend="celerite"` 使用 celerite2 的递推分解；两者计算的是同一个 GP likelihood。输入非法、协方差不正定或模型输出形状错误时返回 `-np.inf`，便于采样器拒绝该点。

### 9.6 `gp_fit(...)`：一次 GP 拟合

```python
from burstqpo.bayesian import gp_fit

result = gp_fit(
    time, counts, errors, prior, mean, kernel,
    sampler="nested", backend="celerite",
    sampler_config={"nlive": 500, "dlogz": 0.1},
    parameter_names=("background", "log_a_red", "log_c_red"),
    output_path="h0_nested.npz",
    progress=True,
)
```

`gp_fit` 是 GP 用户最直接的入口。`sampler` 为 `"mcmc"` 时返回 `MCMCResult`，为 `"nested"` 时返回 `NestedResult`；`backend` 为 `"dense"` 或 `"celerite"`。`progress=True` 默认显示采样进度，设为 `False` 可关闭。它只是绑定 GP likelihood 并选择底层采样器，不会额外启动另一个 GP 或采样器。

### 9.7 `gp_compare_models(...)`、`GPModelSpec`：任意数量的模型比较

`GPModelSpec` 保存一个模型的 prior、均值函数、核函数和参数名。`gp_compare_models` 对字典中的每个模型独立运行 nested sampling，并返回 `GPModelComparisonResult`。结果可通过模型名索引，并计算任意方向的 log Bayes factor。

```python
from burstqpo.bayesian import GPModelSpec, gp_compare_models

models = {
    "H0": GPModelSpec(prior_h0, mean, kernel_h0, ("background", "log_a_red")),
    "H1": GPModelSpec(prior_h1, mean, kernel_h1, h1_parameter_names),
    "H2": GPModelSpec(prior_h2, mean, kernel_h2, h2_parameter_names),
}
comparison = gp_compare_models(
    time, counts, errors, models=models,
    backend="celerite", nested_config={"nlive": 500, "dlogz": 0.1},
)
print(comparison.results["H2"].log_evidence)
print(comparison.log_bayes_factor("H2", "H0"))
print(comparison.model_probabilities())
```

`models` 也可以使用包含 `prior`、`mean`（或 `mean_function`）、`kernel`（或 `kernel_function`）和 `parameter_names` 的字典。模型名称会用于结果文件名，必须是简单的文件名。`output_policy` 为 `"prompt"` 时，已有结果会询问覆盖或输入新目录，也可使用 `"overwrite"` 或 `"error"`。输出目录包含每个模型的 NPZ 和 `gp_comparison.json`。

已有比较对象也可以调用 `comparison.save_summary(path)`，写出 `gp_comparison.json` 和紧凑的 `gp_comparison.npz` 摘要。

### 9.8 `set_prior(prior_specs, constraints=(), *, prior_transform=None)`

```python
from burstqpo.bayesian.prior import set_prior

prior = set_prior([
    ("uniform", 0.1, 8.0),
    ("normal", 0.0, 0.2),
    ("log_uniform", 1e-4, 2.0),
])
print(prior([1.0, 0.0, 0.1]))
unit_cube_theta = prior.prior_transform([0.5, 0.5, 0.5])
```

内置 `uniform`、`log_uniform` 和 `normal` 规格会自动生成精确的 `prior_transform`，可同时用于 MCMC 和 nested。自定义 prior 若用于 nested，必须通过 `prior_transform` 提供精确的 unit-cube 变换。库不会用近似变换替代它，缺少时 nested 会立即停止并提示定义 transform。

每项可以是：

| 规格 | 含义 | 边界/注意 |
| --- | --- | --- |
| `("uniform", lower, upper)` | 常数密度先验 | MCMC 检查时是开区间 `lower < x < upper`。 |
| `("log_uniform", lower, upper)` | 对数均匀先验 | `0 < lower < upper`，参数本身必须为正。 |
| `("normal", mean, sigma)` | 正态 log-density | `sigma > 0`。 |
| callable | 接收一个标量并返回布尔值或有限 log-density | `False` 或非有限值表示拒绝。 |

`constraints` 可以是一个 callable 或 callable 序列，每个约束接收完整的 `theta`。没有约束且所有项都是三元组规格时，返回的 `prior` 会附带 `prior_transform(unit_cube)`，用于 nested sampling；有联合约束时不会自动伪造变换，因为拒绝采样后的分布可能不再是声明的归一化先验。unit cube 的端点在 uniform/log-uniform 下会映射到边界，在 normal 下会映射到无穷大；手工调用变换时建议使用严格位于 0 和 1 之间的值。

### 9.9 `run_mcmc(...)`

```python
run_mcmc(
    time, counts, errors, prior, mcmc_config,
    likelihood_function, model_group=None, output_path=None,
    seed=None, model_id=None, parameter_names=None, metadata=None,
    progress=True,
)
```

参数：

| 参数 | 用途 |
| --- | --- |
| `time`, `counts`, `errors` | 一维同长观测；`errors` 必须有限且严格为正。 |
| `prior` | 接收 `theta` 的 callable。可以返回布尔值，也可以返回有限 log-prior；`False`/`-inf` 拒绝。 |
| `mcmc_config` | 至少包含 `initial` 和 `start_scale`；可选 `n_walkers`（默认 48）、`n_steps`（6000）、`burn_in`（1500）、`thin`（1）和 `parameter_names`。 |
| `likelihood_function` | 形式为 `likelihood_function(theta, time, counts, errors, **model_group)`，返回 log likelihood。 |
| `model_group` | 字典，键会作为关键字传给 likelihood；模型 callable 的 `.metadata` 会写入结果。 |
| `output_path` | 不为 `None` 时自动保存 NPZ。 |
| `seed` | 随机初始化和采样种子；指定后可复现。 |
| `model_id` | 保存到元数据中的模型标签。 |
| `parameter_names` | 与 `initial` 等长的唯一名称；省略时优先取 config 中的值，否则使用 `theta_0` 等。 |
| `metadata` | 用户自定义的 JSON 可序列化字典。 |
| `progress` | 是否显示 emcee 采样进度条，默认 `True`。 |

约束：`n_walkers >= 2 * ndim`、`n_steps > 0`、`0 <= burn_in < n_steps`、`thin > 0`。函数会在 `initial + Normal(0, start_scale)` 周围最多尝试 10000 次为每个 walker 找到有效点；一直失败通常意味着初值、尺度、先验或似然不匹配。

`start_scale` 是初始化扰动的尺度，不是参数先验的标准差；对 log 参数和线性参数通常需要不同数量级。开始采样前应手工调用一次 `prior(initial)` 和 `likelihood_function(initial, ...)`，确认它们分别返回有限值。`burn_in` 只从链中删除前段，不能修复尚未混合的链；`thin` 只改变保存样本数量，不会增加独立样本数。

返回 `MCMCResult`。它使用 emcee 的 ensemble sampler，`samples` 是丢弃 burn-in 和 thinning 后展平的 `(n_samples, ndim)` 数组。当前版本同时保存每个样本的 log-prior 和 log-likelihood，方便最大似然、AIC/BIC 和 H0/H1 诊断。

### 9.10 `MCMCResult` 的全部公开属性和方法

![MCMC corner 示例](figures/mcmc_corner_example.png)

数据字段：`samples`、`log_probability`、`acceptance_fraction`、`autocorrelation_time`、`model_id`、`seed`、`parameter_names`、`initial`、`start_scale`、`sampler_config`、`prior_metadata`、`model_metadata`、`likelihood_name`、`extra_metadata`、`log_prior_values`、`log_likelihood_values`、`n_observations`、`time`、`counts`、`errors`。

属性和方法：

| API | 说明 |
| --- | --- |
| `posterior_samples` | 展平后的等权后验样本数组，形状 `(n_samples, ndim)`。 |
| `posterior` | 属性式边际摘要，例如 `result.posterior.log_f_qpo` 或 `result.posterior.frequency`；每项为 `(median, negative_error, positive_error)` 的中心 68% 区间。 |
| `map`、`mle` | 属性式 MAP 和 MLE 点估计，例如 `result.map.frequency`；它们是单个点值，不是后验区间。 |
| `log_prob`、`log_posterior` | `log_probability` 别名。 |
| `log_prior`、`log_likelihood` | 每个保留样本的对应数组；旧文件可能为空。 |
| `acceptance` | `acceptance_fraction` 别名，长度为 walker 数。 |
| `autocorr_time` | `autocorrelation_time` 别名。无法估计时可能含 NaN。 |
| `mean_acceptance_fraction` | 所有 walker 的平均接受率标量。它不是收敛证明，只是诊断线索。 |
| `ndim`、`n_samples`、`n_walkers` | 参数数、样本行数、walker 数。 |
| `prior`、`models` | 可序列化的先验和模型元数据。 |
| `parameters` | 名称到初始值的字典。 |
| `posterior_by_parameter` | 名称到后验列数组的字典。 |
| `posterior_means` / `posterior_mean` | 名称到样本均值的字典。 |
| `posterior_medians` | 名称到中位数的字典。 |
| `posterior_standard_deviations` | 名称到样本标准差的字典。 |
| `posterior_1sigma` | 名称到 `(median, negative_error, positive_error)` 的字典，中心 68% 区间。负误差本身是负数。该区间是边际后验分位数，不等同于 Hessian 误差或对称标准差。 |
| `posterior_1sigma_values` | 上述 tuple 按参数列顺序组成的 list。 |
| `maximum_log_posterior` | 保留样本中的最大 log posterior。 |
| `maximum_a_posteriori_sample` / `maximum_a_posteriori_parameters` | MAP 样本数组或名称字典。 |
| `maximum_log_likelihood` / `maximum_likelihood` | 最高保留 log likelihood，及其指数后的线性值。后者可能下溢为 0。 |
| `maximum_log_prior` | 最高保留 log prior；旧文件无该数组时为 NaN。 |
| `maximum_likelihood_sample` / `maximum_likelihood_parameters` | 最高保留 likelihood 的样本数组或名称字典；旧文件无 likelihood 数组会报错。 |
| `aic` | `2 * ndim - 2 * maximum_log_likelihood`，是链内最高似然近似。 |
| `bic` | `ndim * log(n_observations) - 2 * maximum_log_likelihood`。 |
| `parameter(name)` | 返回指定名称的一列后验；未知名称抛出 `KeyError`。 |
| `summary()` | 返回可 JSON 序列化的均值、区间、MAP、MLE、AIC 和 BIC 字典。 |
| `plot_corner(parameters=None, truths=None, bins=30, max_points=5000, color="tab:blue", save_path=None, dpi=300, show=False, figsize=None, contours=True)` | 调用 `plot_mcmc_corner`。 |
| `plot_fit(mean_function=None, components="auto", estimate="map", prediction_time=None, max_samples=1500, random_state=None, display_offset=None, background=None, background_error=None, show_background=True, ax=None, residual_ax=None, show_residual=True, color="tab:blue", component_colors=None, xlabel="time", ylabel="value", title=None, figsize=(8.5, 6.5), dpi=200, save_path=None, show=False)` | 绘制拟合曲线、后验区间、模型分量和标准化残差；支持从已保存模型元数据重建已知均值模型。 |
| `metadata` | 完整可序列化元数据，包括模型、采样配置和 summary。 |
| `save_metadata_json(path)` | 写 `.json`，返回路径。 |
| `save_metadata_txt(path)` | 写人类可读 `.txt`，返回路径。 |
| `save_metadata(path)` | `.txt` 后缀写文本，其他后缀写 JSON。 |
| `save_npz(path)` / `MCMCResult.load_npz(path)` | 保存或恢复完整结果；加载时检查必需字段并兼容旧字段。 |
| `iter(result)` | 为旧代码保留四项解包：`samples, log_probability, mean_acceptance_fraction, autocorrelation_time`。 |

### 9.11 `qpo_posterior(qpo_index=0)`

该方法从 `model_metadata["kernel_function"]` 中查找 QPO 核，并把 log 参数转换成物理量：

```python
physical_samples = result.qpo_posterior()
print(physical_samples.frequency)
```

返回属性对象的每个值都是长度 `n_samples` 的数组：`amplitude`、`decay_rate`、`frequency`、`period`、`damping_time`、`coherence_cycles = frequency / decay_rate` 和 `quality_factor = pi * frequency / decay_rate`。有多个 QPO 核时用 `qpo_index` 选择第几个；没有 QPO 元数据会抛出 `ValueError`。

### 9.12 后验摘要属性

`result.posterior.frequency` 是 QPO 物理量的摘要入口。每项三元组为
`(中位数, 下侧误差, 上侧误差)`，下侧误差为负数。`result.map.frequency`
和 `result.mle.frequency` 分别是最大后验点与最大似然点的频率值。

完整的逐样本物理量仍通过 `result.qpo_posterior().frequency` 取得。

这只是 H1 内部 QPO 分量的参数总结。要声称“QPO 被数据支持”，仍需将同一数据、同一均值模型下的 H0 与 H1 比较，或做校准的 posterior-predictive 检验。

派生量的单位由输入时间单位决定：`frequency` 是其倒数，`period` 和 `damping_time` 与时间相同，`decay_rate` 是时间倒数；`quality_factor` 和 `coherence_cycles` 无量纲。由于这些量由 log 参数指数变换得到，后验通常偏斜，优先报告 `posterior` 的分位数而不是简单均值。

### 9.13 `gp_predict_qpo(...)`

```python
curve = result.gp_predict_qpo(
    time, counts, errors,
    mean_function, kernel_function, qpo_kernel,
    prediction_time=np.linspace(time.min(), time.max(), 500),
    max_samples=256, random_state=42, progress=True,
)
```

| 参数 | 用途 |
| --- | --- |
| `time`, `counts`, `errors` | 训练数据；时间、计数和正误差必须同长。 |
| `mean_function` | 与拟合完全相同的均值 callable。 |
| `kernel_function` | 完整协方差 callable，通常是红噪声 + QPO。 |
| `qpo_kernel` | 只包含 QPO 分量的 callable，用于提取潜在 QPO，而不是完整核。 |
| `prediction_time` | 预测网格；省略时使用训练时间。 |
| `max_samples` | 最多使用的后验样本数，默认 256；`None` 使用全部。超过上限时无放回随机抽样。 |
| `random_state` | 抽样种子。 |
| `progress` | 是否显示逐后验样本的条件预测进度，默认 `True`。 |

返回具名属性对象，提供 `time`、`mean`、`std`、`covariance` 和 `sample_indices`。均值和标准差同时包含条件 GP 不确定度与后验参数变化。训练协方差必须正定，否则会抛出 `ValueError`。

需要与观测光变直接比较时，使用结果对象的 `gp_predict(...)`，它预测的是
`均值模型 + 完整 GP 潜变量`，而不是只有零均值的 QPO 分量：

```python
total = result.gp_predict(
    time, counts, errors, mean_function, kernel_function,
    prediction_time=np.linspace(time.min(), time.max(), 500),
    max_samples=256, random_state=42, progress=True,
)
```

返回字段与 `gp_predict_qpo` 相同。默认预测 latent process，不额外加新观测的测量噪声；需要观测预测区间时传入与 `prediction_time` 等长的 `prediction_errors`。两种预测均通过完整训练协方差进行条件化，posterior 样本循环默认显示简易进度条。

完整潜在光变的 `result.gp_predict(...)` 与它共享 `time/counts/errors`、模型函数、
`prediction_time`、`max_samples`、`random_state` 和 `progress` 参数；预测结果同样通过属性访问。

`result.gp_predict_component(time, counts, errors, mean_function, kernel_function, component_kernel, *, prediction_time=None, max_samples=256, random_state=None, progress=True)` 是相同条件预测的便捷别名。`component_kernel` 指定要提取的 GP 分量，其余参数含义与 `gp_predict_qpo` 相同。

### 9.14 `gp_predictive(...)`：单个参数点的总 GP 条件预测

```python
from burstqpo.bayesian import gp_predictive

conditional_mean, conditional_covariance = gp_predictive(
    theta, time, counts, errors, mean_function, kernel_function,
    prediction_time=None, prediction_errors=None,
)
```

该函数返回完整的 `mean_function + latent GP` 条件分布，因此应将它与原始观测光变比较；
`gp_qpo_conditional` 则只返回 QPO 子分量，通常围绕零上下振荡，不能单独解释为总光变拟合。
默认协方差不含未来测量噪声；可显式传 `prediction_errors`，形状为 `(n_prediction,)`、
有限且非负，函数会把其平方加到协方差对角线。返回均值形状为 `(n_prediction,)`，协方差为
`(n_prediction, n_prediction)`。

## 10. Nested sampling 和 evidence

### 10.1 `bayes_factor(z_h1, z_h0, log_input=False)`

```python
from burstqpo.bayesian import bayes_factor

bf10 = bayes_factor(logz_h1, logz_h0, log_input=True)
bf10_linear = bayes_factor(z_h1, z_h0)
```

它只计算 `BF10 = Z(H1) / Z(H0)`，不能把 MCMC 后验或周期图统计量变成 evidence。

Bayes factor 对先验体积敏感：扩大 QPO 振幅、衰减率或频率的先验范围，可能在不改变最大似然的情况下显著改变 `BF10`。报告时应同时给出 `logz`、`logzerr`、先验规格和 `nlive/dlogz`，并检查 `logzerr` 相对于 `|logz_h1-logz_h0|` 是否足够小。

- `log_input=False`：输入普通 evidence，要求 `z_h1 >= 0` 且 `z_h0 > 0`。
- `log_input=True`：输入有限 log evidence，计算 `exp(z_h1 - z_h0)`；差值过大时返回 `inf`。

### 10.2 `run_nested(...)`、`calculate_log_evidence(...)` 和 `run_nested_sampling`

新代码可直接使用独立的 nested 结果接口：

```python
from burstqpo.bayesian import run_nested

result = run_nested(
    time, counts, errors, prior,
    {"nlive": 500, "dlogz": 0.1},
    gp_likelihood,
    model_group={"mean_function": mean, "kernel_function": kernel},
    parameter_names=("background", "log_a_red", "log_c_red"),
    progress=True,
)
print(result.log_evidence, result.posterior_means)
```

`run_nested` 返回 `NestedResult`，保存 evidence、原始 nested 权重和等权 posterior samples。它是通用采样器；`gp_fit` 只是 GP 专用薄封装。`progress=True` 默认显示 dynesty 进度，设为 `False` 可关闭。`calculate_log_evidence` 和 `run_nested_sampling` 保留旧接口并返回 `(logz, logzerr, dynesty_result)` 三元组。

```python
calculate_log_evidence(
    time, counts, errors, likelihood_function, model_group,
    prior_transform=None, ndim=None, *,
    nlive=500, dlogz=0.1, seed=None,
    bound="multi", sample="rwalk", print_progress=True,
)
```

`run_nested_sampling` 是旧三元组接口的别名。新接口 `run_nested` 使用 `progress=True` 默认显示进度；兼容函数 `calculate_log_evidence` 仍接受 `print_progress` 参数。参数：

| 参数 | 用途 |
| --- | --- |
| `time`, `counts`, `errors` | 非空、同长一维数组，误差严格为正。 |
| `likelihood_function` | 接收 `(theta, time, counts, errors, **model_group)` 并返回 log likelihood。 |
| `model_group` | 传给 likelihood 的模型字典。 |
| `prior_transform` | 把 `[0,1]^ndim` unit cube 映射到物理参数空间；必须与 likelihood 使用同一个先验。 |
| `ndim` | 参数维数，必须为正整数。库不会从 transform 自动推断。 |
| `nlive` | dynesty live points，默认 500；越大通常更稳但更慢。 |
| `dlogz` | 停止阈值，必须为正；越小通常更精确但更慢。 |
| `seed` | 若给出，使用 NumPy generator 复现。 |
| `bound`、`sample` | 原样传给 dynesty，例如 `"multi"`、`"rwalk"`。 |
| `progress` | 是否显示 dynesty 进度条，默认 `True`；设为 `False` 可关闭。旧版 `print_progress` 配置键不再控制进度，请改用此参数。 |

返回三元组 `(logz, logzerr, nested_result)`。必须分别对 H0、H1 调用，再比较两个 `logz`；不要把不同数据集或不同先验下的 evidence 相减。

`prior_transform` 必须把 unit cube 的每一维映射到与 `set_prior` 完全一致的归一化先验；如果存在联合约束，不能把逐维变换误当作联合先验。增加 `nlive` 通常会提高证据稳定性但线性增加开销，减小 `dlogz` 会延长运行；应在至少两组设置下复核结果，而不是只依赖一次随机运行。

### 10.3 `NestedResult`

`run_nested` 和 `gp_fit(..., sampler="nested")` 返回 `NestedResult`。关键字段和含义如下：

| 字段 | 含义 |
| --- | --- |
| `raw_samples` | dynesty 产生的原始参数点；它们不是等权 posterior。 |
| `raw_log_likelihood` | 每个原始点的 log likelihood。 |
| `raw_log_prior` | 每个原始点的 log prior；用于 nested 样本中的 MAP 选择，并随 NPZ 保存。 |
| `raw_log_weight` | nested 积分得到的未归一化 log 权重。 |
| `posterior_weights` | 归一化后的 posterior 权重，和为 1。 |
| `posterior_samples` / `samples` | 按 nested 权重等权重重采样后的参数后验数组。 |
| `posterior` | 每个参数及 QPO 派生量的属性式边际 68% 摘要，如 `result.posterior.frequency`。 |
| `map` / `mle` | 命名的点估计对象。MAP 使用 `raw_log_likelihood + raw_log_prior` 最大的 nested 点；MLE 使用 `raw_log_likelihood` 最大的点。 |
| `log_evidence`, `log_evidence_error` | 最终 `log Z` 和 dynesty 误差估计。 |
| `log_evidence_history`, `log_evidence_error_history`, `nlive` | 收敛历史和 live-point 记录。 |

`parameter(name)`、`posterior_means`、`posterior_1sigma`、`posterior`、`map`、`mle` 和 `gp_predict_qpo()` 可用于摘要、点估计和潜在 QPO 重建。`save_npz()` 保存原始/等权样本、权重、先验/模型 metadata 和 `time/counts/errors`；`load_npz()` 可恢复这些内容。`NestedResult.posterior` 是从 nested 后验权重得到的边际摘要；完整等权样本位于 `posterior_samples`，原始的 `raw_samples` 不应直接用于普通等权统计。

## 11. 后验预测光变曲线和显著性

### 11.1 `simulate_light_curves(...)`

```python
simulate_light_curves(
    posterior, n_simulations, *,
    time=None, counts=None, errors=None,
    mean_function=None, kernel_function=None,
    observation_sampler=None, residual=False,
    reference_mean=None, random_state=None, save_path=None, progress=True,
)
```

| 参数 | 用途 |
| --- | --- |
| `posterior` | `MCMCResult`、`NestedResult` 或其 NPZ 路径。必须含样本。 |
| `n_simulations` | 正整数，生成的曲线数量。 |
| `time`, `counts`, `errors` | 优先使用显式传入的观测；省略时从 posterior 中读取。三者必须同长。 |
| `mean_function`, `kernel_function` | 模型 callable；省略时按 posterior 元数据恢复内置 FRED/ERCOD/高斯/背景和 red/QPO 核。自定义模型必须显式传入。 |
| `observation_sampler` | 可选函数 `observation_sampler(rng, latent, errors, theta) -> values`，用于 Poisson 等非高斯观测模型。 |
| `residual` | `False` 返回完整模拟曲线；`True` 从模拟和参考曲线中都减去参考均值。 |
| `reference_mean` | 显式参考均值数组；必须与 time 同形状，并且优先于 `residual` 的自动选择。省略且 `residual=True` 时使用 MCMC 样本中最高 likelihood 的均值。 |
| `random_state` | NumPy 随机种子或 generator 可接受的状态。整数会记录在结果中。 |
| `save_path` | 可选 NPZ 输出路径。 |
| `progress` | 是否显示 GP 模拟进度条，默认 `True`；关闭后不打印进度。 |

高斯默认观测过程是：从完整 GP 核抽一条 latent 曲线，再加 `Normal(0, errors)` 测量噪声。返回 `LightCurveSimulationResult`：

模拟会从后验样本中有放回地抽取参数；同一个样本可能被多条模拟曲线重复使用，这是 posterior-predictive 抽样的正常行为。`residual=True` 时，`values` 已减去同一个参考均值，`light_curves` 才是加回参考均值后的完整曲线；不要把两者混用后再次减均值。若采用 `observation_sampler`，它应明确返回计数、率或通量的单位，并保证与 `errors` 的尺度一致。

| 属性 | 内容 |
| --- | --- |
| `time`, `values` | 时间和保存的模拟矩阵，`values.shape == (n_simulations, n_time)`。残差模式下它是减去参考均值后的矩阵。 |
| `light_curves` | 总曲线；残差模式会把参考均值加回去。 |
| `residuals` | 残差矩阵；非残差模式会现算 `values - reference_mean`。 |
| `sample_indices` | 每条曲线抽到的后验样本行。 |
| `posterior_parameters` | 对应的参数矩阵。 |
| `errors`, `reference_mean`, `residual`, `seed` | 模拟配置。 |
| `n_simulations` | 模拟行数。 |
| `save_npz` / `load_npz` | 保存和恢复。 |

### 11.2 `calculate_significance(...)`

```python
calculate_significance(
    posterior, method, n_simulations, *,
    method_kwargs=None, statistic_extractor=None,
    time=None, counts=None, errors=None,
    mean_function=None, kernel_function=None,
    observation_sampler=None, residual=True,
    reference_mean=None, search_range=None,
    random_state=None, progress=True, save_path=None,
    simulation_save_path=None,
)
```

该函数先在观测曲线上运行一次周期搜索，再从 posterior 反复抽样和模拟，并计算：

```text
local_pvalue(f)  = (模拟 score >= 观测 score 的数量 + 1) / (有效模拟数 + 1)
global_pvalue(f) = (模拟曲线最大 score >= 观测 score 的数量 + 1) / (模拟数 + 1)
```

参数补充说明：

| 参数 | 用途 |
| --- | --- |
| `method` | LSP/GLSP、WWZ、Jurkevich 或 DCF callable。库会自动给 LSP/WWZ 加 `uncertainty=errors`，除非 `method_kwargs` 已提供。Z2n 会明确拒绝，因为它需要事件时刻而不是分箱曲线。 |
| `method_kwargs` | 每次调用 method 使用的固定关键字，例如频率网格。模拟必须返回相同的 coordinate 网格。 |
| `statistic_extractor` | 自定义方法时提供 `result -> (coordinate, score)`；score 越大越显著。内置结果可自动提取。 |
| `residual`、`reference_mean` | 与 `simulate_light_curves` 相同；默认 `residual=True`，并使用 H0 最高 likelihood 的固定均值，确保观测和模拟采用同一基线。 |
| `search_range` | `(minimum, maximum)`，只在这个坐标范围内取模拟最大值做全局校正；超出范围的 global p 值为 NaN。 |
| `progress` | 是否打印每 1% 的模拟进度。设为 `False` 时仍会打印一次 H0 模拟模型说明。 |
| `simulation_save_path` | 可选 NPZ 路径；保存本次显著性计算实际使用的模拟曲线、后验样本索引和参数。省略时不保存模拟曲线。 |
| 其余数据/模型/随机参数 | 含义与 `simulate_light_curves` 相同。 |

**重要保护：** 如果 posterior 的 kernel 元数据含 QPO 核，或显式 `kernel_function` 含 QPO，函数会拒绝执行。显著性零假设必须是无 QPO 的 H0。

模拟开始前，函数会用 `print` 输出一行英文说明。说明以本次解析后实际使用的核为准，包括显式传入的 `kernel_function`。每条曲线先从 H0 后验抽取一组参数，再用均值模型生成趋势。

- **识别到红噪声核**（包括组合核中的 `red_noise` 分量）。提示 `H0 includes a red-noise kernel.`，并说明将按核协方差抽取高斯过程并加到趋势上。
- **没有任何核**。提示 `H0 has no red-noise kernel.`，直接对趋势应用观测采样。
- **自定义核的元数据未标识红噪声**。提示无法确认是否包含红噪声，模拟仍按该核的协方差抽取高斯过程。

有核时，观测采样作用在加上高斯过程后的曲线上。默认给每个观测点加入独立的零均值高斯测量噪声，标准差为该点的 `errors`。如果显式提供 `observation_sampler`，说明会标明由该函数生成观测值。

返回 `SignificanceResult`：

| 属性/字段 | 内容 |
| --- | --- |
| `coordinate`、`frequency` | 搜索坐标；`frequency` 是兼容别名，不代表所有方法的坐标一定是频率。 |
| `observed_statistic` | 观测曲线 score。 |
| `simulated_statistic` | 形状 `(n_completed, n_coordinate)` 的模拟 score。 |
| `simulated_max`、`simulated_best` | 每条模拟曲线在 search range 的最大 score。 |
| `local_pvalue`、`global_pvalue` | 局部和全局经验 p 值。 |
| `local_sigma_thresholds` | 三行阈值，对应 1、2、3 sigma 百分位。 |
| `global_sigma_thresholds` | 三个全局阈值标量。 |
| `sigma_levels` | 阈值行对应的 sigma 水平；当前默认 `[1, 2, 3]`。 |
| `method_name`、`method_kwargs`、`search_range`、`seed`、`residual` | 复现实验配置。 |
| `n_simulations_requested` | 请求的模拟总数；因非有限行剔除，可能大于 `n_simulations_completed`。 |
| `n_simulations_completed` | 删除全非有限行后的有效模拟数。 |
| `local_threshold(sigma)` / `local_sigma(sigma)` | 返回任意 sigma 百分位的逐坐标局部阈值。 |
| `global_threshold(sigma)` / `global_sigma(sigma)` | 返回任意 sigma 的全局阈值标量或广播后的曲线。 |
| `local_sigma1`、`local_sigma2`、`local_sigma3`；`local_1sigma`、`local_2sigma`、`local_3sigma` | 三个局部阈值数组快捷属性，两组名称完全等价。 |
| `global_sigma1`、`global_sigma2`、`global_sigma3`；`global_1sigma`、`global_2sigma`、`global_3sigma` | 三个全局阈值数组快捷属性，两组名称完全等价，并会广播到 coordinate。 |
| `global_threshold(sigma, search_range=None)` | 返回全局阈值标量；指定范围时只用该范围内每条模拟周期图的最大值重新计算。 |
| `global_sigma(sigma, search_range=None)` | 返回广播到整个 coordinate 的全局阈值数组；`search_range` 的语义同上。 |
| `global_1sigma`、`global_2sigma`、`global_3sigma` | 仍可直接作为 NumPy 数组传给绘图函数；它们同时是可调用阈值数组，例如 `significance.global_1sigma(search_range=(fmin, fmax))`。无参数调用保持旧值。 |
| `local_significance_sigma`、`global_significance_sigma` | 将逐坐标局部/全局 p 值转换为单侧 Gaussian sigma 的数组。 |
| `at(index=...)` | 按数组下标返回 `PeakSignificance`。 |
| `at(coordinate=...)` | 找最近坐标并返回 `PeakSignificance`。二者必须二选一。 |
| `save_npz` / `load_npz` | 保存和恢复，兼容旧字段名。 |

`PeakSignificance` 是一个不可变记录，字段有 `index`、`coordinate`、`observed_statistic`、`local_pvalue`、`global_pvalue`、`local_significance_sigma`、`global_significance_sigma`、`local_thresholds` 和 `global_thresholds`。

## 12. 绘图函数

所有绘图函数都返回 Matplotlib 对象，不强制 `show()`。`save_path` 会保存图片，`show=True` 才调用交互式显示；在脚本或测试中建议保存后自行 `plt.close(figure)`。绘图函数只负责展示，不会重新计算统计量（WWZ 投影和候选峰标注除外）；改变 `x_axis` 只改变显示坐标，不会把频率误差自动转换成周期误差。

### 12.1 公共参数

`plot_lomb_scargle`、`plot_jurkevich`、`plot_dcf` 和 `plot_z2n` 都支持：

| 参数 | 用途 |
| --- | --- |
| `result` | 对应结果类实例，类型不对会抛 `TypeError`。 |
| `ax` | 可选外部 Matplotlib Axes；省略时创建新图。 |
| `save_path` | 图片路径；父目录自动创建。 |
| `title` | 标题；省略时使用该绘图入口的默认标题，传入空字符串 `""` 可隐藏标题。LSP/Z2n 省略时分别根据模式或谐波数生成标题。 |
| `x_axis` | LSP/Z2n 可选 `"frequency"` 或 `"period"`；Jurkevich 默认 `"period"`。 |
| `log_x` | 是否把横轴设为对数。 |
| `figsize`、`dpi` | 新图大小和保存分辨率。 |
| `show` | 是否调用 `plt.show()`。 |
| `show_peaks` | 是否调用结果对象的 `find_peaks` 并标出候选峰。默认标注模式使用红色虚线。 |
| `peak_label_mode` | 仅适用于 `plot_lomb_scargle`，接受 `"annotation"`（默认，峰旁文字）或 `"legend"`（每个峰用不同颜色的虚线和文字加入图例，图例位置由 Matplotlib 自动选择以减少遮挡）。未知值抛出 `ValueError`；`show_peaks=False` 时不绘制峰。 |
| `peak_kwargs` | 传给 `find_peaks` 的字典。 |
| `extra_curves` | 一个字典或字典列表，见下文。 |

返回值均为 `(figure, axis)`。

### 12.2 各绘图入口

`plot_lomb_scargle` 的签名如下：

```python
def plot_lomb_scargle(
    result: LombScargleResult, *, ax=None, save_path=None, title=None,
    x_axis="frequency", log_x=False, figsize=(8, 4.8), dpi=200,
    show=False, show_peaks=False, peak_label_mode="annotation",
    peak_kwargs=None, extra_curves=None,
):
    ...
```

```python
from burstqpo.visualization import (
    plot_dcf, plot_jurkevich, plot_lomb_scargle,
    plot_mcmc_corner, plot_wwz, plot_z2n, plot_hht,
)

plot_lomb_scargle(lsp_result, x_axis="period", log_x=True)
plot_lomb_scargle(lsp_result, show_peaks=True, peak_label_mode="legend")
plot_jurkevich(jurkevich_result, show_peaks=True)
plot_dcf(dcf_result, show_peaks=True)
plot_z2n(z2n_result, x_axis="frequency", show_peaks=True)
plot_hht(hht_result, frequency_scale=1.0,
         frequency_label="Frequency (Hz)")
```

`plot_lomb_scargle` 返回 `(figure, axis)`；`peak_label_mode="legend"` 会按检测到的峰数分配不同颜色，并将峰值文字与对应虚线一起放入图例。Matplotlib 会根据绘图内容自动选择图例位置。默认的 `"annotation"` 保持图内峰值文字显示。

`plot_jurkevich` 使用 `v_norm` 作为纵轴；低谷才是候选。`plot_dcf` 会画 `correlation` 和 `error`。`plot_z2n` 的纵轴是 Z² statistic。

结果对象的 `plot_wwz`、`plot_lomb_scargle`、`plot_jurkevich`、`plot_dcf` 和 `plot_z2n` 便捷入口使用与下列函数相同的显式参数和默认值，因此可以直接在 IDE 中查看完整调用提示。

### 12.3 `plot_wwz`

```python
plot_wwz(
    result: WWZResult, *, ax=None, projection_ax=None, light_curve_ax=None,
    show_coi=True, mask_coi=False, projection_use_coi=True, coi_alpha=0.18,
    show_projection=True, show_light_curve=False,
    show_colorbar=True, show_colorbar_label=True,
    save_path=None, title="WWZ", cmap="Greys", power_scale="auto",
    figsize=(12, 7), dpi=200, show=False, show_peaks=False, peak_kwargs=None,
    extra_curves=None,
)
```

`result` 是 `WWZResult`，功率矩阵的形状为 `(len(result.tau), len(result.frequency))`。时间轴和频率轴使用结果中的时间单位及其倒数。也可以通过 `result.plot_wwz(...)` 传入这些绘图选项。

特有参数：

| 参数 | 用途 |
| --- | --- |
| `ax` | 主时频图 Axes。 |
| `projection_ax` | 右侧频率投影 Axes；外部传入时必须同时传 `ax`。 |
| `light_curve_ax` | 顶部光变曲线 Axes；外部传入时也必须同时传 `ax`。 |
| `show_coi` | 是否绘制 COI 外部区域的浅灰色半透明阴影和边界线。 |
| `mask_coi` | 是否把 COI 外功率设为 NaN 后再画图；如果没有任何有效点会报错。 |
| `projection_use_coi` | 右侧投影是否排除 COI。 |
| `coi_alpha` | COI 外部区域阴影的透明度，默认 `0.18`。增大时边缘阴影更明显，但可能减弱外部功率细节。 |
| `show_projection` | 是否创建/显示右侧投影面板。WWZ `extra_curves` 需要它。 |
| `show_light_curve` | 是否创建顶部光变曲线面板；旧 NPZ 没有 time/value 时无法使用。 |
| `show_colorbar` | 布尔值，默认 `True`。设为 `False` 隐藏整条功率色条，自动布局也省略色条列。 |
| `show_colorbar_label` | 布尔值，默认 `True`。设为 `False` 隐藏 `WWZ power` 文字，保留色条和刻度。仅在显示色条时生效。 |
| `cmap` | `pcolormesh` 的 Matplotlib 色图名称。 |
| `power_scale` | WWZ 功率颜色归一化方式，接受 `"auto"`、`"linear"` 或 `"log"`，默认 `"auto"`。自动模式在正功率的第 95 百分位小于最大值的 10% 时切换为对数色阶，并发出 `UserWarning`；`"linear"` 和 `"log"` 分别强制线性或对数色阶。对数模式要求至少一个有限正功率，否则抛出 `ValueError`。 |
| `figsize`、`dpi`、`title`、`show`、`show_peaks`、`peak_kwargs`、`extra_curves` | 与公共参数同义；`title=""` 隐藏标题。 |

零功率、负功率和非有限功率在时频图中显示为空白，不参与颜色范围计算。`power_scale` 只改变显示映射，不修改 `WWZResult.power`；对数色阶的色条按原始功率值标注。返回 `(figure, (main_ax, projection_ax))`。如果 `show_projection=False`，第二项为 `None`；如果使用外部 Axes，函数会复用它们。

### 12.4 `plot_mcmc_corner`

```python
plot_mcmc_corner(
    result, *, parameters=None, truths=None,
    bins=30, max_points=5000, color="tab:blue",
    save_path=None, dpi=300, show=False, figsize=None, contours=True,
)
```

| 参数 | 用途 |
| --- | --- |
| `result` | 非空的 `MCMCResult`。 |
| `parameters` | `None` 表示全部参数；也可为一个名称/下标或名称/下标列表。名称必须存在，下标不能越界且不能重复。 |
| `truths` | 可选真值。可以是按选择顺序的列表，或 `{parameter_name: value}` 字典。 |
| `bins` | 对角线直方图箱数。 |
| `max_points` | 二维散点最多绘制的点数，默认 5000；`None` 使用全部。只减少显示点，不改变后验。 |
| `color` | 直方图和散点颜色。 |
| `contours` | 是否在二维投影中绘制 KDE 后验密度和 68%/95% 等高线，默认 `True`。 |
| `save_path`、`dpi`、`show`、`figsize` | 保存、显示和画布设置。省略 figsize 时按选中参数数目自动设置，边长限制在 3 到 24。 |

返回 `(figure, axes)`，其中 `axes` 是二维 `count × count` 数组。对角线标题按“参数名 = 中位数 下误差/上误差”显示参数名和后验摘要，底部与左侧不再重复显示参数名坐标轴标签，但保留刻度数字。该实现不依赖第三方 `corner` 包；输入也可以是 `NestedResult`，此时绘制 nested 的等权后验样本。

### 12.5 MCMC 拟合图和标准化残差

```python
plot_mcmc_fit(
    result, mean_function=None, *, components="auto",
    estimate="map", prediction_time=None, max_samples=1500,
    random_state=None, display_offset=None, background=None,
    background_error=None, show_background=True,
    ax=None, residual_ax=None,
    show_residual=True, color="tab:blue", component_colors=None,
    xlabel="time", ylabel="value", title=None,
    figsize=(8.5, 6.5), dpi=200,
    save_path=None, show=False,
)
```

`MCMCResult.plot_fit(mean_function=None, components="auto", estimate="map", prediction_time=None, max_samples=1500, random_state=None, display_offset=None, background=None, background_error=None, show_background=True, ax=None, residual_ax=None, show_residual=True, color="tab:blue", component_colors=None, xlabel="time", ylabel="value", title=None, figsize=(8.5, 6.5), dpi=200, save_path=None, show=False)` 和 `NestedResult.plot_fit(mean_function=None, components="auto", estimate="map", prediction_time=None, max_samples=1500, random_state=None, display_offset=None, background=None, background_error=None, show_background=True, ax=None, residual_ax=None, show_residual=True, color="tab:blue", component_colors=None, xlabel="time", ylabel="value", title=None, figsize=(8.5, 6.5), dpi=200, save_path=None, show=False)` 是便捷入口，返回值与底层函数相同。`mean_function(time, theta)` 应返回与 `result.counts` 同单位的一维数组。省略时，函数从 `result.model_metadata["mean_function"]` 重建已知的 FRED、ERCOD、高斯和背景模型及其求和组合；自定义模型若没有受支持的描述元数据，必须显式传入 callable。接口的外部轴约定与 `plot_wwz` 一致，主面板用 `ax`，附加残差面板用 `residual_ax`。

| 参数 | 用途 |
| --- | --- |
| `result` | 含非空后验样本及同形状 `time`、`counts`、`errors` 的 `MCMCResult` 或 `NestedResult`；误差必须有限且为正。 |
| `mean_function` | `None` 时按模型元数据重建；否则必须是 `mean_function(time, theta)` callable。 |
| `components` | 默认 `"auto"`，从均值模型求和元数据中提取各分量；`None` 不画分量；也接受单个 callable、`{label: callable}` 或 `(label, callable)` 序列。显式分量 callable 接收完整参数向量 `theta`。 |
| `estimate` | 总模型与分量线的点估计，接受 `"map"`（默认）、`"mle"` 或 `"median"`。 |
| `prediction_time` | 非空一维绘图时间网格；省略时在观测时间最小值与最大值之间生成 800 点。 |
| `max_samples` | 后验区间与残差中位数最多使用的样本数，默认 1500；`None` 使用全部样本。 |
| `random_state` | 后验样本抽取的随机种子或 NumPy 随机数生成器种子。 |
| `display_offset` | 仅用于图上数据和模型的加性显示偏移，可为标量、匹配观测点的一维数组，或返回与输入时间同形状数组的 callable。观测数组会插值到预测网格；偏移不进入标准化残差。 |
| `background` | 可选背景曲线，单位与 `result.counts` 相同。可为标量、匹配观测点的一维数组，或 callable；传入后在主面板绘制。 |
| `background_error` | 可选背景的非负 1-sigma 误差，接受与 `background` 相同的输入形式；需要同时提供 `background`。 |
| `show_background` | 是否绘制 `background` 及其误差带，默认 `True`；设为 `False` 可关闭背景显示。 |
| `ax` | 外部拟合面板 Matplotlib Axes。传入后若 `show_residual=True`，必须同时传入同一 Figure 中的 `residual_ax`。 |
| `residual_ax` | 外部残差面板 Matplotlib Axes；只在传入 `ax` 且 `show_residual=True` 时使用。 |
| `show_residual` | 默认 `True`，绘制下方标准化残差面板；为 `False` 时返回的轴元组第二项为 `None`。 |
| `color`、`component_colors` | 总模型颜色，以及可选的 `{component_label: color}` 分量颜色字典。 |
| `xlabel`、`ylabel`、`title` | 坐标轴标签和可选标题；省略 `title` 使用默认标题，传入 `title=""` 隐藏标题。 |
| `figsize`、`dpi`、`save_path`、`show` | 新建 Figure 的尺寸、图片分辨率、保存路径和是否调用 `plt.show()`。 |

返回 `(figure, (fit_axis, residual_axis))`。这里的 `fit_axis` 和 `residual_axis` 是两个 Matplotlib `Axes` 对象；`show_residual=False` 时第二项为 `None`。上面板画 MAP/MLE/参数中位数曲线、后验曲线的 16–84% 参数区间、观测值和误差条。自动分量线使用 `estimate` 对应的参数点，并叠加同一 `display_offset`。提供 `background` 时还会绘制背景曲线；同时提供 `background_error` 时绘制背景的 `±1σ` 阴影带。下方面板定义

```text
(counts - median_model_at_observed_time) / errors
```

其中模型中位数是逐观测时间对所抽取后验模型求中位数；它不包含额外观测噪声抽样。若背景已经在 likelihood 输入中扣除，可用 `display_offset=background` 把背景加回上方面板，残差仍在拟合数据空间计算。结果 NPZ 保存的是可序列化模型描述，不保存任意 Python callable；无法从描述重建的自定义模型需要显式传入。

### 12.6 GP 拟合图和 H0/H1 对照图

比较结果中的每个 `NestedResult` 都可以传给 `plot_gp_fit` 绘图。加载自定义模型结果后，需要重新传入均值函数和核函数。

```python
figure, axis = comparison.plot_h1(
    estimate="map", save_path="figures/h1_map.png", show=False,
)
plt.close(figure)
comparison.plot_h0(estimate="mle", save_path="figures/h0_mle.png")
comparison.plot_h0_corner(parameters=("background", "log_a_red", "log_c_red"), save_path="figures/h0_corner.png")
comparison.plot_h1_corner(parameters=("log_a_qpo", "log_c_qpo", "log_f_qpo"), save_path="figures/h1_corner.png")
```

`plot_gp_fit` 支持 `estimate="map"`（默认）、`"mle"` 或 `"median"`，以及 `save_path`、`dpi`、`title`、`color`、外部 `ax` 和 `show=False`。返回值是 `(figure, axis)`；角图方法使用对应 `NestedResult.plot_corner`，返回 `(figure, axes)`。观测数据按输入 `result.time` 作为 bin 中心绘制为 `steps-mid` 阶梯线，测量误差仍以 bin 中心的竖直误差棒显示，因此图中的水平段表示相邻 bin 之间的分箱值，不代表 GP 的连续预测。

`plot_gp_model_comparison(comparison, models, *, model_names=None, estimate="map", prediction_time=None, ax=None, save_path=None, dpi=300, show=False, title="GP model comparison", colors=None)` 绘制任意命名模型的条件 GP 曲线。`models` 与 `gp_compare_models` 使用相同的 `GPModelSpec` 或模型字典。图中的观测数据也使用 `steps-mid` 阶梯线和 bin 中心误差棒。`plot_gp_decomposition(predictions, time=None, counts=None, errors=None, *, ax=None, save_path=None, dpi=300, show=False, title="GP component decomposition")` 绘制调用者提供的命名预测组件，预测值可以是 `gp_predict`/`gp_predict_component` 返回对象或包含 `time`、`mean`、`std` 的字典。传入观测数据时同样使用 `steps-mid` 阶梯线；只有提供 `errors` 才绘制误差棒。预测组件的时间网格可以和观测时间不同，此时必须显式传入观测 `time`。

### 12.7 `extra_curves`

所有周期图都支持：

```python
result.plot_lomb_scargle(extra_curves=[
    {"values": local_3sigma, "label": "local 3 sigma", "color": "tab:orange"},
    {"values": global_3sigma, "label": "global 3 sigma", "color": "tab:red"},
])
```

每个 mapping 必须有 `values`。它可以是：

- 与横轴等长的一维数组；
- 一个标量，库会广播成水平阈值线；
- WWZ 投影中的等长频率数组，此时以 `axis.plot(values, frequency)` 画成右侧投影曲线。

其他键（如 `label`、`color`、`linestyle`、`linewidth`）直接传给 `Axes.plot`。长度或维度不符会抛出 `ValueError`，非 mapping 会抛出 `TypeError`。

## 13. 保存格式和兼容性

### 13.1 周期搜索 NPZ

每种结果的 `save_npz` 都保存重建对象所需的数值数组和网格元数据，使用 `np.load(..., allow_pickle=False)` 读取，不执行任意 Python 对象。

```python
path = result.save_npz("outputs/search")  # 实际为 outputs/search.npz
restored = type(result).load_npz(path)
```

旧文件缺少新字段时，部分类会采用合理默认值；如果缺少算法必需字段，会给出包含字段名称的 `ValueError`。不要手工把不同算法的 NPZ 混用。

### 13.2 从 NPZ 恢复原结果对象并继续分析

`save_npz()` 保存的是某一种结果类的数组和参数字段，不是一个可以自动猜类型的通用容器。读取时必须使用**生成该文件的同一个具体结果类**（兼容复数别名也可以）：

```python
from burstqpo import (
    WWZResult, LombScargleResult, JurkevichResult, DCFResult, Z2nResult,
    MCMCResult, NestedResult, SignificanceResult,
    LightCurveSimulationResult,
)

# 路径可以带 .npz，也可以是 save_npz() 使用的无后缀路径
lsp = LombScargleResult.load_npz("outputs/search_lsp.npz")
assert lsp.__class__ is LombScargleResult
print(lsp.frequency.shape, lsp.power.shape, lsp.period[:3])

# 恢复后仍是原来的对象类型，可以继续使用属性、找峰和绘图 API
peaks = lsp.find_peaks(min_distance=3)
figure, axis = lsp.plot_lomb_scargle(show_peaks=True, save_path="outputs/lsp_again.png")

# 其他周期搜索结果使用各自的类加载；不要用 LombScargleResult 加载 WWZ NPZ
wwz = WWZResult.load_npz("outputs/search_wwz.npz")
projection = wwz.z_projection                 # 等价于 wwz.project(use_coi=True)
wwz_peaks = wwz.find_peaks(use_coi=True)
jurkevich = JurkevichResult.load_npz("outputs/search_jurkevich.npz")
dcf = DCFResult.load_npz("outputs/search_dcf.npz")
z2n = Z2nResult.load_npz("outputs/search_z2n.npz")

# 统计和后验结果也恢复为各自的对象，可继续访问属性和调用方法
significance = SignificanceResult.load_npz("outputs/significance.npz")
simulations = LightCurveSimulationResult.load_npz("outputs/simulations.npz")
posterior = MCMCResult.load_npz("outputs/posterior.npz")
nested = NestedResult.load_npz("outputs/nested.npz")
print(posterior.posterior.frequency)  # (median, negative_error, positive_error)
print(nested.map.frequency, nested.mle.frequency)
```

各类加载入口和恢复后的典型属性如下。`load_npz(path) -> <具体结果类>` 的 `path` 接受字符串或 `Path`；文件不存在、字段不完整或算法类型不匹配时会抛出 `FileNotFoundError`、`ValueError` 或 NumPy 的读取异常。

| NPZ 来源 | 必须调用 | 恢复后可继续调用的 API |
| --- | --- | --- |
| `wwz(...)` | `WWZResult.load_npz(path)` | `.tau`、`.frequency`、`.power`、`.period`、`.project()`、`.z_projection`、`.find_peaks()`、`.plot_wwz()` |
| `lomb_scargle(...)` / `lsp(...)` | `LombScargleResult.load_npz(path)` | `.time`、`.values`、`.frequency`、`.power`、`.period`、`.is_generalized`、`.find_peaks()`、`.plot_lomb_scargle()` |
| `jurkevich(...)` | `JurkevichResult.load_npz(path)` | `.period`、`.v_norm`、`.statistic`、`.score`、`.find_peaks()`、`.plot_jurkevich()` |
| `dcf(...)` | `DCFResult.load_npz(path)` | `.lag`、`.tau`、`.correlation`、`.dcf`、`.find_peaks()`、`.plot_dcf()` |
| `z2n(...)` | `Z2nResult.load_npz(path)` | `.frequency`、`.period`、`.z2n`、`.local_pvalue`、`.global_pvalue()`、`.z_local_threshold()`、`.find_peaks()`、`.plot_z2n()` |
| `run_mcmc(...)` / `gp_fit(...)` | `MCMCResult.load_npz(path)` | `.samples`、`.posterior`、`.map`、`.mle`、`.parameter(name)`、`.gp_predict_qpo()`、`.plot_corner()` |
| `run_nested(...)` / `gp_compare_models(...)` 中的 nested 结果 | `NestedResult.load_npz(path)` | `.posterior_samples`、`.posterior`、`.map`、`.mle`、`.parameter(name)`、`.gp_predict_qpo()`、`.gp_predict_component()`、`.plot_corner()` |
| `gp_compare_models(..., output_dir=...)` 的比较摘要 | `json.load("gp_comparison.json")`，并按模型名加载对应的 `NestedResult` NPZ | `models`、`log_evidence`、`log_evidence_error`、两两 `log_bayes_factors` 和模型概率 |
| `calculate_significance(...)`（模拟前打印 H0 核与观测采样说明） | `SignificanceResult.load_npz(path)` | `.coordinate`、`.local_pvalue`、`.global_pvalue`、`.at(index=...)`、`.plot()` |
| `simulate_light_curves(...)` | `LightCurveSimulationResult.load_npz(path)` | `.time`、`.values`/`.light_curves`、`.statistics`、`.sample_indices` |

结果对象是不可变 dataclass，加载后不能重新绑定字段；数组本身仍是可变 NumPy 数组。若要避免后续处理意外改变已保存结果，请先复制数组。`metadata` 只包含轻量参数，不会替代 NPZ 中的大数组。

MCMC 和 nested NPZ 可以恢复样本、权重、观测数组、参数名以及可序列化的模型 metadata，但不会保存 Python callable 的代码或闭包状态。因此恢复后的统计摘要和已保存的后验样本可以直接使用；需要重新计算似然、重新模拟或重新做 GP 预测时，必须在当前脚本中重新定义并显式传入与原分析一致的均值模型、核函数、先验和数据单位。加载后先检查 `posterior.metadata`/`nested.metadata` 中的 `has_observations`、`has_log_likelihood_values` 和 `has_log_prior_values`，缺少这些字段时不要把 NaN 诊断当作测量结果。

NPZ 不含结果类型标签，建议在实验配置或文件名中记录类型（例如 `search_lsp.npz`、`search_wwz.npz`、`posterior_mcmc.npz`），并把同一分析的 `metadata.json`、代码版本、依赖锁文件、筛选条件和随机种子一起保存。不要依赖 `np.load()` 返回的字典直接处理；那样会绕过结果类的别名、兼容字段和属性 API。

### 13.3 MCMC 元数据

```python
result.save_metadata_json("outputs/posterior_metadata.json")
result.save_metadata_txt("outputs/posterior_metadata.txt")
```

元数据中包含参数名、初值、sampler 配置、先验描述、均值/核 metadata、样本数、诊断和 summary。自定义 callable 如果没有 `.metadata`，库只能记录函数名和模块名；后续自动恢复模型时应显式传入函数。

建议把三类文件放在同一输出目录并使用同一前缀：`search.npz` 保存周期搜索数组，`posterior.npz` 保存链和观测，`posterior.json` 保存便于审阅的配置摘要，`significance.npz` 保存经验 p 值和阈值。NPZ 不保存 Python 代码、依赖版本或自定义 callable 的闭包状态，所以还应把 `pyproject.toml`/`uv.lock`、脚本 commit、数据筛选和随机种子写入实验记录。加载旧文件后应检查 `metadata` 中的 `has_observations`、`has_log_likelihood_values` 和 `has_log_prior_values`，缺失时不要把 NaN 诊断当作真实测量。

## 14. 从数据到结论的推荐工作流

### 第一步：确认输入和单位

```python
assert time.ndim == values.ndim == 1
assert time.size == values.size
time = np.asarray(time, dtype=float)
values = np.asarray(values, dtype=float)
```

先画原始光变曲线，确认时间缺口、突变、边界和背景。把时间统一成秒或天，并记录单位；不要让频率以 Hz 解释、时间却以天传入。

### 第二步：用至少两种互补方法搜索

LSP 适合给出清晰的一维频率图；WWZ 可以检查周期是否只在某个时间段出现；Jurkevich 是相位折叠方差视角；DCF 用 lag 结构寻找重复间隔；Z2n 则用于事件级数据。不同方法都在同一频率或周期范围内搜索，才能比较结果。

### 第三步：检查峰和窗口效应

```python
lsp_peak = lsp_result.find_peaks(top_n=5, prominence=0.01)
wwz_peak = wwz_result.find_peaks(top_n=5, use_coi=True)
```

记录峰的原始 score、拟合中心、误差、`index` 和搜索网格。检查峰是否位于网格边界、COI、观测时长无法支持的长周期，或者只由一个数据缺口产生。

### 第四步：建立 H0/H1

H0 至少应描述均值、背景和红噪声；H1 在完全相同的数据处理下加入 QPO 核。两者应使用明确、可解释、同一单位的先验。若 H1 频率被强行限制在候选频率附近，必须在结论中说明这是条件后验，而不是自由搜索的发现显著性。

### 第五步：看收敛而不只看一张 corner 图

检查：

- walker 接受率是否异常；
- `autocorrelation_time` 是否有限且样本长度足够；
- burn-in、thin 对 summary 是否稳定；
- 不同 seed、初值、walker 数是否给出一致后验；
- H0/H1 的 prior volume 是否合理。

`aic` 和 `bic` 只能当快速近似；QPO 检测更建议 evidence、注入恢复和 posterior-predictive 模拟。

### 第六步：用 H0 做模拟显著性

```python
significance = calculate_significance(
    h0_result,
    method=lsp,
    method_kwargs={"frequencies": lsp_result.frequency, "mode": "auto"},
    n_simulations=10000,
    residual=True,
    random_state=123,
)
```

观测曲线和模拟曲线必须使用同一均值处理、同一频率网格、同一 peak selection 规则和同一搜索范围。若要同时保存本次显著性计算使用的模拟残差，可传入 `simulation_save_path`；它会写出与 `simulated_statistic` 对应的 `LightCurveSimulationResult` NPZ。若要可靠估计 `p < 1e-4`，模拟数不能只有几十条；经验 p 值的加一修正也意味着 `n_simulations` 是实际分辨率的上限。

经验 p 值使用“计数加一”修正，因此有限模拟下不会返回 0；若请求 `n_simulations=1000`，最小可分辨量约为 `1/1001`。`local_pvalue` 在每个坐标独立比较，`global_pvalue` 则比较每条模拟在 `search_range` 内的最大 score，后者包含扫频和挑峰效应。

## 15. 常见错误和排查

| 现象 | 原因和处理 |
| --- | --- |
| `frequencies or frequency_parameters is required` | WWZ 没有传频率网格；用 `frequencies=` 或 `(fmin, fmax, step)`。 |
| `pass frequencies ... not both` | 同时传了显式网格和范围参数；二选一。 |
| `mode='glsp' requires ... uncertainty` | GLSP 需要每个误差有限且严格为正；否则改用 `mode="lsp"` 或清理误差。 |
| 峰列表为空 | score 全是 NaN、prominence 太高、网格过稀或候选在 `min_period` 下被过滤。先检查 `np.isfinite(result.power).sum()`。 |
| Jurkevich 结果越低越好却用 `argmax` | 用 `result.find_peaks()` 或对 `1 - v_norm` 找峰，不要直接最大化 `v_norm`。 |
| DCF 很多 NaN | `c` 太窄或数据配对太少；增大 bin 宽度并查看 `pair_count`。 |
| `MCMC` 无法初始化 walker | `start_scale` 太大、初值在先验外、联合约束过窄或 likelihood 对所有点都给 `-inf`。 |
| `autocorrelation_time` 是 NaN | 链太短或 emcee 无法可靠估计；增加 `n_steps`，不要把 NaN 当成收敛。 |
| `qpo_posterior` 找不到 QPO | 结果没有 QPO kernel metadata，或是旧文件；检查 `result.models`，必要时手工计算或重新运行。 |
| 显著性流程拒绝 posterior | 传入的是 H1/QPO kernel。请使用 H0 无 QPO 后验。 |
| 显著性模拟坐标不一致 | 自定义 method 每次生成了不同频率网格；把网格固定在 `method_kwargs`。 |
| `show_light_curve` 失败 | 旧 WWZ NPZ 没保存 `time`/`values`；从原始数据重新计算或不显示顶部面板。 |
| 图片窗口越开越多 | 保存后调用 `import matplotlib.pyplot as plt; plt.close(figure)`。 |

## 16. 示例和测试

教程脚本位于 `examples/`：

```bash
python examples/lomb_scargle_tutorial.py
python examples/wwz_tutorial.py
python examples/jurkevich_tutorial.py
python examples/dcf_tutorial.py
python examples/z2n_tutorial.py
python examples/gp_mcmc_tutorial.py
python examples/lsp_significance_tutorial.py
```

开发测试：

```bash
python -m pip install -e ".[dev,accelerated]"
python -m pytest -q
```

测试覆盖输入验证、峰搜索、图形、NPZ round-trip、GP 模型、MCMC 统计量、nested evidence 和 posterior-predictive significance。示例生成的 PNG、NPZ、JSON 不应作为原始科学结果直接发表，除非重新用目标数据和收敛配置运行。

## 17. 下一步完善建议

下面按优先级列出建议。它们不是使用限制，而是把研究原型变成更稳定、更容易复现的科学软件时最值得投入的工作。

### P0：先保证“可复现和可审计”

1. **锁定发布版本和依赖范围。** 增加 CHANGELOG、版本标签和 `requirements-lock` 或可复现环境文件；记录 Python、NumPy、SciPy、Astropy、emcee、dynesty、Numba 版本。当前 dense GP 的数值结果可能受线性代数库版本影响。
2. **增加持续集成。** 在 GitHub Actions 上运行 Python 3.9、3.10、3.11、3.12 的最小依赖测试，再单独运行 Numba 路径；加 `pytest --strict-markers`、覆盖率和 wheel 安装测试。
3. **补充许可证和引用信息。** 在仓库根目录加入明确的 LICENSE、CITATION.cff、作者、方法论文 DOI 和数据来源说明。没有许可证时，别人不能清楚地知道是否可以复用代码。
4. **把示例变成真正可复现的 smoke test。** 每个教程固定 seed、输出目录和运行时间上限；避免 `plt.show()` 阻塞自动化；测试关键数值范围而不是只测试“脚本不崩”。
5. **记录分析配置。** 除 NPZ 外保存 YAML/JSON 配置：时间单位、能段、筛选、背景、频率范围、步长、峰选择、随机种子和软件版本，形成从原始数据到结论的审计链。

### P1：提高统计结论的可信度

1. **实现仪器感知的事件级模拟。** 在 `calculate_significance` 之外加入曝光窗、死时间、livetime、背景率变化和 Poisson 计数抽样；当前默认 Gaussian measurement noise 不适合低计数 Poisson 数据。
2. **做注入-恢复实验。** 自动生成不同 QPO 频率、阻尼、振幅、持续时间和红噪声强度的信号，报告检测率、假阳性率、频率偏差和置信区间覆盖率。
3. **加入完整 posterior predictive checks。** 除最大峰外比较光变曲线、功率谱、峰宽、残差自相关、能段间相关等多个 summary，避免只针对已经看到的峰优化统计量。
4. **明确全局搜索流程。** 如果频率范围、时间窗口、预处理或峰选择是根据数据反复调整的，模拟也必须重复这些选择；否则 global p 值会偏乐观。
5. **检验先验敏感性。** 对 QPO 振幅、衰减率、频率和背景使用多组合理先验，报告 evidence/BF10 的变化；特别注意 log-uniform 先验的上下限会改变 prior volume。
6. **增加模型诊断。** 报告 Cholesky 失败比例、非有限 likelihood 比例、posterior 有效样本数、参数相关性和多 seed 稳定性；MCMC 接受率一个指标不够。

### P1：改善算法能力和性能

1. **把 dense GP 换成可扩展后端。** 当前每次 likelihood 需要 dense Cholesky，时间点多时是 O(N³)；可以增加 celerite2、稀疏 GP 或状态空间实现，并用同一 callable 协议保持 API 兼容。
2. **向量化和分块 WWZ。** 对超长光变曲线提供 chunk、并行和缓存频率三角函数的选项；明确内存复杂度，因为 `power`、`n_eff`、`amplitude` 都是二维矩阵。
3. **增加 cross-DCF 和多通道分析。** 当前 DCF 是单序列自相关；GRB 常需能段、探测器或不同时间窗之间的时延比较，应设计两序列输入和不对称误差输出。
4. **改善峰拟合。** 给出边界峰、非对称峰、多峰重叠和峰拟合协方差的明确状态；可选 bootstrap 或 posterior peak uncertainty，而不只返回高斯 sigma。
5. **统一统计量协议。** 让每个结果对象提供 `coordinate`、`statistic`、`higher_is_stronger` 和 `unit`，这样自定义方法和显著性流程不必猜 `frequency`/`period`/`lag` 键名。

### P2：改善 API 和用户体验

1. **增加类型标注和 API 参考生成。** 为数组、callable、mapping 和返回类型添加 typing；用 Sphinx/MkDocs 从 docstring 生成可搜索的 API 页，并在每个参数说明“单位、形状、默认值、异常”。
2. **提供 DataFrame/xarray 适配层。** 允许用户保留列名、时间单位和能段坐标，同时内部仍转换为 NumPy；结果对象可以带 `attrs`，减少单位丢失。
3. **增加结构化日志。** MCMC、nested sampling 和显著性模拟使用 `logging` 而不是直接 `print`，让 notebook、CLI 和 CI 可以分别控制日志等级和进度条。
4. **提供命令行入口。** 例如 `burstqpo search-lsp config.yml`、`burstqpo significance config.yml`，固定配置、输出目录和 metadata，使批量 GRB 分析不必重复写脚本。
5. **统一异常类型和警告。** 对“网格为空”“样本不足”“COI 无有效点”“旧文件缺字段”等情况使用专门异常或结构化 warning，并带出建议的修复动作。
6. **改善图形可读性。** 增加单位标签、可选英文/中文标签、色标范围、NaN/COI 图例和无障碍色图；目前 Times New Roman/MathText 是固定风格，应允许用户传 rcParams。

### P2：文档和社区

1. 给每个函数增加最小可运行 doctest，并在 CI 中执行文档代码。
2. 增加“从事件到分箱曲线”“如何选择频率网格”“如何解释 BF10”“如何报告非探测”的 FAQ。
3. 发布几组不含敏感数据的标准 synthetic fixtures，附带期望频率、注入参数和统计阈值。
4. 建立 issue 模板：bug、科学方法问题、性能、文档和新算法分别收集环境、最小数据和复现命令。
5. 在 release note 中明确 API 兼容策略，尤其是 `MCMCResult` 的旧式四元组解包和 `methods` 兼容导入何时弃用。

## 18. API 快速索引

下面的清单可用作“有没有漏看函数”的目录：

```text
周期搜索
  lomb_scargle / lsp / compute_lomb_scargle / compute_lsp
  wwz / compute_wwz / project_wwz
  jurkevich / compute_jurkevich
  dcf / compute_dcf
  z2n / compute_z2n
HHT / PHHT
  hht / phht / plot_hht
候选峰
  find_periodogram_peaks
  find_lomb_scargle_peaks / find_wwz_peaks / find_jurkevich_peaks
  find_dcf_peaks / find_z2n_peaks
Z2n 统计
  z2n_single_pvalue / global_pvalue_from_trials
  z2n_local_threshold / z2n_global_threshold / estimate_z2n_trials
模型
  fred_model / fred / ercod_model / ercod
  gaussian_model / gaussian_function / gaussian
  constant_background_model / constant_background
  linear_background_model / linear_background
  polynomial_background_model / polynomial_background
  add_mean_models
Gaussian process / Bayesian
  burstqpo.kernels: red_noise_kernels / qpo_kernels / sum_kernels
  red_noise_kernels / qpo_kernels / sum_kernels / gp_qpo_conditional / gp_predictive
  gp_likelihood / gp_fit / gp_compare_models / GPModelSpec / set_prior / save_summary
  result.gp_predict_qpo / result.gp_predict
  GP 结果使用 gp_ 前缀的拟合、比较和预测入口
  run_mcmc / run_nested / bayes_factor / calculate_log_evidence / run_nested_sampling
模拟和显著性
  simulate_light_curves / calculate_significance
绘图
plot_mcmc_corner / plot_mcmc_fit / plot_gp_fit / plot_gp_model_comparison / plot_gp_decomposition / plot_lomb_scargle(peak_label_mode="annotation"|"legend")
  plot_wwz(power_scale="auto", show_colorbar=True, show_colorbar_label=True)
  plot_jurkevich / plot_dcf / plot_z2n
  result.find_peaks(...) / result.plot_*(...)
  MCMCResult.plot_corner(...) / plot_fit(...) / gp_predict_component(...)
结果对象
  WWZResult / HHTResult / LombScargleResult / JurkevichResult / DCFResult
  Z2nResult / MCMCResult / NestedResult / NestedResults / GPModelComparisonResult / LightCurveSimulationResult
  PeakSignificance / SignificanceResult / SignificanceResults
引用
  Reference / REFERENCES / references_for / cite_for / cited_by
  function.references() / function.cite() / function.refer_paper()
  result.references() / result.cite() / result.refer_paper()
```

如果你要把分析结果用于论文，建议同时保存原始输入、配置文件、posterior NPZ、metadata JSON、显著性 NPZ、代码版本和运行环境；只保存一张峰图无法让别人复核搜索范围、先验或试验次数。

## 19. 全部功能的分模块完整示例

本章把前文的 API 串成可以直接复制的最小工作流。示例使用合成数据，目的是展示调用顺序、结果字段和文件保存方式；真实 GRB 分析必须替换为实际数据、合理采样长度、仪器响应和经过校准的零假设模拟。

除特别说明外，下面各小节都可以在同一个 Python 会话中依次运行。若要单独复制某一节，请先运行这个公共 fixture：

~~~python
import numpy as np
from pathlib import Path

out = Path("out")
out.mkdir(exist_ok=True)
rng = np.random.default_rng(1)
t = np.sort(rng.uniform(0, 20, 500))
dy = 0.2 + 0.1 * rng.random(t.size)
y = 2 * np.sin(2 * np.pi * 1.5 * t) + rng.normal(0, dy)
~~~

### 19.1 LSP/GLSP：搜索、找峰、画图、保存

~~~python
import numpy as np
from burstqpo import lomb_scargle, LombScargleResult

rng = np.random.default_rng(1)
t = np.sort(rng.uniform(0, 20, 500))
dy = 0.2 + 0.1 * rng.random(t.size)
y = 2 * np.sin(2 * np.pi * 1.5 * t) + rng.normal(0, dy)

result = lomb_scargle(
    t, y, uncertainty=dy, mode="auto",
    frequency_min=0.1, frequency_max=4, frequency_step=0.002,
    time_unit="s",
)
peaks = result.find_peaks(top_n=3, prominence=0.02)
for peak in peaks:
    print(peak["frequency"], peak["period"], peak["frequency_err"])
result.plot_lomb_scargle(show_peaks=True, save_path="out/lsp.png")
result.plot_lomb_scargle(
    show_peaks=True, peak_label_mode="legend",
    peak_kwargs={"top_n": 3}, save_path="out/lsp_legend.png",
)
path = result.save_npz("out/lsp")
restored = LombScargleResult.load_npz(path)
assert restored.mode == result.mode
print(result.cite(style="text"))
~~~

不带 uncertainty 或显式 mode="lsp" 时运行普通 LSP；mode="glsp" 则要求所有误差严格为正。四个别名 lsp、compute_lomb_scargle、compute_lsp 的参数和返回值完全相同。

### 19.2 WWZ：时频图、COI、投影和峰

~~~python
from burstqpo import wwz, WWZResult

freq = np.linspace(0.5, 5.0, 240)
wwz_result = wwz(
    t, y, frequencies=freq, uncertainty=dy,
    tau=np.linspace(t.min(), t.max(), 180),
    c=0.0125, time_unit="s",
)
projection = wwz_result.project(use_coi=True)
peaks = wwz_result.find_peaks(top_n=3, use_coi=True)
wwz_result.plot_wwz(
    show_coi=True, show_projection=True, show_light_curve=True,
    show_peaks=True, power_scale="auto", show_colorbar_label=False,
    save_path="out/wwz.png",
)
wwz_result.plot_wwz(show_colorbar=False, save_path="out/wwz_without_colorbar.png")
wwz_path = wwz_result.save_npz("out/wwz")
assert WWZResult.load_npz(wwz_path).power.shape == wwz_result.power.shape
~~~

也可以直接调用 `project_wwz(power, tau, frequency, c, use_coi, time_bounds)`；compute_wwz 是 wwz 的别名。传入 `uncertainty` 会改变局部拟合，省略则不加测量误差权重。COI 外的边缘功率不应与中间区域等量解释。若自动模式检测到动态范围过大，会提示并切换到对数色阶；可传 `power_scale="linear"` 或 `power_scale="log"` 覆盖自动选择。

### 19.3 Jurkevich：周期方差最小值

~~~python
from burstqpo import jurkevich

periods = np.linspace(0.5, 5.0, 500)
jv = jurkevich(t, y, periods, m=10, time_unit="s")
best = jv.find_peaks(top_n=1)[0]
print("period =", best["period"], "v_norm =", best["v_norm"])
jv.plot_jurkevich(show_peaks=True, save_path="out/jurkevich.png")
jv.save_npz("out/jurkevich")
~~~

v_norm 越小越像周期；统一峰接口内部搜索的是 1 - v_norm，不能直接对 v_norm 使用 argmax。compute_jurkevich 是同签名别名。

### 19.4 DCF：离散自相关和 lag 峰

~~~python
from burstqpo import dcf

dcf_result = dcf(t, y, delta_tau=0.05, c=0.12, max_tau=8, time_unit="s")
for peak in dcf_result.find_peaks(top_n=2, min_period=0.5):
    print("lag =", peak["lag"], "FWHM =", peak["fwhm"], "HWHM =", peak["hwhm"])
dcf_result.plot_dcf(show_peaks=True, save_path="out/dcf.png")
dcf_result.save_npz("out/dcf")
~~~

这里的 DCF 是单序列自相关，不是两条曲线之间的 cross-DCF；配对不足的 lag bin 是 NaN，应先检查 pair_count。

### 19.5 Z²n：事件级搜索、p 值和试验校正

~~~python
from burstqpo import (
    z2n, z2n_single_pvalue, global_pvalue_from_trials,
    z2n_local_threshold, z2n_global_threshold, estimate_z2n_trials,
)

event_candidates = np.sort(rng.uniform(0, 40, 3000))
keep = 0.25 + 0.65 * (
    0.5 + 0.5 * np.sin(2 * np.pi * 1.25 * event_candidates)
)
events = event_candidates[rng.random(event_candidates.size) < keep]
frequencies = np.linspace(0.2, 3.0, 1000)
z = z2n(events, frequencies=frequencies, n_harmonics=2, time_unit="s")
peak = z.find_peaks(top_n=1)[0]
print(peak["local_pvalue"], peak["global_pvalue"])
print(z2n_single_pvalue(z.statistic[peak["index"]], n_harmonics=2))
print(global_pvalue_from_trials(0.001, z.n_trials))
print(z2n_local_threshold("0.1%", 2))
print(z2n_global_threshold("0.1%", 2, z.n_trials))
print(estimate_z2n_trials(events, frequencies))
z.plot_z2n(show_peaks=True, save_path="out/z2n.png")
z.save_npz("out/z2n")
~~~

z2n 也可用 frequency_min/frequency_max/frequency_step 自动建网格；compute_z2n 是别名。解析 p 值基于均匀相位渐近卡方分布，复杂曝光窗应使用事件级 Monte Carlo。

### 19.6 统一峰搜索：自定义一维 score

~~~python
from burstqpo.algorithms.peaks import find_periodogram_peaks

coordinate = np.linspace(0.1, 5.0, 1000)
score = np.exp(-0.5 * ((coordinate - 1.5) / 0.03) ** 2)
peaks = find_periodogram_peaks(
    coordinate, score, top_n=1, prominence=0.01,
    distance=10, fit_width=5, coordinate_is_frequency=True,
)
print(peaks[0]["frequency"], peaks[0]["period"])
~~~

### 19.6.1 HHT 和 PHHT：EMD、CEEMDAN 与参数优化

~~~python
import numpy as np
import matplotlib.pyplot as plt
from burstqpo import HHTResult, hht, phht
from burstqpo.visualization import plot_hht

time = np.linspace(0.0, 2000.0, 1200)
offset = time - 1000.0
envelope = np.exp(-0.5 * (offset / 150.0) ** 2)
phase_main = 2 * np.pi * (0.035 * time - 7.5e-6 * offset**2)
phase_slow = 2 * np.pi * (0.010 * time + 3.0e-6 * offset**2)
s1 = 100 * envelope
s2 = 10 * envelope * np.sin(phase_main)
s3 = envelope * (5 * np.sin(phase_slow) + 2 * np.sin(2 * np.pi * 0.055 * time))
values = s1 + s2 + s3

emd = hht(time, values, decomposition="emd", max_imfs=4,
          max_siftings=60, time_unit="s")
ceemdan = hht(time, values, decomposition="ceemdan", ensemble_size=16,
              noise_scale=0.01, max_imfs=4, max_siftings=60,
              random_state=42, time_unit="s")
optimized = phht(time, values, ensemble_size=16,
                 noise_scales=np.linspace(0.001, 0.02, 5), max_imfs=4,
                 max_siftings=60, random_state=42, time_unit="s")

assert isinstance(optimized, HHTResult)
assert np.allclose(values, emd.imfs.sum(axis=0) + emd.residual)
print(ceemdan.instantaneous_frequency.shape)
print(optimized.noise_amplitudes, optimized.orthogonality)
optimized.save_npz("out/phht.npz")
restored = HHTResult.load_npz("out/phht.npz")
assert restored.hilbert_spectrum.shape == optimized.hilbert_spectrum.shape

for result, filename in (
    (emd, "out/hht_emd.png"),
    (ceemdan, "out/hht_ceemdan.png"),
    (optimized, "out/hht_phht.png"),
):
    figure, _ = plot_hht(
        result, frequency_range=(0.0, 0.05), frequency_scale=1.0,
        frequency_label="Frequency (Hz)", save_path=filename, show=False,
    )
    plt.close(figure)
~~~

HHT 的分解方式由 `decomposition` 选择；PHHT 的噪声候选、随机种子和负频率过滤参数必须随结果一起记录。`plot_hht` 默认只显示单个振幅着色的 Hilbert 时频面板，使用结果对象中已经计算好的瞬时振幅和瞬时频率。需要同时检查光变曲线和 IMF 时传入 `show_signal=True`。`instantaneous_frequency` 是每个 IMF 的数组，不是单个全局频率；边缘点和低振幅点应结合 Hilbert 谱及重复模拟解释。示例直接显示以秒为时间单位的 Hz 频率，并只显示 `0–0.05 Hz`，这些设置只改变图形显示，不裁剪结果对象中的完整频谱。

### 19.7 均值模型、GP 核和单点 likelihood

~~~python
from burstqpo.models import (
    fred_model, ercod_model, constant_background_model,
    linear_background_model, polynomial_background_model,
    fred, ercod, constant_background, linear_background,
    polynomial_background, add_mean_models,
)
from burstqpo.bayesian import gp_likelihood, gp_qpo_conditional, gp_predictive
from burstqpo.kernels import qpo_kernels, red_noise_kernels, sum_kernels

theta = np.array([3.0, 0.0, 0.1, 0.3, 2.0, 0.5,
                  np.log(0.08), np.log(2.0),
                  np.log(0.02), np.log(1.0), np.log(1.5)])
mean = add_mean_models(fred((0, 1, 2, 3, 4)), constant_background(5))
red = red_noise_kernels((6, 7))
qpo = qpo_kernels((8, 9, 10))
kernel = sum_kernels(red, qpo)
cov = kernel(t, theta)
loglike = gp_likelihood(theta, t, y, dy, mean, kernel)
qpo_mean, qpo_cov = gp_qpo_conditional(
    theta, t, y, dy, mean, kernel, qpo,
    prediction_time=np.linspace(t.min(), t.max(), 200),
)
fred_values = fred_model(t, theta[:5])
ercod_values = ercod_model(t, (*theta[:5], 0.8))
background = constant_background_model(t, [0.5])
linear = linear_background_model(t, [0.5, 0.02])
polynomial = polynomial_background_model(t, [0.5, 0.02, -0.001])
ercod_component = ercod((0, 1, 2, 3, 4, 5))
linear_component = linear_background((5, 6), time_origin=0.0)
polynomial_component = polynomial_background((5, 6, 7), time_origin=0.0)
print(ercod_component(t, theta).shape)
print(linear_component(t, theta).shape)
print(polynomial_component(t, theta).shape)
~~~

gp_red_noise 使用 log 振幅/log 衰减率，gp_qpo 另加 log QPO 频率；gp_qpo_conditional 返回的是单个参数向量条件下的潜在 QPO。gp_likelihood 遇到非法协方差会返回 -np.inf，便于采样器拒绝。需要预测完整光变时使用 gp_predictive，而不是只画 QPO 子分量。

### 19.8 H1 先验、MCMC、后验属性和 QPO 重建

~~~python
from burstqpo import run_mcmc, MCMCResult
from burstqpo.bayesian import set_prior

prior = set_prior([
    ("uniform", 0.1, 8.0), ("uniform", -0.2, 0.2),
    ("uniform", 0.03, 0.4), ("uniform", 0.05, 0.8),
    ("uniform", 0.5, 4.0), ("uniform", 0.1, 3.0),
    ("uniform", np.log(1e-4), np.log(2.0)),
    ("uniform", np.log(0.1), np.log(20.0)),
    ("uniform", np.log(1e-4), np.log(2.0)),
    ("uniform", np.log(0.1), np.log(5.0)),
    ("uniform", np.log(0.5), np.log(5.0)),
])
fit_t, fit_y, fit_dy = t[::20], y[::20], dy[::20]
posterior = run_mcmc(
    fit_t, fit_y, fit_dy, prior,
    {"initial": theta, "start_scale": np.full(theta.size, 0.02),
     "n_walkers": 24, "n_steps": 100, "burn_in": 20, "thin": 2,
     "parameter_names": (
         "amplitude", "t_max", "sigma_rise", "sigma_decay", "nu",
         "background", "log_a_red", "log_c_red",
         "log_a_qpo", "log_c_qpo", "log_f_qpo",
     )},
    gp_log_likelihood,
    model_group={"mean_function": mean, "kernel_function": kernel},
    output_path="out/posterior.npz", seed=7, model_id="demo_h1",
)
print(posterior.posterior_1sigma)
print(posterior.posterior.frequency)
posterior.save_metadata_json("out/posterior.json")
posterior.save_metadata_txt("out/posterior.txt")
curve = posterior.gp_predict_qpo(
    fit_t, fit_y, fit_dy, mean, kernel, qpo,
    prediction_time=np.linspace(fit_t.min(), fit_t.max(), 200),
    max_samples=128, random_state=7,
)
restored = MCMCResult.load_npz("out/posterior.npz")
fit_figure, (fit_axis, residual_axis) = restored.plot_fit(
    save_path="out/posterior_fit.png", random_state=7,
)
plt.close(fit_figure)
~~~

这里的 `run_mcmc` 才会启动 emcee。GP 核和 `gp_log_likelihood` 只是每个参数候选点
都会调用的模型计算，并不存在一个可以被后续步骤“复用”的独立 GP 运行结果。
`output_path` 保存完整的后验 NPZ；示例 `examples/gp_mcmc_tutorial.py` 还会保存
`fred_red_noise_qpo_metadata.json`、`fred_red_noise_qpo_metadata.txt`、角图 PNG 和
`fred_red_noise_qpo_reconstruction.npz`。真实分析应增加 `n_steps` 并检查接受率、
autocorrelation time、多 seed 稳定性；短示例链只用于演示 API。

该教程脚本的两个入口签名是
`run_tutorial(output_dir=None, problem=None)` 和
`run_nested_hypothesis_comparison(output_dir=None, problem=None)`。`problem` 是脚本内部
`_build_problem()` 返回的数据/模型字典；通常保持 `None`，只有想让两个阶段明确共享
同一份合成数据时才传入它。`run_tutorial` 返回
`(MCMCResult, MCMCResult, posterior_path)`；第二个结果是从磁盘重新加载的对象。

### 19.9 Nested sampling、evidence 和 Bayes factor（不使用 MCMC）

~~~python
from burstqpo import calculate_log_evidence, bayes_factor

logz, logzerr, nested = calculate_log_evidence(
    fit_t, fit_y, fit_dy, gp_log_likelihood,
    {"mean_function": mean, "kernel_function": kernel},
    prior.prior_transform, ndim=theta.size,
    nlive=100, dlogz=0.3, seed=7,
)
bf10 = bayes_factor(logz, logz - 2, log_input=True)
print(logz, logzerr, bf10)
~~~

`calculate_log_evidence` 内部运行的是 dynesty nested sampling，不会调用 emcee MCMC。
它通过先验空间积分 likelihood 得到 `logZ`，再由
`BF10 = exp(logZ_H1 - logZ_H0)` 比较 H1 与 H0；因此 H0 和 H1 必须分别运行，
不能把 H1 的 MCMC 后验直接当作 H1 evidence。两种推断都会重复调用 GP likelihood，
但目标不同：MCMC 用于参数后验，nested sampling 用于模型证据。

完整的 H0/H1 教程可运行 `python examples/gp_mcmc_tutorial.py`。它用 `gp_fit` 做 H1
MCMC，用 `gp_compare_models` 做 H0/H1 nested 比较，把 BF 摘要保存到
`examples/gp_mcmc_output/fred_red_noise_vs_qpo_evidence.json`，并把两个
`NestedResult`（包括 raw samples、posterior samples、权重、logZ 历史和观测数据）
保存到 `fred_red_noise_h0_nested_result.npz` 与 `fred_red_noise_h1_nested_result.npz`。
`run_nested_sampling` 是 `calculate_log_evidence` 的兼容别名；`bayes_factor` 只比较
已经算好的 evidence。

多模型比较可以直接使用 `GPModelSpec` 和 `gp_compare_models`：

```python
from burstqpo.bayesian import GPModelSpec, gp_compare_models

models = {
    "H0": GPModelSpec(prior_h0, mean, kernel_h0, h0_names),
    "H1": GPModelSpec(prior_h1, mean, kernel_h1, h1_names),
    "H2": GPModelSpec(prior_h2, mean, kernel_h2, h2_names),
}
comparison = gp_compare_models(
    time, counts, errors, models=models,
    output_dir="out/gp_models", output_policy="error",
)
log_bf20 = comparison.log_bayes_factor("H2", "H0")
```

### 19.9.1 红噪声假阳性：为什么必须比较 H0/H1

`examples/gp_celerite_tutorial.py` 会真实生成一条 H1 模拟光变曲线，使用 celerite2
分别拟合 H0/H1，保存 `NestedResult`，并用 H1 后验生成完整 GP 预测和 QPO 子分量图：

```powershell
uv run python examples/gp_celerite_tutorial.py
```

`examples/gp_false_positive_model_comparison.py` 用本库的 `red_noise_kernels`、`qpo_kernels`、
`gp_log_likelihood` 和 `calculate_log_evidence` 做一个完整的 null 实验。数据由

\[
y \sim \mathcal N\left(m,\ K_{\rm red}+\operatorname{diag}(\sigma_i^2)\right)
\]

真实生成模型明确没有 QPO（H0）。脚本随后对同一数据分别积分 H0 和 H1 的先验空间，
并计算 `BF10 = exp(logZ_H1 - logZ_H0)`。H1 的 nested samples 还被用于画出最大似然
条件 QPO 曲线；这条曲线可能看起来很有周期性，但它不是模型证据。脚本同时重复若干
个独立的 H0 数据集，输出 null 校准图，检查假阳性 BF 是否系统性偏向 H1。

```powershell
uv run python examples/gp_false_positive_model_comparison.py
```

默认结果保存到 `examples/gp_false_positive_output/`：

- `red_noise_false_positive.png`：在同一光变曲线上叠加 H1 条件 QPO、周期图峰、
  H1 非零 QPO 后验与 H0/H1 的 `ln Z`、`ln BF10`；
- `h1_nested_posterior_corner.png`：H1 QPO 的振幅、衰减率和频率角图；直接用
  nested posterior 权重做一维/二维 KDE，并在 `log10` 坐标上画 68%/95% 区域；
  对角标题给出物理量的加权中位数和 68% 区间；
- `null_ensemble_logbf10.png`：多个无 QPO 数据集的 `ln BF10`；
- `red_noise_data_and_nested_results.npz`：数据、H0/H1 nested samples、`logz` 和 `logzerr`；
- `model_comparison_summary.json`：先验、随机种子、证据、`lnBF10`、其传播误差和 BF 摘要。

当前示例使用 112 个等间隔时间点、真实背景 1、红噪声参数
`a_red=0.025, c_red=0.65` 和测量误差 0.04。这里
`lnBF10 = lnZ_H1 - lnZ_H0`，误差示意采用两个 nested evidence 误差的平方和开方；
当 `|lnBF10|` 小于该误差时，应解释为证据不能区分模型，而不是强行选择某一假设。
NPZ 还保存 H0/H1 的 `logwt` 和 `logl`，用于从 nested samples 恢复加权后验和最大
似然点。JSON 的 `H1_QPO_posterior` 同时保存振幅、衰减率、频率、周期、阻尼时间、
相干周期数和品质因子的中位数、68% 区间及最大似然值。

该示例的数值是实际 GP 多元正态抽样和 dynesty 证据积分的结果，不是手工指定的 BF。
教学默认使用较小的 `nlive` 和 null 样本数；发表分析应增加 `nlive`、收紧 `dlogz`、
增加 null simulations，并用多个随机种子检查证据稳定性。

### 19.10 后验预测显著性和模拟文件

~~~python
from burstqpo import simulate_light_curves, calculate_significance, lsp
from burstqpo.significance import LightCurveSimulationResult

# 显著性零假设必须没有 QPO：单独拟合 FRED + 背景 + 红噪声 H0。
h0_prior = set_prior([
    ("uniform", 0.1, 8.0), ("uniform", -0.2, 0.2),
    ("uniform", 0.03, 0.4), ("uniform", 0.05, 0.8),
    ("uniform", 0.5, 4.0), ("uniform", 0.1, 3.0),
    ("uniform", np.log(1e-4), np.log(2.0)),
    ("uniform", np.log(0.1), np.log(20.0)),
])
h0_posterior = run_mcmc(
    fit_t, fit_y, fit_dy, h0_prior,
    {"initial": theta[:8], "start_scale": np.full(8, 0.02),
     "n_walkers": 20, "n_steps": 100, "burn_in": 20, "thin": 2},
    gp_log_likelihood,
    model_group={"mean_function": mean, "kernel_function": red},
    seed=42, model_id="demo_h0",
)

sim = simulate_light_curves(
    h0_posterior, n_simulations=200, residual=True,
    random_state=42, save_path="out/simulated.npz",
)
print(sim.residuals.shape, sim.n_simulations)
sim_restored = LightCurveSimulationResult.load_npz("out/simulated.npz")

# 模拟开始前会打印 H0 包含红噪声核，以及默认测量噪声的来源。
sig = calculate_significance(
    h0_posterior, method=lsp, n_simulations=1000,
    method_kwargs={"frequencies": result.frequency, "mode": "auto"},
    residual=True, random_state=42, progress=True,
    save_path="out/significance.npz",
    simulation_save_path="out/significance_curves.npz",
)
peak_sig = sig.at(coordinate=1.5)
print(peak_sig.local_pvalue, peak_sig.global_pvalue)
print(sig.local_3sigma, sig.global_3sigma)
~~~

显著性必须使用不含 QPO 的 H0 posterior；观测与模拟必须固定相同的频率网格、预处理、峰选择和搜索范围。simulation_save_path 保存本次计算实际使用的残差曲线、后验样本索引和参数。

### 19.11 五类绘图入口和 extra_curves

~~~python
import matplotlib.pyplot as plt
from burstqpo.visualization import (
    plot_lomb_scargle, plot_wwz, plot_jurkevich,
    plot_dcf, plot_z2n, plot_mcmc_corner, plot_mcmc_fit,
)

plot_lomb_scargle(result, x_axis="period", log_x=True, show_peaks=True)
plot_wwz(wwz_result, show_coi=True, show_projection=True)
plot_jurkevich(jv, show_peaks=True)
plot_dcf(dcf_result, show_peaks=True)
plot_z2n(z, x_axis="frequency", show_peaks=True)
plot_mcmc_corner(posterior, parameters=["log_f_qpo"], truths={"log_f_qpo": np.log(1.5)})
fit_figure, (fit_axis, residual_axis) = posterior.plot_fit(
    components="auto", background=background,
    background_error=background_error,
    show_background=True, save_path="out/mcmc_fit.png", show=False,
)
result.plot_lomb_scargle(extra_curves=[
    {"values": sig.local_3sigma, "label": "local 3 sigma", "linestyle": "--"},
])
plt.close("all")
~~~

周期图绘图函数返回 `(figure, axis)`；`plot_wwz` 返回 `(figure, (main_ax, projection_ax))`；`plot_mcmc_corner` 返回 `(figure, axes)`；`plot_mcmc_fit` 返回拟合轴和可选残差轴。`extra_curves` 的 values 必须与横轴等长或为标量。发布图件时建议在 caption 中写明方法模式、频率/周期单位、是否使用 COI、阈值来自局部还是全局模拟，以及候选峰筛选参数。

### 19.12 结果对象、兼容别名和保存

~~~python
from burstqpo import (
    WWZResult, WWZResults,
    LombScargleResult, LombScargleResults,
    JurkevichResult, JurkevichResults,
    DCFResult, DCFResults, Z2nResult, Z2nResults,
    MCMCResult, MCMCResults, SignificanceResult, SignificanceResults,
)

assert WWZResults is WWZResult
assert LombScargleResults is LombScargleResult
assert JurkevichResults is JurkevichResult
assert DCFResults is DCFResult
assert Z2nResults is Z2nResult
assert MCMCResults is MCMCResult
assert SignificanceResults is SignificanceResult
~~~

所有结果类都是不可变 dataclass；数组按 NumPy 数组读取。save_npz 会自动补 .npz 并创建父目录，load_npz 使用 allow_pickle=False；旧字段名（例如 frequency/coordinate、simulated_best/simulated_max）会在支持的类中兼容读取。

### 19.13 引用、受限全局阈值和 WWZ 误差

```python
from burstqpo import lsp, wwz
from burstqpo.significance import SignificanceResult

print(lsp.references()[0].doi)
bibtex = lsp.cite(style="bibtex")

# Existing SignificanceResult objects keep the old array property behavior.
threshold = significance.global_1sigma
restricted = threshold(search_range=(0.5, 2.0))

# For a partial tau grid, Result methods use observation bounds for the COI.
wwz_result = wwz(
    t, y, frequencies=np.linspace(0.5, 5.0, 32),
    uncertainty=dy, tau=np.linspace(2.0, 8.0, 80),
)
projection = wwz_result.project(use_coi=True)
```

`threshold` 可以继续直接传给绘图函数；加上 `search_range` 时重新从该范围内的模拟最大值计算全局阈值。`uncertainty=None` 与旧的无测量误差 WWZ 路径一致，传入误差则启用逆方差权重。

### 19.14 单高斯求值与多个高斯联合拟合

以下示例独立可运行，使用 SciPy 的加权最小二乘估计两个高斯与背景。
观测误差假设为独立高斯且已知；返回的最优参数不是贝叶斯后验。

```python
import numpy as np
from scipy.optimize import least_squares
from burstqpo.models import gaussian_model, gaussian, constant_background, add_mean_models

# 已知局部 theta：直接求值；输出约 [6.0653, 10, 6.0653]。
print(gaussian_model([0.0, 1.0, 2.0], [10.0, 1.0, 1.0]))
print(float(gaussian_model(1.0, [10.0, 1.0, 1.0])))  # 10.0

mean = add_mean_models(
    gaussian((0, 1, 2)), gaussian((3, 4, 5)), constant_background(6),
)
# 全局 theta = [A1, center1, sigma1, A2, center2, sigma2, background]
truth = np.array([10, -1, 0.4, 6, 2, 0.6, 2.0])
time = np.linspace(-3, 4, 150)
errors = np.full(time.size, 0.3)
rng = np.random.default_rng(42)
counts = mean(time, truth) + rng.normal(0, errors)
initial = np.array([9, -0.9, 0.5, 5, 1.9, 0.7, 1.8])
lower = [0, -2, 0.05, 0, 1, 0.05, 0]
upper = [20, 0, 2, 20, 3, 2, 5]
fit = least_squares(lambda theta: (mean(time, theta) - counts) / errors,
                    initial, bounds=(lower, upper))
if not fit.success:
    raise RuntimeError(fit.message)
theta_hat = fit.x
fitted_values = mean(time, theta_hat)
first_peak = gaussian((0, 1, 2))(time, theta_hat)
print(theta_hat)

# 任意 N 个独立高斯，背景放在最后：
n_peaks = 3
many = add_mean_models(
    *(gaussian(tuple(range(3*i, 3*i+3))) for i in range(n_peaks)),
    constant_background(3*n_peaks),
)
print(many(time, [10, -1, .4, 6, 2, .6, 2, .5, .2, 2]).shape)
```

如需同时拟合相关红噪声，可在上例之后运行下面的 GP/MCMC 示例：

```python
from burstqpo import gp_fit
from burstqpo.bayesian import set_prior
from burstqpo.kernels import red_noise_kernels

# 末尾新增 log_a_red、log_c_red；振幅 a 是协方差尺度，单位为观测量平方。
kernel = red_noise_kernels((7, 8))
prior = set_prior([
    ("uniform", lo, hi) for lo, hi in zip(lower, upper)
] + [("uniform", np.log(1e-4), np.log(2.0)),
     ("uniform", np.log(0.1), np.log(20.0))])
posterior = gp_fit(
    time, counts, errors, prior, mean, kernel, sampler="mcmc",
    sampler_config={
        "initial": np.r_[theta_hat, np.log(0.01), np.log(2.0)],
        "start_scale": np.full(9, 0.01), "n_walkers": 24,
        "n_steps": 100, "burn_in": 20, "thin": 2,
    },
    parameter_names=("A1", "center1", "sigma1", "A2", "center2", "sigma2",
                     "background", "log_a_red", "log_c_red"),
    seed=42, progress=False,
)
print(posterior.posterior_1sigma)
posterior.save_npz("out/two_gaussians.npz")
```

100 步仅用于演示接口，不能据此认定后验收敛。真实分析应增加采样并检查诊断；
若优化结果落在边界，先选择严格处于先验内部的合法初值。当前例子通过不同中心区间
标记两个峰，该先验本身有科学含义，不能在查看结果后随意调整以夸大 evidence。

## 20. 文档同步维护规范

### 20.1 修改代码时的强制步骤

任何公开接口变化都必须和文档一起提交，不能先改代码、以后“有空再补说明”。公开接口包括：__all__ 中的函数/类、顶层导入名、结果对象的公开属性和方法、绘图关键字参数、NPZ 字段以及兼容别名。

提交前按以下顺序检查：

1. 用 inspect.signature 或源码核对新旧签名、默认值、参数顺序、单位和返回类型。
2. 更新第 4–13 章中对应的 API 说明；如果是全新主题，先在目录增加章节。
3. 在第 19 章添加最小可运行示例；示例必须包含导入、输入构造、调用、结果读取和必要的保存/绘图。
4. 更新第 18 章 API 快速索引和本章 20.2 的源码映射。
5. 如果用户入口、依赖或功能列表改变，同步更新 README.md。
6. 增加行为测试，并运行 uv run python -m pytest -q；至少确认 tests/test_documentation.py 通过。

### 20.2 源码到文档章节映射

`burstqpo/results.py` 中结果对象的便捷调用入口也在第 6、9、12 节维护了显式参数签名和参数说明。

| 源码位置 | 公开能力 | 主文档章节 |
| --- | --- | --- |
| burstqpo/algorithms/lomb_scargle.py | LSP/GLSP、四个别名、LSP 峰 | 第 4.1、5、19.1 |
| burstqpo/algorithms/wwz.py | WWZ、投影、峰、COI | 第 4.2–4.3、5、19.2 |
| burstqpo/algorithms/jurkevich.py | Jurkevich、峰 | 第 4.4、5、19.3 |
| burstqpo/algorithms/dcf.py | DCF、自相关峰 | 第 4.5、5、19.4 |
| burstqpo/algorithms/z2n.py | Z²n、p 值、阈值、试验数 | 第 4.6、7、19.5 |
| burstqpo/algorithms/hht.py、burstqpo/visualization.py | HHT（EMD/CEEMDAN）、PHHT、Hilbert 谱和 `plot_hht` | 第 4.7、6、12、18、19.6.1 |
| burstqpo/algorithms/peaks.py | 统一峰搜索 | 第 5、19.6 |
| burstqpo/models.py、mean_model.py | FRED/ERCOD/高斯、背景、`*_function` 工厂、组合模型、兼容导出 | 第 8、19.7、19.14 |
| burstqpo/kernels.py | 无采样器前缀的红噪声/QPO/组合核公共入口 | 第 9.1、18、19.7 |
| burstqpo/bayesian/gp.py | GP 条件化、预测和底层核实现 | 第 9.2–9.6、19.7 |
| burstqpo/bayesian/likelihood.py | GP likelihood | 第 9.5、19.7 |
| burstqpo/bayesian/prior.py | set_prior 与 transform | 第 9.8、19.8 |
| burstqpo/mcmc.py、bayesian/mcmc.py | MCMC、MCMCResult、兼容别名 | 第 9.7–9.8、19.8 |
| burstqpo/bayesian/evidence.py | evidence、nested、BF10 和进度显示 | 第 10、19.9 |
| burstqpo/bayesian/inference.py | GP 拟合、H0/H1 比较和具名比较结果 | 第 9.6–9.7.1、19.9 |
| burstqpo/significance.py | GP 后验模拟进度、H0 模拟模型提示、显著性和结果对象 | 第 11、19.10 |
| burstqpo/references.py | Reference 注册表和 citation API | 第 2.4、19.13 |
| burstqpo/visualization.py | 周期图和 Lomb–Scargle 峰标注/图例模式、WWZ 线性/对数功率映射和色条选项、MCMC corner/拟合残差、GP 拟合和 H0/H1 对照绘图入口 | 第 12、12.3、19.1、19.2、19.11 |
| burstqpo/results.py | 周期图/HHT/MCMC/Nested 结果字段、保存、拟合残差绘图、GP 后验预测与进度条 | 第 4.7、6、9.10–9.13、10.3、13、19.12 |
| burstqpo/__init__.py、主题 __init__.py | 顶层与主题导入路径 | 第 2、18、20 |

### 20.3 如何判断文档仍然完整

自动测试只检查“公开名称是否在主文档出现”，不能替代人工核对语义。每次 API 变更还要确认：

- 参数表是否包含新默认值、形状和单位；
- 示例是否仍能运行，且没有使用已经删除的字段；
- 返回对象字段、保存字段和旧文件兼容策略是否一致；
- 统计解释是否与实现相符，尤其是局部/全局 p 值、COI、先验归一化和 BF10；
- README.md、教程脚本和测试是否与主文档描述一致。

如果功能被删除或重命名，不要简单删掉旧说明：在对应章节增加“迁移说明”，写清旧调用、替代调用和兼容期限。这样这份文档才能在以后每次更新时继续作为可靠的唯一说明来源。
