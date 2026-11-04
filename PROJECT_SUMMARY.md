# mfGARCH Python — 项目说明

Python 版 GARCH-MIDAS（混合频率 GARCH）实现，参考 R 包
[`mfGARCH`](https://cran.r-project.org/package=mfGARCH) 的模型设定与接口习惯。

本文档描述**当前代码实际实现的内容**，不包含规划中或未实现的功能。

## 1. 项目结构

```
mf-GARCH-python-main/
├── mfgarch/
│   ├── __init__.py              # 公开 API（版本 0.2.0）
│   ├── core/
│   │   ├── estimation.py        # fit_mfgarch / fit_simple_garch：校验、优化、组装模型
│   │   ├── model.py             # MFGARCHModel：结果、摘要、预测、绘图
│   │   └── optimizer.py         # MFGARCHOptimizer：似然、优化、标准误
│   ├── utils/
│   │   ├── weighting.py         # Beta 权重、tau、权重绘图
│   │   ├── validation.py        # 数据与参数校验
│   │   └── helpers.py           # 数据准备、方差比、信息准则等
│   ├── simulation/
│   │   └── simulate.py          # simulate_mfgarch / simple_garch / rv_dependent / two_component
│   └── data/
│       └── loader.py            # create_sample_data / load_sample_data / list_datasets
├── tests/test_basic.py          # 51 个单元测试
├── examples/basic_example.py    # 端到端示例（真实数据 + 模拟闭环）
├── quick_test.py                # 冒烟测试（7 项检查）
├── pyproject.toml               # 打包元数据（setup.py 只是兼容垫片）
├── requirements.txt             # 6 个运行时依赖
├── README.md / INSTALL.md / LICENSE
```

包内没有 `docs/`、`preprocessor.py`、`diffusion.py` 等历史遗留占位文件，也不依赖
`numba`、`scikit-learn` 或 `arch`。

## 2. 功能

### 估计
- `fit_mfgarch(data, y, x=None, K=0, low_freq="date", ...)`
  - 高斯或 Student-t 似然；
  - GJR 非对称短期成分（`gamma=True`）或对称 GARCH；
  - `beta.restricted` / `beta.unrestricted` 权重；
  - 最多两个低频协变量（`x_two`、`K_two`、`low_freq_two`、`weighting_two`）；
  - `control` 支持 `par.start`、`maxiter`、`n_starts`、`random_state`；
  - `multi_start=True` 使用带种子的多起点优化，结果可复现。
- `fit_simple_garch(...)`：`K=0` 的便捷封装。
- 返回 `MFGARCHModel`：`params`、`tau`、`g`、`df_fitted`、`llh`、`bic`、
  `variance_ratio`、`rob_std_err`、`opg_std_err`、`summary()`、`predict()`、
  `residuals()`、`aic()`、`plot()`、`diagnostic_plots()`。

### 长期成分的语义（与 R 包一致）
- `K` 按**低频周期**计数，不是按观测计数；`K` 必须小于样本中的周期数。
- `tau` 在同一个低频周期内恒定。
- 第 p 个周期的 `tau` 只使用**已完成的** p-1 … p-K 个周期的协变量，不使用当期的当期值，
  因此不存在前视偏差。
- 前 `K` 个周期的 `tau = exp(m)`（样本内无法构造更早的滞后）。

### 推断
- 标准误：HAC（Newey-West，Bartlett 核，`lag = floor(4*(n/100)^(2/9))`）
  sandwich 估计 `A^{-1} B A^{-1}`，以及 OPG 估计 `(S'S)^{-1}`；
- Hessian 与得分矩阵都用中心差分，步长 `1e-5 * max(1, |x|)`；
- Hessian 非正定时使用伪逆并发出警告；
- `BIC = -2*llh + k*log(n)`，`AIC = -2*llh + 2k`。

### 模拟
- `simulate_mfgarch`：AR(1) 协变量 → Beta 权重 → 长期成分 → GJR-GARCH → 收益率，
  输出 `date`、`return`、`covariate`、`period_start`、`tau_true`、`g_true`。
- `simulate_simple_garch`：输出 `date`、`return`、`g_true`。
- `simulate_mfgarch_rv_dependent`：协变量来自已实现波动率。
- `simulate_two_component_model`：两个不同频率的长期成分，额外输出 `period_start_two`。
- 所有模拟函数接受 `seed`，结果可复现；输出可直接传给 `fit_mfgarch`
  （估计器自己计算 `tau`/`g`，数据中不得包含这些保留列）。

### 数据
- `create_sample_data(kind, n_obs, seed)`：`basic`、`with_covariate`、`financial`、
  `two_component` 四种确定性样本。
- `load_sample_data(kind, n_obs=None, seed=2013)`：默认 `financial`（2000 行，
  `date`/`return`/`nfci`/`month`）。
- `two_component` 需要 `n_obs >= 600`（`low_freq_two=66` 且 `K_two=4`，周期数必须大于 K）。

## 3. 与 R 包的主要差异

| 项目 | R `mfGARCH` | 本项目 |
| --- | --- | --- |
| 标准误 | sandwich/HAC + OPG | 相同（两套都返回） |
| 权重方案 | Beta 限制/非限制 | 相同 |
| 双协变量 | 支持 | 支持（对数尺度相加） |
| 季节性 | `tau.forecast` 等辅助接口 | 未实现 |
| 多元/两成分估计 | 部分支持 | 仅支持模拟两成分，估计为单一长期成分 |

## 4. 已知限制

- 当协变量信号很弱时，`theta` 与 `w2` 近乎不可识别：不同的 `(theta, w2)` 组合可以给出
  几乎相同的 `tau`。此时 `theta` 可能顶到边界，但拟合出的 `tau` 仍然稳定。
- Student-t 的 `nu` 上界为 50，实际数据中经常顶在上界（说明尾部接近正态）。
- 不支持季节性、多元模型或两成分的联合估计。
- 似然计算是纯 Python 循环，`n=3000` 时一次拟合在数秒量级；未使用 numba。

## 5. 验证

```bash
python -m unittest discover -s tests -v   # 51 tests, OK
python quick_test.py                      # 7/7 checks passed
python examples/basic_example.py --no-plots
```

测试覆盖：权重函数、`tau` 的低频语义与因果性、数据加载与校验、模拟、估计、
手工似然一致性、BIC 公式、预测递推一致性、两套标准误、尺度等变性、错误路径。

## 6. 参考

- Engle, Ghysels & Sohn (2013), *Stock market volatility and macroeconomic
  fundamentals*, REStat 95(3).
- Conrad & Kleen (2020), *Two are better than one*, JAE 35(1).
