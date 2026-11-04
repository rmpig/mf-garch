# mfGARCH Python

A Python implementation of Mixed-Frequency GARCH (GARCH-MIDAS) models,
inspired by the R package [`mfGARCH`](https://cran.r-project.org/package=mfGARCH).

The package estimates and forecasts multiplicative component GARCH models in
which the conditional variance of (daily) returns is split into a short-term
GARCH component and a long-term component driven by covariates observed at a
lower frequency.

## Features

- **GARCH-MIDAS estimation** with Gaussian or Student-t innovations
- **Asymmetric short-term component** (GJR-GARCH through `gamma`) or plain GARCH
- **Beta weighting schemes**: `beta.restricted` (one shape parameter) and
  `beta.unrestricted` (two shape parameters)
- **One or two covariates** sampled at possibly different low frequencies
- **Simulation** of GARCH-MIDAS, GARCH and two-component processes
- **Forecasting** of the variance several steps ahead
- **Inference**: HAC (Newey-West) sandwich standard errors and OPG standard
  errors, AIC/BIC, variance ratio, diagnostic plots
- **Bundled sample datasets** so that everything runs out of the box

## Installation

```bash
pip install -e .
```

Only the runtime dependencies are required (`numpy`, `scipy`, `pandas`,
`matplotlib`, `statsmodels`, `seaborn`). Everything is pure Python: no
compiler and no optional accelerator is needed.

Python 3.8 or newer is supported.

## Quick start

```python
from mfgarch import fit_mfgarch, load_sample_data

data = load_sample_data("financial")     # date, return, nfci, month, ...

model = fit_mfgarch(
    data=data,
    y="return",
    x="nfci",
    low_freq="month",   # the frequency of the covariate
    K=12,               # 12 monthly lags = one year of memory
    gamma=True,         # GJR asymmetry in the short-term component
)

print(model)
print(model.summary())

model.plot()                              # tau, g and the fitted variance
forecasts = model.predict(horizon=10)     # 10-step-ahead variances
```

`K` counts **low-frequency periods, not observations**: with monthly data and
`K=12` the long-term component looks back one year.  `K` must be smaller than
the number of low-frequency periods in the sample.

## Model

The conditional variance is multiplicative:

```
r_t     = mu + sqrt(tau_t * g_t) * eps_t
tau_t   = exp(m + theta * sum_{k=1..K} phi_k(w1, w2) * (X_{p(t)-k} - mean))
g_t     = (1 - alpha - beta - gamma/2) + (alpha + gamma * 1[eps < 0]) * eps^2 + beta * g_{t-1}
```

where `p(t)` is the low-frequency period that observation `t` belongs to and
`phi_k` are Beta weights.  The long-term component is constant inside a
period and only uses **completed** periods, so no future information leaks
into the fit.  `tau` is normalised to have a mean of one and the short-term
component `g` carries the unit-variance GARCH recursion.

Two covariates are supported through `x_two`, `K_two`, `low_freq_two` and
`weighting_two`; their long-term effects are additive on the log scale.

## Simulation

```python
from mfgarch import simulate_mfgarch, fit_mfgarch

sim = simulate_mfgarch(
    n_days=2000, mu=0.02, alpha=0.06, beta=0.90, gamma=0.04,
    m=0.0, theta=0.6, w2=3.0, K=8, low_freq=5,
    psi=0.90, sigma_psi=0.20, seed=42,
)

# The estimator computes tau and g itself; only observed columns are used.
fit = fit_mfgarch(sim, y="return", x="covariate",
                  low_freq="period_start", K=8)
```

Simulated frames contain `date`, `return`, `covariate`, `period_start` and the
true components `tau_true` / `g_true`.  The estimator's own `tau`, `g` and
`fitted_var` columns are reserved: a data frame passed to `fit_mfgarch` may
not contain them.

`simulate_simple_garch`, `simulate_mfgarch_rv_dependent` and
`simulate_two_component_model` are available as well.

## Inference

`model.summary()` reports, for every parameter:

| column | meaning |
| --- | --- |
| `Estimate` | maximum-likelihood estimate |
| `Std_Error`, `t_Statistic`, `p_Value` | HAC (Newey-West) sandwich standard errors |
| `OPG_Std_Error`, `OPG_t_Statistic`, `OPG_p_Value` | outer-product-of-gradients standard errors |

The Hessian and the score matrix are computed with central differences using
an `1e-5 * max(1, |x|)` step, which keeps the sandwich estimator numerically
stable.  If the Hessian is not positive definite the pseudo-inverse is used
and a warning is emitted.

`model.aic()` and `model.bic` follow the usual definitions with
`BIC = -2 * llh + k * log(n)`.

## Bundled data

```python
from mfgarch import create_sample_data, load_sample_data, list_datasets

list_datasets()                                  # basic, with_covariate, financial, two_component
create_sample_data("basic", n_obs=100, seed=42)  # simulated, deterministic
load_sample_data("financial")                    # returns, nfci, month
```

Both helpers are deterministic for a given `seed`, which makes the examples
and the test-suite reproducible.

## Testing

```bash
python -m unittest discover -s tests -v
python quick_test.py
python examples/basic_example.py --no-plots
```

The suite covers the weighting scheme, the low-frequency semantics of `tau`,
data validation, simulation, estimation, forecasting, standard errors and the
error paths.  It runs in a few seconds and needs no network access.

## Known limitations

- `theta` and `w2` are only weakly identified when the covariate carries
  little signal: many `(theta, w2)` pairs produce almost the same `tau`.  The
  fitted `tau` (and therefore the forecasts) is stable even when the
  individual weights are not.
- The degrees of freedom of the Student-t likelihood have an upper bound of
  50 and often sit at that bound, which is the usual sign that the tails are
  close to Gaussian.
- Seasonality in the long-term component is not implemented.
- Only one long-term component is supported; the two-covariate model adds a
  second covariate to the same component.

## References

- Engle, R. F., Ghysels, E., & Sohn, B. (2013). Stock market volatility and
  macroeconomic fundamentals. *Review of Economics and Statistics*, 95(3),
  776-797.
- Conrad, C., & Kleen, O. (2020). Two are better than one: Volatility
  forecasting using multiplicative component GARCH models. *Journal of
  Applied Econometrics*, 35(1), 19-45.
