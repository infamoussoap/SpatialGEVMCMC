# Variational mean corrections for L-MQ

This package contains the existing VBC algorithms, adapted to the local
`package.l_mq` and `package.mcmc` implementations. It is importable from the
project root without installing this project. It includes no
saved experiment results or references to external project folders.

| Variant | Correction |
| --- | --- |
| VBC-1 | One constant location shift and one constant log-scale shift |
| VBC-2 | Joint spatial mean shifts in a nested Wendland basis |
| VBC-3 | A joint spatial correction at each supplied Laplace node |
| Adaptive VBC-2 | Verified rank doubling with approximation-only checks |
| Full-rank VBC-2 | Unrestricted joint nodal shifts using sparse Newton steps |

Location and log-scale means change jointly. Gaussian covariance,
hyperparameter sensitivity, and supplied mixing weights are preserved.
Correction fitting is deterministic. Adaptive posterior summaries use paired
Gaussian draws with initial seed `0` by default. No MCMC data enter fitting
or adaptive rank selection.

The objective uses bivariate Gauss-Hermite integration and a smooth finite
continuation of the GEV log likelihood. A full-support Gaussian can violate
the original GEV support; these are surrogate-objective corrections.
Optimizer convergence and numerical reliability are separate checks.

## Global and spatial corrections

```python
from package._shared.targets import load_target
from package.l_mq import LaplaceGEV
from package.l_mq_vbc import VBCSpatialGEV

model, audit, settings = load_target('Canada')
laplace = LaplaceGEV(model)
fit = laplace.fit()
vbc = VBCSpatialGEV(laplace, fit=fit, max_rank=64).prepare()

global_fit = vbc.fit_global()
spatial_fit = vbc.fit_spatial(rank=32)
```

Rank is the number of directions per field. A rank-`r` fit has `2*r`
coefficients, ordered as location coefficients followed by log-scale
coefficients. The returned `shift` has length `2*m`, with location nodal
shifts followed by log-scale nodal shifts; `station_shift` has shape
`(n_stations, 2)`, with location in column 0 and log scale in column 1.
`report` records convergence and objective diagnostics. The full-rank
solver optimizes all `2*m` nodal means.

VBC-3 requires hyperparameter nodes, conditional modes, station covariance
blocks, and fixed weights from a separately prepared nested integration:

```python
nested = vbc.fit_nested(nodes, modes, covariances, weights, rank=32,
                        initial=spatial_fit.coefficients)
```

No archived nested integration is required or loaded automatically.

## Full-rank and adaptive corrections

```python
from package.l_mq_vbc import SparseVariationalCorrection

problem = SparseVariationalCorrection(
    laplace.model, fit.theta_mean, fit.field_mean, vbc.modal_covariance)
full = problem.fit()
```

Adaptive rank selection also has a supplied summary provider and numerical
reliability gate. `regions` is an ordered mapping from names to boolean
station masks. Output folders below resolve inside this project:

```python
from package._shared.paths import ROOT
from package.l_mq_vbc import AdaptiveRankVBC, MQSummaryProvider
from package.l_mq_vbc import numerical_checker

folder = ROOT / 'results/Canada/l_mq_vbc'
summaries = MQSummaryProvider(fit, model, vbc.modal_covariance, regions,
                              folder / 'shared_mq', seed=0).prepare()
adapter = AdaptiveRankVBC(
    laplace, summaries, fit=fit, covariance=vbc.modal_covariance,
    max_rank=256,
    numerical_check=numerical_checker(summaries, folder / 'numerical'))
adaptive = adapter.run(verify_holdout=True)
```

An unsuccessful rank or numerical check is retained explicitly in the
result. A missing numerical gate does not certify a selected rank.
Adaptive stopping checks standardized changes in both location and
log-scale means, together with paired return-level functionals. Joint
return draws use `mu + shift_mu + c100(xi)*exp(eta + shift_eta)`.

The selected sparse inverse uses `numba` in addition to the existing JAX,
NumPy, and SciPy dependencies. The implementation follows the mean
correction principle in van Niekerk and Rue (2024),
<https://jmlr.org/papers/v25/21-1405.html>.
