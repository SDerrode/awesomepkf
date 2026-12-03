# Tutorials (notebooks)

Ten Jupyter notebooks live in the
[`notebooks/`](https://github.com/SDerrode/awesomepkf/tree/main/notebooks) directory of the
repository. They are executed in CI (`pytest --nbmake`), so they track the current API. Run them
from a clone:

```bash
pip install -e ".[notebooks]"
jupyter lab notebooks/
```

| # | Notebook | Content |
|---|---|---|
| 01 | [Getting started][nb01] | linear models, running the filter, visualising estimates, error metrics (MSE, NEES, NIS), PKF / EPKF / UPKF |
| 02 | [Nonlinear models][nb02] | EPKF, UPKF, PPF and PF — classical vs pairwise, sigma-point sets, particle count, comparison |
| 03 | [Sigma points][nb03] | the four UPKF sigma-point sets (`wan2000`, `cpkf`, `lerner2002`, `ito2000`) and their effect on accuracy |
| 04 | [Particle filters][nb04] | PPF and PF: number of particles, resampling, comparison with EPKF / UPKF |
| 05 | [A new model: Lotka–Volterra][nb05] | adding a nonlinear pairwise model (and its augmented version), filtering it |
| 06 | [FilterRunner and configuration][nb06] | orchestration with `FilterRunner` / `RunOptions`, parameter sweeps, replaying a JSON spec |
| 07 | [Smoothers][nb07] | pairwise smoothing, ±2σ envelope shrinkage, the Joseph form, choosing a smoother |
| 08 | [Real data and learning][nb08] | fitting the scalar PMM \((a, b, c, d, e)\) on a wind-farm series; PMM vs HMM |
| 09 | [Linear smoothers][nb09] | the six linear smoothers behind `Linear_PKS(method=...)` agree to round-off |
| 10 | [Learning and testing][nb10] | partial EM for back-action and observation memory; likelihood-ratio test for back-action |

[nb01]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_01_getting_started.ipynb
[nb02]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_02_nonlinear_models.ipynb
[nb03]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_03_sigma_points.ipynb
[nb04]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_04_particle_filters.ipynb
[nb05]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_05_new_model_lotkavolterra.ipynb
[nb06]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_06_filter_runner_and_config.ipynb
[nb07]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_07_smoothers.ipynb
[nb08]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_08_real_data_pkf_learning.ipynb
[nb09]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_09_linear_smoothers.ipynb
[nb10]: https://github.com/SDerrode/awesomepkf/blob/main/notebooks/tutorial_10_learning_and_testing.ipynb
