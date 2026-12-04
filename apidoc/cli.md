# Command-line tools

Installing the package adds the following commands. Each filter command does two jobs: it
**simulates and filters** when given `--N`, or **filters a saved file** (e.g. written by
`awesomepkf-simulate`) when given `--data-filename`.

| Command | Module | Purpose |
|---|---|---|
| `awesomepkf-simulate` | `awesomepkf.run_simulator` | simulate a linear or nonlinear model, save the trajectory |
| `awesomepkf-pkf` | `awesomepkf.run_linear_pkf` | linear Pairwise Kalman Filter |
| `awesomepkf-epkf` | `awesomepkf.run_nonlinear_epkf` | Extended PKF |
| `awesomepkf-upkf` | `awesomepkf.run_nonlinear_upkf` | Unscented PKF |
| `awesomepkf-ppf` | `awesomepkf.run_nonlinear_ppf` | Pairwise Particle Filter |
| `awesomepkf-ukf` | `awesomepkf.run_nonlinear_ukf` | classical Unscented Kalman Filter (baseline) |
| `awesomepkf-pf` | `awesomepkf.run_nonlinear_pf` | classical bootstrap Particle Filter (baseline) |
| `awesomepkf-fit-pkf` | `awesomepkf.run_learn_pmm` | method-of-moments fit of the scalar PMM |
| — | `awesomepkf.run_dwy_equivalence` | check that the six linear smoothers agree (`python -m ...`) |

`awesomepkf-simulate --list-models` prints the available models (see the [catalogue](models.md)).
The filter commands accept `--config session.toml` to replay a saved session (model, sigma-point
set, particles, parameter overrides).

## Examples

```bash
# Linear: simulate, then filter with the PKF
awesomepkf-simulate --N 2000 --linear-model-name model_x1_y1_AQ_pairwise --data-filename testL.csv --s-key 303
awesomepkf-pkf      --linear-model-name model_x1_y1_AQ_pairwise --data-filename testL.csv --save-history --plot

# Nonlinear: simulate, then filter with EPKF, UPKF and PPF
awesomepkf-simulate --N 1000 --nonlinear-model-name model_x2_y1_pairwise --data-filename testNL.csv --s-key 303
awesomepkf-epkf --nonlinear-model-name model_x2_y1_pairwise --data-filename testNL.csv --save-history --plot
awesomepkf-upkf --nonlinear-model-name model_x2_y1_pairwise --data-filename testNL.csv --sigma-set wan2000 --plot
awesomepkf-ppf  --nonlinear-model-name model_x2_y1_pairwise --data-filename testNL.csv --n-particles 300 --plot
```

## Reference

The options below are the `--help` output of each command, captured when the documentation is built.

### awesomepkf-simulate

<!-- cli-help: awesomepkf-simulate awesomepkf.run_simulator -->

### awesomepkf-pkf

<!-- cli-help: awesomepkf-pkf awesomepkf.run_linear_pkf -->

### awesomepkf-epkf

<!-- cli-help: awesomepkf-epkf awesomepkf.run_nonlinear_epkf -->

### awesomepkf-upkf

<!-- cli-help: awesomepkf-upkf awesomepkf.run_nonlinear_upkf -->

### awesomepkf-ppf

<!-- cli-help: awesomepkf-ppf awesomepkf.run_nonlinear_ppf -->

### awesomepkf-ukf

<!-- cli-help: awesomepkf-ukf awesomepkf.run_nonlinear_ukf -->

### awesomepkf-pf

<!-- cli-help: awesomepkf-pf awesomepkf.run_nonlinear_pf -->

### awesomepkf-fit-pkf

<!-- cli-help: awesomepkf-fit-pkf awesomepkf.run_learn_pmm -->

### run_dwy_equivalence

<!-- cli-help: python awesomepkf.run_dwy_equivalence -->
