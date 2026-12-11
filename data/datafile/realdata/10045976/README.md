# Chemostat predator–prey data (`experiments/em_realdata.py`)

`C1_clean_xy.csv` is versioned so that `em_realdata.py` runs from a fresh clone. The other files of
this folder are not versioned.

- Source: B. Blasius, G. F. Fussmann, U. Gaedke, G. Weithoff, *Time series of long-term experimental
  predator-prey cycles*, figshare, 2019, doi:10.6084/m9.figshare.10045976 (file `C1.csv`). Cite the
  dataset when using it. figshare's metadata gives no licence: check it on the DOI page before reuse.
- Derived by `estimate_lotka_volterra.py` (in the original folder, not versioned): missing values
  removed, columns `X0` = algae (prey, 10^6 cells/ml), `Y0` = rotifers (predator, animals/ml).
  358 rows.
- sha256: `0ae2d9d8242dc02346aaa6cdc2dd57984140b2f26a0a4b267724a65758a1b274`
