# ENSO data (§5 of the TSP paper, hal-05645741)

`enso_nino34_soi.csv` is the cached input of `experiments/paper_tsp/run_paper_section5_enso.py`,
versioned so that the paper's results do not depend on later NOAA revisions.

- Source: NOAA Climate Prediction Center, public domain.
  - `X0`: Niño 3.4 sea-surface temperature (°C), ERSSTv5,
    <https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.91-20.ascii>
  - `Y0`: standardised Southern Oscillation Index,
    <https://www.cpc.ncep.noaa.gov/data/indices/soi>
- Extracted on 2026-04-21 by the script above (file date); 903 months, 1951-01 to 2026-03.
- sha256: `45a80ec7b3ba2bd1cf39cf612db4f9b382b458bc018154678c83372c2930db65`

The script reads this file when it exists and downloads the data only otherwise.
