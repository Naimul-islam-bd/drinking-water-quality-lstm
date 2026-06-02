# drinking-water-quality-lstm

**LSTM forecasting of drinking-water source quality from USGS NWIS data -- a portfolio prototype for utility-scale ML.**

![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-portfolio--prototype-orange)

## Why this repository

This is a portfolio prototype, not a research manuscript. It exists to
demonstrate a specific capability: end-to-end LSTM forecasting of drinking-water
source quality from public utility data.

The source water is the Cedar River, which supplies the City of Cedar Rapids,
Iowa (~135,000 people). The data is real and public (USGS NWIS), the code is
original and documented, and the evaluation is honest -- the LSTM is compared
head-to-head against three classical baselines, and where it does not win, that
is reported plainly.

This repo is deliberately not climate-scenario conditioned and makes no novel
methodological claim. See [Limitations](#limitations-and-honest-caveats).

## Key results

Test-set skill for the primary target, **turbidity** (7-day horizon, most recent
15% of the record held out). A 14-day lookback LSTM is compared against three
baselines. Numbers are produced by `scripts/train_full_pipeline.py` on USGS site
05464420; reproduce with the steps below.

| Method | RMSE (FNU) | MAE (FNU) | NSE | KGE |
|---|---|---|---|---|
| **LSTM** | **15.43** | 10.22 | **0.311** | 0.425 |
| Persistence | 18.00 | 10.21 | 0.062 | 0.531 |
| Climatology | 19.00 | 12.55 | -0.045 | 0.167 |
| Seasonal-naive | 21.36 | 13.88 | -0.113 | 0.007 |

On turbidity the LSTM is the clear winner on error and on Nash-Sutcliffe
efficiency (NSE 0.31 vs 0.06 for the next-best method), which is where the
storm-driven spikes that matter for treatment live. The honest caveats:

- For **dissolved oxygen**, the LSTM (NSE 0.73) and persistence (NSE 0.75) are
  effectively tied -- persistence is genuinely hard to beat on a smooth signal.
- For **specific conductance**, no method achieves positive NSE on this test
  window; the series is noisy and gappy here, and the prototype does not crack
  it. Reported rather than hidden.

Full results across all three variables are in `results/metrics_summary.csv` and
`figures/metrics_nse.png`.

## Methodology at a glance

```
+---------------------+     +----------------------+     +------------------+
|  1. Data            |     |  2. Preprocessing    |     |  3. Baselines    |
|  USGS NWIS (daily)  | --> |  daily align,        | --> |  persistence,    |
|  site 05464420      |     |  short-gap fill,     |     |  climatology,    |
|  4 parameters       |     |  time split, z-score |     |  seasonal-naive  |
+---------------------+     +----------------------+     +------------------+
                                                                 |
                                                                 v
                          +----------------------+     +------------------+
                          |  5. Comparison       |     |  4. LSTM         |
                          |  RMSE / MAE /        | <-- |  14-day lookback |
                          |  NSE / KGE,          |     |  7-day horizon,  |
                          |  honest discussion   |     |  early stopping  |
                          +----------------------+     +------------------+
```

## Repository structure

```
drinking-water-quality-lstm/
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- environment.yml
|-- .gitignore
|
|-- src/
|   |-- config.py            # site, parameter codes, hyperparams, paths
|   |-- data_loader.py       # NWIS fetching, column renaming, caching
|   |-- preprocess.py        # gap filling, scaling, windowing, time split
|   |-- baselines.py         # persistence, climatology, seasonal-naive
|   |-- lstm_model.py        # PyTorch LSTM
|   |-- train.py             # training loop, early stopping, checkpointing
|   |-- evaluate.py          # RMSE, MAE, NSE, KGE
|   |-- visualization.py     # all plots
|
|-- notebooks/
|   |-- 01_data_acquisition.ipynb
|   |-- 02_exploratory_analysis.ipynb
|   |-- 03_baselines.ipynb
|   |-- 04_lstm_training.ipynb
|   |-- 05_results_comparison.ipynb
|
|-- scripts/
|   |-- train_full_pipeline.py    # one-shot CLI reproducer
|   |-- _smoke_test.py            # synthetic wiring check (no network)
|
|-- data/        (gitignored; cache + data/README.md)
|-- figures/     (gitignored)
|-- results/     (gitignored)
|-- models/      (gitignored)
|
|-- docs/
    |-- methodology.md
    |-- peleato_alignment.md
```

## Installation

With pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

With conda:

```bash
conda env create -f environment.yml
conda activate drinking-water-quality-lstm
```

## Reproduction

Run the notebooks in order, or use the one-shot script.

| Step | Notebook | What it does |
|---|---|---|
| 1 | `01_data_acquisition.ipynb` | Pull NWIS data, cache, coverage summary, raw record plot |
| 2 | `02_exploratory_analysis.ipynb` | Distributions, seasonality, correlations, gaps, turbidity-vs-discharge |
| 3 | `03_baselines.ipynb` | Persistence / climatology / seasonal-naive on the test split |
| 4 | `04_lstm_training.ipynb` | Build, train, checkpoint, predict |
| 5 | `05_results_comparison.ipynb` | Metrics table, grouped bar chart, discussion |

One-shot CLI (does everything, prints the metrics table):

```bash
python scripts/train_full_pipeline.py
```

Wiring check on synthetic data (no internet needed):

```bash
python scripts/_smoke_test.py
```

### Reproducibility checklist

- Random seed: `42` (`src/config.RANDOM_SEED`), applied to Python, NumPy, PyTorch.
- Data version: pinned by the NWIS pull date; the raw cache is written to
  `data/raw_<site>.csv`.
- Dependencies: exact versions in `requirements.txt` / `environment.yml`.
- Split: time-ordered 70/15/15, no shuffling.

## Data sources

USGS National Water Information System (NWIS), accessed via the
[`dataretrieval`](https://github.com/DOI-USGS/dataretrieval-python) package.

- Site: `05464420` -- Cedar River at Blairs Ferry Road at Palo, IA (the
  continuous water-quality gage for the Cedar Rapids source water).
- Parameters used: turbidity `63680`, dissolved oxygen `00300`, specific
  conductance `00095`, discharge `00060`. (pH and continuous water temperature
  are not consistently available at this site and are excluded; see
  `src/config.py`.)
- License: USGS data is in the public domain.

## Limitations and honest caveats

- **Single site.** One source water, not a regional fleet.
- **Historical only.** No CMIP6 or any climate-scenario forcing -- the climate
  signal enters only through observed discharge.
- **Modest record.** Continuous water-quality monitoring at this site begins in
  mid-2018, and coverage is ~60% after gap handling.
- **Mixed skill.** The LSTM clearly helps for turbidity, ties persistence for
  dissolved oxygen, and fails to beat the mean for specific conductance. All
  reported.
- **Not deployed.** This is a prototype to demonstrate a pipeline, nothing more.

## Alignment with Prof. Peleato's research

This prototype maps directly onto the advertised project -- drinking-water
sources, ML modeling, climate-change impacts, and infrastructure decisions. The
mapping, and where the prototype would extend in a PhD, is laid out in
[`docs/peleato_alignment.md`](docs/peleato_alignment.md).

## Citation

```
Naimul Islam (2026). drinking-water-quality-lstm.
https://github.com/Naimul-islam-bd/drinking-water-quality-lstm
```

This is a portfolio prototype, not a peer-reviewed publication.

## License and contact

MIT License -- see [LICENSE](LICENSE). Copyright (c) 2026 Naimul Islam.

Naimul Islam -- Civil Engineer, Dhaka, Bangladesh -- GitHub
[@Naimul-islam-bd](https://github.com/Naimul-islam-bd).
