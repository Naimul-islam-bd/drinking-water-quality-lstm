# Methodology

A short, honest account of what the pipeline does and why each choice was made.

## Data

- **Source:** USGS National Water Information System (NWIS), accessed with the
  USGS-maintained `dataretrieval` package. Public domain.
- **Site:** 05464420, Cedar River at Blairs Ferry Road at Palo, IA -- the
  continuous water-quality gage for the Cedar Rapids source water. Configurable
  in `src/config.py`.
- **Variables:** turbidity (FNU), dissolved oxygen, specific conductance, and
  discharge. Daily means. pH and continuous water temperature are not
  consistently available at this site and are excluded.
- **Window:** 2018 onward, because the continuous water-quality sensors at this
  site come online in mid-2018; before that only discharge exists. After gap
  handling, coverage of the water-quality variables is around 60%.

## Preprocessing

1. **Daily alignment.** Sub-daily values are collapsed to daily means and the
   index is reindexed to a gap-free daily calendar.
2. **Short-gap filling.** Runs of at most three consecutive missing days are
   linearly interpolated (time-weighted). Longer outages are left as NaN and are
   excluded when windows are built -- the model never trains on invented data.
3. **Chronological split.** 70% train / 15% validation / 15% test, in time
   order, no shuffling. The test set is strictly the most recent slice.
4. **Scaling.** Z-score standardisation fit on the **training split only** and
   reused for validation and test (no leakage).
5. **Windowing.** Sliding windows of 14 lookback days predicting the next 7 days.
   Windows are built within each split, so none straddles a split boundary. Any
   window containing a NaN (in inputs or targets) is dropped.

## Baselines

- **Persistence:** carry the last observed value forward across the horizon.
- **Climatology:** day-of-year mean computed from the training period.
- **Seasonal-naive:** the value observed on the same calendar day one year
  earlier (NaN, and therefore excluded from scoring, where none exists).

## Model

A PyTorch LSTM (1 layer, hidden size 32, dropout 0.1) with a single linear head
that emits all seven forecast days at once (direct multi-step, not
autoregressive). Trained with Adam, MSE loss on scaled targets, early stopping on
validation loss (patience 20), best-epoch checkpointing. One model is trained per
target variable. The small network is a deliberate choice: with only a few
hundred training windows, a deeper model overfits and early-stops almost
immediately.

## Evaluation

All metrics are computed in physical units (predictions are inverse-transformed
first) and on the test split only:

- **RMSE, MAE** -- standard error magnitudes.
- **NSE** (Nash-Sutcliffe efficiency) -- 1 is perfect, 0 means no better than the
  observed mean.
- **KGE** (Kling-Gupta efficiency, 2009) -- decomposes skill into correlation,
  variability ratio and bias ratio.

NSE and KGE are reported because they are the efficiency metrics hydrologists
actually use.

## What the results show

On the held-out test set:

- **Turbidity:** the LSTM beats all baselines (NSE 0.31 vs 0.06 for the
  next-best), which is the headline result -- turbidity is the treatment-relevant
  target.
- **Dissolved oxygen:** the LSTM (NSE 0.73) ties persistence (0.75); persistence
  is hard to beat on a smooth signal.
- **Specific conductance:** no method reaches positive NSE on this window. The
  series is noisy and gappy and the prototype does not crack it.

## Honest caveats

- Single site; results do not transfer automatically to other source waters.
- Historical data only; this is **not** climate-scenario conditioned.
- Daily resolution; many operational decisions need finer cadence.
- Skill is variable-dependent and degrades with lead time, as expected.
- The model is a prototype and is not deployed.
