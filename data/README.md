# data/

This directory is intentionally empty in version control. The pipeline writes a
cache of the raw USGS pull here on first run:

```
data/raw_<site>.csv     # e.g. raw_05464420.csv
```

The cache is git-ignored. To rebuild it, run notebook `01_data_acquisition.ipynb`
or `scripts/train_full_pipeline.py --force-refresh`.

Source: USGS National Water Information System (NWIS), public domain.
