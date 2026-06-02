# Alignment with Prof. Peleato's Research Direction

Prof. Peleato's PhD recruitment post specifies the project covers "climate
change impacts on drinking water sources, ML modeling, and infrastructure
decisions." This repository was built to demonstrate working capability in each
of those areas, on public data, before submitting my application.

| Hiring-post keyword | How this repo demonstrates it |
|---|---|
| Drinking water sources | Cedar River source water for the City of Cedar Rapids, IA (a municipal supply serving ~135,000 people), monitored at USGS 05464420 -- the continuous water-quality gage that the USGS / City of Cedar Rapids cooperative program uses for source-water protection. |
| ML modeling | A PyTorch LSTM with a rigorous comparison against three baselines (persistence, climatology, seasonal-naive). Honest evaluation -- the LSTM is not assumed to win, and metrics are reported where it does not. |
| Climate change impacts | Climate-driven discharge variability is included as a predictor (continuous water-temperature monitoring has been discontinued at this site); the future-work section maps the path to CMIP6-conditioned scenarios. |
| Infrastructure decisions | Turbidity forecasts directly inform coagulant dosing, filter backwash timing, and treatment-plant operations. The pipeline scales to utility-scale data and operational forecast cadences. |

## Where this prototype falls short -- and where it scales

The repo intentionally limits scope to make a clean demonstration:

- Single site (one source water, not a regional fleet).
- Historical data only (no CMIP6 forcing yet).
- Daily resolution (utility decisions often need hourly).
- No exogenous variables beyond NWIS (no land-use, no weather forecasts).

Every one of these limitations is a natural extension a PhD project would
address. The codebase is structured so that each is an additive refinement
rather than a rewrite: the loader already returns a tidy multivariate frame, the
windowing is horizon- and feature-agnostic, and the evaluation harness compares
any number of methods on any number of variables.

## A note on the site

The brief originally pointed at USGS 05464500 (Cedar River *at* Cedar Rapids).
On inspection, the continuous water-quality monitoring there was relocated in
2012 to 05464420 (Cedar River at Blairs Ferry Road at Palo), ~12 river-miles
upstream in the same watershed (HUC 07080205). 05464420 is therefore the site
that actually carries the continuous turbidity, dissolved-oxygen and pH record
this prototype needs -- and it is the gage the USGS uses for Cedar Rapids
source-water work. Switching sites is a single line in `src/config.py`.
