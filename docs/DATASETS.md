# El Niño / ENSO Dataset Catalog

Datasets useful for El Niño–Southern Oscillation (ENSO) **detection** (identifying
the current phase — El Niño / La Niña / Neutral) and **prediction** (forecasting
future SST anomalies / index values at various lead times).

## 1. Index / target-variable datasets

| Dataset | Source | Resolution | Use |
|---|---|---|---|
| **Oceanic Niño Index (ONI)** | NOAA CPC — https://origin.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php | 3-month running mean SST anomaly, Niño 3.4 region | Official operational ENSO index; primary prediction target |
| **Niño 3.4 SST index (raw, monthly)** | NOAA PSL — https://psl.noaa.gov/gcos_wgsp/Timeseries/Nino34/ | Monthly | Alternative/raw form of the same region, used before running-mean smoothing |
| **Niño 1+2, 3, 4 regional indices** | NOAA PSL — https://psl.noaa.gov/data/climateindices/list/ | Monthly | Captures east/central/west Pacific SST differences (event "flavor": EP vs CP El Niño) |
| **Southern Oscillation Index (SOI)** | NOAA NCEI — https://www.ncei.noaa.gov/access/monitoring/enso/soi | Monthly | Atmospheric pressure proxy (Tahiti − Darwin), complements SST-based indices |
| **Multivariate ENSO Index (MEI.v2)** | NOAA PSL — https://psl.noaa.gov/enso/mei/ | Bi-monthly | Combines SST, wind, pressure, cloudiness — richer detection signal |

## 2. Gridded ocean/atmosphere fields (predictors)

| Dataset | Source | Notes |
|---|---|---|
| **ERSSTv5** (Extended Reconstructed SST) | NOAA NCEI — https://www.ncei.noaa.gov/products/extended-reconstructed-sst | Monthly, 2°×2°, back to 1854; standard for long-history training |
| **OISST v2.1** (Optimum Interpolation SST) | NOAA NCEI — https://www.ncei.noaa.gov/products/optimum-interpolation-sst | Daily, 0.25°, since 1981; higher-resolution recent data |
| **TAO/TRITON moored buoy array** | NOAA PMEL — https://www.pmel.noaa.gov/tao/drupal/disdel/ | In-situ SST, subsurface temperature, currents, winds along the equatorial Pacific |
| **UCI "El Niño" dataset** (TAO array snapshot) | https://archive.ics.uci.edu/dataset/122/el+nino | Classic benchmark tabular dataset from the buoy array |
| **ORAS5 ocean reanalysis** | Copernicus CDS — https://cds.climate.copernicus.eu/datasets/reanalysis-oras5 | Subsurface heat content / thermocline depth — a leading indicator with several months' lead time |
| **NCEP/NCAR Reanalysis** | NOAA PSL — https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html | Winds, pressure, outgoing longwave radiation (OLR) fields |

## 3. Model / ensemble forecast data (for hybrid, model-correction approaches)

| Dataset | Source | Notes |
|---|---|---|
| **NOAA CPC/IRI ENSO forecast plumes** | https://iri.columbia.edu/our-expertise/climate/forecasts/enso/ | Dynamical + statistical model ensemble forecasts, useful as hybrid-model input features |
| **CMIP6 model output** | ESGF — https://esgf-node.llnl.gov/projects/cmip6/ | Coupled climate model runs; used for CNN/ML "perfect model" pretraining before fine-tuning on observations (as in Ham et al. 2019) |

## Practical notes

- All NOAA/PSL/NCEI series above are freely downloadable as plain text/CSV or
  NetCDF with no authentication.
- For a **quick start**, `src/data/download.py` in this repo fetches the ONI
  index directly and reshapes it into a tidy monthly `pandas.DataFrame`. If
  network access is unavailable, it falls back to a seeded synthetic ENSO-like
  series so the modeling pipeline can still be exercised end to end.
- **Detection** tasks typically use the ONI/MEI value at time *t* (plus recent
  history) to classify the current state (El Niño ≥ +0.5°C, La Niña ≤ −0.5°C,
  Neutral otherwise, per NOAA's 5-consecutive-overlapping-season rule).
- **Prediction** tasks use the same indices, plus leading predictors like
  subsurface heat content (ORAS5) and gridded SST anomalies, to forecast ONI
  1–12 months ahead — this is where the "spring predictability barrier" makes
  the problem hard and where hybrid architectures tend to help most.
