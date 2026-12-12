# Macro Risk Regime Monitor (MRRM)

English · [Français](README.fr.md)

Local page that tracks market stress. It downloads a few Yahoo series, turns them into a daily index, then labels the period Risk-On, Neutral or Stress.


The page runs locally. The start date is set in the sidebar, 2007 by default. The sidebar also sets the windows, the number of regimes and the method. Prices stay in cache for six hours. Clear cache downloads them again.

The top of the page shows the current regime and the index level. Below that: the curve, factor z-scores, today's loadings, a heatmap, the S&P 500 colored by regime, and a table of known stress dates (2008, 2011, 2015, 2018, 2020, 2022, 2024). A button exports the CSV. An optional series that stops updating is excluded from new PCA windows and kept in historical calculations, with a warning. S&P 500 and VIX are required.

Prices come from Yahoo Finance, adjusted.

| Name | Ticker | Reading |
|------|--------|---------|
| VIX | `^VIX` | implied volatility, as a level |
| Credit | HYG / IEF | minus the log of the ratio. Weaker high yield raises the factor |
| Curve | `^TNX` and `^IRX` | opposite of the 10-year minus 3-month slope. A flat or inverted curve raises the factor |
| RVol | `^GSPC` | S&P 500 realized volatility from log returns of printed sessions, rolling window, annualized |

The index rises when stress rises. Each factor is compared with earlier sessions: mean and standard deviation stop at yesterday, so today's shock does not build its own norm. Those z-scores are summarized by the first principal component, fit on past sessions only (default 504, near the 500 sessions used by the OFR). Factor eligibility uses the current and previous window only; the VIX loading stays positive when present. Zero is the recent norm. Above zero, stress is higher than that norm.

The preferred regime model is a two or three state HMM. If the fit fails, the page uses a GMM, then quantiles. A short regime that has already ended is absorbed. The one still open stays on screen, even if it just started. HMM and GMM labels are fit on the whole loaded sample and can change when history grows. Quantile cuts use only the sessions known that day, including that day. A S&P 500 session with no print stays out of realized volatility. Past index values do not.

The OFR index uses 33 series. This page uses four. The shared idea is a level that rises with stress, loadings fit on the past, and no future session in today's calculation.

## Run

```bash
uv venv .venv
uv pip install -r requirements.txt -r requirements-dev.txt --python .venv/bin/python
.venv/bin/streamlit run mrrm.py
```

The page listens locally. Tests:

```bash
.venv/bin/pytest
```

The campaign, the techniques and the last run are in [tests/README.md](tests/README.md).

## Files

| File | Role |
|------|------|
| `mrrm.py` | Streamlit page |
| `mrrm_core.py` | download, index, regimes |
| `mrrm_plots.py` | figures |
| `tests/` | suite and campaign |
