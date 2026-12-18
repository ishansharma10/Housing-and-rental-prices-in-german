# Predictive Analysis of Housing and Rental Prices - Berlin, Munich, Frankfurt

**Problem:** forecast 12-month-ahead asking rent and purchase price (EUR/m2) for each of 34 city districts,
with prediction intervals, from market history, macro indicators, population, transport and development data.

**Data:** synthetic panel (monthly, 2015-01..2026-06) with realistic structure - see `src/data_generation.py`.
Results are illustrative, not statements about the real markets. Replace `generate_panel()` with a real-data loader
that returns the same columns to reuse everything else.

## Run
    pip install -r requirements.txt
    python run_pipeline.py     # data, features, CV, test evaluation, forecasts, scenarios, figures (~1 min)
    python build_report.py     # PDF report -> results/Housing_Forecast_Report.pdf

## Layout
    src/data_generation.py  synthetic panel      src/features.py   leakage-safe feature engineering
    src/modeling.py         models, rolling-origin CV, metrics, interval residuals
    run_pipeline.py         orchestration        build_report.py   report builder
    data/ results/ figures/ outputs

## Validation design
Test origins Jul-2024..Jun-2025; training targets all realised before Jul-2024; 3-fold expanding-window CV with a 13-month gap.
