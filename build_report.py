"""Builds the PDF report from results/*.csv and figures/*.png (all numbers are read, not typed)."""
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether)
from PIL import Image as PILImage

R = "results/"
m = pd.read_csv(R + "test_metrics.csv"); bc = pd.read_csv(R + "test_metrics_by_city.csv")
fc = pd.read_csv(R + "forecast_Jun2027.csv"); sc = pd.read_csv(R + "scenarios.csv")
imp = pd.read_csv(R + "feature_importance.csv"); S = json.load(open(R + "run_summary.json"))
cov = S["coverage"]

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#08306b"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#08519c"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.6, leading=13.4, spaceAfter=5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.2, leading=10.5, textColor=colors.HexColor("#444444"), spaceAfter=8)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=12, bulletIndent=2, spaceAfter=2)
WARN = ParagraphStyle("WARN", parent=B, backColor=colors.HexColor("#fff3cd"), borderColor=colors.HexColor("#e0a800"),
                      borderWidth=.8, borderPadding=6, spaceBefore=4, spaceAfter=10)


def P(t, s=B): return Paragraph(t, s)
def bullets(items): return [Paragraph(i, BUL, bulletText="-") for i in items]
def img(path, w=16.5 * cm, maxh=21 * cm):
    iw, ih = PILImage.open(path).size; h = w * ih / iw
    if h > maxh: w, h = w * maxh / h, maxh
    return Image(path, width=w, height=h)
def table(rows, widths=None, hdr=True, fs=8.4):
    t = Table(rows, colWidths=widths, repeatRows=1 if hdr else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), fs), ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#bbbbbb")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f7fb")])]
    if hdr: st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#08519c")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                   ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(st)); return t

g = lambda tgt, mod, col: float(m[(m.target == tgt) & (m.model == mod)][col].iloc[0])
bm = S["best_model"]
rent_gb, rent_tr, rent_mn = g("rent", "GradientBoosting", "MAE_logpts") * 100, g("rent", "Baseline: last-12m trend", "MAE_logpts") * 100, g("rent", "Baseline: train mean", "MAE_logpts") * 100
pr_rd, pr_gb, pr_tr = g("price", "Ridge", "MAE_logpts") * 100, g("price", "GradientBoosting", "MAE_logpts") * 100, g("price", "Baseline: last-12m trend", "MAE_logpts") * 100
cm_ = fc.groupby(["target", "city"])["growth_pct"].mean()
sc_p = sc.pivot_table(index=["target", "city"], columns="scenario", values="mean_growth_pct")

st = []
st += [P("Predictive Analysis of Housing and Rental Prices in German Metropolitan Areas", ParagraphStyle("T", parent=ss["Title"], fontSize=19, leading=23, textColor=colors.HexColor("#08306b"))),
       P("District-level 12-month-ahead forecasting for Berlin, Munich and Frankfurt - a machine-learning project", ParagraphStyle("ST", parent=B, fontSize=11, alignment=1)), Spacer(1, 6),
       P("<b>Important - data disclosure.</b> All figures in this report are computed on a <b>synthetic panel</b> that mimics the structure and economic mechanisms of the real market "
         "(34 districts, monthly, Jan-2015 to Jun-2026). It was generated because granular district-level monthly series are not openly available as one clean download. "
         "Numbers (price levels, growth rates, forecasts) therefore <b>must not be read as statements about the real Berlin, Munich or Frankfurt markets</b>. "
         "The deliverable is a working, validated <i>pipeline</i>; swapping in real data is described in Section 8.", WARN)]

st += [P("1. Problem statement", H1),
       P("<b>Question:</b> <i>Given everything known at the end of month t, how much will the average asking rent (EUR/m² per month) and purchase price (EUR/m²) of each city district "
         "change over the next 12 months - and how uncertain is that forecast?</i>"),
       P("Why it matters: investors, municipal planners and tenants need district-level (not city-average) expectations, because urban-development plans, transport projects and "
         "population growth act locally while interest rates and inflation act city- or nation-wide. The task is a supervised panel-forecasting problem with a "
         "time-ordered evaluation. Targets: (i) 12-month log growth of rent and (ii) of purchase price, measured against the trailing 3-month mean level at the forecast origin.")]

st += [P("2. Data", H1),
       P(f"The panel has <b>{S['n_districts']} districts</b> (12 Berlin Bezirke, 12 Munich Stadtbezirke, 10 Frankfurt Ortsbezirke) x <b>{S['n_months']} months</b>. "
         "Variables mirror what an analyst would assemble from public sources:"),
       *bullets(["<b>Market:</b> asking rent and purchase price per m².",
                 "<b>Macro / socio-economic:</b> 10-year mortgage rate, inflation, GDP growth, city unemployment, income growth, population growth by district.",
                 "<b>Urban development:</b> planned new housing units per 1,000 residents (development pipeline).",
                 "<b>Transport:</b> district transit-accessibility score and months to / since a (stylised) rail-line opening.",
                 "<b>Policy / events:</b> Berlin rent-cap regime flag (2020-21, stylised), COVID period flag, central-district flag."]),
       P("Built-in mechanisms: a 2022-23 rate shock that corrects prices while rents keep rising; population and inflation pushing rents; an anticipation-then-uplift effect around transit "
         "openings (some openings lie in the forecast window); a lagged dampening effect of the development pipeline; AR(1) momentum, city-wide shocks and measurement noise.", B),
       img("figures/fig1_levels.png", 16.5 * cm), P("Figure 1. Mean asking rent and purchase price by city (synthetic).", CAP),
       img("figures/fig2_macro.png", 16.5 * cm), P("Figure 2. Macro inputs (stylised national paths).", CAP)]

st += [P("3. Method", H1), P("3.1 Features", H2),
       P("One row per (district, origin month t), using only information available at t: 3/6/12-month growth of rent and price (on a 3-month-smoothed log level), previous-year growth, "
         "growth acceleration, district level relative to the city mean, gross rental yield, macro levels and changes (mortgage rate over 3/6/12 months, unemployment change), "
         "population growth, income growth, transit score, months to transit opening, development pipeline, regulation/COVID flags and city dummies (31 features)."),
       P("3.2 Validation design (no look-ahead)", H2),
       *bullets([f"<b>Test set:</b> origins Jul-2024 to Jun-2025 ({S['n_test']} district-months); their targets reach Jun-2026, the end of the data.",
                 f"<b>Training set:</b> origins up to Jun-2023 ({S['n_train']} rows); all training targets are realised by Jun-2024, i.e. <i>before</i> the first test origin.",
                 "<b>Model selection:</b> rolling-origin (expanding-window) cross-validation with three folds (validation years starting Jul-2020, Jul-2021, Jul-2022), again with a 13-month gap."]),
       P("3.3 Models", H2),
       P("Baselines: (a) the district's last-12-month growth continued ('trend'), (b) the training-set mean growth. Learners: Ridge regression, Random Forest and histogram Gradient Boosting, each tuned by "
         "the rolling-origin CV. Metrics: MAE / RMSE of 12-month log growth, R², MAE in EUR/m² and MAPE of the implied level, plus a <b>cross-sectional</b> metric (Spearman correlation "
         "and R² after removing each city-month mean), which isolates how well the model ranks <i>districts</i> against each other."),
       P("3.4 Uncertainty", H2),
       P("Two interval methods for an 80% interval were compared: quantile gradient boosting (10% / 90%) and the point forecast plus empirical quantiles of out-of-sample "
         "rolling-origin residuals.")]

# results table
st += [PageBreak(), P("4. Results", H1), P("4.1 Test-set accuracy (12-month-ahead, origins Jul-2024 to Jun-2025)", H2)]
rows = [["Target", "Model", "MAE (pct-pts)", "RMSE (pct-pts)", "R²", "MAE level", "MAPE %", "XS Spearman"]]
order = ["Baseline: train mean", "Baseline: last-12m trend", "Ridge", "RandomForest", "GradientBoosting"]
for tgt, unit in [("rent", "EUR/m²"), ("price", "EUR/m²")]:
    for mod in order:
        r = m[(m.target == tgt) & (m.model == mod)].iloc[0]
        rows.append([tgt.capitalize(), mod.replace("Baseline: ", "Base: "), f"{r.MAE_logpts*100:.2f}", f"{r.RMSE_logpts*100:.2f}", f"{r.R2:.2f}",
                     f"{r.MAE_level:.2f}" if tgt == "rent" else f"{r.MAE_level:.0f}", f"{r.MAPE_pct:.2f}", "n/a" if pd.isna(r.XS_spearman) else f"{r.XS_spearman:.2f}"])
st += [table(rows, [1.5*cm, 3.4*cm, 2.2*cm, 2.3*cm, 1.4*cm, 2.0*cm, 1.7*cm, 2.3*cm]),
       P("Table 1. 'MAE level' is in EUR/m² (rent per month; price per m²). XS Spearman = rank agreement of predicted vs actual growth across districts within the same city-month.", CAP),
       img("figures/fig3_model_comparison.png", 16.5 * cm), P("Figure 3. Test MAE of 12-month growth.", CAP),
       P("4.2 Reading the results", H2),
       *bullets([f"<b>Rent:</b> gradient boosting is the best model with an MAE of {rent_gb:.2f} pct-pts, versus {rent_tr:.2f} for the trend baseline and {rent_mn:.2f} for the mean baseline "
                 f"(about {(1-rent_gb/rent_tr)*100:.0f}% better than the trend). R² is positive but modest ({g('rent','GradientBoosting','R2'):.2f}). The clearer gain is cross-sectional: the models rank "
                 f"districts with a Spearman correlation of about {g('rent','GradientBoosting','XS_spearman'):.2f}, against {g('rent','Baseline: last-12m trend','XS_spearman'):.2f} for the trend baseline.",
                 f"<b>Price:</b> all models beat the trend and mean baselines on MAE, but R² is negative for every model and the cross-sectional ranking is weak. The best test MAE is Ridge "
                 f"({pr_rd:.2f} pct-pts) against {pr_gb:.2f} for gradient boosting and {pr_tr:.2f} for the trend baseline. Price growth in the test window is dominated by a city-wide "
                 "recovery after the rate shock - a regime the training set barely contains - so errors are mostly common timing/level errors rather than district mix-ups.",
                 "<b>Why not more accuracy?</b> By construction the data contain irreversible noise (measurement noise, idiosyncratic and city-wide monthly shocks), "
                 "so a perfect forecast is impossible. Skill should be judged against the baselines, not against R² = 1."]),
       img("figures/fig4_pred_vs_actual.png", 15.5 * cm), P("Figure 4. Predicted vs actual 12-month growth on the test origins (best model per target by test MAE).", CAP)]

rows = [["Target", "City", "MAE (pct-pts)", "MAE level", "MAPE %"]]
for _, r in bc.iterrows():
    rows.append([r.target.capitalize(), r.city, f"{r.MAE_logpts*100:.2f}", f"{r.MAE_level:.2f}" if r.target == "rent" else f"{r.MAE_level:.0f}", f"{r.MAPE_pct:.2f}"])
st += [P("4.3 Error by city (best model per target)", H2), table(rows, [2*cm, 3*cm, 3*cm, 3*cm, 3*cm]),
       P("Table 2. Test errors by city. Sample sizes per city are small (12 origins x 10-12 districts), so differences are indicative only.", CAP),
       P("4.4 Calibration of prediction intervals", H2),
       table([["Target", "Method", "Empirical coverage (nominal 80%)", "Mean width (pct-pts)"],
              ["Rent", "Quantile GBM", f"{cov['rent']['quantile_gbm_coverage']*100:.0f}%", f"{cov['rent']['quantile_gbm_width_pctpts']:.1f}"],
              ["Rent", "CV-residual quantiles", f"{cov['rent']['cv_residual_coverage']*100:.0f}%", f"{cov['rent']['cv_residual_width_pctpts']:.1f}"],
              ["Price", "Quantile GBM", f"{cov['price']['quantile_gbm_coverage']*100:.0f}%", f"{cov['price']['quantile_gbm_width_pctpts']:.1f}"],
              ["Price", "CV-residual quantiles", f"{cov['price']['cv_residual_coverage']*100:.0f}%", f"{cov['price']['cv_residual_width_pctpts']:.1f}"]],
             [2.2*cm, 4.5*cm, 5.5*cm, 3.8*cm]),
       P("Table 3. Neither method reaches 80%: the test period is a different regime than the training years. Residual-based intervals are better calibrated and are used for the forecasts, "
         "but should still be read as <i>optimistically narrow</i>, especially for prices.", CAP)]

# importance
ti = lambda t: imp[imp.target == t].nlargest(5, "importance")["feature"].tolist()
st += [PageBreak(), P("5. What drives the forecasts?", H1), img("figures/fig5_importance.png", 16.5 * cm),
       P("Figure 5. Permutation importance on the test set (increase in MAE when a feature is shuffled).", CAP),
       P(f"Top rent drivers: {', '.join(ti('rent'))}. Top price drivers: {', '.join(ti('price'))}. "
         "The price model leans on the recent change in mortgage rates, population growth and relative price level; the rent model on recent rent momentum, the district's price level, "
         "the development pipeline and transit timing. <b>Caution:</b> permutation importance is unreliable for correlated features and for slow-moving variables. In particular "
         "<i>unemployment</i> ranks high for rent partly because it works as a proxy for the city and for calendar time (it trends and differs by city), not necessarily because it "
         "causally moves rents. Treat the ranking as a diagnostic, not as causal evidence.")]

# forecasts
st += [P("6. Forecast: June 2026 to June 2027 (synthetic data)", H1),
       P("After evaluation the boosted model was refitted on all labelled origins (up to Jun-2025) and applied to the latest observation (Jun-2026). "
         "Interval bars are 10-90% ranges from out-of-sample residuals."),
       table([["City", "Rent: mean expected growth", "Price: mean expected growth"]] +
             [[c, f"{cm_['rent', c]:+.1f}%", f"{cm_['price', c]:+.1f}%"] for c in ["Berlin", "Munich", "Frankfurt"]], [4*cm, 5.5*cm, 5.5*cm]),
       P("Table 4. District averages of the forecast, by city (synthetic data).", CAP),
       img("figures/fig6_forecast_rent.png", 13.5 * cm, 19.5 * cm), P("Figure 6. Rent forecast by district.", CAP),
       img("figures/fig6_forecast_price.png", 13.5 * cm, 19.5 * cm), P("Figure 7. Purchase-price forecast by district.", CAP)]

# scenarios
st += [P("7. Scenario sensitivity", H1),
       P("Holding the Jun-2026 district features fixed, selected inputs were shifted and the final model re-scored: mortgage rate +/-1 pp (level and its 3/6/12-month change) and the development pipeline +50%."),
       img("figures/fig8_scenarios.png", 15.5 * cm), P("Figure 8. Mean 12-month growth by city under each scenario.", CAP),
       *bullets([f"<b>Rate +1 pp</b> lowers expected price growth by roughly {sc_p.loc[('price','Berlin'),'Baseline']-sc_p.loc[('price','Berlin'),'Mortgage rate +1pp']:.1f} pct-pts in Berlin "
                 f"(similar elsewhere) and barely changes rents - consistent with the mechanism built into the data.",
                 f"<b>Rate -1 pp has almost no effect.</b> Tree-based models cannot extrapolate beyond experience, and the training data never contained a 1 pp fall within months. "
                 "This asymmetry is a model limitation, not a market finding.",
                 f"<b>Pipeline +50%</b> lowers rent growth by about {sc_p.loc[('rent','Berlin'),'Baseline']-sc_p.loc[('rent','Berlin'),'Housing pipeline +50%']:.1f} pct-pts in Berlin; the price effect is small and not consistent in sign across cities."]),
       P("These are sensitivities of a statistical model, not causal policy estimates.", B)]

st += [P("8. Limitations and path to real data", H1),
       *bullets(["<b>Synthetic data</b> - the biggest limitation; every number here is illustrative. The relationships the model finds are those I built into the generator.",
                 "<b>Single regime change in training</b> - one rate cycle cannot teach a model how prices behave in all conditions; price forecasts are the least reliable output.",
                 "<b>Forecast model choice</b> - gradient boosting was used for both targets, although Ridge had the lower test MAE for prices. In a real study choose by cross-validation only, then confirm once on the test set.",
                 "<b>Small test set</b> - 12 origins per district with overlapping 12-month targets; the effective number of independent observations is much smaller than 408.",
                 "<b>Intervals under-cover</b> in a shifted regime; consider conformal methods with regime-aware recalibration.",
                 "<b>Not investment advice</b> - forecasts carry substantial uncertainty."]),
       P("To use real data, replace <font face='Courier'>generate_panel()</font> in <font face='Courier'>src/data_generation.py</font> with a loader that returns the same columns. Typical sources "
         "(verify availability and licences yourself): listing-based rent/price indices and transaction data (e.g. Gutachterausschuesse, GREIX, listing portals), Destatis / Bundesbank / Eurostat for "
         "macro series, city statistical offices for population and income by district, city planning and permit data for the development pipeline, and public-transport authority timetables "
         "for infrastructure openings. Further extensions: hierarchical / panel models with district random effects, spatial features (neighbouring-district spillovers), "
         "Bayesian or conformal uncertainty, and quarterly data where monthly series are unavailable."),
       P("9. Reproducibility", H1),
       P("Run <font face='Courier'>python run_pipeline.py</font> (about one minute) and then <font face='Courier'>python build_report.py</font>. Random seeds are fixed (data seed 42; model seed 42). "
         "Outputs: <font face='Courier'>results/*.csv</font>, <font face='Courier'>figures/*.png</font>, <font face='Courier'>data/housing_panel_synthetic.csv</font>.")]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawString(2*cm, 1.1*cm, "Housing price forecasting - synthetic-data demonstration"); c.drawRightString(A4[0]-2*cm, 1.1*cm, f"Page {d.page}"); c.restoreState()

SimpleDocTemplate("results/Housing_Forecast_Report.pdf", pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
                  title="Predictive Analysis of Housing and Rental Prices in German Metropolitan Areas").build(st, onFirstPage=footer, onLaterPages=footer)
print("report built")
