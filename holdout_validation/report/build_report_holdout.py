"""Build the report with the holdout-tuned polynomial models (tuned on the 2017 validation
year, no cross-validation) in place of the 5-fold-CV ones.

This is docs/Report/build_report.py with three kinds of change, and nothing else:
1. Tables and figures that involve the polynomial models are read from
   holdout_validation/report/assets/ (written by recompute_report_inputs.py) instead of
   docs/assets/. All other tables and figures are the original ones.
2. Every number about the polynomial models in the text is read from
   holdout_validation/report/report_numbers.json, so a re-run updates the text too.
3. Sentences that described the cross-validation tuning are replaced by the holdout protocol.

Run from the repository root, after recompute_report_inputs.py:
    python holdout_validation/report/build_report_holdout.py [output.pdf]
Default output: holdout_validation/report/NoTraffic_Report_holdout.pdf
Needs ReportLab (pip install reportlab). Fonts: Arial / Consolas from C:/Windows/Fonts, or the
metric-compatible Liberation fonts when those are not available (Linux).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "assets"   # original tables and figures (read only)
HA = HERE / "assets"                # recomputed with the holdout-tuned polynomial models
N = json.loads((HERE / "report_numbers.json").read_text(encoding="utf-8"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "NoTraffic_Report_holdout.pdf"

# ---------------------------------------------------------------- fonts and styles
FONTS = Path("C:/Windows/Fonts")
LIBERATION = Path("/usr/share/fonts/truetype/liberation")
for name, file, fallback in [("Arial", "arial.ttf", "LiberationSans-Regular.ttf"), ("Arial-Bold", "arialbd.ttf", "LiberationSans-Bold.ttf"),
                             ("Arial-Italic", "ariali.ttf", "LiberationSans-Italic.ttf"),
                             ("Arial-BoldItalic", "arialbi.ttf", "LiberationSans-BoldItalic.ttf"),
                             ("Consolas", "consola.ttf", "LiberationMono-Regular.ttf")]:
    path = FONTS / file if (FONTS / file).exists() else LIBERATION / fallback
    pdfmetrics.registerFont(TTFont(name, str(path)))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic", boldItalic="Arial-BoldItalic")

NAVY = colors.HexColor("#1F3A5F")
GREY = colors.HexColor("#6B7280")
BAND = colors.HexColor("#F1F4F8")
RULE = colors.HexColor("#B8C2CC")
PAGE_W, PAGE_H = A4
MARGIN = 20 * mm
TEXT_W = PAGE_W - 2 * MARGIN

body = ParagraphStyle("body", fontName="Arial", fontSize=10.5, leading=15, spaceAfter=6)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)
h1 = ParagraphStyle("h1", fontName="Arial-Bold", fontSize=16, leading=20, textColor=NAVY, spaceBefore=10, spaceAfter=8,
                    keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Arial-Bold", fontSize=12.5, leading=16, textColor=NAVY, spaceBefore=8, spaceAfter=6,
                    keepWithNext=1)
caption = ParagraphStyle("caption", fontName="Arial", fontSize=8.5, leading=11.5, textColor=GREY, alignment=TA_CENTER,
                         spaceBefore=3, spaceAfter=10)
cell = ParagraphStyle("cell", fontName="Arial", fontSize=8.5, leading=10.5)
head = ParagraphStyle("head", parent=cell, fontName="Arial-Bold", textColor=colors.white)
title = ParagraphStyle("title", fontName="Arial-Bold", fontSize=24, leading=30, textColor=NAVY, alignment=TA_CENTER)
subtitle = ParagraphStyle("subtitle", fontName="Arial", fontSize=13, leading=18, alignment=TA_CENTER)
team = ParagraphStyle("team", fontName="Arial", fontSize=10.5, leading=15, alignment=TA_CENTER)


REPO_URL = "https://github.com/sidtricoder/notraffic-forecast"


def link(url: str, text: str | None = None) -> str:
    return f'<link href="{url}" color="#1F5FA8"><u>{text or url}</u></link>'


def code(text: str) -> str:
    return f'<font name="Consolas" size="9">{text}</font>'


def P(text: str, style=body):
    return Paragraph(text, style)


def bullets(items: list[str]):
    return [Paragraph(t, bullet, bulletText="•") for t in items]


def table(rows: list[list], widths: list[float], header: bool = True):
    data = [[Paragraph(str(c), head if (header and i == 0) else cell) for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * TEXT_W for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.5, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    for r in range(1 if header else 0, len(rows)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), BAND))
    t.setStyle(TableStyle(style))
    return t


def figure(path: Path, width_frac: float, text: str):
    img = Image(str(path))
    w = TEXT_W * width_frac
    img.drawHeight = img.imageHeight * w / img.imageWidth
    img.drawWidth = w
    return KeepTogether([img, P(text, caption)])


def footer(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont("Arial", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(MARGIN, 12 * mm, "NoTraffic — Next-hour traffic forecasting on I-94")
    canvas.drawRightString(PAGE_W - MARGIN, 12 * mm, str(doc.page))
    canvas.restoreState()


def f1(x):
    return f"{x:,.1f}"


# ---------------------------------------------------------------- data from the repository
REPORT_MODELS = {  # final_results.csv model -> label in the report
    "random_forest": "Random Forest", "xgboost": "XGBoost", "gradient_boosting": "Gradient Boosting",
    "decision_tree": "Decision Tree", "poly_enet": "Polynomial Regression",
    "pca_poly_enet": "PCA (32 comp.) + Polynomial Regression", "adaboost": "AdaBoost.R2",
    "baseline_hour_dow_mean": "Baseline – hour × weekday mean",
    "baseline_seasonal_naive": "Baseline – same hour last week", "baseline_persistence": "Baseline – last hour",
}
final = pd.read_csv(HA / "models" / "final_results.csv")
final = final[final.model.isin(REPORT_MODELS)].sort_values("MAE").reset_index(drop=True)
n_months = 9


def results_rows():
    rows = [["#", "Model", "MAE", "RMSE", "R²", "MAPE %", "Gain vs best baseline [95% CI]", "Months won"]]
    for i, r in final.iterrows():
        gain = "—" if pd.isna(r.gain) else f"{r.gain:+.1f} [{r.gain_ci_low:+.1f}, {r.gain_ci_high:+.1f}]"
        won = "—" if pd.isna(r.months_beating_baseline) else f"{int(r.months_beating_baseline)}/{n_months}"
        rows.append([i + 1, REPORT_MODELS[r.model], f1(r.MAE), f1(r.RMSE), f"{r.R2:.3f}", f"{r['MAPE_%']:.2f}", gain, won])
    return [[str(c).replace("-", "−") if j >= 6 else c for j, c in enumerate(row)] for row in rows]


seg = pd.read_csv(HA / "analysis" / "error_analysis" / "segment_metrics.csv")
SEG_MODELS = ["random_forest", "xgboost", "gradient_boosting", "decision_tree", "poly_enet"]


def segment_rows():
    def mae(model, stype, segment):
        v = seg[(seg.model == model) & (seg.segment_type == stype) & (seg.segment == segment)]
        return f1(float(v.MAE.iloc[0])), int(v.n.iloc[0])

    spec = [("Off-peak", "period", "off-peak", True), ("Peak (weekday 06–09, 15–18 h)", "period", "peak", True),
            ("Weekday", "day_type", "weekday", False), ("Weekend", "day_type", "weekend", False),
            ("Holiday", "day_type", "holiday", False), ("Previous-hour snow", "weather", "Snow", True)]
    rows = [["Segment", "n", "Random Forest", "XGBoost", "Gradient Boosting", "Decision Tree", "Polynomial Regression",
             "Best baseline"]]
    for label, stype, segment, with_base in spec:
        vals = [mae(m, stype, segment) for m in SEG_MODELS]
        base = mae("baseline_hour_dow_mean", stype, segment)[0] if with_base else "—"
        rows.append([label, f"{vals[0][1]:,}", *[v[0] for v in vals], base])
    return rows


groups = pd.read_csv(HA / "analysis" / "model_explainability" / "group_importance.csv")
GROUP_LABELS = {"decision_tree": "Decision Tree", "random_forest": "Random Forest", "adaboost": "AdaBoost.R2",
                "gradient_boosting": "Gradient Boosting", "xgboost": "XGBoost", "poly_enet": "Polynomial Regression",
                "pca_poly_enet": "PCA + Polynomial Regression"}


def group_rows():
    g = groups.pivot(index="model", columns="feature_group", values="mae_increase_mean")
    rows = [["Model", "Lags", "Rolling", "Calendar", "Weather"]]
    for m, label in GROUP_LABELS.items():
        rows.append([label, f"{g.loc[m, 'lags']:,.0f}", f"{g.loc[m, 'rolling']:,.0f}", f"{g.loc[m, 'calendar']:,.0f}",
                     f"{g.loc[m, 'weather']:.1f}"])
    return rows


# ---------------------------------------------------------------- numbers for the polynomial models (report_numbers.json)
FIN, PAIR, ERR, IMP = N["final"], N["paired"], N["errors"], N["importance"]
POLY_MAE, PCA_MAE, TREE_MAE = FIN["poly_enet"]["MAE"], FIN["pca_poly_enet"]["MAE"], FIN["decision_tree"]["MAE"]
P_PARAMS, C_PARAMS = PAIR["poly_enet_params"], PAIR["pca_poly_enet_params"]
NZ_P, NZ_C = IMP["nonzero_terms"]["poly_enet"], IMP["nonzero_terms"]["pca_poly_enet"]
VBD = PAIR["poly_enet_val_by_degree"]
PT, PP = PAIR["poly_minus_tree"], PAIR["pca_minus_poly"]
better_deg = [d for d, ok in PAIR["pca_more_variance_better_by_degree"].items() if ok]
VARIANCE_TEXT = ("at every degree" if len(better_deg) == len(PAIR["pca_more_variance_better_by_degree"])
                 else "at degree" + ("s " + " and ".join(better_deg) if len(better_deg) > 1 else " " + better_deg[0]))
pk = [abs(N["peaks"][m]["evening_difference"]) for m in ("poly_enet", "pca_poly_enet")]
POLY_PEAK = f"{round(min(pk), -1):.0f}–{round(max(pk), -1):.0f}"
G = IMP["groups"]
TREES = ["decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost"]
W_LO, W_HI = min(G[m]["weather"] for m in G), max(G[m]["weather"] for m in G)
PCA_TOP = dict(IMP["top3"]["pca_poly_enet"])
E_POLY, E_PCA, E_TREE = (eff_rows := N["efficiency"]["rows"])["poly_enet"], eff_rows["pca_poly_enet"], eff_rows["decision_tree"]


def g(x, d=1):
    return f"{x:,.{d}f}".replace("-", "−")  # typographic minus, as in the original tables


# the text below states these; stop if a re-run changes them
assert all(FIN[m]["months_beating_baseline"] == n_months for m in ("poly_enet", "pca_poly_enet"))
assert ERR["increase_rank"][:2] == ["random_forest", "poly_enet"] and ERR["holiday_best"] == "xgboost"
assert ERR["snow_hardest_for_all"] and ERR["snow_overpredict_all"] and ERR["shared_worst_hour"]
assert ERR["decrease_above_normal_all"] and ERR["decrease_overpredict_all"] and ERR["peak_above_offpeak_all"]
assert PCA_TOP.get("roll_mean_6", 0) > IMP["lag_1"]["pca_poly_enet"] and PCA_MAE > POLY_MAE

# ---------------------------------------------------------------- content
story = []
L1, L2 = "λ<sub>1</sub>", "λ<sub>2</sub>"

# Title page
story += [Spacer(1, 45 * mm), P("Next-Hour Traffic Volume Forecasting on I-94", title), Spacer(1, 4 * mm),
          P("Machine Learning Project Report — Topic 4: Traffic Prediction", subtitle), Spacer(1, 8 * mm),
          P("Team <b>NoTraffic</b> · IIIT-Bangalore · Semester 5 · November 2026", team), Spacer(1, 2 * mm),
          P(f"Code repository: {link(REPO_URL)}", team), Spacer(1, 5 * mm)]
story.append(table([
    ["Member", "Roll No.", "Main area"],
    ["Siddharth Brijesh Tripathi", "IMT2024011", "Setup, EDA and cleaning, evaluation protocol, Decision Tree"],
    ["Devaang Rastogi", "BT2024031", "Features and split, Polynomial Regression with and without PCA, benchmark pipeline, final results table"],
    ["Divyanshu Ghosh", "IMT2024068", "XGBoost; analyses B (visualization), E (errors) and F (explainability)"],
    ["Romir Gupta", "BT2024195", "AdaBoost.R2 and Gradient Boosting"],
    ["Sushmit Biswas", "BT2024038", "Random Forest and the Streamlit UI"],
], [0.26, 0.14, 0.60]))
story += [Spacer(1, 12 * mm), P(
    "<b>Summary.</b> We forecast the hourly traffic volume at one road sensor on westbound I-94 (Minnesota) one hour "
    "ahead, using only information available at prediction time. Seven models were tuned on the 2017 validation year "
    "and tested once on January–September 2018. "
    "Random Forest is the most accurate (test MAE 135.7 vehicles/hour, 49% below the best baseline), followed closely by "
    "XGBoost (139.3). Every trained model beats the best baseline, and all except AdaBoost.R2 do so in all nine test "
    f"months. Polynomial Regression with an Elastic Net penalty matches the single Decision Tree ({g(POLY_MAE)} vs {g(TREE_MAE)}); "
    f"adding PCA in front of it makes it slightly worse ({g(PCA_MAE)}). The analyses show that the last hour's traffic and "
    "the time of day drive the forecasts, weather adds almost nothing at this horizon, and the largest errors come from "
    "sudden drops in traffic, rush hours and snow. XGBoost gives almost the same accuracy as Random Forest from a model "
    "36 times smaller that answers a single request 5.5 times faster."), PageBreak()]

# 1-3
story += [P("1. Overview and task definition", h1), P(
    "Traffic on an urban freeway follows strong daily and weekly cycles, broken by holidays, weather and incidents. An "
    "accurate short-term forecast helps traffic-control centres anticipate congestion and helps commuters plan trips. "
    "The brief asks for a system that predicts future traffic from historical observations and other information that "
    "would realistically be available at prediction time, with fair benchmarking, baselines and analysis of errors."), P(
    f"<b>Task.</b> Predict {code('traffic_volume')} (vehicles per hour) at the next hour T, using information available "
    "at the end of hour T−1 (ADR-002). One horizon keeps all models comparable on the same target and rows, and it "
    "matches real-time use. Every model is scored on exactly the same 6,503 test hours."), P(
    f"<b>Code.</b> All code, notebooks, results, saved models and design decisions are in the project repository, "
    f"{link(REPO_URL)}. Its {code('README.md')} lists the setup and the steps to reproduce every result.")]
story += [P("2. Dataset and source", h1), P(
    "We use the Metro Interstate Traffic Volume dataset from the UCI Machine Learning Repository (id 492, CC BY 4.0, "
    "donated by John Hogue). The original source is the Minnesota Department of Transportation (MnDOT), Automatic "
    "Traffic Recorder station 301 on westbound I-94, roughly midway between Minneapolis and St Paul. It contains 48,204 "
    "hourly rows from October 2012 to September 2018, with weather (temperature, rain, snow, cloud cover, a weather "
    f"category) and a holiday label. It is downloaded with {code('python -m src.data')}."), P(
    "We chose it over multi-sensor datasets such as PEMS and LargeST because weather and holidays are included, the "
    "six-year span supports a clean chronological split, and its real quality problems give substantial cleaning work "
    "(ADR-001). The cost is that it has a single sensor, so there are no neighbouring-sensor features or sensor holdout.")]
story += [P("3. Exploratory data analysis", h1), P(
    "After removing duplicates and reindexing to a complete hourly range, the series has 52,551 hours (2012-10-02 to "
    "2018-09-30). The target ranges from 0 to 7,280 vehicles/hour and is bimodal (night vs day)."),
    figure(ASSETS / "eda" / "hourly_weekday_weekend.png", 0.92,
           "Figure 1. Mean traffic by hour: weekdays have two rush-hour peaks, weekends one plateau.")]
story += bullets([
    "<b>Rush hours.</b> Weekdays peak at about 6,000 vehicles/hour at 07:00 and 6,200 at 16:00, with a dip to about "
    "4,400 at 10:00. Weekends have one plateau of about 4,400 between 12:00 and 16:00.",
    "<b>Holidays.</b> There are 53 holiday days. On holiday weekdays the rush-hour peaks vanish and daytime traffic "
    "falls by about 30% (5,137 to 3,605).",
    "<b>Seasonality</b> is mild: December and January are about 10% lower than summer, with no long-term trend.",
    "<b>Weather.</b> Compared at the same weekday hours, snow lowers traffic by about 12%; rain has no visible effect; "
    "the correlation with temperature is 0.10.",
    "<b>Autocorrelation.</b> Lag 1 h: 0.915, 24 h: 0.863, 168 h (same hour last week): 0.946. These lags became the "
    "core features and the basis of two baselines.",
])
story.append(figure(ASSETS / "eda" / "coverage.png", 1.0,
                    "Figure 2. Data coverage. Most gaps are single hours, but there is a ten-month hole from August 2014 to June 2015."))

# 4
story += [P("4. Preprocessing and feature engineering", h1), P("4.1 Cleaning (ADR-008)", h2), table([
    ["Issue", "Evidence", "Decision"],
    ["Duplicate timestamps", "7,629 extra rows, one per weather description; no conflicting traffic values", "One row per hour; first weather category kept"],
    ["Missing hours", "11,976 of 52,551 expected hours", "Reindex to a full hourly range, flag was_missing"],
    ["Short gaps (≤ 3 h)", "2,771 hours", "Time interpolation, flagged is_imputed"],
    ["Long gaps (> 3 h)", "9,205 hours, largest 2014-08-08 → 2015-06-11", "Left missing, excluded from training and scoring"],
    ["Impossible weather", "10 × temp = 0 K; 1 × rain = 9,831 mm", "Set to missing, then interpolated"],
    ["Holiday label on 00:00 only", "61 labels, all at midnight", "Spread to the whole calendar day"],
    ["Near-zero daytime traffic", "18 hours on 4 days", "Flagged suspect_fault and kept for error analysis"],
], [0.22, 0.40, 0.38]), Spacer(1, 4 * mm), P("4.2 Features (ADR-009)", h2),
    P("Each row is indexed by the target hour T. All 36 features use information up to T−1 only:"), table([
    ["Group", "Features", "Rationale"],
    ["Lags (5)", "lag_1, lag_2, lag_3, lag_24, lag_168", "Momentum, same hour yesterday, same hour last week"],
    ["Rolling (6)", "mean and std over 3, 6, 24 h", "Local level and volatility; window T−w … T−1"],
    ["Calendar (9)", "hour, dow, month, weekend, holiday, sin/cos of hour and dow", "Known in advance, so not leakage"],
    ["Weather (16)", "temperature, rain, snow, clouds, 11 category flags, snow flag — all at T−1", "Observed weather at T is not known at prediction time"],
], [0.18, 0.44, 0.38]), Spacer(1, 3 * mm), P(
    "<b>Target form.</b> Tree models can predict either the level or the change from the last hour (forecast = lag_1 + "
    "predicted change). This was treated as a hyperparameter (ADR-012). The change form won on validation for all five "
    "tree-based models; the polynomial models predict the level directly.")]

# 5-6
story += [P("5. Leakage prevention", h1)] + bullets([
    "<b>Time shifts, not row shifts.</b> Lags and windows are computed on the complete hourly index, so a missing hour "
    "becomes a missing value rather than a wrong neighbour. Rows with any missing feature are dropped, which removes "
    "every window that reaches into a long gap.",
    "<b>Previous-hour weather only (ADR-004).</b> The weather recorded for hour T is never an input.",
    "<b>Scaling and PCA inside the pipeline.</b> They are fitted on each fit's training rows only, never on the rows "
    "used to score that fit.",
    f"<b>Boundary guard.</b> No interpolated gap is allowed to cross a split boundary; {code('src/split.py')} asserts this.",
    f"<b>Tests.</b> {code('tests/test_features.py')} scrambles every value from hour T onward and checks that the "
    "features at T do not change.",
    "<b>Known limitation.</b> An audit in the XGBoost notebook found that short-gap interpolation can make a lagged "
    "input depend on the target hour (when the missing hour is T−1, it is interpolated between T−2 and T). This "
    "affects 2,308 training, 17 validation and 11 test rows (0.17% of test). All models share it, so the comparison "
    "stays fair, but the effect is discussed in Section 11.",
])
story += [P("6. Split design (ADR-003)", h1), table([
    ["Split", "Period (target hour)", "Rows", "Use"],
    ["Train", "2012-10-09 → 2016-12-31", "25,417", "Fitting during tuning"],
    ["Validation", "2017-01-01 → 2017-12-31", "8,591", "Hyperparameter and target-form selection only"],
    ["Test", "2018-01-01 → 2018-09-30", "6,503", "Scored once, after refitting on train + validation"],
], [0.14, 0.28, 0.12, 0.46]), Spacer(1, 3 * mm), P(
    "The split is chronological and never shuffled. Validation and test drop rows whose target was interpolated, so "
    "scores are on real observations only. Features are built before splitting, so the first validation rows "
    "legitimately use late-2016 lags. There is no sensor holdout because the dataset has one sensor.")]

# 7
story += [P("7. Models, configurations and tuning", h1), P(
    f"All models follow one protocol (ADR-010, {code('src/evaluate.py')}): tune on validation, choose the simplest "
    "configuration within 1% of the best validation MAE, refit on train + validation, and score the test year once. "
    "MAE is the primary metric; RMSE, R² and MAPE (on hours with at least 100 vehicles) are secondary. The two "
    "polynomial models follow the same protocol: every setting is fitted on 2012–2016 and scored once on 2017, with "
    "no cross-validation folds. For them, fewer polynomial terms and stronger penalties count as simpler."), table([
    ["Model", "Search", "Selected configuration"],
    ["Baselines", "—", "Last hour (lag_1); same hour last week (lag_168); hour × weekday mean of the fitting data"],
    ["Decision Tree", "176 fits: target form × depth (3 to unlimited) × min leaf (1–200)", "Change target, max_depth 14, min_samples_leaf 50 (452 leaves after refit)"],
    ["Random Forest", "target form, depth, min leaf, max_features; tree-count sweep 25–200", "Change target, 100 trees, max_depth 18, min_samples_leaf 5, max_features 0.33"],
    ["AdaBoost.R2", "8 configurations × 2 target forms", "Change target, 25 trees of depth 6, linear loss, learning rate 0.5"],
    ["Gradient Boosting", "8 configurations × 2 target forms", "Change target, 120 trees of depth 4, learning rate 0.1"],
    ["XGBoost", "12 configurations (depth × trees × target form)", "Change target, 250 trees of depth 6, histogram method, L2 = 1"],
    ["Polynomial Regression", f"Grid scored on 2017: degree {{1, 2, 3}} × {L1} (L1, 6 values, 100 → 0.3) × {L2} (L2, 4 values, 0 → 0.1): 72 settings",
     f"Standardise → degree-{P_PARAMS['degree']} polynomial ({NZ_P[1]:,} terms) → standardise → Elastic Net, {L1} = {P_PARAMS['l1']:g}, "
     f"{L2} = {P_PARAMS['l2']:g} ({NZ_P[0]:,} non-zero terms)"],
    ["PCA + Polynomial Regression", "Same grid × PCA variance kept {80, 90, 95, 99, 99.9%}: 360 settings",
     f"Standardise → PCA keeping {C_PARAMS['n_components'] * 100:g}% of variance ({IMP['pca_components']} of 36 components) → "
     f"degree {C_PARAMS['degree']} ({NZ_C[1]:,} terms) → standardise → Elastic Net, {L1} = {C_PARAMS['l1']:g}, {L2} = {C_PARAMS['l2']:g} "
     f"({NZ_C[0]:,} non-zero terms)"],
], [0.20, 0.36, 0.44]), Spacer(1, 3 * mm),
    figure(ASSETS / "models" / "decision_tree" / "depth_curve.png", 0.85,
           "Figure 3. Decision Tree validation MAE by depth: the minimum leaf size, not depth, is what controls overfitting."), P(
    "<b>Polynomial Regression.</b> A straight-line model cannot express interactions such as “rush hour only on "
    "weekdays”. Polynomial features add every product of up to three inputs; with 9,138 terms the regression needs "
    f"regularisation, so it is an Elastic Net with separate strengths for the lasso and ridge parts: "
    f"{L1}·Σ|w| + ({L2}/2)·Σw². The inputs are standardised before the expansion, which keeps x, x² and x³ small and "
    "less collinear, and the terms are standardised again after it, so the penalty treats every term alike. The L1 "
    "part sets most coefficients to exactly zero."), P(
    "<b>PCA</b> was applied only to the polynomial model, and the number of components is set by a variance threshold: "
    "PCA keeps the fewest components whose share of the variance reaches it. Trees are scale-invariant and split on "
    "raw features such as hour and the lags; rotating the features would remove those clean splits.")]

# 8
story += [P("8. Evaluation results", h1), KeepTogether([
    table(results_rows(), [0.05, 0.30, 0.075, 0.08, 0.07, 0.08, 0.255, 0.09]), P(
        "Table: final test results (2018). The gain is the drop in MAE relative to the hour × weekday mean, the best "
        "baseline on validation, with a 95% day-block bootstrap interval (whole days are resampled because hours within a "
        "day are correlated). “Months won” counts the test months in which the model's MAE is below the baseline's. "
        f"Produced by {code('python -m src.results_table')} from the saved predictions.", caption)])]
story += bullets([
    "<b>Random Forest is best</b> (MAE 135.7, R² 0.988), 49% below the best baseline. Its lead over XGBoost is small "
    "but consistent: 3.6 vehicles/hour, 95% interval [2.2, 5.0].",
    "<b>Boosting.</b> XGBoost (139.3) is clearly better than Gradient Boosting (152.8), which is statistically tied "
    "with the single Decision Tree (difference 0.4, interval [−2.7, 3.0]). AdaBoost.R2 (212.9) is the weakest model "
    "but still beats the baseline by 20%.",
    "<b>Polynomial Regression matches the Decision Tree.</b> With degree-3 terms and an Elastic Net, the regression "
    f"reaches MAE {g(POLY_MAE)}, statistically tied with the Decision Tree (difference {g(PT['diff'])}, interval "
    f"[{g(PT['ci_low'])}, {g(PT['ci_high'])}]) and {g(FIN['poly_enet']['gain_pct'])}% below the best baseline. The interaction "
    f"terms do most of the work: on the 2017 validation year the best degree-1 setting scored {VBD['1']:.0f}, degree 2 "
    f"scored {VBD['2']:.0f} and degree 3 scored {VBD['3']:.0f}.",
    "<b>The gains are consistent.</b> All seven trained models have confidence intervals well above zero and beat the "
    "baseline in every test month except AdaBoost.R2 (8 of 9). Validation-to-test rankings are unchanged.",
    f"<b>PCA does not help.</b> PCA + Polynomial Regression is {g(PP['diff'])} vehicles/hour worse than the same model "
    f"without PCA (paired interval [{g(PP['ci_low'])}, {g(PP['ci_high'])}]). Keeping more variance was better {VARIANCE_TEXT}, "
    f"and the selected threshold ({C_PARAMS['n_components'] * 100:g}%) is the largest tested: variance is not the same as "
    f"relevance to the target. PCA did make the final fit {PAIR['fit_speedup_pca']:.1f}× faster.",
    f"<b>Cost.</b> Final fits range from 0.4 s (Decision Tree) to about {E_POLY['controlled_fit_s']:.0f} s (Polynomial "
    "Regression). Section 9.4 compares training time, prediction latency and model size for all seven models on one machine.",
])

# 9
story += [P("9. Additional analyses", h1), P(
    "We selected analyses B, E and F (ADR-005) and also completed the backup analysis C (model efficiency). B, E and F "
    "use the saved test predictions of every model on the same 6,503 hours, so they compare models directly; C times "
    "the same seven saved models on one machine."),
    KeepTogether([P("9.1 Analysis B — Traffic patterns and prediction visualization", h2),
                  figure(ASSETS / "analysis" / "traffic_visualization" / "actual_vs_predicted_week.png", 1.0,
                         "Figure 4. Actual vs predicted traffic in a representative test week (4–10 June 2018, chosen "
                         "by calendar rules, not by error). Shading marks weekday rush hours.")]),
    figure(ASSETS / "analysis" / "traffic_visualization" / "hourly_prediction_profiles.png", 1.0,
           "Figure 5. Mean hourly profiles over the whole test period for weekdays and weekends.")]
story += bullets([
    "The best models follow the daily cycle closely; in the representative week Random Forest's MAE is 124.8 and "
    "XGBoost's 132.2.",
    "Both models place the weekday peaks at the correct hours (07:00 and 16:00) but slightly under-predict their "
    "height: by 71 and 58 vehicles/hour in the morning and by 96 and 107 in the evening.",
    "Every model places both weekday peaks at the correct hours. AdaBoost under-predicts the evening peak by 448 "
    f"vehicles/hour and the two polynomial models by about {POLY_PEAK}, which matches their higher overall errors.",
])
story += [P("9.2 Analysis E — Error analysis", h2),
          table(segment_rows(), [0.22, 0.07, 0.11, 0.10, 0.11, 0.10, 0.15, 0.14]),
          P("Table: test MAE (vehicles/hour) by segment for the five strongest models.", caption),
          figure(HA / "analysis" / "error_analysis" / "sudden_change_mae.png", 1.0,
                 "Figure 6. MAE when traffic changes sharply. A sudden change is an hour-to-hour change larger than "
                 "1,271 vehicles/hour, the 90th percentile in the training data.")]
story += bullets([
    "<b>Rush hours are hardest.</b> Every model's peak MAE is higher than its off-peak MAE (Random Forest 190.8 vs "
    "119.1). Hour by hour, Random Forest's errors are largest at 07:00 and during the late-evening decline "
    "(21:00–23:00, MAE 212–226) and smallest between 02:00 and 04:00 (25–39).",
    "<b>Holidays are harder</b> for most models, because only about 53 holiday days exist in training. XGBoost is "
    "best on holidays (142.8), even though Random Forest is best overall.",
    f"<b>Snow is the hardest weather category for every model</b> (Random Forest 187.4, Polynomial Regression {g(ERR['poly_snow'])}), "
    "and all models over-predict on average during snow, which is consistent with the 12% drop found in the EDA.",
    "<b>Sudden drops are the main failure.</b> All seven models have higher MAE during sudden decreases than in normal "
    "hours, and all over-predict them on average (Random Forest by +161 vehicles/hour). A next-hour model only sees a "
    f"drop once it appears in lag_1. Sudden increases are handled better: Polynomial Regression's increase MAE ({g(ERR['poly_increase'])}) "
    f"is second only to Random Forest's ({g(ERR['increase_mae']['random_forest'])}).",
    "<b>Shared worst case.</b> 21 May 2018 at 13:00 is the largest error for all seven models: traffic fell from "
    "4,810 to 2,040 and recovered the next hour. The dataset has no incident labels, so the cause is unknown.",
])
story += [KeepTogether([P("9.3 Analysis F — Interpretability and explainability", h2),
                        figure(HA / "analysis" / "model_explainability" / "feature_importance_comparison.png", 1.0,
                               "Figure 7. Permutation importance (increase in test MAE when a feature is shuffled) for "
                               "each model's most important features.")]),
          table(group_rows(), [0.32, 0.17, 0.17, 0.17, 0.17]),
          P("Table: joint group permutation importance (increase in MAE, vehicles/hour) on a fixed sample of 600 test hours.", caption)]
story += bullets([
    "<b>The last hour's traffic dominates every tree model</b> (lag_1 adds 1,680–1,950 vehicles/hour of error when "
    f"shuffled) and Polynomial Regression ({g(IMP['lag_1']['poly_enet'], 0)}). For the change-form models it is both the anchor "
    "of the forecast and an input. With PCA, the recent-traffic signal is spread across components, so roll_mean_6 "
    f"({g(PCA_TOP['roll_mean_6'], 0)}) ranks above lag_1 ({g(IMP['lag_1']['pca_poly_enet'], 0)}).",
    f"<b>The clock is second</b> (calendar group 420–670 for the tree models, {g(G['poly_enet']['calendar'], 0)} for Polynomial "
    f"Regression and {g(G['pca_poly_enet']['calendar'], 0)} with PCA): the polynomial interaction terms let the regression use "
    "the time of day as much as the trees do.",
    f"<b>Weather barely matters</b> at a one-hour horizon ({W_LO:.0f}–{W_HI:.0f} vehicles/hour), which agrees with the EDA.",
    "<b>Local SHAP explanations are plausible.</b> For a weekday at 07:00, the tree models attribute a large positive "
    "change to hour_sin (the morning ramp, up to +1,030 vehicles/hour for the Decision Tree), with last week's traffic "
    "adding more. At 02:00 the same feature pushes the forecast down. Tree SHAP is unavailable for AdaBoost in the "
    "installed library, and the polynomial models have no exact per-feature decomposition (they are linear in "
    f"thousands of expanded terms, not in the 36 inputs; the Elastic Net keeps {NZ_P[0]:,} of {NZ_P[1]:,} terms, or "
    f"{NZ_C[0]:,} of {NZ_C[1]:,} with PCA), so these three are explained by permutation importance only.",
    "The single tree's top split (hour_sin > 0.92, i.e. 05:00–07:00) predicts a weekday rise of about 1,700 "
    "vehicles/hour: the models have learned the daily cycle as expected changes from the last hour.",
])


# 9.4 Analysis C
eff = pd.read_csv(HA / "analysis" / "model_efficiency" / "efficiency_metrics.csv").set_index("model")
EFF_LABELS = {"random_forest": "Random Forest", "xgboost": "XGBoost", "gradient_boosting": "Gradient Boosting",
              "decision_tree": "Decision Tree", "poly_enet": "Polynomial Regression",
              "pca_poly_enet": "PCA + Polynomial Regression", "adaboost": "AdaBoost.R2"}


def efficiency_rows():
    rows = [["Model", "Test MAE", "Final fit (s)", "One request, median (ms)", "Whole test year (s)", "Saved size (MiB)"]]
    for m in eff.sort_values("test_MAE").index:
        r = eff.loc[m]
        fit = f"{r.controlled_fit_s:.1f}" + (" *" if "1.8.0" in str(r.fit_timing_source) else "")
        rows.append([EFF_LABELS[m], f1(r.test_MAE), fit, f"{r.single_row_median_ms:.1f}", f"{r.batch_predict_s:.3f}",
                     f"{r.size_MiB:.2f}"])
    return rows


story += [KeepTogether([P("9.4 Analysis C — Model efficiency", h2), P(
    "Notebook 10 re-fits each selected model once on the same train + validation rows (34,008 hours), with at most "
    "four CPU threads, and checks that every re-fit reproduces the saved test predictions. It then times 150 "
    "single-row prediction calls per model, predicts the whole test year three times, and measures the saved model "
    "file."), table(efficiency_rows(), [0.27, 0.10, 0.12, 0.18, 0.16, 0.17]), P(
    "Table: efficiency on one machine (8 logical CPUs, 4-thread budget). * Gradient Boosting was re-fitted under "
    "scikit-learn 1.8.0 to reproduce its saved predictions exactly. The polynomial model files are zlib-compressed."
    + (" Polynomial rows: timed with the protocol of notebook 10 and scaled to this machine by re-timing the earlier "
       "polynomial models in the same run." if N["efficiency"].get("calibrated") else ""),
    caption)]),
    figure(HA / "analysis" / "model_efficiency" / "efficiency_comparison.png", 1.0,
           "Figure 8. Training time, single-request latency, saved size, and accuracy against request cost (log scales).")]
story += bullets([
    "<b>Random Forest is the most accurate but the most expensive to run.</b> Its saved model is 36.9 MiB and one "
    "request takes a median 40 ms, the slowest of all seven.",
    "<b>XGBoost is the practical choice for real-time use.</b> Its MAE is only 2.7% higher than Random Forest's, but "
    "its model is 36 times smaller (1.0 MiB) and a single request is 5.5 times faster (7.3 ms).",
    "<b>The Decision Tree is the lightest model</b>: 0.06 MiB, 1.3 ms per request and a 0.4 s fit, for 12.9% more "
    "error than Random Forest. Gradient Boosting matches its accuracy with a similar request time.",
    f"<b>The polynomial models are the slowest to train</b> ({E_POLY['controlled_fit_s']:.0f} s, and {E_PCA['controlled_fit_s']:.0f} s "
    "with PCA), because every row is expanded into thousands of terms; for the same reason a request costs about "
    f"{E_POLY['single_row_median_ms'] / E_TREE['single_row_median_ms']:.0f} times as long as the Decision Tree's for the same "
    "accuracy. PCA makes the expansion smaller, but does not improve accuracy.",
    "<b>Limits.</b> These are single runs on one laptop; timings vary with CPU load and library versions, and file "
    "size is not memory use. All seven models answer a request in well under a second, so any of them is fast enough "
    "for an hourly forecast.",
])

# 10-12
story += [P("10. User interface", h1), P(
    f"The Streamlit app ({code('streamlit run app/app.py')}, ADR-006) loads every saved model from {code('models/')} "
    "and the results and prediction files, so new models appear without code changes. It has four tabs:")]
story += bullets([
    "<b>Live forecast and what-if simulator.</b> Pick a date and hour in 2017–2018 (or a preset such as a rush hour, "
    "holiday or weekend) to see every model's next-hour forecast against the actual value, with the previous 48 hours "
    "for context. Changing the previous-hour weather, the holiday flag or the last hour's traffic updates the forecasts "
    "live. A sensitivity chart shows how the forecast responds as one input moves across its whole range, and a note "
    "explains when a tree model ignores a changed input for the selected hour.",
    "<b>Benchmarking.</b> The consolidated results table, a comparison chart against the three baselines, and fit "
    "time, latency and model size.",
    "<b>Patterns and error analysis (B, E).</b> Weekly actual-vs-predicted overlays, hourly MAE for each model, and "
    "peak / off-peak and day-type comparisons.",
    "<b>Explainability (F).</b> Global feature importance for every model and a local SHAP breakdown for any selected "
    "hour for the tree models; the polynomial models show global importance only.",
])
story += [P("11. Limitations", h1)] + bullets([
    "<b>One sensor, one direction.</b> No spatial features, sensor holdout or cross-location comparison is possible.",
    "<b>Partial test year.</b> The test period covers January–September 2018 only, so late-autumn and December "
    "patterns are not tested.",
    "<b>Interpolation leakage.</b> Short-gap interpolation lets 0.17% of test rows (and 9% of training rows) use a "
    "value from the target hour through an interpolated lag. It affects all models equally, but the absolute errors "
    "may be slightly optimistic. A fix is to interpolate using past values only, or drop rows whose lags were interpolated.",
    "<b>Sudden changes are unpredictable from past traffic alone.</b> Incidents, closures and events are not in the "
    "data; the dataset has no speed, occupancy or incident labels.",
    "<b>Limited tuning grids</b> for the boosting models (8–12 configurations each); a larger search might narrow the "
    "gap to Random Forest.",
    f"<b>Convergence.</b> A few tuning fits of the polynomial models ({PAIR['poly_enet_n_not_converged']} of "
    f"{PAIR['poly_enet_n_trials']}, and {PAIR['pca_poly_enet_n_not_converged']} of {PAIR['pca_poly_enet_n_trials']} with PCA) "
    "stopped at the iteration cap slightly above the convergence tolerance; both final models converged.",
    "<b>Single horizon.</b> Only the next hour is forecast; longer horizons would rely less on lag_1 and more on "
    "calendar and weather.",
    "<b>Associations, not causes.</b> The weather and segment results describe where errors occur; groups differ in "
    "time of day and season, so they do not show causal effects.",
])
story += [P("12. Conclusions", h1), P(
    "A careful pipeline — cleaning that respects gaps, features restricted to past information, a chronological split, "
    "and one shared evaluation protocol — makes the models directly comparable. Predicting the change from the last "
    "hour was the most effective modelling choice for every tree model. Random Forest is the most accurate model, with "
    "XGBoost a close second at a fraction of the prediction time and model size, which makes XGBoost the more "
    "practical choice for real-time use. Every trained model beats the strongest baseline consistently, month by "
    "month. Polynomial terms with an Elastic Net make a regression as accurate as a single decision tree; PCA in front "
    "of it did not help, because unsupervised dimensionality reduction discarded signal the model needed. The analyses "
    "agree on what the models learned — recent traffic sets the level and the clock sets the expected change — and on "
    "where they fail: rush-hour ramps, holidays, snow and sudden drops that recent traffic cannot anticipate."), P(
    f"<b>Reproducibility.</b> Every number in this report comes from the repository ({link(REPO_URL)}): the steps are listed in "
    f"{code('README.md')}, the design decisions in {code('docs/Decisions')} (ADR-001 to ADR-016), the final table is "
    f"rebuilt with {code('python -m src.results_table')}, and this version of the report with "
    f"{code('python holdout_validation/report/build_report_holdout.py')}.")]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=18 * mm,
                        bottomMargin=20 * mm, title="NoTraffic — Next-Hour Traffic Forecasting on I-94",
                        author="Team NoTraffic")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
