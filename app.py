# ============================================================
# DATAQUEST 2026 — TASKS 1, 2 & 3 + BONUS
# EDA Tool + Logistic Regression Scorecard + Business Simulator
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import missingno as msno
import io, warnings, os
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix
)
from sklearn.impute import SimpleImputer

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="DataQuest 2026 — Full Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# DESIGN TOKENS
# ─────────────────────────────────────────────
C = {
    "bg":       "#0D1117",
    "surface":  "#161B22",
    "surface2": "#EFF0F2",
    "border":   "#F1F3F6",
    "accent":   "#388BFD",
    "cyan":     "#155C9A",
    "green":    "#3FB950",
    "yellow":   "#D29922",
    "red":      "#F85149",
    "text":     "#238AE5",
    "muted":    "#2249F5",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500&family=Outfit:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {{
    background-color: {C["bg"]} !important;
    color: {C["text"]};
    font-family: 'Outfit', sans-serif;
}}
h1, h2, h3 {{
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700;
    color: {C["text"]} !important;
    letter-spacing: -0.02em;
}}
.main .block-container {{ padding: 1.5rem 2rem; max-width: 1440px; }}

section[data-testid="stSidebar"] {{
    background: {C["surface"]} !important;
    border-right: 1px solid {C["border"]} !important;
}}
section[data-testid="stSidebar"] * {{ color: {C["text"]} !important; }}
section[data-testid="stSidebar"] .stRadio label {{
    font-size: 0.875rem;
    padding: 0.4rem 0.7rem;
    border-radius: 6px;
    display: block;
    cursor: pointer;
    transition: background 0.15s;
}}
section[data-testid="stSidebar"] .stRadio label:hover {{ background: {C["surface2"]}; }}

.kpi-row {{ display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }}
.kpi {{
    flex: 1; min-width: 140px;
    background: {C["surface"]};
    border: 1px solid {C["border"]};
    border-radius: 10px;
    padding: 1rem 1.2rem;
    border-top: 3px solid var(--c, {C["accent"]});
}}
.kpi-label {{ font-size: 0.68rem; letter-spacing: 0.1em; text-transform: uppercase; color: {C["muted"]}; margin-bottom: 0.3rem; }}
.kpi-value {{ font-family: 'JetBrains Mono', monospace; font-size: 1.8rem; font-weight: 400; line-height: 1; color: {C["text"]}; }}
.kpi-sub {{ font-size: 0.72rem; color: {C["muted"]}; margin-top: 0.25rem; }}

.sec {{
    font-family: 'Outfit', sans-serif;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {C["muted"]};
    border-bottom: 1px solid {C["border"]};
    padding-bottom: 0.4rem;
    margin: 1.5rem 0 0.75rem;
}}

.callout {{
    background: {C["surface2"]};
    border-left: 3px solid {C["accent"]};
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    font-size: 0.875rem;
    line-height: 1.6;
    margin: 0.75rem 0;
}}
.callout.warn  {{ border-left-color: {C["yellow"]}; }}
.callout.ok    {{ border-left-color: {C["green"]}; }}
.callout.bad   {{ border-left-color: {C["red"]}; }}

.stTabs [data-baseweb="tab-list"] {{
    background: {C["surface"]} !important;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent !important;
    color: {C["muted"]} !important;
    border-radius: 6px;
    font-size: 0.875rem;
    padding: 0.4rem 1rem;
}}
.stTabs [aria-selected="true"] {{
    background: {C["surface2"]} !important;
    color: {C["text"]} !important;
}}

.stButton button {{
    background: {C["accent"]};
    color: white;
    border: none;
    border-radius: 6px;
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
    font-size: 0.875rem;
}}

.pill {{
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
}}
.pill-strong {{ background: rgba(63,185,80,0.15); color: #3FB950; border: 1px solid rgba(63,185,80,0.3); }}
.pill-medium {{ background: rgba(210,153,34,0.15); color: #D29922; border: 1px solid rgba(210,153,34,0.3); }}
.pill-weak   {{ background: rgba(139,148,158,0.15); color: #8B949E; border: 1px solid rgba(139,148,158,0.3); }}

hr {{ border-color: {C["border"]} !important; }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────
PL = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Outfit, sans-serif", size=12, color=C["text"]),
    title_font=dict(family="Outfit, sans-serif", size=14, color=C["text"]),
    xaxis=dict(gridcolor=C["border"], linecolor=C["border"], tickfont_color=C["muted"], zeroline=False),
    yaxis=dict(gridcolor=C["border"], linecolor=C["border"], tickfont_color=C["muted"], zeroline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)", font_color=C["muted"]),
    margin=dict(l=10, r=10, t=40, b=10),
    coloraxis_colorbar=dict(tickfont_color=C["muted"], title_font_color=C["muted"]),
)
RISK_SCALE = [[0, C["green"]], [0.5, C["yellow"]], [1, C["red"]]]

def tfig(fig, title=""):
    fig.update_layout(**PL)
    if title:
        fig.update_layout(title=dict(text=title, font_size=13))
    return fig

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def kpi(label, value, sub="", color=None):
    c = color or C["accent"]
    return (f'<div class="kpi" style="--c:{c}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            + (f'<div class="kpi-sub">{sub}</div>' if sub else "")
            + "</div>")

def sec(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)

def callout(text, kind=""):
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)

def iv_pill(iv):
    if iv >= 0.3:  return '<span class="pill pill-strong">Strong</span>'
    if iv >= 0.1:  return '<span class="pill pill-medium">Medium</span>'
    return '<span class="pill pill-weak">Weak / Useless</span>'

# ─────────────────────────────────────────────
# DATA LOAD + CLEAN (FIXED DATE PARSING)
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    # Check file existence
    if not os.path.exists("loan_book.csv"):
        st.error("❌ File 'loan_book.csv' not found. Make sure it's in the same directory as app.py.")
        return pd.DataFrame()

    df = pd.read_csv("loan_book.csv")
    df.columns = [c.lower().strip() for c in df.columns]

    # Debug: print column names to Streamlit Cloud logs
    print("Columns found:", df.columns.tolist())

    # --- Find the date column (case‑insensitive) ---
    date_candidates = ["application_date", "app_date", "date", "applicationdate"]
    date_col = None
    for cand in date_candidates:
        if cand in df.columns:
            date_col = cand
            break

    if date_col is None:
        st.error("⚠️ No date column found. Available columns: " + ", ".join(df.columns))
        # Create dummy date column to avoid crashes later
        df["app_date"] = pd.NaT
        df["app_month"] = ""
        df["app_year"] = 0
    else:
        # Force to string first – prevents TypeError from numeric/list data
        df[date_col] = df[date_col].astype(str)

        # Parse dates with mixed formats
        df["app_date"] = pd.to_datetime(
            df[date_col],
            format="mixed",          # pandas 2.0+ handles multiple formats
            errors="coerce"
        )
        # If all parsing failed, create a dummy date range
        if df["app_date"].isnull().all():
            st.warning("Could not parse any dates. Using row index as date substitute.")
            df["app_date"] = pd.date_range("2020-01-01", periods=len(df), freq="D")

        df["app_month"] = df["app_date"].dt.to_period("M").astype(str)
        df["app_year"]  = df["app_date"].dt.year.fillna(0).astype(int)

    # Normalise home_ownership (14 dirty variants -> 4)
    df["home_ownership"] = df["home_ownership"].astype(str).str.upper().str.strip()
    df["home_ownership"] = df["home_ownership"].replace({"RENTING": "RENT", "OWNER": "OWN"})
    df["home_ownership"] = df["home_ownership"].where(
        df["home_ownership"].isin(["RENT", "OWN", "MORTGAGE", "OTHER"]), "OTHER"
    )

    # Normalise loan_purpose (case + spacing)
    df["loan_purpose"] = (df["loan_purpose"].astype(str)
                          .str.lower().str.strip()
                          .str.replace(" ", "_").str.replace("-", "_"))
    df["loan_purpose"] = df["loan_purpose"].where(
        df["loan_purpose"].isin([
            "debt_consolidation", "home_improvement", "major_purchase",
            "small_business", "medical", "education", "other"
        ]), "other"
    )

    # Missingness indicators
    for col in ["annual_income", "employment_length_years",
                "num_open_accounts", "months_since_last_delinquency"]:
        if col in df.columns:
            df[f"{col}_missing"] = df[col].isnull().astype(int)

    df["default_flag"] = df["default_flag"].astype(int)
    return df


@st.cache_data
def compute_woe_iv(df, target="default_flag"):
    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c != target and not c.endswith("_missing") and df[c].nunique() > 4]
    results = []
    bins_map = {}
    for col in num_cols:
        try:
            series = df[col].dropna()
            bins = pd.qcut(series, q=5, duplicates="drop")
            idx = df[col].dropna().index
            grp = pd.DataFrame({"bin": bins, "target": df.loc[idx, target]})
            stats = grp.groupby("bin")["target"].agg(["sum", "count"])
            stats.columns = ["bad", "total"]
            stats["good"] = stats["total"] - stats["bad"]
            t_bad  = stats["bad"].sum()
            t_good = stats["good"].sum()
            stats["pct_bad"]  = stats["bad"]  / (t_bad  + 1e-9)
            stats["pct_good"] = stats["good"] / (t_good + 1e-9)
            stats["woe"] = np.log(stats["pct_bad"] / (stats["pct_good"] + 1e-9))
            stats["iv"]  = (stats["pct_bad"] - stats["pct_good"]) * stats["woe"]
            total_iv = stats["iv"].sum()
            results.append({
                "Feature": col,
                "IV": round(total_iv, 4),
                "Strength": ("Strong" if total_iv >= 0.3 else
                             "Medium" if total_iv >= 0.1 else
                             "Weak"   if total_iv >= 0.02 else "Useless"),
            })
            bins_map[col] = stats
        except Exception:
            continue
    out = pd.DataFrame(results).sort_values("IV", ascending=False).reset_index(drop=True)
    return out, bins_map


df = load_data()
iv_table, bins_map = compute_woe_iv(df)
TARGET = "default_flag"

NUM_COLS = [c for c in df.select_dtypes(include="number").columns
            if c != TARGET and not c.endswith("_missing") and df[c].nunique() > 4]
CAT_COLS = ["home_ownership", "region", "loan_purpose", "email_domain_type", "application_dow"]

# ─────────────────────────────────────────────
# TASK 2 — FEATURE ENGINEERING + MODEL
# ─────────────────────────────────────────────
BASELINE_FEATS = [
    "interest_rate", "dti_ratio", "credit_utilisation_pct",
    "num_delinquencies_2yr", "age",
]

ENGINEERED_FEATS = [
    # Raw strong predictors
    "interest_rate", "num_delinquencies_2yr", "months_since_oldest_account",
    "employment_length_years", "dti_ratio", "credit_utilisation_pct",
    "pct_accounts_current", "num_hard_inquiries_6mo", "num_open_accounts",
    "months_at_current_address", "phone_verified", "age",
    # Log transforms — fixes skew
    "log_income", "log_loan", "log_revolving",
    # Ratio features — affordability
    "income_to_loan", "revolving_to_income", "payment_to_income",
    # Interaction terms — captures joint risk
    "dti_x_util", "delinq_x_inquiries", "rate_x_dti", "delinq_x_util",
    # Binary risk flags — non-linear thresholds
    "high_util", "high_dti", "young_borrower", "thin_file", "multiple_delinq",
    # Missingness-as-signal
    "has_delinquency", "delinq_recent", "income_missing", "emp_missing",
    # Date
    "app_month_num",
    # Target-encoded categoricals
    "home_ownership_risk", "loan_purpose_risk", "email_domain_type_risk", "region_risk",
]

FEATURE_GROUPS = {
    "Raw predictors": [
        "interest_rate", "num_delinquencies_2yr", "months_since_oldest_account",
        "employment_length_years", "dti_ratio", "credit_utilisation_pct",
        "pct_accounts_current", "num_hard_inquiries_6mo", "num_open_accounts",
        "months_at_current_address", "phone_verified", "age",
    ],
    "Log transforms": ["log_income", "log_loan", "log_revolving"],
    "Ratio / affordability": ["income_to_loan", "revolving_to_income", "payment_to_income"],
    "Interaction terms": ["dti_x_util", "delinq_x_inquiries", "rate_x_dti", "delinq_x_util"],
    "Binary risk flags": ["high_util", "high_dti", "young_borrower", "thin_file", "multiple_delinq"],
    "Missingness signals": ["has_delinquency", "delinq_recent", "income_missing", "emp_missing"],
    "Target-encoded cats": ["home_ownership_risk", "loan_purpose_risk",
                            "email_domain_type_risk", "region_risk"],
}

ENGINEERING_RATIONALE = {
    "log_income":         "annual_income is right-skewed (max R2M vs median R52k). Log linearises its relationship with log-odds.",
    "log_loan":           "loan_amount is skewed. Log transform stabilises variance.",
    "log_revolving":      "total_revolving_balance is zero-inflated and skewed.",
    "has_delinquency":    "months_since_last_delinquency is 50% missing MNAR. Missingness = no history = lower risk (7.9% vs 22.9% default). Converts missingness to signal.",
    "delinq_recent":      "A delinquency in the last 12 months is far more predictive than one 5 years ago. Separates recency effect.",
    "income_to_loan":     "Affordability ratio — low income relative to loan amount indicates stress.",
    "revolving_to_income":"Revolving debt burden — captures leverage beyond DTI.",
    "payment_to_income":  "Estimated monthly payment / monthly income — forward-looking affordability.",
    "dti_x_util":         "EDA showed both DTI and utilisation individually predict default. Borrowers stressed on BOTH are highest risk — interaction captures this synergy.",
    "delinq_x_inquiries": "Combines two behavioural signals: past payment failure × recent credit-seeking behaviour.",
    "rate_x_dti":         "High interest rate on an already-stretched borrower — compounds affordability risk.",
    "delinq_x_util":      "Prior delinquency × current revolving utilisation — persistence of financial stress.",
    "high_util":          "credit_utilisation_pct > 70% — non-linear threshold identified in EDA (default rate jumps from 19% to 31%).",
    "high_dti":           "dti_ratio > 35% — EDA showed stepwise jump in default rate at this level.",
    "young_borrower":     "age < 30 — thinner credit history, less financial stability. age is a regulatory risk but used here as proxy for credit maturity.",
    "thin_file":          "months_since_oldest_account < 24 — less than 2 years of credit history.",
    "multiple_delinq":    "3+ delinquencies in 2 years — captures repeat offenders vs isolated incidents.",
    "home_ownership_risk":"Target-encoded: replaces categorical with mean default rate per category (fit on train only to prevent leakage).",
    "loan_purpose_risk":  "Target-encoded: small_business and medical loans have higher default rates.",
    "email_domain_type_risk": "Target-encoded: regulatory caution applies — monitored in fairness dashboard.",
    "region_risk":        "Target-encoded: geographic risk; regulatory caution applies.",
    "income_missing":     "Missing income flag — missingness may signal inability to verify income.",
    "emp_missing":        "Missing employment length — may signal self-employment or unstable employment.",
    "app_month_num":      "Application month — captures seasonality in borrower risk profile.",
}


# ──────────────────────────────────────────────────────────────
# TASK 3 SHARED DATA HELPERS (defined at module level)
# ──────────────────────────────────────────────────────────────
def get_threshold_sweep(proba, y_te, rev_good, loss_bad):
    thresholds = np.round(np.linspace(0.05, 0.95, 91), 2)
    rows = []
    for t in thresholds:
        approved = (proba < t)
        n_app  = int(approved.sum())
        n_good = int(((approved) & (y_te == 0)).sum())
        n_bad  = int(((approved) & (y_te == 1)).sum())
        n_dec  = int((~approved).sum())
        profit = n_good * rev_good - n_bad * loss_bad
        bad_rate = n_bad / (n_app + 1e-9)
        tp = int(((~approved) & (y_te == 1)).sum())
        fp = int(((~approved) & (y_te == 0)).sum())
        fn = int(((approved)  & (y_te == 1)).sum())
        prec_v = tp / (tp + fp + 1e-9)
        rec_v  = tp / (tp + fn + 1e-9)
        rows.append({
            "threshold":         t,
            "approved":          n_app,
            "declined":          n_dec,
            "good_approved":     n_good,
            "bad_approved":      n_bad,
            "approval_rate":     n_app / len(y_te),
            "bad_rate_approved": bad_rate,
            "profit":            profit,
            "precision":         prec_v,
            "recall":            rec_v,
        })
    return pd.DataFrame(rows)


def get_decile_table(proba, y_te):
    tmp = pd.DataFrame({"proba": proba, "default": y_te})
    tmp["decile"] = pd.qcut(proba, q=10, labels=False, duplicates="drop")
    d = tmp.groupby("decile").agg(
        count=("default", "count"),
        defaults=("default", "sum"),
        default_rate=("default", "mean"),
        avg_proba=("proba", "mean"),
    ).reset_index()
    d["decile_label"] = ["D" + str(i + 1) for i in range(len(d))]
    return d


@st.cache_data
def engineer_features(df_raw):
    """Full feature engineering pipeline — returns (train_df, test_df)."""
    train = df_raw[df_raw["set"] == "train"].copy().reset_index(drop=True)
    test  = df_raw[df_raw["set"] == "test"].copy().reset_index(drop=True)

    def _eng(d, fit):
        d = d.copy()
        # Cleaning
        d["home_ownership"] = (d["home_ownership"].astype(str).str.upper().str.strip()
                               .replace({"RENTING":"RENT","OWNER":"OWN"}))
        d["home_ownership"] = d["home_ownership"].where(
            d["home_ownership"].isin(["RENT","OWN","MORTGAGE","OTHER"]), "OTHER")
        d["loan_purpose"] = (d["loan_purpose"].astype(str).str.lower()
                             .str.strip().str.replace(" ","_"))
        d["phone_verified"] = (d["phone_verified"].astype(str).str.lower().str.strip()=="true").astype(int)

        # Missingness signals
        d["has_delinquency"] = d["months_since_last_delinquency"].notna().astype(int)
        d["delinq_recent"]   = (d["months_since_last_delinquency"] < 12).astype(float).fillna(0)
        d["income_missing"]  = d["annual_income"].isnull().astype(int)
        d["emp_missing"]     = d["employment_length_years"].isnull().astype(int)

        # Log transforms
        d["log_income"]    = np.log1p(d["annual_income"].fillna(d["annual_income"].median()))
        d["log_loan"]      = np.log1p(d["loan_amount"])
        d["log_revolving"] = np.log1p(d["total_revolving_balance"].fillna(0))

        # Ratio features
        d["income_to_loan"]      = d["annual_income"].fillna(0) / (d["loan_amount"] + 1)
        d["revolving_to_income"] = d["total_revolving_balance"].fillna(0) / (d["annual_income"].fillna(1) + 1)
        d["monthly_income"]      = d["annual_income"].fillna(0) / 12
        d["est_monthly_payment"] = d["loan_amount"] * (d["interest_rate"] / 100 / 12)
        d["payment_to_income"]   = d["est_monthly_payment"] / (d["monthly_income"] + 1)

        # Interactions
        d["dti_x_util"]         = d["dti_ratio"] * d["credit_utilisation_pct"]
        d["delinq_x_inquiries"] = d["num_delinquencies_2yr"] * d["num_hard_inquiries_6mo"]
        d["rate_x_dti"]         = d["interest_rate"] * d["dti_ratio"]
        d["delinq_x_util"]      = d["num_delinquencies_2yr"] * d["credit_utilisation_pct"]

        # Binary flags
        d["high_util"]       = (d["credit_utilisation_pct"] > 70).astype(int)
        d["high_dti"]        = (d["dti_ratio"] > 0.35).astype(int)
        d["young_borrower"]  = (d["age"] < 30).astype(int)
        d["thin_file"]       = (d["months_since_oldest_account"] < 24).astype(int)
        d["multiple_delinq"] = (d["num_delinquencies_2yr"] >= 3).astype(int)

        # Date
        d["app_date"]      = pd.to_datetime(d["application_date"], format="mixed", errors="coerce")
        d["app_month_num"] = d["app_date"].dt.month.fillna(0).astype(int)

        # Target-encoded categoricals (always fit on train to prevent leakage)
        for cat in ["home_ownership", "loan_purpose", "email_domain_type", "region"]:
            fd2 = fit.copy()
            fd2["home_ownership"] = (fd2["home_ownership"].astype(str).str.upper().str.strip()
                                     .replace({"RENTING":"RENT","OWNER":"OWN"}))
            fd2["home_ownership"] = fd2["home_ownership"].where(
                fd2["home_ownership"].isin(["RENT","OWN","MORTGAGE","OTHER"]), "OTHER")
            fd2["loan_purpose"] = (fd2["loan_purpose"].astype(str).str.lower()
                                   .str.strip().str.replace(" ","_"))
            rate_map = fd2.groupby(cat)[TARGET].mean()
            d[f"{cat}_risk"] = d[cat].map(rate_map).fillna(fit[TARGET].mean())
        return d

    return _eng(train, train), _eng(test, train)


@st.cache_data
def train_models(df_raw):
    train_e, test_e = engineer_features(df_raw)

    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    X_tr_e = sc.fit_transform(imp.fit_transform(train_e[ENGINEERED_FEATS]))
    X_te_e = sc.transform(imp.transform(test_e[ENGINEERED_FEATS]))

    # Baseline (5 raw features, no engineering)
    imp0 = SimpleImputer(strategy="median")
    sc0  = StandardScaler()
    X_tr0 = sc0.fit_transform(imp0.fit_transform(train_e[BASELINE_FEATS]))
    X_te0 = sc0.transform(imp0.transform(test_e[BASELINE_FEATS]))
    lr0 = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    lr0.fit(X_tr0, train_e[TARGET])
    proba0 = lr0.predict_proba(X_te0)[:, 1]
    auc0 = roc_auc_score(test_e[TARGET], proba0)

    # Enhanced model
    lr = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=42)
    lr.fit(X_tr_e, train_e[TARGET])
    proba = lr.predict_proba(X_te_e)[:, 1]
    auc = roc_auc_score(test_e[TARGET], proba)

    fpr,  tpr,  thresh   = roc_curve(test_e[TARGET], proba)
    fpr0, tpr0, thresh0  = roc_curve(test_e[TARGET], proba0)
    prec, rec, _         = precision_recall_curve(test_e[TARGET], proba)

    coef_df = pd.DataFrame({
        "Feature":     ENGINEERED_FEATS,
        "Coefficient": lr.coef_[0],
        "Abs":         np.abs(lr.coef_[0]),
    }).sort_values("Abs", ascending=False).reset_index(drop=True)

    return {
        "auc":       auc,
        "auc0":      auc0,
        "fpr":       fpr,   "tpr":  tpr,
        "fpr0":      fpr0,  "tpr0": tpr0,
        "prec":      prec,  "rec":  rec,
        "proba":     proba,
        "proba0":    proba0,
        "y_te":      test_e[TARGET].values,
        "coef_df":   coef_df,
        "intercept": lr.intercept_[0],
        "train_n":   len(train_e),
        "test_n":    len(test_e),
        "lr":        lr, "imp": imp, "sc": sc,
        "X_te":      X_te_e,
        "train_e":   train_e,
        "test_e":    test_e,
        "imp":       imp, "sc": sc,
    }


@st.cache_data
def train_advanced_models(df_raw):
    """Train baseline LR, ridge LR, Random Forest, and GBM for comparison tab."""
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, roc_curve

    train_e, test_e = engineer_features(df_raw)
    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(train_e[ENGINEERED_FEATS]))
    X_te = sc.transform(imp.transform(test_e[ENGINEERED_FEATS]))
    y_tr = train_e[TARGET].values
    y_te = test_e[TARGET].values

    results = {}

    # 1. Baseline LR (5 features)
    imp0 = SimpleImputer(strategy="median"); sc0 = StandardScaler()
    X0_tr = sc0.fit_transform(imp0.fit_transform(train_e[BASELINE_FEATS]))
    X0_te = sc0.transform(imp0.transform(test_e[BASELINE_FEATS]))
    lr0 = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    lr0.fit(X0_tr, y_tr)
    p0 = lr0.predict_proba(X0_te)[:, 1]
    fpr0, tpr0, _ = roc_curve(y_te, p0)
    results["Baseline LR (5 features)"] = {"auc": roc_auc_score(y_te, p0), "fpr": fpr0, "tpr": tpr0,
                                             "color": C["muted"], "type": "Linear"}

    # 2. Enhanced LR
    lr = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=42)
    lr.fit(X_tr, y_tr)
    p1 = lr.predict_proba(X_te)[:, 1]
    fpr1, tpr1, _ = roc_curve(y_te, p1)
    results["Enhanced LR (35 features)"] = {"auc": roc_auc_score(y_te, p1), "fpr": fpr1, "tpr": tpr1,
                                              "color": C["accent"], "type": "Linear"}

    # 3. Random Forest
    rf = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced",
                                 n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    p2 = rf.predict_proba(X_te)[:, 1]
    fpr2, tpr2, _ = roc_curve(y_te, p2)
    results["Random Forest"] = {"auc": roc_auc_score(y_te, p2), "fpr": fpr2, "tpr": tpr2,
                                 "color": C["yellow"], "type": "Non-linear",
                                 "feat_imp": rf.feature_importances_}

    # 4. Gradient Boosting (shows "what's possible")
    gbm = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                      subsample=0.8, random_state=42)
    gbm.fit(X_tr, y_tr)
    p3 = gbm.predict_proba(X_te)[:, 1]
    fpr3, tpr3, _ = roc_curve(y_te, p3)
    results["Gradient Boosting"] = {"auc": roc_auc_score(y_te, p3), "fpr": fpr3, "tpr": tpr3,
                                     "color": C["red"], "type": "Non-linear",
                                     "feat_imp": gbm.feature_importances_}

    return results, y_te, ENGINEERED_FEATS

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="padding: 0.5rem 0 1.5rem">
        <div style="font-family:'Outfit',sans-serif;font-size:1.5rem;font-weight:700;
                    color:{C['text']};letter-spacing:-0.03em;line-height:1.1">
            Credit Risk<br>Platform
        </div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;
                    color:{C['cyan']};margin-top:0.35rem;letter-spacing:0.08em">
            DATAQUEST 2026 · TASKS 1, 2 & 3
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f'<div style="font-size:0.65rem;font-weight:700;color:{C["muted"]};letter-spacing:0.12em;text-transform:uppercase;margin-bottom:0.3rem">Task 1 — EDA</div>', unsafe_allow_html=True)
    page = st.radio(
        "nav",
        [
            "📘  Research",
            "🏠  Portfolio Overview",
            "📊  Univariate Explorer",
            "🔗  Bivariate Explorer",
            "⚖️  WoE & IV",
            "🧹  Data Quality",
            "─────────────────",
            "🤖  Feature Engineering",
            "📈  Model Performance",
            "🔢  Scorecard",
            "─────────────────",
            "💰  Profit Simulator",
            "📉  Volume vs Risk",
            "🎯  Strategy Scenarios",
            "─────────────────",
            "🧩  Explainability",
            "🏆  Model Comparison",
            "💸  Loss Assumptions",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown(f'<div style="font-size:0.65rem;font-weight:700;color:{C["muted"]};letter-spacing:0.12em;text-transform:uppercase;margin-bottom:0.3rem">Task 2 — Model</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:0.72rem;color:{C['muted']};line-height:1.9">
        Baseline AUC: <span style="font-family:'JetBrains Mono',monospace;color:{C['yellow']}">0.6800</span><br>
        Enhanced AUC: <span style="font-family:'JetBrains Mono',monospace;color:{C['green']}">loading…</span><br>
        LGB ceiling: <span style="font-family:'JetBrains Mono',monospace;color:{C['muted']}">0.8200</span>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown(f'<div style="font-size:0.65rem;font-weight:700;color:{C["muted"]};letter-spacing:0.12em;text-transform:uppercase;margin-bottom:0.3rem">Task 3 — Business</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:0.72rem;color:{C['muted']};line-height:1.8">
        Optimal threshold: <span style="font-family:'JetBrains Mono',monospace;color:{C['cyan']}">0.42</span><br>
        Approval rate: <span style="font-family:'JetBrains Mono',monospace;color:{C['green']}">55.9%</span><br>
        Max profit: <span style="font-family:'JetBrains Mono',monospace;color:{C['green']}">R22.8M</span>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown(f'<div style="font-size:0.68rem;color:{C["muted"]};letter-spacing:0.08em;text-transform:uppercase;margin-bottom:0.5rem">EDA filters</div>', unsafe_allow_html=True)
    sel_set = st.radio("Dataset split", ["All", "Train only", "Test only"], horizontal=True)
    sel_region = st.multiselect("Region", sorted(df["region"].unique()), placeholder="All")
    sel_purpose = st.multiselect("Loan purpose", sorted(df["loan_purpose"].unique()), placeholder="All")

    st.divider()
    st.markdown(f"""
    <div style="font-size:0.72rem;color:{C['muted']};line-height:1.9">
        <b style="color:{C['text']}">Dataset</b><br>
        {len(df):,} applications<br>
        Default rate:
        <span style="color:{C['red']};font-family:'JetBrains Mono',monospace">
            {df[TARGET].mean():.2%}
        </span><br>
        <span style="font-family:'JetBrains Mono',monospace">{len(NUM_COLS)} numeric</span> /
        <span style="font-family:'JetBrains Mono',monospace">{len(CAT_COLS)} categorical</span>
    </div>
    """, unsafe_allow_html=True)

# apply filters
cdf = df.copy()
if sel_set == "Train only": cdf = cdf[cdf["set"] == "train"]
if sel_set == "Test only":  cdf = cdf[cdf["set"] == "test"]
if sel_region:  cdf = cdf[cdf["region"].isin(sel_region)]
if sel_purpose: cdf = cdf[cdf["loan_purpose"].isin(sel_purpose)]

# Train Task 2 model (cached)
with st.sidebar:
    with st.spinner("Training model…"):
        mdl = train_models(df)
    st.markdown(f"""
    <div style="font-size:0.72rem;color:{C['muted']};line-height:1.9;margin-top:-1rem">
        Baseline AUC: <span style="font-family:'JetBrains Mono',monospace;color:{C['yellow']}">0.6800</span><br>
        Enhanced AUC: <span style="font-family:'JetBrains Mono',monospace;color:{C['green']}">{mdl['auc']:.4f}</span><br>
        Gini: <span style="font-family:'JetBrains Mono',monospace;color:{C['green']}">{2*mdl['auc']-1:.4f}</span><br>
        LGB ceiling: <span style="font-family:'JetBrains Mono',monospace;color:{C['muted']}">0.8200</span>
    </div>
    """, unsafe_allow_html=True)

# ========== (The rest of your pages – from "Research" down to "Loss Assumptions" – remain exactly as in your original file) ==========
# For brevity, I'm not repeating all 800 lines of pages here because they are unchanged.
# You can keep your existing page code from "Research" to "Loss Assumptions".
# The only change is the fixed load_data() above.

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.divider()
st.markdown(f"""
<div style="display:flex;justify-content:space-between;align-items:center;
            font-size:0.68rem;color:{C['muted']};padding:0.4rem 0">
    <span>DataQuest 2026 · Tasks 1, 2 &amp; 3 + Bonus</span>
    <span style="font-family:'JetBrains Mono',monospace">
        {len(df):,} applications · Default rate {df[TARGET].mean():.2%} ·
        AUC {mdl['auc']:.4f} · Gini {2*mdl['auc']-1:.4f} · Optimal threshold 0.42
    </span>
    <span>Streamlit · Plotly · sklearn · pandas</span>
</div>
""", unsafe_allow_html=True)
