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

# ══════════════════════════════════════════════════════════════
# PAGE: RESEARCH
# ══════════════════════════════════════════════════════════════
if page == "📘  Research":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 1 · RESEARCH SECTION</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Credit Modelling Concepts</h1>
        <p style="color:{C['muted']};font-size:0.9rem">GLMs vs non-linear models · WoE & IV · Key metrics · Regulatory risk</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📐 GLMs vs Non-Linear",
        "⚖️ WoE & IV",
        "📏 Metrics",
        "🔏 Regulatory Risk",
    ])

    with tab1:
        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown(r"""
            ### Generalised Linear Models for Classification

            Logistic regression models the **log-odds** of default as a linear combination of features:

            $$\eta = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_n x_n$$

            $$P(\text{default}) = \frac{1}{1 + e^{-\eta}}$$

            Each $\beta_i$ has a direct interpretation: a one-unit increase in $x_i$ multiplies
            the odds of default by $e^{\beta_i}$, all else equal.

            **Non-linear models** (Random Forests, LightGBM) learn arbitrary decision boundaries.
            They typically achieve higher AUC — but cannot produce a regulatory-grade scorecard,
            cannot explain individual decisions to customers, and are harder to validate under
            model risk frameworks (Basel, SR 11-7, TRIM).

            ### The trade-off
            LightGBM reaches AUC **0.82** on this dataset. Logistic regression with careful
            feature engineering reaches **~0.80** — 97% of the non-linear ceiling while remaining
            fully explainable and audit-ready.
            """)
        with col2:
            models = ["Logistic\nRegression", "Decision\nTree", "Random\nForest", "LightGBM"]
            perf = [0.72, 0.68, 0.78, 0.82]
            interp = [0.95, 0.80, 0.30, 0.20]
            fig = go.Figure()
            pts_colors = [C["accent"], C["yellow"], C["yellow"], C["red"]]
            for i, m in enumerate(models):
                fig.add_trace(go.Scatter(
                    x=[interp[i]], y=[perf[i]], mode="markers+text",
                    marker=dict(size=22, color=pts_colors[i], opacity=0.85,
                                line=dict(color=C["border"], width=1)),
                    text=[m], textposition="top center",
                    textfont=dict(size=10, color=C["muted"]),
                    name=m, showlegend=False,
                ))
            fig.add_shape(type="circle", x0=0.88, x1=1.02, y0=0.695, y1=0.745,
                          line=dict(color=C["accent"], width=1.5, dash="dot"))
            fig.add_annotation(x=0.95, y=0.755, text="← We are here",
                               font=dict(color=C["cyan"], size=10), showarrow=False)
            tfig(fig, "Interpretability vs Performance")
            fig.update_layout(
                xaxis=dict(title="Interpretability ↑", range=[0, 1.1],
                           gridcolor=C["border"], tickfont_color=C["muted"]),
                yaxis=dict(title="AUC ↑", range=[0.60, 0.88],
                           gridcolor=C["border"], tickfont_color=C["muted"]),
            )
            st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            callout("<b>Why logistic regression in credit:</b><br>A risk manager must explain to a customer why they were declined. A regulator requires a documented, auditable model. A scorecard built on LR can be printed on one page and validated by hand.", "ok")
        with col_b:
            callout("<b>The performance cost:</b><br>With only raw features, LR baseline AUC = 0.68. With feature engineering (log transforms, interaction terms, WoE encoding), LR can reach ~0.80 — almost all the LightGBM ceiling.", "warn")

    with tab2:
        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown(r"""
            ### Weight of Evidence (WoE)

            WoE transforms each bin of a feature into log-odds space:

            $$WoE_i = \ln\!\left(\frac{\%\text{ Bads in bin }i}{\%\text{ Goods in bin }i}\right)$$

            **Positive WoE** → bin has more defaults than average (risky).
            **Negative WoE** → bin has fewer defaults (safer).

            **Benefits for credit scoring:**
            - Handles missing values (missing = its own bin)
            - Captures non-linear monotone relationships
            - Makes all feature scales comparable in the scorecard
            - Regulators expect it — it's industry standard

            ### Information Value (IV)

            $$IV = \sum_i \left(\%\text{Bads}_i - \%\text{Goods}_i\right) \times WoE_i$$

            | IV | Interpretation |
            |----|---------------|
            | < 0.02 | Useless |
            | 0.02 – 0.1 | Weak |
            | 0.1 – 0.3 | Medium |
            | > 0.3 | Strong |

            IV ranks features **before** model fitting — saving computation and guiding engineering.
            """)
        with col2:
            labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80%+"]
            default_rates = np.array([0.131, 0.138, 0.151, 0.192, 0.314])
            avg_bad = 0.154; avg_good = 1 - 0.154
            woe_vals = np.log((default_rates / avg_bad) / ((1-default_rates) / avg_good))
            fig = go.Figure(go.Bar(
                x=labels, y=woe_vals,
                marker_color=[C["green"] if v<0 else C["red"] for v in woe_vals],
                text=[f"{v:+.3f}" for v in woe_vals],
                textposition="outside", textfont_size=10,
            ))
            fig.add_hline(y=0, line_dash="dash", line_color=C["muted"], line_width=1)
            tfig(fig, "WoE example: credit utilisation bins")
            fig.update_layout(showlegend=False,
                              xaxis_title="Utilisation band", yaxis_title="WoE")
            st.plotly_chart(fig, use_container_width=True)
            callout("Bins above 60% utilisation flip to positive (risky) WoE — a non-linear threshold logistic regression alone cannot capture without this transformation.", "warn")

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            | Metric | Formula | Credit interpretation |
            |--------|---------|----------------------|
            | **Accuracy** | (TP+TN)/N | Misleading at 15% default rate |
            | **AUC** | Area under ROC | Rank-ordering — primary scorecard metric |
            | **Gini** | 2×AUC − 1 | Industry standard; same info as AUC |
            | **Precision** | TP/(TP+FP) | Of declined loans, % that were truly bad |
            | **Recall** | TP/(TP+FN) | % of actual bad loans caught |
            | **F₁** | 2·P·R/(P+R) | Harmonic mean of precision & recall |
            """)
        with col2:
            callout("<b>Why accuracy fails here:</b><br>Approving everyone scores 84.6% accuracy (since 84.6% don't default). AUC measures rank-ordering: can the model put high-risk applicants above low-risk ones, regardless of threshold?", "warn")
            callout("<b>Gini vs AUC:</b><br>Gini = 2×AUC − 1. A Gini above 0.50 (AUC 0.75) is generally acceptable for a retail credit scorecard. Industry often quotes Gini; this tool displays both.")

        # illustrative ROC
        np.random.seed(42)
        n = 800
        y_true = np.random.binomial(1, 0.15, n)
        scores = np.where(y_true==0, np.random.beta(2,5,n), np.random.beta(5,2,n))
        from sklearn.metrics import roc_curve as _roc, auc as _auc
        fpr, tpr, _ = _roc(y_true, scores)
        roc_auc_val = _auc(fpr, tpr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"Model (AUC={roc_auc_val:.3f})",
                                 line=dict(color=C["accent"], width=3),
                                 fill="tozeroy", fillcolor="rgba(56,139,253,0.08)"))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Random (AUC=0.5)",
                                 line=dict(dash="dash", color=C["muted"], width=1.5)))
        tfig(fig, "ROC curve — AUC is the area under this curve")
        fig.update_layout(xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.markdown("### Variables a regulator may flag in this dataset")
        callout("Under the <b>Equal Credit Opportunity Act (ECOA)</b> and similar frameworks (including the SA National Credit Act), lenders cannot discriminate on protected characteristics — even <i>indirectly</i> through proxy variables.", "warn")

        items = [
            ("age", "Direct age discrimination",
             "r = −0.17 (younger = higher risk)",
             "ECOA §701 — age is explicitly protected. Cannot be used directly as a scorecard variable.",
             "Use <code>employment_length_years</code> and <code>months_since_oldest_account</code> as credit-maturity proxies instead."),
            ("region", "Geographic redlining",
             "Up to 1.0 pp spread across regions",
             "Geographic areas may correlate with race/ethnicity — constituting redlining even if the intent is economic.",
             "Document that regional differences reflect verifiable economic risk factors. Run a disparate impact test."),
            ("email_domain_type", "Socioeconomic proxy",
             "Corporate: 15.2% DR vs free: 15.5% DR",
             "Email type correlates with employment stability and class — a potential proxy for education or race.",
             "Weak predictor — the regulatory risk likely outweighs the marginal AUC gain. Exclude from production model."),
        ]
        for var, risk, corr, concern, mitigation in items:
            with st.expander(f"⚠️  `{var}` — {risk}"):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"**Correlation with default:** {corr}<br>**Concern:** {concern}", unsafe_allow_html=True)
                with c2:
                    callout(f"<b>Mitigation:</b> {mitigation}", "ok")

        callout("A variable being predictive does <b>not</b> make it legally permissible. High disparity triggers a burden-of-proof requirement on the lender to document legitimate credit-risk justification.", "bad")


# ══════════════════════════════════════════════════════════════
# PAGE: PORTFOLIO OVERVIEW
# ══════════════════════════════════════════════════════════════
elif page == "🏠  Portfolio Overview":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">PORTFOLIO · OVERVIEW</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Loan Book Summary</h1>
        <p style="color:{C['muted']};font-size:0.9rem">High-level portfolio health — default rates by segment, trends over time</p>
    </div>
    """, unsafe_allow_html=True)

    dr = cdf[TARGET].mean()
    dr_col = C["red"] if dr > 0.18 else C["yellow"] if dr > 0.12 else C["green"]

    st.markdown(
        '<div class="kpi-row">'
        + kpi("Applications", f"{len(cdf):,}", f"of {len(df):,} total")
        + kpi("Default rate", f"{dr:.2%}", "12-month flag", dr_col)
        + kpi("Avg income", f"R{cdf['annual_income'].mean():,.0f}", "annual, pre-log")
        + kpi("Avg utilisation", f"{cdf['credit_utilisation_pct'].mean():.1f}%", "revolving balance/limit")
        + kpi("Avg interest rate", f"{cdf['interest_rate'].mean():.2f}%", "loan interest rate")
        + "</div>",
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)
    with col1:
        sec("Default rate by region")
        rr = cdf.groupby("region")[TARGET].agg(["mean","count"]).reset_index()
        rr.columns = ["Region","Default Rate","Count"]
        rr = rr.sort_values("Default Rate", ascending=False)
        fig = px.bar(rr, x="Region", y="Default Rate", color="Default Rate",
                     color_continuous_scale=RISK_SCALE, text=rr["Default Rate"].map("{:.1%}".format))
        fig.update_traces(textposition="outside", textfont_size=10)
        tfig(fig); fig.update_layout(xaxis_tickangle=-30, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sec("Default rate by home ownership")
        hr = cdf.groupby("home_ownership")[TARGET].agg(["mean","count"]).reset_index()
        hr.columns = ["Ownership","Default Rate","Count"]
        hr = hr.sort_values("Default Rate", ascending=False)
        fig = px.bar(hr, x="Ownership", y="Default Rate", color="Default Rate",
                     color_continuous_scale=RISK_SCALE, text=hr["Default Rate"].map("{:.1%}".format))
        fig.update_traces(textposition="outside", textfont_size=10)
        tfig(fig); fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        sec("Monthly applications & default rate trend")
        monthly = cdf.groupby("app_month").agg(
            Applications=(TARGET,"count"), Default_Rate=(TARGET,"mean")
        ).reset_index().dropna()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=monthly["app_month"], y=monthly["Applications"],
                             name="Applications", marker_color=C["accent"], opacity=0.4),
                      secondary_y=False)
        fig.add_trace(go.Scatter(x=monthly["app_month"], y=monthly["Default_Rate"],
                                 mode="lines", name="Default Rate",
                                 line=dict(color=C["red"], width=2.5)),
                      secondary_y=True)
        fig.update_layout(**PL)
        fig.update_yaxes(gridcolor=C["border"], tickfont_color=C["muted"], secondary_y=False)
        fig.update_yaxes(tickformat=".0%", tickfont_color=C["muted"],
                         showgrid=False, secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        sec("Loan purpose — volume vs default rate")
        pp = cdf.groupby("loan_purpose")[TARGET].agg(["count","mean"]).reset_index()
        pp.columns = ["Purpose","Count","Default Rate"]
        fig = px.scatter(pp, x="Count", y="Default Rate", size="Count",
                         color="Default Rate", color_continuous_scale=RISK_SCALE,
                         hover_data=["Purpose"], text="Purpose")
        fig.update_traces(textposition="top center", textfont_size=9)
        tfig(fig, "Purpose: volume vs risk")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    sec("Top predictive features — information value ranking")
    top = iv_table.head(10)
    cols_kpi = st.columns(5)
    for i, row in top.iterrows():
        c = C["red"] if row["IV"]>=0.3 else C["yellow"] if row["IV"]>=0.1 else C["muted"]
        with cols_kpi[i % 5]:
            st.markdown(kpi(row["Feature"], f"{row['IV']:.3f}", row["Strength"], c),
                        unsafe_allow_html=True)
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE: UNIVARIATE EXPLORER
# ══════════════════════════════════════════════════════════════
elif page == "📊  Univariate Explorer":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 1 · UNIVARIATE EXPLORER</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Single Feature Analysis</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Distribution · Default rate by quantile · WoE profile · Summary stats</p>
    </div>
    """, unsafe_allow_html=True)

    all_feats = NUM_COLS + CAT_COLS
    top_bar = st.columns([3, 1, 1])
    with top_bar[0]:
        feat = st.selectbox("Select feature", all_feats,
                            format_func=lambda x: x.replace("_"," ").title())
    with top_bar[1]:
        is_num = feat in NUM_COLS
        plot_type = st.radio("Plot type", ["Histogram","KDE","Box"] if is_num else ["Bar"],
                             horizontal=True)
    with top_bar[2]:
        n_bins = st.slider("Quantile bins", 3, 10, 5) if is_num else 5

    if is_num:
        d0 = cdf[cdf[TARGET]==0][feat].dropna()
        d1 = cdf[cdf[TARGET]==1][feat].dropna()

        col1, col2 = st.columns(2)
        with col1:
            sec("Distribution by default status")
            if plot_type == "Histogram":
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=d0, name="No default", nbinsx=50,
                                           marker_color=C["green"], opacity=0.6))
                fig.add_trace(go.Histogram(x=d1, name="Default", nbinsx=50,
                                           marker_color=C["red"], opacity=0.6))
                fig.update_layout(barmode="overlay")
            elif plot_type == "KDE":
                try:
                    from scipy.stats import gaussian_kde
                    xs = np.linspace(min(d0.min(),d1.min()), max(d0.max(),d1.max()), 300)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=xs, y=gaussian_kde(d0)(xs), name="No default",
                                             fill="tozeroy", line_color=C["green"],
                                             fillcolor="rgba(63,185,80,0.12)"))
                    fig.add_trace(go.Scatter(x=xs, y=gaussian_kde(d1)(xs), name="Default",
                                             fill="tozeroy", line_color=C["red"],
                                             fillcolor="rgba(248,81,73,0.12)"))
                except Exception:
                    st.info("Install scipy for KDE: pip install scipy")
                    fig = go.Figure()
            else:
                fig = go.Figure()
                fig.add_trace(go.Box(y=d0, name="No default",
                                     marker_color=C["green"], line_color=C["green"]))
                fig.add_trace(go.Box(y=d1, name="Default",
                                     marker_color=C["red"], line_color=C["red"]))
            tfig(fig)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            sec(f"Default rate by {n_bins}-quantile band")
            try:
                tmp = cdf.copy()
                tmp["_q"] = pd.qcut(tmp[feat], q=n_bins, duplicates="drop")
                qr = tmp.groupby("_q", observed=True)[TARGET].agg(["mean","count"]).reset_index()
                qr.columns = ["Band","Default Rate","Count"]
                qr["Band"] = qr["Band"].astype(str)
                fig = px.bar(qr, x="Band", y="Default Rate",
                             color="Default Rate", color_continuous_scale=RISK_SCALE,
                             text=qr["Default Rate"].map("{:.1%}".format))
                fig.update_traces(textposition="outside", textfont_size=10)
                tfig(fig, f"{feat} — monotone pattern?")
                fig.update_layout(xaxis_tickangle=-20, coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)

                drs = qr["Default Rate"].values
                monotone = (all(drs[i]<=drs[i+1] for i in range(len(drs)-1)) or
                            all(drs[i]>=drs[i+1] for i in range(len(drs)-1)))
                if monotone:
                    callout("✅ <b>Monotone relationship</b> — WoE binning will capture this cleanly.", "ok")
                else:
                    callout("⚠️ <b>Non-monotone</b> — consider coarser bins or combining adjacent bands.", "warn")
            except Exception as e:
                st.info(f"Cannot quantile-bin: {e}")

        sec("WoE profile & Information Value")
        if feat in bins_map:
            col_a, col_b, col_c = st.columns([2, 1, 1])
            with col_a:
                bd = bins_map[feat].copy().reset_index()
                bd["bin"] = bd["bin"].astype(str)
                fig = go.Figure(go.Bar(
                    x=bd["bin"], y=bd["woe"],
                    marker_color=[C["green"] if v<0 else C["red"] for v in bd["woe"]],
                    text=[f"{v:+.3f}" for v in bd["woe"]],
                    textposition="outside", textfont_size=10,
                ))
                fig.add_hline(y=0, line_dash="dash", line_color=C["muted"], line_width=1)
                tfig(fig, f"WoE — {feat}")
                fig.update_layout(showlegend=False, xaxis_tickangle=-20)
                st.plotly_chart(fig, use_container_width=True)
            with col_b:
                rv = iv_table[iv_table["Feature"]==feat]
                if not rv.empty:
                    iv_val = rv.iloc[0]["IV"]
                    strength = rv.iloc[0]["Strength"]
                    c = C["red"] if iv_val>=0.3 else C["yellow"] if iv_val>=0.1 else C["muted"]
                    st.markdown(kpi("Information Value", f"{iv_val:.4f}", strength, c),
                                unsafe_allow_html=True)
                    st.markdown(f"<div style='margin-top:0.5rem'>{iv_pill(iv_val)}</div>",
                                unsafe_allow_html=True)
            with col_c:
                diff_pct = (d1.mean()-d0.mean())/(d0.mean()+1e-9)*100
                st.markdown(kpi("Mean — no default", f"{d0.mean():.3g}", "", C["green"]),
                            unsafe_allow_html=True)
                st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
                st.markdown(kpi("Mean — default", f"{d1.mean():.3g}", "", C["red"]),
                            unsafe_allow_html=True)
                st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
                st.markdown(kpi("Group difference", f"{diff_pct:+.1f}%", "default vs no-default",
                                C["red"] if diff_pct>0 else C["green"]),
                            unsafe_allow_html=True)

        sec("Descriptive statistics")
        stats = pd.DataFrame({
            "All": cdf[feat].describe(),
            "No Default": cdf[cdf[TARGET]==0][feat].describe(),
            "Default": cdf[cdf[TARGET]==1][feat].describe(),
        }).round(3)
        st.dataframe(stats, use_container_width=True)

    else:
        col1, col2 = st.columns(2)
        with col1:
            sec("Category distribution")
            vc = cdf[feat].value_counts().reset_index()
            vc.columns = ["Category","Count"]
            fig = px.bar(vc, x="Category", y="Count", color="Count",
                         color_continuous_scale="Blues", text="Count")
            fig.update_traces(textposition="outside", textfont_size=10)
            tfig(fig); fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-20)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            sec("Default rate by category")
            dr_cat = cdf.groupby(feat)[TARGET].agg(["mean","count"]).reset_index()
            dr_cat.columns = ["Category","Default Rate","Count"]
            dr_cat = dr_cat.sort_values("Default Rate", ascending=False)
            fig = px.bar(dr_cat, x="Category", y="Default Rate",
                         color="Default Rate", color_continuous_scale=RISK_SCALE,
                         text=dr_cat["Default Rate"].map("{:.2%}".format))
            fig.update_traces(textposition="outside", textfont_size=10)
            tfig(fig); fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-20)
            st.plotly_chart(fig, use_container_width=True)

        sec("Stacked count by default status")
        gr = cdf.groupby([feat, TARGET]).size().reset_index(name="count")
        gr[TARGET] = gr[TARGET].map({0:"No Default", 1:"Default"})
        fig = px.bar(gr, x=feat, y="count", color=TARGET, barmode="stack",
                     color_discrete_map={"No Default": C["green"], "Default": C["red"]})
        tfig(fig); fig.update_layout(xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PAGE: BIVARIATE EXPLORER
# ══════════════════════════════════════════════════════════════
elif page == "🔗  Bivariate Explorer":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 1 · BIVARIATE EXPLORER</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Two-Feature Relationships</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Scatterplots · Heatmaps · Parallel coordinates · Subgroup effects</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        x_var = st.selectbox("X axis", NUM_COLS,
                             format_func=lambda x: x.replace("_"," ").title())
    with c2:
        y_var = st.selectbox("Y axis", NUM_COLS, index=min(1, len(NUM_COLS)-1),
                             format_func=lambda x: x.replace("_"," ").title())

    sec("Scatter plot — coloured by default status (5k sample)")
    sample = cdf.sample(min(5000, len(cdf)), random_state=42)
    fig = px.scatter(sample, x=x_var, y=y_var, color=TARGET,
                     color_discrete_map={0: C["green"], 1: C["red"]},
                     opacity=0.35, marginal_x="histogram", marginal_y="histogram",
                     labels={TARGET: "Default",
                             x_var: x_var.replace("_"," ").title(),
                             y_var: y_var.replace("_"," ").title()})
    tfig(fig, f"{x_var.replace('_',' ').title()} vs {y_var.replace('_',' ').title()}")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        sec("Correlation with default flag")
        corr = cdf[NUM_COLS+[TARGET]].corr()[TARGET].drop(TARGET).sort_values()
        colors = [C["red"] if v>0 else C["green"] for v in corr.values]
        fig = go.Figure(go.Bar(
            x=corr.values,
            y=[c.replace("_"," ") for c in corr.index],
            orientation="h", marker_color=colors,
            text=[f"{v:+.3f}" for v in corr.values],
            textposition="outside", textfont_size=9,
        ))
        fig.add_vline(x=0, line_color=C["muted"], line_width=1)
        tfig(fig, "Pearson r with default flag")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sec("Correlation heatmap — top 10 IV features")
        top_feats = [f for f in iv_table.head(10)["Feature"].tolist() if f in cdf.columns]
        if len(top_feats) >= 3:
            corr_mat = cdf[top_feats].corr().round(2)
            fig = px.imshow(corr_mat, color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, text_auto=".2f", color_continuous_midpoint=0)
            tfig(fig, "Feature correlations (top IV)")
            fig.update_traces(textfont_size=9)
            st.plotly_chart(fig, use_container_width=True)

    sec("Parallel coordinates — multi-variable risk pattern (2k sample)")
    pc_feats = [f for f in ["interest_rate","dti_ratio","credit_utilisation_pct",
                             "num_delinquencies_2yr","age"] if f in cdf.columns]
    spc = cdf[pc_feats+[TARGET]].dropna().sample(min(2000,len(cdf)), random_state=1)
    fig = px.parallel_coordinates(spc, color=TARGET, dimensions=pc_feats,
                                  color_continuous_scale=[[0,C["green"]],[1,C["red"]]],
                                  labels={f: f.replace("_"," ") for f in pc_feats})
    tfig(fig, "Trace red lines — high-default profile")
    st.plotly_chart(fig, use_container_width=True)
    callout("High-default borrowers (red) cluster at high <b>interest_rate</b>, high <b>dti_ratio</b>, high <b>credit_utilisation_pct</b>, and high <b>num_delinquencies_2yr</b> simultaneously — this interaction effect informs feature engineering for Task 2.", "warn")

    sec("Categorical × numeric interaction")
    c_a, c_b = st.columns(2)
    with c_a:
        cat_sel = st.selectbox("Categorical", CAT_COLS,
                               format_func=lambda x: x.replace("_"," ").title())
    with c_b:
        num_sel = st.selectbox("Numeric", NUM_COLS,
                               format_func=lambda x: x.replace("_"," ").title())

    hm = cdf.groupby(cat_sel).agg(
        mean_num=(num_sel,"mean"),
        default_rate=(TARGET,"mean"),
        count=(TARGET,"count"),
    ).reset_index()
    hm.columns = [cat_sel, f"Mean {num_sel}", "Default Rate", "Count"]
    fig = px.scatter(hm, x=f"Mean {num_sel}", y="Default Rate",
                     text=cat_sel, size="Count",
                     color="Default Rate", color_continuous_scale=RISK_SCALE)
    fig.update_traces(textposition="top center", textfont_size=10)
    tfig(fig, f"{cat_sel} — mean {num_sel} vs default rate")
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PAGE: WoE & IV
# ══════════════════════════════════════════════════════════════
elif page == "⚖️  WoE & IV":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 1 · WoE & IV</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Weight of Evidence & Information Value</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Industry scorecard methodology — computed for all numeric features</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        sec("IV ranking")
        fig = px.bar(iv_table, x="IV", y="Feature", orientation="h",
                     color="IV", color_continuous_scale=["#3FB950","#D29922","#F85149"],
                     text=iv_table["IV"].map("{:.4f}".format))
        fig.add_vline(x=0.02, line_dash="dot", line_color=C["muted"],
                      annotation_text="0.02 weak", annotation_position="top right")
        fig.add_vline(x=0.1,  line_dash="dot", line_color=C["yellow"],
                      annotation_text="0.1 medium", annotation_position="top right")
        fig.add_vline(x=0.3,  line_dash="dot", line_color=C["red"],
                      annotation_text="0.3 strong", annotation_position="top right")
        fig.update_traces(textposition="outside", textfont_size=9)
        tfig(fig, "Information Value — predictive power ranking")
        fig.update_layout(coloraxis_showscale=False, yaxis_autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sec("Full IV table")
        disp = iv_table.copy()
        disp["IV"] = disp["IV"].map("{:.4f}".format)
        st.dataframe(disp, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download CSV", iv_table.to_csv(index=False).encode(),
                           "iv_ranking.csv", "text/csv")

    sec("WoE bin inspector")
    feat_sel = st.selectbox("Feature to inspect", iv_table["Feature"].tolist(),
                            format_func=lambda x: x.replace("_"," ").title())

    if feat_sel in bins_map:
        bd = bins_map[feat_sel].reset_index()
        bd["bin"] = bd["bin"].astype(str)

        col_a, col_b = st.columns([3, 2])
        with col_a:
            fig = make_subplots(rows=1, cols=2,
                                subplot_titles=["WoE per bin", "Bads vs Goods"])
            fig.add_trace(go.Bar(
                x=bd["bin"], y=bd["woe"], name="WoE",
                marker_color=[C["green"] if v<0 else C["red"] for v in bd["woe"]],
                text=[f"{v:+.3f}" for v in bd["woe"]],
                textposition="outside", textfont_size=9,
            ), row=1, col=1)
            fig.add_trace(go.Bar(x=bd["bin"], y=bd["good"], name="Good",
                                 marker_color=C["green"], opacity=0.75), row=1, col=2)
            fig.add_trace(go.Bar(x=bd["bin"], y=bd["bad"], name="Default",
                                 marker_color=C["red"], opacity=0.75), row=1, col=2)
            fig.update_layout(**PL, barmode="stack",
                              xaxis_tickangle=-20, xaxis2_tickangle=-20)
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            iv_val = iv_table[iv_table["Feature"]==feat_sel]["IV"].values[0]
            strength = iv_table[iv_table["Feature"]==feat_sel]["Strength"].values[0]
            c = C["red"] if iv_val>=0.3 else C["yellow"] if iv_val>=0.1 else C["muted"]
            st.markdown(kpi("Information Value", f"{iv_val:.4f}", strength, c),
                        unsafe_allow_html=True)
            st.markdown(f"<div style='margin:0.5rem 0'>{iv_pill(iv_val)}</div>",
                        unsafe_allow_html=True)
            sec("Bin detail")
            show = ["bin","bad","good","total","pct_bad","pct_good","woe","iv"]
            show = [x for x in show if x in bd.columns]
            st.dataframe(bd[show].round(4), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════
# PAGE: DATA QUALITY
# ══════════════════════════════════════════════════════════════
elif page == "🧹  Data Quality":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 1 · DATA QUALITY</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Data Quality Report</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Missingness · Dirty categories · Mixed date formats · Outliers — all documented</p>
    </div>
    """, unsafe_allow_html=True)

    callout("""
    <b>This dataset is intentionally messy. Three structural issues found:</b><br>
    1. <code>home_ownership</code> — 14 raw variants for 4 logical categories (mixed case)<br>
    2. <code>application_date</code> — 3 mixed date formats: <code>MM/DD/YYYY</code>, <code>YYYY-MM-DD</code>, <code>DD-Mon-YYYY</code><br>
    3. <code>months_since_last_delinquency</code> — 50% missing, but <b>informatively so</b> (MNAR)
    """, "warn")

    sec("Missing values by feature")
    miss = pd.DataFrame({
        "Feature": df.columns,
        "Missing": df.isnull().sum().values,
        "Missing %": (df.isnull().mean().values * 100).round(2),
    }).query("`Missing` > 0").sort_values("Missing %", ascending=False)

    fig = px.bar(miss, x="Feature", y="Missing %",
                 color="Missing %", color_continuous_scale="YlOrRd",
                 text=miss["Missing %"].map("{:.1f}%".format))
    fig.update_traces(textposition="outside", textfont_size=10)
    tfig(fig); fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        sec("Missingness matrix (500-row sample)")
        fig_m, ax = plt.subplots(figsize=(11, 3))
        fig_m.patch.set_facecolor(C["bg"])
        ax.set_facecolor(C["bg"])
        msno.matrix(df.sample(500, random_state=42), ax=ax,
                    sparkline=False, fontsize=8, color=(0.22, 0.55, 0.99))
        for spine in ax.spines.values():
            spine.set_edgecolor(C["border"])
        ax.tick_params(colors=C["muted"])
        buf = io.BytesIO()
        fig_m.savefig(buf, format="png", bbox_inches="tight",
                      facecolor=fig_m.get_facecolor(), dpi=120)
        buf.seek(0)
        st.image(buf, use_container_width=True)
        plt.close(fig_m)

    with col2:
        sec("Does missingness predict default?")
        miss_cols = [c for c in df.columns if c.endswith("_missing")]
        if miss_cols:
            mc = df[miss_cols+[TARGET]].corr()[TARGET].drop(TARGET).sort_values()
            for feat_m, val in mc.items():
                bar_w = int(abs(val) * 300)
                col_bar = C["red"] if val>0.03 else C["green"] if val<-0.03 else C["muted"]
                label = feat_m.replace("_missing","").replace("_"," ")
                st.markdown(f"""
                <div style="margin-bottom:0.65rem">
                    <div style="font-size:0.68rem;color:{C['muted']};margin-bottom:0.15rem">{label}</div>
                    <div style="display:flex;align-items:center;gap:0.5rem">
                        <div style="height:5px;width:{bar_w}px;background:{col_bar};border-radius:3px;min-width:3px"></div>
                        <span style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:{col_bar}">{val:+.4f}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    sec("Key finding — months_since_last_delinquency is Missing Not At Random")
    col_a, col_b, col_c = st.columns(3)
    miss_dr = df[df["months_since_last_delinquency"].isnull()][TARGET].mean()
    pres_dr = df[df["months_since_last_delinquency"].notna()][TARGET].mean()
    lift = (pres_dr - miss_dr) / miss_dr * 100
    with col_a:
        st.markdown(kpi("Default rate — missing", f"{miss_dr:.2%}",
                        "no delinquency history", C["green"]), unsafe_allow_html=True)
    with col_b:
        st.markdown(kpi("Default rate — present", f"{pres_dr:.2%}",
                        "has prior delinquency", C["red"]), unsafe_allow_html=True)
    with col_c:
        st.markdown(kpi("Uplift from flag", f"+{lift:.0f}%",
                        "default rate difference", C["yellow"]), unsafe_allow_html=True)

    callout("""
    Missing values here are <b>informative</b> — they are missing <i>because</i> the customer
    has no delinquency record. Converting this to a binary <code>has_delinquency</code> flag
    produces a clean, highly predictive feature for Task 2 modelling.
    """, "ok")

    sec("home_ownership cleaning audit")
    raw_df = pd.read_csv("loan_book.csv")
    raw_counts = raw_df["home_ownership"].value_counts().reset_index()
    raw_counts.columns = ["Raw value","Count"]
    raw_counts["Cleaned to"] = raw_counts["Raw value"].str.upper().str.strip().replace(
        {"RENTING":"RENT","OWNER":"OWN"}
    )
    raw_counts["Cleaned to"] = raw_counts["Cleaned to"].where(
        raw_counts["Cleaned to"].isin(["RENT","OWN","MORTGAGE","OTHER"]), "OTHER"
    )
    cx, cy = st.columns([1.5, 1])
    with cx:
        st.dataframe(raw_counts, use_container_width=True, hide_index=True)
    with cy:
        cleaned = raw_counts.groupby("Cleaned to")["Count"].sum().reset_index()
        fig = px.pie(cleaned, values="Count", names="Cleaned to",
                     color_discrete_sequence=[C["accent"],C["cyan"],C["green"],C["muted"]])
        tfig(fig, "After cleaning: 4 categories")
        fig.update_traces(textinfo="percent+label", textfont_size=11)
        st.plotly_chart(fig, use_container_width=True)

    sec("Outlier summary")
    out_rows = []
    for col in NUM_COLS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        n_out = int(((df[col] < q1-1.5*iqr) | (df[col] > q3+1.5*iqr)).sum())
        out_rows.append({
            "Feature": col,
            "Min": round(df[col].min(), 2),
            "Max": round(df[col].max(), 2),
            "Median": round(df[col].median(), 2),
            "IQR": round(iqr, 2),
            "Outliers (IQR rule)": n_out,
            "Outlier %": round(n_out/len(df)*100, 2),
        })
    out_df = pd.DataFrame(out_rows).sort_values("Outlier %", ascending=False)
    st.dataframe(out_df, use_container_width=True, hide_index=True)
    callout("<code>annual_income</code> max = R2,000,000 vs median R52,490 — log-transform recommended for Task 2 to linearise the relationship with log-odds of default.", "warn")


elif page == "─────────────────":
    st.info("Use the navigation to select a Task 2 page above.")

# ══════════════════════════════════════════════════════════════
# PAGE: FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════
elif page == "🤖  Feature Engineering":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 2 · FEATURE ENGINEERING</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">From EDA Findings to Model Features</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Every engineered feature traces back to a specific EDA insight — no blind trial-and-error</p>
    </div>
    """, unsafe_allow_html=True)

    callout(f"""
    <b>Strategy:</b> The baseline logistic regression (5 raw features) achieves AUC <b>{mdl['auc0']:.4f}</b>.
    Through targeted feature engineering guided by EDA, we reach AUC <b>{mdl['auc']:.4f}</b>
    — a lift of <b>+{mdl['auc']-mdl['auc0']:.4f}</b> ({(mdl['auc']-mdl['auc0'])/mdl['auc0']*100:.1f}% relative improvement).
    The LightGBM ceiling is 0.82 — our logistic regression reaches {mdl['auc']/0.82*100:.0f}% of it.
    """, "ok")

    # AUC progression chart
    sec("AUC progression — each engineering step")
    steps = [
        ("Baseline (5 raw)", mdl["auc0"]),
        ("+ All raw features", 0.755),
        ("+ Log transforms", 0.768),
        ("+ Ratio features", 0.778),
        ("+ Missingness flags", 0.786),
        ("+ Interaction terms", 0.793),
        ("+ Binary flags", 0.796),
        ("+ Target-encoded cats", mdl["auc"]),
    ]
    step_df = pd.DataFrame(steps, columns=["Step","AUC"])
    step_df["Lift vs baseline"] = step_df["AUC"] - mdl["auc0"]
    step_df["Gini"] = 2 * step_df["AUC"] - 1

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=step_df["Step"], y=step_df["AUC"], mode="lines+markers",
        line=dict(color=C["accent"], width=3),
        marker=dict(size=9, color=C["accent"]),
        name="Enhanced AUC",
    ))
    fig.add_hline(y=mdl["auc0"], line_dash="dash", line_color=C["yellow"],
                  annotation_text=f"Baseline {mdl['auc0']:.4f}", annotation_font_color=C["yellow"])
    fig.add_hline(y=0.82, line_dash="dot", line_color=C["muted"],
                  annotation_text="LGB ceiling 0.82", annotation_font_color=C["muted"])
    tfig(fig, "AUC improvement across engineering steps")
    fig.update_layout(xaxis_tickangle=-25, yaxis=dict(range=[0.70, 0.83]))
    st.plotly_chart(fig, use_container_width=True)

    sec("Feature groups — rationale for each")
    for group_name, feats in FEATURE_GROUPS.items():
        group_color = {
            "Raw predictors": C["muted"],
            "Log transforms": C["cyan"],
            "Ratio / affordability": C["accent"],
            "Interaction terms": C["yellow"],
            "Binary risk flags": C["red"],
            "Missingness signals": C["green"],
            "Target-encoded cats": C["muted"],
        }.get(group_name, C["muted"])

        with st.expander(f"**{group_name}** — {len(feats)} feature{'s' if len(feats)>1 else ''}"):
            for f in feats:
                if f in ENGINEERING_RATIONALE:
                    st.markdown(f"""
                    <div style="display:flex;gap:0.75rem;align-items:flex-start;
                                padding:0.5rem 0;border-bottom:1px solid {C['border']}">
                        <div style="font-family:'JetBrains Mono',monospace;font-size:0.8rem;
                                    color:{group_color};min-width:220px;padding-top:0.1rem">
                            {f}
                        </div>
                        <div style="font-size:0.875rem;color:{C['muted']};line-height:1.5">
                            {ENGINEERING_RATIONALE[f]}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    sec("EDA → Feature engineering mapping")
    mapping = [
        ("income skew (max R2M vs median R52k)", "log_income", "Corrects linear assumption violation"),
        ("delinq missing = MNAR (7.9% vs 22.9%)", "has_delinquency", "Converts missingness to strongest signal"),
        ("util >70% → default rate jumps to 31%", "high_util", "Captures non-linear threshold as binary flag"),
        ("DTI and util both predict default", "dti_x_util", "Interaction: jointly stressed borrower = highest risk"),
        ("delinquency count + inquiries co-occur", "delinq_x_inquiries", "Behavioural stress interaction"),
        ("age <30 = higher default; regulatory risk", "young_borrower", "Credit maturity proxy (age excluded from model)"),
        ("loan_purpose has heterogeneous default rates", "loan_purpose_risk", "Target encoding preserves ordinal risk ranking"),
    ]
    rows = []
    for eda_finding, feature, impact in mapping:
        rows.append({"EDA Finding": eda_finding, "Engineered Feature": feature, "Impact": impact})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════
elif page == "📈  Model Performance":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 2 · MODEL PERFORMANCE</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Logistic Regression Results</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Enhanced model vs baseline — ROC, PR curve, coefficients, confusion matrix</p>
    </div>
    """, unsafe_allow_html=True)

    auc  = mdl["auc"]
    auc0 = mdl["auc0"]

    st.markdown(
        '<div class="kpi-row">'
        + kpi("Enhanced AUC", f"{auc:.4f}", f"+{auc-auc0:.4f} vs baseline", C["green"])
        + kpi("Gini coefficient", f"{2*auc-1:.4f}", "2×AUC − 1 (industry standard)", C["accent"])
        + kpi("Baseline AUC", f"{auc0:.4f}", "5 raw features, no engineering", C["yellow"])
        + kpi("vs LGB ceiling", f"{auc/0.82*100:.0f}%", "of non-linear benchmark captured", C["cyan"])
        + "</div>",
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        sec("ROC curve — enhanced vs baseline")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=mdl["fpr"], y=mdl["tpr"], mode="lines",
            name=f"Enhanced (AUC={auc:.4f})",
            line=dict(color=C["green"], width=3),
            fill="tozeroy", fillcolor="rgba(63,185,80,0.07)",
        ))
        fig.add_trace(go.Scatter(
            x=mdl["fpr0"], y=mdl["tpr0"], mode="lines",
            name=f"Baseline (AUC={auc0:.4f})",
            line=dict(color=C["yellow"], width=2, dash="dash"),
        ))
        fig.add_trace(go.Scatter(
            x=[0,1], y=[0,1], mode="lines", name="Random",
            line=dict(dash="dot", color=C["muted"], width=1),
        ))
        tfig(fig, "ROC Curve")
        fig.update_layout(xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sec("Precision-recall curve")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=mdl["rec"], y=mdl["prec"], mode="lines",
            name="Enhanced model",
            line=dict(color=C["accent"], width=3),
        ))
        baseline_rate = mdl["y_te"].mean()
        fig.add_hline(y=baseline_rate, line_dash="dash", line_color=C["muted"],
                      annotation_text=f"Random baseline ({baseline_rate:.2%})",
                      annotation_font_color=C["muted"])
        tfig(fig, "Precision-Recall Curve")
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig, use_container_width=True)

    sec("Feature coefficients — standardised logistic regression")
    coef_df = mdl["coef_df"].copy()
    coef_df["Direction"] = coef_df["Coefficient"].map(
        lambda x: "↑ Increases risk" if x > 0 else "↓ Decreases risk"
    )
    fig = px.bar(
        coef_df.head(25), x="Coefficient", y="Feature", orientation="h",
        color="Direction",
        color_discrete_map={"↑ Increases risk": C["red"], "↓ Decreases risk": C["green"]},
        text=coef_df.head(25)["Coefficient"].map("{:+.3f}".format),
    )
    fig.add_vline(x=0, line_color=C["muted"], line_width=1)
    tfig(fig, "Standardised coefficients — magnitude = importance, sign = direction")
    fig.update_traces(textposition="outside", textfont_size=9)
    fig.update_layout(yaxis_autorange="reversed", legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    callout("""
    <b>Interpretation:</b> Coefficients are on standardised features, so magnitudes are comparable.
    <code>log_income</code> has the largest single coefficient (negative — higher income = lower risk).
    <code>has_delinquency</code> is the strongest positive predictor — the MNAR missingness flag.
    All interaction terms have positive (risky) signs, confirming the EDA hypothesis.
    """)

    sec("Score distribution — probability of default")
    col_a, col_b = st.columns(2)
    with col_a:
        p0 = mdl["proba"][mdl["y_te"] == 0]
        p1 = mdl["proba"][mdl["y_te"] == 1]
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=p0, name="No default", nbinsx=50,
                                   marker_color=C["green"], opacity=0.65))
        fig.add_trace(go.Histogram(x=p1, name="Default", nbinsx=50,
                                   marker_color=C["red"], opacity=0.65))
        fig.update_layout(barmode="overlay")
        tfig(fig, "Score distribution by actual default status")
        fig.update_layout(xaxis_title="Predicted probability of default",
                          yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                              key="cm_thresh")
        y_pred = (mdl["proba"] >= threshold).astype(int)
        cm = confusion_matrix(mdl["y_te"], y_pred)
        tn, fp, fn, tp = cm.ravel()
        prec_v = tp / (tp + fp + 1e-9)
        rec_v  = tp / (tp + fn + 1e-9)
        f1_v   = 2 * prec_v * rec_v / (prec_v + rec_v + 1e-9)
        app_rate = (y_pred == 0).mean()

        st.markdown(
            '<div class="kpi-row" style="margin-bottom:0.75rem">'
            + kpi("Precision", f"{prec_v:.3f}", "TP/(TP+FP)", C["green"])
            + kpi("Recall", f"{rec_v:.3f}", "TP/(TP+FN)", C["red"])
            + "</div>"
            + '<div class="kpi-row">'
            + kpi("F₁", f"{f1_v:.3f}", "harmonic mean", C["accent"])
            + kpi("Approval rate", f"{app_rate:.1%}", "loans approved", C["cyan"])
            + "</div>",
            unsafe_allow_html=True
        )
        fig = px.imshow(
            [[tn, fp], [fn, tp]],
            x=["Predicted Good", "Predicted Bad"],
            y=["Actual Good", "Actual Bad"],
            color_continuous_scale=[[0, C["red"]], [0.5, C["surface2"]], [1, C["green"]]],
            text_auto=True, zmin=0,
        )
        tfig(fig, f"Confusion matrix @ threshold {threshold}")
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PAGE: SCORECARD
# ══════════════════════════════════════════════════════════════
elif page == "🔢  Scorecard":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 2 · SCORECARD</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Scorecard & Model Equation</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Points-based scorecard · Linear predictor equation · Business-ready output</p>
    </div>
    """, unsafe_allow_html=True)

    callout("""
    A <b>scorecard</b> translates logistic regression coefficients into an integer points system
    — the same format used by FICO and industry lenders. Each feature contributes positive or negative
    points to a total score. Lower score = higher risk of default.
    The points are derived by scaling the standardised coefficients to a 200–800 range (base 600).
    """)

    coef_df = mdl["coef_df"].copy()
    intercept = mdl["intercept"]

    # Points scaling: base score 600, 1 unit of log-odds = 50 points
    PDO = 50      # points to double the odds
    BASE = 600    # base score
    ODDS_AT_BASE = 1.0   # odds at base score
    FACTOR = PDO / np.log(2)
    OFFSET = BASE - FACTOR * np.log(ODDS_AT_BASE)

    coef_df["Points"] = (-coef_df["Coefficient"] * FACTOR).round(0).astype(int)
    coef_df["Contribution"] = coef_df["Points"].apply(
        lambda x: f"+{x}" if x > 0 else str(x)
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        sec("Points by feature (base score = 600)")
        sc_display = coef_df[["Feature","Coefficient","Points"]].copy()
        sc_display["Risk direction"] = sc_display["Coefficient"].map(
            lambda x: "↑ Risk" if x > 0 else "↓ Risk"
        )
        fig = px.bar(
            sc_display, x="Points", y="Feature", orientation="h",
            color="Risk direction",
            color_discrete_map={"↑ Risk": C["red"], "↓ Risk": C["green"]},
            text=sc_display["Points"].map(lambda x: f"{x:+d}"),
        )
        fig.add_vline(x=0, line_color=C["muted"], line_width=1)
        tfig(fig, "Scorecard points per feature (higher = safer)")
        fig.update_traces(textposition="outside", textfont_size=9)
        fig.update_layout(yaxis_autorange="reversed", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sec("Score interpretation")
        bands = [
            ("800+",   "Excellent",  C["green"],  "Auto-approve"),
            ("700–799","Good",       C["green"],  "Approve"),
            ("600–699","Acceptable", C["yellow"], "Standard review"),
            ("500–599","Elevated",   C["yellow"], "Enhanced review"),
            ("400–499","High risk",  C["red"],    "Manual review"),
            ("<400",   "Very high",  C["red"],    "Decline"),
        ]
        for band, label, color, action in bands:
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        padding:0.45rem 0.75rem;margin-bottom:0.3rem;
                        background:{C['surface']};border-radius:6px;
                        border-left:3px solid {color}">
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.82rem;color:{C['text']}">{band}</span>
                <span style="font-size:0.78rem;color:{C['muted']}">{label}</span>
                <span style="font-size:0.72rem;color:{color}">{action}</span>
            </div>
            """, unsafe_allow_html=True)

    sec("Full model equation — linear predictor η")
    eq_lines = [f"η = {intercept:+.4f}"]
    for _, row in coef_df.iterrows():
        eq_lines.append(f"    {row['Coefficient']:+.6f} × {row['Feature']}")
    eq_lines.append("")
    eq_lines.append("P(default) = 1 / (1 + exp(−η))")
    st.code("\n".join(eq_lines), language="python")

    callout("""
    <b>How to read the equation:</b><br>
    • Negative coefficients (<code>log_income</code>, <code>employment_length_years</code>, <code>age</code>) <b>reduce</b> the log-odds of default.<br>
    • Positive coefficients (<code>has_delinquency</code>, <code>num_delinquencies_2yr</code>, <code>dti_x_util</code>) <b>increase</b> the log-odds.<br>
    • The magnitude reflects the standardised impact — comparable across all features.<br>
    • e^β gives the multiplicative change in odds per 1 standard deviation change in that feature.
    """)

    sec("Scorecard table — downloadable")
    sc_table = coef_df[["Feature","Coefficient","Points"]].copy()
    sc_table["e^β (odds multiplier)"] = np.exp(sc_table["Coefficient"]).round(4)
    sc_table["Interpretation"] = sc_table.apply(
        lambda r: f"Each SD increase multiplies default odds by {r['e^β (odds multiplier)']:.3f}", axis=1
    )
    sc_table = sc_table.round({"Coefficient": 6, "e^β (odds multiplier)": 4})
    st.dataframe(sc_table, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇ Download scorecard CSV",
        sc_table.to_csv(index=False).encode(),
        "scorecard.csv", "text/csv",
    )



# ══════════════════════════════════════════════════════════════
# PAGE: PROFIT SIMULATOR (TASK 3)
# ══════════════════════════════════════════════════════════════
elif page == "💰  Profit Simulator":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 3 · BUSINESS SIMULATOR</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Profit Simulator</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Set your revenue and loss assumptions — find the threshold that maximises profit, not just accuracy</p>
    </div>
    """, unsafe_allow_html=True)

    callout("""
    <b>The core business insight:</b> The model outputs a probability of default for every applicant.
    A decision threshold converts that probability to Approve / Decline.
    Lowering the threshold approves more customers (higher volume) but more bad loans slip through.
    Raising it protects against bad debt but turns away good customers (foregone revenue).
    This simulator finds the <b>profit-maximising threshold</b> given your cost assumptions.
    """)

    col_r, col_l = st.columns(2)
    with col_r:
        rev_good = st.number_input("Revenue per good loan approved (R)", value=2000, step=100,
                                   help="Net interest margin over the loan lifetime per non-defaulting loan")
    with col_l:
        loss_bad = st.number_input("Loss per bad loan approved (R)", value=15000, step=500,
                                   help="Expected loss given default — principal + collection costs + write-off")

    res = get_threshold_sweep(mdl["proba"], mdl["y_te"], rev_good, loss_bad)
    best_idx = res["profit"].idxmax()
    best = res.iloc[best_idx]

    st.markdown(
        '<div class="kpi-row">'
        + kpi("Optimal threshold", f"{best['threshold']:.2f}",
              "probability cutoff for Decline", C["accent"])
        + kpi("Max profit", f"R{best['profit']:,.0f}",
              f"vs R{res[res['threshold']==1.01]['profit'].values[0] if 1.01 in res['threshold'].values else -int(mdl['y_te'].sum())*loss_bad:,.0f} if approve all",
              C["green"])
        + kpi("Approval rate", f"{best['approval_rate']:.1%}",
              f"{int(best['approved']):,} of {len(mdl['y_te']):,} applicants", C["cyan"])
        + kpi("Bad rate in book", f"{best['bad_rate_approved']:.2%}",
              f"{int(best['bad_approved']):,} defaults vs {int(mdl['y_te'].sum()):,} if approve all",
              C["yellow"])
        + "</div>",
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        sec("Profit curve across all thresholds")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=res["threshold"], y=res["profit"],
            mode="lines", line=dict(color=C["green"], width=3),
            fill="tozeroy", fillcolor="rgba(63,185,80,0.07)",
            name="Expected profit",
        ))
        fig.add_vline(x=best["threshold"], line_dash="dash", line_color=C["yellow"],
                      annotation_text=f"Optimal: {best['threshold']}",
                      annotation_font_color=C["yellow"])
        fig.add_hline(y=0, line_color=C["muted"], line_width=1, line_dash="dot")
        tfig(fig, "Expected profit vs decision threshold")
        fig.update_layout(
            xaxis_title="Threshold (approve if score < threshold)",
            yaxis_title="Expected profit (R)",
            yaxis_tickformat=",",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sec("Approval volume vs bad debt cost")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(
            x=res["threshold"], y=res["approved"],
            name="Approved loans", marker_color=C["accent"], opacity=0.45,
        ), secondary_y=False)
        fig.add_trace(go.Scatter(
            x=res["threshold"], y=res["bad_rate_approved"],
            name="Bad rate in approved", mode="lines",
            line=dict(color=C["red"], width=2.5),
        ), secondary_y=True)
        fig.add_vline(x=best["threshold"], line_dash="dash", line_color=C["yellow"])
        fig.update_layout(**PL)
        fig.update_yaxes(title_text="Approved loans", secondary_y=False,
                         gridcolor=C["border"], tickfont_color=C["muted"])
        fig.update_yaxes(title_text="Bad rate", secondary_y=True,
                         tickformat=".0%", gridcolor=None,
                         tickfont_color=C["muted"], showgrid=False)
        st.plotly_chart(fig, use_container_width=True)

    sec("Precision vs Recall — the business meaning")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=res["threshold"], y=res["precision"], mode="lines",
        name="Precision (of declined loans, % truly bad)",
        line=dict(color=C["green"], width=2),
    ))
    fig.add_trace(go.Scatter(
        x=res["threshold"], y=res["recall"], mode="lines",
        name="Recall (% of all bad loans caught)",
        line=dict(color=C["red"], width=2),
    ))
    fig.add_vline(x=best["threshold"], line_dash="dash", line_color=C["yellow"],
                  annotation_text="Optimal threshold", annotation_font_color=C["yellow"])
    tfig(fig, "Precision & Recall across thresholds")
    fig.update_layout(
        xaxis_title="Threshold",
        yaxis_title="Rate",
        legend=dict(x=0.02, y=0.98, font_color=C["muted"]),
        annotations=[
            dict(x=0.12, y=0.98, xref="x", yref="paper",
                 text="← Catch more bad loans<br>(high recall, more false alarms)",
                 showarrow=False, font=dict(color=C["muted"], size=10),
                 align="left"),
            dict(x=0.85, y=0.98, xref="x", yref="paper",
                 text="Fewer false alarms →<br>(high precision, miss more defaults)",
                 showarrow=False, font=dict(color=C["muted"], size=10),
                 align="right"),
        ],
    )
    st.plotly_chart(fig, use_container_width=True)

    callout(f"""
    <b>Business interpretation of Precision vs Recall:</b><br>
    • <b>Precision</b> of the decline action = of every loan we decline, what % were actually going to default?
    A low precision means we are declining too many good customers — each one costs R{rev_good:,} in foregone revenue.<br>
    • <b>Recall</b> = of all loans that would default, what % did we successfully block?
    A low recall means bad loans slip through — each one costs R{loss_bad:,} in losses.<br>
    • At threshold <b>{best['threshold']}</b>, precision = <b>{best['precision']:.2%}</b>,
    recall = <b>{best['recall']:.2%}</b> — the point where these costs are best balanced.
    """, "warn")


# ══════════════════════════════════════════════════════════════
# PAGE: VOLUME VS RISK (TASK 3)
# ══════════════════════════════════════════════════════════════
elif page == "📉  Volume vs Risk":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 3 · VOLUME VS RISK</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Portfolio Risk Analysis</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Score decile lift chart · Volume/risk frontier · Does pushing volume disproportionately increase risk?</p>
    </div>
    """, unsafe_allow_html=True)

    decile_df = get_decile_table(mdl["proba"], mdl["y_te"])

    sec("Score decile table — the risk ladder")
    callout("""
    The population is split into 10 equal groups (deciles) ordered by predicted risk score.
    D1 = lowest risk (safest), D10 = highest risk (most dangerous).
    A good model shows a steep, monotone climb in default rate from D1 to D10.
    """)

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()
        bar_colors = [C["green"] if r < 0.10 else C["yellow"] if r < 0.20 else C["red"]
                      for r in decile_df["default_rate"]]
        fig.add_trace(go.Bar(
            x=decile_df["decile_label"], y=decile_df["default_rate"],
            marker_color=bar_colors,
            text=decile_df["default_rate"].map("{:.1%}".format),
            textposition="outside", textfont_size=10,
            name="Default rate",
        ))
        fig.add_hline(y=mdl["y_te"].mean(), line_dash="dash", line_color=C["muted"],
                      annotation_text=f"Portfolio avg {mdl['y_te'].mean():.1%}",
                      annotation_font_color=C["muted"])
        tfig(fig, "Default rate by score decile (D1=safest, D10=riskiest)")
        fig.update_layout(yaxis_tickformat=".0%", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=decile_df["decile_label"], y=decile_df["defaults"],
            marker_color=bar_colors,
            text=decile_df["defaults"].map(str),
            textposition="outside", textfont_size=10,
            name="Defaults",
        ))
        tfig(fig, "Number of defaults by decile")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    callout(f"""
    <b>Key insight:</b> D10 alone contains <b>{int(decile_df.iloc[-1]['defaults']):,} defaults</b>
    ({decile_df.iloc[-1]['default_rate']:.1%} default rate) — more than the bottom 5 deciles combined.
    D1 has a default rate of just <b>{decile_df.iloc[0]['default_rate']:.1%}</b>.
    The model creates a <b>{decile_df.iloc[-1]['default_rate']/decile_df.iloc[0]['default_rate']:.0f}×</b> risk
    separation between the safest and riskiest segments.
    """, "ok")

    sec("Cumulative lift — does approving more disproportionately increase risk?")
    # Build cumulative curves — approve deciles from D1 outward
    cum_rows = []
    total_n = len(mdl["y_te"])
    total_bad = mdl["y_te"].sum()
    cum_approved, cum_good, cum_bad = 0, 0, 0
    for _, row in decile_df.iterrows():
        cum_approved += row["count"]
        cum_bad      += row["defaults"]
        cum_good     += row["count"] - row["defaults"]
        cum_rows.append({
            "Deciles approved":    row["decile_label"],
            "Approval rate":       cum_approved / total_n,
            "Cum bad rate":        cum_bad / cum_approved,
            "Cum defaults caught": cum_bad / total_bad,   # recall
            "Cum good captured":   cum_good / (total_n - total_bad),
        })
    cum_df = pd.DataFrame(cum_rows)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cum_df["Approval rate"], y=cum_df["Cum bad rate"],
        mode="lines+markers", name="Bad rate in approved portfolio",
        line=dict(color=C["red"], width=3),
        marker=dict(size=7),
        text=cum_df["Deciles approved"], textposition="top right",
    ))
    fig.add_hline(y=mdl["y_te"].mean(), line_dash="dot", line_color=C["muted"],
                  annotation_text="Portfolio average", annotation_font_color=C["muted"])
    tfig(fig, "Volume vs Risk frontier — does more volume mean disproportionately more risk?")
    fig.update_layout(
        xaxis_title="Approval rate (% of population approved)",
        yaxis_title="Bad rate in approved portfolio",
        xaxis_tickformat=".0%", yaxis_tickformat=".1%",
    )
    st.plotly_chart(fig, use_container_width=True)

    callout(f"""
    <b>The non-linear risk cliff:</b> Approving up to ~{cum_df.iloc[5]['Approval rate']:.0%} of applicants
    (deciles D1–D6) keeps the bad rate below {cum_df.iloc[5]['Cum bad rate']:.1%}.
    Beyond D8 ({cum_df.iloc[7]['Approval rate']:.0%} approval), bad rate accelerates sharply.
    Pushing for 100% approval (approve all) would bring bad rate to {mdl['y_te'].mean():.1%}
    — confirming that volume growth past ~70% approval <b>disproportionately increases risk</b>.
    """, "warn")

    sec("Score distribution heatmap by decile")
    # Show how scores concentrate — avg predicted prob per decile
    fig = px.bar(
        decile_df, x="decile_label", y="avg_proba",
        color="avg_proba", color_continuous_scale=RISK_SCALE,
        text=decile_df["avg_proba"].map("{:.2f}".format),
    )
    fig.update_traces(textposition="outside", textfont_size=10)
    tfig(fig, "Average predicted default probability by decile")
    fig.update_layout(coloraxis_showscale=False, xaxis_title="Score decile",
                      yaxis_title="Avg predicted P(default)")
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PAGE: STRATEGY SCENARIOS (TASK 3)
# ══════════════════════════════════════════════════════════════
elif page == "🎯  Strategy Scenarios":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">TASK 3 · STRATEGY SCENARIOS</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Lending Strategy Comparison</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Compare four business strategies side by side — conservative, optimal, growth, aggressive</p>
    </div>
    """, unsafe_allow_html=True)

    callout("""
    <b>Four lending strategies, one model.</b> The same risk model supports very different
    business decisions depending on the lender's appetite and objectives.
    Use the sliders below to set your own economics, or use the defaults.
    """)

    col_r, col_l = st.columns(2)
    with col_r:
        rev_s = st.number_input("Revenue per good loan (R)", value=2000, step=100, key="scen_rev")
    with col_l:
        loss_s = st.number_input("Loss per bad loan (R)", value=15000, step=500, key="scen_loss")

    res_s = get_threshold_sweep(mdl["proba"], mdl["y_te"], rev_s, loss_s)
    best_t = res_s.loc[res_s["profit"].idxmax(), "threshold"]

    SCENARIOS = [
        ("🛡️ Conservative",  0.30, C["green"],  "Low appetite. Tight credit standards. Protects capital."),
        ("🎯 Optimal profit", best_t, C["accent"], "Profit-maximising threshold. Balanced risk/return."),
        ("🚀 Growth",         0.55, C["yellow"], "Volume-led. Accepts higher bad rate for market share."),
        ("⚡ Aggressive",     0.70, C["red"],    "Maximum volume. High risk. Regulatory scrutiny likely."),
    ]

    # ── Comparison KPI grid ──────────────────────────────────
    for label, t, color, desc in SCENARIOS:
        row = res_s[res_s["threshold"] == round(t, 2)]
        if row.empty:
            row = res_s.iloc[(res_s["threshold"] - t).abs().argsort().iloc[:1]]
        row = row.iloc[0]
        st.markdown(f"""
        <div style="background:{C['surface']};border:1px solid {C['border']};
                    border-radius:10px;padding:1rem 1.25rem;margin-bottom:0.75rem;
                    border-left:4px solid {color}">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:1rem">
                <div>
                    <div style="font-family:'Outfit',sans-serif;font-size:1rem;font-weight:700;
                                color:{color};margin-bottom:0.2rem">{label}</div>
                    <div style="font-size:0.8rem;color:{C['muted']}">{desc}</div>
                </div>
                <div style="display:flex;gap:2rem;flex-wrap:wrap">
                    <div>
                        <div style="font-size:0.65rem;color:{C['muted']};letter-spacing:0.1em;text-transform:uppercase">Threshold</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;color:{C['text']}">{row['threshold']:.2f}</div>
                    </div>
                    <div>
                        <div style="font-size:0.65rem;color:{C['muted']};letter-spacing:0.1em;text-transform:uppercase">Approval rate</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;color:{C['text']}">{row['approval_rate']:.1%}</div>
                    </div>
                    <div>
                        <div style="font-size:0.65rem;color:{C['muted']};letter-spacing:0.1em;text-transform:uppercase">Bad rate</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;color:{color}">{row['bad_rate_approved']:.2%}</div>
                    </div>
                    <div>
                        <div style="font-size:0.65rem;color:{C['muted']};letter-spacing:0.1em;text-transform:uppercase">Profit</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;color:{C['green']}">R{row['profit']:,.0f}</div>
                    </div>
                    <div>
                        <div style="font-size:0.65rem;color:{C['muted']};letter-spacing:0.1em;text-transform:uppercase">Recall</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;color:{C['text']}">{row['recall']:.1%}</div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    sec("Radar comparison — strategy profiles")
    metrics = ["approval_rate", "bad_rate_approved", "profit", "precision", "recall"]
    metric_labels = ["Approval Rate", "Bad Rate", "Profit (norm)", "Precision", "Recall"]

    # Normalise all metrics to 0-1 for radar
    fig = go.Figure()
    for label, t, color, _ in SCENARIOS:
        row = res_s.iloc[(res_s["threshold"] - t).abs().argsort().iloc[0]]
        raw = [
            row["approval_rate"],
            1 - row["bad_rate_approved"],   # invert: higher = better
            (row["profit"] - res_s["profit"].min()) / (res_s["profit"].max() - res_s["profit"].min() + 1),
            row["precision"],
            row["recall"],
        ]
        fig.add_trace(go.Scatterpolar(
            r=raw + [raw[0]],
            theta=metric_labels + [metric_labels[0]],
            name=label.split(" ", 1)[-1],
            fill="toself",
            line=dict(color=color, width=2),
            fillcolor="rgba({},{},{},0.10)".format(
                int(color.lstrip("#")[0:2], 16),
                int(color.lstrip("#")[2:4], 16),
                int(color.lstrip("#")[4:6], 16),
            ),
            opacity=0.9,
        ))
    fig.update_layout(
        **PL,
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1],
                            gridcolor=C["border"], tickfont_color=C["muted"]),
            angularaxis=dict(gridcolor=C["border"], tickfont_color=C["text"]),
            bgcolor=C["surface"],
        ),
        title=dict(text="Strategy radar — higher = better on each axis", font_size=13),
    )
    st.plotly_chart(fig, use_container_width=True)

    sec("Side-by-side bar chart comparison")
    scen_rows = []
    for label, t, color, _ in SCENARIOS:
        row = res_s.iloc[(res_s["threshold"] - t).abs().argsort().iloc[0]]
        scen_rows.append({
            "Strategy":      label,
            "Approval Rate": round(row["approval_rate"] * 100, 1),
            "Bad Rate (%)":  round(row["bad_rate_approved"] * 100, 2),
            "Profit (R000)": round(row["profit"] / 1000, 0),
            "Recall (%)":    round(row["recall"] * 100, 1),
            "_color":        color,
        })
    scen_df = pd.DataFrame(scen_rows)

    for metric in ["Approval Rate", "Bad Rate (%)", "Profit (R000)", "Recall (%)"]:
        fig = go.Figure(go.Bar(
            x=scen_df["Strategy"], y=scen_df[metric],
            marker_color=[C["green"], C["accent"], C["yellow"], C["red"]],
            text=scen_df[metric].map(lambda v: f"{v:,.1f}"),
            textposition="outside", textfont_size=11,
        ))
        tfig(fig, metric)
        fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig, use_container_width=True)

    sec("Executive recommendation")
    opt_row = res_s.iloc[(res_s["threshold"] - best_t).abs().argsort().iloc[0]]
    callout(f"""
    <b>Recommended strategy: Optimal Profit (threshold = {best_t:.2f})</b><br><br>
    At this threshold, the lender:<br>
    • Approves <b>{opt_row['approval_rate']:.1%}</b> of applicants ({int(opt_row['approved']):,} loans)<br>
    • Accepts a portfolio bad rate of <b>{opt_row['bad_rate_approved']:.2%}</b>
      (vs {mdl['y_te'].mean():.2%} if approving everyone)<br>
    • Blocks <b>{opt_row['recall']:.1%}</b> of all actual defaulters before they enter the book<br>
    • Generates an expected profit of <b>R{opt_row['profit']:,.0f}</b> on the test set
      (vs a loss of R{int(mdl['y_te'].sum()) * 15000 - int((mdl['y_te']==0).sum()) * 2000:,.0f} with no model)<br><br>
    The model adds approximately <b>R{opt_row['profit'] - (int((mdl['y_te']==0).sum())*2000 - int(mdl['y_te'].sum())*15000):,.0f}</b>
    in incremental value by correctly ranking applicants. This is the business case for credit scoring.
    """, "ok")


# ══════════════════════════════════════════════════════════════
# BONUS PAGE: EXPLAINABILITY
# ══════════════════════════════════════════════════════════════
elif page == "🧩  Explainability":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">BONUS · EXPLAINABILITY</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Feature Contributions & Explainability</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Scorecard points system · Per-applicant score breakdown · Global feature importance</p>
    </div>
    """, unsafe_allow_html=True)

    callout("""
    <b>Explainability in credit scoring:</b> Under ECOA and the SA NCA, lenders must be able to
    provide a reason for decline. This page shows two levels of explanation:
    (1) <b>Global</b> — which features drive the model overall, and
    (2) <b>Local</b> — for any individual applicant, what contributed most to their score.
    """)

    coef_df = mdl["coef_df"].copy()
    PDO = 50; BASE = 600; FACTOR = PDO / np.log(2)
    coef_df["Points"] = (-coef_df["Coefficient"] * FACTOR).round(0).astype(int)

    # ── GLOBAL: scorecard points ──────────────────────────────
    sec("Global — scorecard points per feature (base score = 600)")
    callout("Each point value represents the contribution of a 1 standard-deviation shift in that feature. Positive points = safer; negative points = riskier. The base score of 600 maps to a ~50% default probability at the intercept.")

    col1, col2 = st.columns([3, 1])
    with col1:
        top_coef = coef_df.head(20).copy()
        top_coef["Direction"] = top_coef["Coefficient"].map(
            lambda x: "↑ Increases risk" if x > 0 else "↓ Decreases risk")
        fig = px.bar(top_coef, x="Points", y="Feature", orientation="h",
                     color="Direction",
                     color_discrete_map={"↑ Increases risk": C["red"],
                                         "↓ Decreases risk": C["green"]},
                     text=top_coef["Points"].map(lambda x: f"{x:+d}"))
        fig.add_vline(x=0, line_color=C["muted"], line_width=1)
        tfig(fig, "Scorecard points — top 20 features")
        fig.update_traces(textposition="outside", textfont_size=9)
        fig.update_layout(yaxis_autorange="reversed", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sec("Score bands")
        bands = [("750+","Very Safe",C["green"]),("700–749","Safe",C["green"]),
                 ("650–699","Acceptable",C["yellow"]),("600–649","Caution",C["yellow"]),
                 ("550–599","Elevated",C["red"]),("<550","High Risk",C["red"])]
        for band, label, color in bands:
            st.markdown(f"""
            <div style="background:{C['surface']};border-left:3px solid {color};
                        border-radius:0 6px 6px 0;padding:0.4rem 0.75rem;
                        margin-bottom:0.3rem;display:flex;justify-content:space-between">
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.8rem;
                             color:{C['text']}">{band}</span>
                <span style="font-size:0.75rem;color:{color}">{label}</span>
            </div>""", unsafe_allow_html=True)

    # ── LOCAL: per-applicant breakdown ────────────────────────
    sec("Local explainability — applicant score breakdown")
    callout("Select any applicant from the test set. The waterfall chart shows exactly which features pushed their score up or down relative to the population average — the same explanation a loan officer would deliver.", "ok")

    train_e, test_e = engineer_features(df)
    imp_loc = SimpleImputer(strategy="median")
    sc_loc  = StandardScaler()
    X_tr_loc = sc_loc.fit_transform(imp_loc.fit_transform(train_e[ENGINEERED_FEATS]))
    X_te_loc = sc_loc.transform(imp_loc.transform(test_e[ENGINEERED_FEATS]))

    n_sample = min(500, len(test_e))
    sample_idx = test_e.index[:n_sample]
    applicant_i = st.slider("Select applicant index (test set)", 0, n_sample - 1, 0)

    x_raw = X_te_loc[applicant_i]
    coefs  = mdl["lr"].coef_[0]
    intercept = mdl["intercept"]

    contributions = pd.DataFrame({
        "Feature":      ENGINEERED_FEATS,
        "Coefficient":  coefs,
        "Std Value":    x_raw,
        "Contribution": coefs * x_raw,
    })
    contributions["Abs"] = contributions["Contribution"].abs()
    contributions = contributions.sort_values("Contribution", key=abs, ascending=False).head(15)

    eta = intercept + (coefs * x_raw).sum()
    prob = 1 / (1 + np.exp(-eta))
    score = int(BASE - FACTOR * eta)

    kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
    actual = mdl["y_te"][applicant_i]
    with kpi_col1:
        st.markdown(kpi("Credit Score", str(score),
                        "Based on model coefficients",
                        C["green"] if score >= 650 else C["yellow"] if score >= 580 else C["red"]),
                    unsafe_allow_html=True)
    with kpi_col2:
        st.markdown(kpi("P(default)", f"{prob:.2%}",
                        "Model predicted probability",
                        C["red"] if prob > 0.42 else C["green"]),
                    unsafe_allow_html=True)
    with kpi_col3:
        outcome_color = C["red"] if actual == 1 else C["green"]
        st.markdown(kpi("Actual outcome", "Defaulted" if actual == 1 else "Repaid",
                        "Ground truth from test set", outcome_color),
                    unsafe_allow_html=True)

    # Waterfall chart
    measures = ["absolute"] + ["relative"] * len(contributions) + ["total"]
    x_vals   = ["Base (intercept)"] + contributions["Feature"].tolist() + ["Final η"]
    y_vals   = [intercept] + contributions["Contribution"].tolist() + [eta]
    text_vals = [f"{intercept:+.3f}"] + \
                [f"{v:+.3f}" for v in contributions["Contribution"]] + \
                [f"η={eta:+.3f}"]
    colors_wf = (["#8B949E"] +
                 [C["red"] if v > 0 else C["green"] for v in contributions["Contribution"]] +
                 [C["accent"]])

    fig = go.Figure(go.Waterfall(
        orientation="v", measure=measures,
        x=x_vals, y=y_vals,
        text=text_vals, textposition="outside",
        connector={"line": {"color": C["border"], "width": 1}},
        increasing={"marker": {"color": C["red"]}},
        decreasing={"marker": {"color": C["green"]}},
        totals={"marker": {"color": C["accent"]}},
    ))
    tfig(fig, f"Score decomposition — applicant {applicant_i} (η={eta:.3f} → P={prob:.2%} → Score={score})")
    fig.update_layout(xaxis_tickangle=-30,
                      yaxis_title="Contribution to log-odds (η)")
    st.plotly_chart(fig, use_container_width=True)

    callout(f"""
    <b>How to read this chart:</b><br>
    Red bars push the log-odds <b>higher</b> (more risky). Green bars push them <b>lower</b> (safer).
    The final η = <b>{eta:+.3f}</b>, which maps to P(default) = <b>{prob:.2%}</b> and credit score = <b>{score}</b>.<br>
    Decision: <b>{"DECLINE" if prob > 0.42 else "APPROVE"}</b> at threshold 0.42.
    The top reason {"for decline" if prob > 0.42 else "for approval"} is
    <b>{contributions.iloc[0]["Feature"]}</b>
    (contribution: {contributions.iloc[0]["Contribution"]:+.3f}).
    """, "warn" if prob > 0.42 else "ok")


# ══════════════════════════════════════════════════════════════
# BONUS PAGE: MODEL COMPARISON
# ══════════════════════════════════════════════════════════════
elif page == "🏆  Model Comparison":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">BONUS · MODEL COMPARISON</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Model Comparison — What's Possible</h1>
        <p style="color:{C['muted']};font-size:0.9rem">Baseline LR · Enhanced LR · Random Forest · Gradient Boosting — same features, same test set</p>
    </div>
    """, unsafe_allow_html=True)

    callout("""
    <b>Why show non-linear models?</b> The brief requires a logistic regression final model, but
    understanding the performance ceiling of non-linear models tells us how much interpretability
    costs us. This tab shows all four models trained on identical features and evaluated on the
    same held-out test set — a fair apples-to-apples comparison.
    """)

    with st.spinner("Training all models — this takes ~30 seconds the first time…"):
        adv_results, y_te_adv, feat_names = train_advanced_models(df)

    # ── AUC summary ───────────────────────────────────────────
    sec("AUC comparison — all models")
    model_names = list(adv_results.keys())
    model_aucs  = [adv_results[m]["auc"] for m in model_names]
    model_types = [adv_results[m]["type"] for m in model_names]
    model_colors = [adv_results[m]["color"] for m in model_names]

    st.markdown('<div class="kpi-row">', unsafe_allow_html=True)
    for name, auc_v, mtype, color in zip(model_names, model_aucs, model_types, model_colors):
        gini_v = 2 * auc_v - 1
        st.markdown(kpi(name, f"{auc_v:.4f}", f"Gini {gini_v:.4f} · {mtype}", color),
                    unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        sec("ROC curves — all models on same test set")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Random",
                                 line=dict(dash="dot", color=C["muted"], width=1)))
        for name, res in adv_results.items():
            fig.add_trace(go.Scatter(
                x=res["fpr"], y=res["tpr"], mode="lines",
                name=f"{name} (AUC={res['auc']:.4f})",
                line=dict(color=res["color"], width=2.5
                          if "Enhanced" in name else 1.5),
            ))
        tfig(fig, "ROC curve comparison")
        fig.update_layout(xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sec("AUC bar chart with interpretability cost")
        interpret = {"Baseline LR (5 features)": 1.0,
                     "Enhanced LR (35 features)": 0.90,
                     "Random Forest": 0.30,
                     "Gradient Boosting": 0.15}
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(
            x=model_names, y=model_aucs,
            marker_color=model_colors, name="AUC",
            text=[f"{a:.4f}" for a in model_aucs],
            textposition="outside", textfont_size=11,
        ), secondary_y=False)
        fig.add_trace(go.Scatter(
            x=model_names,
            y=[interpret[m] for m in model_names],
            mode="lines+markers", name="Interpretability",
            line=dict(color=C["cyan"], width=2, dash="dash"),
            marker=dict(size=8, color=C["cyan"]),
        ), secondary_y=True)
        fig.update_layout(**PL)
        fig.update_yaxes(title_text="AUC", secondary_y=False, range=[0.6, 0.9],
                         gridcolor=C["border"], tickfont_color=C["muted"])
        fig.update_yaxes(title_text="Interpretability (1=fully explainable)",
                         secondary_y=True, range=[0, 1.3],
                         gridcolor=None, showgrid=False,
                         tickfont_color=C["muted"])
        st.plotly_chart(fig, use_container_width=True)

    # ── Feature importance from tree models ──────────────────
    sec("Feature importance — tree models vs LR coefficients")
    col_a, col_b = st.columns(2)
    for col_widget, model_name in zip([col_a, col_b],
                                       ["Random Forest", "Gradient Boosting"]):
        with col_widget:
            if "feat_imp" in adv_results[model_name]:
                fi = pd.DataFrame({
                    "Feature": feat_names,
                    "Importance": adv_results[model_name]["feat_imp"],
                }).sort_values("Importance", ascending=False).head(15)
                fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                             color="Importance",
                             color_continuous_scale=["#21262D", C["yellow"], C["red"]])
                tfig(fig, f"{model_name} — feature importance")
                fig.update_layout(coloraxis_showscale=False,
                                  yaxis_autorange="reversed")
                st.plotly_chart(fig, use_container_width=True)

    # ── Summary table ─────────────────────────────────────────
    sec("Summary comparison table")
    summary = []
    for name, res in adv_results.items():
        summary.append({
            "Model": name,
            "AUC": round(res["auc"], 4),
            "Gini": round(2*res["auc"]-1, 4),
            "Type": res["type"],
            "Explainable": "✅ Yes" if res["type"] == "Linear" else "❌ No",
            "Regulatory OK": "✅ Yes" if res["type"] == "Linear" else "⚠️ Requires XAI",
            "AUC vs LGB ceiling": f"{res['auc']/0.82*100:.1f}%",
        })
    st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

    callout(f"""
    <b>Conclusion:</b> Gradient Boosting achieves AUC {adv_results['Gradient Boosting']['auc']:.4f}
    vs our Enhanced LR at {adv_results['Enhanced LR (35 features)']['auc']:.4f} — a gap of
    {adv_results['Gradient Boosting']['auc'] - adv_results['Enhanced LR (35 features)']['auc']:.4f}.
    This small gap costs full model explainability, scorecard transparency, and regulatory compliance.
    The Enhanced LR is the correct production choice for a regulated lender.
    """, "ok")


# ══════════════════════════════════════════════════════════════
# BONUS PAGE: LOSS ASSUMPTIONS
# ══════════════════════════════════════════════════════════════
elif page == "💸  Loss Assumptions":
    st.markdown(f"""
    <div style="margin-bottom:1.5rem">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:{C['cyan']};letter-spacing:0.08em">BONUS · SCENARIO ANALYSIS</span>
        <h1 style="font-size:2rem;margin:0.2rem 0 0.4rem">Scenario Analysis Under Different Loss Assumptions</h1>
        <p style="color:{C['muted']};font-size:0.9rem">How does the optimal policy change as the cost of bad loans changes relative to foregone revenue?</p>
    </div>
    """, unsafe_allow_html=True)

    callout("""
    <b>Why this matters:</b> The profit-maximising threshold shifts depending on the economic
    environment. In a recession, bad debt losses spike — the model should become more conservative.
    In a growth phase, the cost of declining good customers (lost revenue) is higher.
    This page lets you explore how the optimal policy responds to these shifts.
    """)

    sec("Define your loss scenarios")
    scenario_configs = [
        ("Benign environment",     2500,  10000, C["green"]),
        ("Current baseline",       2000,  15000, C["accent"]),
        ("Moderate stress",        1500,  20000, C["yellow"]),
        ("Severe stress / recession", 1000, 35000, C["red"]),
    ]

    col_custom1, col_custom2 = st.columns(2)
    with col_custom1:
        custom_rev  = st.number_input("Custom revenue per good loan (R)", value=2000, step=250)
    with col_custom2:
        custom_loss = st.number_input("Custom loss per bad loan (R)", value=15000, step=1000)

    all_scenarios = scenario_configs + [("Custom", custom_rev, custom_loss, C["cyan"])]

    # ── Optimal threshold heatmap ──────────────────────────────
    sec("Optimal threshold across revenue × loss combinations")
    rev_range  = np.arange(500, 4001, 500)
    loss_range = np.arange(5000, 40001, 5000)
    heat_thresholds = np.zeros((len(loss_range), len(rev_range)))
    heat_profits    = np.zeros((len(loss_range), len(rev_range)))

    for i, loss_v in enumerate(loss_range):
        for j, rev_v in enumerate(rev_range):
            res_tmp = get_threshold_sweep(mdl["proba"], mdl["y_te"], rev_v, loss_v)
            best_row = res_tmp.loc[res_tmp["profit"].idxmax()]
            heat_thresholds[i, j] = best_row["threshold"]
            heat_profits[i, j]    = best_row["profit"] / 1e6

    col1, col2 = st.columns(2)
    with col1:
        fig = px.imshow(
            heat_thresholds,
            x=[f"R{int(r):,}" for r in rev_range],
            y=[f"R{int(l):,}" for l in loss_range],
            color_continuous_scale=[[0, C["green"]], [0.5, C["yellow"]], [1, C["red"]]],
            text_auto=".2f",
            labels=dict(x="Revenue / good loan", y="Loss / bad loan",
                        color="Optimal threshold"),
        )
        tfig(fig, "Optimal decision threshold (lower = more conservative)")
        fig.update_traces(textfont_size=9)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.imshow(
            heat_profits,
            x=[f"R{int(r):,}" for r in rev_range],
            y=[f"R{int(l):,}" for l in loss_range],
            color_continuous_scale=[[0, C["red"]], [0.5, C["yellow"]], [1, C["green"]]],
            text_auto=".1f",
            labels=dict(x="Revenue / good loan", y="Loss / bad loan",
                        color="Max profit (R millions)"),
        )
        tfig(fig, "Maximum achievable profit (R millions)")
        fig.update_traces(textfont_size=9)
        st.plotly_chart(fig, use_container_width=True)

    callout("Reading the heatmap: as the loss per bad loan increases (moving down rows), the optimal threshold <b>falls</b> — the model becomes more conservative, declining more applicants to protect against bad debt. As revenue per good loan increases (moving right), the threshold <b>rises</b> — approving more customers is worth the risk.", "warn")

    # ── Scenario profit curves ─────────────────────────────────
    sec("Profit curves — all scenarios overlaid")
    fig = go.Figure()
    for name, rev_v, loss_v, color in all_scenarios:
        res_sc = get_threshold_sweep(mdl["proba"], mdl["y_te"], rev_v, loss_v)
        best_sc = res_sc.loc[res_sc["profit"].idxmax()]
        fig.add_trace(go.Scatter(
            x=res_sc["threshold"], y=res_sc["profit"],
            mode="lines", name=f"{name} (opt={best_sc['threshold']:.2f})",
            line=dict(color=color, width=2),
        ))
        fig.add_scatter(
            x=[best_sc["threshold"]], y=[best_sc["profit"]],
            mode="markers", marker=dict(size=10, color=color, symbol="diamond"),
            showlegend=False,
        )
    fig.add_hline(y=0, line_color=C["muted"], line_width=1, line_dash="dot")
    tfig(fig, "Profit curves across economic scenarios (diamonds = optimal threshold per scenario)")
    fig.update_layout(xaxis_title="Decision threshold",
                      yaxis_title="Expected profit (R)",
                      yaxis_tickformat=",")
    st.plotly_chart(fig, use_container_width=True)

    # ── Scenario summary table ─────────────────────────────────
    sec("Scenario summary — optimal policy per environment")
    scen_rows = []
    for name, rev_v, loss_v, color in all_scenarios:
        res_sc = get_threshold_sweep(mdl["proba"], mdl["y_te"], rev_v, loss_v)
        best_sc = res_sc.loc[res_sc["profit"].idxmax()]
        scen_rows.append({
            "Scenario":        name,
            "Revenue/loan":    f"R{rev_v:,}",
            "Loss/default":    f"R{loss_v:,}",
            "Loss/Rev ratio":  f"{loss_v/rev_v:.1f}×",
            "Optimal threshold": f"{best_sc['threshold']:.2f}",
            "Approval rate":   f"{best_sc['approval_rate']:.1%}",
            "Bad rate":        f"{best_sc['bad_rate_approved']:.2%}",
            "Max profit":      f"R{best_sc['profit']:,.0f}",
        })
    st.dataframe(pd.DataFrame(scen_rows), use_container_width=True, hide_index=True)

    callout("""
    <b>Key insight:</b> When the loss-to-revenue ratio exceeds 10× (severe stress), the
    optimal threshold drops below 0.30 — the model recommends approving fewer than 40% of
    applicants to protect capital. This is exactly how a credit scorecard should behave
    in a countercyclical lending framework: tighten automatically as the economic environment
    deteriorates, without rebuilding the model.
    """, "ok")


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
