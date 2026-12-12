"""Superstore Sales Analytics Dashboard (advanced)

Features: KPIs with sparklines and YoY change, auto-generated insights,
anomaly detection, US map, treemap, heatmap, Pareto (80/20) analysis,
RFM customer segmentation, 6-12 month sales forecast, discount analysis,
and CSV download.

SalesLens: styled to match the Figma prototype.

Run from the project root:
    streamlit run app.py
"""
from pathlib import Path

import base64
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

DATA_PATH = Path("data/Sample - Superstore.csv")
GREEN, RED, BLUE, AMBER = "#107552", "#ad344a", "#4e46d9", "#c98a1b"

st.set_page_config(page_title="SalesLens", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
    "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA",
    "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}


# ============================================================ data + helpers
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("-", "_")
    df = df.drop_duplicates()
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["ship_date"] = pd.to_datetime(df["ship_date"])
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    df["state_code"] = df["state"].map(STATE_ABBR)
    return df


def totals(d: pd.DataFrame) -> dict:
    sales, profit = d["sales"].sum(), d["profit"].sum()
    orders = d["order_id"].nunique()
    return {
        "sales": sales, "profit": profit, "margin": profit / sales if sales else 0,
        "orders": orders, "customers": d["customer_id"].nunique(),
        "aov": sales / orders if orders else 0,
    }


def pct_change(cur, prev):
    return None if not prev else f"{(cur - prev) / abs(prev):+.1%}"


def monthly_series(d: pd.DataFrame, col: str = "sales") -> pd.Series:
    s = d.groupby("month")[col].sum()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"), fill_value=0)


def forecast_sales(series: pd.Series, horizon: int) -> pd.DataFrame | None:
    """Linear trend + month-of-year seasonality, fitted with least squares."""
    if len(series) < 24:
        return None

    def design(idx, t0):
        t = np.arange(t0, t0 + len(idx))
        months = pd.get_dummies(idx.month).reindex(columns=range(2, 13), fill_value=0).to_numpy(float)
        return np.column_stack([np.ones(len(idx)), t, months])

    X = design(series.index, 0)
    coef, *_ = np.linalg.lstsq(X, series.to_numpy(float), rcond=None)
    resid_std = float(np.std(series.to_numpy(float) - X @ coef))
    future_idx = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    pred = design(future_idx, len(series)) @ coef
    pred = np.maximum(pred, 0)
    return pd.DataFrame({
        "month": future_idx, "forecast": pred,
        "low": np.maximum(pred - 1.64 * resid_std, 0), "high": pred + 1.64 * resid_std,
    })


def rfm_table(d: pd.DataFrame) -> pd.DataFrame | None:
    snapshot = d["order_date"].max() + pd.Timedelta(days=1)
    r = d.groupby(["customer_id", "customer_name"]).agg(
        recency=("order_date", lambda x: (snapshot - x.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("sales", "sum"),
    ).reset_index()
    if len(r) < 8:
        return None
    r["R"] = pd.qcut(r["recency"].rank(method="first", ascending=False), 4, labels=[1, 2, 3, 4]).astype(int)
    r["F"] = pd.qcut(r["frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    r["M"] = pd.qcut(r["monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    score = r["R"] + r["F"] + r["M"]
    r["segment"] = pd.cut(score, bins=[0, 5, 7, 9, 12],
                          labels=["At risk", "Promising", "Loyal", "Champions"]).astype(str)
    return r


# ============================================================ theme (from Figma)
INK, MUTED, LINE, BG = "#151a30", "#56627a", "#e1e6ef", "#f6f8fc"
INDIGO_SCALE = [[0, "#eeedff"], [1, "#4e46d9"]]

pio.templates["superstore"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, sans-serif", color=INK, size=13),
    title=dict(font=dict(size=16, color=INK)),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[BLUE, AMBER, GREEN, RED, "#8b86e8", MUTED],
    xaxis=dict(gridcolor=LINE, linecolor=LINE, zeroline=False, automargin=True, title=dict(standoff=12)),
    yaxis=dict(gridcolor=LINE, linecolor=LINE, zeroline=False, automargin=True, title=dict(standoff=14)),
    legend=dict(orientation="h", y=-0.2, title=dict(text="")),
    margin=dict(l=24, r=24, t=60, b=40),
))
pio.templates.default = "superstore"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@600;700&display=swap');
html, body, .stApp, button, input, textarea { font-family: 'Inter', sans-serif; }
.stApp { background: #f6f8fc; color: #151a30; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.4rem; max-width: 1500px; }
section[data-testid="stSidebar"] { background: #11172b; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: .2rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] label { padding: .55rem .8rem; border-radius: 10px; width: 100%; }
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-of-type:not(:has([data-testid="stMarkdownContainer"])) { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] label p { color: #adb9d1; font-size: .95rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: #272b4c; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p { color: #ffffff; font-weight: 600; }
.brand { display: flex; gap: 10px; align-items: center; margin-bottom: 1.6rem; }
.brand img { width: 40px; height: 40px; }
.brand b { color: #fff; font-family: 'Sora', sans-serif; font-size: 1.3rem; letter-spacing: -.01em; }
.brand small { display: block; color: #8f9bd8; letter-spacing: .18em; font-size: .6rem; margin-top: 2px; }
.nav-eyebrow { color: #7f8aa8; font-size: .68rem; letter-spacing: .12em; margin: .4rem 0 .5rem; }
.ds-chip { background: #1b2340; border-radius: 10px; padding: 10px 12px; color: #adb9d1; font-size: .78rem; margin-top: 2.5rem; }
.ds-chip b { color: #fff; }
.crumb { color: #56627a; font-size: .9rem; }
.crumb b { color: #151a30; }
.eyebrow { color: #4e46d9; font-size: .72rem; font-weight: 700; letter-spacing: .1em; margin-top: .6rem; }
.chip-tag { background: #eeedff; color: #4e46d9; padding: 2px 8px; border-radius: 6px; font-size: .66rem; margin-left: 8px; letter-spacing: .06em; }
.page-title { font-family: 'Sora', sans-serif; font-size: 2.4rem; font-weight: 700; color: #151a30; margin: .1rem 0 0; line-height: 1.15; }
.page-sub { color: #56627a; margin: .2rem 0 .8rem; }
div[data-testid="stMetric"] { background: #ffffff; border-radius: 14px; }
div[data-testid="stMetricLabel"] p { color: #56627a; }
div[data-testid="stMetricValue"] { font-weight: 700; color: #151a30; }
div[data-testid="stPlotlyChart"] { background: #ffffff; border: 1px solid #e1e6ef; border-radius: 14px; padding: 8px; }
.card { background: #ffffff; border: 1px solid #e1e6ef; border-radius: 14px; padding: 18px 20px; }
.card h3 { margin: 0; font-size: 1.05rem; color: #151a30; font-weight: 600; }
.muted { color: #56627a; font-size: .85rem; margin: .15rem 0 .6rem; }
.insight { display: flex; gap: 12px; padding: 12px 0; border-bottom: 1px solid #e1e6ef; }
.insight:last-child { border-bottom: none; }
.insight .chip { width: 34px; height: 34px; flex: 0 0 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-weight: 700; }
.insight .txt { font-size: .86rem; color: #151a30; line-height: 1.45; }
.chip.indigo { background: #eeedff; color: #4e46d9; }
.chip.green { background: #e3f5ee; color: #107552; }
.chip.red { background: #fdecef; color: #ad344a; }
.tbl { width: 100%; border-collapse: collapse; font-size: .9rem; }
.tbl th { color: #56627a; font-weight: 500; text-align: right; background: #f6f8fc; padding: 8px 10px; }
.tbl td { padding: 10px; border-bottom: 1px solid #e1e6ef; text-align: right; }
.tbl th:first-child, .tbl td:first-child { text-align: left; }
.ask { background: #f3f2ff; border-color: #dcd9ff; }
.ask .head { display: flex; align-items: center; gap: 10px; }
.ask .badge { margin-left: auto; background: #e4e1ff; color: #4e46d9; font-size: .62rem; font-weight: 700; padding: 3px 8px; border-radius: 6px; letter-spacing: .06em; }
.ask .fake { background: #fff; border-radius: 8px; padding: 10px 12px; color: #8a93a8; font-size: .85rem; margin-top: .4rem; }
.tiny { color: #56627a; font-size: .72rem; margin-top: .5rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def plot(fig):
    """Scroll or pinch to zoom, drag to pan, double-click to reset."""
    fig.update_layout(dragmode="pan")
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG)


def money(x):
    return f"${x / 1e6:.2f}M" if abs(x) >= 1e6 else f"${x:,.0f}"


BRAND, TAGLINE = "SalesLens", "RETAIL ANALYTICS"
LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#6c63ff"/><stop offset="1" stop-color="#3a32c2"/></linearGradient></defs>'
    '<rect width="40" height="40" rx="12" fill="url(#g)"/>'
    '<rect x="9" y="23" width="4.5" height="9" rx="1.6" fill="#fff" fill-opacity=".55"/>'
    '<rect x="15.5" y="18" width="4.5" height="14" rx="1.6" fill="#fff" fill-opacity=".8"/>'
    '<rect x="22" y="13" width="4.5" height="19" rx="1.6" fill="#fff"/>'
    '<circle cx="29.5" cy="12.5" r="5.2" fill="none" stroke="#c9c5ff" stroke-width="2.2"/>'
    '<line x1="33.3" y1="16.3" x2="36" y2="19" stroke="#c9c5ff" stroke-width="2.2" stroke-linecap="round"/>'
    '</svg>'
)
LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(LOGO_SVG.encode()).decode()

PLOT_CONFIG = {"scrollZoom": True, "displaylogo": False, "doubleClick": "reset",
               "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

PAGES = ["Overview", "Sales", "Products", "Customers", "Intelligence", "Data & Quality"]
HEADERS = {
    "Overview": ("PERFORMANCE AT A GLANCE", "Track revenue, profitability and customer activity across your store."),
    "Sales": ("WHERE SALES HAPPEN", "Explore sales and profit by state, region and sub-category."),
    "Products": ("WHAT SELLS", "See which products and categories drive revenue and where margins leak."),
    "Customers": ("WHO BUYS", "Understand customer value with recency, frequency and monetary scoring."),
    "Intelligence": ("LOOKING AHEAD", "Sales forecast and the impact of discounts on profit."),
    "Data & Quality": ("UNDERLYING DATA", "Browse the filtered records and download them."),
}


def page_header(page):
    eyebrow, sub = HEADERS[page]
    st.markdown(
        f'<div class="eyebrow">{eyebrow}<span class="chip-tag">SAMPLE DATA</span></div>'
        f'<div class="page-title">{page}</div><div class="page-sub">{sub}</div>',
        unsafe_allow_html=True,
    )



# ============================================================ navigation + filters
df = load_data()

with st.sidebar:
    st.markdown(
        f'<div class="brand"><img src="{LOGO_URI}" alt="logo">'
        f'<div><b>{BRAND}</b><small>{TAGLINE}</small></div></div>'
        '<div class="nav-eyebrow">WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.markdown(
        f'<div class="ds-chip"><b>&#9679; Superstore dataset</b><br>'
        f'{len(df):,} rows &middot; {df["order_date"].dt.year.min()}&ndash;{df["order_date"].dt.year.max()}</div>',
        unsafe_allow_html=True,
    )

min_d, max_d = df["order_date"].min().date(), df["order_date"].max().date()
bar_l, bar_m, bar_r = st.columns([5, 2.4, 1], vertical_alignment="center")
bar_l.markdown(f'<div class="crumb">Analytics &nbsp;&rsaquo;&nbsp; <b>{page}</b></div>', unsafe_allow_html=True)
date_range = bar_m.date_input("Order date range", (min_d, max_d), min_value=min_d, max_value=max_d,
                              label_visibility="collapsed")
export_slot = bar_r.empty()

all_regions, all_segments = sorted(df["region"].unique()), sorted(df["segment"].unique())
all_categories, all_ship = sorted(df["category"].unique()), sorted(df["ship_mode"].unique())

with st.expander("Filters"):
    f1, f2, f3 = st.columns(3)
    regions = f1.multiselect("Region", all_regions, default=all_regions)
    segments = f2.multiselect("Customer segment", all_segments, default=all_segments)
    categories = f3.multiselect("Category", all_categories, default=all_categories)
    g1, g2, g3 = st.columns(3)
    ship_modes = g1.multiselect("Ship mode", all_ship, default=all_ship)
    top_n = g2.slider("Top N (products, customers, states)", 5, 20, 10)
    horizon = g3.slider("Forecast horizon (months)", 3, 12, 6)

start, end = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else (min_d, max_d)

base_mask = (
    df["region"].isin(regions) & df["segment"].isin(segments)
    & df["category"].isin(categories) & df["ship_mode"].isin(ship_modes)
)
date_mask = (df["order_date"].dt.date >= start) & (df["order_date"].dt.date <= end)
filtered = df[base_mask & date_mask]

page_header(page)
st.caption(f"{start:%d %b %Y} to {end:%d %b %Y}  |  {len(filtered):,} order lines")

if filtered.empty:
    st.warning("No data for these filters. Select at least one option in each filter.")
    st.stop()

export_cols = ["order_id", "order_date", "region", "state", "segment", "category", "sub_category",
               "product_name", "sales", "quantity", "discount", "profit"]
export_slot.download_button("Export", filtered[export_cols].to_csv(index=False).encode("utf-8"),
                            "superstore_filtered.csv", "text/csv", type="primary")

# ============================================================== shared numbers
cur = totals(filtered)
latest_year = int(filtered["year"].max())
cur_year = totals(df[base_mask & (df["year"] == latest_year)])
prev_df = df[base_mask & (df["year"] == latest_year - 1)]
prev_year = totals(prev_df) if not prev_df.empty else None


def delta(key):
    return pct_change(cur_year[key], prev_year[key]) if prev_year else None


prod_sales = filtered.groupby("product_name")["sales"].sum().sort_values(ascending=False)

# ================================================================== OVERVIEW
if page == "Overview":
    m_sales = monthly_series(filtered, "sales").tolist()
    m_profit = monthly_series(filtered, "profit").tolist()
    m_orders = filtered.groupby("month")["order_id"].nunique().tolist()

    k = st.columns(6)
    k[0].metric("Total sales", money(cur["sales"]), delta("sales"), border=True, chart_data=m_sales, chart_type="area")
    k[1].metric("Total profit", money(cur["profit"]), delta("profit"), border=True, chart_data=m_profit, chart_type="area")
    k[2].metric("Profit margin", f"{cur['margin']:.1%}", border=True)
    k[3].metric("Orders", f"{cur['orders']:,}", delta("orders"), border=True, chart_data=m_orders, chart_type="bar")
    k[4].metric("Customers", f"{cur['customers']:,}", border=True)
    k[5].metric("Avg. order value", money(cur["aov"]), border=True)
    st.caption(f"Arrows compare {latest_year} with {latest_year - 1} using the same filters, when both years have data.")

    # ---- key insights (rule-based)
    items = []
    reg = filtered.groupby("region")[["sales", "profit"]].sum()
    reg["margin"] = reg["profit"] / reg["sales"]
    if len(reg) > 1:
        items.append(("&#8599;", "indigo",
                      f"**{reg['sales'].idxmax()}** has the highest sales ({reg['sales'].max():,.0f}), while "
                      f"**{reg['margin'].idxmax()}** has the best profit margin ({reg['margin'].max():.1%}) and "
                      f"**{reg['margin'].idxmin()}** the weakest ({reg['margin'].min():.1%})."))
    sub_p = filtered.groupby("sub_category")["profit"].sum()
    losing = sub_p[sub_p < 0].sort_values()
    if len(losing):
        items.append(("&#8600;", "red", "Loss-making sub-categories: "
                      + ", ".join(f"**{n}** ({v:,.0f})" for n, v in losing.items()) + "."))
    else:
        items.append(("&#10003;", "green", "No sub-category is loss-making in this selection."))
    hi, lo = filtered[filtered["discount"] > 0.2], filtered[filtered["discount"] <= 0.2]
    if len(hi) and len(lo):
        items.append(("%", "red",
                      f"Order lines with a discount above 20% average **{hi['profit'].mean():,.1f}** profit, "
                      f"versus **{lo['profit'].mean():,.1f}** for lines at 20% or less."))
    ms = monthly_series(filtered, "sales")
    items.append(("&#9647;", "green", f"Best month: **{ms.idxmax():%B %Y}** with sales of {ms.max():,.0f}."))
    cum = prod_sales.cumsum() / prod_sales.sum()
    n80 = int((cum < 0.8).sum() + 1)
    items.append(("&#9684;", "indigo",
                  f"**{n80 / len(prod_sales):.0%}** of products ({n80:,} of {len(prod_sales):,}) generate 80% of sales."))

    def bold(s):
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)

    insight_html = "".join(
        f'<div class="insight"><div class="chip {cls}">{icon}</div><div class="txt">{bold(text)}</div></div>'
        for icon, cls, text in items
    )

    # ---- row: monthly trend (latest year vs previous year) + key insights
    left, right = st.columns([2, 1])
    mnames = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    def by_month(y):
        s = filtered[filtered["year"] == y].groupby(filtered["order_date"].dt.month)["sales"].sum()
        return s.reindex(range(1, 13))

    fig = go.Figure()
    if (latest_year - 1) in filtered["year"].values:
        fig.add_trace(go.Scatter(x=mnames, y=by_month(latest_year - 1), name=f"{latest_year - 1} sales",
                                 line=dict(color="#a3a9c2", dash="dash", width=2)))
    cs = by_month(latest_year)
    fig.add_trace(go.Scatter(x=mnames, y=cs, name=f"{latest_year} sales", line=dict(color=BLUE, width=3),
                             fill="tozeroy", fillcolor="rgba(78,70,217,0.08)"))
    if cs.notna().any():
        fig.add_trace(go.Scatter(x=[mnames[int(cs.idxmax()) - 1]], y=[cs.max()], mode="markers",
                                 marker=dict(color=BLUE, size=11), showlegend=False, hoverinfo="skip"))
    fig.update_layout(title="Monthly sales trend", height=430, yaxis_tickprefix="$", yaxis_tickformat=",.0f")
    with left:
        plot(fig)
    with right:
        st.markdown(
            '<div class="card"><h3>Key insights</h3>'
            '<div class="muted">Rule-based observations from the current filters</div>'
            f'{insight_html}</div>', unsafe_allow_html=True)

    # ---- row: category performance + Ask Superstore (planned)
    left, right = st.columns([2, 1])
    cat = filtered.groupby("category").agg(sales=("sales", "sum"), profit=("profit", "sum")).sort_values(
        "sales", ascending=False)
    cat["margin"] = cat["profit"] / cat["sales"]
    rows = "".join(
        f"<tr><td><b>{n}</b></td><td>{money(r['sales'])}</td><td>{money(r['profit'])}</td><td>{r['margin']:.1%}</td></tr>"
        for n, r in cat.iterrows()
    )
    with left:
        st.markdown(
            '<div class="card"><h3>Category performance</h3>'
            '<div class="muted">Sales and profit shown separately</div>'
            '<table class="tbl"><thead><tr><th>Category</th><th>Sales</th><th>Profit</th><th>Margin</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)
    with right:
        st.markdown(
            '<div class="card ask"><div class="head"><span class="chip indigo">&#10022;</span><h3>Ask Superstore</h3>'
            '<span class="badge">PLANNED</span></div>'
            '<div class="muted">A future space to ask questions in plain language and see the metrics behind each answer.</div>'
            '<div class="fake">e.g. What changed in Q4 sales?</div>'
            '<div class="tiny">Not available yet.</div></div>', unsafe_allow_html=True)

    st.write("")
    # ---- trend with anomaly detection (kept from the original dashboard)
    monthly = ms.rename("sales").reset_index().rename(columns={"index": "month"})
    monthly["avg3"] = monthly["sales"].rolling(3).mean()
    std = monthly["sales"].std()
    monthly["z"] = (monthly["sales"] - monthly["sales"].mean()) / std if std else 0
    fig = px.line(monthly, x="month", y=["sales", "avg3"], markers=True,
                  title="Monthly sales, 3-month average, and unusual months",
                  labels={"value": "Sales", "month": "", "variable": ""},
                  color_discrete_sequence=[BLUE, AMBER])
    out = monthly[monthly["z"].abs() > 2]
    if not out.empty:
        fig.add_trace(go.Scatter(x=out["month"], y=out["sales"], mode="markers", name="Unusual month",
                                 marker=dict(color=RED, size=14, symbol="circle-open", line=dict(width=3))))
    plot(fig)
    st.caption("Red circles mark months more than 2 standard deviations from the average (possible spikes or dips).")

    c1, c2 = st.columns(2)
    with c1:
        yearly = filtered.groupby("year")[["sales", "profit"]].sum().reset_index()
        yearly["year"] = yearly["year"].astype(str)
        plot(px.bar(yearly, x="year", y=["sales", "profit"], barmode="group",
                    title="Sales and profit by year", color_discrete_sequence=[BLUE, GREEN],
                    labels={"value": "Amount", "year": "", "variable": ""}))
    with c2:
        dow = filtered.assign(day=filtered["order_date"].dt.day_name())
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dd = dow.groupby("day")["sales"].sum().reindex(order).reset_index()
        plot(px.bar(dd, x="day", y="sales", title="Sales by day of week",
                    color_discrete_sequence=[BLUE], labels={"day": ""}))
    st.markdown('<div class="tiny">SALESLENS &nbsp;/&nbsp; Figures come from the Superstore sample dataset.</div>',
                unsafe_allow_html=True)


# ================================================================= PRODUCTS
if page == "Products":
    tm = filtered.groupby(["category", "sub_category"]).agg(
        sales=("sales", "sum"), profit=("profit", "sum")).reset_index()
    tm["margin"] = tm["profit"] / tm["sales"]
    fig = px.treemap(tm, path=[px.Constant("All"), "category", "sub_category"], values="sales",
                     color="margin", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                     title="Treemap: box size = sales, colour = profit margin (red = low)")
    plot(fig)

    c1, c2 = st.columns(2)
    with c1:
        top = filtered.groupby("product_name")["sales"].sum().nlargest(top_n).sort_values().reset_index()
        plot(px.bar(top, x="sales", y="product_name", orientation="h",
                               title=f"Top {top_n} products by sales", labels={"product_name": ""},
                               color_discrete_sequence=[BLUE]))
    with c2:
        pareto = prod_sales.reset_index()
        pareto["pct_of_products"] = np.arange(1, len(pareto) + 1) / len(pareto)
        pareto["cum_sales"] = pareto["sales"].cumsum() / pareto["sales"].sum()
        fig = px.area(pareto, x="pct_of_products", y="cum_sales",
                      title="Pareto curve: cumulative share of sales",
                      labels={"pct_of_products": "Share of products", "cum_sales": "Share of sales"})
        fig.add_hline(y=0.8, line_dash="dash", line_color=RED)
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        plot(fig)

    st.subheader(f"Top {top_n} loss-making products")
    losers = filtered.groupby("product_name").agg(
        sales=("sales", "sum"), profit=("profit", "sum"), avg_discount=("discount", "mean")
    ).nsmallest(top_n, "profit").reset_index()
    losers["avg_discount"] = losers["avg_discount"].map("{:.0%}".format)
    st.dataframe(losers, hide_index=True)

# ================================================================ GEOGRAPHY
if page == "Sales":
    metric = st.radio("Map metric", ["sales", "profit"], horizontal=True)
    geo = filtered.dropna(subset=["state_code"]).groupby(["state", "state_code"]).agg(
        sales=("sales", "sum"), profit=("profit", "sum")).reset_index()
    if geo.empty:
        st.info("No US state data found to draw the map.")
    else:
        fig = px.choropleth(geo, locations="state_code", locationmode="USA-states", scope="usa",
                            color=metric, hover_name="state",
                            color_continuous_scale="RdYlGn" if metric == "profit" else INDIGO_SCALE,
                            color_continuous_midpoint=0 if metric == "profit" else None,
                            title=f"{metric.title()} by state")
        plot(fig)

    c1, c2 = st.columns(2)
    with c1:
        heat = filtered.pivot_table(index="sub_category", columns="region", values="profit", aggfunc="sum")
        plot(px.imshow(heat, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
                                  color_continuous_midpoint=0, title="Profit heatmap: sub-category x region"))
    with c2:
        states = filtered.groupby("state")["profit"].sum().sort_values()
        worst = states.head(min(top_n, len(states))).reset_index()
        plot(px.bar(worst, x="profit", y="state", orientation="h",
                               title=f"{len(worst)} weakest states by profit", labels={"state": ""},
                               color_discrete_sequence=[RED]))

# =============================================================== CUSTOMERS
if page == "Customers":
    st.write("**RFM analysis** scores each customer on Recency (how recently they bought), "
             "Frequency (how many orders) and Monetary value (how much they spent).")
    rfm = rfm_table(filtered)
    if rfm is None:
        st.info("Not enough customers in this selection for RFM analysis (need at least 8).")
    else:
        seg_order = ["Champions", "Loyal", "Promising", "At risk"]
        summary = rfm.groupby("segment").agg(
            customers=("customer_id", "count"), avg_recency_days=("recency", "mean"),
            avg_orders=("frequency", "mean"), total_sales=("monetary", "sum")).reindex(seg_order).reset_index()
        c1, c2 = st.columns(2)
        with c1:
            plot(px.bar(summary, x="segment", y="customers", color="segment",
                                   title="Customers per RFM segment",
                                   color_discrete_map={"Champions": GREEN, "Loyal": BLUE,
                                                       "Promising": AMBER, "At risk": RED}))
        with c2:
            plot(px.scatter(rfm, x="recency", y="monetary", size="frequency", color="segment",
                                       hover_name="customer_name", opacity=0.6,
                                       title="Recency vs spend (bubble size = orders)",
                                       labels={"recency": "Days since last order", "monetary": "Total spend"}))
        st.dataframe(summary.round(1), hide_index=True)
        pick = st.selectbox("Show customers in segment", seg_order)
        st.dataframe(rfm[rfm["segment"] == pick].sort_values("monetary", ascending=False)
                     [["customer_name", "recency", "frequency", "monetary"]].head(50), hide_index=True)

# ================================================================= FORECAST
if page == "Intelligence":
    st.subheader("Sales forecast")
    full = monthly_series(filtered, "sales")
    fc = forecast_sales(full, horizon)
    if fc is None:
        st.info("The forecast needs at least 24 months of data. Widen the date range.")
    else:
        hist = full.reset_index()
        hist.columns = ["month", "sales"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["month"], y=hist["sales"], name="Actual", line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=fc["month"], y=fc["high"], line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc["month"], y=fc["low"], fill="tonexty", line=dict(width=0),
                                 fillcolor="rgba(245,158,11,0.2)", name="90% range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc["month"], y=fc["forecast"], name="Forecast",
                                 line=dict(color=AMBER, dash="dash")))
        fig.update_layout(title=f"Sales forecast for the next {horizon} months")
        plot(fig)
        c1, c2 = st.columns(2)
        c1.metric("Forecast total", f"{fc['forecast'].sum():,.0f}", border=True)
        last = full.tail(horizon).sum()
        c2.metric(f"vs last {horizon} months", pct_change(fc["forecast"].sum(), last) or "n/a", border=True)
        st.caption("Method: linear trend plus month-of-year seasonality fitted with least squares. "
                   "It is a simple baseline model, not a guarantee. Mention this in your README.")
        st.dataframe(fc.assign(month=fc["month"].dt.strftime("%b %Y")).round(0), hide_index=True)

# ================================================================ DISCOUNTS
if page == "Intelligence":
    st.subheader("Discount impact")
    d = filtered.copy()
    d["band"] = pd.cut(d["discount"], bins=[-0.01, 0, 0.1, 0.2, 0.3, 0.5, 1.0],
                       labels=["0%", "1-10%", "11-20%", "21-30%", "31-50%", "50%+"])
    band = d.groupby("band", observed=True).agg(avg_profit=("profit", "mean"), lines=("profit", "size")).reset_index()
    band["result"] = np.where(band["avg_profit"] >= 0, "Profit", "Loss")
    c1, c2 = st.columns(2)
    with c1:
        plot(px.bar(band, x="band", y="avg_profit", color="result",
                               color_discrete_map={"Profit": GREEN, "Loss": RED},
                               title="Average profit per order line by discount level",
                               labels={"band": "Discount", "avg_profit": "Avg profit", "result": ""}))
    with c2:
        cat_band = d.pivot_table(index="category", columns="band", values="profit", aggfunc="mean", observed=True)
        plot(px.imshow(cat_band, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
                                  color_continuous_midpoint=0, title="Avg profit: category x discount level"))
    sample = d.sample(min(len(d), 3000), random_state=1)
    plot(px.scatter(sample, x="discount", y="profit", color="category", opacity=0.5,
                               title="Discount vs profit (sample of order lines)"))

# ===================================================================== DATA
if page == "Data & Quality":
    cols = ["order_id", "order_date", "region", "state", "segment", "category", "sub_category",
            "product_name", "sales", "quantity", "discount", "profit"]
    st.dataframe(filtered[cols].sort_values("order_date", ascending=False), hide_index=True)
    st.download_button("Download filtered data as CSV", filtered[cols].to_csv(index=False).encode("utf-8"),
                       file_name="superstore_filtered.csv", mime="text/csv")