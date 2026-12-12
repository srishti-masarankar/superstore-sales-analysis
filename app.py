"""Superstore Sales Analytics Dashboard (advanced)

Features: KPIs with sparklines and YoY change, auto-generated insights,
anomaly detection, US map, treemap, heatmap, Pareto (80/20) analysis,
RFM customer segmentation, 6-12 month sales forecast, discount analysis,
and CSV download.

Run from the project root:
    streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_PATH = Path("data/Sample - Superstore.csv")
GREEN, RED, BLUE, AMBER = "#2e9e6b", "#d64545", "#3b82f6", "#f59e0b"

st.set_page_config(page_title="Superstore Analytics", page_icon="📊", layout="wide")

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


# ================================================================== sidebar
df = load_data()

st.sidebar.title("📊 Filters")
min_d, max_d = df["order_date"].min().date(), df["order_date"].max().date()
date_range = st.sidebar.date_input("Order date range", (min_d, max_d), min_value=min_d, max_value=max_d)

all_regions, all_segments = sorted(df["region"].unique()), sorted(df["segment"].unique())
all_categories, all_ship = sorted(df["category"].unique()), sorted(df["ship_mode"].unique())

regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)
segments = st.sidebar.multiselect("Customer segment", all_segments, default=all_segments)
categories = st.sidebar.multiselect("Category", all_categories, default=all_categories)
ship_modes = st.sidebar.multiselect("Ship mode", all_ship, default=all_ship)
top_n = st.sidebar.slider("Top N (products, customers, states)", 5, 20, 10)
horizon = st.sidebar.slider("Forecast horizon (months)", 3, 12, 6)

start, end = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else (min_d, max_d)

base_mask = (
    df["region"].isin(regions) & df["segment"].isin(segments)
    & df["category"].isin(categories) & df["ship_mode"].isin(ship_modes)
)
date_mask = (df["order_date"].dt.date >= start) & (df["order_date"].dt.date <= end)
filtered = df[base_mask & date_mask]

st.title("📊 Superstore Sales Analytics")
st.caption(f"{start:%d %b %Y} to {end:%d %b %Y}  |  {len(filtered):,} order lines")

if filtered.empty:
    st.warning("No data for these filters. Select at least one option in each filter.")
    st.stop()

# ============================================================== KPI section
cur = totals(filtered)
latest_year = int(filtered["year"].max())
cur_year = totals(df[base_mask & (df["year"] == latest_year)])
prev_df = df[base_mask & (df["year"] == latest_year - 1)]
prev_year = totals(prev_df) if not prev_df.empty else None


def delta(key):
    return pct_change(cur_year[key], prev_year[key]) if prev_year else None


m_sales = monthly_series(filtered, "sales").tolist()
m_profit = monthly_series(filtered, "profit").tolist()
m_orders = filtered.groupby("month")["order_id"].nunique().tolist()

k = st.columns(6)
k[0].metric("Sales", f"{cur['sales']:,.0f}", delta("sales"), border=True, chart_data=m_sales, chart_type="area")
k[1].metric("Profit", f"{cur['profit']:,.0f}", delta("profit"), border=True, chart_data=m_profit, chart_type="area")
k[2].metric("Profit margin", f"{cur['margin']:.1%}", border=True)
k[3].metric("Orders", f"{cur['orders']:,}", delta("orders"), border=True, chart_data=m_orders, chart_type="bar")
k[4].metric("Customers", f"{cur['customers']:,}", border=True)
k[5].metric("Avg order value", f"{cur['aov']:,.0f}", border=True)
st.caption(f"Arrows compare {latest_year} with {latest_year - 1} using the same filters, when both years have data.")

tabs = st.tabs(["Summary", "Products", "Geography", "Customers (RFM)", "Forecast", "Discounts", "Data"])

# ================================================================== SUMMARY
with tabs[0]:
    # ---- auto insights
    st.subheader("Auto-generated insights")
    bullets = []
    reg = filtered.groupby("region")[["sales", "profit"]].sum()
    reg["margin"] = reg["profit"] / reg["sales"]
    if len(reg) > 1:
        bullets.append(
            f"**{reg['sales'].idxmax()}** has the highest sales ({reg['sales'].max():,.0f}), while "
            f"**{reg['margin'].idxmax()}** has the best profit margin ({reg['margin'].max():.1%}) and "
            f"**{reg['margin'].idxmin()}** the weakest ({reg['margin'].min():.1%})."
        )
    sub_p = filtered.groupby("sub_category")["profit"].sum()
    losing = sub_p[sub_p < 0].sort_values()
    if len(losing):
        bullets.append(
            "Loss-making sub-categories: " + ", ".join(f"**{n}** ({v:,.0f})" for n, v in losing.items()) + "."
        )
    else:
        bullets.append("No sub-category is loss-making in this selection.")
    hi, lo = filtered[filtered["discount"] > 0.2], filtered[filtered["discount"] <= 0.2]
    if len(hi) and len(lo):
        bullets.append(
            f"Order lines with a discount above 20% average **{hi['profit'].mean():,.1f}** profit, "
            f"versus **{lo['profit'].mean():,.1f}** for lines at 20% or less."
        )
    ms = monthly_series(filtered, "sales")
    bullets.append(f"Best month: **{ms.idxmax():%B %Y}** with sales of {ms.max():,.0f}.")
    prod_sales = filtered.groupby("product_name")["sales"].sum().sort_values(ascending=False)
    cum = prod_sales.cumsum() / prod_sales.sum()
    n80 = int((cum < 0.8).sum() + 1)
    bullets.append(
        f"**{n80 / len(prod_sales):.0%}** of products ({n80:,} of {len(prod_sales):,}) generate 80% of sales."
    )
    for b in bullets:
        st.markdown(f"- {b}")

    # ---- trend with anomaly detection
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
    st.plotly_chart(fig)
    st.caption("Red circles mark months more than 2 standard deviations from the average (possible spikes or dips).")

    c1, c2 = st.columns(2)
    with c1:
        yearly = filtered.groupby("year")[["sales", "profit"]].sum().reset_index()
        yearly["year"] = yearly["year"].astype(str)
        st.plotly_chart(px.bar(yearly, x="year", y=["sales", "profit"], barmode="group",
                               title="Sales and profit by year", color_discrete_sequence=[BLUE, GREEN],
                               labels={"value": "Amount", "year": "", "variable": ""}))
    with c2:
        dow = filtered.assign(day=filtered["order_date"].dt.day_name())
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dd = dow.groupby("day")["sales"].sum().reindex(order).reset_index()
        st.plotly_chart(px.bar(dd, x="day", y="sales", title="Sales by day of week",
                               color_discrete_sequence=[BLUE], labels={"day": ""}))

# ================================================================= PRODUCTS
with tabs[1]:
    tm = filtered.groupby(["category", "sub_category"]).agg(
        sales=("sales", "sum"), profit=("profit", "sum")).reset_index()
    tm["margin"] = tm["profit"] / tm["sales"]
    fig = px.treemap(tm, path=[px.Constant("All"), "category", "sub_category"], values="sales",
                     color="margin", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                     title="Treemap: box size = sales, colour = profit margin (red = low)")
    st.plotly_chart(fig)

    c1, c2 = st.columns(2)
    with c1:
        top = filtered.groupby("product_name")["sales"].sum().nlargest(top_n).sort_values().reset_index()
        st.plotly_chart(px.bar(top, x="sales", y="product_name", orientation="h",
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
        st.plotly_chart(fig)

    st.subheader(f"Top {top_n} loss-making products")
    losers = filtered.groupby("product_name").agg(
        sales=("sales", "sum"), profit=("profit", "sum"), avg_discount=("discount", "mean")
    ).nsmallest(top_n, "profit").reset_index()
    losers["avg_discount"] = losers["avg_discount"].map("{:.0%}".format)
    st.dataframe(losers, hide_index=True)

# ================================================================ GEOGRAPHY
with tabs[2]:
    metric = st.radio("Map metric", ["sales", "profit"], horizontal=True)
    geo = filtered.dropna(subset=["state_code"]).groupby(["state", "state_code"]).agg(
        sales=("sales", "sum"), profit=("profit", "sum")).reset_index()
    if geo.empty:
        st.info("No US state data found to draw the map.")
    else:
        fig = px.choropleth(geo, locations="state_code", locationmode="USA-states", scope="usa",
                            color=metric, hover_name="state",
                            color_continuous_scale="RdYlGn" if metric == "profit" else "Blues",
                            color_continuous_midpoint=0 if metric == "profit" else None,
                            title=f"{metric.title()} by state")
        st.plotly_chart(fig)

    c1, c2 = st.columns(2)
    with c1:
        heat = filtered.pivot_table(index="sub_category", columns="region", values="profit", aggfunc="sum")
        st.plotly_chart(px.imshow(heat, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
                                  color_continuous_midpoint=0, title="Profit heatmap: sub-category x region"))
    with c2:
        states = filtered.groupby("state")["profit"].sum().sort_values()
        worst = states.head(min(top_n, len(states))).reset_index()
        st.plotly_chart(px.bar(worst, x="profit", y="state", orientation="h",
                               title=f"{len(worst)} weakest states by profit", labels={"state": ""},
                               color_discrete_sequence=[RED]))

# =============================================================== CUSTOMERS
with tabs[3]:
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
            st.plotly_chart(px.bar(summary, x="segment", y="customers", color="segment",
                                   title="Customers per RFM segment",
                                   color_discrete_map={"Champions": GREEN, "Loyal": BLUE,
                                                       "Promising": AMBER, "At risk": RED}))
        with c2:
            st.plotly_chart(px.scatter(rfm, x="recency", y="monetary", size="frequency", color="segment",
                                       hover_name="customer_name", opacity=0.6,
                                       title="Recency vs spend (bubble size = orders)",
                                       labels={"recency": "Days since last order", "monetary": "Total spend"}))
        st.dataframe(summary.round(1), hide_index=True)
        pick = st.selectbox("Show customers in segment", seg_order)
        st.dataframe(rfm[rfm["segment"] == pick].sort_values("monetary", ascending=False)
                     [["customer_name", "recency", "frequency", "monetary"]].head(50), hide_index=True)

# ================================================================= FORECAST
with tabs[4]:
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
        st.plotly_chart(fig)
        c1, c2 = st.columns(2)
        c1.metric("Forecast total", f"{fc['forecast'].sum():,.0f}", border=True)
        last = full.tail(horizon).sum()
        c2.metric(f"vs last {horizon} months", pct_change(fc["forecast"].sum(), last) or "n/a", border=True)
        st.caption("Method: linear trend plus month-of-year seasonality fitted with least squares. "
                   "It is a simple baseline model, not a guarantee. Mention this in your README.")
        st.dataframe(fc.assign(month=fc["month"].dt.strftime("%b %Y")).round(0), hide_index=True)

# ================================================================ DISCOUNTS
with tabs[5]:
    d = filtered.copy()
    d["band"] = pd.cut(d["discount"], bins=[-0.01, 0, 0.1, 0.2, 0.3, 0.5, 1.0],
                       labels=["0%", "1-10%", "11-20%", "21-30%", "31-50%", "50%+"])
    band = d.groupby("band", observed=True).agg(avg_profit=("profit", "mean"), lines=("profit", "size")).reset_index()
    band["result"] = np.where(band["avg_profit"] >= 0, "Profit", "Loss")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.bar(band, x="band", y="avg_profit", color="result",
                               color_discrete_map={"Profit": GREEN, "Loss": RED},
                               title="Average profit per order line by discount level",
                               labels={"band": "Discount", "avg_profit": "Avg profit", "result": ""}))
    with c2:
        cat_band = d.pivot_table(index="category", columns="band", values="profit", aggfunc="mean", observed=True)
        st.plotly_chart(px.imshow(cat_band, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
                                  color_continuous_midpoint=0, title="Avg profit: category x discount level"))
    sample = d.sample(min(len(d), 3000), random_state=1)
    st.plotly_chart(px.scatter(sample, x="discount", y="profit", color="category", opacity=0.5,
                               title="Discount vs profit (sample of order lines)"))

# ===================================================================== DATA
with tabs[6]:
    cols = ["order_id", "order_date", "region", "state", "segment", "category", "sub_category",
            "product_name", "sales", "quantity", "discount", "profit"]
    st.dataframe(filtered[cols].sort_values("order_date", ascending=False), hide_index=True)
    st.download_button("Download filtered data as CSV", filtered[cols].to_csv(index=False).encode("utf-8"),
                       file_name="superstore_filtered.csv", mime="text/csv")