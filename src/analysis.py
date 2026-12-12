"""Superstore Sales Analysis
Cleans the data, finds top products/regions, and tracks monthly trends.

Run from the project root:
    python src/analysis.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = Path("data/Sample - Superstore.csv")
IMG_DIR = Path("images")
IMG_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


# ---------- 1. LOAD & CLEAN ----------
def load_and_clean(path: Path) -> pd.DataFrame:
    # The Kaggle Superstore file usually needs latin-1 encoding
    df = pd.read_csv(path, encoding="latin-1")

    # Tidy column names: "Order Date" -> "order_date"
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("-", "_")

    df = df.drop_duplicates()
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["ship_date"] = pd.to_datetime(df["ship_date"])

    # Helpful new columns
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    df["profit_margin"] = df["profit"] / df["sales"]
    df["ship_days"] = (df["ship_date"] - df["order_date"]).dt.days

    print("Rows, columns:", df.shape)
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])
    return df


# ---------- 2. ANALYSIS + CHARTS ----------
def save(fig_name: str) -> None:
    plt.tight_layout()
    plt.savefig(IMG_DIR / fig_name, dpi=150)
    plt.close()


def kpis(df: pd.DataFrame) -> None:
    print("\n=== KEY NUMBERS ===")
    print(f"Total sales : {df['sales'].sum():,.0f}")
    print(f"Total profit: {df['profit'].sum():,.0f}")
    print(f"Orders      : {df['order_id'].nunique():,}")
    print(f"Customers   : {df['customer_id'].nunique():,}")
    print(f"Avg margin  : {df['profit'].sum() / df['sales'].sum():.1%}")


def top_products(df: pd.DataFrame, n: int = 10) -> None:
    top = df.groupby("product_name")["sales"].sum().nlargest(n).sort_values()
    top.plot(kind="barh", figsize=(9, 5), color="steelblue")
    plt.title(f"Top {n} Products by Sales")
    plt.xlabel("Sales")
    save("top_products.png")


def region_performance(df: pd.DataFrame) -> None:
    region = df.groupby("region")[["sales", "profit"]].sum().sort_values("sales", ascending=False)
    region.plot(kind="bar", figsize=(8, 5))
    plt.title("Sales and Profit by Region")
    plt.xticks(rotation=0)
    save("region_performance.png")


def category_performance(df: pd.DataFrame) -> None:
    sub = df.groupby("sub_category")["profit"].sum().sort_values()
    colors = ["tomato" if v < 0 else "seagreen" for v in sub]
    sub.plot(kind="barh", figsize=(9, 6), color=colors)
    plt.title("Profit by Sub-Category (red = loss-making)")
    save("subcategory_profit.png")


def monthly_trend(df: pd.DataFrame) -> None:
    monthly = df.groupby("month")["sales"].sum()
    plt.figure(figsize=(11, 5))
    plt.plot(monthly.index, monthly.values, marker="o", label="Monthly sales")
    plt.plot(monthly.index, monthly.rolling(3).mean(), linestyle="--", label="3-month average")
    plt.title("Monthly Sales Trend")
    plt.legend()
    save("monthly_trend.png")


def discount_vs_profit(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="discount", y="profit", alpha=0.4)
    plt.title("Discount vs Profit")
    save("discount_vs_profit.png")


def segment_share(df: pd.DataFrame) -> None:
    seg = df.groupby("segment")["sales"].sum()
    seg.plot(kind="pie", autopct="%1.1f%%", figsize=(6, 6))
    plt.ylabel("")
    plt.title("Sales Share by Customer Segment")
    save("segment_share.png")


def main() -> None:
    df = load_and_clean(DATA_PATH)
    kpis(df)
    top_products(df)
    region_performance(df)
    category_performance(df)
    monthly_trend(df)
    discount_vs_profit(df)
    segment_share(df)
    print(f"\nCharts saved in: {IMG_DIR.resolve()}")


if __name__ == "__main__":
    main()