# Superstore Sales Analytics

An interactive sales analytics dashboard built with Python and Streamlit. It analyzes 9,994 order lines from the Superstore dataset (January 2014 to December 2017) and turns them into KPIs, charts and automatically generated business insights.

![Dashboard](screenshots/dashboard.png)

## Features

- **Filters:** order date range, region, customer segment, category, ship mode and Top N
- **KPI cards:** sales, profit, profit margin, orders, customers and average order value, with year-over-year change
- **Auto-generated insights:** best region, loss-making sub-categories, discount impact and best month
- **7 tabs:** Summary, Products, Geography, Customers (RFM), Forecast, Discounts and Data

## Key Insights

- **West** has the highest sales (725,458) and the best profit margin (14.9%), while **Central** has the weakest margin (7.9%).
- **Tables** (-17,725), **Bookcases** (-3,473) and **Supplies** (-1,189) are loss-making sub-categories.
- Order lines with a discount above 20% average **-97.2 profit**, compared with **49.0** for lines at 20% or less.
- **November 2017** was the best month, with sales of 118,448.
- **23% of products** (420 of 1,850) generate 80% of sales.

## Tech Stack

- Python
- pandas and NumPy for data cleaning and analysis
- Plotly for interactive charts
- Streamlit for the dashboard
- matplotlib and seaborn for exploratory analysis

## How to Run

1. Clone the repository:
   ```
   git clone https://github.com/srishti-masarankar/superstore-sales-analysis.git
   cd superstore-sales-analysis
   ```
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Start the dashboard:
   ```
   streamlit run app.py
   ```
4. Open `http://localhost:8501` in your browser.

## Project Structure

```
superstore-sales-analysis/
├── app.py              # Streamlit dashboard
├── requirements.txt    # Python libraries
├── screenshots/
│   └── dashboard.png   # Dashboard preview
└── .gitignore
```

## Author

**Srishti Masarankar**
GitHub: [srishti-masarankar](https://github.com/srishti-masarankar)
