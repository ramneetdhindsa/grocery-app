import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# 1. Sample data (name, category, stock, reorder level, price, average daily sales)
products = pd.DataFrame([
    ["Organic Bananas", "Produce", 500, 100, 1.99, 40],
    ["Whole Milk (1L)", "Dairy", 12, 25, 3.50, 18],
    ["Chicken Breasts", "Meat", 30, 15, 7.99, 9],
    ["Rice (1kg)", "Pantry", 20, 30, 2.25, 12],
    ["Fresh Salmon", "Seafood", 0, 10, 15.50, 4],
    ["Bottled Water", "Beverages", 750, 200, 0.80, 60]],
    columns=["Product", "Category", "Stock", "Reorder Level", "Price", "Avg Sales"])

# 2. Create 30 days of sample sales history
rng = np.random.default_rng(1)
days = np.arange(1, 31)
history = {p.Product: rng.poisson(p["Avg Sales"], 30) for _, p in products.iterrows()}


# 3. Model: linear regression (a straight trend line through past sales)
def forecast(sales, ahead=7):
    x = np.arange(1, len(sales) + 1)
    slope, intercept = np.polyfit(x, sales, 1)
    future = np.arange(len(sales) + 1, len(sales) + ahead + 1)
    return np.maximum(slope * future + intercept, 0)


def stock_status(row):
    if row["Stock"] == 0:
        return "Out of Stock"
    if row["Stock"] <= row["Reorder Level"]:
        return "Low Stock"
    return "In Stock"


# 4. Predictions, recommendations and evaluation
products["Status"] = products.apply(stock_status, axis=1)
products["Predicted (7 days)"] = [round(forecast(history[n]).sum()) for n in products["Product"]]
products["Order Qty"] = (products["Predicted (7 days)"] + products["Reorder Level"]
                         - products["Stock"]).clip(lower=0)

# Train on days 1-23, test on days 24-30
actual = np.array([history[n][23:] for n in products["Product"]])
predicted = np.array([forecast(history[n][:23]) for n in products["Product"]])
error = np.abs(actual - predicted).sum() / actual.sum() * 100

# 5. App screen
st.title("AI Grocery Shop Inventory Management")
page = st.sidebar.radio("Menu", ["Dashboard", "Inventory", "Demand Forecast"])

if page == "Dashboard":
    sales_today = sum(history[r.Product][-1] * r.Price for r in products.itertuples())
    a, b, c = st.columns(3)
    a.metric("Sales (latest day)", f"${sales_today:,.2f}")
    b.metric("Low / Out of Stock", int((products["Status"] != "In Stock").sum()))
    c.metric("Forecast Accuracy", f"{100 - error:.1f}%")
    for r in products[products["Status"] != "In Stock"].itertuples():
        st.warning(f"{r.Product}: {r.Status} ({r.Stock} left)")

elif page == "Inventory":
    search = st.text_input("Search items")
    shown = products[products["Product"].str.contains(search, case=False, regex=False)]
    st.dataframe(shown[["Product", "Category", "Stock", "Reorder Level", "Price", "Status"]],
                 hide_index=True)

else:
    name = st.selectbox("Select product", products["Product"])
    fig, ax = plt.subplots()
    ax.plot(days, history[name], label="Past sales")
    ax.plot(np.arange(31, 38), forecast(history[name]), "--", label="Predicted")
    ax.set_xlabel("Day")
    ax.set_ylabel("Units sold")
    ax.legend()
    st.pyplot(fig)
    st.subheader("Recommended Orders")
    st.dataframe(products[["Product", "Stock", "Predicted (7 days)", "Order Qty"]],
                 hide_index=True)
