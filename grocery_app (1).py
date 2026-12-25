import hashlib, json, os
from datetime import date, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="AI Grocery Inventory", layout="wide")
st.markdown("""<style>
[data-testid="stMetric"]{border:1px solid #88888855;border-radius:12px;padding:14px}
[data-testid="stSidebar"] label{padding:8px;font-size:18px}
[data-testid="stSidebar"] label:has(input:checked){background:#2e9e5b55;border-radius:10px;width:100%}
</style>""", unsafe_allow_html=True)

COLS = {
    "products": ["Product", "Category", "Current Stock", "Reorder Level", "Supplier",
                 "Purchase Price", "Selling Price", "Expiry Date", "Location"],
    "sales": ["Date", "Product", "Category", "Quantity", "Price", "Total", "Payment", "Customer ID"],
    "purchases": ["Date", "Supplier", "Product", "Quantity", "Unit Cost", "Total Cost", "Delivery", "Payment"],
    "suppliers": ["Supplier", "Contact Person", "Email", "Location", "Rating"],
}


def load(text):
    raw = json.loads(text)
    return {k: pd.DataFrame(raw.get(k, []), columns=c) for k, c in COLS.items()}


def dump():
    return json.dumps({k: v.to_dict("records") for k, v in db.items()}, default=str)


def save():
    with open(FILE, "w") as f:
        f.write(dump())
    st.rerun()


def add(table, row):
    new = pd.DataFrame([row], columns=COLS[table])
    db[table] = new if db[table].empty else pd.concat([db[table], new], ignore_index=True)


USERS = "users.json"


def scramble(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 100000).hex()


def users():
    return json.load(open(USERS)) if os.path.exists(USERS) else {}


if "user" not in st.session_state:
    st.title("AI Grocery Shop Inventory")
    login, signup = st.tabs(["Log In", "Sign Up"])
    with login, st.form("login"):
        name = st.text_input("Username").strip().lower()
        pw = st.text_input("Password", type="password")
        if st.form_submit_button("Log In"):
            u = users().get(name)
            if u and scramble(pw, u["salt"]) == u["hash"]:
                st.session_state["user"] = name
                st.rerun()
            st.error("Wrong username or password.")
    with signup, st.form("signup"):
        name = st.text_input("Choose a username").strip().lower()
        pw = st.text_input("Choose a password (6+ characters)", type="password")
        again = st.text_input("Confirm password", type="password")
        if st.form_submit_button("Sign Up"):
            all_users = users()
            if not name or name in all_users:
                st.error("Username is empty or already taken.")
            elif len(pw) < 6 or pw != again:
                st.error("Passwords must match and have 6+ characters.")
            else:
                salt = os.urandom(16).hex()
                all_users[name] = {"salt": salt, "hash": scramble(pw, salt)}
                with open(USERS, "w") as f:
                    json.dump(all_users, f)
                st.success("Account created. Now open the Log In tab.")
    st.stop()

user = st.session_state["user"]
FILE = f"data_{hashlib.sha256(user.encode()).hexdigest()[:16]}.json"
st.sidebar.write(f"👤 {user}")
if st.sidebar.button("Log Out"):
    st.session_state.clear()
    st.rerun()

db = load(open(FILE).read() if os.path.exists(FILE) else "{}")
P, S, B = db["products"], db["sales"], db["purchases"]
today = str(date.today())


def status():
    return np.where(P["Current Stock"] <= 0, "Out of Stock",
                    np.where(P["Current Stock"] <= P["Reorder Level"], "Low Stock", "In Stock"))


def daily(name=None, column="Quantity"):
    """Sales per day, with 0 for days without sales."""
    d = S if name is None else S[S["Product"] == name]
    if d.empty:
        return pd.Series(dtype=float)
    s = d.groupby(pd.to_datetime(d["Date"]))[column].sum()
    return s.reindex(pd.date_range(s.index.min(), date.today()), fill_value=0)


def forecast(values, ahead=7):
    """Linear regression trend line."""
    x = np.arange(len(values))
    m, c = np.polyfit(x, values, 1)
    return np.maximum(m * np.arange(len(x), len(x) + ahead) + c, 0)


def predictions():
    rows = []
    for r in P.to_dict("records"):
        s = daily(r["Product"])
        pred = int(round(forecast(s.values).sum())) if len(s) >= 7 else None
        order = None if pred is None else max(pred + r["Reorder Level"] - r["Current Stock"], 0)
        rows.append([r["Product"], r["Current Stock"], pred, order])
    return pd.DataFrame(rows, columns=["Product", "Stock", "Predicted (7 days)", "Order Qty"])


def accuracy():
    """Hide the last 7 days, predict them, compare with what really sold."""
    actual, error = 0, 0
    for name in P["Product"]:
        s = daily(name)
        if len(s) >= 14:
            a = s.values[-7:]
            actual += a.sum()
            error += np.abs(a - forecast(s.values[:-7])).sum()
    return f"{max(0, 100 - error / actual * 100):.1f}%" if actual else "Need 14 days"


def show(df):
    if df.empty:
        st.info("No data yet.")
    else:
        st.dataframe(df, hide_index=True, use_container_width=True)


def donut(series):
    if series.sum() > 0:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie(series, labels=series.index, autopct="%1.0f%%", wedgeprops={"width": 0.4})
        st.pyplot(fig)


page = st.sidebar.radio("Menu", ["Dashboard", "Inventory", "Sales", "Purchases",
                                 "Reports", "Analytics", "Settings"])
month = S[S["Date"].astype(str).str[:7] == today[:7]]
low = P[status() != "In Stock"]

if page == "Dashboard":
    st.title("Dashboard")
    a, b, c, d = st.columns(4)
    a.metric("Today's Sales", f"${S[S['Date'] == today]['Total'].sum():,.2f}")
    b.metric("Total Products", len(P))
    c.metric("Low Stock Alerts", len(low))
    d.metric("Revenue (This Month)", f"${month['Total'].sum():,.2f}")
    left, mid, right = st.columns([2, 2, 1])
    left.subheader("Weekly Sales Performance")
    if not S.empty:
        left.area_chart(daily(column="Total").tail(7))
    mid.subheader("Sales by Category")
    if not S.empty:
        mid.bar_chart(S.groupby("Category")["Quantity"].sum())
    right.subheader("Quick Alerts")
    for r in low.to_dict("records"):
        right.warning(f"{r['Product']}: {r['Current Stock']} left")
    if P.empty:
        st.info("Start in Inventory: add your first product.")

elif page == "Inventory":
    st.title("AI Grocery Shop Inventory Management")
    with st.expander("➕ Add Product"):
        with st.form("product", clear_on_submit=True):
            name = st.text_input("Product name").strip()
            cat = st.selectbox("Category", ["Produce", "Dairy", "Meat", "Seafood", "Pantry",
                                            "Beverages", "Bakery", "Frozen", "Other"])
            stock = st.number_input("Current stock", 0)
            level = st.number_input("Reorder level", 0)
            sup = st.text_input("Supplier")
            cost = st.number_input("Purchase price ($)", 0.0)
            price = st.number_input("Selling price ($)", 0.0)
            expiry = st.date_input("Expiry date")
            loc = st.text_input("Warehouse location")
            if st.form_submit_button("Add"):
                if not name or name in P["Product"].values:
                    st.error("Enter a new product name.")
                else:
                    add("products", [name, cat, stock, level, sup, cost, price, str(expiry), loc])
                    save()
    search = st.text_input("Search items")
    pick = st.selectbox("Filter by Status", ["All", "In Stock", "Low Stock", "Out of Stock"])
    view = P.assign(Status=status())
    view = view[view["Product"].str.contains(search, case=False, regex=False)]
    show(view if pick == "All" else view[view["Status"] == pick])
    if not P.empty:
        with st.expander("Update Stock / Edit / Delete"):
            edited = st.data_editor(P, num_rows="dynamic", hide_index=True)
            if st.button("Save changes"):
                db["products"] = edited.dropna(subset=["Product"]).fillna(
                    {"Current Stock": 0, "Reorder Level": 0})
                save()

elif page == "Sales":
    st.title("Grocery Sales Data")
    now = S[S["Date"] == today]
    a, b, c = st.columns(3)
    a.metric("Total Orders Today", len(now))
    b.metric("Revenue Today", f"${now['Total'].sum():,.2f}")
    c.metric("Items Sold Today", int(now["Quantity"].sum()))
    if P.empty:
        st.info("Add products in Inventory first.")
    else:
        with st.form("sale", clear_on_submit=True):
            when = st.date_input("Date", max_value=date.today())
            name = st.selectbox("Product", P["Product"])
            qty = st.number_input("Quantity sold", 1)
            pay = st.selectbox("Payment method", ["Cash", "Visa", "Mastercard", "Apple Pay", "Amex"])
            cid = st.text_input("Customer ID")
            past = st.checkbox("Old record (do not reduce stock)")
            if st.form_submit_button("Record Sale"):
                i = P.index[P["Product"] == name][0]
                if not past and qty > P.at[i, "Current Stock"]:
                    st.error("Not enough stock.")
                else:
                    if not past:
                        P.at[i, "Current Stock"] -= qty
                    price = float(P.at[i, "Selling Price"])
                    add("sales", [str(when), name, P.at[i, "Category"], qty, price,
                                  round(qty * price, 2), pay, cid])
                    save()
    show(S.sort_values("Date", ascending=False))

elif page == "Purchases":
    st.title("Purchase Management")
    orders, sups, customers = st.tabs(["Orders", "Suppliers", "Customer Analytics"])
    with orders:
        a, b = st.columns(2)
        a.metric("Total Purchases", f"${B['Total Cost'].sum():,.2f}")
        b.metric("Pending Deliveries", int((B["Delivery"] == "Pending").sum()))
        if not P.empty:
            with st.form("order", clear_on_submit=True):
                name = st.selectbox("Product", P["Product"])
                sup = st.text_input("Supplier")
                qty = st.number_input("Quantity", 1)
                cost = st.number_input("Unit cost ($)", 0.0)
                paid = st.selectbox("Payment", ["Paid", "Unpaid"])
                if st.form_submit_button("New Purchase Order"):
                    add("purchases", [today, sup, name, qty, cost, round(qty * cost, 2), "Pending", paid])
                    save()
        show(B)
        pending = B.index[B["Delivery"] == "Pending"]
        if len(pending):
            i = st.selectbox("Order received", pending,
                             format_func=lambda i: f"{B.at[i, 'Product']} x {B.at[i, 'Quantity']}")
            if st.button("Mark Delivered"):
                B.at[i, "Delivery"] = "Delivered"
                P.loc[P["Product"] == B.at[i, "Product"], "Current Stock"] += B.at[i, "Quantity"]
                save()
    with sups:
        with st.form("supplier", clear_on_submit=True):
            row = [st.text_input(c) for c in COLS["suppliers"][:4]]
            row.append(st.slider("Rating", 1, 5, 4))
            if st.form_submit_button("Add Supplier") and row[0]:
                add("suppliers", row)
                save()
        show(db["suppliers"])
    with customers:
        known = S[S["Customer ID"] != ""]
        a, b = st.columns(2)
        a.metric("Active Customers", known["Customer ID"].nunique())
        b.metric("Average Spending per Sale", f"${S['Total'].mean() if len(S) else 0:,.2f}")
        if not S.empty:
            st.subheader("Frequently Purchased Products")
            st.bar_chart(S.groupby("Product")["Quantity"].sum().nlargest(10))
            st.subheader("Preferred Categories")
            donut(S.groupby("Category")["Total"].sum())

elif page == "Reports":
    st.title("Reports")
    report = P.assign(Status=status())
    show(report)
    st.download_button("Generate Inventory Report", report.to_csv(index=False), "inventory.csv")
    st.download_button("Download Sales Report", S.to_csv(index=False), "sales.csv")

elif page == "Analytics":
    st.title("AI Sales Prediction & Demand Forecasting")
    pred = predictions()
    a, b, c = st.columns(3)
    a.metric("Prediction Accuracy", accuracy())
    b.metric("Low Stock Items", len(low))
    c.metric("Model", "Linear Regression")
    ready = pred.dropna()
    if ready.empty:
        st.info("A product needs sales history of at least 7 days for a forecast.")
    else:
        name = st.selectbox("Forecast for", ready["Product"])
        s = daily(name)
        nxt = pd.Series(forecast(s.values), index=pd.date_range(date.today() + timedelta(1), periods=7))
        st.line_chart(pd.DataFrame({"Past sales": s, "Predicted": nxt}))
        st.subheader("Inventory Action Plan")
        show(ready)
        for r in ready[ready["Order Qty"] > 0].to_dict("records"):
            st.success(f"Order {int(r['Order Qty'])} of {r['Product']}")
    st.subheader("Training Dataset")
    show(S)
    if not S.empty:
        donut(S.groupby("Category")["Quantity"].sum())

else:
    st.title("Settings")
    st.download_button("Download backup", dump(), "backup.json")
    up = st.file_uploader("Restore backup", type="json")
    if up and st.button("Restore"):
        db.update(load(up.getvalue().decode()))
        save()
    sure = st.checkbox("I want to delete all data")
    if st.button("Delete all", disabled=not sure):
        db.update(load("{}"))
        save()
