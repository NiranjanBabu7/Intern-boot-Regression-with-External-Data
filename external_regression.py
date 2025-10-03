import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

# === Paths ===
data_dir = "data"
plots_dir = "plots"
os.makedirs(plots_dir, exist_ok=True)

# === Load datasets ===
sales_df = pd.read_csv(os.path.join(data_dir, "engineered_data.csv"), parse_dates=["date"])
oil_df = pd.read_csv(os.path.join(data_dir, "oil.csv"), parse_dates=["date"])
holidays_df = pd.read_csv(os.path.join(data_dir, "holidays_events.csv"), parse_dates=["date"])
transactions_df = pd.read_csv(os.path.join(data_dir, "transactions.csv"), parse_dates=["date"])

# === Preprocessing external data ===
# Oil prices: forward fill missing values
if "dcoilwtico" in oil_df.columns:
    oil_df["dcoilwtico"] = oil_df["dcoilwtico"].ffill()
else:
    print("⚠️ 'dcoilwtico' column not found in oil.csv")
    oil_df["dcoilwtico"] = 0

# Holidays: create holiday_flag
if "date" in holidays_df.columns:
    holidays_df = holidays_df.copy()
    holidays_df["holiday_flag"] = 1
    holiday_flags = holidays_df[["date", "holiday_flag"]].drop_duplicates()
    sales_df = sales_df.merge(holiday_flags, on="date", how="left")
    if "holiday_flag" in sales_df.columns:
        sales_df["holiday_flag"] = sales_df["holiday_flag"].fillna(0)
    else:
        sales_df["holiday_flag"] = 0
else:
    sales_df["holiday_flag"] = 0

# Transactions: aggregate per date
if "date" in transactions_df.columns and "transactions" in transactions_df.columns:
    trans_agg = transactions_df.groupby("date")["transactions"].sum().reset_index()
    sales_df = sales_df.merge(trans_agg, on="date", how="left")
    if "transactions" in sales_df.columns:
        sales_df["transactions"] = sales_df["transactions"].fillna(sales_df["transactions"].mean())
    else:
        sales_df["transactions"] = 0
else:
    sales_df["transactions"] = 0

# Merge oil prices into sales_df
if "date" in oil_df.columns and "dcoilwtico" in oil_df.columns:
    sales_df = sales_df.merge(oil_df[["date", "dcoilwtico"]], on="date", how="left")
    if "dcoilwtico" in sales_df.columns:
        sales_df["dcoilwtico"] = sales_df["dcoilwtico"].ffill()
    else:
        sales_df["dcoilwtico"] = 0
else:
    sales_df["dcoilwtico"] = 0

# Ensure promotion_flag exists
if "promotion_flag" not in sales_df.columns:
    np.random.seed(42)
    sales_df["promotion_flag"] = np.random.randint(0, 2, size=len(sales_df))

# === Select Features & Target ===
feature_cols = ["day", "month", "weekday", "is_weekend", 
                "promotion_flag", "lag_7", "lag_30", 
                "dcoilwtico", "holiday_flag", "transactions"]
X = sales_df[feature_cols]
y = sales_df["sales"]

# Fill any remaining NaNs in features
X = X.fillna(0)

# Optional: check for missing values
#print("Missing values per column in X:\n", X.isna().sum())

# === Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# === Train Linear Regression with External Features ===
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# === Evaluation Metrics ===
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
print(f"Regression with External Data -> RMSE: {rmse:.2f}, MAE: {mae:.2f}")

# === Plot Predictions vs Actual ===
plt.figure(figsize=(14,6))
plt.plot(sales_df["date"][-len(y_test):], y_test, label="Actual Sales", color="blue")
plt.plot(sales_df["date"][-len(y_test):], y_pred, label="Predicted Sales", color="orange")
plt.title("Regression with External Features")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plot_file = os.path.join(plots_dir, "external_regression_prediction.png")
plt.savefig(plot_file, dpi=300)
plt.show()
print(f"✅ Plot saved to {plot_file}")



