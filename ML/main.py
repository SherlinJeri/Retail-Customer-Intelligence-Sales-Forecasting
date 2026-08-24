import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_excel("Data Cleaning/Global_Superstore(CSV).xlsx", sheet_name="Store")
df = df.drop_duplicates()

df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
df = df.dropna(subset=["Order Date", "Sales"])

daily = df.groupby("Order Date")["Sales"].sum().reset_index()
daily = daily.sort_values("Order Date")
daily = daily.set_index("Order Date").asfreq("D")
daily["Sales"] = daily["Sales"].fillna(0)
daily = daily.reset_index()

daily["Year"] = daily["Order Date"].dt.year
daily["Month"] = daily["Order Date"].dt.month
daily["Day"] = daily["Order Date"].dt.day
daily["DayOfWeek"] = daily["Order Date"].dt.dayofweek
daily["WeekOfYear"] = daily["Order Date"].dt.isocalendar().week.astype(int)
daily["Quarter"] = daily["Order Date"].dt.quarter
daily["Time_Index"] = np.arange(len(daily))

daily["Lag_1"] = daily["Sales"].shift(1)
daily["Lag_7"] = daily["Sales"].shift(7)
daily["Lag_14"] = daily["Sales"].shift(14)
daily["Lag_30"] = daily["Sales"].shift(30)
daily["Lag_60"] = daily["Sales"].shift(60)
daily["Lag_90"] = daily["Sales"].shift(90)

daily["Rolling_Mean_7"] = daily["Sales"].shift(1).rolling(7).mean()
daily["Rolling_Mean_14"] = daily["Sales"].shift(1).rolling(14).mean()
daily["Rolling_Mean_30"] = daily["Sales"].shift(1).rolling(30).mean()

daily_model = daily.dropna().reset_index(drop=True)

features = [
    "Year", "Month", "Day", "DayOfWeek", "WeekOfYear",
    "Quarter", "Time_Index", "Lag_1", "Lag_7", "Lag_14",
    "Lag_30", "Lag_60", "Lag_90", "Rolling_Mean_7",
    "Rolling_Mean_14", "Rolling_Mean_30"
]

X = daily_model[features]
y = daily_model["Sales"]

split_index = int(len(daily_model) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)

    mae = mean_absolute_error(y_test, prediction)
    rmse = np.sqrt(mean_squared_error(y_test, prediction))
    r2 = r2_score(y_test, prediction)

    predictions[name] = prediction

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

results = pd.DataFrame(results).sort_values("RMSE")
print(results.round(2).to_string(index=False))

best_model_name = results.iloc[0]["Model"]
best_model = models[best_model_name]
best_predictions = predictions[best_model_name]

print("\nBest Model:", best_model_name)

plt.figure(figsize=(14, 6))
plt.plot(
    daily_model["Order Date"].iloc[split_index:],
    y_test.values,
    label="Actual Sales"
)
plt.plot(
    daily_model["Order Date"].iloc[split_index:],
    best_predictions,
    label="Predicted Sales"
)
plt.title("Actual vs Predicted Daily Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

if hasattr(best_model, "feature_importances_"):
    importance = pd.DataFrame({
        "Feature": features,
        "Importance": best_model.feature_importances_
    }).sort_values("Importance", ascending=False)

    print("\nFeature Importance:")
    print(importance.round(4).to_string(index=False))

    plt.figure(figsize=(12, 6))
    plt.bar(importance["Feature"], importance["Importance"])
    plt.title("Feature Importance")
    plt.xlabel("Feature")
    plt.ylabel("Importance")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

history = daily[["Order Date", "Sales"]].copy()
future_predictions = []

for _ in range(30):
    next_date = history["Order Date"].iloc[-1] + pd.Timedelta(days=1)
    sales = history["Sales"].values

    future_row = pd.DataFrame({
        "Year": [next_date.year],
        "Month": [next_date.month],
        "Day": [next_date.day],
        "DayOfWeek": [next_date.dayofweek],
        "WeekOfYear": [int(next_date.isocalendar().week)],
        "Quarter": [next_date.quarter],
        "Time_Index": [len(history)],
        "Lag_1": [sales[-1]],
        "Lag_7": [sales[-7]],
        "Lag_14": [sales[-14]],
        "Lag_30": [sales[-30]],
        "Lag_60": [sales[-60]],
        "Lag_90": [sales[-90]],
        "Rolling_Mean_7": [np.mean(sales[-7:])],
        "Rolling_Mean_14": [np.mean(sales[-14:])],
        "Rolling_Mean_30": [np.mean(sales[-30:])]
    })

    prediction = max(
        0,
        best_model.predict(future_row[features])[0]
    )

    future_predictions.append({
        "Order Date": next_date,
        "Predicted_Sales": prediction
    })

    history = pd.concat([
        history,
        pd.DataFrame({
            "Order Date": [next_date],
            "Sales": [prediction]
        })
    ], ignore_index=True)

forecast = pd.DataFrame(future_predictions)

print("\n30-Day Forecast:")
print(forecast.round(2).to_string(index=False))

forecast.to_csv("future_sales_forecast.csv", index=False)

plt.figure(figsize=(14, 6))
plt.plot(
    daily["Order Date"].tail(90),
    daily["Sales"].tail(90),
    label="Historical Sales"
)
plt.plot(
    forecast["Order Date"],
    forecast["Predicted_Sales"],
    marker="o",
    linestyle="--",
    label="30-Day Forecast"
)
plt.title("Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()