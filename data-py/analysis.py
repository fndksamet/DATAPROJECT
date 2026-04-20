import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score


# DATA LOADING

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
df = pd.read_csv(url)

print("First 5 rows:")
print(df.head())
print("\nInfo:")
print(df.info())

df["Month"] = pd.to_datetime(df["Month"])


# DATA CLEANING

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

Q1 = df["Passengers"].quantile(0.25)
Q3 = df["Passengers"].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[(df["Passengers"] < lower_bound) | (df["Passengers"] > upper_bound)]

print("\nNumber of outliers:", len(outliers))
print(outliers)


# FEATURE ENGINEERING

df["Year"] = df["Month"].dt.year
df["Month_num"] = df["Month"].dt.month
df["Month_name"] = df["Month"].dt.month_name()
df["Time_index"] = range(len(df))

print("\nData after feature engineering:")
print(df.head())


# TRAIN-TEST SPLIT

train_size = int(len(df) * 0.8)
train = df[:train_size]
test = df[train_size:]

print("\nTrain size:", len(train))
print("Test size:", len(test))


# DESCRIPTIVE STATISTICS

print("\nDescriptive statistics for Passengers:")
print(df["Passengers"].describe())

print("Mean:", df["Passengers"].mean())
print("Median:", df["Passengers"].median())
print("Variance:", df["Passengers"].var())
print("Skewness:", df["Passengers"].skew())


# TIME SERIES DECOMPOSITION

result = seasonal_decompose(df["Passengers"], model="multiplicative", period=12)
result.plot()
plt.suptitle("Time Series Decomposition", y=1.02)
plt.show()


# EDA VISUALIZATIONS

plt.figure(figsize=(10, 5))
plt.plot(df["Month"], df["Passengers"])
plt.title("Passenger Trend Over Time")
plt.xlabel("Time")
plt.ylabel("Passengers")
plt.show()

plt.figure(figsize=(8, 5))
plt.hist(df["Passengers"], bins=15)
plt.title("Distribution of Passenger Counts")
plt.xlabel("Passengers")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(6, 4))
plt.boxplot(df["Passengers"])
plt.title("Boxplot of Passenger Counts")
plt.show()

corr = df[["Passengers", "Year", "Month_num", "Time_index"]].corr()
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# ACF AND PACF

train_ts = train["Passengers"]
test_ts = test["Passengers"]

plt.figure(figsize=(10, 4))
plot_acf(train_ts, lags=20)
plt.title("ACF Plot")
plt.show()

plt.figure(figsize=(10, 4))
plot_pacf(train_ts, lags=20)
plt.title("PACF Plot")
plt.show()


# MODEL 1: ARIMA

arima_model = ARIMA(train_ts, order=(1, 1, 1))
arima_fit = arima_model.fit()
forecast_arima = arima_fit.forecast(steps=len(test_ts))

plt.figure(figsize=(10, 5))
plt.plot(train.index, train_ts, label="Train")
plt.plot(test.index, test_ts, label="Test")
plt.plot(test.index, forecast_arima, label="ARIMA Forecast")
plt.legend()
plt.title("ARIMA Forecast vs Actual")
plt.show()


# MODEL 2: LINEAR REGRESSION

X_train = train[["Time_index"]]
y_train = train["Passengers"]

X_test = test[["Time_index"]]
y_test = test["Passengers"]

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

y_pred_linear = linear_model.predict(X_test)

plt.figure(figsize=(10, 5))
plt.plot(train["Time_index"], y_train, label="Train")
plt.plot(test["Time_index"], y_test, label="Test")
plt.plot(test["Time_index"], y_pred_linear, label="Linear Regression")
plt.legend()
plt.title("Linear Regression Forecast")
plt.show()


# MODEL 3: POLYNOMIAL REGRESSION

poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

y_pred_poly = poly_model.predict(X_test_poly)

plt.figure(figsize=(10, 5))
plt.plot(train["Time_index"], y_train, label="Train")
plt.plot(test["Time_index"], y_test, label="Test")
plt.plot(test["Time_index"], y_pred_poly, label="Polynomial Regression")
plt.legend()
plt.title("Polynomial Regression Forecast")
plt.show()


# EVALUATION METRICS

rmse_arima = np.sqrt(mean_squared_error(test_ts, forecast_arima))
r2_arima = r2_score(test_ts, forecast_arima)
mape_arima = np.mean(np.abs((test_ts - forecast_arima) / test_ts)) * 100

rmse_linear = np.sqrt(mean_squared_error(y_test, y_pred_linear))
r2_linear = r2_score(y_test, y_pred_linear)
mape_linear = np.mean(np.abs((y_test - y_pred_linear) / y_test)) * 100

rmse_poly = np.sqrt(mean_squared_error(y_test, y_pred_poly))
r2_poly = r2_score(y_test, y_pred_poly)
mape_poly = np.mean(np.abs((y_test - y_pred_poly) / y_test)) * 100

print("\nARIMA Results")
print("RMSE:", rmse_arima)
print("R2:", r2_arima)
print("MAPE:", mape_arima)

print("\nLinear Regression Results")
print("RMSE:", rmse_linear)
print("R2:", r2_linear)
print("MAPE:", mape_linear)

print("\nPolynomial Regression Results")
print("RMSE:", rmse_poly)
print("R2:", r2_poly)
print("MAPE:", mape_poly)


# MODEL COMPARISON TABLE

results = pd.DataFrame({
    "Model": ["ARIMA", "Linear Regression", "Polynomial Regression"],
    "RMSE": [rmse_arima, rmse_linear, rmse_poly],
    "MAPE": [mape_arima, mape_linear, mape_poly],
    "R2": [r2_arima, r2_linear, r2_poly]
})

print("\nModel Comparison Table:")
print(results)


# MODEL COMPARISON VISUALIZATION

plt.figure(figsize=(8, 5))
sns.barplot(x="Model", y="RMSE", data=results)
plt.title("RMSE Comparison of Models")
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(x="Model", y="MAPE", data=results)
plt.title("MAPE Comparison of Models")
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(x="Model", y="R2", data=results)
plt.title("R2 Comparison of Models")
plt.show()