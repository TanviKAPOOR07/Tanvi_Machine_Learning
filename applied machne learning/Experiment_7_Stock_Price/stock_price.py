import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = {
    "Day": [1, 2, 3, 4, 5, 6, 7, 8],
    "StockPrice": [100, 102, 105, 107, 110, 113, 115, 118]
}

df = pd.DataFrame(data)

X = df[["Day"]]
y = df["StockPrice"]

model = LinearRegression()
model.fit(X, y)

predictions = model.predict(X)

print("Experiment 7: Stock Price Prediction")
print("------------------------------------")
print("R2 Score:", r2_score(y, predictions))

next_day = pd.DataFrame({
    "Day": [9]
})

predicted_price = model.predict(next_day)

print("\nNext Day:", next_day["Day"][0])
print("Predicted Stock Price:", round(predicted_price[0], 2))