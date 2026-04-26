import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = {
    "Area": [1000, 1200, 1500, 1800, 2000, 2500, 3000],
    "Bedrooms": [2, 2, 3, 3, 4, 4, 5],
    "Price": [200000, 240000, 300000, 360000, 400000, 500000, 600000]
}

df = pd.DataFrame(data)

X = df[["Area", "Bedrooms"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)

predictions = model.predict(X)

print("Experiment 1: House Price Prediction")
print("------------------------------------")
print("R2 Score:", r2_score(y, predictions))

new_house = pd.DataFrame({
    "Area": [2200],
    "Bedrooms": [4]
})

predicted_price = model.predict(new_house)

print("\nNew House Details:")
print(new_house)
print("\nPredicted House Price:", round(predicted_price[0], 2))