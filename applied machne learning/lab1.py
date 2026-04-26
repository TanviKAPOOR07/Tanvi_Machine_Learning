# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv('housing.csv')

# Display first few rows
print("Dataset Preview:")
print(data.head())

# Handle missing values (drop for simplicity)
data = data.dropna()

# Convert categorical columns using one-hot encoding
data = pd.get_dummies(data, drop_first=True)

# Separate dependent and independent variables
X = data.drop('median_house_value', axis=1)
y = data['median_house_value']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Calculate MSE
mse = mean_squared_error(y_test, y_pred)

print("\nMean Squared Error (MSE):", mse)

# Print regression coefficients
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\nRegression Coefficients:")
print(coefficients)

# Scatter plot of True vs Predicted values
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("True Values")
plt.ylabel("Predicted Values")
plt.title("True vs Predicted House Prices")
plt.show()
