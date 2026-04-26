import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

# -------------------- Load Dataset --------------------
data = pd.read_csv("housing.csv")

# Use all numerical features
data = data.select_dtypes(include=[np.number])
data = data.fillna(data.mean())

X = data.drop("median_house_value", axis=1)
y = data["median_house_value"].values.reshape(-1, 1)

# -------------------- Train Test Split --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------- Scaling --------------------
x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train = x_scaler.fit_transform(X_train)
X_test = x_scaler.transform(X_test)

y_train = y_scaler.fit_transform(y_train)
y_test = y_scaler.transform(y_test)

# Add Bias Term
X_train = np.c_[np.ones((X_train.shape[0], 1)), X_train]
X_test = np.c_[np.ones((X_test.shape[0], 1)), X_test]

# -------------------- Cost Function --------------------
def compute_cost(X, y, theta):
    m = len(y)
    return (1/(2*m)) * np.sum((X.dot(theta) - y)**2)

# -------------------- Batch Gradient Descent --------------------
def batch_gd(X, y, lr=0.01, epochs=20):
    m, n = X.shape
    theta = np.zeros((n,1))
    cost_history = []

    for epoch in range(epochs):
        gradient = (1/m) * X.T.dot(X.dot(theta) - y)
        theta -= lr * gradient
        cost_history.append(compute_cost(X, y, theta))

    return theta, cost_history

# -------------------- Mini-Batch Gradient Descent --------------------
def mini_batch_gd(X, y, lr=0.001, epochs=20, batch_size=64):
    m, n = X.shape
    theta = np.zeros((n,1))
    cost_history = []

    for epoch in range(epochs):
        indices = np.random.permutation(m)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for i in range(0, m, batch_size):
            xi = X_shuffled[i:i+batch_size]
            yi = y_shuffled[i:i+batch_size]
            gradient = (1/len(xi)) * xi.T.dot(xi.dot(theta) - yi)
            theta -= lr * gradient

        cost_history.append(compute_cost(X, y, theta))

    return theta, cost_history

# -------------------- Training --------------------
theta_batch, batch_cost = batch_gd(X_train, y_train)
theta_mini, mini_cost = mini_batch_gd(X_train, y_train)

# -------------------- Predictions --------------------
pred_batch = y_scaler.inverse_transform(X_test.dot(theta_batch))
pred_mini = y_scaler.inverse_transform(X_test.dot(theta_mini))
y_test_original = y_scaler.inverse_transform(y_test)

# -------------------- MSE --------------------
mse_batch = np.mean((pred_batch - y_test_original)**2)
mse_mini = np.mean((pred_mini - y_test_original)**2)

# -------------------- Output --------------------
print("Batch GD Regression Coefficients (Beta Values):\n", theta_batch)
print("\nMini-Batch GD Regression Coefficients (Beta Values):\n", theta_mini)

print("\nBatch GD Test MSE:", mse_batch)
print("Mini-Batch GD Test MSE:", mse_mini)

# -------------------- Plot 1: Loss Comparison --------------------
plt.figure()
plt.plot(range(1, 21), batch_cost, label="Batch GD")
plt.plot(range(1, 21), mini_cost, label="Mini-Batch GD")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Loss vs Epochs")
plt.legend()
plt.grid(True)
plt.show()

# -------------------- Plot 2: True vs Predicted (Batch GD) --------------------
plt.figure()
plt.scatter(y_test_original, pred_batch, alpha=0.6)
plt.xlabel("True Prices")
plt.ylabel("Predicted Prices")
plt.title("True vs Predicted (Batch GD)")
plt.grid(True)
plt.show()

# -------------------- Plot 3: True vs Predicted (Mini-Batch GD) --------------------
plt.figure()
plt.scatter(y_test_original, pred_mini, alpha=0.6)
plt.xlabel("True Prices")
plt.ylabel("Predicted Prices")
plt.title("True vs Predicted (Mini-Batch GD)")
plt.grid(True)
plt.show()
