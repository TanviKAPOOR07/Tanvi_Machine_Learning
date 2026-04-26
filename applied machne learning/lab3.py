import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# ==========================
# 1️⃣ Load Dataset
# ==========================
df = pd.read_csv("housing.csv")

# Handle missing values
df["total_bedrooms"].fillna(df["total_bedrooms"].median(), inplace=True)

# One hot encoding
df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True)

X = df.drop("median_house_value", axis=1).values
y = df["median_house_value"].values.reshape(-1,1)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================
# 2️⃣ Feature Scaling
# ==========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Add bias column
X_train = np.c_[np.ones((X_train.shape[0],1)), X_train]
X_test  = np.c_[np.ones((X_test.shape[0],1)), X_test]

# ==========================
# 3️⃣ Adam Optimizer
# ==========================
def adam_train(X, y, beta1, beta2,
               bias_correction=True,
               alpha=0.001,
               epochs=150):

    m = np.zeros((X.shape[1],1))
    v = np.zeros((X.shape[1],1))
    theta = np.zeros((X.shape[1],1))

    epsilon = 1e-8
    losses = []

    for t in range(1, epochs+1):

        # Gradient
        gradients = (1/len(X)) * X.T @ (X @ theta - y)

        # Moments
        m = beta1*m + (1-beta1)*gradients
        v = beta2*v + (1-beta2)*(gradients**2)

        # Bias correction
        if bias_correction:
            m_hat = m/(1-beta1**t)
            v_hat = v/(1-beta2**t)
        else:
            m_hat = m
            v_hat = v

        # Parameter update
        theta -= alpha * m_hat/(np.sqrt(v_hat)+epsilon)

        loss = mean_squared_error(y, X @ theta)
        losses.append(loss)

    return theta, losses


# ==========================
# 4️⃣ Plot Function
# ==========================
def plot_graph(loss1, loss2, title):

    plt.figure(figsize=(7,5))

    plt.plot(loss1, label="With Bias Correction")
    plt.plot(loss2, label="Without Bias Correction")

    plt.xlabel("Epochs")
    plt.ylabel("Loss (MSE)")
    plt.title(title)

    # Remove scientific notation problem
    plt.ticklabel_format(style='plain', axis='y')

    plt.legend()
    plt.grid(True)
    plt.show()


epochs = 150

# ==========================
# 🔵 GRAPH 1 (Standard Adam)
# ==========================
theta1, loss_old_with = adam_train(
    X_train, y_train, 0.9, 0.999, True, epochs=epochs)

theta2, loss_old_without = adam_train(
    X_train, y_train, 0.9, 0.999, False, epochs=epochs)

plot_graph(loss_old_with,
           loss_old_without,
           "Adam Optimizer (β1=0.9, β2=0.999)")


# ==========================
# 🔴 GRAPH 2 (Low Betas)
# ==========================
theta3, loss_new_with = adam_train(
    X_train, y_train, 0.2, 0.6, True, epochs=epochs)

theta4, loss_new_without = adam_train(
    X_train, y_train, 0.2, 0.6, False, epochs=epochs)

plot_graph(loss_new_with,
           loss_new_without,
           "Adam Optimizer (β1=0.2, β2=0.6)")


# ==========================
# 5️⃣ Test Performance
# ==========================
test_pred = X_test @ theta1
test_mse = mean_squared_error(y_test, test_pred)

print("\nTest MSE (Standard Adam):", test_mse)