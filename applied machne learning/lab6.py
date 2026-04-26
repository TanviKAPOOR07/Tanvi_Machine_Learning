import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Iris dataset from CSV
iris_df = pd.read_csv('IRIS.csv')
X = iris_df.iloc[:, :-1].values  # Features
y = iris_df.iloc[:, -1].values   # Target

# Convert string labels to numeric
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(y)

# Split dataset for baseline
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Baseline classification (using original 4D features)
baseline_model = LogisticRegression()
baseline_model.fit(X_train, y_train)
y_pred_baseline = baseline_model.predict(X_test)
baseline_accuracy = accuracy_score(y_test, y_pred_baseline)

# ---------- PCA (d=1) ----------
pca = PCA(n_components=1)
X_pca = pca.fit_transform(X)

# Classification with PCA-reduced features
X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(X_pca, y, test_size=0.3, random_state=42)
model_pca = LogisticRegression()
model_pca.fit(X_train_pca, y_train_pca)
y_pred_pca = model_pca.predict(X_test_pca)
pca_accuracy = accuracy_score(y_test_pca, y_pred_pca)

# ---------- LDA (d=1) ----------
lda = LinearDiscriminantAnalysis(n_components=1)
X_lda = lda.fit_transform(X, y)

# Classification with LDA-reduced features
X_train_lda, X_test_lda, y_train_lda, y_test_lda = train_test_split(X_lda, y, test_size=0.3, random_state=42)
model_lda = LogisticRegression()
model_lda.fit(X_train_lda, y_train_lda)
y_pred_lda = model_lda.predict(X_test_lda)
lda_accuracy = accuracy_score(y_test_lda, y_pred_lda)

# ---------- Graph ----------
plt.figure(figsize=(12, 4))

# PCA Plot
plt.subplot(1, 3, 1)
plt.scatter(X_pca[:, 0], np.zeros_like(X_pca[:, 0]), c=y, cmap='viridis')
plt.title("PCA 1D Projection")
plt.xlabel("PC1")
plt.colorbar(label='Class')

# LDA Plot
plt.subplot(1, 3, 2)
plt.scatter(X_lda[:, 0], np.zeros_like(X_lda[:, 0]), c=y, cmap='viridis')
plt.title("LDA 1D Projection")
plt.xlabel("LD1")
plt.colorbar(label='Class')

# Accuracy Comparison
plt.subplot(1, 3, 3)
methods = ['Baseline (4D)', 'PCA (1D)', 'LDA (1D)']
accuracies = [baseline_accuracy, pca_accuracy, lda_accuracy]
bars = plt.bar(methods, accuracies, color=['blue', 'green', 'red'])
plt.title("Classification Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{acc:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('lab6_comparison.png')
print("Plot saved as lab6_comparison.png")
plt.show()  # Display the plot

# Results
print(f"Baseline Accuracy (4D features): {baseline_accuracy:.4f}")
print(f"Accuracy using PCA (1D): {pca_accuracy:.4f}")
print(f"Accuracy using LDA (1D): {lda_accuracy:.4f}")
