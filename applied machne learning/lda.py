import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ---------- PCA ----------
pca = PCA(n_components=1)
X_pca = pca.fit_transform(X)

# Classification
X_train_pca, X_test_pca, y_train, y_test = train_test_split(X_pca, y, test_size=0.3, random_state=42)

model_pca = LogisticRegression()
model_pca.fit(X_train_pca, y_train)
y_pred_pca = model_pca.predict(X_test_pca)

pca_accuracy = accuracy_score(y_test, y_pred_pca)

# ---------- LDA ----------
lda = LinearDiscriminantAnalysis(n_components=1)
X_lda = lda.fit_transform(X, y)

# Classification
X_train_lda, X_test_lda, y_train, y_test = train_test_split(X_lda, y, test_size=0.3, random_state=42)

model_lda = LogisticRegression()
model_lda.fit(X_train_lda, y_train)
y_pred_lda = model_lda.predict(X_test_lda)

lda_accuracy = accuracy_score(y_test, y_pred_lda)

# ---------- Graph ----------
plt.figure(figsize=(10,4))

# PCA Plot
plt.subplot(1,2,1)
plt.scatter(X_pca[:,0], np.zeros_like(X_pca[:,0]), c=y)
plt.title("PCA 1D Projection")

# LDA Plot
plt.subplot(1,2,2)
plt.scatter(X_lda[:,0], np.zeros_like(X_lda[:,0]), c=y)
plt.title("LDA 1D Projection")

# plt.show()  # Commented out to avoid display issues in terminal

# Save the plot instead of showing
plt.savefig('lda_pca_comparison.png')
print("Plot saved as lda_pca_comparison.png")

# Results
print("Accuracy using PCA:", pca_accuracy)
print("Accuracy using LDA:", lda_accuracy)