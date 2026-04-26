"""
K-Means and Weighted K-Means Clustering on IRIS Dataset
Implemented from scratch using NumPy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ─────────────────────────────────────────────
# 1. K-MEANS CLUSTERING (Standard)
# ─────────────────────────────────────────────

class KMeans:
    def __init__(self, k=3, max_iters=100, tol=1e-4, random_state=42):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia_ = None

    def _init_centroids(self, X):
        np.random.seed(self.random_state)
        indices = np.random.choice(len(X), self.k, replace=False)
        return X[indices].copy()

    def _assign_labels(self, X):
        # Euclidean distance from each point to each centroid
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)  # (n, k)
        return np.argmin(distances, axis=1)

    def _update_centroids(self, X, labels):
        new_centroids = np.array([
            X[labels == i].mean(axis=0) if np.any(labels == i) else self.centroids[i]
            for i in range(self.k)
        ])
        return new_centroids

    def fit(self, X):
        self.centroids = self._init_centroids(X)

        for iteration in range(self.max_iters):
            labels = self._assign_labels(X)
            new_centroids = self._update_centroids(X, labels)

            # Convergence check
            shift = np.linalg.norm(new_centroids - self.centroids)
            self.centroids = new_centroids
            self.labels = labels

            if shift < self.tol:
                print(f"[KMeans] Converged at iteration {iteration + 1}")
                break

        # Compute inertia (WCSS)
        self.inertia_ = sum(
            np.sum(np.linalg.norm(X[self.labels == i] - self.centroids[i], axis=1) ** 2)
            for i in range(self.k)
        )
        return self

    def predict(self, X):
        return self._assign_labels(X)


# ─────────────────────────────────────────────
# 2. WEIGHTED K-MEANS CLUSTERING
#    Each feature gets a weight; distance is weighted Euclidean
# ─────────────────────────────────────────────

class WeightedKMeans:
    def __init__(self, k=3, weights=None, max_iters=100, tol=1e-4, random_state=42):
        self.k = k
        self.weights = weights          # array of shape (n_features,)
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia_ = None

    def _init_centroids(self, X):
        np.random.seed(self.random_state)
        indices = np.random.choice(len(X), self.k, replace=False)
        return X[indices].copy()

    def _weighted_distance(self, X):
        """
        Weighted Euclidean distance:
        d(x, c) = sqrt( sum_j w_j * (x_j - c_j)^2 )
        """
        w = self.weights  # (n_features,)
        # X: (n, f), centroids: (k, f)
        diff = X[:, np.newaxis, :] - self.centroids[np.newaxis, :, :]  # (n, k, f)
        weighted_sq = w * diff ** 2                                      # (n, k, f)
        distances = np.sqrt(weighted_sq.sum(axis=2))                     # (n, k)
        return distances

    def _assign_labels(self, X):
        distances = self._weighted_distance(X)
        return np.argmin(distances, axis=1)

    def _update_centroids(self, X, labels):
        new_centroids = np.array([
            X[labels == i].mean(axis=0) if np.any(labels == i) else self.centroids[i]
            for i in range(self.k)
        ])
        return new_centroids

    def fit(self, X):
        n_features = X.shape[1]

        # Default: equal weights normalized to 1
        if self.weights is None:
            self.weights = np.ones(n_features) / n_features
        else:
            self.weights = np.array(self.weights, dtype=float)
            self.weights /= self.weights.sum()  # normalize

        self.centroids = self._init_centroids(X)

        for iteration in range(self.max_iters):
            labels = self._assign_labels(X)
            new_centroids = self._update_centroids(X, labels)

            shift = np.linalg.norm(new_centroids - self.centroids)
            self.centroids = new_centroids
            self.labels = labels

            if shift < self.tol:
                print(f"[WeightedKMeans] Converged at iteration {iteration + 1}")
                break

        # Compute weighted inertia
        self.inertia_ = sum(
            np.sum(self.weights * (X[self.labels == i] - self.centroids[i]) ** 2)
            for i in range(self.k)
        )
        return self

    def predict(self, X):
        return self._assign_labels(X)


# ─────────────────────────────────────────────
# 3. LOAD DATA & RUN
# ─────────────────────────────────────────────

def load_iris(path="IRIS.csv"):
    df = pd.read_csv(path)
    # Use 4 numeric features
    feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    X = df[feature_cols].values.astype(float)

    # Normalize (min-max)
    X_norm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

    # True labels for comparison
    species_map = {s: i for i, s in enumerate(df["species"].unique())}
    y_true = df["species"].map(species_map).values

    return X_norm, y_true, df["species"].unique()


def purity_score(y_true, y_pred, k):
    """Cluster purity: fraction of majority-class points."""
    total = 0
    for i in range(k):
        cluster_labels = y_true[y_pred == i]
        if len(cluster_labels) == 0:
            continue
        counts = np.bincount(cluster_labels)
        total += counts.max()
    return total / len(y_true)


def plot_results(X, labels_km, labels_wkm, centroids_km, centroids_wkm, title="Clustering Results"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#e74c3c", "#2ecc71", "#3498db"]
    feature_x, feature_y = 2, 3  # petal_length vs petal_width

    for ax, labels, centroids, title_str in zip(
        axes,
        [labels_km, labels_wkm],
        [centroids_km, centroids_wkm],
        ["Standard K-Means", "Weighted K-Means"]
    ):
        for i, color in enumerate(colors):
            cluster_pts = X[labels == i]
            ax.scatter(cluster_pts[:, feature_x], cluster_pts[:, feature_y],
                       c=color, label=f"Cluster {i+1}", alpha=0.7, edgecolors='k', s=50)
        ax.scatter(centroids[:, feature_x], centroids[:, feature_y],
                   c='black', marker='X', s=200, zorder=5, label='Centroids')
        ax.set_xlabel("Petal Length (normalized)")
        ax.set_ylabel("Petal Width (normalized)")
        ax.set_title(title_str)
        ax.legend()

    plt.suptitle("K-Means vs Weighted K-Means on IRIS Dataset", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig("clustering_results.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Plot saved as clustering_results.png")


# ─────────────────────────────────────────────
# 4. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Load IRIS
    X, y_true, species = load_iris("IRIS.csv")
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Species: {list(species)}\n")

    K = 3

    # --- Standard K-Means ---
    print("=" * 40)
    print("Standard K-Means")
    print("=" * 40)
    km = KMeans(k=K, random_state=42)
    km.fit(X)
    purity_km = purity_score(y_true, km.labels, K)
    print(f"Inertia (WCSS): {km.inertia_:.4f}")
    print(f"Purity Score:   {purity_km:.4f}")
    print(f"Cluster sizes:  {[np.sum(km.labels == i) for i in range(K)]}\n")

    # --- Weighted K-Means ---
    # Giving more weight to petal features (more discriminative)
    # weights: [sepal_length, sepal_width, petal_length, petal_width]
    feature_weights = [0.1, 0.1, 0.4, 0.4]

    print("=" * 40)
    print("Weighted K-Means")
    print(f"Weights: sepal_length={feature_weights[0]}, sepal_width={feature_weights[1]}, "
          f"petal_length={feature_weights[2]}, petal_width={feature_weights[3]}")
    print("=" * 40)
    wkm = WeightedKMeans(k=K, weights=feature_weights, random_state=42)
    wkm.fit(X)
    purity_wkm = purity_score(y_true, wkm.labels, K)
    print(f"Inertia (weighted WCSS): {wkm.inertia_:.4f}")
    print(f"Purity Score:            {purity_wkm:.4f}")
    print(f"Cluster sizes:           {[np.sum(wkm.labels == i) for i in range(K)]}\n")

    # --- Comparison ---
    print("=" * 40)
    print("Comparison Summary")
    print("=" * 40)
    print(f"{'Method':<20} {'Inertia':>10} {'Purity':>10}")
    print(f"{'Standard K-Means':<20} {km.inertia_:>10.4f} {purity_km:>10.4f}")
    print(f"{'Weighted K-Means':<20} {wkm.inertia_:>10.4f} {purity_wkm:>10.4f}")

    # --- Plot ---
    plot_results(X, km.labels, wkm.labels, km.centroids, wkm.centroids)