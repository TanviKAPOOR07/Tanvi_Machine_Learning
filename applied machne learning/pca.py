import os
try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
except ModuleNotFoundError as e:
    print(f"Missing module: {e.name}.\nInstall dependencies with: pip install -r requirements.txt\nOr: pip install pandas numpy matplotlib scikit-learn")
    raise

# Load the IRIS dataset (look in script directory first)
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'IRIS.csv')
if not os.path.exists(csv_path):
    # fallback to working directory path
    csv_path = 'IRIS.csv'
try:
    iris_data = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"IRIS.csv not found. Checked: {os.path.join(script_dir, 'IRIS.csv')} and current working directory.")
    raise

print("Dataset shape:", iris_data.shape)
print("\nFirst few rows:")
print(iris_data.head())

# Separate features and species labels
# Assuming the last column is the species label
X = iris_data.iloc[:, :-1].values  # Features
y = iris_data.iloc[:, -1].values   # Species labels

print("\nFeatures shape:", X.shape)
print("Feature columns:", iris_data.iloc[:, :-1].columns.tolist())

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA with 2 components
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Get eigenvalues and eigenvectors
eigenvalues = pca.explained_variance_
eigenvectors = pca.components_

print("\n" + "="*60)
print("PCA RESULTS")
print("="*60)

print("\nEigenvalues (Explained Variance):")
for i, eigenvalue in enumerate(eigenvalues):
    print(f"  PC{i+1}: {eigenvalue:.6f}")

print("\nExplained Variance Ratio:")
for i, ratio in enumerate(pca.explained_variance_ratio_):
    print(f"  PC{i+1}: {ratio:.4f} ({ratio*100:.2f}%)")

print(f"\nTotal Variance Explained: {sum(pca.explained_variance_ratio_):.4f} ({sum(pca.explained_variance_ratio_)*100:.2f}%)")

print("\nEigenvectors (Principal Components):")
print("PC1:", eigenvectors[0])
print("PC2:", eigenvectors[1])

# Create scatter plot
plt.figure(figsize=(10, 8))

# Get unique species for coloring
unique_species = np.unique(y)
colors = plt.cm.Set1(np.linspace(0, 1, len(unique_species)))

# Plot each species with different color
for species, color in zip(unique_species, colors):
    mask = y == species
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], 
               label=species, alpha=0.7, s=80, color=color, edgecolors='black', linewidth=0.5)

plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)', fontsize=12, fontweight='bold')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)', fontsize=12, fontweight='bold')
plt.title('PCA of IRIS Dataset - 2D Projection', fontsize=14, fontweight='bold')
plt.legend(title='Species', fontsize=10)
plt.grid(True, alpha=0.3)

# Add text box with eigenvalues
textstr = f'Eigenvalues:\nPC1: {eigenvalues[0]:.4f}\nPC2: {eigenvalues[1]:.4f}'
plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=10,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig('pc.png', dpi=300, bbox_inches='tight')
print("\nGraph saved as 'pc.png'")
plt.show()

# Additional: Print PCA transformed data
print("\nPCA Transformed Data (first 10 rows):")
print("PC1         PC2")
for i in range(min(10, len(X_pca))):
    print(f"{X_pca[i, 0]:8.4f}    {X_pca[i, 1]:8.4f}")
 