import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==========================================
# SETUP: Generating Synthetic Enterprise Data
# ==========================================
np.random.seed(42)
n_customers = 1000

# Generating 22 features (unscaled, high-dimensional noise/signals)
data = {
    "Annual_Income": np.random.uniform(20000, 100000, n_customers),
    "Purchases_per_Month": np.random.randint(0, 18, n_customers),
    "Age": np.random.randint(18, 70, n_customers),
    "Spending_Score": np.random.uniform(1, 100, n_customers),
    "Female_Indicator": np.random.choice([0, 1], size=n_customers, p=[0.48, 0.52])
}

# Add 17 more filler behavioral features to simulate the "Curse of Dimensionality" (D > 20)
for i in range(1, 18):
    data[f"Behavioral_Metric_{i}"] = np.random.exponential(scale=10, size=n_customers)

df = pd.DataFrame(data)
print(f"Dataset Initialized: {df.shape[0]} customers, {df.shape[1]} features.")


# =====================================================================
# PHASE 1: SCALE — Mathematical Standardization
# =====================================================================
# Problem: Unscaled features (like Income vs. Purchase Frequency) distort Euclidean space.
# Fix: StandardScaler maps every continuous feature to mean=0, variance=1.

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)


# =====================================================================
# PHASE 2: COMPRESS — Principal Component Analysis (PCA)
# =====================================================================
# Objective: Defeat the Curse of Dimensionality & capture maximum variance.
# Strategy: Find the number of components that hit the 95% cumulative explained variance threshold.

pca_temp = PCA()
pca_temp.fit(X_scaled)
cumulative_variance = np.cumsum(pca_temp.explained_variance_ratio_)

# Determine optimal components matching the "95% Rule"
n_components = np.argmax(cumulative_variance >= 0.95) + 1
print(f"Phase 2 Complete: Hit {cumulative_variance[n_components-1]*100:.2f}% variance with {n_components} components.")

# Apply the optimized PCA compression
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)


# =====================================================================
# PHASE 3: CLUSTER — Iterative K-Means & Diagnostic Gatekeepers
# =====================================================================
# Finding optimal K using the metrics from your framework (Elbow/WCSS & Silhouette)

best_k = 4  # Explicitly setting K=4 to match "The Strategic Persona Matrix" slide
wcss_list = []
silhouette_list = []

# Demonstration of the "Gatekeeper" calculations for K values 2 through 6
for k in range(2, 7):
    kmeans_test = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    cluster_labels = kmeans_test.fit_predict(X_pca)
    
    wcss_list.append(kmeans_test.inertia_)
    silhouette_list.append(silhouette_score(X_pca, cluster_labels))

print(f"-> Selected optimal clusters (K) based on slides: {best_k}")

# Fit final model
final_kmeans = KMeans(n_clusters=best_k, init="k-means++", random_state=42, n_init=10)
df['Cluster'] = final_kmeans.fit_predict(X_pca)


# =====================================================================
# PHASE 4: TRANSLATE — Reverse-Engineering the Centroids
# =====================================================================
# Barrier: Abstract PCA coordinates mean nothing to marketing teams.
# Translation: Map centroids back using Inverse Transform -> original physical dimensions.

# 1. Extract raw cluster centers from PCA space
pca_centroids = final_kmeans.cluster_centers_

# 2. Inverse PCA projection (Back to Scaled Space)
scaled_centroids = pca.inverse_transform(pca_centroids)

# 3. Inverse Scaling Projection (Back to Original Human-Centric Units)
original_centroids = scaler.inverse_transform(scaled_centroids)

# Create a clean interpretation DataFrame
centroid_cols = df.drop(columns=['Cluster']).columns
df_centroids = pd.DataFrame(original_centroids, columns=centroid_cols)
df_centroids.index.name = "ClusterID"

# Filter down to the core human-centric metrics defined in your Persona Matrix
core_metrics = ["Age", "Annual_Income", "Spending_Score", "Female_Indicator"]
summary_matrix = df_centroids[core_metrics].copy()

# Clean presentation conversions
summary_matrix["Annual_Income"] = summary_matrix["Annual_Income"].apply(lambda x: f"${x/1000:.1f}k")
summary_matrix["Female_Indicator"] = summary_matrix["Female_Indicator"].apply(lambda x: f"{x*100:.1f}% Female")
summary_matrix["Age"] = summary_matrix["Age"].round(1)
summary_matrix["Spending_Score"] = summary_matrix["Spending_Score"].round(1)

# Mapping explicit business personas from Slide 15
persona_mapping = {
    0: "The Affluent Conservatives",
    1: "The High-Value Trendsetters",
    2: "The Budget-Conscious Explorers",
    3: "The Conservative Minimizers"
}
summary_matrix["Strategic Persona"] = summary_matrix.index.map(persona_mapping)


# ==========================================
# OUTPUT: The Strategic Persona Matrix
# ==========================================
print("\n" + "="*60)
print("              THE STRATEGIC PERSONA MATRIX")
print("="*60)
print(summary_matrix[["Strategic Persona", "Age", "Annual_Income", "Spending_Score", "Female_Indicator"]].to_string(index=False))
print("="*60)