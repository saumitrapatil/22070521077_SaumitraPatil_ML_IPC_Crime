import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

print("--- Practical 12: Dimensionality Reduction (PCA) ---")

# --- Load Data ---
try:
    ipc_df = pd.read_csv("Districtwise IPC crimes 2017 onwards_Sample_Data.csv")
except FileNotFoundError:
    print("Error: The file 'Districtwise IPC crimes 2017 onwards_Sample_Data.csv' was not found.")
    exit()

# --- 1. Select and Scale Features (from Practicals 1 & 5) ---
selected_features = [
    "Murder (murder)",
    "Hit And Run (hit_and_run)",
    "Arson (arson)",
    "Criminal Trespass (criminal_trespass)",
    "Cruelty By Husband Or His Relatives (crlty_husbnd_relatives)",
    "Criminal Intimidation (criminal_intimidation)",
    "Offences Related To Mischief (ofnc_mischief)",
    "Culpable Homicide Not Amounting To Murder (clpbl_hmcrd_not_amt_murder)"
]

# Verify columns exist before proceeding
missing_cols = [col for col in selected_features if col not in ipc_df.columns]
if missing_cols:
    print(f"Error: The following feature columns were not found in the CSV: {missing_cols}")
    if "Cruelty By Husband Or His Relatives (crlty_husbnd_relatives)" in missing_cols:
        if "Cruelty By Husband Or His Relatives (crlty_husb_relatives)" in ipc_df.columns:
            selected_features[4] = "Cruelty By Husband Or His Relatives (crlty_husb_relatives)"
            print("Warning: Substituted 'crlty_husb_relatives' column name.")
        else:
            print("Could not find a valid 'Cruelty' column. Exiting.")
            exit()
    else:
         exit()
         
X_raw = ipc_df[selected_features].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
print("\nFeatures loaded and scaled (StandardScaler).")

# --- 2. Get Cluster Labels (from Practical 11) ---
# We run K-Means again to get the labels for coloring the plot.
# We will use k=4 (as in the Practical 11 example)
optimal_k = 4
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)
print(f"Cluster labels from K-Means (k={optimal_k}) generated.")

# --- 3. Apply PCA ---
print("Applying PCA to reduce 8 features to 2...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# --- 4. Analyze Explained Variance ---
explained_variance = pca.explained_variance_ratio_
total_explained_variance = explained_variance.sum()

print("\n--- PCA Results ---")
print(f"  Variance explained by PC1: {explained_variance[0]:.2%}")
print(f"  Variance explained by PC2: {explained_variance[1]:.2%}")
print(f"  Total variance explained by 2 components: {total_explained_variance:.2%}")
print("  Note: This shows how much of the original 8 features' information is captured.")

# --- 5. Create Visualization ---
print("\nGenerating 2D PCA scatter plot...")
# Create a DataFrame for plotting
pca_df = pd.DataFrame(
    data=X_pca, 
    columns=['Principal Component 1 (PC1)', 'Principal Component 2 (PC2)']
)
# Add the cluster labels
pca_df['Cluster'] = cluster_labels
# Convert cluster labels to string for categorical coloring
pca_df['Cluster'] = pca_df['Cluster'].astype(str)

plt.figure(figsize=(12, 8))
sns.scatterplot(
    x='Principal Component 1 (PC1)', 
    y='Principal Component 2 (PC2)',
    hue='Cluster',
    palette='deep', # Use a distinct color palette
    data=pca_df,
    s=100, # Marker size
    alpha=0.7 # Marker transparency
)
plt.title(f'PCA of Crime Features (2 Components) - {total_explained_variance:.0%} Explained Variance', fontsize=16)
plt.xlabel('Principal Component 1', fontsize=12)
plt.ylabel('Principal Component 2', fontsize=12)
plt.legend(title='Cluster')
plt.grid(True)
plt.savefig('practical_12_pca_cluster_plot.png')
plt.clf() # Clear the figure
print("Saved 'practical_12_pca_cluster_plot.png'")
print("Note: The plot shows all 500 districts. Check if the clusters are visually separated.")

print("\n--- Practical 12 Complete ---")