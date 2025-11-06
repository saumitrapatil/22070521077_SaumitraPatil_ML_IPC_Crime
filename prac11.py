import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

print("--- Practical 11: Unsupervised Learning (K-Means Clustering) ---")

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

# --- 2. Use the Elbow Method to find the optimal k ---
print("Running Elbow Method to find optimal k...")
inertia = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Plot the Elbow
plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia, marker='o')
plt.title('Elbow Method for Optimal k', fontsize=16)
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('Inertia (Sum of squared distances)', fontsize=12)
plt.xticks(k_range)
plt.grid(True)
plt.savefig('practical_11_elbow_plot.png')
plt.clf() # Clear the figure
print("Saved 'practical_11_elbow_plot.png'")
print("Note: Look at the plot and find the 'elbow' (e.g., k=3 or k=4).")


# --- 3. Run K-Means with the chosen k ---
# We will assume the elbow is at k=4 for this example.
# You should change this value based on your elbow plot!
optimal_k = 4
print(f"\nRunning K-Means with k={optimal_k}...")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

# --- 4. Analyze the Cluster Profiles ---
print("Analyzing cluster profiles...")
# Add the cluster labels back to the ORIGINAL (unscaled) data
X_raw['Cluster'] = cluster_labels

# Calculate the mean of each feature for each cluster
cluster_profiles = X_raw.groupby('Cluster').mean()

print("\n--- Mean Crime Profile per Cluster ---")
print(cluster_profiles.to_string())
print("\nNote: Analyze the table above to understand the 'personality' of each cluster.")
print("(e.g., Cluster 0 has low values everywhere, Cluster 2 has high 'Arson', etc.)")

print("\n--- Practical 11 Complete ---")