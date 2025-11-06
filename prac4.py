import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("--- Practical 4: Diagnosing Feature Multicollinearity ---")

# --- Load Data ---
try:
    ipc_df = pd.read_csv("Districtwise IPC crimes 2017 onwards_Sample_Data.csv")
except FileNotFoundError:
    print("Error: The file 'Districtwise IPC crimes 2017 onwards_Sample_Data.csv' was not found.")
    # Exit or handle the error as appropriate
    exit()

# --- 1. Select features (from notebook cell 4) ---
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
    exit()

X = ipc_df[selected_features]

# --- 2. Calculate Correlation Matrix ---
print("\nCalculating correlation matrix...")
corr_matrix = X.corr()

# --- 3. Generate Heatmap ---
print("Generating heatmap...")
plt.figure(figsize=(12, 10))
sns.heatmap(
    corr_matrix, 
    annot=True,     # Show the correlation values on the map
    fmt='.2f',      # Format values to 2 decimal places
    cmap='coolwarm', # Use a blue-to-red color scheme
    vmin=-1,        # Set min value of color bar to -1
    vmax=1          # Set max value of color bar to +1
)
plt.title('Correlation Heatmap of Independent Features (X)', fontsize=16)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout() # Adjust layout to prevent labels from being cut off
plt.savefig('practical_4_correlation_heatmap.png')
plt.clf() # Clear the figure
print("Saved 'practical_4_correlation_heatmap.png'")
print("Note: Look for values close to 1.0 or -1.0 (off the main diagonal) to identify high correlation.")

print("\n--- Practical 4 Complete ---")