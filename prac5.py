import pandas as pd
from sklearn.preprocessing import StandardScaler

print("--- Practical 5: Feature Scaling ---")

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

print(f"\n--- Original Data (X) - First 5 Rows ---")
print(X.head().to_string())

print(f"\n--- Original Data (X) - Statistics ---")
print(X.describe().to_string())
print("\nNote the very different means and standard deviations above.")


# --- 2. Initialize and Apply StandardScaler ---
print("\nApplying StandardScaler...")
scaler = StandardScaler()

# Fit the scaler to the data and transform it
X_scaled_array = scaler.fit_transform(X)

# Convert the resulting numpy array back to a pandas DataFrame for easy inspection
X_scaled_df = pd.DataFrame(X_scaled_array, columns=selected_features)

# --- 3. Display Results ---
print(f"\n--- Scaled Data (X_scaled_df) - First 5 Rows ---")
print(X_scaled_df.head().to_string())

print(f"\n--- Scaled Data (X_scaled_df) - Statistics ---")
print(X_scaled_df.describe().to_string())
print("\nObservation: All features now have a mean of ~0.0 and a std dev of 1.0.")

print("\n--- Practical 5 Complete ---")