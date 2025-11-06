import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

print("--- Practical 10: Feature Engineering ---")

# --- Load Data ---
try:
    ipc_df = pd.read_csv("Districtwise IPC crimes 2017 onwards_Sample_Data.csv")
except FileNotFoundError:
    print("Error: The file 'Districtwise IPC crimes 2017 onwards_Sample_Data.csv' was not found.")
    exit()

# --- 1. Define target (Y) and features (X) ---
# Robustly resolve the target column by matching the alias inside parentheses
target_col = None
preferred_target = "Other Ipc crimes (other_ipc_crimes)"
if preferred_target in ipc_df.columns:
    target_col = preferred_target
else:
    for col in ipc_df.columns:
        if re.search(r"\(other_ipc_crimes\)", col, flags=re.IGNORECASE):
            target_col = col
            break
if target_col is None:
    raise KeyError(
        "Target column for 'other_ipc_crimes' not found. Available columns: "
        + ", ".join(map(str, ipc_df.columns))
    )

y_raw = ipc_df[target_col]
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
         
X_raw = ipc_df[selected_features].copy() # Use .copy() to avoid SettingWithCopyWarning
y_log = np.log1p(y_raw) # From Practical 3
print("\nLoaded raw X and log-transformed y.")

# --- 2. Engineer New Features ---
print("Engineering new features...")

# Create Totals
X_raw['Total_Violent_Crime'] = X_raw['Murder (murder)'] + X_raw['Hit And Run (hit_and_run)'] + X_raw['Culpable Homicide Not Amounting To Murder (clpbl_hmcrd_not_amt_murder)']
X_raw['Total_Property_Crime'] = X_raw['Arson (arson)'] + X_raw['Criminal Trespass (criminal_trespass)'] + X_raw['Offences Related To Mischief (ofnc_mischief)']
# Use the resolved cruelty column name from selected_features[4]
cruelty_col = selected_features[4]
X_raw['Total_Interpersonal_Crime'] = X_raw[cruelty_col] + X_raw['Criminal Intimidation (criminal_intimidation)']
X_raw['Total_All_Selected_Crimes'] = X_raw[selected_features].sum(axis=1)

# Create Ratios
# Add a small number (1e-6) to avoid division by zero
X_raw['Violent_Crime_Ratio'] = X_raw['Total_Violent_Crime'] / (X_raw['Total_All_Selected_Crimes'] + 1e-6)
X_raw['Property_Crime_Ratio'] = X_raw['Total_Property_Crime'] / (X_raw['Total_All_Selected_Crimes'] + 1e-6)

print(f"Original number of features: {len(selected_features)}")
print(f"New number of features: {len(X_raw.columns)}")
print("New features created:", ['Total_Violent_Crime', 'Total_Property_Crime', 'Total_Interpersonal_Crime', 'Total_All_Selected_Crimes', 'Violent_Crime_Ratio', 'Property_Crime_Ratio'])


# --- 3. Split the Data (with new features) ---
# NOTE: We do NOT need to scale data for Random Forest.
X_train, X_test, y_train_log, y_test_log, y_train_raw, y_test_raw = train_test_split(
    X_raw, y_log, y_raw, test_size=0.2, random_state=42
)
print("\nData split into training and testing sets (80/20).")

# --- 4. Train the RandomForestRegressor Model ---
print("Training RandomForestRegressor on *new* feature set...")
rf_eng = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_eng.fit(X_train, y_train_log)

# --- 5. Evaluate the Model ---
print("Evaluating model...")
y_pred_log = rf_eng.predict(X_test)
y_pred_orig = np.expm1(y_pred_log)
y_pred_orig[y_pred_orig < 0] = 0

r2_log_scale = r2_score(y_test_log, y_pred_log)
rmse_orig_scale = np.sqrt(mean_squared_error(y_test_raw, y_pred_orig))

print("\n--- Model Evaluation Results (Random Forest + Engineered Features) ---")
print(f"  R-squared (on log-scale): {r2_log_scale:.4f}")
print(f"  RMSE (on original scale): {rmse_orig_scale:.2f} crimes")
print("\nNote: Compare this to the RMSE from Practical 9. It should be lower.")

# --- 6. New Feature Importances ---
print("\n--- New Feature Importances ---")
importances = rf_eng.feature_importances_
feature_imp_series = pd.Series(importances, index=X_raw.columns).sort_values(ascending=False)
print(feature_imp_series.to_string())
print("\nNote: Check if the new engineered features (e.g., 'Total_All_Selected_Crimes') are high on this list.")

print("\n--- Practical 10 Complete ---")