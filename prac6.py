import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

print("--- Practical 6: Re-running OLS (The 'Fixed' Model) ---")

# --- Load Data ---
try:
    ipc_df = pd.read_csv("Districtwise IPC crimes 2017 onwards_Sample_Data.csv")
except FileNotFoundError:
    print("Error: The file 'Districtwise IPC crimes 2017 onwards_Sample_Data.csv' was not found.")
    # Exit or handle the error as appropriate
    exit()

# --- 1. Define target (Y) and features (X) ---
y_raw = ipc_df["Other Ipc Crimes (other_ipc_crimes)"]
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

X_raw = ipc_df[selected_features]

# --- 2. Apply Transformations from Previous Practicals ---

# From Practical 3: Transform the target variable
y_log = np.log1p(y_raw)
print("\nTarget variable transformed (np.log1p).")

# From Practical 5: Scale the features
scaler = StandardScaler()
X_scaled_array = scaler.fit_transform(X_raw)
X_scaled = pd.DataFrame(X_scaled_array, columns=selected_features)
print("Features scaled (StandardScaler).")


# --- 3. Run the 'Fixed' OLS Model ---
print("\nRunning 'fixed' OLS model...")

# Add the constant (intercept) to our SCALED features
X_ols = sm.add_constant(X_scaled) 

# Fit the OLS model on the SCALED features (X_ols) and LOG-TRANSFORMED target (y_log)
ols_model_fixed = sm.OLS(y_log, X_ols).fit()

# --- 4. Display the New Summary ---
print("\n--- OLS Model Summary (After Fixing Data) ---")
print(ols_model_fixed.summary())
print("\nCompare this summary to the one from Practical 1.")
print("Key things to check:")
print("1. R-squared (should be much higher).")
print("2. P>|t| (P-values, should be < 0.05 for many features).")
print("3. Skew, Kurtosis (should be near 0 and 3, respectively).")
print("4. Cond. No. (should be much lower).")

print("\n--- Practical 6 Complete ---")