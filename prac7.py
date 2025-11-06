import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

print("--- Practical 7: Multiple Linear Regression (The Right Way) ---")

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
    "Cruelty By Husband Or His Relatives (crlty_husb_relatives)", # Corrected name based on file
    "Criminal Intimidation (criminal_intimidation)",
    "Offences Related To Mischief (ofnc_mischief)",
    "Culpable Homicide Not Amounting To Murder (clpbl_hmcrd_not_amt_murder)"
]

# A quick check to see if the column from the notebook exists, if not, use the one I found
if "Cruelty By Husband Or His Relatives (crlty_husbnd_relatives)" in ipc_df.columns:
    selected_features[4] = "Cruelty By Husband Or His Relatives (crlty_husbnd_relatives)"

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
X_scaled = scaler.fit_transform(X_raw)
print("Features scaled (StandardScaler).")


# --- 3. Split the Data ---
# We split both the log-transformed y and the raw y to use for evaluation
X_train, X_test, y_train_log, y_test_log, y_train_raw, y_test_raw = train_test_split(
    X_scaled, y_log, y_raw, test_size=0.2, random_state=42
)
print("Data split into training and testing sets (80/20).")

# --- 4. Train the 'Fixed' sklearn Model ---
print("\nTraining sklearn LinearRegression model...")
mlr_fixed = LinearRegression()
mlr_fixed.fit(X_train, y_train_log)

# --- 5. Evaluate the Model ---
print("Evaluating model...")

# Predict on the LOG scale
y_pred_log = mlr_fixed.predict(X_test)

# Calculate R2 on the LOG scale (this is what the model was optimized for)
r2_log_scale = r2_score(y_test_log, y_pred_log)

# Reverse-transform predictions to ORIGINAL scale
y_pred_orig = np.expm1(y_pred_log)
# Ensure no negative predictions (can happen with log-linear models)
y_pred_orig[y_pred_orig < 0] = 0 

# Calculate MSE and RMSE on the ORIGINAL scale
mse_orig_scale = mean_squared_error(y_test_raw, y_pred_orig)
rmse_orig_scale = np.sqrt(mse_orig_scale)

# Get RMSE from Practical 1 for comparison
rmse_practical_1 = np.sqrt(18044828) # From Pr-1 output

print("\n--- Model Evaluation Results ---")
print(f"  R-squared (on log-scale): {r2_log_scale:.4f}")
print("  Note: This shows the % of variance explained in the log-transformed target.")
print("\n--- Error on Original Scale (Number of Crimes) ---")
print(f"  RMSE (Practical 1, raw data): {rmse_practical_1:.2f} crimes")
print(f"  RMSE (Practical 7, fixed data): {rmse_orig_scale:.2f} crimes")
print("  Note: RMSE is the typical error, in 'number of crimes'. A lower value is better.")


print("\n--- Practical 7 Complete ---")