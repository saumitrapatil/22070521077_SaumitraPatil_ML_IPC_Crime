import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

print("--- Practical 8: Ridge Regression (L2 Regularization) ---")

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
    "Cruelty By Husband Or His Relatives (crlty_husbnd_relatives)", # Using the name from the notebook
    "Criminal Intimidation (criminal_intimidation)",
    "Offences Related To Mischief (ofnc_mischief)",
    "Culpable Homicide Not Amounting To Murder (clpbl_hmcrd_not_amt_murder)"
]

# Verify columns exist before proceeding
missing_cols = [col for col in selected_features if col not in ipc_df.columns]
if missing_cols:
    print(f"Error: The following feature columns were not found in the CSV: {missing_cols}")
    # Attempt to find the correct column name for 'Cruelty' if it failed
    if "Cruelty By Husband Or His Relatives (crlty_husbnd_relatives)" in missing_cols:
        if "Cruelty By Husband Or His Relatives (crlty_husb_relatives)" in ipc_df.columns:
            selected_features[4] = "Cruelty By Husband Or His Relatives (crlty_husb_relatives)"
            print("Warning: Substituted 'crlty_husb_relatives' column name.")
        else:
            print("Could not find a valid 'Cruelty' column. Exiting.")
            exit()
    else:
         exit()
         
# Re-run check
missing_cols = [col for col in selected_features if col not in ipc_df.columns]
if missing_cols:
     print(f"Error: Still missing columns: {missing_cols}")
     exit()

X_raw = ipc_df[selected_features]

# --- 2. Apply Transformations from Previous Practicals ---
y_log = np.log1p(y_raw)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
print("\nTarget transformed (log1p) and Features scaled (StandardScaler).")

# --- 3. Split the Data ---
X_train, X_test, y_train_log, y_test_log, y_train_raw, y_test_raw = train_test_split(
    X_scaled, y_log, y_raw, test_size=0.2, random_state=42
)
print("Data split into training and testing sets (80/20).")

# --- 4. Train the RidgeCV Model ---
print("\nTraining RidgeCV model...")
# Define a range of alphas to test
alphas_to_test = np.logspace(-3, 3, 100) # 100 values from 0.001 to 1000

# Initialize RidgeCV
# cv=None uses Leave-One-Out Cross-Validation (LOOCV), which is efficient for Ridge
ridge_cv = RidgeCV(alphas=alphas_to_test, store_cv_results=True, cv=None)

# Fit the model
ridge_cv.fit(X_train, y_train_log)

# --- 5. Evaluate the Model ---
print("Evaluating model...")

# Get the best alpha
best_alpha = ridge_cv.alpha_

# Predict on the LOG scale
y_pred_log = ridge_cv.predict(X_test)

# Calculate R2 on the LOG scale
r2_log_scale = r2_score(y_test_log, y_pred_log)

# Reverse-transform predictions to ORIGINAL scale
y_pred_orig = np.expm1(y_pred_log)
y_pred_orig[y_pred_orig < 0] = 0 # Correct for potential negative predictions

# Calculate MSE and RMSE on the ORIGINAL scale
mse_orig_scale = mean_squared_error(y_test_raw, y_pred_orig)
rmse_orig_scale = np.sqrt(mse_orig_scale)

print("\n--- Model Evaluation Results (Ridge) ---")
print(f"  Best Alpha selected: {best_alpha:.4f}")
print(f"  R-squared (on log-scale): {r2_log_scale:.4f}")
print(f"  RMSE (on original scale): {rmse_orig_scale:.2f} crimes")
print("\nNote: Compare these results to Practical 7.")
print("The RMSE should be very similar, but this model is more robust to multicollinearity.")

# Display coefficients
print("\n--- Ridge Coefficients ---")
ridge_coefs = dict(zip(selected_features, ridge_cv.coef_))
print(pd.Series(ridge_coefs).to_string())

print("\n--- Practical 8 Complete ---")