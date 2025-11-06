import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("--- Practical 3: Transforming the Target Variable ---")

# --- Load Data ---
try:
    ipc_df = pd.read_csv("Districtwise IPC crimes 2017 onwards_Sample_Data.csv")
except FileNotFoundError:
    print("Error: The file 'Districtwise IPC crimes 2017 onwards_Sample_Data.csv' was not found.")
    # Exit or handle the error as appropriate
    exit()

# Isolate the target variable
y = ipc_df["Other Ipc Crimes (other_ipc_crimes)"]

# --- 1. Apply Log Transformation ---
# We use np.log1p() which calculates log(1 + x)
# This is essential to handle any crime counts that are 0 (since log(0) is undefined)
y_log = np.log1p(y)

print("\n--- Descriptive Statistics for Transformed Target (y_log) ---")
print(y_log.describe().to_string())
print(f"\nOriginal Mean: {y.mean():.2f}")
print(f"Original Median: {y.median():.2f}")
print(f"\nTransformed Mean: {y_log.mean():.2f}")
print(f"Transformed Median: {y_log.median():.2f}")
print("Observation: The transformed mean and median are now very close, indicating a symmetrical distribution.")

# --- 2. Generate Histogram for Transformed Data ---
print("\nGenerating plots for transformed data...")
plt.figure(figsize=(10, 6))
sns.histplot(y_log, kde=True, bins=50)
plt.title('Histogram of Transformed Target (log(1 + y))', fontsize=16)
plt.xlabel('Log-Transformed "Other Ipc Crimes"', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.savefig('practical_3_histogram_log.png')
plt.clf() # Clear the figure
print("Saved 'practical_3_histogram_log.png'")
print("Note: This plot should look much more like a 'bell curve'.")

# --- 3. Generate Box Plot for Transformed Data ---
plt.figure(figsize=(10, 6))
sns.boxplot(x=y_log)
plt.title('Box Plot of Transformed Target (log(1 + y))', fontsize=16)
plt.xlabel('Log-Transformed "Other Ipc Crimes"', fontsize=12)
plt.savefig('practical_3_boxplot_log.png')
plt.clf() # Clear the figure
print("Saved 'practical_3_boxplot_log.png'")
print("Note: This plot should show a centered box and fewer extreme outliers.")

print("\n--- Practical 3 Complete ---")