import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("--- Practical 2: Diagnosing the Target Variable ---")

# --- Load Data ---
try:
    ipc_df = pd.read_csv("Districtwise IPC crimes 2017 onwards_Sample_Data.csv")
except FileNotFoundError:
    print("Error: The file 'Districtwise IPC crimes 2017 onwards_Sample_Data.csv' was not found.")
    # Exit or handle the error as appropriate
    exit()

# Isolate the target variable
y = ipc_df["Other Ipc Crimes (other_ipc_crimes)"]

# --- 1. Print descriptive statistics ---
print("\n--- Descriptive Statistics for Target Variable ---")
print(y.describe().to_string())
print(f"\nMean: {y.mean():.2f}")
print(f"Median (50%): {y.median():.2f}")
print("Observation: The mean is much larger than the median, confirming right-skew.")


# --- 2. Generate Histogram ---
print("\nGenerating plots...")
plt.figure(figsize=(10, 6))
sns.histplot(y, kde=True, bins=50)
plt.title('Histogram of Target Variable (Raw Data)', fontsize=16)
plt.xlabel('Number of "Other Ipc Crimes"', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.savefig('practical_2_histogram_raw.png')
plt.clf() # Clear the figure
print("Saved 'practical_2_histogram_raw.png'")
print("Note: This plot will show a large pile on the left and a long right tail.")

# --- 3. Generate Box Plot ---
plt.figure(figsize=(10, 6))
sns.boxplot(x=y)
plt.title('Box Plot of Target Variable (Raw Data)', fontsize=16)
plt.xlabel('Number of "Other Ipc Crimes"', fontsize=12)
plt.savefig('practical_2_boxplot_raw.png')
plt.clf() # Clear the figure
print("Saved 'practical_2_boxplot_raw.png'")
print("Note: This plot will show the box compressed to the left and many outliers.")

print("\n--- Practical 2 Complete ---")