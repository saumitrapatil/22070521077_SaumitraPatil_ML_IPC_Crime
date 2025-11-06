# Machine Learning Practicals - Project Overview

This is a progressive ML course working with **Indian district-wise IPC crime data**. The goal is to predict "Other IPC Crimes" based on 8 different crime types.

## Dataset
- **File:** `Districtwise IPC crimes 2017 onwards_Sample_Data.csv`
- **Target Variable:** Other IPC Crimes (other_ipc_crimes)
- **Features:** 8 crime types including Murder, Hit and Run, Arson, Criminal Trespass, Cruelty, Criminal Intimidation, Mischief, and Culpable Homicide

---

## Practicals Breakdown

### Practical 1: Baseline Model
**What it does:**
- Runs Simple Linear Regression (SLR), Multiple Linear Regression (MLR), and OLS
- Establishes initial model performance metrics

**Why these methods:**
- Establishes a baseline to compare improvements later
- OLS from statsmodels provides detailed diagnostics (p-values, skew, kurtosis)
- Shows initial poor performance that needs fixing

**Key files:** `prac1.py`

---

### Practical 2: Diagnosing the Target Variable
**What it does:**
- Creates histograms and boxplots of raw target data
- Computes descriptive statistics

**Why these methods:**
- **Histogram + KDE:** Reveals distribution shape (right-skewed)
- **Boxplot:** Shows outliers and data spread
- Mean >> Median confirms the skew problem

**Key files:** `prac2.py`
**Output:** `practical_2_histogram_raw.png`, `practical_2_boxplot_raw.png`

---

### Practical 3: Transforming the Target Variable
**What it does:**
- Applies `np.log1p()` transformation to target variable

**Why this method:**
- **Log transformation** fixes right-skew → makes data more normal
- `log1p(x) = log(1+x)` handles zero values (log(0) is undefined)
- Makes mean ≈ median (symmetrical distribution)
- Improves linear model assumptions

**Key files:** `prac3.py`
**Output:** `practical_3_histogram_log.png`, `practical_3_boxplot_log.png`

---

### Practical 4: Diagnosing Multicollinearity
**What it does:**
- Creates correlation heatmap of features
- Calculates correlation matrix

**Why this method:**
- **Correlation matrix** detects multicollinearity (features highly correlated with each other)
- High correlation (close to ±1) causes unstable coefficients in linear models
- Visual heatmap makes patterns obvious
- Helps identify redundant features

**Key files:** `prac4.py`
**Output:** `practical_4_correlation_heatmap.png`

---

### Practical 5: Feature Scaling
**What it does:**
- Applies `StandardScaler` to features
- Transforms all features to have mean=0 and std=1

**Why this method:**
- **StandardScaler** normalizes features with different scales
- Necessary when features have different ranges (e.g., murders vs mischief counts)
- Improves convergence for many algorithms
- Essential for distance-based algorithms (later clustering)
- Prevents features with larger scales from dominating

**Key files:** `prac5.py`

---

### Practical 6: Re-running OLS (The Fixed Model)
**What it does:**
- Runs OLS with log-transformed target + scaled features
- Compares results to Practical 1

**Why:**
- Shows improvement from Practicals 3 & 5
- Higher R², lower condition number, better p-values
- Demonstrates importance of data preprocessing
- Validates that transformations worked

**Key files:** `prac6.py`

---

### Practical 7: Multiple Linear Regression (The Right Way)
**What it does:**
- Implements proper train-test split
- Transforms data correctly
- Evaluates on both log and original scales

**Why these methods:**
- **Train-test split:** Prevents overfitting, tests generalization
- **Evaluation on original scale:** RMSE in "crime counts" is interpretable
- Uses `np.expm1()` to reverse log transformation
- Proper ML workflow: transform → split → train → evaluate

**Key files:** `prac7.py`

---

### Practical 8: Ridge Regression (L2 Regularization)
**What it does:**
- Applies Ridge regression with cross-validation
- Automatically selects best alpha parameter

**Why this method:**
- **Ridge/L2 regularization** shrinks coefficients → handles multicollinearity
- **RidgeCV** auto-selects best alpha via cross-validation
- More robust than OLS when features are correlated
- Prevents overfitting by penalizing large coefficients
- Similar performance to MLR but more stable

**Key files:** `prac8.py`

---

### Practical 9: Non-Linear Modeling (Random Forest)
**What it does:**
- Uses Random Forest ensemble tree-based model
- Calculates feature importances

**Why this method:**
- **Random Forest** captures non-linear relationships (unlike linear models)
- Handles feature interactions automatically
- No scaling needed (tree-based methods are scale-invariant)
- Provides feature importances
- Typically achieves best performance so far
- Robust to outliers

**Key files:** `prac9.py`

---

### Practical 10: Feature Engineering
**What it does:**
- Creates new features (totals and ratios)
- Trains Random Forest with expanded feature set

**Why this method:**
- **Engineered features** capture domain knowledge
- **Totals:** Aggregates of Violent/Property/Interpersonal crimes
- **Ratios:** Relative proportions (more informative than raw counts)
- Boosts Random Forest performance
- Demonstrates that better features > better algorithms

**Key files:** `prac10.py`

---

### Practical 11: K-Means Clustering (Unsupervised Learning)
**What it does:**
- Applies K-Means clustering to group districts
- Uses Elbow Method to find optimal k
- Analyzes cluster profiles

**Why these methods:**
- **K-Means** finds natural groupings in data (no labels needed)
- **Elbow method** determines optimal k (where inertia drop flattens)
- Reveals district "crime profiles" (e.g., high-arson cluster)
- Different goal: pattern discovery vs prediction
- Useful for understanding data structure

**Key files:** `prac11.py`
**Output:** `practical_11_elbow_plot.png`

---

### Practical 12: Dimensionality Reduction (PCA)
**What it does:**
- Reduces 8 features to 2 principal components
- Visualizes clusters in 2D space
- Calculates explained variance

**Why this method:**
- **PCA** compresses dimensions while retaining variance
- Enables 2D visualization of high-dimensional data
- Shows cluster separation visually
- Explains how much information is captured (e.g., 75% variance)
- Useful for interpretation and visualization

**Key files:** `prac12.py`
**Output:** `practical_12_pca_cluster_plot.png`

---

## Why This Progression?

1. **Diagnosis → Fix → Improve:** Systematically addresses data problems
2. **Linear → Non-linear:** Progresses from simple to complex models
3. **Supervised → Unsupervised:** Covers both prediction and pattern discovery
4. **Theory → Practice:** Each practical reinforces a key ML concept

## Key Learning Outcomes

- **Data Preprocessing:** Handle skewed data, scale features, detect multicollinearity
- **Regression Models:** Linear, Ridge, Random Forest
- **Model Evaluation:** R², MSE, RMSE on different scales
- **Feature Engineering:** Create domain-specific features
- **Unsupervised Learning:** Clustering and dimensionality reduction
- **Visualization:** Diagnose problems and communicate results

## Running the Practicals

Each practical can be run independently:

```bash
python prac1.py
python prac2.py
# ... and so on
```

Some practicals generate visualization outputs (PNG files) saved in the current directory.

## Requirements

```bash
pandas
numpy
matplotlib
seaborn
scikit-learn
statsmodels
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
```
