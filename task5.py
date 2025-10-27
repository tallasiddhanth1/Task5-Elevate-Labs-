# ==============================
# Exploratory Data Analysis (EDA)
# ==============================

# Importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# For better visualization
sns.set(style="whitegrid", palette="Set2")

# ------------------------------
# a. Load the dataset
# ------------------------------
data = pd.read_csv("train.csv")

# Display first few rows
print("First 5 rows of data:")
print(data.head())

# Dataset shape
print("\nShape of dataset:", data.shape)

# ------------------------------
# b. Basic info and stats
# ------------------------------
print("\nDataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe(include='all'))

# Check for missing values
print("\nMissing Values:")
print(data.isnull().sum())

# ------------------------------
# c. Value counts for categorical columns
# ------------------------------
print("\nValue Counts for Categorical Columns:")
for col in data.select_dtypes(include='object').columns:
    print(f"\n{col}:\n", data[col].value_counts())

# ------------------------------
# d. Visualizations
# ------------------------------

# 1. Pairplot — to visualize pairwise relationships
print("\nGenerating pairplot (this may take time)...")
sns.pairplot(data, diag_kind='kde')
plt.suptitle("Pairplot of Numerical Features", y=1.02)
plt.show()

# 2. Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# 3. Histograms for all numerical columns
data.hist(figsize=(12,10), bins=30, color='skyblue', edgecolor='black')
plt.suptitle("Histograms of Numerical Columns")
plt.show()

# 4. Boxplots to identify outliers
numeric_cols = data.select_dtypes(include=np.number).columns
plt.figure(figsize=(12,6))
for col in numeric_cols:
    sns.boxplot(data=data, x=col)
    plt.title(f"Boxplot of {col}")
    plt.show()

# 5. Scatter plots (example: between first two numeric columns)
if len(numeric_cols) >= 2:
    plt.figure(figsize=(8,5))
    sns.scatterplot(data=data, x=numeric_cols[0], y=numeric_cols[1], hue=data.select_dtypes(include='object').columns[0] if len(data.select_dtypes(include='object').columns) > 0 else None)
    plt.title(f"Scatterplot: {numeric_cols[0]} vs {numeric_cols[1]}")
    plt.show()

# ------------------------------
# e. Observations Template
# ------------------------------

print("\n--- Observations ---")
print("1. Data has", data.shape[0], "rows and", data.shape[1], "columns.")
print("2. Missing values were found in:", list(data.columns[data.isnull().any()]))
print("3. Based on heatmap, highly correlated variables indicate potential multicollinearity.")
print("4. Boxplots reveal presence of outliers in certain features.")
print("5. Pairplots and scatterplots help in identifying linear/non-linear relationships.")
print("6. Skewness in histograms shows distribution pattern of numeric features.")

# ------------------------------
# f. Summary of Findings
# ------------------------------

print("\n--- Summary of Findings ---")
print("EDA revealed insights into data types, distributions, missing values, and relationships between variables.")
print("Correlation heatmap helps to understand which features are strongly related.")
print("Boxplots identify potential outliers that may affect model performance.")
print("Histograms and pairplots show how features are distributed and interrelated.")
print("Next steps: Handle missing values, treat outliers, and encode categorical variables for modeling.")
