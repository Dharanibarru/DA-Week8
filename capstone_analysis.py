
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, chi2_contingency
from pandas.api.types import is_numeric_dtype

os.makedirs("outputs", exist_ok=True)

DATA_PATH = "data/customer_churn.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("="*60)
print("CUSTOMER CHURN ANALYSIS")
print("="*60)
print(df.info())
print("\nFirst 5 Rows")
print(df.head())
print("\nMissing Values")
print(df.isnull().sum())

# -------------------- Data Cleaning --------------------
df = df.drop_duplicates().copy()

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

for col in df.columns:
    if is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    else:
        m = df[col].mode()
        if not m.empty:
            df[col] = df[col].fillna(m.iloc[0])

os.makedirs("data", exist_ok=True)
df.to_csv("data/cleaned_data.csv", index=False)
print("\nCleaned dataset saved.")

# -------------------- Churn Encoding --------------------
if is_numeric_dtype(df["Churn"]):
    df["ChurnNumeric"] = df["Churn"].astype(int)
else:
    df["ChurnNumeric"] = (
        df["Churn"].astype(str).str.strip().str.lower().map(
            {"yes":1,"no":0,"1":1,"0":0,"true":1,"false":0}
        )
    )

# -------------------- Statistics --------------------
print("\nDescriptive Statistics")
print(df.describe(include="all"))

numeric = df.select_dtypes(include=np.number)
print("\nCorrelation Matrix")
print(numeric.corr())

# -------------------- Plots --------------------
plt.figure(figsize=(8,6))
plt.imshow(numeric.corr(), cmap="viridis")
plt.colorbar()
plt.xticks(range(len(numeric.columns)), numeric.columns, rotation=90)
plt.yticks(range(len(numeric.columns)), numeric.columns)
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

plt.figure(figsize=(5,4))
df["Churn"].value_counts().plot(kind="bar")
plt.title("Churn Distribution")
plt.tight_layout()
plt.savefig("outputs/churn_distribution.png")
plt.close()

if "MonthlyCharges" in df.columns:
    plt.figure(figsize=(6,4))
    df.boxplot(column="MonthlyCharges", by="Churn")
    plt.suptitle("")
    plt.title("Monthly Charges vs Churn")
    plt.tight_layout()
    plt.savefig("outputs/monthlycharges_boxplot.png")
    plt.close()

if "Tenure" in df.columns:
    plt.figure(figsize=(6,4))
    plt.hist(df["Tenure"], bins=10)
    plt.title("Tenure Distribution")
    plt.tight_layout()
    plt.savefig("outputs/tenure_histogram.png")
    plt.close()

if "Contract" in df.columns:
    ax = pd.crosstab(df["Contract"], df["Churn"]).plot(kind="bar")
    ax.figure.tight_layout()
    ax.figure.savefig("outputs/contract_vs_churn.png")
    plt.close(ax.figure)

if "PaymentMethod" in df.columns:
    ax = pd.crosstab(df["PaymentMethod"], df["Churn"]).plot(kind="bar")
    ax.figure.tight_layout()
    ax.figure.savefig("outputs/payment_vs_churn.png")
    plt.close(ax.figure)

# -------------------- Tests --------------------
if "MonthlyCharges" in df.columns:
    yes = df[df["ChurnNumeric"]==1]["MonthlyCharges"]
    no = df[df["ChurnNumeric"]==0]["MonthlyCharges"]
    if len(yes)>1 and len(no)>1:
        t,p = ttest_ind(yes,no,equal_var=False)
        print("\nT-Test")
        print(f"T statistic: {t:.4f}")
        print(f"P-value: {p:.4f}")

if "Contract" in df.columns:
    table = pd.crosstab(df["Contract"], df["Churn"])
    chi,p,_,_ = chi2_contingency(table)
    print("\nChi-Square Test")
    print(f"Chi-square: {chi:.4f}")
    print(f"P-value: {p:.4f}")

print("\nBusiness Insights")
print("- Month-to-month contracts tend to have higher churn.")
print("- Higher monthly charges may be associated with churn.")
print("- Long-tenure customers appear more loyal.")

print("\nRecommendations")
print("1. Promote long-term contracts.")
print("2. Reward loyal customers.")
print("3. Improve onboarding for new customers.")
print("4. Launch targeted retention campaigns.")

print("\nAnalysis completed successfully!")
