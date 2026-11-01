
import sys
sys.path.append("src")

import matplotlib.pyplot as plt
import seaborn as sns

from common import load_dataset

df, target = load_dataset()

print("\n========== DATASET INFORMATION ==========")

print("\nFirst 5 records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nTarget Distribution:")
print(df[target].value_counts())

# Numerical column distribution
df.select_dtypes(include="number").hist(
    figsize=(12, 8)
)

plt.tight_layout()
plt.savefig("reports/numerical_distribution.png")
plt.show()

# Target distribution
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x=target)

plt.title("Target Variable Distribution")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("reports/target_distribution.png")
plt.show()

print("\nEDA completed successfully.")
