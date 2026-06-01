import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/credit_data.csv")

print("Dataset Info:")
print(df.info())
print("\nDescriptive Statistics:")
print(df.describe())

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

sns.countplot(x="Risk", data=df, palette="Set2", ax=axes[0][0])
axes[0][0].set_title("Risk Distribution")
axes[0][0].set_xticklabels(["Low Risk (0)", "High Risk (1)"])

sns.histplot(df["Age"], bins=20, kde=True, color="steelblue", ax=axes[0][1])
axes[0][1].set_title("Age Distribution")

sns.histplot(df["Income"], bins=20, kde=True, color="coral", ax=axes[0][2])
axes[0][2].set_title("Income Distribution")

sns.boxplot(x="Risk", y="Income", data=df, palette="Set2", ax=axes[1][0])
axes[1][0].set_title("Income vs Risk")

sns.countplot(x="CreditHistory", hue="Risk", data=df, palette="Set2", ax=axes[1][1])
axes[1][1].set_title("Credit History vs Risk")

sns.boxplot(x="Risk", y="LoanAmount", data=df, palette="Set2", ax=axes[1][2])
axes[1][2].set_title("Loan Amount vs Risk")

plt.tight_layout()
plt.savefig("outputs/eda_plots.png", dpi=150)
plt.close()

plt.figure(figsize=(14, 10))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150)
plt.close()

print("EDA plots saved in outputs/ folder.")
