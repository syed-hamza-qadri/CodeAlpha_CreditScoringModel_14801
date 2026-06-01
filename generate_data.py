import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

np.random.seed(42)
n = 1000

data = {
    "Age": np.random.randint(18, 70, n),
    "Income": np.random.randint(15000, 120000, n),
    "LoanAmount": np.random.randint(1000, 50000, n),
    "LoanDuration": np.random.randint(6, 72, n),
    "CreditHistory": np.random.choice(["Good", "Bad", "No History"], n, p=[0.6, 0.25, 0.15]),
    "Employment": np.random.choice(["Employed", "Self-Employed", "Unemployed"], n, p=[0.6, 0.25, 0.15]),
    "ExistingDebts": np.random.randint(0, 5, n),
    "SavingsBalance": np.random.randint(0, 50000, n),
    "CheckingBalance": np.random.randint(0, 10000, n),
    "NumPreviousLoans": np.random.randint(0, 5, n),
    "MissedPayments": np.random.randint(0, 10, n),
    "PropertyOwned": np.random.choice(["Yes", "No"], n, p=[0.4, 0.6]),
    "MaritalStatus": np.random.choice(["Single", "Married", "Divorced"], n, p=[0.4, 0.45, 0.15]),
    "Purpose": np.random.choice(["Car", "Education", "Home", "Business", "Personal"], n),
}

risk_score = (
    (data["Income"] > 50000).astype(int) * 2
    + (np.array(data["CreditHistory"]) == "Good").astype(int) * 2
    + (np.array(data["Employment"]) == "Employed").astype(int)
    - np.array(data["ExistingDebts"])
    - np.array(data["MissedPayments"])
    + (np.array(data["PropertyOwned"]) == "Yes").astype(int)
)

df = pd.DataFrame(data)
df["Risk"] = (risk_score >= 2).astype(int)

df.to_csv("data/credit_data.csv", index=False)
print("Dataset created: data/credit_data.csv")
print(df["Risk"].value_counts())
