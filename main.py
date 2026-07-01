import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# ==========================================
# DATA CLEANING
# ==========================================

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Remove customerID
df.drop("customerID", axis=1, inplace=True)

print("Cleaning Completed")

# ==========================================
# CUSTOMER SEGMENTATION
# ==========================================

df["CustomerSegment"] = np.where(
    df["tenure"] < 12,
    "At Risk",
    np.where(
        df["tenure"] < 36,
        "Dormant",
        "Loyal"
    )
)

print("\nCustomer Segments:")
print(df["CustomerSegment"].value_counts())

# ==========================================
# EDA CHARTS
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.savefig("screenshots/churn_distribution.png")
plt.close()

plt.figure(figsize=(8,5))
sns.countplot(x="Contract", hue="Churn", data=df)
plt.title("Contract vs Churn")
plt.savefig("screenshots/contract_vs_churn.png")
plt.close()

plt.figure(figsize=(8,5))
sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges vs Churn")
plt.savefig("screenshots/monthlycharges_vs_churn.png")
plt.close()

print("EDA Completed")

# ==========================================
# ENCODING
# ==========================================

# Convert every non-numeric column
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        df[col] = pd.factorize(df[col])[0]

print("\nData Types After Encoding:")
print(df.dtypes)

# ==========================================
# MACHINE LEARNING
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Force numeric conversion
X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")

X_train = X_train.fillna(0)
X_test = X_test.fillna(0)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

model = LogisticRegression(
    max_iter=1000,
    solver="liblinear"
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nAccuracy Score:")
print(accuracy_score(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# ==========================================
# SAVE RESULTS
# ==========================================

results = X_test.copy()
results["Actual_Churn"] = y_test.values
results["Predicted_Churn"] = predictions

results.to_csv("predictions.csv", index=False)

print("\nPredictions saved to predictions.csv")
print("\nPROJECT COMPLETED SUCCESSFULLY")