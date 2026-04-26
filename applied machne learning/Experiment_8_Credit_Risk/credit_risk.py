import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

data = {
    "Age": [25, 45, 35, 23, 52, 40, 60, 30, 28, 48],
    "Income": [30000, 80000, 50000, 25000, 90000, 60000, 100000, 40000, 35000, 75000],
    "LoanAmount": [12000, 20000, 15000, 10000, 25000, 18000, 30000, 14000, 11000, 22000],
    "CreditHistory": ["Good", "Good", "Bad", "Bad", "Good", "Good", "Good", "Bad", "Bad", "Good"],
    "Risk": ["High", "Low", "High", "High", "Low", "Low", "Low", "High", "High", "Low"]
}

df = pd.DataFrame(data)

credit_encoder = LabelEncoder()
risk_encoder = LabelEncoder()

df["CreditHistory"] = credit_encoder.fit_transform(df["CreditHistory"])
df["Risk"] = risk_encoder.fit_transform(df["Risk"])

X = df[["Age", "Income", "LoanAmount", "CreditHistory"]]
y = df["Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Credit Risk Assessment Model")
print("----------------------------")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

new_applicant = pd.DataFrame({
    "Age": [32],
    "Income": [55000],
    "LoanAmount": [16000],
    "CreditHistory": [credit_encoder.transform(["Good"])[0]]
})

prediction = model.predict(new_applicant)
result = risk_encoder.inverse_transform(prediction)

print("\nNew Applicant Details:")
print(new_applicant)

if result[0] == "Low":
    print("\nNew Applicant Result: Creditworthy / Low Risk")
else:
    print("\nNew Applicant Result: Risky / High Risk")