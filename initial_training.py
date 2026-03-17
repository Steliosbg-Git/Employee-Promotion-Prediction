import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


df = pd.read_csv("employees_dummy_data.csv")
df = df.drop("employee_id", axis=1)
df = pd.get_dummies(df, dtype=int)
x = df.drop("promoted", axis=1)
y = df["promoted"]

x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=42
    )

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model accuracy: {accuracy:.2f}")

joblib.dump(model, "trained_model.pkl")
joblib.dump(x.columns.tolist(), "feature_columns.pkl")
print("Model saved to 'trained_model.pkl'.")
