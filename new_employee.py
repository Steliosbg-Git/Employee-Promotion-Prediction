import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


DATA_PATH = "employees_dummy_data.csv"


def predict_new_employee(model, feature_columns, employee_data):

    new_df = pd.DataFrame([employee_data])

    new_df = pd.get_dummies(new_df, dtype=int)

    new_df = new_df.reindex(columns=feature_columns, fill_value=0)

    prediction = model.predict(new_df)[0]

    return prediction


def add_employee_and_retrain(employee_data, prediction):

    df = pd.read_csv(DATA_PATH)

    new_row = {
        "employee_id": df["employee_id"].max() + 1,
        "age": employee_data["age"],
        "salary": employee_data["salary"],
        "experience": employee_data["experience"],
        "department": employee_data["department"],
        "education": employee_data["education"],
        "promoted": prediction
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    df.to_csv(DATA_PATH, index=False)

    print("\nNew employee added to dataset.")

    # Retrain model
    df = df.drop("employee_id", axis=1)
    df = pd.get_dummies(df, dtype=int)

    X = df.drop("promoted", axis=1)
    y = df["promoted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = DecisionTreeClassifier(max_depth=3, random_state=42)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Retrained model accuracy: {accuracy:.2f}")

    joblib.dump(model, "promotion_model.pkl")
    joblib.dump(X.columns.tolist(), "feature_columns.pkl")

    print("Updated model saved.")