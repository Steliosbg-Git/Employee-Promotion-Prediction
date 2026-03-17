import joblib

from new_employee import predict_new_employee, add_employee_and_retrain


model = joblib.load("trained_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")





print("Enter employee information:")

age = int(input("Age: "))
salary = int(input("Salary: "))
experience = int(input("Years of experience: "))
department = input("Department (Engineering / Sales / HR / Marketing / Management): ")
education = input("Education (Bachelor / Master / PhD): ")


new_employee = {
    "age": age,
    "salary": salary,
    "experience": experience,
    "department": department,
    "education": education
}




prediction = predict_new_employee(model, feature_columns, new_employee)

print("\nPrediction Result:")

if prediction == 1:
    print("Employee is likely to be PROMOTED.")
else:
    print("Employee is NOT likely to be promoted.")



add_employee_and_retrain(new_employee, prediction)
