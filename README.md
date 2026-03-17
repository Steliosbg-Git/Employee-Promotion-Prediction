
This is a simple machine learning project built with Python.
The model predicts whether an employee will be promoted based on:
- age
- salary
- experience
- department
- education

##Features and Classifier
- Decision Tree classifier
- Model saving and loading
- Prediction for new employees
- Retraining with new data

## Files
- `initial_training.py` → trains the model
- `main.py` → user input and prediction
- `new_employee.py` → prediction + retraining logic
- `employees_dummy_data.csv` → dataset


## How to run
```bash
pip install -r requirements.txt
python initial_training.py
python main.py


##Notes
This project uses synthetic (dummy) data for educational purposes.

## Example Output
Prediction Result:
The employee is likely to be promoted.

