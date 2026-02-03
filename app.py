from flask import Flask, render_template, request
import pickle
import numpy as np
from pathlib import Path
import warnings

app = Flask(__name__)

# Load the logistic regression model safely
try:
    # Prefer loading relative to this file so it works regardless of cwd
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "logistic_regression_model.pkl"

    # Fallback if the model is stored under ./model/
    if not model_path.exists():
        fallback = base_dir / "model" / "logistic_regression_model.pkl"
        if fallback.exists():
            model_path = fallback

    # These are warnings (not crashes) commonly triggered by loading older sklearn pickles
    # under a newer sklearn version.
    warnings.filterwarnings(
        "ignore",
        message=r"Trying to unpickle estimator .* from version .* when using version .*",
    )
    warnings.filterwarnings(
        "ignore",
        message=r"X does not have valid feature names, but .* was fitted with feature names",
    )

    with open(model_path, 'rb') as model_file:
        model = pickle.load(model_file)
except FileNotFoundError:
    print("Error: 'logistic_regression_model.pkl' not found. Ensure it exists next to app.py (or under ./model/).")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        if model is None:
            return "Error: Machine learning model not loaded. Please check if 'logistic_regression_model.pkl' exists."
        
        try:
            # Get data from form and convert to float
            satisfaction_rating = float(request.form['satisfaction_rating'])
            salary = float(request.form['salary'])
            tenure = float(request.form['tenure'])
            
            # Prepare features (reshape for a single sample)
            features = np.array([[satisfaction_rating, salary, tenure]])
            
            # Make prediction
            prediction = model.predict(features)
            
            # Convert prediction to a readable string (assuming 1 = Churn, 0 = Stay)
            result_text = "Likely to Churn" if prediction[0] == 1 else "Likely to Stay"
            
            return render_template(
                'result.html', 
                prediction=result_text,
                satisfaction_rating=satisfaction_rating,
                salary=salary,
                tenure=tenure
            )
        except ValueError:
            return "Error: Please enter numeric values (e.g., 0.5, 5000, 12)."
        except Exception as e:
            return f"An unexpected error occurred: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True)
