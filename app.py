from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Definitive file paths for model and scaler
MODEL_PATH = 'model.pkl'
SCALER_PATH = 'scaler.pkl'

# Initialize local variable storage for Machine Learning
model = None
scaler = None

# Load the saved machine learning model and scaler natively
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    print("Loading Machine Learning model...")
    with open(MODEL_PATH, 'rb') as model_file:
        model = pickle.load(model_file)
    with open(SCALER_PATH, 'rb') as scaler_file:
        scaler = pickle.load(scaler_file)
else:
    print("WARNING: Model and Scaler not found locally. Please run 'train_model.py' to extract data and build it.")

@app.route('/')
def home():
    """
    Renders the main index page which presents the machine learning input form.
    """
    missing_model = True if (model is None or scaler is None) else False
    return render_template('index.html', missing_model=missing_model)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Captures input values representing an instance, manipulates them predictably, and evaluates them with Machine Learning.
    """
    if request.method == 'POST':
        # Failsafe if predictor engine isn't built
        if model is None or scaler is None:
            return render_template('result.html', prediction_text="Error: The Machine Learning model has not been trained yet. Run 'python train_model.py' beforehand.", color="warning")

        try:
            # 1. Capture dynamic web inputs securely
            pregnancies = float(request.form['pregnancies'])
            glucose = float(request.form['glucose'])
            blood_pressure = float(request.form['blood_pressure'])
            skin_thickness = float(request.form['skin_thickness'])
            insulin = float(request.form['insulin'])
            bmi = float(request.form['bmi'])
            dpf = float(request.form['dpf'])
            age = float(request.form['age'])
            
            # 2. Package array configuration for uniform prediction standards
            input_features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
            
            # 3. Apply standard scaler transformation (same metric structure built in prep-level models)
            scaled_features = scaler.transform(input_features)
            
            # 4. Deliver normalized feature list array directly to random forest for definitive outcome
            predicted_outcome = model.predict(scaled_features)
            
            # 5. Extract outcome and format strings/styles suitably
            if predicted_outcome[0] == 1:
                result_text = "The Patient Has Diabetes"
                result_color = "danger" # Red stylistic alert denoting positive classification
            else:
                result_text = "The Patient Does Not Have Diabetes"
                result_color = "success" # Green stylistic alert denoting negative classification
                
            return render_template('result.html', prediction_text=result_text, color=result_color)

        except ValueError:
            return render_template('result.html', prediction_text="Invalid input value: Non-numeric formats entered. Only supply accurate numeric details.", color="danger")
        except Exception as e:
            return render_template('result.html', prediction_text=f"An unexpected parsing issue occurred during validation: {str(e)}", color="danger")

if __name__ == "__main__":
    # Launch backend deployment process directly to locallhost implementation
    print("Starting Flask Backend for Predictive Framework...")
    app.run(debug=True)
