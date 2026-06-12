# Predictive Modelling for Diabetes Using Supervised Learning

This project implements a complete Machine Learning web application using Python, Flask, and the Random Forest algorithm to predict whether a patient has diabetes based on diagnostic measurements. The model is trained on the Pima Indians Diabetes Dataset.

This project is fully documented, styled nicely, and suitable for a final year MCA major project.

## Directory Layout

```text
diabetes_prediction/
│
├── train_model.py          # Script to selectively download dataset, preprocess, train ML model, and save it
├── app.py                  # Flask web backend handling user interface and evaluation calls
├── requirements.txt        # Python pip dependencies
├── model.pkl               # Saved Random Forest model (Generated after running train_model.py)
├── scaler.pkl              # Saved StandardScaler object (Generated after running train_model.py)
├── diabetes.csv            # Original diagnostic dataset (Downloaded automatically by train_model.py)
│
├── static/
│   └── style.css           # Custom styling mechanics augmenting Bootstrap aesthetics
│
└── templates/
    ├── index.html          # Web input form for entering medical variables
    └── result.html         # Web alert page to definitively display prediction classification
```

## Setup & Running Instructions

### 1. Install Required Libraries
Open your terminal or command prompt, navigate to this project folder, and install the dependencies:
```bash
pip install -r requirements.txt
```
*(Or install them directly via command)*:
```bash
pip install Flask pandas numpy scikit-learn
```

### 2. Train the Machine Learning Model
**Important:** Before starting the web app, you must build the predictive model. The script is programmed to automatically download the `diabetes.csv` dataset from the web if you don't have it, handle missing constraints, train a Random Forest model, and save its intelligence logic as `.pkl` files:
```bash
python train_model.py
```

### 3. Start the Web Application
Once training is done and you see `model.pkl` generated, initiate the Flask server:
```bash
python app.py
```

### 4. Open in Browser
Visit your localhost on Port 5000 in your preferred web browser:
**[http://127.0.0.1:5000](http://127.0.0.1:5000)**

## Applied Concepts Included
1. **Data Preprocessing Automation**: Substitutes missing/invalid zero counts contextually (e.g. Glucose, Blood Pressure, BMI) mapped to corresponding medians logic ensuring clinical relevance.
2. **Feature Scaling Logic**: Maps parameters against a `StandardScaler` to structure evaluation precision dynamically.
3. **Random Forest Decision Classifier**: Leverages an ensemble mapping of 100 logical trees ensuring reliable assessment results suitable for academic representation models.
4. **Clean Interactive UI Stack**: Validations and styling integrated using robust HTML templating tied with Custom CSS logic.
