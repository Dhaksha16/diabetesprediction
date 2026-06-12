import pandas as pd
import numpy as np
import pickle
import os
import urllib.request
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def load_data():
    csv_file = 'diabetes.csv'
    if not os.path.exists(csv_file):
        print("Dataset not found locally, downloading 'diabetes.csv' from the web...")
        url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
        try:
            urllib.request.urlretrieve(url, csv_file)
            print("Dataset downloaded successfully.")
        except Exception as e:
            print(f"Error downloading the dataset: {e}")
            return None
    
    print("Loading local dataset...")
    return pd.read_csv(csv_file)

def preprocess_data(data):
    print("Preprocessing data...")
    # Replace zeros with NaN for relevant columns and fill with median
    # This mitigates issues with invalid zero values for biological indicators
    columns_to_replace = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    data[columns_to_replace] = data[columns_to_replace].replace(0, np.nan)
    
    for col in columns_to_replace:
        data[col] = data[col].fillna(data[col].median())
        
    X = data.drop('Outcome', axis=1)
    y = data['Outcome']
    
    return X, y

def train_and_save_model():
    data = load_data()
    if data is None:
        return
        
    X, y = preprocess_data(data)
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature scaling (important for distance-based algorithms, good practice for RF too)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Implement Supervised Learning Model: Random Forest
    print("Training Random Forest model for diabetes prediction...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Predict and evaluate
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy on Test Data: {acc * 100:.2f}%")
    
    # Save the model and scaler using pickle
    print("Saving the trained model and scaler to pickle files...")
    with open('model.pkl', 'wb') as model_file:
        pickle.dump(model, model_file)
        
    with open('scaler.pkl', 'wb') as scaler_file:
        pickle.dump(scaler, scaler_file)
        
    print("Training procedure completed successfully! The application is ready to run.")

if __name__ == "__main__":
    train_and_save_model()
