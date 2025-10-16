from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

# 1. Initialize the Flask App
app = Flask(__name__)

# --- Pre-load the Model and Scaler ---
# We load these once when the app starts, which is much more efficient.
try:
    model = joblib.load('model_artifacts/random_forest_model.joblib')
    scaler = joblib.load('model_artifacts/scaler.joblib')
    print("Model and scaler loaded successfully.")
except FileNotFoundError:
    print("Error: Model or scaler files not found. Ensure they are in the 'model_artifacts' directory.")
    model = None
    scaler = None

# This list defines the exact order of features the model was trained on.
# It's CRITICAL to maintain this order for new predictions.
MODEL_FEATURES = [
    'MonthlyIncome',
    'OverTime',
    'Age',
    'TotalWorkingYears',
    'JobLevel',
    'YearsAtCompany',
    'StockOptionLevel',
    'JobSatisfaction'
]


# 2. Define the Prediction API Endpoint
@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint to predict employee attrition.
    Expects a JSON payload with the 8 required features.
    """
    # Ensure model and scaler are loaded
    if model is None or scaler is None:
        return jsonify({'error': 'Model not loaded, please check server logs.'}), 500

    # Get the JSON data from the incoming request
    json_data = request.get_json()

    # --- Data Validation ---
    if not json_data:
        return jsonify({'error': 'No input data provided'}), 400

    # Check for all required features
    missing_features = [feature for feature in MODEL_FEATURES if feature not in json_data]
    if missing_features:
        return jsonify({'error': f'Missing features: {", ".join(missing_features)}'}), 400

    # --- Data Preprocessing for a Single Prediction ---
    # 1. Convert the incoming JSON into a pandas DataFrame
    # We use a list with a single dictionary to create a DataFrame with one row
    input_df = pd.DataFrame([json_data])

    # 2. Ensure the column order is exactly the same as during training
    input_df = input_df[MODEL_FEATURES]

    # 3. Handle categorical features: Convert 'Yes'/'No' to 1/0
    # The model was trained on numbers, so we must provide numbers.
    input_df['OverTime'] = input_df['OverTime'].apply(lambda x: 1 if x.lower() == 'yes' else 0)

    # 4. Scale the data using the PRE-FITTED scaler
    # This is the "Currency Exchanger" step.
    scaled_features = scaler.transform(input_df)

    # --- Make the Prediction ---
    # This is the "Banker" step.
    prediction_numeric = model.predict(scaled_features)
    prediction_proba = model.predict_proba(scaled_features)

    # Convert the numeric prediction (0 or 1) back to a human-readable label
    prediction_label = 'Yes' if prediction_numeric[0] == 1 else 'No'
    
    # Get the probability of attrition ('Yes')
    attrition_probability = prediction_proba[0][1]

    # Return the result as JSON
    return jsonify({
        'prediction': prediction_label,
        'attrition_probability': f"{attrition_probability:.2%}" # Format as percentage
    })

# 3. Run the Flask App
if __name__ == '__main__':
    # The host='0.0.0.0' makes the server accessible from your network,
    # which is useful for connecting a frontend.
    app.run(host='0.0.0.0', port=5000, debug=True)
