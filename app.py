# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd

FEATURES = ['specific_gravity','haemoglobin','packed_cell_volume',
            'diabetes_mellitus','albumin','hypertension']

app = Flask(__name__)
CORS(app)  # allow requests from frontend during development

# Load model and scaler once at startup
model = pickle.load(open('C:\\Users\\ASHAN\\Desktop\\gen ai\\Project 5\\kidney_disease_model.pkl', 'rb'))
scaler = pickle.load(open('C:\\Users\\ASHAN\\Desktop\\gen ai\\Project 5\\kidney_disease_scaler.pkl', 'rb'))

def normalize_input(val):
    # accepts numbers or "yes"/"no" strings for categorical fields
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ('yes','y','true','1'): return 1
        if s in ('no','n','false','0',''): return 0
        try:
            return float(val)
        except:
            return 0.0
    return val

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON payload received'}), 400

    # Accept either a dict with keys or a "values" list
    try:
        # Try to read by feature names
        values = [data[k] for k in FEATURES]
    except Exception:
        # Or accept list in same order
        values = data.get('values')
        if not values:
            return jsonify({'error': f"Send JSON with keys: {FEATURES} or {{'values':[...]}}"}), 400

    # convert/normalize
    values = [normalize_input(v) for v in values]

    # Build DataFrame, ensure numeric dtype
    X = pd.DataFrame([values], columns=FEATURES).astype(float)

    # scale and predict
    try:
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
        prob = None
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(X_scaled).max())
    except Exception as e:
        return jsonify({'error': 'Model inference failed', 'details': str(e)}), 500

    label = 'ckd' if int(pred) == 0 else 'not ckd'  # matches notebook mapping
    resp = {'prediction': label, 'raw_prediction': int(pred)}
    if prob is not None:
        resp['probability'] = prob
    return jsonify(resp)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
