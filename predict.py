#!/usr/bin/env python3
"""
HEART DISEASE PREDICTION - INFERENCE SCRIPT (Windows-compatible)
Reads input from a JSON file, writes output to a JSON file.
Called by index.php with: python predict.py input.json output.json
"""

import sys
import json
import pickle
import pandas as pd

# ============================================================
# LOAD MODEL & SCALER
# ============================================================
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError as e:
    result = {"error": f"Model file not found: {str(e)}. Run Trainandsave.py first."}
    if len(sys.argv) >= 3:
        with open(sys.argv[2], 'w') as out:
            json.dump(result, out)
    sys.exit(1)

# ============================================================
# READ INPUT FROM FILE (Windows-safe — no command line JSON)
# ============================================================
if len(sys.argv) < 3:
    sys.exit(1)

input_file  = sys.argv[1]
output_file = sys.argv[2]

try:
    with open(input_file, 'r') as f:
        patient_data = json.load(f)
except Exception as e:
    with open(output_file, 'w') as out:
        json.dump({"error": f"Could not read input file: {str(e)}"}, out)
    sys.exit(1)

# ============================================================
# PREDICT
# ============================================================
feature_order = [
    'Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol',
    'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope'
]

try:
    patient_df     = pd.DataFrame([patient_data])[feature_order]
    patient_scaled = scaler.transform(patient_df)
    prediction     = int(model.predict(patient_scaled)[0])
    probability    = float(model.predict_proba(patient_scaled)[0][1])

    if probability > 0.7:
        risk = "HIGH"
    elif probability > 0.4:
        risk = "MODERATE"
    else:
        risk = "LOW"

    result = {
        "prediction" : prediction,
        "probability": probability,
        "risk_level" : risk,
        "status"     : "success"
    }
except Exception as e:
    result = {"error": f"Prediction failed: {str(e)}"}

# ============================================================
# WRITE OUTPUT TO FILE
# ============================================================
with open(output_file, 'w') as out:
    json.dump(result, out)
