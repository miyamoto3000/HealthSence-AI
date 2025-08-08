import numpy as np
import pickle
from flask import jsonify

# Load CHD Model and Scaler
print("Loading CHD model and scaler...")
chd_model, chd_scaler = None, None
try:
    with open('lr_model.pkl', 'rb') as model_file:
        chd_model = pickle.load(model_file)
    with open('scaler.pkl', 'rb') as scaler_file:
        chd_scaler = pickle.load(scaler_file)
    print("CHD model and scaler loaded successfully")
except FileNotFoundError:
    print("CHD model or scaler file not found")
except Exception as e:
    print(f"CHD model loading error: {str(e)}")

def ten_year_chd_predict_loaded(model, scaler, male, age, cigs, bpmed, stroke, hyp, diabetes, chol, sys_bp, dia_bp, bmi, heart_rate, glucose, threshold=0.3124):
    features = ['male', 'age', 'cigsPerDay', 'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
    a = np.zeros(len(features))
    a[0] = male
    a[1] = age
    a[2] = cigs
    a[3] = bpmed
    a[4] = stroke
    a[5] = hyp
    a[6] = diabetes
    a[7] = chol
    a[8] = sys_bp
    a[9] = dia_bp
    a[10] = bmi
    a[11] = heart_rate
    a[12] = glucose

    try:
        a_scaled = scaler.transform([a])
        probability = model.predict_proba(a_scaled)[0, 1]
        prediction = 1 if probability >= threshold else 0
        return prediction, probability
    except Exception as e:
        print(f"CHD prediction error: {str(e)}")
        return None, None

def predict_chd(request, logger):
    if chd_model is None or chd_scaler is None:
        return jsonify({'error': 'CHD model or scaler not loaded'}), 500

    data = request.get_json()
    required_fields = ['male', 'age', 'cigsPerDay', 'BPMeds', 'prevalentStroke', 'prevalentHyp', 
                      'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
    
    if not all(field in data for field in required_fields):
        return jsonify({'error': 'Missing required fields'}), 400

    try:
        inputs = {
            'male': int(data['male']),
            'age': int(data['age']),
            'cigs': int(data['cigsPerDay']),
            'bpmed': int(data['BPMeds']),
            'stroke': int(data['prevalentStroke']),
            'hyp': int(data['prevalentHyp']),
            'diabetes': int(data['diabetes']),
            'chol': float(data['totChol']),
            'sys_bp': float(data['sysBP']),
            'dia_bp': float(data['diaBP']),
            'bmi': float(data['BMI']),
            'heart_rate': float(data['heartRate']),
            'glucose': float(data['glucose'])
        }

        if not (0 <= inputs['male'] <= 1):
            return jsonify({'error': 'Invalid gender (must be 0 or 1)'}), 400
        if not (18 <= inputs['age'] <= 100):
            return jsonify({'error': 'Invalid age (18–100)'}), 400
        if not (0 <= inputs['cigs'] <= 70):
            return jsonify({'error': 'Invalid cigarettes per day (0–70)'}), 400
        if not (0 <= inputs['bpmed'] <= 1):
            return jsonify({'error': 'Invalid BPMeds (0 or 1)'}), 400
        if not (0 <= inputs['stroke'] <= 1):
            return jsonify({'error': 'Invalid stroke history (0 or 1)'}), 400
        if not (0 <= inputs['hyp'] <= 1):
            return jsonify({'error': 'Invalid hypertension status (0 or 1)'}), 400
        if not (0 <= inputs['diabetes'] <= 1):
            return jsonify({'error': 'Invalid diabetes status (0 or 1)'}), 400
        if not (100 <= inputs['chol'] <= 500 or inputs['chol'] == 236.7):
            return jsonify({'error': 'Invalid cholesterol (100–500 or 236.7)'}), 400
        if not (60 <= inputs['sys_bp'] <= 200):
            return jsonify({'error': 'Invalid systolic BP (60–200)'}), 400
        if not (40 <= inputs['dia_bp'] <= 120):
            return jsonify({'error': 'Invalid diastolic BP (40–120)'}), 400
        if not (15 <= inputs['bmi'] <= 50 or inputs['bmi'] == 25.8):
            return jsonify({'error': 'Invalid BMI (15–50 or 25.8)'}), 400
        if not (40 <= inputs['heart_rate'] <= 120):
            return jsonify({'error': 'Invalid heart rate (40–120)'}), 400
        if not (50 <= inputs['glucose'] <= 300 or inputs['glucose'] == 81.9):
            return jsonify({'error': 'Invalid glucose (50–300 or 81.9)'}), 400

        prediction, probability = ten_year_chd_predict_loaded(
            chd_model, chd_scaler,
            inputs['male'], inputs['age'], inputs['cigs'], inputs['bpmed'],
            inputs['stroke'], inputs['hyp'], inputs['diabetes'], inputs['chol'],
            inputs['sys_bp'], inputs['dia_bp'], inputs['bmi'], inputs['heart_rate'],
            inputs['glucose']
        )

        if prediction is None or probability is None:
            return jsonify({'error': 'Prediction failed'}), 500

        return jsonify({
            'prediction': int(prediction),
            'risk': 'High' if prediction == 1 else 'Low',
            'probability': float(probability),
            'message': 'This is a screening tool, not a medical diagnosis. Consult a doctor.'
        })
    except ValueError as e:
        return jsonify({'error': f'Invalid input format: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"CHD prediction error: {str(e)}")
        return jsonify({'error': f'CHD prediction failed: {str(e)}'}), 500