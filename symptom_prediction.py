
import pandas as pd
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer, util
from flask import jsonify
import ast  # Added for parsing stringified lists

# Load Datasets
dataset = pd.read_csv('Training.csv')
precautions = pd.read_csv('precautions_df.csv')
workout = pd.read_csv('workout_df.csv')
description = pd.read_csv('description.csv')
medications = pd.read_csv('medications.csv')
diets = pd.read_csv('diets.csv')

# Prepare Symptom List
X = dataset.drop('prognosis', axis=1)
symptoms_list = list(X.columns)

# Load Models
rf_model = pickle.load(open('rf_model.pkl', 'rb'))
le = pickle.load(open('label_encoder.pkl', 'rb'))

# Load Sentence Transformer
print("Loading SentenceTransformer model...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
symptom_embeddings = model.encode(symptoms_list, convert_to_tensor=True)
print("SentenceTransformer model loaded successfully.")

def match_symptoms(user_symptoms):
    matched_symptoms = []
    for symptom in user_symptoms:
        symptom_embedding = model.encode(symptom, convert_to_tensor=True)
        similarity_scores = util.pytorch_cos_sim(symptom_embedding, symptom_embeddings)[0]
        best_match_idx = similarity_scores.argmax().item()
        matched_symptoms.append(symptoms_list[best_match_idx])
    return matched_symptoms

def helper(dis):
    desc = description[description['Disease'] == dis]['Description'].values[0]
    pre = precautions[precautions['Disease'] == dis][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']].values.flatten().tolist()
    # Parse stringified list for medications
    med_str = medications[medications['Disease'] == dis]['Medication'].values[0]
    med = ast.literal_eval(med_str) if isinstance(med_str, str) else med_str
    # Parse stringified list for diet
    die_str = diets[diets['Disease'] == dis]['Diet'].values[0]
    die = ast.literal_eval(die_str) if isinstance(die_str, str) else die_str
    wrkout = workout[workout['disease'] == dis]['workout'].values.tolist()
    return desc, pre, med, die, wrkout

def get_predicted_value(patient_symptoms):
    input_vector = np.zeros(len(symptoms_list))
    matched_symptoms = match_symptoms(patient_symptoms)
    for item in matched_symptoms:
        input_vector[symptoms_list.index(item)] = 1
    predicted_disease_index = rf_model.predict([input_vector])[0]
    predicted_disease = le.inverse_transform([predicted_disease_index])[0]
    return predicted_disease

def predict_symptoms(request, logger):
    data = request.get_json()
    user_symptoms = data.get('symptoms', [])
    if not user_symptoms:
        return jsonify({'error': 'No symptoms provided'}), 400

    try:
        predicted_disease = get_predicted_value(user_symptoms)
        desc, pre, med, die, wrkout = helper(predicted_disease)

        response = {
            'disease': predicted_disease,
            'description': desc,
            'precautions': pre,
            'medications': med,
            'diet': die,
            'workout': wrkout
        }
        return jsonify(response)
    except Exception as e:
        logger.error(f"Symptom prediction error: {str(e)}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
