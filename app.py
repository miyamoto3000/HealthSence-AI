from flask import Flask, request, jsonify
from flask_cors import CORS
from symptom_prediction import predict_symptoms
from chd_prediction import predict_chd
from chatbot import chat, speech_to_text, analyze_image
from resp import predict_respiratory_condition
from vision_voicebot import process_vision_voicebot
from utils import setup_logging
import os
import logging
from datetime import datetime

app = Flask(__name__)
# Allow CORS for all origins during development (restrict in production)
CORS(app, resources={r"/*": {"origins": "*"}})

# Setup logging
logger = setup_logging()
logger.setLevel(logging.INFO)

# In-memory storage for data
temperature_data = []
heart_rate_data = []

# API Endpoint for Symptom Prediction
@app.route('/api/predict', methods=['POST'])
def predict():
    logger.info("Symptom prediction request received")
    return predict_symptoms(request, logger)

# API Endpoint for CHD Prediction
@app.route('/api/predict/chd', methods=['POST'])
def predict_chd_route():
    logger.info("CHD prediction request received")
    return predict_chd(request, logger)

# API Endpoint for Chat
@app.route('/api/chat', methods=['POST'])
def chat_route():
    logger.info("Chat request received")
    return chat(request, logger)

# API Endpoint for Speech Recognition
@app.route('/api/speech', methods=['POST'])
def speech_to_text_route():
    logger.info("Speech recognition request received")
    return speech_to_text(logger)

# API Endpoint for Image Analysis
@app.route('/api/analyze-image', methods=['POST'])
def image_analysis_route():
    logger.info("Image analysis request received")
    return analyze_image(request, logger)

# API Endpoint for Respiratory Condition Prediction
@app.route('/api/predict/respiratory', methods=['POST'])
def predict_respiratory_route():
    logger.info("Respiratory prediction request received")
    try:
        if 'file' not in request.files:
            logger.error("No file provided in the request")
            return jsonify({"error": "No file provided"}), 400

        file = request.files['file']
        if file.filename == '':
            logger.error("No file selected")
            return jsonify({"error": "No file selected"}), 400

        if file and file.filename.endswith('.wav'):
            upload_folder = 'Uploads'
            if not os.path.exists(upload_folder):
                os.makedirs(upload_folder)
            
            file_path = os.path.join(upload_folder, file.filename)
            file.save(file_path)

            result = predict_respiratory_condition(file_path)
            os.remove(file_path)

            logger.info(f"Respiratory prediction successful: {result['prediction']}")
            return jsonify({
                "prediction": result['prediction'],
                "confidence": float(result['probability']),
                "probabilities": result['all_probabilities']
            }), 200
        else:
            logger.error("Invalid file format. Only WAV files are supported")
            return jsonify({"error": "Invalid file format. Please upload a WAV file"}), 400

    except Exception as e:
        logger.error(f"Error in respiratory prediction: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500

# API Endpoint for Vision and Voicebot
@app.route('/api/vision-voicebot', methods=['POST'])
def vision_voicebot_route():
    logger.info("Vision and voicebot request received")
    return process_vision_voicebot(request, logger)

# API Endpoint for Temperature Data
@app.route('/api/temperature', methods=['POST', 'GET'])
def temperature_route():
    if request.method == 'POST':
        logger.info("Temperature data request received")
        try:
            data = request.get_json()
            temperature = data.get('temperature')

            if temperature is None or not isinstance(temperature, (int, float)):
                logger.error("Invalid or missing temperature data")
                return jsonify({"error": "Invalid or missing temperature data"}), 400

            temp_entry = {
                "temperature": temperature,
                "timestamp": datetime.utcnow().isoformat()
            }
            temperature_data.append(temp_entry)
            if len(temperature_data) > 100:
                temperature_data.pop(0)

            logger.info(f"Temperature data stored: {temp_entry}")
            return jsonify({"message": "Temperature data received", "data": temp_entry}), 200
        except Exception as e:
            logger.error(f"Error processing temperature data: {str(e)}", exc_info=True)
            return jsonify({"error": str(e)}), 500

    elif request.method == 'GET':
        logger.info("Temperature data retrieval request received")
        return jsonify(temperature_data), 200

# API Endpoint for Heart Rate Data
@app.route('/api/heart-rate', methods=['POST', 'GET'])
def heart_rate_route():
    if request.method == 'POST':
        logger.info("Heart rate data request received")
        try:
            data = request.get_json()
            heart_rate = data.get('heartRate')

            if heart_rate is not None and not isinstance(heart_rate, (int, float)):
                logger.error("Invalid heart rate data")
                return jsonify({"error": "Invalid heart rate data"}), 400

            hr_entry = {
                "heartRate": heart_rate,
                "timestamp": datetime.utcnow().isoformat()
            }
            heart_rate_data.append(hr_entry)
            if len(heart_rate_data) > 100:
                heart_rate_data.pop(0)

            logger.info(f"Heart rate data stored: {hr_entry}")
            return jsonify({"message": "Heart rate data received", "data": hr_entry}), 200
        except Exception as e:
            logger.error(f"Error processing heart rate data: {str(e)}", exc_info=True)
            return jsonify({"error": str(e)}), 500

    elif request.method == 'GET':
        logger.info("Heart rate data retrieval request received")
        return jsonify(heart_rate_data), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)