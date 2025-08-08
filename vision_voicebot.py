import os
import time
import base64
from groq import Groq
from elevenlabs.client import ElevenLabs
from flask import jsonify
from utils2 import encode_image, transcribe_with_groq, text_to_speech_with_elevenlabs

# Hardcoded API keys (consider environment variables in production)
GROQ_API_KEY = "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"
ELEVENLABS_API_KEY = "sk_deef56106ba5c54d85f59e7c8bdfb822ecb0d3f6b7472012"

# System prompt for vision analysis
SYSTEM_PROMPT = """You have to act as a professional doctor, I know you are not but this is for learning purpose. 
What's in this image? Do you find anything wrong with it medically? 
If you make a differential, suggest some remedies for them. Do not add any numbers or special characters in 
your response. Your response should be in one long paragraph. Also always answer as if you are answering to a real person.
Do not say 'In the image I see' but say 'With what I see, I think you have ....'
Do not respond as an AI model in markdown, your answer should mimic that of an actual doctor not an AI bot, 
Keep your answer concise (max 2 sentences). No preamble, start your answer right away please"""

def analyze_image_with_query(query, encoded_image):
    """Analyze an image with a query using Grok's multimodal LLM."""
    client = Groq(api_key=GROQ_API_KEY)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": query},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},
                },
            ],
        }
    ]
    chat_completion = client.chat.completions.create(messages=messages, model="meta-llama/llama-4-scout-17b-16e-instruct")
    return chat_completion.choices[0].message.content

def process_vision_voicebot(request, logger):
    """Process vision and voicebot request with audio and optional image input."""
    try:
        # Check for audio file
        if 'audio' not in request.files:
            logger.error("No audio file provided")
            return jsonify({"error": "No audio file provided"}), 400

        audio_file = request.files['audio']
        if audio_file.filename == '' or not audio_file.filename.endswith(('.mp3', '.wav')):
            logger.error("Invalid or no audio file selected")
            return jsonify({"error": "Invalid or no audio file selected. Please upload an MP3 or WAV file"}), 400

        # Save audio file
        upload_folder = 'Uploads'
        if not os.path.exists(upload_folder):
            os.makedirs(upload_folder)
        
        audio_filepath = os.path.join(upload_folder, f"audio_{int(time.time())}.mp3")
        audio_file.save(audio_filepath)

        # Transcribe audio
        transcription = transcribe_with_groq(audio_filepath, GROQ_API_KEY)
        logger.info(f"Audio transcription: {transcription}")

        # Process image if provided
        doctor_response = "No image provided for me to analyze"
        if 'image' in request.files:
            image_file = request.files['image']
            if image_file.filename != '' and image_file.filename.endswith(('.jpg', '.jpeg', '.png')):
                encoded_image = encode_image(image_file)
                doctor_response = analyze_image_with_query(SYSTEM_PROMPT + transcription, encoded_image)
                logger.info(f"Image analysis response: {doctor_response}")
            else:
                logger.warning("Invalid or no image file provided")

        # Generate audio response
        output_audio_path = os.path.join(upload_folder, f"response_{int(time.time())}.mp3")
        text_to_speech_with_elevenlabs(doctor_response, output_audio_path, ELEVENLABS_API_KEY)

        # Read audio file to send as response
        with open(output_audio_path, 'rb') as f:
            audio_data = f.read()

        # Clean up temporary files
        os.remove(audio_filepath)
        if os.path.exists(output_audio_path):
            os.remove(output_audio_path)

        # Return response
        response = {
            "transcription": transcription,
            "doctor_response": doctor_response,
            "audio_response": base64.b64encode(audio_data).decode('utf-8')  # Send audio as base64
        }
        logger.info("Vision and voicebot request processed successfully")
        return jsonify(response), 200

    except Exception as e:
        logger.error(f"Error in vision and voicebot processing: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500