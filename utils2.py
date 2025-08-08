import logging
import base64
from groq import Groq
from elevenlabs.client import ElevenLabs

def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def encode_image(image_file):
    """Encode an image file to base64."""
    return base64.b64encode(image_file.read()).decode('utf-8')

def transcribe_with_groq(audio_filepath, groq_api_key):
    """Transcribe audio using Grok's Whisper model."""
    client = Groq(api_key=groq_api_key)
    with open(audio_filepath, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=audio_file,
            language="en"
        )
    return transcription.text

def text_to_speech_with_elevenlabs(input_text, output_filepath, elevenlabs_api_key):
    """Generate text-to-speech audio using ElevenLabs."""
    client = ElevenLabs(api_key=elevenlabs_api_key)
    audio = client.generate(
        text=input_text,
        voice="Aria",
        output_format="mp3_22050_32",
        model="eleven_turbo_v2"
    )
    # Collect the generator output into a single bytes object
    audio_data = b''.join(audio)  # Join all chunks from the generator
    with open(output_filepath, "wb") as f:
        f.write(audio_data)  # Write the collected bytes to the file
    return output_filepath