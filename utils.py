import logging
import os
from gtts import gTTS
import base64

def setup_logging():
    logging.basicConfig(level=logging.INFO)
    return logging.getLogger(__name__)

def text_to_speech(text, logger):
    try:
        tts = gTTS(text=text, lang='en', slow=False)
        audio_file = "response.mp3"
        tts.save(audio_file)
        with open(audio_file, "rb") as f:
            audio_base64 = base64.b64encode(f.read()).decode()
        os.remove(audio_file)
        return audio_base64
    except Exception as e:
        logger.error(f"Text-to-speech error: {e}")
        return None
    