from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
import torch
from gtts import gTTS
import speech_recognition as sr
import base64
import os
from PIL import Image
import torchvision.models as models
import torchvision.transforms as transforms
from flask import jsonify

# Constants
DB_FAISS_PATH = "vectorstore/db_faiss"
HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

GREETINGS = {
    "hello": "Hello! Ready to help with your medical questions.",
    "hi": "Hi! I’m MediBot, your medical query assistant.",
    "hey": "Hey! How can MediBot assist you today?",
    "good morning": "Good morning! Here for your medical questions.",
    "good afternoon": "Good afternoon! Ready to assist you.",
    "good evening": "Good evening! How can I help you?",
    "bye": "Goodbye! Take care and stay healthy.",
    "thank you": "You’re welcome! Anything else I can do?",
    "thanks": "My pleasure! What else can I assist with?"
}

def get_vectorstore(logger):
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME, model_kwargs={'device': device})
        return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        logger.error(f"Vector store error: {e}")
        return None

def get_qa_chain(vectorstore, hf_token, logger):
    try:
        prompt = PromptTemplate(
            template="Context: {context}\nQuestion: {question}\nAnswer concisely in bullet points:",
            input_variables=["context", "question"]
        )
        llm = HuggingFaceEndpoint(repo_id=HUGGINGFACE_REPO_ID, temperature=0.5, max_length=512, huggingfacehub_api_token=hf_token)
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={'k': 3}),
            return_source_documents=True,
            chain_type_kwargs={'prompt': prompt}
        )
    except Exception as e:
        logger.error(f"QA chain error: {e}")
        return None

def get_basic_response(query):
    return GREETINGS.get(query.lower().strip(), None)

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

def recognize_speech(logger):
    try:
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
        return recognizer.recognize_google(audio)
    except Exception as e:
        logger.error(f"Speech recognition error: {e}")
        return str(e)

def load_image_model():
    model = models.resnet50(pretrained=True)
    model.eval()
    return model.to('cuda' if torch.cuda.is_available() else 'cpu')

def analyze_image(request, logger):
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    image_file = request.files['image']
    try:
        model = load_image_model()
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image = Image.open(image_file).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to('cuda' if torch.cuda.is_available() else 'cpu')
        with torch.no_grad():
            outputs = model(image_tensor)
            _, predicted = torch.max(outputs, 1)
        with open("../public/imagenet_classes.txt", "r") as f:
            labels = [line.strip() for line in f.readlines()]
        label = labels[predicted.item()]
        return jsonify({"response": f"- Identified as: {label}\n- Note: For medical images, consult a doctor."})
    except Exception as e:
        logger.error(f"Image analysis error: {e}")
        return jsonify({'error': f'Image analysis failed: {str(e)}'}), 500

def chat(request, logger):
    data = request.get_json()
    query = data.get('query', '')
    hf_token = data.get('hf_token', '')
    
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    if not hf_token:
        return jsonify({'error': 'Hugging Face token required'}), 400

    try:
        basic_response = get_basic_response(query)
        if basic_response:
            audio = text_to_speech(basic_response, logger)
            return jsonify({"response": f"- {basic_response}", "audio": audio})

        vectorstore = get_vectorstore(logger)
        if not vectorstore:
            return jsonify({'error': 'Failed to load vector store'}), 500

        qa_chain = get_qa_chain(vectorstore, hf_token, logger)
        if not qa_chain:
            return jsonify({'error': 'Failed to create QA chain'}), 500

        result = qa_chain.invoke({'query': query})
        answer = result["result"].strip()
        sources = result["source_documents"]

        if not answer.startswith("-"):
            answer_lines = [f"- {line.strip()}" for line in answer.split("\n") if line.strip()]
            answer = "\n".join(answer_lines) if answer_lines else "- No information available."

        sources_text = "\n".join([f"- Page {doc.metadata.get('page', 'N/A')}: {doc.page_content[:50]}..." for doc in sources]) if sources else "- No sources found."
        response = f"{answer}\n\n**Sources:**\n{sources_text}\n- Consult a doctor for medical advice."

        audio = text_to_speech(answer.replace("- ", "").replace("\n", " "), logger)
        return jsonify({"response": response, "audio": audio})
    except Exception as e:
        logger.error(f"Chat error: {str(e)}")
        return jsonify({'error': f'Chat failed: {str(e)}'}), 500

def speech_to_text(logger):
    try:
        text = recognize_speech(logger)
        return jsonify({"text": text})
    except Exception as e:
        return jsonify({'error': f'Speech recognition failed: {str(e)}'}), 500