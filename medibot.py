import os
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
import logging
import torch
from gtts import gTTS
import pygame
import speech_recognition as sr
import base64
from PIL import Image
import torchvision.models as models
import torchvision.transforms as transforms

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
DB_FAISS_PATH = "vectorstore/db_faiss"
HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Basic conversational responses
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

@st.cache_resource
def get_vectorstore() -> FAISS:
    """Load FAISS vector store."""
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME, model_kwargs={'device': device})
        return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        logger.error(f"Vector store error: {e}")
        st.error(f"Vector store load failed: {e}")
        return None

def get_qa_chain(vectorstore: FAISS, hf_token: str) -> RetrievalQA:
    """Create QA chain with custom prompt."""
    try:
        prompt = PromptTemplate(
            template="Context: {context}\nQuestion: {question}\nAnswer concisely in bullet points:",
            input_variables=["context", "question"]
        )
        llm = HuggingFaceEndpoint(repo_id=HUGGINGFACE_REPO_ID, temperature=0.5, max_length=512, huggingfacehub_api_token=hf_token)
        return RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever(search_kwargs={'k': 3}), return_source_documents=True, chain_type_kwargs={'prompt': prompt})
    except Exception as e:
        logger.error(f"QA chain error: {e}")
        st.error(f"QA chain creation failed: {e}")
        return None

def get_basic_response(query: str) -> str:
    """Return basic greeting response."""
    return GREETINGS.get(query.lower().strip(), None)

def text_to_speech(text: str) -> str:
    """Convert text to speech and return base64 audio."""
    try:
        tts = gTTS(text=text, lang='en', slow=False)
        audio_file = "response.mp3"
        tts.save(audio_file)
        pygame.mixer.init()
        pygame.mixer.music.load(audio_file)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
        pygame.mixer.quit()
        with open(audio_file, "rb") as f:
            audio_base64 = base64.b64encode(f.read()).decode()
        os.remove(audio_file)
        return audio_base64
    except Exception as e:
        logger.error(f"Text-to-speech error: {e}")
        return None

def recognize_speech() -> str:
    """Capture and recognize speech."""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        st.write("Listening...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
    try:
        return recognizer.recognize_google(audio)
    except Exception as e:
        logger.error(f"Speech recognition error: {e}")
        st.error(f"Speech recognition failed: {e}")
        return None

@st.cache_resource
def load_image_model():
    """Load pre-trained ResNet model."""
    model = models.resnet50(pretrained=True)
    model.eval()
    return model.to('cuda' if torch.cuda.is_available() else 'cpu')

def analyze_image(image_file):
    """Analyze uploaded image."""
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
        with open("imagenet_classes.txt", "r") as f:
            labels = [line.strip() for line in f.readlines()]
        label = labels[predicted.item()]
        return f"- Identified as: {label}\n- Note: For medical images, consult a doctor."
    except Exception as e:
        logger.error(f"Image analysis error: {e}")
        return f"- Error: Couldn’t analyze image."

def main():
    st.set_page_config(page_title="MediBot", layout="wide")
    st.title("MediBot - Medical Assistant")

    with st.sidebar:
        st.header("Settings")
        hf_token = st.text_input("Hugging Face Token", type="password")
        voice_output = st.checkbox("Voice Output", value=True)

    if not hf_token:
        st.error("Please provide a Hugging Face Token.")
        return

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg['role']):
                st.markdown(msg['content'])

    # Input options
    st.markdown("### Ask MediBot")
    if st.button("🎤 Voice Input"):
        query = recognize_speech()
        if query:
            st.write(f"You said: {query}")
    else:
        query = st.chat_input("Type your question...")

    uploaded_image = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    # Process inputs
    if uploaded_image:
        st.image(uploaded_image, caption="Uploaded Image")
        with st.spinner("Analyzing..."):
            response = analyze_image(uploaded_image)
        with chat_container:
            with st.chat_message("user"):
                st.markdown("Image uploaded.")
            with st.chat_message("assistant"):
                st.markdown(response)
        st.session_state.messages.extend([
            {"role": "user", "content": "Image uploaded."},
            {"role": "assistant", "content": response}
        ])
        if voice_output:
            audio = text_to_speech(response.replace("- ", "").replace("\n", " "))
            if audio:
                st.audio(f"data:audio/mp3;base64,{audio}", format="audio/mp3")

    if query:
        with chat_container:
            with st.chat_message("user"):
                st.markdown(query)
        st.session_state.messages.append({"role": "user", "content": query})

        basic_response = get_basic_response(query)
        if basic_response:
            response = f"- {basic_response}"
            with chat_container:
                with st.chat_message("assistant"):
                    st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            if voice_output:
                audio = text_to_speech(basic_response)
                if audio:
                    st.audio(f"data:audio/mp3;base64,{audio}", format="audio/mp3")
        else:
            try:
                vectorstore = get_vectorstore()
                if not vectorstore:
                    return
                qa_chain = get_qa_chain(vectorstore, hf_token)
                if not qa_chain:
                    return
                with st.spinner("Thinking..."):
                    result = qa_chain.invoke({'query': query})
                answer = result["result"].strip()
                sources = result["source_documents"]

                # Ensure bullet points in response
                if not answer.startswith("-"):
                    answer_lines = [f"- {line.strip()}" for line in answer.split("\n") if line.strip()]
                    answer = "\n".join(answer_lines) if answer_lines else "- No information available."
                
                sources_text = "\n".join([f"- Page {doc.metadata.get('page', 'N/A')}: {doc.page_content[:50]}..." for doc in sources]) if sources else "- No sources found."
                response = f"{answer}\n\n**Sources:**\n{sources_text}\n- Consult a doctor for medical advice."
                
                with chat_container:
                    with st.chat_message("assistant"):
                        st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                
                if voice_output:
                    audio = text_to_speech(answer.replace("- ", "").replace("\n", " "))
                    if audio:
                        st.audio(f"data:audio/mp3;base64,{audio}", format="audio/mp3")
            except Exception as e:
                response = f"- Error: {str(e)}"
                with chat_container:
                    with st.chat_message("assistant"):
                        st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                logger.error(f"Processing error: {e}")

if __name__ == "__main__":
    main()