import os
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_FAISS_PATH = "vectorstore/db_faiss"
HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"

class Chatbot:
    def __init__(self):
        self.HF_TOKEN = os.getenv("HF_TOKEN")
        if not self.HF_TOKEN:
            raise ValueError("HF_TOKEN environment variable not set")
        self.vectorstore = self._load_vectorstore()
        self.qa_chain = self._create_qa_chain()

    def _load_vectorstore(self) -> FAISS:
        """Load FAISS vector store."""
        try:
            if not os.path.exists(DB_FAISS_PATH):
                raise FileNotFoundError(f"Vector store not found at {DB_FAISS_PATH}")
            
            embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cuda'} if torch.cuda.is_available() else {}
            )
            return FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            raise

    def _create_qa_chain(self) -> RetrievalQA:
        """Create QA chain."""
        try:
            prompt = PromptTemplate(
                template="""
                Use the provided context to answer accurately and concisely.
                If the answer isn't in the context, say "I don't have enough information to answer this."
                
                Context: {context}
                Question: {question}
                
                Answer:
                """,
                input_variables=["context", "question"]
            )
            
            llm = HuggingFaceEndpoint(
                repo_id=HUGGINGFACE_REPO_ID,
                temperature=0.5,
                max_length=512,
                huggingfacehub_api_token=self.HF_TOKEN
            )
            
            return RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever(search_kwargs={'k': 3}),
                return_source_documents=True,
                chain_type_kwargs={'prompt': prompt}
            )
        except Exception as e:
            logger.error(f"Error creating QA chain: {str(e)}")
            raise

    def chat(self):
        """Run the chatbot interaction loop."""
        print("Welcome to the Chatbot! (type 'exit' to quit)")
        while True:
            try:
                user_query = input("\nAsk your question: ")
                if user_query.lower() == 'exit':
                    print("Goodbye!")
                    break
                
                response = self.qa_chain.invoke({'query': user_query})
                answer = response["result"]
                sources = "\nSources:\n" + "\n".join(
                    [f"- Page {doc.metadata.get('page', 'N/A')}: {doc.page_content[:100]}..."
                     for doc in response["source_documents"]]
                )
                
                print(f"\n🎯 Answer: {answer}{sources}")
                
            except Exception as e:
                logger.error(f"Error processing query: {str(e)}")
                print(f"\nError: {str(e)}")

if __name__ == "__main__":
    import torch  # For CUDA check
    try:
        chatbot = Chatbot()
        chatbot.chat()
    except Exception as e:
        logger.error(f"Chatbot initialization failed: {str(e)}")
        print(f"Failed to start chatbot: {str(e)}")