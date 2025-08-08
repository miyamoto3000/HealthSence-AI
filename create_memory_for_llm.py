from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"

def load_pdf_files(data_path: str) -> list:
    """Load PDF files from the specified directory."""
    try:
        loader = DirectoryLoader(
            data_path,
            glob='*.pdf',
            loader_cls=PyPDFLoader,
            show_progress=True  # Shows progress bar
        )
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} PDF pages")
        return documents
    except Exception as e:
        logger.error(f"Error loading PDFs: {str(e)}")
        raise

def create_chunks(documents: list, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """Split documents into chunks."""
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True
        )
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} text chunks")
        return chunks
    except Exception as e:
        logger.error(f"Error creating chunks: {str(e)}")
        raise

def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Initialize and return the embedding model."""
    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cuda'} if torch.cuda.is_available() else {}
        )
    except Exception as e:
        logger.error(f"Error initializing embedding model: {str(e)}")
        raise

def create_and_save_vectorstore(chunks: list, embedding_model: HuggingFaceEmbeddings, db_path: str) -> None:
    """Create and save FAISS vector store."""
    try:
        db = FAISS.from_documents(chunks, embedding_model)
        db.save_local(db_path)
        logger.info(f"Vector store saved to {db_path}")
    except Exception as e:
        logger.error(f"Error creating vector store: {str(e)}")
        raise

def main():
    try:
        documents = load_pdf_files(DATA_PATH)
        chunks = create_chunks(documents)
        embedding_model = get_embedding_model()
        create_and_save_vectorstore(chunks, embedding_model, DB_FAISS_PATH)
    except Exception as e:
        logger.error(f"Main execution failed: {str(e)}")
        raise

if __name__ == "__main__":
    import torch  # Import here to check CUDA availability
    main()