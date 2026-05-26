import os
import uuid
from typing import List, Dict, Any
from pathlib import Path

# LangChain Chroma and Embedding wrappers
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from pypdf import PdfReader

from agent.config import CHROMA_DB_DIR

# Initialize the embedding model globally (cached)
# We use sentence-transformers/all-MiniLM-L6-v2 as it is local, small, and fast.
try:
    embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
except Exception as e:
    print(f"Error loading local HuggingFace embeddings: {e}")
    # Fallback to none (will raise error if DB operations occur before downloading)
    embeddings_model = None

class VectorDBManager:
    def __init__(self, collection_name: str = "desktop_knowledge_base"):
        self.collection_name = collection_name
        self.persist_directory = CHROMA_DB_DIR
        self.vector_store = None
        self._init_db()

    def _init_db(self):
        """Initialize Chroma DB connection."""
        if embeddings_model is None:
            raise ValueError("Hugging Face embeddings model not loaded.")
        
        # Ensure directories exist
        os.makedirs(self.persist_directory, exist_ok=True)
        
        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=embeddings_model,
            persist_directory=self.persist_directory
        )

    def add_file(self, file_path: str) -> str:
        """
        Reads, chunks, and indexes a file (PDF, TXT, MD) into ChromaDB.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_type = path.suffix.lower()
        content = ""
        metadata = {"source": path.name, "path": str(path.resolve())}

        if file_type in [".txt", ".md"]:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        elif file_type == ".pdf":
            reader = PdfReader(path)
            pages_text = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    pages_text.append(text)
            content = "\n\n".join(pages_text)
        else:
            raise ValueError(f"Unsupported file format: {file_type}. Supported: .txt, .md, .pdf")

        if not content.strip():
            return "File is empty or no extractable text found."

        # Chunk the document
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )
        texts = text_splitter.split_text(content)
        
        # Add metadata per chunk
        metadatas = [metadata.copy() for _ in range(len(texts))]
        # Add unique IDs
        ids = [str(uuid.uuid4()) for _ in range(len(texts))]
        
        # Add to Chroma
        self.vector_store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        return f"Successfully indexed {len(texts)} chunks from {path.name}."

    def add_text_snippet(self, title: str, text: str) -> str:
        """Manually add a text snippet to the knowledge base."""
        if not text.strip():
            return "Empty snippet."
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = text_splitter.split_text(text)
        metadatas = [{"source": title, "path": "manual_input"}]
        ids = [str(uuid.uuid4()) for _ in range(len(chunks))]
        
        self.vector_store.add_texts(texts=chunks, metadatas=metadatas, ids=ids)
        return f"Successfully indexed {len(chunks)} chunks for '{title}'."

    def search(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """
        Perform similarity search on the vector store.
        Returns a list of dicts with content and metadata.
        """
        if not self.vector_store:
            return []
        
        # Chroma client returns Document objects
        results = self.vector_store.similarity_search(query, k=k)
        
        formatted_results = []
        for doc in results:
            formatted_results.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata
            })
        return formatted_results

    def get_indexed_documents(self) -> List[str]:
        """Returns a list of unique source file names currently indexed."""
        if not self.vector_store:
            return []
        
        data = self.vector_store.get()
        if not data or "metadatas" not in data:
            return []
            
        sources = set()
        for meta in data["metadatas"]:
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(list(sources))

    def get_total_chunks(self) -> int:
        """Returns total number of chunks in the database."""
        if not self.vector_store:
            return 0
        data = self.vector_store.get()
        return len(data["ids"]) if data and "ids" in data else 0

    def clear_database(self) -> None:
        """Deletes all items in the Chroma DB collection."""
        if self.vector_store:
            # Re-init vectorstore or reset it
            self.vector_store.delete_collection()
            self._init_db()
