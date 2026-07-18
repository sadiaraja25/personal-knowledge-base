"""
Ingest documents into the knowledge base.
"""

import os
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from src.models import DocumentMetadata, IngestionResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentIngester:
    """Ingest documents into a vector database."""
    
    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 512,
        chunk_overlap: int = 50
    ):
        """
        Initialize the document ingester.
        
        Args:
            persist_directory: Where to store the vector database
            embedding_model: Name of the embedding model
            chunk_size: Size of chunks in tokens
            chunk_overlap: Overlap between chunks
        """
        self.persist_directory = persist_directory
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize embeddings
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Initialize vector store
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings,
            collection_name="knowledge_base"
        )
        logger.info(f"Vector store initialized at: {persist_directory}")
    
    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a document based on its file extension.
        
        Supports: PDF, TXT, CSV, Markdown
        """
        file_path = Path(file_path)
        ext = file_path.suffix.lower()
        
        try:
            if ext == '.pdf':
                loader = PyPDFLoader(str(file_path))
                return loader.load()
            elif ext == '.txt' or ext == '.md':
                loader = TextLoader(str(file_path))
                return loader.load()
            elif ext == '.csv':
                loader = CSVLoader(str(file_path))
                return loader.load()
            else:
                raise ValueError(f"Unsupported file type: {ext}")
                
        except Exception as e:
            logger.error(f"Failed to load {file_path}: {e}")
            raise
    
    def split_document(self, document: Document) -> List[Document]:
        """
        Split a document into chunks.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
            length_function=len
        )
        
        return splitter.split_documents([document])
    
    def add_metadata(self, chunks: List[Document], source: str) -> List[Document]:
        """
        Add metadata to each chunk.
        """
        for i, chunk in enumerate(chunks):
            # Add source
            chunk.metadata['source'] = source
            
            # Add chunk ID
            chunk.metadata['chunk_id'] = i
            
            # Add total chunks
            chunk.metadata['total_chunks'] = len(chunks)
            
            # Add timestamp
            from datetime import datetime
            chunk.metadata['ingested_at'] = datetime.now().isoformat()
        
        return chunks
    
    def ingest(self, file_path: str) -> IngestionResult:
        """
        Ingest a document into the vector store.
        """
        try:
            logger.info(f"Processing: {file_path}")
            
            # Load document
            documents = self.load_document(file_path)
            logger.info(f"Loaded {len(documents)} pages")
            
            # Split into chunks
            all_chunks = []
            for doc in documents:
                chunks = self.split_document(doc)
                all_chunks.extend(chunks)
            
            logger.info(f"Created {len(all_chunks)} chunks")
            
            # Add metadata
            all_chunks = self.add_metadata(all_chunks, file_path)
            
            # Add to vector store
            self.vectorstore.add_documents(all_chunks)
            logger.info(f"Added {len(all_chunks)} chunks to vector store")
            
            return IngestionResult(
                document=file_path,
                chunks_created=len(all_chunks),
                chunks_stored=len(all_chunks),
                success=True
            )
            
        except Exception as e:
            logger.error(f"Failed to ingest {file_path}: {e}")
            return IngestionResult(
                document=file_path,
                chunks_created=0,
                chunks_stored=0,
                success=False,
                error=str(e)
            )
    
    def ingest_directory(self, directory: str) -> List[IngestionResult]:
        """
        Ingest all documents in a directory.
        """
        results = []
        directory = Path(directory)
        
        supported_extensions = ['.pdf', '.txt', '.md', '.csv']
        
        for file_path in directory.iterdir():
            if file_path.suffix.lower() in supported_extensions:
                result = self.ingest(str(file_path))
                results.append(result)
            else:
                logger.warning(f"Skipping unsupported file: {file_path}")
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge base.
        """
        try:
            # This is approximate - ChromaDB doesn't provide a direct count
            # We'll use a workaround
            count = len(self.vectorstore.get()['ids'])
            return {
                "total_chunks": count,
                "persist_directory": self.persist_directory,
                "embedding_model": "all-MiniLM-L6-v2",
                "chunk_size": self.chunk_size
            }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {"error": str(e)}
