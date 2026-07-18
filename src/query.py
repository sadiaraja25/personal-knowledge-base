"""
Query the knowledge base.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from src.models import QueryRequest, QueryResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()
class KnowledgeBaseQuery:
    """Query the knowledge base and get answers."""
    
    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        model_name: str = "llama-3.1-8b-instant",
        temperature: float = 0.3,
        k: int = 4
    ):
        """
        Initialize the query system.
        
        Args:
            persist_directory: Where the vector DB is stored
            embedding_model: Name of the embedding model
            model_name: Groq model name
            temperature: LLM temperature
            k: Default number of chunks to retrieve
        """
        self.k = k
        
        # Load embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Load vector store
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings,
            collection_name="knowledge_base"
        )
        
        # Initialize LLM
        self.llm = ChatGroq(
            model=model_name,
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        # Initialize prompt
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("user", "Context:\n{context}\n\nQuestion: {question}")
        ])
        
        self.parser = StrOutputParser()
        self.chain = self.prompt | self.llm | self.parser
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for the LLM."""
        return """You are a knowledgeable assistant with access to a personal knowledge base.

RULES:
1. ONLY use the provided context to answer questions
2. If the context doesn't contain the answer, say: "I don't have information about this"
3. Cite your sources using [Source: filename]
4. Be concise but complete
5. If you find conflicting information, mention both perspectives

Your answers should be accurate, helpful, and well-cited."""
    
    def retrieve(self, question: str, k: int = None, filter_metadata: Dict[str, Any] = None) -> List[Dict]:
        """
        Retrieve relevant chunks from the knowledge base.
        """
        k = k or self.k
        
        # Search with filters if provided
        if filter_metadata:
            results = self.vectorstore.similarity_search_with_score(
                question,
                k=k,
                filter=filter_metadata
            )
        else:
            results = self.vectorstore.similarity_search_with_score(
                question,
                k=k
            )
        
        # Format results
        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": score
            })
        
        return formatted_results
    
    def answer(self, query: QueryRequest) -> QueryResponse:
        """
        Answer a question using the knowledge base.
        """
        try:
            # Retrieve relevant chunks
            chunks = self.retrieve(
                query.question,
                query.k,
                query.filter_metadata
            )
            
            # Build context
            context = "\n\n".join([
                f"[Source: {chunk['metadata'].get('source', 'unknown')}]\n{chunk['content']}"
                for chunk in chunks
            ])
            
            # Generate answer
            answer = self.chain.invoke({
                "context": context,
                "question": query.question
            })
            
            # Extract sources
            sources = []
            for chunk in chunks:
                source = chunk['metadata'].get('source', 'unknown')
                if source not in sources:
                    sources.append({
                        "source": source,
                        "page": chunk['metadata'].get('page', None),
                        "chunk_id": chunk['metadata'].get('chunk_id', None)
                    })
            
            return QueryResponse(
                question=query.question,
                answer=answer,
                sources=sources,
                confidence=None  # Could implement confidence scoring
            )
            
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return QueryResponse(
                question=query.question,
                answer=f"Error: {e}",
                sources=[]
            )
    
    def search_only(self, question: str, k: int = 4) -> List[Dict]:
        """
        Search only, without generating an answer.
        """
        return self.retrieve(question, k)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge base.
        """
        try:
            count = len(self.vectorstore.get()['ids'])
            return {
                "total_chunks": count,
                "embedding_model": "all-MiniLM-L6-v2",
                "default_k": self.k
            }
        except Exception as e:
            return {"error": str(e)}

