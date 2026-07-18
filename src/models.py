"""
Pydantic models for the Personal Knowledge Base.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class DocumentMetadata(BaseModel):
    """Metadata for a document."""
    
    source: str = Field(..., description="Source file path or URL")
    title: Optional[str] = Field(None, description="Document title")
    author: Optional[str] = Field(None, description="Document author")
    date: Optional[str] = Field(None, description="Document date")
    page: Optional[int] = Field(None, description="Page number")
    chunk_id: int = Field(..., description="Chunk ID within document")


class DocumentChunk(BaseModel):
    """A chunk of a document."""
    
    content: str
    metadata: DocumentMetadata
    embedding: Optional[List[float]] = None


class QueryRequest(BaseModel):
    """Request for querying the knowledge base."""
    
    question: str
    k: int = Field(4, ge=1, le=20, description="Number of chunks to retrieve")
    filter_metadata: Optional[Dict[str, Any]] = Field(None, description="Metadata filter")


class QueryResponse(BaseModel):
    """Response from the knowledge base."""
    
    question: str
    answer: str
    sources: List[Dict[str, Any]]
    confidence: Optional[float] = None
    tokens_used: Optional[int] = None


class IngestionResult(BaseModel):
    """Result of document ingestion."""
    
    document: str
    chunks_created: int
    chunks_stored: int
    success: bool
    error: Optional[str] = None
