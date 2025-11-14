"""Pydantic models for request/response validation."""
from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Model for a chat message."""
    role: str = Field(..., description="Role of the message sender (user/assistant/system)")
    content: str = Field(..., description="Content of the message")
    timestamp: Optional[datetime] = Field(default_factory=datetime.now)


class ChatRequest(BaseModel):
    """Model for chat request."""
    message: str = Field(..., min_length=1, description="User's message")
    session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")
    use_history: bool = Field(True, description="Whether to use conversation history")
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "What is RAG?",
                "session_id": "user-123",
                "use_history": True
            }
        }


class ChatResponse(BaseModel):
    """Model for chat response."""
    response: str = Field(..., description="Assistant's response")
    session_id: str = Field(..., description="Session ID for this conversation")
    sources: Optional[List[Dict[str, Any]]] = Field(None, description="Source documents used")
    
    class Config:
        json_schema_extra = {
            "example": {
                "response": "RAG stands for Retrieval-Augmented Generation...",
                "session_id": "user-123",
                "sources": [
                    {
                        "content": "RAG is a technique...",
                        "metadata": {"source": "doc1.md"}
                    }
                ]
            }
        }


class DocumentUploadRequest(BaseModel):
    """Model for document upload request."""
    filename: str = Field(..., description="Name of the document file")
    content: str = Field(..., description="Content of the document")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "filename": "guide.md",
                "content": "# Guide\n\nThis is a guide...",
                "metadata": {"author": "John Doe", "category": "tutorial"}
            }
        }


class DocumentUploadResponse(BaseModel):
    """Model for document upload response."""
    document_id: str = Field(..., description="Unique ID of the uploaded document")
    filename: str = Field(..., description="Name of the document")
    chunks_created: int = Field(..., description="Number of chunks created from the document")
    message: str = Field(..., description="Status message")


class DocumentInfo(BaseModel):
    """Model for document information."""
    document_id: str = Field(..., description="Unique ID of the document")
    filename: str = Field(..., description="Name of the document")
    chunk_count: int = Field(..., description="Number of chunks")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    created_at: datetime = Field(default_factory=datetime.now)


class DocumentListResponse(BaseModel):
    """Model for list of documents response."""
    documents: List[DocumentInfo] = Field(..., description="List of documents")
    total: int = Field(..., description="Total number of documents")


class ConversationHistory(BaseModel):
    """Model for conversation history."""
    session_id: str = Field(..., description="Session ID")
    messages: List[ChatMessage] = Field(..., description="List of messages in the conversation")
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class HealthResponse(BaseModel):
    """Model for health check response."""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="Application version")
    timestamp: datetime = Field(default_factory=datetime.now)


class StatsResponse(BaseModel):
    """Model for system statistics response."""
    total_documents: int = Field(..., description="Total number of documents")
    total_chunks: int = Field(..., description="Total number of document chunks")
    active_sessions: int = Field(..., description="Number of active conversation sessions")
    vector_db_status: str = Field(..., description="Vector database status")


class ErrorResponse(BaseModel):
    """Model for error response."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid input",
                "detail": "Message field is required"
            }
        }