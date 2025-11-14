"""Chat API endpoints."""
from typing import Optional
from fastapi import APIRouter, HTTPException, status, UploadFile, File
from pathlib import Path

from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentUploadRequest,
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentInfo,
    ConversationHistory,
    ChatMessage
)
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStoreService
from app.services.rag_chain import RAGChainService
from app.utils.logger import setup_logger
from app.core.config import settings

logger = setup_logger(__name__)

# Initialize router
router = APIRouter()

# Initialize services (these will be injected as dependencies in main.py)
document_processor: Optional[DocumentProcessor] = None
vector_store: Optional[VectorStoreService] = None
rag_chain: Optional[RAGChainService] = None


def init_services(
    doc_processor: DocumentProcessor,
    vec_store: VectorStoreService,
    rag_svc: RAGChainService
):
    """Initialize services for the router."""
    global document_processor, vector_store, rag_chain
    document_processor = doc_processor
    vector_store = vec_store
    rag_chain = rag_svc
    logger.info("Chat API services initialized")


@router.post("/chat/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the chatbot and get a response.
    
    Args:
        request: Chat request with message and session info
        
    Returns:
        Chat response with answer and sources
    """
    try:
        if not rag_chain:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="RAG service not initialized"
            )
        
        logger.info(f"Chat request from session {request.session_id}: {request.message[:50]}...")
        
        # Generate session ID if not provided
        session_id = request.session_id or f"session_{hash(request.message)}"
        
        # Query the RAG system
        result = rag_chain.query(
            question=request.message,
            session_id=session_id,
            use_memory=request.use_history
        )
        
        response = ChatResponse(
            response=result["answer"],
            session_id=session_id,
            sources=result.get("sources", [])
        )
        
        logger.info(f"Successfully processed chat request for session {session_id}")
        return response
        
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing chat request: {str(e)}"
        )


@router.get("/chat/history/{session_id}", response_model=ConversationHistory)
async def get_conversation_history(session_id: str):
    """
    Get conversation history for a session.
    
    Args:
        session_id: Session identifier
        
    Returns:
        Conversation history
    """
    try:
        if not rag_chain:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="RAG service not initialized"
            )
        
        logger.info(f"Retrieving history for session {session_id}")
        
        history = rag_chain.get_conversation_history(session_id)
        
        messages = [
            ChatMessage(role=msg["role"], content=msg["content"])
            for msg in history
        ]
        
        return ConversationHistory(
            session_id=session_id,
            messages=messages
        )
        
    except Exception as e:
        logger.error(f"Error getting conversation history: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving conversation history: {str(e)}"
        )


@router.delete("/chat/history/{session_id}")
async def clear_conversation_history(session_id: str):
    """
    Clear conversation history for a session.
    
    Args:
        session_id: Session identifier
        
    Returns:
        Success message
    """
    try:
        if not rag_chain:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="RAG service not initialized"
            )
        
        logger.info(f"Clearing history for session {session_id}")
        
        success = rag_chain.clear_memory(session_id)
        
        if success:
            return {"message": f"Conversation history cleared for session {session_id}"}
        else:
            return {"message": f"No conversation history found for session {session_id}"}
        
    except Exception as e:
        logger.error(f"Error clearing conversation history: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error clearing conversation history: {str(e)}"
        )


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(request: DocumentUploadRequest):
    """
    Upload a markdown document for processing.
    
    Args:
        request: Document upload request
        
    Returns:
        Upload response with document info
    """
    try:
        if not document_processor or not vector_store:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Document services not initialized"
            )
        
        logger.info(f"Uploading document: {request.filename}")
        
        # Process the document
        chunks = document_processor.process_markdown_content(
            content=request.content,
            filename=request.filename,
            metadata=request.metadata
        )
        
        # Add to vector store
        ids = vector_store.add_documents(chunks)
        
        # Get document ID from first chunk
        document_id = chunks[0].metadata.get("document_id", ids[0])
        
        response = DocumentUploadResponse(
            document_id=document_id,
            filename=request.filename,
            chunks_created=len(chunks),
            message=f"Successfully uploaded and processed {request.filename}"
        )
        
        logger.info(f"Successfully uploaded document {request.filename} with {len(chunks)} chunks")
        return response
        
    except Exception as e:
        logger.error(f"Error uploading document: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error uploading document: {str(e)}"
        )


@router.post("/documents/upload-file")
async def upload_document_file(file: UploadFile = File(...)):
    """
    Upload a markdown file for processing.
    
    Args:
        file: Uploaded file
        
    Returns:
        Upload response with document info
    """
    try:
        if not document_processor or not vector_store:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Document services not initialized"
            )
        
        # Validate file type
        if not file.filename.endswith('.md'):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only markdown (.md) files are supported"
            )
        
        logger.info(f"Uploading file: {file.filename}")
        
        # Read file content
        content = await file.read()
        content_str = content.decode('utf-8')
        
        # Process the document
        chunks = document_processor.process_markdown_content(
            content=content_str,
            filename=file.filename,
            metadata={}
        )
        
        # Add to vector store
        ids = vector_store.add_documents(chunks)
        
        # Get document ID from first chunk
        document_id = chunks[0].metadata.get("document_id", ids[0])
        
        response = DocumentUploadResponse(
            document_id=document_id,
            filename=file.filename,
            chunks_created=len(chunks),
            message=f"Successfully uploaded and processed {file.filename}"
        )
        
        logger.info(f"Successfully uploaded file {file.filename} with {len(chunks)} chunks")
        return response
        
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be valid UTF-8 encoded text"
        )
    except Exception as e:
        logger.error(f"Error uploading file: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error uploading file: {str(e)}"
        )


@router.get("/documents/", response_model=DocumentListResponse)
async def list_documents():
    """
    List all uploaded documents.
    
    Returns:
        List of documents
    """
    try:
        if not vector_store:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vector store not initialized"
            )
        
        logger.info("Listing documents")
        
        stats = vector_store.get_collection_stats()
        
        # For now, return basic stats
        # In a production system, you'd want to track document metadata separately
        return DocumentListResponse(
            documents=[],
            total=stats.get("document_count", 0)
        )
        
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error listing documents: {str(e)}"
        )


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """
    Delete a document from the vector store.
    
    Args:
        document_id: Document identifier
        
    Returns:
        Success message
    """
    try:
        if not vector_store:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vector store not initialized"
            )
        
        logger.info(f"Deleting document {document_id}")
        
        # Delete by document_id filter
        success = vector_store.delete_documents(
            filter={"document_id": document_id}
        )
        
        if success:
            return {"message": f"Successfully deleted document {document_id}"}
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document {document_id} not found"
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting document: {str(e)}"
        )