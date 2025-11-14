"""Main FastAPI application."""
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pathlib import Path

from app.core.config import settings
from app.models.schemas import HealthResponse, StatsResponse, ErrorResponse
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStoreService
from app.services.rag_chain import RAGChainService
from app.api import chat
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="A RAG-based chatbot API for document Q&A using LangChain",
    docs_url=f"{settings.api_prefix}/docs",
    redoc_url=f"{settings.api_prefix}/redoc",
    openapi_url=f"{settings.api_prefix}/openapi.json"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global service instances
document_processor: DocumentProcessor = None
vector_store: VectorStoreService = None
rag_chain: RAGChainService = None


@app.on_event("startup")
async def startup_event():
    """Initialize services on application startup."""
    global document_processor, vector_store, rag_chain
    
    logger.info("Starting RAG Chatbot API...")
    
    try:
        # Initialize document processor
        logger.info("Initializing document processor...")
        document_processor = DocumentProcessor()
        
        # Initialize vector store
        logger.info("Initializing vector store...")
        vector_store = VectorStoreService()
        
        # Initialize RAG chain
        logger.info("Initializing RAG chain...")
        rag_chain = RAGChainService(vector_store=vector_store)
        
        # Initialize API router services
        chat.init_services(document_processor, vector_store, rag_chain)
        
        # Load existing documents from directory if it exists
        docs_dir = Path(settings.documents_directory)
        if docs_dir.exists():
            logger.info(f"Loading documents from {docs_dir}...")
            chunks = document_processor.process_directory(docs_dir)
            if chunks:
                vector_store.add_documents(chunks)
                logger.info(f"Loaded {len(chunks)} chunks from existing documents")
        else:
            logger.info(f"Documents directory {docs_dir} does not exist. Creating it...")
            docs_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("RAG Chatbot API started successfully!")
        
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on application shutdown."""
    logger.info("Shutting down RAG Chatbot API...")
    
    try:
        # Persist vector store if needed
        if vector_store:
            logger.info("Persisting vector store...")
            vector_store.vectorstore.persist()
        
        logger.info("RAG Chatbot API shut down successfully")
        
    except Exception as e:
        logger.error(f"Error during shutdown: {str(e)}")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="InternalServerError",
            message="An unexpected error occurred",
            detail=str(exc) if settings.debug else None
        ).dict()
    )


@app.get(f"{settings.api_prefix}/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Health status of the service
    """
    return HealthResponse(
        status="healthy",
        version=settings.app_version
    )


@app.get(f"{settings.api_prefix}/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get system statistics.
    
    Returns:
        System statistics including document counts
    """
    try:
        # Get vector store stats
        stats = vector_store.get_collection_stats() if vector_store else {}
        
        # Get active sessions count
        active_sessions = len(rag_chain.get_active_sessions()) if rag_chain else 0
        
        return StatsResponse(
            total_documents=0,  # Would need document tracking
            total_chunks=stats.get("document_count", 0),
            active_sessions=active_sessions,
            vector_db_status=stats.get("error", "operational")
        )
        
    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        return StatsResponse(
            total_documents=0,
            total_chunks=0,
            active_sessions=0,
            vector_db_status=f"error: {str(e)}"
        )


@app.get("/")
async def root():
    """
    Root endpoint.
    
    Returns:
        Welcome message with API information
    """
    return {
        "message": "Welcome to RAG Chatbot API",
        "version": settings.app_version,
        "docs": f"{settings.api_prefix}/docs",
        "health": f"{settings.api_prefix}/health"
    }


# Include routers
app.include_router(
    chat.router,
    prefix=settings.api_prefix,
    tags=["chat"]
)


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )