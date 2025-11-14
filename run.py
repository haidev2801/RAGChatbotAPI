"""Script to start the RAG Chatbot API server."""
import uvicorn
from app.core.config import settings


if __name__ == "__main__":
    print(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║           RAG Chatbot API - Starting Server              ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    
    Server Configuration:
    - Host: {settings.host}
    - Port: {settings.port}
    - Debug Mode: {settings.debug}
    - Log Level: {settings.log_level}
    
    API Documentation will be available at:
    - Swagger UI: http://{settings.host}:{settings.port}{settings.api_prefix}/docs
    - ReDoc: http://{settings.host}:{settings.port}{settings.api_prefix}/redoc
    
    Starting server...
    """)
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )