"""Application configuration settings."""
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Application
    app_name: str = "RAG Chatbot API"
    app_version: str = "0.1.0"
    debug: bool = False
    
    # API Configuration
    api_prefix: str = "/api"
    host: str = "0.0.0.0"
    port: int = 8000
    
    # OpenAI Configuration
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-3.5-turbo"
    openai_temperature: float = 0.7
    openai_max_tokens: int = 500
    
    # Embeddings Configuration
    embeddings_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings_device: str = "cpu"  # "cpu" or "cuda"
    
    # ChromaDB Configuration
    chroma_persist_directory: str = "./data/chroma"
    chroma_collection_name: str = "documents"
    
    # Document Processing
    chunk_size: int = 1000
    chunk_overlap: int = 200
    documents_directory: str = "./data/documents"
    
    # RAG Configuration
    retriever_k: int = 4  # Number of documents to retrieve
    
    # Conversation Memory
    memory_max_token_limit: int = 2000
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="allow"
    )


# Global settings instance
settings = Settings()