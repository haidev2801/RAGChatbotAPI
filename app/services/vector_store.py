"""Vector store service for document embeddings and retrieval."""
from typing import List, Optional, Dict, Any
from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document
from langchain.schema import BaseRetriever

from app.core.config import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class VectorStoreService:
    """Service for managing vector database operations."""
    
    def __init__(
        self,
        persist_directory: str = settings.chroma_persist_directory,
        collection_name: str = settings.chroma_collection_name,
        embeddings_model: str = settings.embeddings_model
    ):
        """
        Initialize the vector store service.
        
        Args:
            persist_directory: Directory to persist ChromaDB data
            collection_name: Name of the collection
            embeddings_model: Name of the embeddings model
        """
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        
        # Create persist directory if it doesn't exist
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize embeddings
        logger.info(f"Loading embeddings model: {embeddings_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embeddings_model,
            model_kwargs={'device': settings.embeddings_device}
        )
        
        # Initialize or load vector store
        self.vectorstore = self._initialize_vectorstore()
        
        logger.info(
            f"VectorStoreService initialized with collection: {collection_name}"
        )
    
    def _initialize_vectorstore(self) -> Chroma:
        """
        Initialize or load the ChromaDB vector store.
        
        Returns:
            Chroma vector store instance
        """
        try:
            # Try to load existing vectorstore
            vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_directory)
            )
            logger.info(f"Loaded existing vector store from {self.persist_directory}")
            return vectorstore
            
        except Exception as e:
            logger.warning(f"Could not load existing vector store: {str(e)}")
            logger.info("Creating new vector store")
            
            # Create new vectorstore
            vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_directory)
            )
            return vectorstore
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
            
        Returns:
            List of document IDs
        """
        try:
            if not documents:
                logger.warning("No documents provided to add")
                return []
            
            # Add documents to vector store
            ids = self.vectorstore.add_documents(documents)
            
            # Persist changes
            self.vectorstore.persist()
            
            logger.info(f"Added {len(documents)} documents to vector store")
            return ids
            
        except Exception as e:
            logger.error(f"Error adding documents to vector store: {str(e)}")
            raise
    
    def similarity_search(
        self,
        query: str,
        k: int = settings.retriever_k,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Perform similarity search on the vector store.
        
        Args:
            query: Query string
            k: Number of documents to return
            filter: Metadata filter
            
        Returns:
            List of similar documents
        """
        try:
            results = self.vectorstore.similarity_search(
                query=query,
                k=k,
                filter=filter
            )
            
            logger.info(f"Similarity search returned {len(results)} documents")
            return results
            
        except Exception as e:
            logger.error(f"Error performing similarity search: {str(e)}")
            raise
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = settings.retriever_k,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[tuple[Document, float]]:
        """
        Perform similarity search with relevance scores.
        
        Args:
            query: Query string
            k: Number of documents to return
            filter: Metadata filter
            
        Returns:
            List of tuples (Document, score)
        """
        try:
            results = self.vectorstore.similarity_search_with_score(
                query=query,
                k=k,
                filter=filter
            )
            
            logger.info(
                f"Similarity search with score returned {len(results)} documents"
            )
            return results
            
        except Exception as e:
            logger.error(f"Error performing similarity search with score: {str(e)}")
            raise
    
    def get_retriever(self, **kwargs) -> BaseRetriever:
        """
        Get a retriever instance for the vector store.
        
        Args:
            **kwargs: Additional arguments for the retriever
            
        Returns:
            Retriever instance
        """
        search_kwargs = {
            "k": kwargs.get("k", settings.retriever_k)
        }
        
        if "filter" in kwargs:
            search_kwargs["filter"] = kwargs["filter"]
        
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs
        )
        
        logger.info("Created retriever instance")
        return retriever
    
    def delete_documents(
        self,
        document_id: Optional[str] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Delete documents from the vector store.
        
        Args:
            document_id: ID of specific document to delete
            filter: Metadata filter for documents to delete
            
        Returns:
            True if successful
        """
        try:
            if document_id:
                # Delete by document ID
                self.vectorstore.delete(ids=[document_id])
                logger.info(f"Deleted document with ID: {document_id}")
            elif filter:
                # Delete by filter - need to search first then delete
                docs = self.vectorstore.get(where=filter)
                if docs and docs.get('ids'):
                    self.vectorstore.delete(ids=docs['ids'])
                    logger.info(f"Deleted {len(docs['ids'])} documents matching filter")
            else:
                logger.warning("No document_id or filter provided for deletion")
                return False
            
            # Persist changes
            self.vectorstore.persist()
            return True
            
        except Exception as e:
            logger.error(f"Error deleting documents: {str(e)}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            collection = self.vectorstore._collection
            count = collection.count()
            
            stats = {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": str(self.persist_directory)
            }
            
            logger.info(f"Collection stats: {stats}")
            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {str(e)}")
            return {
                "collection_name": self.collection_name,
                "document_count": 0,
                "persist_directory": str(self.persist_directory),
                "error": str(e)
            }
    
    def clear_collection(self) -> bool:
        """
        Clear all documents from the collection.
        
        Returns:
            True if successful
        """
        try:
            # Delete the collection and recreate it
            self.vectorstore.delete_collection()
            self.vectorstore = self._initialize_vectorstore()
            
            logger.info("Cleared all documents from collection")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing collection: {str(e)}")
            raise