"""RAG chain service for question answering with document retrieval."""
from typing import Dict, Any, List, Optional
from datetime import datetime

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import BaseRetriever

from app.core.config import settings
from app.utils.logger import setup_logger
from app.services.vector_store import VectorStoreService

logger = setup_logger(__name__)


# Default prompt template for RAG
RAG_PROMPT_TEMPLATE = """You are a helpful AI assistant that answers questions based on the provided context.
Use the following pieces of context to answer the question at the end.
If you don't know the answer or the context doesn't contain relevant information, just say that you don't know, don't try to make up an answer.
Always be helpful, accurate, and concise in your responses.

Context:
{context}

Question: {question}

Helpful Answer:"""


class RAGChainService:
    """Service for RAG-based question answering."""
    
    def __init__(
        self,
        vector_store: VectorStoreService,
        openai_api_key: Optional[str] = None,
        model_name: str = settings.openai_model,
        temperature: float = settings.openai_temperature
    ):
        """
        Initialize the RAG chain service.
        
        Args:
            vector_store: Vector store service instance
            openai_api_key: OpenAI API key
            model_name: Name of the LLM model
            temperature: Temperature for generation
        """
        self.vector_store = vector_store
        
        # Initialize LLM
        api_key = openai_api_key or settings.openai_api_key
        if not api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
        
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_key=api_key,
            max_tokens=settings.openai_max_tokens
        )
        
        # Create custom prompt
        self.prompt = PromptTemplate(
            template=RAG_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )
        
        # Store conversation memories by session
        self.memories: Dict[str, ConversationBufferMemory] = {}
        
        logger.info(
            f"RAGChainService initialized with model: {model_name}, "
            f"temperature: {temperature}"
        )
    
    def _get_or_create_memory(self, session_id: str) -> ConversationBufferMemory:
        """
        Get or create conversation memory for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Conversation memory instance
        """
        if session_id not in self.memories:
            self.memories[session_id] = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="answer"
            )
            logger.info(f"Created new memory for session: {session_id}")
        
        return self.memories[session_id]
    
    def _create_chain(
        self,
        retriever: BaseRetriever,
        memory: Optional[ConversationBufferMemory] = None
    ) -> ConversationalRetrievalChain:
        """
        Create a conversational retrieval chain.
        
        Args:
            retriever: Document retriever
            memory: Conversation memory (optional)
            
        Returns:
            Conversational retrieval chain
        """
        chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=memory,
            return_source_documents=True,
            verbose=True
        )
        
        return chain
    
    def query(
        self,
        question: str,
        session_id: str = "default",
        use_memory: bool = True,
        k: int = settings.retriever_k
    ) -> Dict[str, Any]:
        """
        Query the RAG system with a question.
        
        Args:
            question: User's question
            session_id: Session identifier for conversation continuity
            use_memory: Whether to use conversation memory
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with answer and source documents
        """
        try:
            logger.info(f"Processing query for session {session_id}: {question[:50]}...")
            
            # Get retriever
            retriever = self.vector_store.get_retriever(k=k)
            
            # Get or create memory if needed
            memory = None
            if use_memory:
                memory = self._get_or_create_memory(session_id)
            
            # Create chain
            chain = self._create_chain(retriever, memory)
            
            # Run query
            result = chain({"question": question})
            
            # Extract answer and sources
            answer = result.get("answer", "")
            source_docs = result.get("source_documents", [])
            
            # Format sources
            sources = []
            for doc in source_docs:
                sources.append({
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "metadata": doc.metadata
                })
            
            response = {
                "answer": answer,
                "sources": sources,
                "session_id": session_id,
                "timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"Successfully processed query for session {session_id}")
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            raise
    
    def clear_memory(self, session_id: str) -> bool:
        """
        Clear conversation memory for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if successful
        """
        try:
            if session_id in self.memories:
                del self.memories[session_id]
                logger.info(f"Cleared memory for session: {session_id}")
                return True
            else:
                logger.warning(f"No memory found for session: {session_id}")
                return False
                
        except Exception as e:
            logger.error(f"Error clearing memory: {str(e)}")
            raise
    
    def get_conversation_history(self, session_id: str) -> List[Dict[str, str]]:
        """
        Get conversation history for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            List of conversation messages
        """
        try:
            if session_id not in self.memories:
                logger.info(f"No history found for session: {session_id}")
                return []
            
            memory = self.memories[session_id]
            messages = memory.chat_memory.messages
            
            history = []
            for msg in messages:
                history.append({
                    "role": msg.type,
                    "content": msg.content
                })
            
            logger.info(f"Retrieved {len(history)} messages for session {session_id}")
            return history
            
        except Exception as e:
            logger.error(f"Error getting conversation history: {str(e)}")
            raise
    
    def get_active_sessions(self) -> List[str]:
        """
        Get list of active session IDs.
        
        Returns:
            List of session IDs
        """
        return list(self.memories.keys())