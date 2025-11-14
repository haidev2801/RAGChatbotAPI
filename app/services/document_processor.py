"""Document processing service for handling markdown files."""
from typing import List, Dict, Any, Optional
from pathlib import Path
import hashlib
from datetime import datetime

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

from app.core.config import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class DocumentProcessor:
    """Process and chunk markdown documents for RAG."""
    
    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap
    ):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize text splitter optimized for markdown
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            length_function=len,
        )
        
        logger.info(
            f"DocumentProcessor initialized with chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}"
        )
    
    def generate_document_id(self, filename: str, content: str) -> str:
        """
        Generate a unique ID for a document.
        
        Args:
            filename: Name of the document
            content: Content of the document
            
        Returns:
            Unique document ID
        """
        hash_input = f"{filename}:{content[:100]}"
        return hashlib.md5(hash_input.encode()).hexdigest()
    
    def process_markdown_file(
        self,
        filepath: Path,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Process a markdown file and split it into chunks.
        
        Args:
            filepath: Path to the markdown file
            metadata: Additional metadata to attach to chunks
            
        Returns:
            List of Document objects
        """
        try:
            # Read the file
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Generate document ID
            doc_id = self.generate_document_id(filepath.name, content)
            
            # Prepare metadata
            doc_metadata = {
                "source": str(filepath),
                "filename": filepath.name,
                "document_id": doc_id,
                "created_at": datetime.now().isoformat(),
            }
            
            if metadata:
                doc_metadata.update(metadata)
            
            # Split the content
            chunks = self.text_splitter.create_documents(
                texts=[content],
                metadatas=[doc_metadata]
            )
            
            # Add chunk index to metadata
            for idx, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = idx
                chunk.metadata["total_chunks"] = len(chunks)
            
            logger.info(
                f"Processed {filepath.name}: created {len(chunks)} chunks "
                f"(doc_id: {doc_id})"
            )
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing file {filepath}: {str(e)}")
            raise
    
    def process_markdown_content(
        self,
        content: str,
        filename: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Process markdown content from a string.
        
        Args:
            content: Markdown content
            filename: Name for the document
            metadata: Additional metadata to attach to chunks
            
        Returns:
            List of Document objects
        """
        try:
            # Generate document ID
            doc_id = self.generate_document_id(filename, content)
            
            # Prepare metadata
            doc_metadata = {
                "source": filename,
                "filename": filename,
                "document_id": doc_id,
                "created_at": datetime.now().isoformat(),
            }
            
            if metadata:
                doc_metadata.update(metadata)
            
            # Split the content
            chunks = self.text_splitter.create_documents(
                texts=[content],
                metadatas=[doc_metadata]
            )
            
            # Add chunk index to metadata
            for idx, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = idx
                chunk.metadata["total_chunks"] = len(chunks)
            
            logger.info(
                f"Processed content for {filename}: created {len(chunks)} chunks "
                f"(doc_id: {doc_id})"
            )
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing content for {filename}: {str(e)}")
            raise
    
    def process_directory(
        self,
        directory_path: Path,
        pattern: str = "*.md"
    ) -> List[Document]:
        """
        Process all markdown files in a directory.
        
        Args:
            directory_path: Path to the directory
            pattern: File pattern to match (default: *.md)
            
        Returns:
            List of all Document chunks from all files
        """
        all_chunks = []
        
        if not directory_path.exists():
            logger.warning(f"Directory {directory_path} does not exist")
            return all_chunks
        
        # Find all matching files
        files = list(directory_path.glob(pattern))
        logger.info(f"Found {len(files)} markdown files in {directory_path}")
        
        # Process each file
        for filepath in files:
            try:
                chunks = self.process_markdown_file(filepath)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Failed to process {filepath}: {str(e)}")
                continue
        
        logger.info(f"Processed directory: total {len(all_chunks)} chunks from {len(files)} files")
        
        return all_chunks
    
    def extract_headers(self, content: str) -> List[str]:
        """
        Extract markdown headers from content.
        
        Args:
            content: Markdown content
            
        Returns:
            List of headers
        """
        headers = []
        for line in content.split('\n'):
            if line.startswith('#'):
                headers.append(line.strip())
        return headers