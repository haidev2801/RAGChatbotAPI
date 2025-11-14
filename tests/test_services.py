"""Tests for service modules."""
import pytest
from pathlib import Path
from app.services.document_processor import DocumentProcessor
from langchain.docstore.document import Document


class TestDocumentProcessor:
    """Tests for DocumentProcessor service."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    
    def test_initialization(self):
        """Test DocumentProcessor initialization."""
        assert self.processor.chunk_size == 500
        assert self.processor.chunk_overlap == 50
        assert self.processor.text_splitter is not None
    
    def test_generate_document_id(self):
        """Test document ID generation."""
        doc_id_1 = self.processor.generate_document_id("test.md", "content")
        doc_id_2 = self.processor.generate_document_id("test.md", "content")
        doc_id_3 = self.processor.generate_document_id("test.md", "different")
        
        # Same input should generate same ID
        assert doc_id_1 == doc_id_2
        # Different input should generate different ID
        assert doc_id_1 != doc_id_3
        # ID should be a valid hex string
        assert len(doc_id_1) == 32
    
    def test_process_markdown_content(self):
        """Test processing markdown content."""
        content = """# Test Document

This is a test document with some content.

## Section 1

More content here.

## Section 2

Even more content.
"""
        chunks = self.processor.process_markdown_content(
            content=content,
            filename="test.md"
        )
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, Document) for chunk in chunks)
        
        # Check metadata
        first_chunk = chunks[0]
        assert first_chunk.metadata["filename"] == "test.md"
        assert "document_id" in first_chunk.metadata
        assert "chunk_index" in first_chunk.metadata
        assert "total_chunks" in first_chunk.metadata
    
    def test_process_markdown_content_with_metadata(self):
        """Test processing markdown with custom metadata."""
        content = "# Test\n\nContent"
        metadata = {"author": "Test Author", "category": "test"}
        
        chunks = self.processor.process_markdown_content(
            content=content,
            filename="test.md",
            metadata=metadata
        )
        
        assert chunks[0].metadata["author"] == "Test Author"
        assert chunks[0].metadata["category"] == "test"
    
    def test_extract_headers(self):
        """Test extracting headers from markdown."""
        content = """# Main Title
Some content
## Subsection
More content
### Sub-subsection
Even more
"""
        headers = self.processor.extract_headers(content)
        
        assert len(headers) == 3
        assert "# Main Title" in headers
        assert "## Subsection" in headers
        assert "### Sub-subsection" in headers
    
    def test_chunk_size_respected(self):
        """Test that chunk size is respected."""
        # Create a long document
        long_content = "This is a test sentence. " * 100
        
        chunks = self.processor.process_markdown_content(
            content=long_content,
            filename="long.md"
        )
        
        # Most chunks should be around the chunk size
        for chunk in chunks[:-1]:  # Exclude last chunk which may be smaller
            assert len(chunk.page_content) <= self.processor.chunk_size + 100


class TestVectorStore:
    """Tests for VectorStore service."""
    
    @pytest.fixture(autouse=True)
    def setup_method(self, tmp_path):
        """Set up test fixtures with temporary directory."""
        self.test_dir = tmp_path / "test_chroma"
        self.test_dir.mkdir(exist_ok=True)
    
    def test_vector_store_initialization(self):
        """Test VectorStore initialization."""
        # This test requires actual initialization which needs embeddings
        # Skip if running without proper setup
        pytest.skip("Requires embeddings model and environment setup")


class TestRAGChain:
    """Tests for RAG chain service."""
    
    def test_rag_chain_initialization(self):
        """Test RAG chain initialization."""
        # This test requires OpenAI API key
        pytest.skip("Requires OpenAI API key and vector store setup")


class TestDocumentProcessorIntegration:
    """Integration tests for document processing pipeline."""
    
    def test_process_multiple_documents(self):
        """Test processing multiple documents."""
        processor = DocumentProcessor()
        
        doc1_content = "# Document 1\n\nContent for document 1."
        doc2_content = "# Document 2\n\nContent for document 2."
        
        chunks1 = processor.process_markdown_content(doc1_content, "doc1.md")
        chunks2 = processor.process_markdown_content(doc2_content, "doc2.md")
        
        # Documents should have different IDs
        assert chunks1[0].metadata["document_id"] != chunks2[0].metadata["document_id"]
        
        # Each should maintain its own filename
        assert chunks1[0].metadata["filename"] == "doc1.md"
        assert chunks2[0].metadata["filename"] == "doc2.md"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])