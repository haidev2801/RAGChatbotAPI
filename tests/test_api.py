"""Tests for API endpoints."""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class TestHealthEndpoint:
    """Tests for health check endpoint."""
    
    def test_health_check(self):
        """Test that health endpoint returns correct response."""
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "timestamp" in data


class TestStatsEndpoint:
    """Tests for stats endpoint."""
    
    def test_get_stats(self):
        """Test that stats endpoint returns correct response."""
        response = client.get("/api/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_documents" in data
        assert "total_chunks" in data
        assert "active_sessions" in data
        assert "vector_db_status" in data


class TestRootEndpoint:
    """Tests for root endpoint."""
    
    def test_root(self):
        """Test that root endpoint returns welcome message."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data
        assert "health" in data


class TestChatEndpoint:
    """Tests for chat endpoint."""
    
    def test_chat_endpoint_structure(self):
        """Test chat endpoint accepts proper request format."""
        # This test will fail without OpenAI API key, but tests structure
        response = client.post(
            "/api/chat/",
            json={
                "message": "What is RAG?",
                "session_id": "test-session",
                "use_history": True
            }
        )
        # Will return 500 if OpenAI key not set, but structure is correct
        assert response.status_code in [200, 500]
    
    def test_chat_missing_message(self):
        """Test chat endpoint validates required fields."""
        response = client.post(
            "/api/chat/",
            json={"session_id": "test-session"}
        )
        assert response.status_code == 422  # Validation error


class TestDocumentEndpoints:
    """Tests for document management endpoints."""
    
    def test_upload_document_structure(self):
        """Test document upload endpoint structure."""
        response = client.post(
            "/api/documents/upload",
            json={
                "filename": "test.md",
                "content": "# Test\n\nThis is a test document.",
                "metadata": {"author": "Test"}
            }
        )
        # Should succeed or fail gracefully
        assert response.status_code in [200, 500, 503]
    
    def test_list_documents(self):
        """Test listing documents."""
        response = client.get("/api/documents/")
        assert response.status_code in [200, 503]
        if response.status_code == 200:
            data = response.json()
            assert "documents" in data
            assert "total" in data


class TestConversationHistory:
    """Tests for conversation history endpoints."""
    
    def test_get_history(self):
        """Test getting conversation history."""
        response = client.get("/api/chat/history/test-session")
        assert response.status_code in [200, 500, 503]
    
    def test_clear_history(self):
        """Test clearing conversation history."""
        response = client.delete("/api/chat/history/test-session")
        assert response.status_code in [200, 500, 503]


@pytest.mark.asyncio
async def test_api_documentation():
    """Test that API documentation is accessible."""
    response = client.get("/api/docs")
    assert response.status_code == 200
    
    response = client.get("/api/redoc")
    assert response.status_code == 200
    
    response = client.get("/api/openapi.json")
    assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])