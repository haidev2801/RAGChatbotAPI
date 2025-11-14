# RAG Chatbot API

A production-ready RAG (Retrieval-Augmented Generation) chatbot built with LangChain, FastAPI, and ChromaDB. This chatbot can answer questions based on your markdown documents using advanced AI capabilities.

## 🌟 Features

- **Document Processing**: Automatically process and chunk markdown documents
- **Vector Search**: Efficient similarity search using ChromaDB and HuggingFace embeddings
- **Conversational AI**: Context-aware responses using OpenAI's GPT models
- **Conversation Memory**: Maintains conversation history for better context
- **RESTful API**: Clean, well-documented API endpoints
- **Auto-generated Documentation**: Interactive API docs with Swagger UI
- **Scalable Architecture**: Modular design for easy extension

## 📋 Prerequisites

- Python 3.8 or higher
- OpenAI API key (get one at https://platform.openai.com/api-keys)
- 2GB+ RAM (for embeddings model)

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Navigate to project directory
cd langchain

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Upgrade pip to the latest version
python -m pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-your-actual-api-key-here
```

### 3. Run the Server

```bash
# Start the server
python run.py
```

The server will start on `http://localhost:8000`

### 4. Access API Documentation

Open your browser and navigate to:

- **Swagger UI**: http://localhost:8000/api/docs
- **ReDoc**: http://localhost:8000/api/redoc

## 📚 API Endpoints

### Chat Endpoints

#### POST `/api/chat/`

Send a message to the chatbot and get a response.

**Request:**

```json
{
  "message": "What is RAG?",
  "session_id": "user-123",
  "use_history": true
}
```

**Response:**

```json
{
  "response": "RAG stands for Retrieval-Augmented Generation...",
  "session_id": "user-123",
  "sources": [
    {
      "content": "RAG is a technique...",
      "metadata": { "source": "doc1.md" }
    }
  ]
}
```

#### GET `/api/chat/history/{session_id}`

Get conversation history for a specific session.

#### DELETE `/api/chat/history/{session_id}`

Clear conversation history for a session.

### Document Management Endpoints

#### POST `/api/documents/upload`

Upload document content directly.

**Request:**

```json
{
  "filename": "guide.md",
  "content": "# Guide\n\nThis is a guide...",
  "metadata": {
    "author": "John Doe",
    "category": "tutorial"
  }
}
```

#### POST `/api/documents/upload-file`

Upload a markdown file.

```bash
curl -X POST "http://localhost:8000/api/documents/upload-file" \
  -F "file=@your-document.md"
```

#### GET `/api/documents/`

List all uploaded documents.

#### DELETE `/api/documents/{document_id}`

Delete a specific document.

### System Endpoints

#### GET `/api/health`

Health check endpoint.

#### GET `/api/stats`

Get system statistics.

## 📁 Project Structure

```
langchain/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application
│   ├── api/
│   │   ├── __init__.py
│   │   └── chat.py            # Chat endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py          # Configuration settings
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py         # Pydantic models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── document_processor.py  # Document processing
│   │   ├── vector_store.py        # Vector database operations
│   │   └── rag_chain.py           # RAG chain logic
│   └── utils/
│       ├── __init__.py
│       └── logger.py           # Logging utilities
├── data/
│   ├── documents/             # Place your markdown files here
│   └── chroma/                # Vector database storage
├── tests/
│   ├── __init__.py
│   ├── test_api.py
│   └── test_services.py
├── logs/                      # Application logs
├── requirements.txt
├── .env.example
├── .env                       # Your configuration (create this)
├── README.md
└── run.py                     # Server startup script
```

## 💡 Usage Examples

### Using Python Requests

```python
import requests

# Upload a document
with open("my-document.md", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/documents/upload-file",
        files={"file": f}
    )
    print(response.json())

# Chat with the bot
response = requests.post(
    "http://localhost:8000/api/chat/",
    json={
        "message": "What does the document say about RAG?",
        "session_id": "user-123"
    }
)
print(response.json()["response"])
```

### Using cURL

```bash
# Upload a document
curl -X POST "http://localhost:8000/api/documents/upload-file" \
  -F "file=@document.md"

# Send a chat message
curl -X POST "http://localhost:8000/api/chat/" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is RAG?",
    "session_id": "user-123"
  }'

# Get conversation history
curl "http://localhost:8000/api/chat/history/user-123"
```

## ⚙️ Configuration

All configuration is done through environment variables. See `.env.example` for available options:

### Key Configuration Options

- `OPENAI_API_KEY`: Your OpenAI API key (required)
- `OPENAI_MODEL`: Model to use (default: gpt-3.5-turbo)
- `CHUNK_SIZE`: Size of document chunks (default: 1000)
- `RETRIEVER_K`: Number of documents to retrieve (default: 4)
- `EMBEDDINGS_MODEL`: HuggingFace embeddings model
- `LOG_LEVEL`: Logging level (DEBUG, INFO, WARNING, ERROR)

## 📝 Adding Documents

### Method 1: Place files in the documents directory

```bash
# Place your markdown files in data/documents/
cp my-document.md data/documents/

# Restart the server to load them
python run.py
```

### Method 2: Use the API

```bash
curl -X POST "http://localhost:8000/api/documents/upload-file" \
  -F "file=@my-document.md"
```

## 🧪 Testing

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=app tests/

# Run specific test file
pytest tests/test_api.py
```

## 🔧 Development

### Running in Development Mode

```bash
# Set DEBUG=True in .env
DEBUG=True

# Run with auto-reload
python run.py
```

### Code Quality

```bash
# Format code
black app/

# Lint code
flake8 app/

# Type checking
mypy app/
```

## 📊 Performance Considerations

- **Embeddings**: First run will download the embeddings model (~90MB)
- **Memory**: Requires ~2GB RAM for embeddings model
- **Vector Store**: ChromaDB persists to disk automatically
- **Scaling**: For production, consider using Pinecone or Weaviate

## 🐛 Troubleshooting

### Common Issues

**Issue: ModuleNotFoundError**

```bash
# Make sure you're in the virtual environment
# On Windows:
venv\Scripts\activate
# Install dependencies
pip install -r requirements.txt
```

**Issue: OpenAI API Error**

- Check that your API key is correctly set in `.env`
- Verify you have credits in your OpenAI account

**Issue: ChromaDB errors**

- Delete the `data/chroma` directory and restart
- The vector store will be recreated

## 📖 Documentation

- [LangChain Documentation](https://python.langchain.com/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [ChromaDB Documentation](https://docs.trychroma.com/)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Built with [LangChain](https://langchain.com/)
- Powered by [OpenAI](https://openai.com/)
- Vector storage by [ChromaDB](https://www.trychroma.com/)
- API framework by [FastAPI](https://fastapi.tiangolo.com/)

## 📧 Support

For issues and questions, please open an issue on the repository.

---

**Happy Chatting! 🚀**
#   R A G C h a t b o t A P I  
 