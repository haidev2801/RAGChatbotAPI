# Quick Start Guide

Get your RAG Chatbot API up and running in 5 minutes!

## Prerequisites

- Python 3.8 or higher
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))

## Installation Steps

### 1. Set Up Python Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 2. Upgrade pip and Install Dependencies

```bash
# Upgrade pip to the latest version
python -m pip install --upgrade pip

# Install project dependencies
pip install -r requirements.txt
```

This will install all required packages including:

- FastAPI for the API server
- LangChain for RAG functionality
- ChromaDB for vector storage
- OpenAI for language models
- And more...

### 3. Configure Environment

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key
# You can use any text editor
notepad .env  # Windows
nano .env     # Linux/Mac
```

**Required setting:**

```env
OPENAI_API_KEY=sk-your-actual-openai-api-key-here
```

### 4. Start the Server

```bash
python run.py
```

You should see output like:

```
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║           RAG Chatbot API - Starting Server              ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝

Server Configuration:
- Host: 0.0.0.0
- Port: 8000
- Debug Mode: False
- Log Level: INFO

API Documentation will be available at:
- Swagger UI: http://0.0.0.0:8000/api/docs
- ReDoc: http://0.0.0.0:8000/api/redoc
```

### 5. Access the API

Open your browser and go to:

- **Interactive API Docs**: http://localhost:8000/api/docs
- **Alternative Docs**: http://localhost:8000/api/redoc

## First Steps

### Upload a Document

The project comes with sample documents. They'll be automatically loaded on startup from `data/documents/`.

You can also upload via API:

```bash
curl -X POST "http://localhost:8000/api/documents/upload-file" \
  -F "file=@your-document.md"
```

### Ask a Question

```bash
curl -X POST "http://localhost:8000/api/chat/" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is RAG?",
    "session_id": "my-session"
  }'
```

### Using the Interactive Docs

1. Go to http://localhost:8000/api/docs
2. Click on any endpoint (e.g., `POST /api/chat/`)
3. Click "Try it out"
4. Fill in the request body
5. Click "Execute"
6. See the response!

## Testing the Setup

Run the test suite to verify everything works:

```bash
pytest tests/ -v
```

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Explore the API endpoints in the interactive docs
- Add your own documents to `data/documents/`
- Customize settings in `.env`

## Common Issues

### "ModuleNotFoundError"

Make sure your virtual environment is activated:

```bash
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### "OpenAI API Error"

Check that your API key in `.env` is correct and has credits.

### Port Already in Use

Change the port in `.env`:

```env
PORT=8080
```

## Support

- Check the [README.md](README.md) for detailed documentation
- Review the [plan.md](plan.md) for architecture details
- Open an issue on GitHub for bugs

---

**Happy Coding! 🚀**
