# Kế hoạch triển khai dự án Chatbot RAG với LangChain/LangGraph và FastAPI

## Tổng quan dự án

Xây dựng một chatbot RAG (Retrieval-Augmented Generation) có khả năng:

- Đọc và xử lý tài liệu markdown
- Trả lời câu hỏi dựa trên nội dung tài liệu
- Cung cấp API qua FastAPI để tương tác
- Lưu trữ lịch sử hội thoại

## Kiến trúc hệ thống

```mermaid
graph TB
    A[Client] --> B[FastAPI Server]
    B --> C[RAG Chain]
    C --> D[Retriever]
    C --> E[LLM]
    D --> F[Vector Database]
    F --> G[Embeddings]
    G --> H[Markdown Documents]
    C --> I[Conversation Memory]
```

## Cấu trúc thư mục dự án

```
langchain-rag-chatbot/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application
│   ├── api/
│   │   ├── __init__.py
│   │   └── chat.py            # Chat endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py          # Configuration settings
│   │   └── security.py        # API security (nếu cần)
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py         # Pydantic models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── document_processor.py  # Xử lý markdown
│   │   ├── vector_store.py        # Vector database operations
│   │   └── rag_chain.py           # RAG chain logic
│   └── utils/
│       ├── __init__.py
│       └── logger.py           # Logging utilities
├── data/
│   └── documents/             # Markdown files
├── tests/
│   ├── __init__.py
│   ├── test_api.py
│   └── test_services.py
├── requirements.txt
├── .env.example
├── README.md
└── run.py                     # Script to start the application
```

## Kế hoạch triển khai chi tiết

### 1. Thiết lập cấu trúc dự án và môi trường Python

- Tạo cấu trúc thư mục như trên
- Khởi tạo môi trường ảo (venv)
- Tạo file requirements.txt với các thư viện cần thiết

### 2. Cài đặt các thư viện cần thiết

Các thư viện chính:

- `langchain`: Framework chính
- `langgraph`: Xây dựng chains phức tạp
- `fastapi`: API framework
- `uvicorn`: ASGI server
- `pydantic`: Data validation
- `chromadb` hoặc `faiss-cpu`: Vector database
- `openai` hoặc `huggingface-hub`: LLM provider
- `python-markdown`: Xử lý markdown
- `sentence-transformers`: Embeddings

### 3. Tạo module xử lý tài liệu markdown

- Đọc và parse markdown files
- Chia tài liệu thành các chunks có kích thước phù hợp
- Extract metadata (tiêu đề, sections, etc.)

### 4. Thiết lập vector database

- Khởi tạo vector database (ChromaDB được khuyến nghị cho dự án nhỏ)
- Tạo embeddings cho document chunks
- Lưu trữ và indexing vectors

### 5. Xây dựng RAG chain với LangChain/LangGraph

- Tạo retriever để tìm kiếm relevant documents
- Xây dựng prompt template cho RAG
- Kết hợp retriever và LLM trong một chain
- Thêm conversation memory

### 6. Tạo API endpoints với FastAPI

- Endpoint để upload và process markdown files
- Endpoint để chat với bot
- Endpoint để xóa/cập nhật documents
- Health check endpoint

### 7. Triển khai tính năng chatbot với memory

- Sử dụng ConversationBufferMemory hoặc ConversationSummaryMemory
- Lưu trữ context của cuộc hội thoại
- Xử lý multi-turn conversations

### 8. Thêm logging và error handling

- Structured logging với Python logging module
- Error handling cho API endpoints
- Monitoring và performance tracking

### 9. Viết tài liệu API và hướng dẫn sử dụng

- Auto-generated OpenAPI docs với FastAPI
- README.md với hướng dẫn cài đặt và sử dụng
- Postman collection examples

### 10. Tạo script chạy và kiểm thử dự án

- Script để khởi động server
- Unit tests cho các service
- Integration tests cho API endpoints
- Sample markdown files để demo

## API Endpoints dự kiến

### Document Management

- `POST /api/documents/upload` - Upload markdown file
- `GET /api/documents/` - List all documents
- `DELETE /api/documents/{doc_id}` - Delete document

### Chat

- `POST /api/chat/` - Send message to chatbot
- `GET /api/chat/history/{session_id}` - Get conversation history
- `DELETE /api/chat/history/{session_id}` - Clear conversation history

### System

- `GET /api/health` - Health check
- `GET /api/stats` - System statistics

## Các quyết định kỹ thuật

### Vector Database

- **ChromaDB**: Dễ sử dụng, phù hợp cho dự án nhỏ và vừa
- **FAISS**: Nhanh hơn nhưng cần quản lý state thủ công
- **Pinecone/Weaviate**: Cho production scale (có phí)

### LLM Provider

- **OpenAI**: ChatGPT models, chất lượng cao, có phí
- **HuggingFace**: Models mã nguồn mở, miễn phí (local)
- **Anthropic**: Claude models, chất lượng tốt

### Embeddings

- **OpenAI Embeddings**: Chất lượng cao, có phí
- **Sentence Transformers**: Miễn phí, local deployment

## Mở rộng tương lai

- Multi-user support với authentication
- Real-time chat với WebSocket
- Document versioning
- Advanced retrieval strategies (HyDE, Multi-query)
- Evaluation và metrics tracking
- Docker containerization
- CI/CD pipeline
