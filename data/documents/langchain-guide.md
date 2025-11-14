# LangChain Developer Guide

## Introduction to LangChain

LangChain is a powerful framework for developing applications powered by language models. It provides tools and abstractions to build sophisticated AI applications with ease.

## Core Concepts

### 1. Chains

Chains are sequences of calls to components like LLMs, prompts, and other chains. They allow you to create complex workflows.

```python
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.llms import OpenAI

prompt = PromptTemplate(
    input_variables=["product"],
    template="What is a good name for a company that makes {product}?",
)

chain = LLMChain(llm=OpenAI(), prompt=prompt)
result = chain.run("eco-friendly water bottles")
```

### 2. Prompts

Prompts are templates for generating inputs to language models. LangChain supports:

- Simple string templates
- Chat prompt templates
- Few-shot learning templates

### 3. Memory

Memory allows chains to maintain context across multiple interactions:

- **ConversationBufferMemory**: Stores all messages
- **ConversationSummaryMemory**: Stores a summary of the conversation
- **ConversationBufferWindowMemory**: Keeps a sliding window of recent messages

### 4. Agents

Agents use LLMs to determine which actions to take and in what order. They can:

- Use tools and APIs
- Make decisions based on observations
- Execute multi-step reasoning

## Document Processing

### Loading Documents

LangChain supports various document loaders:

```python
from langchain.document_loaders import (
    TextLoader,
    PDFLoader,
    UnstructuredMarkdownLoader
)

# Load markdown
loader = UnstructuredMarkdownLoader("document.md")
documents = loader.load()
```

### Text Splitting

Split documents into manageable chunks:

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
)

chunks = text_splitter.split_documents(documents)
```

## Vector Stores

### Creating a Vector Store

```python
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma

embeddings = OpenAIEmbeddings()

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)
```

### Similarity Search

```python
# Search for similar documents
results = vectorstore.similarity_search(
    "What is RAG?",
    k=4
)

# Search with scores
results = vectorstore.similarity_search_with_score(
    "What is RAG?",
    k=4
)
```

## Building RAG Applications

### Basic RAG Chain

```python
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI

# Create retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# Create QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=OpenAI(),
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# Query
result = qa_chain({"query": "What is LangChain?"})
print(result["result"])
```

### Conversational RAG

```python
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

conversational_chain = ConversationalRetrievalChain.from_llm(
    llm=OpenAI(),
    retriever=retriever,
    memory=memory
)

# Have a conversation
result1 = conversational_chain({"question": "What is RAG?"})
result2 = conversational_chain({"question": "How does it work?"})
```

## Advanced Features

### Custom Prompts

```python
from langchain.prompts import PromptTemplate

template = """Use the following context to answer the question.
If you don't know the answer, say so.

Context: {context}

Question: {question}

Answer:"""

prompt = PromptTemplate(
    template=template,
    input_variables=["context", "question"]
)
```

### Custom Retrievers

You can create custom retrievers for specialized use cases:

```python
from langchain.schema import BaseRetriever, Document

class CustomRetriever(BaseRetriever):
    def get_relevant_documents(self, query: str) -> List[Document]:
        # Custom retrieval logic
        pass
```

### Callbacks

Monitor and log chain execution:

```python
from langchain.callbacks import StdOutCallbackHandler

handler = StdOutCallbackHandler()

chain.run("query", callbacks=[handler])
```

## Best Practices

### 1. Prompt Engineering

- Be specific and clear in your prompts
- Include examples for few-shot learning
- Use system messages for context

### 2. Error Handling

```python
from langchain.callbacks import get_openai_callback

try:
    with get_openai_callback() as cb:
        result = chain.run("query")
        print(f"Tokens used: {cb.total_tokens}")
except Exception as e:
    print(f"Error: {e}")
```

### 3. Cost Optimization

- Cache embeddings when possible
- Use smaller models for simple tasks
- Implement rate limiting

### 4. Performance

- Batch process documents when possible
- Use async operations for I/O
- Implement caching strategies

## Common Patterns

### Multi-Query Retrieval

Generate multiple queries from a single user question to improve retrieval:

```python
from langchain.retrievers.multi_query import MultiQueryRetriever

retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=OpenAI()
)
```

### Self-Querying Retrieval

Allow the LLM to construct metadata filters:

```python
from langchain.retrievers.self_query.base import SelfQueryRetriever

retriever = SelfQueryRetriever.from_llm(
    llm=OpenAI(),
    vectorstore=vectorstore,
    document_contents="Technical documents",
    metadata_field_info=metadata_info
)
```

## Integration with FastAPI

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Query(BaseModel):
    question: str

@app.post("/query")
async def query_endpoint(query: Query):
    result = qa_chain({"query": query.question})
    return {"answer": result["result"]}
```

## Testing

```python
import pytest
from langchain.chains import LLMChain

def test_chain():
    chain = LLMChain(llm=MockLLM(), prompt=prompt)
    result = chain.run("test input")
    assert result is not None
```

## Resources

- **Official Documentation**: https://python.langchain.com/
- **GitHub Repository**: https://github.com/langchain-ai/langchain
- **Community Discord**: Active community for support
- **Example Notebooks**: Extensive collection of tutorials

## Conclusion

LangChain provides a comprehensive toolkit for building LLM-powered applications. By understanding its core concepts and following best practices, you can create sophisticated AI systems efficiently.
