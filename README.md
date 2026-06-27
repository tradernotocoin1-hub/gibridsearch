# RAG Document Q&A System

A production-ready Retrieval-Augmented Generation (RAG) system that allows you to ask questions about your documents and get accurate answers with citations.

## 🏗️ Architecture

The system consists of three main components:

1. **Backend (FastAPI)** - Handles document ingestion, vector search, and LLM integration
2. **Frontend (React + Vite)** - Modern UI for chatting with your documents
3. **Vector Database (Qdrant)** - High-performance vector storage with hybrid search support

### Key Features

- **Hybrid Search**: Combines dense vector search (semantic understanding) with BM25 (keyword matching) using Reciprocal Rank Fusion (RRF)
- **Cross-Encoder Reranking**: Improves retrieval quality by re-ranking results with a cross-encoder model
- **Multi-format Support**: PDF, DOCX, and Markdown document parsing
- **Smart Chunking**: Sentence-aware chunking with overlap to preserve context
- **Multilingual Embeddings**: Uses `intfloat/multilingual-e5-large` for excellent English and Russian support
- **Source Citations**: Every answer includes references to the original document and page number
- **Privacy-First**: Can run entirely locally with Ollama for LLM inference

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Node.js 18+ (for local frontend development)
- Python 3.11+ (for local backend development)

### Using Docker Compose (Recommended)

```bash
# Start all services
docker-compose up -d

# The application will be available at:
# - Frontend: http://localhost:3000
# - Backend API: http://localhost:8000
# - Qdrant Dashboard: http://localhost:6333/dashboard
```

### Manual Setup

#### Backend

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start Qdrant (in another terminal or use Docker)
docker run -d -p 6333:6333 -p 6334:6334 --name qdrant qdrant/qdrant

# Run the backend
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

#### Frontend

```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

## 📖 API Endpoints

### POST /api/ingest

Upload a document for indexing.

**Request:**
- `file`: PDF, DOCX, or Markdown file (multipart/form-data)

**Response:**
```json
{
  "chunks_processed": 15,
  "documents_processed": 3
}
```

### POST /api/query

Query the RAG system.

**Request:**
```json
{
  "query": "What is the warranty period for server X?",
  "top_k": 5,
  "use_hybrid": true,
  "use_reranker": false
}
```

**Response:**
```json
{
  "answer": "The warranty period for server X is 3 years...",
  "sources": [
    {
      "source_file": "server_specs.pdf",
      "page_number": 14,
      "text_preview": "Server X comes with a standard 3-year warranty..."
    }
  ],
  "context_used": ["..."]
}
```

### GET /api/health

Health check endpoint.

## 🔧 Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant database URL |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-large` | Embedding model name |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder reranker model |
| `LLM_ENDPOINT` | `http://localhost:11434` | Ollama API endpoint |

## 🎯 Advanced Features

### Hybrid Search

The system implements hybrid search combining:
- **Dense vectors** for semantic understanding
- **BM25** for exact keyword matching
- **Reciprocal Rank Fusion (RRF)** for optimal result merging

This approach provides superior retrieval quality compared to pure vector search, especially for:
- Technical terms and product codes
- Names and dates
- Specific terminology

### Reranking

Optional cross-encoder reranking can improve answer quality by 20-30% by:
1. Retrieving top-20 candidates with hybrid search
2. Scoring each (query, document) pair with a cross-encoder
3. Selecting top-5 most relevant chunks for generation

### Evaluation with RAGAS

The system supports evaluation using the RAGAS framework:
- **Context Precision**: How well does retrieval find relevant information?
- **Context Recall**: What percentage of relevant info was retrieved?
- **Faithfulness**: Are answers grounded in the provided context?
- **Answer Relevance**: How relevant is the answer to the query?

## 📁 Project Structure

```
/workspace
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI application
│   │   ├── db/
│   │   │   ├── __init__.py
│   │   │   └── qdrant_client.py # Qdrant connection & setup
│   │   ├── ingestion/
│   │   │   ├── __init__.py
│   │   │   ├── parser.py        # Document parsing (PDF, DOCX, MD)
│   │   │   ├── chunker.py       # Text chunking with overlap
│   │   │   └── embedder.py      # Embedding generation
│   │   └── retrieval/
│   │       ├── __init__.py
│   │       ├── hybrid_search.py # Hybrid search + RRF
│   │       └── reranker.py      # Cross-encoder reranking
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Main React component
│   │   ├── main.jsx             # React entry point
│   │   └── index.css            # Tailwind CSS styles
│   ├── package.json
│   ├── vite.config.js
│   ├── tailwind.config.js
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```

## 🛠️ Tech Stack

**Backend:**
- FastAPI - Async Python web framework
- Qdrant - Vector database with hybrid search
- sentence-transformers - Local embedding generation
- PyMuPDF - PDF text extraction
- rank-bm25 - Keyword-based search
- transformers - Cross-encoder reranking

**Frontend:**
- React 18 - UI framework
- Vite - Build tool & dev server
- TailwindCSS - Utility-first CSS
- react-markdown - Markdown rendering
- Axios - HTTP client

**Infrastructure:**
- Docker & Docker Compose - Containerization
- Qdrant - Vector database

## 🎓 Research & Best Practices

This implementation follows state-of-the-art RAG practices:

1. **Smart Chunking**: Sentence-aware splitting with 15% overlap prevents context loss
2. **Metadata Preservation**: Page numbers and filenames enable source citations
3. **Hybrid Retrieval**: Combines semantic and lexical search for better coverage
4. **Reranking**: Cross-encoder refinement improves precision
5. **Hallucination Prevention**: Strict prompting instructs LLM to only use provided context
6. **Context Window Management**: Limits context to top 3-5 chunks to avoid "lost in the middle" problem

## 📊 Performance Optimization Tips

1. **Embedding Batch Size**: Adjust based on available GPU memory
2. **Chunk Size**: 500 tokens with 75 token overlap works well for most documents
3. **Top-k Values**: 
   - Initial retrieval: 20 candidates
   - After reranking: 3-5 for generation
4. **GPU Acceleration**: Enable CUDA for embedding and reranking models

## 🐛 Common Issues & Solutions

### Issue: Out of Memory
- Reduce batch size for embeddings
- Use smaller embedding model
- Enable CPU offloading

### Issue: Slow Retrieval
- Ensure Qdrant is running with proper resource allocation
- Consider using Qdrant's quantization for large datasets
- Pre-compute and cache embeddings

### Issue: Poor Answer Quality
- Enable reranker for better context selection
- Adjust chunk size and overlap
- Improve prompt engineering
- Add more relevant documents to the knowledge base

## 📝 License

MIT License - feel free to use this project for learning or production.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Support

For issues and questions, please open an issue on GitHub.