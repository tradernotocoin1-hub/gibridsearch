"""FastAPI Application for RAG System"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any, AsyncGenerator
import asyncio
import json
import os
import tempfile
from pathlib import Path
import httpx

from app.db.qdrant_client import get_qdrant_client, init_collection, COLLECTION_NAME, SPARSE_VECTOR_NAME
from app.ingestion import DocumentParser, TextChunker, Embedder
from app.retrieval import HybridSearch, Reranker
from qdrant_client.http.models import PointStruct, SparseVector

# Initialize FastAPI app
app = FastAPI(
    title="RAG API",
    description="Retrieval-Augmented Generation API with Hybrid Search",
    version="1.0.0",
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances (in production, use dependency injection)
embedder = None
reranker = None
bm25_documents = []

# Ollama configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3")


@app.on_event("startup")
async def startup_event():
    """Initialize models and database on startup"""
    global embedder, reranker
    
    print("Initializing Qdrant collection...")
    client = get_qdrant_client()
    init_collection(client)
    
    print("Loading embedding model...")
    embedder = Embedder()
    
    # Optionally load reranker (comment out if not needed to save memory)
    # print("Loading reranker model...")
    # reranker = Reranker()
    
    print("Startup complete!")


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_hybrid: bool = True
    use_reranker: bool = False


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    context_used: List[str]


class IngestionResponse(BaseModel):
    chunks_processed: int
    documents_processed: int


@app.post("/ingest", response_model=IngestionResponse)
async def ingest_document(file: UploadFile = File(...)):
    """
    Ingest a document (PDF, DOCX, Markdown) into the vector database.
    
    Pipeline:
    1. Parse document and extract text with metadata
    2. Chunk text with overlap
    3. Generate embeddings
    4. Store in Qdrant with dense + sparse vectors
    """
    global bm25_documents
    
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        # Step 1: Parse document
        parser = DocumentParser()
        documents = parser.parse(tmp_path)
        
        if not documents:
            raise HTTPException(status_code=400, detail="No text extracted from document")
        
        # Step 2: Chunk documents
        chunker = TextChunker(chunk_size=500, chunk_overlap=75)
        chunks = chunker.chunk_documents(documents)
        
        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks created")
        
        # Step 3: Generate embeddings
        texts = [chunk["text"] for chunk in chunks]
        embeddings = embedder.embed_texts(texts)
        
        # Step 4: Store in Qdrant
        client = get_qdrant_client()
        
        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            # Create sparse vector for BM25 (simple bag-of-words)
            tokens = chunk["text"].lower().split()
            token_counts = {}
            for token in tokens:
                token_counts[token] = token_counts.get(token, 0) + 1
            
            sparse_vector = SparseVector(
                indices=list(range(len(token_counts))),  # Simplified - in production use proper token indexing
                values=list(token_counts.values()),
            )
            
            point = PointStruct(
                id=i,
                vector={
                    "dense": embedding.tolist(),
                    SPARSE_VECTOR_NAME: sparse_vector,
                },
                payload=chunk,
            )
            points.append(point)
        
        # Upsert points
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        
        # Update BM25 index
        bm25_documents.extend(chunks)
        
        return IngestionResponse(
            chunks_processed=len(chunks),
            documents_processed=len(documents),
        )
    
    finally:
        # Clean up temp file
        os.unlink(tmp_path)


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_hybrid: bool = True
    use_reranker: bool = False


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    context_used: List[str]


class IngestionResponse(BaseModel):
    chunks_processed: int
    documents_processed: int


class StreamQueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_hybrid: bool = True
    use_reranker: bool = False


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Query the RAG system with hybrid search and optional reranking.
    
    Returns answer with sources and citations.
    """
    client = get_qdrant_client()
    
    # Generate query embedding
    query_embedding = embedder.embed_query(request.query)
    
    # Dense vector search
    dense_results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=("dense", query_embedding.tolist()),
        limit=20 if request.use_reranker else request.top_k,
    )
    
    # Convert to document format
    dense_docs = [
        {**hit.payload, "score": hit.score}
        for hit in dense_results
    ]
    
    # For hybrid search, also do BM25 (simplified - in production use Qdrant's sparse vectors)
    if request.use_hybrid and bm25_documents:
        hybrid_search = HybridSearch()
        hybrid_search.build_bm25_index(bm25_documents)
        bm25_results = hybrid_search.bm25_search(request.query, top_k=20)
        
        # Merge with RRF
        dense_with_scores = [(doc, doc.get("score", 0)) for doc in dense_docs]
        merged_results = HybridSearch.reciprocal_rank_fusion(
            dense_with_scores,
            bm25_results,
            top_k=20 if request.use_reranker else request.top_k,
        )
        retrieved_docs = [doc for doc, _ in merged_results]
    else:
        retrieved_docs = dense_docs
    
    # Apply reranker if requested
    if request.use_reranker and reranker:
        reranked = reranker.rerank(request.query, retrieved_docs, top_k=request.top_k)
        retrieved_docs = [doc for doc, _ in reranked]
    
    # Build context from top results
    context_chunks = [doc["text"] for doc in retrieved_docs[:request.top_k]]
    sources = [
        {
            "source_file": doc.get("source_file", "Unknown"),
            "page_number": doc.get("page_number", "N/A"),
            "text_preview": doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"],
        }
        for doc in retrieved_docs[:request.top_k]
    ]
    
    # Build prompt for LLM
    context = "\n\n".join([f"[{i+1}] {chunk}" for i, chunk in enumerate(context_chunks)])
    
    system_prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided context.
If the answer cannot be found in the context, respond with: "В предоставленных документах информация отсутствует"

Context:
{context}

Question: {request.query}

Answer:"""
    
    # For now, return a placeholder (integrate with Ollama/LLM in next iteration)
    answer = f"[LLM Integration Pending] Found {len(sources)} relevant sources. Context prepared for LLM generation."
    
    return QueryResponse(
        answer=answer,
        sources=sources,
        context_used=context_chunks,
    )


async def generate_llm_response(prompt: str) -> AsyncGenerator[str, None]:
    """
    Stream response from Ollama LLM.
    
    Args:
        prompt: The system prompt with context and question
        
    Yields:
        Generated text tokens as they arrive
    """
    async with httpx.AsyncClient() as client:
        try:
            async with client.stream(
                "POST",
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": LLM_MODEL,
                    "prompt": prompt,
                    "stream": True,
                },
                timeout=120.0,
            ) as response:
                async for line in response.aiter_lines():
                    if line:
                        try:
                            data = json.loads(line)
                            if "response" in data:
                                yield data["response"]
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            yield f"\n\n[Error contacting LLM: {str(e)}]"


@app.post("/query/stream")
async def query_stream(request: StreamQueryRequest) -> StreamingResponse:
    """
    Query the RAG system with streaming LLM response.
    
    Returns a Server-Sent Events stream of the generated answer.
    """
    client = get_qdrant_client()
    
    # Generate query embedding
    query_embedding = embedder.embed_query(request.query)
    
    # Dense vector search
    dense_results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=("dense", query_embedding.tolist()),
        limit=20 if request.use_reranker else request.top_k,
    )
    
    # Convert to document format
    dense_docs = [
        {**hit.payload, "score": hit.score}
        for hit in dense_results
    ]
    
    # For hybrid search, also do BM25
    if request.use_hybrid and bm25_documents:
        hybrid_search = HybridSearch()
        hybrid_search.build_bm25_index(bm25_documents)
        bm25_results = hybrid_search.bm25_search(request.query, top_k=20)
        
        # Merge with RRF
        dense_with_scores = [(doc, doc.get("score", 0)) for doc in dense_docs]
        merged_results = HybridSearch.reciprocal_rank_fusion(
            dense_with_scores,
            bm25_results,
            top_k=20 if request.use_reranker else request.top_k,
        )
        retrieved_docs = [doc for doc, _ in merged_results]
    else:
        retrieved_docs = dense_docs
    
    # Apply reranker if requested
    if request.use_reranker and reranker:
        reranked = reranker.rerank(request.query, retrieved_docs, top_k=request.top_k)
        retrieved_docs = [doc for doc, _ in reranked]
    
    # Build context from top results
    context_chunks = [doc["text"] for doc in retrieved_docs[:request.top_k]]
    sources = [
        {
            "source_file": doc.get("source_file", "Unknown"),
            "page_number": doc.get("page_number", "N/A"),
            "text_preview": doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"],
        }
        for doc in retrieved_docs[:request.top_k]
    ]
    
    # Build prompt for LLM
    context = "\n\n".join([f"[{i+1}] {chunk}" for i, chunk in enumerate(context_chunks)])
    
    system_prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided context.
If the answer cannot be found in the context, respond with: "В предоставленных документах информация отсутствует"

Context:
{context}

Question: {request.query}

Answer:"""
    
    async def stream_generator() -> AsyncGenerator[str, None]:
        # First send sources metadata
        yield f"data: {{\"type\": \"sources\", \"data\": {json.dumps(sources)}}}\n\n"
        
        # Then stream the LLM response
        async for token in generate_llm_response(system_prompt):
            yield f"data: {{\"type\": \"token\", \"data\": {json.dumps(token)}}}\n\n"
        
        # Send completion signal
        yield 'data: {"type": "done"}\n\n'
    
    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "rag-api"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
