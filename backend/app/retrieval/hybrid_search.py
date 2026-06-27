"""Hybrid Search with BM25 and RRF (Reciprocal Rank Fusion)"""

from rank_bm25 import BM25Okapi
from typing import List, Dict, Any, Tuple
import numpy as np


class HybridSearch:
    """
    Hybrid search combining dense (vector) and sparse (BM25) retrieval.
    
    Uses Reciprocal Rank Fusion (RRF) to merge results from both methods,
    leveraging the strengths of each:
    - Dense vectors: semantic understanding, synonym matching
    - BM25: exact keyword matching, proper nouns, dates, codes
    """
    
    def __init__(self):
        self.bm25_index = None
        self.documents = []
    
    def build_bm25_index(self, documents: List[Dict[str, Any]]) -> None:
        """
        Build BM25 index from documents.
        
        Args:
            documents: List of document dicts with 'text' field
        """
        self.documents = documents
        texts = [doc.get("text", "") for doc in documents]
        
        # Tokenize: simple whitespace tokenization (can be enhanced)
        tokenized_docs = [text.lower().split() for text in texts]
        
        self.bm25_index = BM25Okapi(tokenized_docs)
        print(f"BM25 index built with {len(documents)} documents")
    
    def bm25_search(
        self,
        query: str,
        top_k: int = 20,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search using BM25 keyword matching.
        
        Args:
            query: Search query
            top_k: Number of results to return
        
        Returns:
            List of (document, score) tuples
        """
        if self.bm25_index is None:
            raise ValueError("BM25 index not built. Call build_bm25_index first.")
        
        query_tokens = query.lower().split()
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.documents[idx], float(scores[idx])))
        
        return results
    
    @staticmethod
    def reciprocal_rank_fusion(
        dense_results: List[Tuple[Dict[str, Any], float]],
        sparse_results: List[Tuple[Dict[str, Any], float]],
        k: int = 60,
        top_k: int = 10,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Merge results using Reciprocal Rank Fusion (RRF).
        
        RRF formula: score = sum(1 / (k + rank)) for each result
        
        Args:
            dense_results: Results from dense vector search
            sparse_results: Results from BM25 search
            k: Constant for RRF (typically 60)
            top_k: Final number of results to return
        
        Returns:
            Merged and re-ranked results
        """
        # Create document ID to score mapping
        rrf_scores = {}
        
        # Score from dense results
        for rank, (doc, _) in enumerate(dense_results, start=1):
            doc_id = id(doc)  # Use object id as unique identifier
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {"doc": doc, "score": 0.0}
            rrf_scores[doc_id]["score"] += 1.0 / (k + rank)
        
        # Score from sparse results
        for rank, (doc, _) in enumerate(sparse_results, start=1):
            doc_id = id(doc)
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {"doc": doc, "score": 0.0}
            rrf_scores[doc_id]["score"] += 1.0 / (k + rank)
        
        # Sort by RRF score
        sorted_results = sorted(
            rrf_scores.values(),
            key=lambda x: x["score"],
            reverse=True,
        )[:top_k]
        
        return [(item["doc"], item["score"]) for item in sorted_results]
