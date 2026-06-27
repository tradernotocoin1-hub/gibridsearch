"""Cross-Encoder Reranker for improving retrieval quality"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Dict, Any, Tuple
import torch


class Reranker:
    """
    Cross-encoder reranker for re-ranking retrieved documents.
    
    Uses a cross-encoder model to score (query, document) pairs,
    providing more accurate relevance scores than bi-encoders.
    Recommended model: BAAI/bge-reranker-v2-m3
    """
    
    MODEL_NAME = "BAAI/bge-reranker-v2-m3"
    
    def __init__(self):
        print(f"Loading reranker model: {self.MODEL_NAME}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        self.model.eval()
        
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        
        print("Reranker model loaded successfully")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Re-rank documents based on query relevance.
        
        Args:
            query: Search query
            documents: List of retrieved documents
            top_k: Number of top documents to return
        
        Returns:
            Re-ranked list of (document, relevance_score) tuples
        """
        if not documents:
            return []
        
        # Prepare input pairs
        pairs = [(query, doc.get("text", "")) for doc in documents]
        
        # Batch processing for efficiency
        batch_size = 32
        all_scores = []
        
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                batch_pairs = pairs[i:i + batch_size]
                
                inputs = self.tokenizer(
                    batch_pairs,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                
                if torch.cuda.is_available():
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                
                outputs = self.model(**inputs)
                scores = outputs.logits.squeeze().cpu().float().numpy()
                
                if len(batch_pairs) == 1:
                    scores = [scores]
                
                all_scores.extend(scores)
        
        # Convert to list of (doc, score) and sort
        scored_docs = list(zip(documents, all_scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        return scored_docs[:top_k]
