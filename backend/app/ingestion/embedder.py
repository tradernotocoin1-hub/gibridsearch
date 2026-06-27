"""Embedding Model for Multilingual Text Vectorization"""

from sentence_transformers import SentenceTransformer
from typing import List, Union
import numpy as np


class Embedder:
    """
    Multilingual embedding model for text vectorization.
    
    Uses intfloat/multilingual-e5-large which excels at both
    Russian and English text understanding.
    """
    
    MODEL_NAME = "intfloat/multilingual-e5-large"
    
    def __init__(self):
        print(f"Loading embedding model: {self.MODEL_NAME}")
        self.model = SentenceTransformer(self.MODEL_NAME)
        print("Embedding model loaded successfully")
    
    def embed_texts(
        self,
        texts: Union[str, List[str]],
        prefix: str = "passage:",
    ) -> np.ndarray:
        """
        Generate embeddings for texts.
        
        Args:
            texts: Single text or list of texts to embed
            prefix: Prefix for passage encoding (improves retrieval quality)
        
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Add prefix for better retrieval performance
        texts_with_prefix = [f"{prefix}{text}" for text in texts]
        
        embeddings = self.model.encode(
            texts_with_prefix,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 10,
        )
        
        return embeddings
    
    def embed_query(
        self,
        query: str,
        prefix: str = "query:",
    ) -> np.ndarray:
        """
        Generate embedding for a search query.
        
        Args:
            query: Search query text
            prefix: Prefix for query encoding
        
        Returns:
            Numpy array of embedding
        """
        query_with_prefix = f"{prefix}{query}"
        embedding = self.model.encode(
            query_with_prefix,
            convert_to_numpy=True,
        )
        return embedding
