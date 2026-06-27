"""Text Chunking with Semantic Awareness and Overlap"""

from typing import List, Dict, Any
import re


class TextChunker:
    """
    Advanced text chunking with overlap to preserve context.
    
    Unlike naive chunking (fixed-size splits), this implementation:
    1. Respects sentence boundaries
    2. Uses overlap to prevent losing context at chunk boundaries
    3. Preserves metadata from original documents
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 75,  # 15% overlap by default
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences respecting common abbreviations"""
        # Simple sentence splitter - can be enhanced with nltk or spacy
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def chunk_text(
        self,
        text: str,
        metadata: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Split text into chunks with overlap.
        
        Args:
            text: Input text to chunk
            metadata: Metadata to attach to each chunk (source_file, page_number, etc.)
        
        Returns:
            List of chunks, each with text and metadata
        """
        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence) + 1  # +1 for space
            
            # If adding this sentence exceeds chunk_size, save current chunk
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunk_text = " ".join(current_chunk)
                chunks.append({
                    "text": chunk_text,
                    **metadata,
                })
                
                # Calculate overlap: keep last sentences that fit in overlap size
                overlap_text = []
                overlap_length = 0
                for sent in reversed(current_chunk):
                    if overlap_length + len(sent) <= self.chunk_overlap:
                        overlap_text.insert(0, sent)
                        overlap_length += len(sent) + 1
                    else:
                        break
                
                current_chunk = overlap_text
                current_length = overlap_length
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append({
                "text": chunk_text,
                **metadata,
            })
        
        # Add chunk index to metadata
        for i, chunk in enumerate(chunks):
            chunk["chunk_index"] = i
        
        return chunks
    
    def chunk_documents(
        self,
        documents: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Chunk multiple documents.
        
        Args:
            documents: List of documents with 'text' and metadata
        
        Returns:
            Flattened list of all chunks from all documents
        """
        all_chunks = []
        
        for doc in documents:
            text = doc.pop("text")
            metadata = doc.copy()
            
            doc_chunks = self.chunk_text(text, metadata)
            all_chunks.extend(doc_chunks)
        
        return all_chunks
