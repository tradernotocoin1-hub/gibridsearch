"""Document Parser for PDF, DOCX, and Markdown files"""

import fitz  # PyMuPDF
from typing import List, Dict, Any
from pathlib import Path


class DocumentParser:
    """Parse documents and extract text with metadata"""
    
    def __init__(self):
        pass
    
    def parse_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Parse PDF file and extract text with page numbers
        
        Returns list of dicts with:
        - text: extracted text
        - page_number: page number
        - source_file: original filename
        """
        pages = []
        doc = fitz.open(file_path)
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            if text.strip():  # Only add non-empty pages
                pages.append({
                    "text": text,
                    "page_number": page_num + 1,
                    "source_file": Path(file_path).name,
                    "file_path": str(Path(file_path).absolute()),
                })
        
        doc.close()
        return pages
    
    def parse_markdown(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse Markdown file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        return [{
            "text": text,
            "page_number": 1,
            "source_file": Path(file_path).name,
            "file_path": str(Path(file_path).absolute()),
        }]
    
    def parse_docx(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse DOCX file (basic implementation)"""
        try:
            from docx import Document
            doc = Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs])
            
            return [{
                "text": text,
                "page_number": 1,
                "source_file": Path(file_path).name,
                "file_path": str(Path(file_path).absolute()),
            }]
        except ImportError:
            raise ImportError("python-docx not installed. Run: pip install python-docx")
    
    def parse(self, file_path: str) -> List[Dict[str, Any]]:
        """Auto-detect file type and parse"""
        ext = Path(file_path).suffix.lower()
        
        if ext == '.pdf':
            return self.parse_pdf(file_path)
        elif ext in ['.md', '.markdown']:
            return self.parse_markdown(file_path)
        elif ext in ['.docx', '.doc']:
            return self.parse_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")
