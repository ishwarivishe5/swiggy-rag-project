"""
Swiggy Annual Report RAG Engine
Handles document processing, embedding, vector storage, and retrieval.
Uses HuggingFace Inference API for generation.
"""

import os
import re
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

import numpy as np
from dotenv import load_dotenv
load_dotenv(dotenv_path=r'D:\Swiggy_rag_project\.env')


print("HF_TOKEN loaded:", os.environ.get("HF_TOKEN", "NOT FOUND"))  # debug
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Represents a processed chunk of the document."""
    chunk_id: str
    text: str
    page_number: int
    section: str
    char_start: int
    char_end: int
    metadata: Dict = field(default_factory=dict)


@dataclass
class RetrievedContext:
    """Represents retrieved context for a query."""
    chunk: DocumentChunk
    similarity_score: float
    rank: int


@dataclass
class RAGResponse:
    """Final RAG response with answer and context."""
    query: str
    answer: str
    retrieved_contexts: List[RetrievedContext]
    confidence: str
    source_pages: List[int]


class DocumentProcessor:
    """Handles PDF loading, cleaning, and chunking."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load_pdf(self, pdf_path: str) -> List[Dict]:
        """Load PDF and extract text with page information."""
        try:
            import pdfplumber
            pages = []
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text() or ""
                    pages.append({
                        "page_number": i + 1,
                        "text": text,
                        "width": page.width,
                        "height": page.height
                    })
            logger.info(f"Loaded {len(pages)} pages from PDF")
            return pages
        except ImportError:
            logger.error("pdfplumber not installed. Run: pip install pdfplumber")
            raise

    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text)
        text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'[_\-]{3,}', '', text)
        text = re.sub(r'\s+([.,;:])', r'\1', text)
        return text.strip()

    def detect_section(self, text: str, page_number: int) -> str:
        """Detect document section from text content."""
        text_lower = text.lower()
        section_patterns = {
            "Financial Highlights": ["financial highlight", "key metrics", "financial summary"],
            "Revenue & Growth": ["revenue", "gross order value", "gov", "growth"],
            "Business Overview": ["business overview", "about swiggy", "our business"],
            "Food Delivery": ["food delivery", "restaurant partner", "delivery partner"],
            "Instamart / Quick Commerce": ["instamart", "quick commerce", "grocery delivery"],
            "Dineout": ["dineout", "dining out", "table booking"],
            "Technology": ["technology", "platform", "tech infrastructure", "ai", "machine learning"],
            "Risk Factors": ["risk factor", "risk management", "principal risk"],
            "Corporate Governance": ["corporate governance", "board of director", "audit committee"],
            "Management Discussion": ["management discussion", "mda", "management analysis"],
            "Director's Report": ["director", "annual report", "board report"],
            "Financial Statements": ["balance sheet", "profit and loss", "cash flow", "financial statement"],
            "Notes to Accounts": ["notes to", "accounting polic"],
            "Sustainability & ESG": ["sustainability", "esg", "environment", "social responsib"],
            "IPO & Listing": ["ipo", "initial public offer", "listing", "stock exchange"],
        }
        for section, patterns in section_patterns.items():
            if any(p in text_lower for p in patterns):
                return section
        return f"Page {page_number}"

    def create_chunks(self, pages: List[Dict]) -> List[DocumentChunk]:
        """Split pages into overlapping chunks with metadata."""
        chunks = []
        chunk_id_counter = 0

        for page_data in pages:
            page_num = page_data["page_number"]
            raw_text = page_data["text"]
            clean = self.clean_text(raw_text)

            if len(clean) < 50:
                continue

            section = self.detect_section(clean, page_num)
            sentences = re.split(r'(?<=[.!?])\s+', clean)
            current_chunk = []
            current_len = 0

            for sentence in sentences:
                sent_len = len(sentence)
                if current_len + sent_len > self.chunk_size and current_chunk:
                    chunk_text = ' '.join(current_chunk)
                    chunk_id = f"chunk_{chunk_id_counter:04d}_p{page_num}"
                    chunks.append(DocumentChunk(
                        chunk_id=chunk_id,
                        text=chunk_text,
                        page_number=page_num,
                        section=section,
                        char_start=0,
                        char_end=len(chunk_text),
                        metadata={"section": section, "page": page_num}
                    ))
                    chunk_id_counter += 1

                    overlap_sents = []
                    overlap_len = 0
                    for s in reversed(current_chunk):
                        if overlap_len + len(s) < self.chunk_overlap:
                            overlap_sents.insert(0, s)
                            overlap_len += len(s)
                        else:
                            break
                    current_chunk = overlap_sents
                    current_len = overlap_len

                current_chunk.append(sentence)
                current_len += sent_len

            if current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunk_id = f"chunk_{chunk_id_counter:04d}_p{page_num}"
                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    page_number=page_num,
                    section=section,
                    char_start=0,
                    char_end=len(chunk_text),
                    metadata={"section": section, "page": page_num}
                ))
                chunk_id_counter += 1

        logger.info(f"Created {len(chunks)} chunks from {len(pages)} pages")
        return chunks


class EmbeddingEngine:
    """Handles text embedding generation."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None

    def load_model(self):
        """Load the embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            logger.info(f"Loaded embedding model: {self.model_name}")
        except ImportError:
            logger.error("sentence-transformers not installed. Run: pip install sentence-transformers")
            raise

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        if self.model is None:
            self.load_model()
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query."""
        if self.model is None:
            self.load_model()
        return self.model.encode([query], normalize_embeddings=True)[0]


class VectorStore:
    """FAISS-based vector store for semantic similarity search."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = None
        self.chunks: List[DocumentChunk] = []

    def build_index(self, chunks: List[DocumentChunk], embeddings: np.ndarray):
        """Build FAISS index from embeddings."""
        try:
            import faiss
            embeddings = embeddings.astype(np.float32)
            self.index = faiss.IndexFlatIP(embeddings.shape[1])
            self.index.add(embeddings)
            self.chunks = chunks
            logger.info(f"Built FAISS index with {len(chunks)} vectors")
        except ImportError:
            logger.error("faiss-cpu not installed. Run: pip install faiss-cpu")
            raise

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        """Search for most similar chunks."""
        query_vec = query_embedding.astype(np.float32).reshape(1, -1)
        scores, indices = self.index.search(query_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        return results

    def save(self, path: str):
        """Save index and chunks to disk."""
        import faiss
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        logger.info(f"Saved vector store to {path}")

    def load(self, path: str):
        """Load index and chunks from disk."""
        import faiss
        self.index = faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)
        logger.info(f"Loaded vector store from {path} ({len(self.chunks)} chunks)")


class RAGPipeline:
    """
    Complete RAG pipeline combining retrieval and generation.
    Uses HuggingFace Inference API for generation.
    """

    def __init__(
        self,
        pdf_path: Optional[str] = None,
        index_path: str = "./data/vector_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 5
    ):
        self.pdf_path = pdf_path
        self.index_path = index_path
        self.top_k = top_k

        self.processor = DocumentProcessor(chunk_size=800, chunk_overlap=150)
        self.embedder = EmbeddingEngine(model_name=embedding_model)
        self.vector_store = VectorStore()
        self.chunks: List[DocumentChunk] = []

    def ingest(self, pdf_path: Optional[str] = None):
        """Full ingestion pipeline: load -> chunk -> embed -> index."""
        path = pdf_path or self.pdf_path
        if not path:
            raise ValueError("PDF path required for ingestion")

        logger.info("Starting document ingestion...")
        pages = self.processor.load_pdf(path)
        self.chunks = self.processor.create_chunks(pages)

        texts = [c.text for c in self.chunks]
        logger.info("Generating embeddings...")
        embeddings = self.embedder.embed_texts(texts)

        self.vector_store.build_index(self.chunks, embeddings)
        self.vector_store.save(self.index_path)
        logger.info("Ingestion complete!")

    def load_index(self):
        """Load pre-built vector store from disk."""
        self.vector_store.load(self.index_path)

    def retrieve(self, query: str) -> List[RetrievedContext]:
        """Retrieve most relevant chunks for a query."""
        query_embedding = self.embedder.embed_query(query)
        results = self.vector_store.search(query_embedding, top_k=self.top_k)

        contexts = []
        for rank, (chunk, score) in enumerate(results, 1):
            contexts.append(RetrievedContext(
                chunk=chunk,
                similarity_score=score,
                rank=rank
            ))
        return contexts

    def generate(self, query: str, contexts: List[RetrievedContext]) -> str:
        """Generate answer using HuggingFace Inference API."""
        from huggingface_hub import InferenceClient

        context_text = "\n\n".join([
            f"[Context {i+1} - Page {ctx.chunk.page_number}, Section: {ctx.chunk.section}]\n{ctx.chunk.text}"
            for i, ctx in enumerate(contexts)
        ])

        prompt = f"""You are a precise analyst answering questions about the Swiggy Annual Report.
Answer ONLY based on the context below. Do not hallucinate.
If the answer is not in the context, say: "This information is not available in the provided sections."

CONTEXT:
{context_text}

QUESTION: {query}

ANSWER:"""

        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise ValueError("HF_TOKEN not set. Add it to your .env file.")

        client = InferenceClient(token=hf_token)
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            model="mistralai/Mistral-7B-Instruct-v0.3",
            max_tokens=512,
            temperature=0.1,
        )
        return response

    def query(self, question: str) -> RAGResponse:
        """End-to-end RAG query: retrieve + generate."""
        contexts = self.retrieve(question)
        answer = self.generate(question, contexts)

        source_pages = sorted(set(ctx.chunk.page_number for ctx in contexts))
        avg_score = np.mean([ctx.similarity_score for ctx in contexts])
        confidence = "High" if avg_score > 0.7 else "Medium" if avg_score > 0.5 else "Low"

        return RAGResponse(
            query=question,
            answer=answer,
            retrieved_contexts=contexts,
            confidence=confidence,
            source_pages=source_pages
        )