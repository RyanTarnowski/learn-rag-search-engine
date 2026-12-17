import os
import numpy as np
import re

from nltk.corpus.reader import documents
from pathlib import Path
from sentence_transformers import SentenceTransformer
from lib.search_utils import CHUNK_LIMIT, CHUNK_OVERLAP, LIMIT, MAX_CHUNK_LIMIT, PROJECT_ROOT, import_data

EMBEDDINGS_PATH = os.path.join(PROJECT_ROOT, "cache", "movie_embeddings.npy")

class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.documents: list[dict] | None = None
        self.document_map = {}
        self.embeddings_path = Path(EMBEDDINGS_PATH)
        
    def generate_embedding(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            raise ValueError("text input can not be empty")

        embedding = self.model.encode([text]) 

        return embedding[0]

    def build_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
       
        doc_text = []

        for doc in self.documents:
            self.document_map[doc["id"]] = doc
            doc_text.append(f"{doc['title']}: {doc['description']}")

        self.embeddings = self.model.encode(doc_text, show_progress_bar=True)
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embeddings_path, self.embeddings)

        return self.embeddings

    def load_or_create_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}

        for doc in self.documents:
            self.document_map[doc["id"]] = doc
        
        if os.path.isfile(EMBEDDINGS_PATH):
            self.embeddings = np.load(EMBEDDINGS_PATH)
        
            if len(self.embeddings) == len(documents):
                return self.embeddings
        
        return self.build_embeddings(documents)

    def search(self, query: str, limit: int) -> list[dict]:
        if self.embeddings is None or self.documents is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        
        query_embedding = self.generate_embedding(query)

        results = []

        for i, doc_embedding in enumerate(self.embeddings):
            score = cosine_similarity(query_embedding, doc_embedding)
            results.append((score, self.documents[i]))

        results.sort(key=lambda x: x[0], reverse=True)

        return [{"score": score, "title": doc['title'], "description": doc['description']} for score, doc in results[:limit]]

def verify_model():
    ss = SemanticSearch()
    print(f"Model loaded: {ss.model}")
    print(f"Max sequence length: {ss.model.max_seq_length}")

def embed_text(text: str):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings():
    ss = SemanticSearch()
    docs = import_data()
    embeddings = ss.load_or_create_embeddings(docs)
    print(f"Number of docs:   {len(documents)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def embed_query_text(query: str):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def semantic_search(query: str, limit: int = LIMIT):
    ss = SemanticSearch()
    docs = import_data()
    ss.load_or_create_embeddings(docs)
    results = ss.search(query, limit)

    print(f"Query: {query}")
    print(f"Top {limit} results:")
    print()
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']} (score: {result['score']:.4f})")
        print(f"    {result['description'][:100]}...")
        print()

def fixed_size_chunking(text: str, chunk_size: int = CHUNK_LIMIT, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    chunks = []

    n_words = len(words)
    i = 0
    while i < n_words:
        startIndex = i

        if overlap > 0 and i >= chunk_size:
            startIndex = startIndex - overlap

        chunk_words = words[startIndex : i + chunk_size]
        chunks.append(" ".join(chunk_words))
        i += chunk_size

    return chunks

def chunk_text(text: str, chunk_size: int = CHUNK_LIMIT, overlap: int = CHUNK_OVERLAP) -> None:
    chunks = fixed_size_chunking(text, chunk_size, overlap)
    print(f"Chunking {len(text)} characters")
    for i, chunk in enumerate(chunks, 1):
        print(f"{i}. {chunk}")


def semantic_chunking(text: str, max_chunk_size: int = MAX_CHUNK_LIMIT, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    n_sentences = len(sentences)
    startIndex = 0
    endIndex = 0

    if n_sentences == 1 and not text.endswith((".", "!", "?")):
        sentences = [text]

    while startIndex < n_sentences:
        endIndex = startIndex + max_chunk_size
        chunk_sentences = sentences[startIndex : endIndex]
        chunks.append(" ".join(chunk_sentences))
        startIndex = endIndex - overlap
        if endIndex >= n_sentences:
            break

    for chunk in chunks:
        chunk = chunk.strip()

    return chunks

def semantic_chunk_text(text: str, max_chunk_size: int = MAX_CHUNK_LIMIT, overlap: int = CHUNK_OVERLAP) -> None:
    chunks = semantic_chunking(text, max_chunk_size, overlap)
    print(f"Semantically chunking {len(text)} characters")
    for i, chunk in enumerate(chunks, 1):
        print(f"{i}. {chunk}")

