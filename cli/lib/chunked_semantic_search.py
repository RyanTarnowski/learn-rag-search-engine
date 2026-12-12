import json
import os
from pathlib import Path
from typing import TypedDict

import numpy as np
from sentence_transformers.util import similarity
from lib.search_utils import PROJECT_ROOT, import_data
from lib.semantic_search import SemanticSearch, semantic_chunking, cosine_similarity


EMBEDDINGS_PATH = os.path.join(PROJECT_ROOT, "cache", "chunk_embeddings.npy")
METADATA_PATH = os.path.join(PROJECT_ROOT, "cache", "chunk_metadata.json")

class ChunkMetadata(TypedDict):
    movie_idx: int
    chunk_idx: int
    total_chunks: int

class ChunkScore(TypedDict):
    chunk_idx: int
    movie_idx: int
    score: float

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None
        self.embeddings_path = Path(EMBEDDINGS_PATH)
        self.metadata_path = Path(METADATA_PATH)

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
       
        doc_text = []
        chunks: list[str] = []
        chunks_meta: list[ChunkMetadata] = []

        for doc_index, doc in enumerate(self.documents):
            self.document_map[doc["id"]] = doc
            doc_text.append(f"{doc['title']}: {doc['description']}")
            if doc['description'] != "":
                semantic_Chunks = semantic_chunking(doc['description'], 4, 1)
                chunks.extend(semantic_Chunks)

                for chunk_index, chunk in enumerate(semantic_Chunks):
                    chunks_meta.append(ChunkMetadata(movie_idx=doc_index,
                                                     chunk_idx=chunk_index,
                                                     total_chunks=len(semantic_Chunks)))

        self.chunk_embeddings = self.model.encode(chunks, show_progress_bar=True)
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embeddings_path, self.chunk_embeddings)

        self.chunk_metadata = chunks_meta
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(METADATA_PATH, "w", encoding="utf-8") as file:
            json.dump({"chunks": chunks_meta, "total_chunks": len(chunks)}, file, indent=2)

        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}

        for doc in self.documents:
            self.document_map[doc["id"]] = doc

        if os.path.isfile(EMBEDDINGS_PATH) and os.path.isfile(METADATA_PATH):
            self.chunk_embeddings = np.load(EMBEDDINGS_PATH)

            with open(METADATA_PATH, "r", encoding="utf-8") as file:
                data = json.load(file)
                self.chunk_metadata = data["chunks"]

            return self.chunk_embeddings
        
        return self.build_chunk_embeddings(documents)
    
    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        if self.chunk_embeddings is None or self.chunk_metadata is None or self.documents is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_chunk_embeddings` first.")

        query_embedding = self.generate_embedding(query)
        chunk_scores: list[ChunkScore] = []
        movies_to_best_chunk_scores: dict = {}
        results = []

        for i, chunk_embedding in enumerate(self.chunk_embeddings):
            chunk_score = cosine_similarity(query_embedding, chunk_embedding)
            chunk_scores.append(ChunkScore(chunk_idx=self.chunk_metadata[i]["chunk_idx"],
                                           movie_idx=self.chunk_metadata[i]["movie_idx"],
                                           score=chunk_score)) 
        
        for chunk_score in chunk_scores:
            if movies_to_best_chunk_scores.get(chunk_score["movie_idx"], float("-inf")) < chunk_score["score"]:
                movies_to_best_chunk_scores[chunk_score["movie_idx"]] = chunk_score["score"]
        
        for item in sorted(movies_to_best_chunk_scores.items(), key=lambda item: item[1], reverse=True)[:limit]:
            results.append(
                {
                    "id": self.documents[item[0]]["id"],
                    "title": self.documents[item[0]]["title"],
                    "document": self.documents[item[0]]["description"][:100],
                    "score": round(item[1], 3),
                }
            )

        return results

def embed_chunks():
    css = ChunkedSemanticSearch() 
    docs = import_data()
    embeddings = css.load_or_create_chunk_embeddings(documents=docs)
    print(f"Generated {len(embeddings)} chunked embeddings")

def search_chunked(query: str, limit: int = 5):
    css = ChunkedSemanticSearch()
    docs = import_data()
    css.load_or_create_chunk_embeddings(documents=docs)
    results = css.search_chunks(query, limit)
    print(f"Query: {query}")
    print(f"Top {limit} results:")
    print()
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']} (score: {result['score']:.4f})")
        print(f"    {result['document'][:100]}...")
        print()

