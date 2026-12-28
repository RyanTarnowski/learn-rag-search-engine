import os
import time
import json

from test_llm import evaluate_batch, expand_query, rerank_batch, rerank_individual, rewrite_query, spell_check_query
from .search_utils import ALPHA, K_WEIGHT, LIMIT, import_data
from .chunked_semantic_search import ChunkedSemanticSearch
from .keyword_search import InvertedIndex
from sentence_transformers import CrossEncoder


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.chunked_semantic_search = ChunkedSemanticSearch()
        self.chunked_semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_cache_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        self.idx.load()
        return [{"id": k, "score": v} for k, v in self.idx.bm25_search(query, limit).items()]

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
        bm25_results = self._bm25_search(query, limit * 500)
        normalized_bm25_scores = normalize([r["score"] for r in bm25_results])
        bm25_by_id = {r["id"]: score for r, score in zip(bm25_results, normalized_bm25_scores)}

        semantic_results = self.chunked_semantic_search.search_chunks(query, limit * 500)
        normalized_semantic_scores = normalize([r["score"] for r in semantic_results])
        semantic_by_id = {r["id"]: score for r, score in zip(semantic_results, normalized_semantic_scores)}

        results = []

        for doc in self.documents:
            bm25_score = bm25_by_id.get(doc["id"], 0)
            semantic_score = semantic_by_id.get(doc["id"], 0)
            hybrid_score_result = hybrid_score(bm25_score, semantic_score , alpha)

            results.append({
                    "id": doc["id"],
                    "title": doc["title"],
                    "document": doc["description"][:100],
                    "hybrid_score_result": hybrid_score_result,
                    "bm25_score": bm25_score,
                    "semantic_score": semantic_score
            })
            
        return sorted(results, key=lambda x: x["hybrid_score_result"], reverse=True)[:limit]

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        bm25_results = self._bm25_search(query, limit * 500)
        bm25_ranks = {r["id"]: rank for rank, r in enumerate(bm25_results, 1)}

        semantic_results = self.chunked_semantic_search.search_chunks(query, limit * 500)
        semantic_ranks = {r["id"]: rank for rank, r in enumerate(semantic_results, 1)}

        results = []

        for doc in self.documents:
            bm25_rank = bm25_ranks.get(doc["id"], 0)
            semantic_rank = semantic_ranks.get(doc["id"], 0)

            bm25_rrf_Score = rrf_score(bm25_rank, k)
            semantic_rff_score = rrf_score(semantic_rank, k)
            rrf_score_result = bm25_rrf_Score + semantic_rff_score

            results.append({
                    "id": doc["id"],
                    "title": doc["title"],
                    "document": doc["description"][:100],
                    "rrf_Score": rrf_score_result,
                    "bm25_rank": bm25_rank,
                    "semantic_rank": semantic_rank
            })
            
        return sorted(results, key=lambda x: x["rrf_Score"], reverse=True)[:limit]

def rrf_score(rank: int, k: int = 60) -> float:
    if rank == 0:
        return 0.0
    return 1 / (k + rank)

def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = ALPHA) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score

def normalize(scores: list[float]) -> list[float]:
    normalized_scores: list[float] = []

    if len(scores) <= 0:
        return normalized_scores

    max_score: float = max(scores)
    min_score: float = min(scores)
    denominator: float = max_score - min_score
        
    if denominator == 0:
        denominator = 1

    for score in scores:
        normalized_score: float = 1.0
        if max_score != min_score:
            normalized_score = (score - min_score) / denominator
        normalized_scores.append(normalized_score)

    return normalized_scores

def normalized_scores(scores: list[float]):
    scores = normalize(scores)
    for score in scores:
        print(f"* {score:.4f}")

def weighted_search_results(query: str, alpha: float, limit: int = LIMIT):
    docs = import_data()
    hs = HybridSearch(docs)
    results = hs.weighted_search(query, alpha, limit)

    print(f"Query: {query}")
    print(f"Top {limit} results:")
    print()
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']}")
        print(f"    Hybrid Score: {result['hybrid_score_result']:.4f}")
        print(f"    BM25: {result['bm25_score']:.4f}, Semantic: {result['semantic_score']:.4f}")
        print(f"    {result['document'][:100]}...")
        print()

def rrf_search_results(query: str, k: int = K_WEIGHT, limit: int = LIMIT, enhancement: str = "none", rerank: str = "none", evaluate: bool = False):
    enhanced_query = enhance_query(query, enhancement)
    results = rerank_results(enhanced_query, rerank, limit, k)

    print(f"Enhancement mode: {enhancement}")
    print(f"Re-rank mode: {rerank}")
    print(f"Top {limit} results:\n")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']}")
        print(f"    Doc ID: {result['id']}")

        if 'rerank' in result:
            print(f"    Re-rank Score: {result['rerank']}/{limit}")
        print(f"    RRF Score: {result['rrf_Score']:.4f}")
        print(f"    BM25: {result['bm25_rank']:.4f}, Semantic: {result['semantic_rank']:.4f}")
        print(f"    {result['document'][:100]}...\n")

    if evaluate:
        print("Evaluating reullts...\n")
        eval_results = evaluate_results(query, results)
        
        for i, result in enumerate(eval_results, 1):
            print(f"{i}. {result['title']}: {result['eval_rank']}/3")

def enhance_query(query: str, enhancement: str) -> str:
    match enhancement:
        case 'spell':
            return spell_check_query(query)
        case 'rewrite':
            return rewrite_query(query)
        case 'expand':
            return expand_query(query)
        case _:
            return query

def rerank_results(query: str, rerank_method: str, limit: int, k: int) -> list[dict]:
    docs = import_data()
    hs = HybridSearch(docs)
    search_limit = limit

    if rerank_method != 'none' and rerank_method is not None:
        search_limit = limit * 5

    results = hs.rrf_search(query, k, search_limit)

    match rerank_method:
        case 'individual':
            for result in results:
                result["rerank"] = rerank_individual(query, result)
                time.sleep(6)
            return sorted(results, key=lambda x:x['rerank'], reverse=True)[:limit]
        case 'batch':
            batch_results = rerank_batch(query, results)
            batch_ranks = json.loads(batch_results)
            rank_map = {id: rank for rank, id in enumerate(batch_ranks, 1)}

            for result in results:
                result['rerank'] = rank_map.get(result['id'])
            return sorted(results, key=lambda x:x['rerank'])[:limit]
        case 'cross_encoder':
            cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
            
            pairs = []
            for doc in results:
                pairs.append([query, f"{doc.get('title', '')} - {doc.get('document', '')}"])

            scores = cross_encoder.predict(pairs)

            for result, score in zip(results, scores):
                result['rerank'] = score
            return sorted(results, key=lambda x:x['rerank'], reverse=True)[:limit]
        case _:
            return results

def evaluate_results(query: str, results: list[dict]) -> list[dict]:
    evaluations = evaluate_batch(query, results)
    evaluation_ranks = json.loads(evaluations)

    for result, rank in zip(results, evaluation_ranks):
        result['eval_rank'] = rank

    return sorted(results, key=lambda x:x['eval_rank'], reverse=True)

