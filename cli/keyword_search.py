import math
import os
import pickle

from pathlib import Path
from collections import Counter, defaultdict
from search_utils import BM25_B, BM25_K1, BM25_LIMIT, import_data, load_Stopwords, preprocess_text, process_token_match, tokenize_term, tokenize_text, PROJECT_ROOT


STOPWORDS = load_Stopwords()

INDEX_CACHE_PATH = os.path.join(PROJECT_ROOT, "cache", "index.pkl")
DOCMAP_CACHE_PATH = os.path.join(PROJECT_ROOT, "cache", "docmap.pkl")
TERM_FREQ_CACHE_PATH = os.path.join(PROJECT_ROOT, "cache", "term_frequencies.pkl")
DOC_LENGTH_CACHE_PATH = os.path.join(PROJECT_ROOT, "cache", "doc_lengths.pkl")

def keyword_search(query: str, resultLimit: int):
    invertedIndex = InvertedIndex()
    results = []

    try:
        invertedIndex.load()
    except FileNotFoundError as e:
        print(e)
        return results

    query_tokens = tokenize_text(preprocess_text(query), STOPWORDS)

    for token in query_tokens:
        for doc_id in invertedIndex.get_documents(token):
            results.append(invertedIndex.docmap[doc_id].get("title"))
       
            if len(results) >= resultLimit:
                return results

    return results

def display_keyword_search_results(query: str, results: list[str]):
    print(f"Searching for: {query}")
    for index, result in enumerate(results, 1):
        print(f"{index}. {result}")

class InvertedIndex:
    def __init__(self) -> None:
        self.index = {}
        self.docmap = {}
        self.doc_lengths = {}
        self.term_frequencies = defaultdict(Counter)
        self.index_cache_path = Path(INDEX_CACHE_PATH)
        self.docmap_cache_path = Path(DOCMAP_CACHE_PATH)
        self.term_frequencies_path = Path(TERM_FREQ_CACHE_PATH)
        self.doc_lengths_path = Path(DOC_LENGTH_CACHE_PATH) 

    def __add_document(self, doc_id: int, text: str):
        preprocessed_text = preprocess_text(text)
        tokens = tokenize_text(preprocessed_text, STOPWORDS)

        self.doc_lengths[doc_id] = len(tokens)

        for token in tokens:
            self.index.setdefault(token, set()).add(doc_id)
            self.term_frequencies[doc_id][token] += 1

    def __get_avg_doc_length(self) -> float:
        total_lengths = 0.0
        if not self.doc_lengths:
            return total_lengths

        for lengh in self.doc_lengths.values():
            total_lengths += lengh

        return total_lengths / len(self.doc_lengths)

    def get_documents(self, term) -> list[str]:
        terms = self.index.get(term, set())
        return sorted(terms)

    def build(self):
        data = import_data()

        for item in data:
            self.docmap[item['id']] = item
            self.__add_document(item['id'], f"{item['title']} {item['description']}")

    def save(self):
        self.index_cache_path.parent.mkdir(parents=True, exist_ok=True)

        with open(INDEX_CACHE_PATH, "wb") as file:
            pickle.dump(self.index, file)

        with open(DOCMAP_CACHE_PATH, "wb") as file:
            pickle.dump(self.docmap, file)

        with open(TERM_FREQ_CACHE_PATH, "wb") as file:
            pickle.dump(self.term_frequencies, file)

        with open(DOC_LENGTH_CACHE_PATH, "wb") as file:
            pickle.dump(self.doc_lengths, file)
            
    def load(self):
        if not os.path.isfile(self.index_cache_path):
            raise FileNotFoundError(f"Could not find file: {self.index_cache_path}")

        if not os.path.isfile(self.docmap_cache_path):
            raise FileNotFoundError(f"Could not find file: {self.docmap_cache_path}")

        if not os.path.isfile(self.term_frequencies_path):
            raise FileNotFoundError(f"Could not find file: {self.term_frequencies_path}")
            
        if not os.path.isfile(self.doc_lengths_path):
            raise FileNotFoundError(f"Could not find file: {self.doc_lengths}")

        with open(INDEX_CACHE_PATH, "rb") as file:
            self.index = pickle.load(file)

        with open(DOCMAP_CACHE_PATH, "rb") as file:
            self.docmap = pickle.load(file)
            
        with open(TERM_FREQ_CACHE_PATH, "rb") as file:
            self.term_frequencies = pickle.load(file)

        with open(DOC_LENGTH_CACHE_PATH, "rb") as file:
            self.doc_lengths = pickle.load(file)

    def get_tf(self, doc_id: int, term: str) -> int:
        return self.term_frequencies[doc_id][term]

    def get_idf(self, term: str) -> float:
        term_match_doc_count = len(self.get_documents(term))
        total_doc_count = len(self.docmap)
        return math.log((total_doc_count + 1) / (term_match_doc_count + 1))
    
    def get_tfidf(self, doc_id: int, term: str) -> float:
        return self.get_tf(doc_id, term) * self.get_idf(term)

    def get_bm25_idf(self, term: str) -> float:
        term_match_doc_count = len(self.get_documents(term))
        total_doc_count = len(self.docmap)
        return math.log((total_doc_count - term_match_doc_count + 0.5) / (term_match_doc_count + 0.5) + 1)

    def get_bm25_tf(self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        tf = self.get_tf(doc_id, term)
        doc_length = self.doc_lengths.get(doc_id, 0)
        docs_avg_lengh = self.__get_avg_doc_length()

        if docs_avg_lengh > 0:
            ln = 1 - b + b * (doc_length / docs_avg_lengh)
        else:
            ln = 1

        return (tf * (k1 + 1)) / (tf + k1 * ln) 

    def bm25(self, doc_id: int, term: str) -> float:
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)
        return bm25_tf * bm25_idf

    def bm25_search(self, query: str, limit: int = BM25_LIMIT) -> dict:
        preprocessed_text = preprocess_text(query)
        tokens = tokenize_text(preprocessed_text, STOPWORDS)
        scores = {}

        for doc_id in self.docmap:
            scores[doc_id] = 0
            for token in tokens:
                scores[doc_id] += self.bm25(doc_id, token)

        return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit])

def build_command():
    invertedIndex = InvertedIndex()
    invertedIndex.build()
    invertedIndex.save()

def tf_command(doc_id: int, term: str):
    invertedIndex = InvertedIndex()
    invertedIndex.load()
    term = tokenize_term(term, STOPWORDS)
    term_freq = invertedIndex.get_tf(doc_id, term)
    print(f"{term}: {term_freq}")

def idf_command(term: str):
    invertedIndex = InvertedIndex()
    invertedIndex.load()
    term = tokenize_term(term, STOPWORDS)
    idf = invertedIndex.get_idf(term)
    print(f"Inverse document frequency of '{term}': {idf:.2f}")

def tfidf_commmand(doc_id:int, term:str):
    invertedIndex = InvertedIndex()
    invertedIndex.load()
    term = tokenize_term(term, STOPWORDS)
    tfidf = invertedIndex.get_tfidf(doc_id, term)
    print(f"TF-IDF score of '{term}' in document '{doc_id}': {tfidf:.2f}")

def bm25_idf_command(term: str):
    invertedIndex = InvertedIndex()
    invertedIndex.load()
    term = tokenize_term(term, STOPWORDS)
    bm25idf = invertedIndex.get_bm25_idf(term)
    print(f"BM25 IDF score of '{term}': {bm25idf:.2f}")

def bm25_tf_command(doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B):
    invertedIndex = InvertedIndex()
    invertedIndex.load()
    term = tokenize_term(term, STOPWORDS)
    bm25tf = invertedIndex.get_bm25_tf(doc_id, term, k1)
    print(f"BM25 TF score of '{term}' in document '{doc_id}': {bm25tf:.2f}")

def bm25_search_command(query: str, limit: int = BM25_LIMIT):
    invertedIndex = InvertedIndex()
    invertedIndex.load()
    results = invertedIndex.bm25_search(query, limit)

    for index, (key, value) in enumerate(results.items(), 1):
        print(f"{index}. ({key}) {invertedIndex.docmap[key]['title']} - Score: {value:.2f}")
