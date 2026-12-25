import json
import os
from pathlib import Path
import string

from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

PROJECT_ROOT = Path(__file__).resolve().parents[2] #up two levels 
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
STOPWORDS_PATH = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")
GOLDEN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "golden_dataset.json")

BM25_K1 = 1.5
BM25_B = 0.75
LIMIT = 5
CHUNK_LIMIT = 200
MAX_CHUNK_LIMIT = 4
CHUNK_OVERLAP = 0
ALPHA = 0.5
K_WEIGHT = 60

def import_data(path: str = DATA_PATH):
    try: 
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

            print(f"file path: {path}")
            if path == DATA_PATH:
                print("return movies data")
                return data["movies"]
            elif path == GOLDEN_DATA_PATH:
                print("return golden data")
                return data["test_cases"]
            else:
                return data
    except FileNotFoundError:
        print(f"Error: File {path} does not exist")
        return []
    except json.JSONDecodeError:
        print("Error: file contains invalid json formatting")
        return []

def preprocess_text(text: str) -> str:
    #drop text to lower case
    text = text.lower()

    #remove punctuation
    puncTable = str.maketrans("", "", string.punctuation)
    text = text.translate(puncTable)

    return text

def tokenize_text(text: str, stopwords: list[str]) -> list[str]:
    tokens = strip_stopwords(text.split(), stopwords)

    for i, token in enumerate(tokens):
        tokens[i] = stemmer.stem(token)

    return tokens

def tokenize_term(term: str, stopwords: list[str]) -> str:
    token = tokenize_text(term, stopwords)
    if len(token) != 1:
        raise ValueError("Term Tokenizer returned more than one term")

    return token[0]

def process_token_match(split_query: list[str], split_title: list[str]) -> bool:
    for query_token in split_query:
        for title_token in split_title:
            if query_token in title_token:
                return True

    return False

def load_Stopwords() -> list[str]:
    try:
        with open(STOPWORDS_PATH, encoding="utf-8") as file:
            stopwords = file.read().splitlines()
           
            for i, word in enumerate(stopwords):
                stopwords[i] = preprocess_text(word)

        return stopwords
    except FileNotFoundError:
        print(f"Error: File {STOPWORDS_PATH} does not exist")
        return []

def strip_stopwords(words: list[str], stopwords: list[str]) -> list[str]:
    return [word for word in words if word not in set(stopwords)]
