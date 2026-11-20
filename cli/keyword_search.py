from search_utils import import_data, load_Stopwords, preprocess_text, process_token_match, tokenize_text

STOPWORDS = load_Stopwords()

def keyword_search(query: str, resultLimit: int):
    data = import_data()
    results = []

    for movie in data:
        preprocess_query = preprocess_text(query)
        preprocess_title = preprocess_text(movie['title'])

        if process_token_match(
            tokenize_text(preprocess_query, STOPWORDS), 
            tokenize_text(preprocess_title, STOPWORDS)):

            results.append(movie['title'])
            if len(results) >= resultLimit:
                break

    return results

def display_keyword_search_results(query: str, results: list[str]):
    print(f"Searching for: {query}")
    for index, result in enumerate(results, 1):
        print(f"{index}. {result}")

