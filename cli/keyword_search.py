import string


def keywordSearch(data, query: str, resultLimit: int):
    results = []
    for movie in data["movies"]:
        preprocess_query = preprocess_text(query)
        preprocess_title = preprocess_text(movie['title'])

        if preprocess_query in preprocess_title:
            results.append(movie['title'])
            if len(results) >= resultLimit:
                break
    return results

def preprocess_text(text: str) -> str:
    #drop text to lower case
    text = text.lower()

    #remove punctuation
    puncTable = str.maketrans("", "", string.punctuation)
    text = text.translate(puncTable)

    return text

def displayKeywordSearchResults(results):
    for index, result in enumerate(results, 1):
        print(f"{index}. {result}")

