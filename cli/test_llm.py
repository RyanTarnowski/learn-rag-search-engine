import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
api_key = os.environ.get("OPENROUTER_API_KEY")
if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
model = "openrouter/free"

def main() -> None:
    prompt = "Why is Boot.dev such a great place to learn about RAG? Use one paragraph maximum."

    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.usage is None:
        raise RuntimeError("API response has no usage data")

    print(f"Prompt tokens: {response.usage.prompt_tokens}")
    print(f"Response tokens: {response.usage.completion_tokens}")
    print(response.choices[0].message.content)


def spell_check_query(query: str) -> str:
    prompt = f"""Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.
User query: "{query}"
"""    
    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content

def rewrite_query(query: str) -> str:
    prompt = f"""Rewrite the user-provided movie search query below to be more specific and searchable.

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep the rewritten query concise (under 10 words)
- It should be a Google-style search query, specific enough to yield relevant results
- Don't use boolean logic

Examples:
- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

If you cannot improve the query, output the original unchanged.
Output only the rewritten query text, nothing else.

User query: "{query}"
"""
    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content

def expand_query(query: str) -> str:
    prompt = f"""Expand the user-provided movie search query below with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
Output only the additional terms; they will be appended to the original query.

Examples:
- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"

User query: "{query}"
"""
    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content

def rerank_individual(query: str, doc) -> str:
    prompt = f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {doc.get("title", "")} - {doc.get("document", "")}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""

    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content


def rerank_batch(query: str, docs) -> str:
    prompt = f"""Rank the movies listed below by relevance to the following search query.

Query: "{query}"

Movies:
{docs}

Return the movie IDs in order of relevance, best match first.

Your response must be a raw JSON array of integers.
Do not wrap the JSON in Markdown. Do not use a ```json code block.
Do not include any explanatory text.

For example:
[75, 12, 34, 2, 1]

Ranking:"""

    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content

def evaluate_batch(query: str, docs) -> str:
    prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{docs}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

[2, 0, 3, 2, 0, 1]"""

    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content

def rag_query_generation(query: str, docs) -> str:
    prompt = f"""You are a RAG agent for Webflyx, a movie streaming service.
Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
Provide a comprehensive answer that addresses the user's query.

Query: {query}

Documents:
{docs}

Answer:"""

    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content

def rag_query_summary(query: str, docs) -> str:
    prompt = f"""Provide information useful to the query below by synthesizing data from multiple search results in detail.

The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

This should be tailored to Webflyx users. Webflyx is a movie streaming service.

Query: {query}

Search results:
{docs}

Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:"""

    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content

def rag_query_summary_citations(query: str, docs) -> str:
    prompt = f"""Answer the query below and give information based on the provided documents.

The answer should be tailored to users of Webflyx, a movie streaming service.
If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

Query: {query}

Documents:
{docs}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources in the format [1], [2], etc. when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the provided documents, say "I don't have enough information"
- Be direct and informative

Answer:"""

    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content

def rag_query_question(query: str, docs) -> str:
    prompt = f"""Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

Question: {query}

Documents:
{docs}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""

    response = client.chat.completions.create(
        model=model, 
        messages=[{"role": "user", "content": prompt}]
    )

    if response.choices[0].message.content is None:
        return query

    return response.choices[0].message.content

if __name__ == "__main__":
    main()
