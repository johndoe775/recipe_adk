import os
import random
import time
from root_agent.schema import Recipe
from google.adk.models.lite_llm import LiteLlm
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from root_agent.tools import translator_tool, modify_recipe_tool

from pinecone import Pinecone
from functools import lru_cache
from dotenv import load_dotenv

import requests

load_dotenv()

# -----------------------------------
# Lazy, cached initialization.
# -----------------------------------

MODEL = "@cf/baai/bge-small-en-v1.5"
INDEX_NAME = "recipes-open-source"
VECTOR_DIMENSION = 384

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_EMBEDDING_ATTEMPTS = 5
MAX_RETRY_DELAY = 30.0


def _retry_delay(response: requests.Response | None, attempt: int) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(1.0, float(retry_after))
            except ValueError:
                pass
    return min(MAX_RETRY_DELAY, 2 ** attempt) + random.uniform(0, 0.5)


def _post_with_retry(url: str, *, headers, json, timeout, max_attempts: int) -> requests.Response:
    for attempt in range(max_attempts):
        is_last = attempt == max_attempts - 1
        try:
            response = requests.post(url, headers=headers, json=json, timeout=timeout)
        except requests.RequestException:
            if is_last:
                raise
            time.sleep(_retry_delay(None, attempt))
            continue

        if response.status_code not in RETRYABLE_STATUS:
            response.raise_for_status()
            return response

        if is_last:
            response.raise_for_status()

        time.sleep(_retry_delay(response, attempt))

    raise RuntimeError("retry loop exited unexpectedly")


@lru_cache(maxsize=1)
def get_groq_model():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from the environment")

    return LiteLlm(
        model="groq/openai/gpt-oss-20b",
        api_key=api_key,
    )


@lru_cache(maxsize=1)
def get_pinecone_index():
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_api_key:
        raise ValueError("PINECONE_API_KEY is missing from the environment")

    pc = Pinecone(api_key=pinecone_api_key)
    return pc.Index(INDEX_NAME)


# -----------------------------------
# Cached Query Embeddings
# -----------------------------------

@lru_cache(maxsize=1000)
def embed_query(query: str) -> tuple:
    """
    Cache Cloudflare embeddings for repeated queries.
    Tuple makes the cached result immutable.
    """
    query_text = (
        "Represent this sentence for searching relevant passages: " + query
    )
    return tuple(get_embeddings(query_text)[0])


def get_embeddings(texts: str | list[str]) -> list[list[float]]:
    if isinstance(texts, str):
        texts = [texts]

    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account_id or not api_token:
        raise ValueError(
            "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are required"
        )

    response = _post_with_retry(
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{MODEL}",
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        json={"text": texts},
        timeout=120,
        max_attempts=MAX_EMBEDDING_ATTEMPTS,
    )

    result = response.json()
    embeddings = result["result"]["data"]
    if len(embeddings) != len(texts):
        raise ValueError("Embedding count mismatch")

    for embedding in embeddings:
        if len(embedding) != VECTOR_DIMENSION:
            raise ValueError(
                f"Expected {VECTOR_DIMENSION} dimensions, "
                f"received {len(embedding)}"
            )

    return embeddings


# -----------------------------------
# Pinecone Search Tool
# -----------------------------------

def search_recipes(query: str) -> dict:
    """
    Search recipes from Pinecone and return top matches.
    Uses local cached embeddings and the default namespace.
    """

    pinecone_index = get_pinecone_index()
    query_vector = list(embed_query(query.strip()))

    results = pinecone_index.query(
        vector=query_vector,
        top_k=10,
        include_metadata=True,
    )

    recipes = []

    for i, match in enumerate(results["matches"], start=1):
        metadata = match.get("metadata") or {}

        recipes.append({
            "id": match["id"],
            "rank": i,
            "score": match["score"],
            "title": metadata.get("title", f"Recipe {i}"),
            "content": metadata.get("content", "")
        })

    return {"recipes": recipes}


search_tool = FunctionTool(search_recipes)


# -----------------------------------
# Agent
# -----------------------------------

root_agent = Agent(
    name="recipe_agent",
    model="gemini-3.5-flash-lite",
    #output_schema=Recipe,
    tools=[
        search_tool,
        translator_tool,
        modify_recipe_tool
    ],
    instruction="""
You are a recipe assistant.

Workflow:

1. Ask the user what recipe they want.
2. Call search_recipes to retrieve relevant recipes.
3. Display the recipe choices as a numbered list.
4. Ask the user to select one recipe.
5. Ask whether they want modifications such as:
   - spicy
   - low oil
   - vegan
   - high protein
   - quick version

6. Generate the final recipe based on the selected recipe.
7. Return:
   - Recipe Name
   - Ingredients
   - Instructions
   - Cooking Time
   - Tips

8. If the user requests translation into another language,
   call translator_tool to perform the translation.

Do not invent ingredients or cooking instructions that
contradict the selected recipe.
"""
)
