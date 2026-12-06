"""Company policy lookup over the airline FAQ, using OpenAI embeddings."""

import re
from typing import Optional

import numpy as np
import openai
import requests
from langchain_core.tools import tool

FAQ_URL = "https://storage.googleapis.com/benchmarks-artifacts/travel-db/swiss_faq.md"


class VectorStoreRetriever:
    def __init__(self, docs: list, vectors: list, oai_client):
        self._arr = np.array(vectors)
        self._docs = docs
        self._client = oai_client

    @classmethod
    def from_docs(cls, docs, oai_client):
        embeddings = oai_client.embeddings.create(
            model="text-embedding-3-small", input=[doc["page_content"] for doc in docs]
        )
        vectors = [emb.embedding for emb in embeddings.data]
        return cls(docs, vectors, oai_client)

    def query(self, query: str, k: int = 5) -> list[dict]:
        embed = self._client.embeddings.create(
            model="text-embedding-3-small", input=[query]
        )
        # "@" is just a matrix multiplication in python
        scores = np.array(embed.data[0].embedding) @ self._arr.T
        top_k_idx = np.argpartition(scores, -k)[-k:]
        top_k_idx_sorted = top_k_idx[np.argsort(-scores[top_k_idx])]
        return [
            {**self._docs[idx], "similarity": scores[idx]} for idx in top_k_idx_sorted
        ]


_retriever: Optional[VectorStoreRetriever] = None


def get_retriever() -> VectorStoreRetriever:
    # Built on first use so that --help and DB setup don't need network/API keys
    global _retriever
    if _retriever is None:
        response = requests.get(FAQ_URL, timeout=60)
        response.raise_for_status()
        docs = [{"page_content": txt} for txt in re.split(r"(?=\n##)", response.text)]
        _retriever = VectorStoreRetriever.from_docs(docs, openai.Client())
    return _retriever


@tool
def lookup_policy(query: str) -> str:
    """Consult the company policies to check whether certain options are permitted.
    Use this before making any flight changes performing other 'write' events."""
    docs = get_retriever().query(query, k=2)
    return "\n\n".join([doc["page_content"] for doc in docs])
