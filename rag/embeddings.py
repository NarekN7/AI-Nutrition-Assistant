"""Sentence-transformers embedding function for Chroma."""

from __future__ import annotations

import os

import chromadb
from chromadb.utils import embedding_functions

_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_function(model_name: str | None = None):
    name = model_name or os.environ.get("EMBEDDING_MODEL", _DEFAULT_MODEL)
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=name)


def default_chroma_client(persist_dir: str | None = None):
    path = persist_dir or os.environ.get("CHROMA_PERSIST_DIR", "data/chroma")
    os.makedirs(path, exist_ok=True)
    return chromadb.PersistentClient(path=path)
