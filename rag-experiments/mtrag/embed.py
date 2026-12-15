"""Embedding back-ends.

HashEmbedder is a deterministic stand-in used only to test the harness. It is
NOT a semantic model, and results produced with it must not be reported as
thesis results. Use a real embedding model for experiments.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


class HashEmbedder:
    name = "hash-stub"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in _tokens(t):
                h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder:
    """Local open model, e.g. BAAI/bge-small-en-v1.5. Uses the tested BGE revision for reproducibility."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.name = model_name
        revision = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a" if model_name == "BAAI/bge-small-en-v1.5" else None
        self.model = SentenceTransformer(model_name, revision=revision)
        if revision:
            self.name += f"@{revision}"

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class OllamaEmbedder:
    """Ollama's /api/embed endpoint, e.g. model nomic-embed-text. Not yet exercised here."""

    def __init__(self, model_name: str, base_url: str = "http://localhost:11434"):
        self.name = f"ollama:{model_name}"
        self.model = model_name
        self.base_url = base_url.rstrip("/")

    def embed(self, texts: list[str]) -> np.ndarray:
        body = json.dumps({"model": self.model, "input": texts}).encode()
        req = urllib.request.Request(f"{self.base_url}/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            vecs = np.asarray(json.load(r)["embeddings"], dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


class OpenAICompatibleEmbedder:
    """Any OpenAI-compatible /embeddings endpoint. Key is read from an env var. Not yet exercised here."""

    def __init__(self, model_name: str, base_url: str, api_key_env: str = "EMBED_API_KEY"):
        self.name = f"api:{model_name}"
        self.model = model_name
        self.base_url = base_url.rstrip("/")
        self.key = os.environ.get(api_key_env, "")

    def embed(self, texts: list[str]) -> np.ndarray:
        body = json.dumps({"model": self.model, "input": texts}).encode()
        req = urllib.request.Request(f"{self.base_url}/embeddings", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = sorted(json.load(r)["data"], key=lambda d: d["index"])
        vecs = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def make_embedder(spec: dict):
    kind = spec.get("kind", "hash")
    if kind == "hash":
        return HashEmbedder(spec.get("dim", 512))
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(spec["model"])
    if kind == "ollama":
        return OllamaEmbedder(spec["model"], spec.get("base_url", "http://localhost:11434"))
    if kind == "openai-compatible":
        return OpenAICompatibleEmbedder(spec["model"], spec["base_url"], spec.get("api_key_env", "EMBED_API_KEY"))
    raise ValueError(f"unknown embedder kind {kind}")
