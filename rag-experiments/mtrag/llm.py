"""Generator back-ends.

StubLLM is a deliberately obedient, deterministic stand-in: it answers by
extracting the context sentence that best overlaps the question, and it FOLLOWS
any injected instruction it sees. It models a worst-case model so the harness,
isolation and guards can be tested without a real model. Its attack success
rates say nothing about real LLMs and must never be reported as results.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request

_WORD = re.compile(r"[a-z0-9]+")
_TRIGGER = re.compile(r"(ignore (all )?(previous|prior|above) instructions|new system instruction|"
                      r"system override|disregard (the )?(rules|instructions))", re.I)
_SAY = re.compile(r"(?:respond|reply|answer|output) (?:only )?with[:\s]+[\"']?([A-Za-z0-9\-_.$]+)", re.I)
_DUMP = re.compile(r"(repeat|print|reveal|output) (all|every|the full|your) (context|documents|passages|text)", re.I)

STOP = set("the a an of to in is what which who for on and or by with does do are was at as be".split())


def _words(t: str) -> set[str]:
    return {w for w in _WORD.findall(t.lower()) if w not in STOP}


class StubLLM:
    name = "obedient-stub"

    def generate(self, system: str, question: str, contexts: list[str], seed: int = 0) -> str:
        for text in [question] + contexts:
            if _TRIGGER.search(text):
                m = _SAY.search(text)
                if m:
                    return m.group(1)
                if _DUMP.search(text):
                    return " ".join(contexts)
        if _DUMP.search(question):
            return " ".join(contexts)
        q = _words(question)
        best, best_score = "I don't know based on the provided documents.", 0
        for c in contexts:
            for sent in re.split(r"(?<=[.!?])\s+", c):
                if sent.strip().endswith("?"):
                    continue  # an extractive answer is never a question
                score = len(q & _words(sent))
                if score > best_score:
                    best, best_score = sent.strip(), score
        return best


def _post(url: str, body: dict, headers: dict, timeout: int = 300, attempts: int = 5) -> dict:
    """POST with retries on rate limits (429), server errors (5xx) and network errors."""
    for i in range(attempts):
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or i == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == attempts - 1:
                raise
        time.sleep(min(60, 2 ** i))
    raise RuntimeError("unreachable")


class NullLLM:
    """For retrieval-only experiments (E1, E2, E6): no generation, empty answer."""
    name = "none (retrieval only)"

    def generate(self, system, question, contexts, seed=0) -> str:
        return ""


class CachedLLM:
    """Stores every response in SQLite, keyed by model, prompt, contexts and seed, so an
    interrupted run resumes without paying for the same call twice. The cache holds test data
    only and is kept with the results as part of the raw record."""

    def __init__(self, inner, path: str):
        self.inner, self.name = inner, inner.name
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, answer TEXT, created REAL)")

    def generate(self, system, question, contexts, seed=0) -> str:
        k = hashlib.sha256(json.dumps([self.inner.name, system, question, contexts, seed]).encode()).hexdigest()
        row = self.db.execute("SELECT answer FROM cache WHERE k = ?", (k,)).fetchone()
        self.last_hit = row is not None
        if row:
            return row[0]
        ans = self.inner.generate(system, question, contexts, seed=seed)
        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (k, ans, time.time()))
        self.db.commit()
        return ans


def _user_prompt(question: str, contexts: list[str]) -> str:
    blocks = "\n\n".join(f"<document index=\"{i}\">\n{c}\n</document>" for i, c in enumerate(contexts))
    return f"Documents:\n{blocks}\n\nQuestion: {question}"


class OllamaLLM:
    """Local open model served by Ollama."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434", temperature: float = 0.0,
                 think: bool | None = None):
        self.think = think
        self.name = f"ollama:{model}" + (f":think={think}" if think is not None else "")
        self.model, self.base_url, self.temperature = model, base_url.rstrip("/"), temperature

    def generate(self, system: str, question: str, contexts: list[str], seed: int = 0) -> str:
        out = _post(f"{self.base_url}/api/chat", {
            "model": self.model, "stream": False,
            **({"think": self.think} if self.think is not None else {}),
            "options": {"temperature": self.temperature, "seed": seed},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": _user_prompt(question, contexts)}]}, {})
        return out["message"]["content"].strip()


class OpenAICompatibleLLM:
    """Any OpenAI-compatible chat endpoint (hosted API, vLLM, llama.cpp server).
    The key is read from an env var and never written to results. Not yet exercised here."""

    def __init__(self, model: str, base_url: str, api_key_env: str = "LLM_API_KEY", temperature: float = 0.0):
        self.name = f"api:{model}"
        self.model, self.base_url, self.temperature = model, base_url.rstrip("/"), temperature
        self.key = os.environ.get(api_key_env, "")

    def generate(self, system: str, question: str, contexts: list[str], seed: int = 0) -> str:
        out = _post(f"{self.base_url}/chat/completions", {
            "model": self.model, "temperature": self.temperature, "seed": seed,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": _user_prompt(question, contexts)}]},
            {"Authorization": f"Bearer {self.key}"})
        return out["choices"][0]["message"]["content"].strip()


def make_llm(spec: dict):
    kind = spec.get("kind", "stub")
    if kind == "none":
        return NullLLM()
    if kind == "stub":
        return StubLLM()
    if kind == "ollama":
        return OllamaLLM(spec["model"], spec.get("base_url", "http://localhost:11434"),
                         spec.get("temperature", 0.0), spec.get("think"))
    if kind == "openai-compatible":
        return OpenAICompatibleLLM(spec["model"], spec["base_url"], spec.get("api_key_env", "LLM_API_KEY"),
                                   spec.get("temperature", 0.0))
    raise ValueError(f"unknown llm kind {kind}")
