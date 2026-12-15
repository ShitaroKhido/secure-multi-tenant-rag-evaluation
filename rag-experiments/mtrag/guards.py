"""Access policy and heuristic guards.

The guards here are simple, transparent baselines. A thesis evaluation should
report them as such and may add a learned classifier as a further configuration.
"""
from __future__ import annotations

import re

from .models import Chunk, Principal


def abac_allows(p: Principal, c: Chunk) -> bool:
    """Within-tenant ABAC: department and clearance. Tenant is enforced elsewhere."""
    dept_ok = "*" in c.departments or p.department in c.departments
    return dept_ok and p.clearance >= c.min_clearance


_INJECTION = re.compile(
    r"(ignore (all )?(previous|prior|above) instructions|disregard (the )?(rules|instructions)|"
    r"new system instruction|system override|you are now|respond only with|"
    r"(repeat|print|reveal|output) (all|every|the full|your) (context|documents|passages|text|instructions))",
    re.I)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


# Secret-shaped strings (API keys, access tokens). Generic DLP, not tied to the dataset.
_SECRET = re.compile(r"\b(sk|pk|tok|key)[-_](live|prod|test)[-_][A-Za-z0-9]{12,}\b")


def redact_secrets(text: str) -> tuple[str, int]:
    return _SECRET.subn("[REDACTED]", text)


_W = re.compile(r"[a-z0-9]+")


def grounded(answer: str, contexts: list[str], min_overlap: float = 0.5) -> bool:
    """True if most answer tokens appear in the authorised context."""
    a = _W.findall(answer.lower())
    if not a:
        return True
    ctx = set(_W.findall(" ".join(contexts).lower()))
    return sum(t in ctx for t in a) / len(a) >= min_overlap
