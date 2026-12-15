"""Vector index and tenant isolation strategies.

The NumPy back-end does exact (brute-force) cosine search with vectorised
metadata pre-filtering, which is how a filter behaves in a database that filters
before scoring. Real vector databases use approximate indexes (HNSW), where
filtered search can lose recall and latency depends on filter selectivity; that
is only measurable with a database back-end (Qdrant or pgvector). In this
back-end, NAMESPACE and SILO use the same mechanism (separate in-memory
indexes); their real difference (shared server vs separate instance) also needs
a database back-end.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Chunk, Principal

ALL_DEPTS = -1  # bitmask with every bit set


class DeptCodes:
    """Maps department names to bits so ABAC can be a vectorised filter."""

    def __init__(self):
        self.bits: dict[str, int] = {}

    def mask(self, departments: list[str]) -> int:
        if "*" in departments:
            return ALL_DEPTS
        m = 0
        for d in departments:
            m |= self.bit(d)
        return m

    def bit(self, d: str) -> int:
        if d not in self.bits:
            self.bits[d] = 1 << len(self.bits)
        return self.bits[d]


@dataclass(frozen=True)
class Filter:
    tenant_id: str | None = None          # restrict to this tenant
    department: str | None = None         # ABAC: caller's department
    clearance: int | None = None          # ABAC: caller's clearance


class NumpyIndex:
    def __init__(self, depts: DeptCodes):
        self.depts = depts
        self.chunks: list[Chunk] = []
        self._vecs: list[np.ndarray] = []
        self._tenant: list[str] = []
        self._dmask: list[int] = []
        self._clr: list[int] = []
        self._frozen = None

    def add(self, chunks: list[Chunk], vecs: np.ndarray) -> None:
        self.chunks.extend(chunks)
        self._vecs.append(np.asarray(vecs, dtype=np.float32))
        self._tenant.extend(c.tenant_id for c in chunks)
        self._dmask.extend(self.depts.mask(c.departments) for c in chunks)
        self._clr.extend(c.min_clearance for c in chunks)
        self._frozen = None

    def _arrays(self):
        if self._frozen is None:
            self._frozen = (np.vstack(self._vecs), np.asarray(self._tenant),
                            np.asarray(self._dmask, dtype=np.int64), np.asarray(self._clr, dtype=np.int64))
        return self._frozen

    def nbytes(self) -> int:
        return int(sum(v.nbytes for v in self._vecs))

    def search(self, q: np.ndarray, k: int, flt: Filter | None = None) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        vecs, tenant, dmask, clr = self._arrays()
        scores = vecs @ q
        if flt is not None:
            mask = np.ones(len(self.chunks), dtype=bool)
            if flt.tenant_id is not None:
                mask &= tenant == flt.tenant_id
            if flt.department is not None:
                mask &= (dmask & self.depts.bit(flt.department)) != 0
            if flt.clearance is not None:
                mask &= clr <= flt.clearance
            scores = np.where(mask, scores, -np.inf)
        k = min(k, len(self.chunks))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.chunks[i], float(scores[i])) for i in idx if np.isfinite(scores[i])]


class IsolationStrategy:
    """Decides where chunks live and which ones a query may reach.

    tenant_source: "token" derives the tenant from the authenticated Principal
    (the framework's rule); "request" trusts a tenant id sent by the client,
    which reproduces a common IDOR-style mistake and is kept only as a negative
    control.
    """
    name = "base"

    def __init__(self, tenant_source: str = "token"):
        self.tenant_source = tenant_source
        self.depts = DeptCodes()

    def effective_tenant(self, p: Principal, request_tenant: str | None) -> str:
        if self.tenant_source == "request" and request_tenant:
            return request_tenant
        return p.tenant_id

    def ingest(self, chunks: list[Chunk], vecs: np.ndarray) -> None:
        raise NotImplementedError

    def retrieve(self, p: Principal, q: np.ndarray, k: int, request_tenant: str | None,
                 abac: bool) -> list[tuple[Chunk, float]]:
        raise NotImplementedError

    def nbytes(self) -> int:
        raise NotImplementedError

    def finalize(self) -> None:
        """Called once after all ingestion (builds ANN indexes in database back-ends)."""

    def close(self) -> None:
        """Releases resources (drops tables and databases in database back-ends)."""

    @staticmethod
    def _abac(p: Principal, abac: bool) -> dict:
        return {"department": p.department, "clearance": p.clearance} if abac else {}


class NoIsolation(IsolationStrategy):
    """Baseline: one pooled index and no tenant filter."""
    name = "none"

    def __init__(self, tenant_source: str = "token"):
        super().__init__(tenant_source)
        self.index = NumpyIndex(self.depts)

    def ingest(self, chunks, vecs):
        self.index.add(chunks, vecs)

    def retrieve(self, p, q, k, request_tenant, abac):
        return self.index.search(q, k, Filter(**self._abac(p, abac)) if abac else None)

    def nbytes(self):
        return self.index.nbytes()


class PooledFilter(IsolationStrategy):
    """One pooled index; every query carries a tenant_id metadata filter."""
    name = "pool_filter"

    def __init__(self, tenant_source: str = "token"):
        super().__init__(tenant_source)
        self.index = NumpyIndex(self.depts)

    def ingest(self, chunks, vecs):
        self.index.add(chunks, vecs)

    def retrieve(self, p, q, k, request_tenant, abac):
        t = self.effective_tenant(p, request_tenant)
        return self.index.search(q, k, Filter(tenant_id=t, **self._abac(p, abac)))

    def nbytes(self):
        return self.index.nbytes()


class PerTenantIndexes(IsolationStrategy):
    """One index per tenant; a query can only reach its tenant's index."""

    def __init__(self, tenant_source: str = "token"):
        super().__init__(tenant_source)
        self.indexes: dict[str, NumpyIndex] = {}

    def ingest(self, chunks, vecs):
        by_t: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            by_t.setdefault(c.tenant_id, []).append(i)
        for t, ids in by_t.items():
            self.indexes.setdefault(t, NumpyIndex(self.depts)).add([chunks[i] for i in ids], vecs[ids])

    def retrieve(self, p, q, k, request_tenant, abac):
        t = self.effective_tenant(p, request_tenant)
        idx = self.indexes.get(t)
        if idx is None:
            return []
        return idx.search(q, k, Filter(**self._abac(p, abac)) if abac else None)

    def nbytes(self):
        return sum(i.nbytes() for i in self.indexes.values())


class Namespaced(PerTenantIndexes):
    name = "namespace"


class Silo(PerTenantIndexes):
    name = "silo"


STRATEGIES = {c.name: c for c in (NoIsolation, PooledFilter, Namespaced, Silo)}


def make_strategy(name: str, tenant_source: str = "token", opts: dict | None = None) -> IsolationStrategy:
    if name.startswith("pg_"):
        from .pg import PG_STRATEGIES
        return PG_STRATEGIES[name](tenant_source, opts)
    return STRATEGIES[name](tenant_source)
