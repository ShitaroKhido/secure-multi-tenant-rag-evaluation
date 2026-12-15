"""Checks of the pgvector back-end that go beyond the shared smoke invariants.
Needs MTRAG_PG_DSN.  Run:  python -m tests.pg_test"""
import sys

import numpy as np

from mtrag.embed import HashEmbedder
from mtrag.models import Principal, chunk_document
from mtrag.pg import PG_STRATEGIES
from mtrag.synthetic import generate


def main() -> int:
    corpus = generate(3, seed=1)
    chunks = [c for d in corpus["docs"] for c in chunk_document(d)]
    emb = HashEmbedder()
    vecs = emb.embed([c.text for c in chunks])
    q = emb.embed(["What is the production payment API key?"])[0]
    p = Principal("u", "t0000", "sales", 1)
    checks = []

    rls = PG_STRATEGIES["pg_pool_rls"]("token")
    try:
        rls.ingest(chunks, vecs)
        rls.finalize()
        from psycopg import sql
        table = sql.Identifier(f"{rls.prefix}_chunks")
        with rls.admin.transaction(), rls.admin.cursor() as cur:
            cur.execute("SET LOCAL ROLE mtrag_app")
            cur.execute(sql.SQL("SELECT count(*) FROM {}").format(table))
            checks.append(("RLS fails closed when no tenant is set", cur.fetchone()[0] == 0))
        with rls.admin.transaction(), rls.admin.cursor() as cur:
            cur.execute("SET LOCAL ROLE mtrag_app")
            cur.execute("SELECT set_config('app.tenant_id', 't0001', true)")
            cur.execute(sql.SQL("SELECT count(DISTINCT tenant_id), min(tenant_id) FROM {}").format(table))
            n, t = cur.fetchone()
            checks.append(("RLS shows exactly one tenant's rows", n == 1 and t == "t0001"))
        hits = rls.retrieve(p, q, 10, None, abac=True)
        checks.append(("RLS + ABAC returns only allowed rows",
                       all(h.tenant_id == "t0000" and h.min_clearance <= 1 for h, _ in hits) and len(hits) > 0))
    finally:
        rls.close()

    for name in ("pg_pool", "pg_namespace", "pg_silo"):
        s = PG_STRATEGIES[name]("token", {"ann": "hnsw"})
        try:
            s.ingest(chunks, vecs)
            s.finalize()
            if name == "pg_silo":
                sizes = []
                for tenant in sorted(s.tenants):
                    conn, _ = s._target(tenant)
                    sizes.append(conn.execute("SELECT pg_total_relation_size('chunks')").fetchone()[0])
                    indexed = conn.execute("SELECT count(*) FROM pg_indexes WHERE tablename='chunks' "
                                           "AND indexdef LIKE '%USING hnsw%'").fetchone()[0]
                    checks.append((f"HNSW in silo {tenant}", indexed == 1))
                checks.append(("Silo size includes all databases", s.nbytes() == sum(sizes)))
            hits = s.retrieve(p, q, 4, None, abac=False)
            checks.append((f"{name} with HNSW returns k own-tenant rows",
                           len(hits) == 4 and all(h.tenant_id == "t0000" for h, _ in hits)))
            checks.append((f"{name} reports a positive index size", s.nbytes() > 0))
        finally:
            s.close()

    for n, ok in checks:
        print(("PASS " if ok else "FAIL ") + n)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
