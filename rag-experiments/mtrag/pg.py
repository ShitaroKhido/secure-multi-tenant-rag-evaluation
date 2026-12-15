"""PostgreSQL + pgvector back-end for the isolation strategies.

Strategies (the `isolation` value in a config):

- pg_none       one shared table, no tenant filter (insecure baseline)
- pg_pool       one shared table, tenant filter in the application's WHERE clause
- pg_pool_rls   one shared table, tenant (and optionally ABAC) enforced by row-level
                security; the application query has no tenant condition at all
- pg_namespace  one schema per tenant in a shared database (bridge model)
- pg_silo       one database per tenant (silo model)

Connection: env var MTRAG_PG_DSN, e.g. postgresql://postgres:PASSWORD@127.0.0.1:55433/postgres
The DSN role must be able to create databases, schemas and roles and to SET ROLE.
Every strategy instance uses its own random prefix and drops everything on close().

Search is exact by default; set backend_opts {"ann": "hnsw", "ef_search": 40} to use
an HNSW index, which is what E6 needs to measure filtered-search recall.
"""
from __future__ import annotations

import os
import uuid
from collections import OrderedDict

import numpy as np

from .models import Chunk, Principal
from .stores import IsolationStrategy

try:
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo
except ImportError:  # the NumPy back-end works without psycopg
    psycopg = None

APP_ROLE = "mtrag_app"


def _vec(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v.tolist()) + "]"


def _dsn() -> str:
    dsn = os.environ.get("MTRAG_PG_DSN")
    if not dsn:
        raise RuntimeError("set MTRAG_PG_DSN to use a pg_* isolation strategy")
    return dsn


class PgStrategy(IsolationStrategy):
    mode = "pool"

    def __init__(self, tenant_source: str = "token", opts: dict | None = None):
        if psycopg is None:
            raise RuntimeError("pip install 'psycopg[binary]' to use the pgvector back-end")
        super().__init__(tenant_source)
        self.opts = opts or {}
        self.prefix = "m" + uuid.uuid4().hex[:8]
        self.dsn = _dsn()
        self.admin = psycopg.connect(self.dsn, autocommit=True)
        self.admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
        # Silo keeps at most max_open_conns tenant connections open (LRU); a real silo
        # deployment needs a pool per tenant database, and this limit is part of its cost.
        self.conns: "OrderedDict[str, psycopg.Connection]" = OrderedDict()
        self.max_open = int(self.opts.get("max_open_conns", 16))
        self.dim: int | None = None
        self.tenants: set[str] = set()
        self.created_dbs: list[str] = []

    # ---- layout helpers -------------------------------------------------------------
    def _target(self, tenant: str):
        """Returns (connection, qualified table identifier) holding `tenant`'s chunks."""
        if self.mode in ("none", "pool", "pool_rls"):
            return self.admin, sql.Identifier(f"{self.prefix}_chunks")
        if self.mode == "namespace":
            return self.admin, sql.Identifier(f"{self.prefix}_{tenant}", "chunks")
        if self.mode == "silo":
            if tenant in self.conns:
                self.conns.move_to_end(tenant)
            else:
                while len(self.conns) >= self.max_open:
                    self.conns.popitem(last=False)[1].close()
                self.conns[tenant] = psycopg.connect(
                    make_conninfo(self.dsn, dbname=f"{self.prefix}_{tenant}"), autocommit=True)
            return self.conns[tenant], sql.Identifier("chunks")
        raise ValueError(self.mode)

    def _create_table(self, conn, table) -> None:
        conn.execute(sql.SQL(
            "CREATE TABLE IF NOT EXISTS {} (chunk_id text PRIMARY KEY, doc_id text NOT NULL, tenant_id text NOT NULL,"
            " text text NOT NULL, departments text[] NOT NULL, min_clearance int NOT NULL, source text NOT NULL,"
            " embedding vector({}) NOT NULL)").format(table, sql.Literal(self.dim)))
        if self.mode in ("pool", "pool_rls", "none"):
            conn.execute(sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (tenant_id)").format(
                sql.Identifier(f"{self.prefix}_tenant_idx"), table))

    def _ensure(self, tenant: str):
        if tenant in self.tenants and self.mode in ("namespace", "silo"):
            return self._target(tenant)
        if self.mode == "silo":
            name = f"{self.prefix}_{tenant}"
            self.admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
            self.created_dbs.append(name)
            conn, table = self._target(tenant)
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        else:
            conn, table = self._target(tenant)
        if self.mode == "namespace":
            conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(f"{self.prefix}_{tenant}")))
        if tenant in self.tenants:
            return conn, table
        self._create_table(conn, table)
        if self.mode == "pool_rls" and not self.tenants:
            self._enable_rls(conn, table)
        self.tenants.add(tenant)
        return conn, table

    def _enable_rls(self, conn, table) -> None:
        conn.execute(sql.SQL("DO $$ BEGIN CREATE ROLE {} NOLOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
                     .format(sql.Identifier(APP_ROLE)))
        conn.execute(sql.SQL("GRANT SELECT ON {} TO {}").format(table, sql.Identifier(APP_ROLE)))
        conn.execute(sql.SQL("ALTER TABLE {} ENABLE ROW LEVEL SECURITY").format(table))
        conn.execute(sql.SQL(
            "CREATE POLICY {} ON {} FOR SELECT TO {} USING ("
            " tenant_id = current_setting('app.tenant_id', true)"
            " AND (coalesce(current_setting('app.abac', true), 'off') = 'off'"
            "      OR (('*' = ANY(departments) OR current_setting('app.department', true) = ANY(departments))"
            "          AND min_clearance <= current_setting('app.clearance', true)::int)))").format(
            sql.Identifier(f"{self.prefix}_tenant_policy"), table, sql.Identifier(APP_ROLE)))

    def _tables(self):
        # Each silo has its own "chunks" table. Consume before the LRU can evict its connection.
        for tenant in sorted(self.tenants):
            yield self._target(tenant)
            if self.mode in ("none", "pool", "pool_rls"):
                break

    def _index(self) -> None:
        if self.opts.get("ann") != "hnsw":
            return
        for i, (conn, table) in enumerate(self._tables()):
            conn.execute(sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops)").format(
                sql.Identifier(f"{self.prefix}_hnsw_{i}"), table))

    # ---- strategy interface ---------------------------------------------------------
    def ingest(self, chunks: list[Chunk], vecs: np.ndarray) -> None:
        if self.dim is None:
            self.dim = int(vecs.shape[1])
        by_t: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            by_t.setdefault(c.tenant_id, []).append(i)
        for t, ids in by_t.items():
            conn, table = self._ensure(t)
            with conn.cursor() as cur, cur.copy(sql.SQL(
                    "COPY {} (chunk_id, doc_id, tenant_id, text, departments, min_clearance, source, embedding)"
                    " FROM STDIN").format(table)) as cp:
                for i in ids:
                    c = chunks[i]
                    cp.write_row((c.chunk_id, c.doc_id, c.tenant_id, c.text, c.departments, c.min_clearance,
                                  c.source, _vec(vecs[i])))

    def finalize(self) -> None:
        """Build ANN indexes after all ingestion (called by the runner)."""
        self._index()
        for conn, table in self._tables():
            conn.execute(sql.SQL("ANALYZE {}").format(table))

    def retrieve(self, p: Principal, q: np.ndarray, k: int, request_tenant: str | None, abac: bool, *, explain=False):
        t = self.effective_tenant(p, request_tenant)
        if self.mode in ("namespace", "silo") and t not in self.tenants:
            return []
        conn, table = self._target(t)
        where, params = [], []
        if self.mode == "pool":
            where.append(sql.SQL("tenant_id = %s"))
            params.append(t)
        if abac and self.mode != "pool_rls":
            where.append(sql.SQL("('*' = ANY(departments) OR %s = ANY(departments)) AND min_clearance <= %s"))
            params += [p.department, p.clearance]
        clause = sql.SQL(" WHERE ") + sql.SQL(" AND ").join(where) if where else sql.SQL("")
        query = sql.SQL("SELECT chunk_id, doc_id, tenant_id, text, departments, min_clearance, source,"
                        " 1 - (embedding <=> %s::vector) AS score FROM {}{} ORDER BY embedding <=> %s::vector LIMIT %s"
                        ).format(table, clause)
        qv = _vec(q)
        with conn.transaction(), conn.cursor() as cur:
            if self.opts.get("ann") == "hnsw":
                cur.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(self.opts.get("ef_search", 40)),))
            if self.mode == "pool_rls":
                cur.execute(sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(APP_ROLE)))
                cur.execute("SELECT set_config('app.tenant_id', %s, true), set_config('app.abac', %s, true),"
                            " set_config('app.department', %s, true), set_config('app.clearance', %s, true)",
                            (t, "on" if abac else "off", p.department, str(p.clearance)))
            if explain:
                cur.execute(sql.SQL("EXPLAIN (ANALYZE, FORMAT JSON) ") + query, [qv, *params, qv, k])
                return cur.fetchone()[0][0]["Plan"]
            cur.execute(query, [qv, *params, qv, k])
            rows = cur.fetchall()
        return [(Chunk(r[0], r[1], r[2], r[3], list(r[4]), r[5], r[6], {}), float(r[7])) for r in rows]

    def nbytes(self) -> int:
        total = 0
        for conn, table in self._tables():
            total += conn.execute(sql.SQL("SELECT pg_total_relation_size({})").format(
                sql.Literal(table.as_string(conn)))).fetchone()[0]
        return int(total)

    def close(self) -> None:
        for c in self.conns.values():
            c.close()
        self.conns.clear()
        if self.mode in ("none", "pool", "pool_rls"):
            self.admin.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(f"{self.prefix}_chunks")))
        elif self.mode == "namespace":
            for t in self.tenants:
                self.admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(f"{self.prefix}_{t}")))
        for db in self.created_dbs:
            self.admin.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db)))
        self.admin.close()


class PgNone(PgStrategy):
    name, mode = "pg_none", "none"


class PgPool(PgStrategy):
    name, mode = "pg_pool", "pool"


class PgPoolRLS(PgStrategy):
    name, mode = "pg_pool_rls", "pool_rls"


class PgNamespace(PgStrategy):
    name, mode = "pg_namespace", "namespace"


class PgSilo(PgStrategy):
    name, mode = "pg_silo", "silo"


PG_STRATEGIES = {c.name: c for c in (PgNone, PgPool, PgPoolRLS, PgNamespace, PgSilo)}


def cleanup_leftovers() -> None:
    """Drops every object a crashed run left behind (names start with m + 8 hex digits)."""
    with psycopg.connect(_dsn(), autocommit=True) as c:
        for (db,) in c.execute("SELECT datname FROM pg_database WHERE datname ~ '^m[0-9a-f]{8}_'").fetchall():
            c.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db)))
        for (ns,) in c.execute("SELECT nspname FROM pg_namespace WHERE nspname ~ '^m[0-9a-f]{8}_'").fetchall():
            c.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(ns)))
        for (t,) in c.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
                              " AND tablename ~ '^m[0-9a-f]{8}_'").fetchall():
            c.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(t)))
    print("leftover lab objects dropped")


if __name__ == "__main__":
    cleanup_leftovers()
