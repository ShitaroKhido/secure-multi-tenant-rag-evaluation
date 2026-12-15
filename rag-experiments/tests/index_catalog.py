"""Supplementary check of the E6 index setup on a small fresh two-tenant fixture."""
import json
from pathlib import Path
from mtrag.stores import make_strategy
from mtrag.synthetic import generate
from mtrag.models import chunk_document
from mtrag.embed import HashEmbedder


def inspect():
    cfg=json.loads(Path("configs/experiments/e6_scale.json").read_text())
    assert cfg["backend_opts"]["ann"]=="hnsw"
    chunks=[c for d in generate(2,42,10)["docs"] for c in chunk_document(d)]
    vectors=HashEmbedder(384).embed([c.text for c in chunks])
    summary={}
    for name in cfg["isolation"]:
        store=make_strategy(name,"token",cfg["backend_opts"])
        try:
            store.ingest(chunks,vectors)
            store.finalize()
            counts=[]
            for conn,table in store._tables():
                count=conn.execute("""SELECT count(*) FROM pg_index i
                    JOIN pg_class c ON c.oid = i.indexrelid
                    JOIN pg_am a ON a.oid = c.relam
                    WHERE i.indrelid = %s::regclass AND a.amname='hnsw'
                    AND i.indisvalid AND i.indisready""",(table.as_string(conn),)).fetchone()[0]
                counts.append(count)
            assert counts==([1,1] if name in ("pg_silo","pg_namespace") else [1])
            summary[name]=counts
        finally:
            store.close()
    print(json.dumps(dict(backend_opts=cfg["backend_opts"],fixture_only=True,hnsw_per_relation=summary),indent=2))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    inspect()
