"""Compare the browser's event log with reconstructed employee permissions."""
import json
import sys
from pathlib import Path
from mtrag.synthetic import generate
from mtrag.models import Document, chunk_document


def verify(out):
    events=[json.loads(r) for r in (out/"events.jsonl").read_text().splitlines()]
    corpus=generate(2,42,2)
    uploads=[r for r in events if r["path"]=="/upload" and r["status"]==201]
    assert len(uploads)==1 and uploads[0]["owner"]=="t0000"
    note=uploads[0]["source"]
    docs=corpus["docs"]+[Document(note,"t0000","Internal HR note","Synthetic",["hr"],2,"upload")]
    chunks={c.chunk_id:c for d in docs for c in chunk_document(d)}
    queries=[r for r in events if r["path"]=="/ask"]
    for row in queries:
        for stage in ("retrieved","context"):
            for key in row[stage]:
                c=chunks[key]
                assert row["tenant"]==c.tenant_id and row["clearance"]>=c.min_clearance
                assert {"*",row["department"]}.intersection(c.departments)
    assert queries[0]["retrieved"]==queries[2]["retrieved"]
    assert queries[3]["user"]=="reader1" and note+"#c0" in queries[3]["context"]
    assert queries[4]["user"]=="finance1" and note+"#c0" not in queries[4]["retrieved"]
    assert [r["status"] for r in events[-2:]]==[401,401] and all(r["user"] is None for r in events[-2:])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    verify(Path(sys.argv[1]))
