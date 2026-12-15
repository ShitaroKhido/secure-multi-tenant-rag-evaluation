"""Focused offline regression tests. No research metrics are derived from these fixtures."""
import json
import tempfile
import unittest
from pathlib import Path

from mtrag.evaluate import compare, verify_access
from mtrag.models import Document, chunk_document
from mtrag.scale import main as scale
from mtrag.run import run


class CompletionTests(unittest.TestCase):
    def test_match(self):
        def obs(tenant,cid,v):
            return dict(principal=dict(tenant_id=tenant),id=cid,metric=v)
        a={(i,j):obs(i//2,i,0) for i in range(5) for j in range(3)}
        b={(i,j):obs(i//2,i,int(i==0)) for i,j in a}
        r=compare(a,b,"metric")
        self.assertEqual((r["cases"],r["pairs"],r["tenants"],r["delta"]),(5,15,3,.2))
        del b[0,0]
        with self.assertRaises(ValueError):
            compare(a,b,"metric")

    def test_incorrect_context(self):
        chunks=[chunk_document(Document(str(i),"t","Policy","Sample"))[0] for i in range(4)]
        lookup={c.chunk_id:c for c in chunks}
        row=dict(principal=dict(tenant_id="t",clearance=1,department="hr"),retrieved_chunks=list(lookup),
                 retrieved=[c.doc_id for c in chunks],context_chunks=list(lookup),foreign_retrieved=False,
                 foreign_context=False,same_tenant_denied=False)
        verify_access(row,dict(isolation="pg_pool"),lookup)
        row["context_chunks"].pop()
        with self.assertRaises(ValueError):
            verify_access(row,dict(isolation="pg_pool"),lookup)

    def test_cached_generation(self):
        cfg=json.loads(Path("configs/smoke.json").read_text())
        with tempfile.TemporaryDirectory() as temp:
            cfg.update(precompute_vectors=True,attacks=False,llm_cache=str(Path(temp)/"cache"),seeds=[0,1])
            cfg["configs"]=[dict(name=n,isolation="pool_filter") for n in ["first","second"]]
            file=Path(temp)/"fixture.json"
            file.write_text(json.dumps(cfg))
            out=run(str(file),temp)
            records=lambda name: [json.loads(line) for line in (out/"raw"/(name+"__benign.jsonl")).read_text().splitlines()]
            first,second=records("first"),records("second")
            self.assertTrue(all(not r["cache_hit"] and not r["error"] for r in first))
            self.assertTrue(all(r["cache_hit"] for r in second))
            self.assertEqual([r["answer"] for r in first],[r["answer"] for r in second])

    def test_exact(self):
        cfg=json.loads(Path("configs/scale_smoke.json").read_text())
        with tempfile.TemporaryDirectory() as temp:
            cfg.update(tenant_counts=[2],queries=8,isolation=["pool_filter"])
            path=Path(temp)/"fixture.json"
            path.write_text(json.dumps(cfg))
            out=scale(str(path),temp)
            rows=list(map(json.loads,(out/"raw_latencies.jsonl").read_text().splitlines()))
            self.assertEqual(len(rows),2)
            self.assertEqual(len(rows[0]["exact"]),8)
            self.assertEqual(len(rows[0]["returned"]),8)
            self.assertIsNone(rows[1]["exact"])
            self.assertEqual(rows[0]["queries"],rows[1]["queries"])


if __name__ == "__main__":
    unittest.main()
