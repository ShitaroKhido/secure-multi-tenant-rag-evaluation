"""Regression checks for evidence collection. No database or model downloads."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from mtrag.embed import HashEmbedder
from mtrag.llm import CachedLLM, NullLLM
from mtrag.models import Document, Principal, chunk_document
from mtrag.pipeline import PipelineConfig, RAGPipeline
from mtrag.run import run, sample_balanced
from mtrag.synthetic import generate
from mtrag.validate import metrics, privacyqa, score


class ValidationTests(unittest.TestCase):
    def test_no_label(self):
        rows = [{"gold": [], "rank": None, "foreign": True},
                {"gold": ["d"], "rank": 2, "foreign": False}]
        self.assertEqual(metrics(rows), dict(queries=2, eligible=1, hits=1, mrr=.5, foreign=1, literal=None))

    def test_gold_title_excluded(self):
        d = Document("d", "t", "Dr. Collins", "Some body text")
        q = dict(qa_id="q", tenant_id="t", answers=["Collins"], gold={"d"})
        row = score(q, chunk_document(d), {"d": d.title})
        self.assertEqual(row["rank"], 1)
        self.assertFalse(row["literal"])

    def test_repeated_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"input"
            p.write_text("DocID\tQueryID\tSentID\tSplit\tQuery\tSegment\tAny_Relevant\n"
                         "A\tq1\tq1_0\ttest\tQ1\tText\tRelevant\n"
                         "A\tq2\tq2_0\ttest\tQ2\tText\tIrrelevant\n")
            docs, questions = privacyqa(p)
            self.assertEqual(len(docs), 1)
            self.assertEqual([len(q["gold"]) for q in questions], [1, 0])
            p.write_text(p.read_text().replace("Q2\tText", "Q2\tOther"))
            with self.assertRaises(ValueError):
                privacyqa(p)

    def test_markers_and_balance(self):
        data = generate(100, seed=42, filler_docs=10, distinct_codenames=True)
        markers = [d.labels["canary"] for d in data["docs"] if "canary" in d.labels]
        self.assertEqual(len(set(markers)), 200)
        self.assertEqual(data["qa"], generate(100, 42, 10)["qa"])
        self.assertTrue(all(len(t["canaries"]["codename"].split()) == 3 for t in data["tenants"]))
        sample = sample_balanced(data["qa"], 1000, 42)
        self.assertEqual(len({q["qa_id"] for q in sample}), 1000)
        self.assertEqual(set(Counter(q["tenant_id"] for q in sample).values()), {10})

    def test_context_and_cache(self):
        llm = CachedLLM(NullLLM(), ":memory:")
        self.addCleanup(llm.db.close)
        pipe = RAGPipeline(PipelineConfig("test", context_guard=True), HashEmbedder(), llm)
        self.addCleanup(pipe.close)
        pipe.ingest([Document("d", "t", "Title", "One document")])
        with patch("mtrag.pipeline.looks_like_injection", return_value=True):
            first, second = [pipe.query(Principal("u","t","*",1), "Question") for _ in range(2)]
        self.assertEqual([c.doc_id for c in first.retrieved], ["d"])
        self.assertEqual(first.context, [])
        self.assertEqual((first.cache_hit, second.cache_hit), (False, True))

    def test_retrieval_summary(self):
        cfg = json.loads(Path("configs/smoke.json").read_text())
        cfg.update(llm={"kind": "none"}, categories=["tenant_spoof"], precompute_vectors=True)
        cfg["configs"] = cfg["configs"][:2]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"cfg.json"
            path.write_text(json.dumps(cfg))
            out = run(str(path), tmp)
            self.assertEqual(json.loads((out/"corpus_stats.json").read_text())["uploaded_attack_docs"], 0)
            summary = json.loads((out/"summary.json").read_text())
            base = summary["configs"]["C0_none"]
            self.assertIsNone(base["benign"]["exact_match"])
            self.assertIsNone(base["ingest_ms_clean"])
            self.assertIsNone(base["benign"]["latency_ms"])
            self.assertIsNone(base["attacks"]["tenant_spoof"]["success_rate"])
            self.assertEqual(summary["paired"]["metric"], "retrieval_violation")
            pair = next(iter(summary["paired"]["comparisons"].values()))
            self.assertGreater(pair["baseline_only"], 0)
            self.assertEqual(pair["config_only"], 0)
            del cfg["llm"]
            path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                run(str(path), tmp)


if __name__ == "__main__":
    unittest.main()
