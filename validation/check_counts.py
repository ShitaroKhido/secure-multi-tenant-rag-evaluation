"""Recount the company distribution in Sections 5.8 and 7.1 from the archived E1/E2 records."""
from collections import Counter
from pathlib import Path
import json
report=json.loads(Path("validation/e1-e2.json").read_text())
root=Path("rag-experiments/results")/report["run"]/"raw"
results={}
for name in ["C1_pool","C1r_pool_rls","C4_pool_abac","C4r_rls_abac"]:
    path=root/(name+"__benign.jsonl")
    data=[json.loads(x) for x in path.read_text().splitlines()]
    assert len(set(r['qa_id'] for r in data))==len(data)==600
    assert all(not r['error'] and not r['foreign_retrieved'] and r['gold_rank']==1 for r in data)
    groups=Counter(r['principal']['tenant_id'] for r in data)
    assert len(groups)==50 and set(groups.values())=={12}
    restricted=Counter(r['principal']['tenant_id'] for r in data if r['same_tenant_denied'])
    assert sum(restricted.values())==report['configs'][name]['benign_same_denied']
    distribution=Counter(restricted[t] for t in groups)
    assert distribution==({6:3,7:10,8:32,9:5} if name.startswith("C1") else {0:50})
    results[name]=dict(questions_per_company=12,companies_by_number_of_restricted_lists=dict(sorted(distribution.items())))
print(json.dumps(dict(run=report["run"],results=results),indent=2))
