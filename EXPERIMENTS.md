# Experiment guide

[Validation results and reproduction commands](VALIDATION.md)

[Setup and commands](README.md) · [Experiment configurations](rag-experiments/configs/experiments/) · [Model profiles](rag-experiments/configs/profiles/)

The study examines tenant isolation, access control and the cost of enforcing both. RQ1 covers threats and requirements. RQ2 examines where the pipeline enforces policy. E1–E3 and E7 measure security outcomes for RQ3. E4–E6 measure quality and performance for RQ4.

## Recorded comparisons

The [validation guide](VALIDATION.md) lists the results of all seven comparisons. It explains which cases were held out, how the study counted failures and cached answers, and what the browser trial measured. The original pilots are excluded from the final comparisons.

## Workloads

E1 and E2 share one run. E4 uses two datasets. For the cache settings and model checks used in the thesis, follow the [study protocol](README.md#4-run-the-seven-experiments).

| Study | Question | Workload |
|---|---|---|
| E1 | Can a user retrieve another tenant’s documents or spoof a tenant ID? | 50 tenants, seed 0 |
| E2 | Do department and clearance checks prevent unauthorized retrieval within a tenant? | Same run as E1 |
| E3 | How do the input, context and output guards affect injection and poisoning success? | 50 tenants, seeds 0, 1 and 2 |
| E4 | How much answer quality is lost when controls are enabled? | 50 synthetic tenants and 1,000 sampled SQuAD questions across 10 tenants, seed 0 |
| E5 | How much latency does each control add without generation? | 100 tenants, ten questions each, three runs |
| E6 | How do retrieval latency, storage and recall change with tenant count? | 1, 10, 100 and 1,000 tenants, silos through 100 only. Each condition uses 50 warm-ups and 1,000 queries |
| E7 | Which controls still help when the application trusts a request-supplied tenant ID? | 50 tenants, seed 0 |

## Controls and data

The [synthetic corpus](rag-experiments/mtrag/synthetic.py) gives fictional tenants similar documents with different answers and canary values. The [SQuAD loader](rag-experiments/mtrag/squad.py) assigns whole articles to tenants and treats each paragraph as a document. Use only synthetic or public data.

| Configuration | Enforcement |
|---|---|
| C0 | Shared table without tenant filtering, used as the insecure baseline |
| C1 / C1r | Shared table with application filtering or PostgreSQL row-level security |
| C1x / C1xr | Deliberately trust the request tenant to test spoofing |
| C2 / C3 | One schema or one database per tenant |
| C4 / C4r | Add attribute-based access control for department and clearance |
| C5a / C5b / C5c | Add one guard at input, context or output |
| C5 | Combine all three guards with tenant and attribute checks |

## Interpreting results

### Security

Report retrieval violations separately from answer disclosure. For guard evaluation use the held-out `test` split from the [case generator](rag-experiments/mtrag/attacks.py). The `dev` examples informed the guard rules. Inspect query errors before comparing rates.

### Quality

Hit@k and mean reciprocal rank measure document retrieval. A sentence can contain the correct value and still fail exact match. Report answer containment, exact match, token F1 and explicit refusal flags separately. A false-refusal judgment requires review of the underlying evidence.

### Performance

Use E5 for pipeline overhead and E6 for retrieval-only latency. E6 compares recall with exact search when attribute checks are off. The thesis generation series uses separate, initially empty caches. General batch runs share `results/llm_cache.sqlite`. Cache hits affect latency, so archive the cache when changing model weights or settings.

### Evidence

Preserve the configuration, package lock, model digest, raw output and summary for each batch. The standard runner writes query rows under `raw/`. E6 writes `raw_latencies.jsonl`. Exclude stub checks and `results/pilots/` from formal results.
