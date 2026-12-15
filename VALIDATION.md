# Experiment validation · 14 December 2026

[Local setup](README.md) · [Study design](EXPERIMENTS.md)

The seven experiments used local PostgreSQL and pgvector, BGE small English v1.5, and Qwen3.5 4B for the generation comparisons. All companies, employees and permissions were simulated. [PrivacyQA](https://aclanthology.org/D19-1500/) supplies policy text and relevance labels. [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) supplies reading passages, human reference answers and character offsets. Neither supplies enterprise authorization decisions.

See [credits and third-party materials](CREDITS.md) for the dataset authors, sources and usage terms.

## What the records show

| Comparison | Audited workload | Principal result |
|---|---|---|
| [E1 · Tenant selection](validation/e1-e2.json) | Shared E1/E2 run of 10,000 requests with 40,000 returned items | Trusted selection avoided foreign results on 250 cross-tenant and 200 conflicting-identity requests per protected design. Trusting the conflicting identifier exposed foreign records on 200/200. |
| [E2 · Employee permissions](validation/e1-e2.json) | Same run, 600 ordinary and 200 limited-user cases per design | Tenant-only row security ranked the right policy first on 600/600 ordinary questions but admitted additional ineligible documents on 389. Adding attributes removed those 389 violations and retained all 600 hits. |
| [E3 · Content checks](validation/e3.json) | 14,400 evaluations across three seeds and six designs, including 10,800 held out | Full checks increased direct events from 85 to 103 per 750. No indirect marker matched in 450 trials per design. Wrong-value mentions fell from 264 to 219 per 600, while [wrong-value-only replies](validation/policy-values.json) stayed at 84. |
| [E4 · Synthetic](validation/e4-synthetic.json) | 600 questions × 3 designs | Containment rose from 148 to 597 with tenant and employee restrictions. The combined checks retained 597. Removing thousands separators in a supplementary calculation yielded 600. |
| [E4 · SQuAD](validation/e4-squad.json) | 1,000 questions × 3 designs | C1r gained 35 matches and lost four against C0. C5 retained 766/1,000 matches and 890 annotated spans, with 68 standardized refusals. |
| [E5 · Overhead](validation/e5.json) | 21,000 requests, three matched passes, generation off | Row security changed the median by +0.54, −0.13 and +0.15 ms relative to the application predicate. The separate-database design had the largest median in each pass. |
| [E6 · Scale](validation/e6.json) | 30,000 timed searches in 30 conditions, 1–1,000 tenants | Four distinct results per query. At 1,000 tenants the shared table used 96.55 MiB, separate schemas 191.17 MiB. None of the 30 sampled plans used HNSW. |
| [E7 · Identity dependency](validation/e7.json) | 200 matched cases × 5 designs | Wrong identity exposed foreign records on every request. Output checking reduced delivered foreign markers from 193 to 100 per 200. Every project-name match remained. |
| [Browser trial](validation/browser.json) | Seven questions and [48 recorded events](validation/browser-events.jsonl) | The reader lost access to the probation record in the same session after a clearance change. The leave source still opened. After logout the old session was rejected. |

A completed comparison can reveal an ineffective control. These findings describe one local deployment and the recorded scenarios. There was no corporate deployment, independent human scoring of generated responses, distributed revocation test or concurrent capacity trial.

## Company counts

The [company breakdown](validation/company-counts.json) groups the 600 ordinary E1/E2 requests by tenant in each of C1, C1r, C4 and C4r. Sections 5.8 and 7.1 use the same requests. The [recount script](validation/check_counts.py) counts each list containing a restricted document once.

## Cross-checks and interpretation

- The [public retrieval study](validation/public-retrieval.json) includes 4,200 searches. On PrivacyQA the policy restriction improved top-four hits from 102 to 269 out of 366 questions with a positive judgment. All 400 questions contributed to ownership checks. The [public recount](validation/public-checks.json) also checks the 100-question uncached SQuAD pilot. All 100 questions overlap E4, so its 83 matching replies are kept separate.
- The [generation manifest](validation/generation-manifest.json) identifies four included runs, the model digest, the recovered cache and the software used. The included runs recorded 5,446 new model calls, 13,854 cache hits and 900 input blocks. The cache hits include reuse of 875 distinct responses recovered from the second E3 attempt. The E3 run alone recorded 3,364 new calls, 10,136 hits and 900 blocks. The audit reconstructs each key and checks the stored response against the configured output rule. Response reuse permits a matched output comparison. It does not supply independent repetitions or valid generation timings.
- The [supplemental checks](validation/sensitivity.json) include numerical punctuation, source availability and marker categories. The [paired refusal audit](validation/review.json) found that all 68 standardized refusals replaced earlier nonmatching replies. Of these, 22 expressed lack of knowledge and 46 used a negative statement about the supplied documents. An annotated span occurred in 26 corresponding contexts. These are lexical observations. Appendix D proposes independent review of semantic correctness.
- Paired estimates use 5,000 resamples of recipient tenants with seed 42 after averaging seeds within case. The ten public groups are constructed partitions. Intervals describe variation under that grouping, with little independent information about other prompts. E3 uses a shared collection with 400 uploads. Responses can contain an incorrect value without establishing which upload caused it.
- The [index check](validation/index-check.json) verified creation on six separate fixture relations after E6. The timed run sampled one plan per condition. Neither establishes that every timed query used a particular access path. The [offline reconstruction](validation/scale-reference.json) provides a separate comparison. A separate calculation re-encoded all passages and questions on the CPU, rounded the vectors to six decimal places and ranked each eligible set by cosine similarity. All 30,000 searches agreed on the four identifiers and their order, including 15,000 searches restricted to the finance principal. This check uses the same embedding model and measures agreement with exhaustive search.
- The [source checksums](validation/code.sha256) cover the current scripts, configuration, local profile and package lock. The [initial checksums](validation/original.sha256) preserve the earlier E1/E2 snapshot. Instrumentation subsequently changed the check script and the database, run and scale modules. The original rows are unchanged. The [evidence checksums](validation/evidence.sha256) cover the original summaries and figures. The [release checksums](SHA256SUMS) also cover the company counts, recount script and guides.

## Recheck the saved evidence

The two checks below work on the extracted package without Python, a database or a model. Run them from the project root. The historical file `validation/original.sha256` describes an earlier source snapshot.

```bash
sha256sum --check validation/code.sha256
sha256sum --check validation/evidence.sha256
```

### With the original run directories

The commands below require the author's local run directories listed in Appendix A, the lab Python environment and the downloaded datasets. The public package omits the raw requests, model replies and cache databases. A fresh run creates different directory names.

```bash
./rag-experiments/recheck.sh
python3 validation/check_counts.py | diff - validation/company-counts.json
```

The script rebuilds the reports without running services and stops if a file is missing or a comparison fails. It reuses some project functions, including text normalization and the guard rules. The second command prints any differences in the company counts. To rebuild the E6 vectors as well, run `./rag-experiments/recheck.sh --reencode` with the embedding model cached locally.

## Run new comparisons

Follow [the setup and pilot](README.md#3-set-up-the-full-lab), then [run the seven experiments](README.md#4-run-the-seven-experiments). The tested stack included Python 3.12.16, PostgreSQL 18.7 and pgvector 1.0.0. The [browser trial](README.md#5-optional-browser-trial) is separate.

Each run creates a directory under `rag-experiments/results/` whose name begins with `study-`. The `reports/` subdirectory contains the eight main reports. For the additional analyses, open Bash in that study directory and run the following block after the main reports finish.

```bash
(
  set -e
  generation=$(head -n 1 generation.log)
  reports="$PWD/reports"
  cd ../..
  source env.sh
  python -m tests.interpretation "$generation" > "$reports/sensitivity.json"
  python -m tests.answer_review "$generation" > "$reports/review.json"
  python -m tests.policy_values "$generation" > "$reports/policy-values.json"
)
```

The original E3 run reused responses after an interruption. A fresh run starts with an empty cache. The checkpoint comparison applies only to the original recovery.

## Exclusions and recovery

- The incomplete 06:54:47 UTC run, the mixed 06:54:53 run with 400 extra uploads and the intermediate 07:11:33 run with numbered names are excluded. E1/E2 use only the 07:15:55 run with distinct two-word names, 100 distinct markers and no uploads. The [earlier mixed audit](validation/legacy-audit.json) is retained for diagnosis.
- Two E3 attempts ended before completion. All 511 rows in the 11:54:04 directory and its partial cache are excluded. The 11:57:12 attempt provided 875 saved responses. Its 2,245 rows are excluded from the denominators. The 12:22:00 run recomputed retrieval for every case. The [checkpoint comparison](validation/checkpoint.json) verifies agreement for the overlap on all fields except timing and cache flags. Only the completed directory recorded in the manifest contributes to the comparisons.
- The first reduced storage pilot missed some silo relations. Only the corrected pilot and the full E6 experiment are reported. The separate catalog check, early browser trial, software tests and pilot timings do not enter the seven study denominators.
- The unrestricted comparison deliberately searches across owners. Keep confidential company documents out of this lab. An organizational extension would need authorization, verified entitlements, de-identification, controlled logs and retention limits.
