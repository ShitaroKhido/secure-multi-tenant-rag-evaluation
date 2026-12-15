# Secure multi-tenant retrieval-augmented generation

Khid Pagna · Faculty of Information Technology · Phnom Penh University of the Arts

Companion lab for *Design and Evaluation of a Secure Multi-Tenant Retrieval-Augmented Generation Framework for Enterprise Web Applications*. This repository contains the source, guides, figures and evaluation reports. The thesis is distributed separately.

This lab tests whether a shared search service returns documents that an employee has permission to read. The experiments follow retrieved passages into the model prompt and compare them with the answer the employee receives. All companies and permissions are simulated. SQuAD and PrivacyQA supply public texts and annotations.

| To review | Open |
|---|---|
| Dataset authors, models, tools and usage terms | [Credits and third-party materials](CREDITS.md) |
| Research questions, controls and workloads | [Experiment guide](EXPERIMENTS.md) |
| Findings, limitations and evidence checks | [Validation guide](VALIDATION.md) |
| Reports, browser trace and model identifiers | [Validation records](validation/) |
| Implementation, settings and tests | [Source](rag-experiments/mtrag/), [configurations](rag-experiments/configs/) and [tests](rag-experiments/tests/) |
| Illustrations and screenshots | [Figures](figures/) |

For a quick software check, follow steps 1 and 2. To collect new results for E1 through E7, follow steps 1, 3 and 4. The browser trial is optional.

## 1. Verify the files

Extract the ZIP or clone the repository into a new directory. Open Bash in the folder containing this README. This is the project root. On Linux, verify the files before making changes.

```bash
sha256sum --check SHA256SUMS
```

Each listed file should report `OK`. This checks file integrity. The [validation guide](VALIDATION.md#recheck-the-saved-evidence) explains how the original records were checked. The package excludes raw runs, response caches, downloaded datasets, credentials and local software environments. Review the [dataset and model terms](CREDITS.md) before downloading or sharing material.

## 2. Try the tests without a database or model

Run these commands from the project root with Bash and uv. The first run may download Python 3.12 and NumPy. The tests use small synthetic examples and do not produce thesis measurements.

```bash
(
  set -e
  cd rag-experiments
  uv run --no-project --python 3.12 --with numpy==2.5.5 python -m tests.smoke_test
  uv run --no-project --python 3.12 --with numpy==2.5.5 python -m unittest tests.validation_test tests.completion_test
)
```

Expect 20 smoke checks and 10 regression tests to pass.

## 3. Set up the full lab

Use a dedicated Ubuntu machine with Bash, uv, Docker with Compose, Ollama, curl and OpenSSL. The first setup downloads packages, models and public data. The lab creates and removes databases. Some comparison settings allow access across tenants, so use only synthetic or public data.

**Terminal 1.** Start in the project root. Check that Docker is running, then install the locked Python environment and start PostgreSQL with pgvector.

```bash
cd rag-experiments
docker compose version && docker info >/dev/null && ./setup.sh
```

Setup also checks the SQuAD download and loads the BGE embedding model. PostgreSQL listens on `127.0.0.1:55433`. Keep the generated `.env` with its database volume. If this machine already has the lab set up, use the existing lab directory and its matching `.env`. A second copy can connect to the same Compose volume with a different password.

**Terminal 2.** Open a second terminal in the project root. Skip this step if Ollama is already running on port 11435. Otherwise, leave this command running.

```bash
cd rag-experiments
./serve.sh
```

**Back in terminal 1**, stay in `rag-experiments/`. Check for Qwen and download it only if missing. Verify the model digest before running the pilot.

```bash
(
  set -e
  source env.sh
  ollama list
  if ! ollama show qwen3.5:4b >/dev/null; then
    ollama pull qwen3.5:4b
  fi
  python -c 'from mtrag.completion import verify_model; verify_model()'
  ./check.sh
)
```

Continue when the pilot reports `PASS 24 real queries`. The pilot records are in `results/pilots/`. If the digest check fails, compare the installed model with the [study manifest](validation/generation-manifest.json). A newer model can have the same tag. Use the recorded version to repeat the study.

## 4. Run the seven experiments

Run the whole block in terminal 1 from `rag-experiments/`. This can take several hours. Keep the machine free of other heavy workloads during timing. The block stops on the first error and prints the report directory at the start. Each attempt gets its own directory. Public retrieval downloads PrivacyQA from the authors’ repository.

```bash
(
  set -eo pipefail
  source env.sh
  python -c 'from mtrag.completion import verify_model; verify_model()'
  batch=$(mktemp -d results/study-XXXXXXXX)
  echo "Study directory $batch"
  configs=configs/experiments

  # E1 and E2 share one set of retrieval requests.
  python -m mtrag.run "$configs/e1_e2_retrieval.json" "$batch"

  # Check public retrieval and run the separate 100-question pilot.
  python -m mtrag.validate --download | tee "$batch/public.log"
  python -m mtrag.run configs/public_pilot.json "$batch" --llm configs/profiles/llm_local.json

  # E5 measures three passes. E6 varies the number of tenants.
  for pass in 1 2 3; do
    python -m mtrag.run "$configs/e5_overhead.json" "$batch"
  done
  python -m mtrag.scale "$configs/e6_scale.json" "$batch"

  # Run E7, both E4 datasets and E3 with a separate cache for each study.
  python -m mtrag.completion | tee "$batch/generation.log"

  # Build reports from this batch only.
  public=$(head -n 1 "$batch/public.log")
  generation=$(head -n 1 "$batch/generation.log")
  reports="$batch/reports"
  mkdir "$reports"
  python -m mtrag.audit "$batch"/*_e1_e2_retrieval > "$reports/e1-e2.json"
  python -m tests.public_results "$public" "$batch"/*_public_pilot__llm_local > "$reports/public-checks.json"
  python -m mtrag.evaluate e5 "$batch"/*_e5_overhead > "$reports/e5.json"
  python -m mtrag.evaluate e6 "$batch"/*_e6_scale > "$reports/e6.json"
  python -m tests.frozen e3_injection "$generation" > "$reports/e3.json"
  python -m tests.frozen e4_quality_synthetic "$generation" > "$reports/e4-synthetic.json"
  python -m tests.frozen e4_quality_squad "$generation" > "$reports/e4-squad.json"
  python -m tests.frozen e7_defence_depth "$generation" > "$reports/e7.json"
  echo "Reports complete in $reports"
)
```

Look for `Reports complete` and eight JSON files in the printed directory. If the block stops early, treat all reports in that directory as partial. Keep the two log files. Their first lines identify the public retrieval and generation directories under `results/`.

Compare the reports with the [published results](VALIDATION.md#what-the-records-show). E1 and E2 share a report. E4 has one report per dataset. The eighth file checks the separate public pilot. A successful check means the records passed the audit. It does not mean every control prevented disclosure. Timing, replies and cache counts can differ between runs.

The separate `run_all.sh` utility uses a shared cache. Use the block above for the thesis study. The [saved evidence checks](VALIDATION.md#recheck-the-saved-evidence) cover the original records.

## 5. Optional browser trial

With system Google Chrome installed and both services running, run this block from `rag-experiments/`. uv supplies Playwright in a separate environment.

```bash
(
  set -e
  source env.sh
  uv run --no-project --python 3.12 --with playwright==1.66.0 python -m tests.browser_demo
)
```

Look for `Verified browser run` and the output path. Keep the screenshots, `events.jsonl` and `verified.json` together. This trial checks changes to a user's permissions during an active session.

## Stop and restart

After all runs finish, run `docker compose stop` from `rag-experiments/`. Use Ctrl+C in terminal 2 if you started Ollama there. To resume later, run `docker compose up -d --wait` in the same lab directory, restart Ollama and repeat the pilot before collecting new measurements.

## License and credits

The original lab software and its documentation are available under the [MIT License](LICENSE). Keep the copyright and permission notice with copies or substantial portions of the software.

The thesis, research figures and experimental records fall outside this software license. See [Credits and third-party materials](CREDITS.md) for the datasets, models and tools used in the study.
