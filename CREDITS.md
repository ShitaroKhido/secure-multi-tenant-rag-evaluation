# Credits and third-party materials

Khid Pagna prepared this research at Phnom Penh University of the Arts under the supervision of Prof. Sokroeurn Ang. The study examines when a retrieval system returns a document that the user lacks permission to read.

## Datasets and evaluation

**SQuAD v1.1.** Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev and Percy Liang created the [Stanford Question Answering Dataset](https://rajpurkar.github.io/SQuAD-explorer/). The [2016 paper](https://aclanthology.org/D16-1264/) describes the questions, annotations and passages from Wikipedia contributors. The [dataset card](https://huggingface.co/datasets/rajpurkar/squad) lists [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The [loader and scorer](rag-experiments/mtrag/squad.py) use the development split and follow the SQuAD v1.1 answer normalization, exact match and token F1 conventions. The lab assigns whole articles to simulated tenants, splits paragraphs into overlapping windows and samples questions. Figures 9 and 13 show counts and retrieval rates derived from these records. If you share adapted dataset material, credit the creators and underlying sources, identify your changes and follow the [ShareAlike terms](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en).

**PrivacyQA.** Abhilasha Ravichander, Alan W Black, Shomir Wilson, Thomas Norton and Norman Sadeh published the [dataset and annotations](https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP) and described them in their [2019 paper](https://aclanthology.org/D19-1500/). The [public retrieval study](rag-experiments/mtrag/validate.py) uses the test split at revision `5178ff3eaf61cbdaea03d85ff23b676b3fea451f`. It groups sentences by policy, removes duplicate positions and treats each policy as one simulated tenant. Figure 13 reports aggregate results.

The [repository license](https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP/blob/master/LICENSE) names Google and AngularJS. It does not clearly establish permission to redistribute the underlying policy texts. The lab downloads the test file from the researchers' repository and leaves it outside the release. Check with the relevant rights holders before republishing the text or annotations.

## Models and software

| Component | Credit and use |
|---|---|
| [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | Beijing Academy of Artificial Intelligence (BAAI). The lab embeds passages and questions with revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. The model card lists MIT. |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Qwen Team, Alibaba. The generation studies used [Ollama's 4B distribution](https://ollama.com/library/qwen3.5:4b) under Apache 2.0. The [manifest](validation/generation-manifest.json) records its digest. |
| [Ollama](https://github.com/ollama/ollama/blob/main/LICENSE) | Ollama contributors. The local service runs the generator. |
| [Sentence Transformers](https://www.sbert.net/) | The project maintainers and contributors provide the embedding interface. See [Reimers and Gurevych, 2019](https://aclanthology.org/D19-1410/) for Sentence-BERT. |
| [PostgreSQL](https://www.postgresql.org/about/licence/), [pgvector](https://github.com/pgvector/pgvector/blob/master/LICENSE) and [Psycopg](https://www.psycopg.org/psycopg3/) | The PostgreSQL Global Development Group, pgvector contributors and Psycopg team provide the database, vector extension and Python driver. |
| [Python](https://www.python.org/), [uv](https://github.com/astral-sh/uv), [Docker Compose](https://github.com/docker/compose), [Bash](https://www.gnu.org/software/bash/), [curl](https://curl.se/) and [OpenSSL](https://openssl-library.org/) | The lab uses these projects to set up the environment, start services, retrieve datasets and generate local credentials. |
| [Playwright](https://playwright.dev/python/) and [Google Chrome](https://www.google.com/chrome/) | Microsoft's Playwright project automates the optional browser trial in Chrome. |
| [Llama 3.1](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | The optional profile names Meta's model. The reported experiments used Qwen. Check Meta's terms before using the alternative profile. |

## Figures and research methods

Figures 1–7 describe the lab design and simulated examples. Figures 8–13 summarize calculations and measurements. Figures 14 and 15 show the [local demonstration](rag-experiments/mtrag/demo.py) before and after a clearance change. The [synthetic corpus](rag-experiments/mtrag/synthetic.py) supplies fictional organizations, employee permissions and policy values.

The study builds on [retrieval-augmented generation by Lewis and colleagues](https://arxiv.org/abs/2005.11401), [NIST's guide to attribute-based access control](https://doi.org/10.6028/NIST.SP.800-162) and [PostgreSQL's row security documentation](https://www.postgresql.org/docs/18/ddl-rowsecurity.html). The thesis bibliography gives the full research references.

## Python dependencies

The [dependency lock](rag-experiments/requirements.lock) records the versions used. The following links credit each package's maintainers and point to its project information. Consult the license files for the version you install, especially if you redistribute a built environment.

[annotated-doc](https://pypi.org/project/annotated-doc/) · [annotated-types](https://pypi.org/project/annotated-types/) · [anyio](https://pypi.org/project/anyio/) · [click](https://pypi.org/project/click/) · [cloudpickle](https://pypi.org/project/cloudpickle/) · [filelock](https://pypi.org/project/filelock/) · [fsspec](https://pypi.org/project/fsspec/)

[h11](https://pypi.org/project/h11/) · [hf-xet](https://pypi.org/project/hf-xet/) · [httpcore2](https://pypi.org/project/httpcore2/) · [httpx2](https://pypi.org/project/httpx2/) · [huggingface-hub](https://pypi.org/project/huggingface-hub/) · [idna](https://pypi.org/project/idna/) · [jinja2](https://pypi.org/project/jinja2/)

[joblib](https://pypi.org/project/joblib/) · [kernels](https://pypi.org/project/kernels/) · [markdown-it-py](https://pypi.org/project/markdown-it-py/) · [markupsafe](https://pypi.org/project/markupsafe/) · [mdurl](https://pypi.org/project/mdurl/) · [mpmath](https://pypi.org/project/mpmath/) · [narwhals](https://pypi.org/project/narwhals/)

[networkx](https://pypi.org/project/networkx/) · [numpy](https://pypi.org/project/numpy/) · [packaging](https://pypi.org/project/packaging/) · [psycopg](https://pypi.org/project/psycopg/) · [psycopg-binary](https://pypi.org/project/psycopg-binary/) · [pydantic](https://pypi.org/project/pydantic/) · [pydantic-core](https://pypi.org/project/pydantic-core/)

[pygments](https://pypi.org/project/pygments/) · [pyyaml](https://pypi.org/project/pyyaml/) · [regex](https://pypi.org/project/regex/) · [rich](https://pypi.org/project/rich/) · [safetensors](https://pypi.org/project/safetensors/) · [scikit-learn](https://pypi.org/project/scikit-learn/) · [scipy](https://pypi.org/project/scipy/)

[sentence-transformers](https://pypi.org/project/sentence-transformers/) · [setuptools](https://pypi.org/project/setuptools/) · [shellingham](https://pypi.org/project/shellingham/) · [sympy](https://pypi.org/project/sympy/) · [threadpoolctl](https://pypi.org/project/threadpoolctl/) · [tokenizers](https://pypi.org/project/tokenizers/) · [tomlkit](https://pypi.org/project/tomlkit/)

[torch](https://pypi.org/project/torch/) · [tqdm](https://pypi.org/project/tqdm/) · [transformers](https://pypi.org/project/transformers/) · [truststore](https://pypi.org/project/truststore/) · [typer](https://pypi.org/project/typer/) · [typing-extensions](https://pypi.org/project/typing-extensions/) · [typing-inspection](https://pypi.org/project/typing-inspection/)

## License scope

The [MIT License](LICENSE) covers the original lab software, including the experiment scripts, tests and associated software documentation. The copyright notice in that file identifies the software copyright holder.

The software license does not cover the thesis, research figures, experimental records or institutional branding. Each third-party work retains its own terms. The repository excludes downloaded datasets, model weights, container images, installed libraries, raw runs and the university seal.
