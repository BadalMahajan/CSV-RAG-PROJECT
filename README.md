# Job Search RAG over CSV / Excel

Ask questions about a spreadsheet of job postings in plain English, typos included:

```
python main.py "Find remtoe prodct manager jobs with kubernets experience"

# example output (IDs and companies depend on your sheet)

Filters: {'work_modes': ['remote'], 'titles': ['product manager'], 'skills': ['kubernetes']}

- J-014 | Product Manager | Acme Cloud: needs Kubernetes, Docker and AWS for a remote platform team
```

## How it works

```
question
  -> QueryParser      fuzzy-match work mode, location, title, skills (vocabulary built from the data)
  -> filter_rows      keep rows that satisfy every filter (empty result = "no jobs found", no LLM call)
  -> retriever        1. rank whole jobs (parent chunks) inside the filtered rows
                      2. pick the best evidence chunks (skills, summary, responsibilities) per job
  -> drop weak hits   jobs below MIN_SCORE are removed, so unrelated questions return nothing
  -> LLM              answers only from the retrieved jobs, citing Job IDs
```

Embeddings are computed once at start-up and cached in `.cache/`, so queries only embed the question.

| Module | Responsibility |
|---|---|
| `src/loader.py` | Read CSV/XLSX, clean empty cells, check required columns |
| `src/schema.py` | Column names in one place |
| `src/chunking.py` | Parent and child chunks; every child carries the job header |
| `src/embeddings.py` | Sentence-Transformers embedder and the on-disk embedding cache |
| `src/vector_index.py` | NumPy (default) or FAISS index, both support restricting to allowed ids |
| `src/query_parser.py` | Extract filters from the question |
| `src/filters.py` | Apply filters to rows |
| `src/retriever.py` | Two-level parent/child retrieval |
| `src/prompts.py` | System and user prompts |
| `src/llm.py` | Gemini and Hugging Face clients behind one interface, with timeout and retries |
| `src/pipeline.py` | Wires the steps together |

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env              # then put your Gemini key in GEMINI_API_KEY
```

## Choosing the LLM

The default is Google Gemini (`LLM_PROVIDER=gemini`), using a free key from https://aistudio.google.com/apikey.
Set `LLM_PROVIDER=huggingface` and `HF_TOKEN` to use Hugging Face instead. Nothing else changes:
the pipeline only knows the `LLMClient` interface.

## Run

```bash
python main.py "hybrid python django jobs in pune"
python main.py "data analyst roles" --retrieval-only      # no LLM call, shows scores
uvicorn api:app --reload                                   # API docs at http://127.0.0.1:8000/docs
```

Docker:

```bash
docker build -t job-rag .
docker run -p 8000:8000 --env-file .env job-rag
```

## Evaluation

`eval/eval_set.json` holds hand-labelled questions with the Job IDs that should come back.
The script runs each question with and without metadata filtering:

```bash
python -m eval.run_eval --show-details
```

| Setup | hit@3 | MRR | no-match accuracy |
|---|---|---|---|
| Semantic only | _fill in_ | _fill in_ | _fill in_ |
| Filters + semantic | _fill in_ | _fill in_ | _fill in_ |

## Tests

```bash
pytest
```

The tests use a small fake embedder and a fake LLM, so they run offline in under a second.

## Limitations and next steps

- Within one filter type, any value may match (a job with Python *or* Django passes a "python django" query). Requiring all skills is stricter but returns fewer results.
- `MIN_SCORE` depends on the embedding model; re-tune it with the eval set if you change models.
- The filter vocabulary is exact values from the sheet; synonyms like "k8s" for Kubernetes are not handled yet.
