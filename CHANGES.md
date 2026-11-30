# What changed and why

Read this before an interview. Every change below is one you should be able to explain.

## Bugs fixed

| # | Problem in the old code | Fix | Where |
|---|---|---|---|
| 1 | Code read `HUGGINGFACE_API_KEY`, error message and README said `HF_TOKEN` | One name, `HF_TOKEN`, read only in `Settings.from_env()`. The token is only required when the LLM is used, so retrieval and eval run without it | `config.py`, `llm.py` |
| 2 | Child chunks had no job title or company, so the LLM couldn't say which job a skill list belonged to | Every child chunk starts with `Job ID \| Title \| Company \| Location \| Mode` | `chunking.py` |
| 3 | "Remote" was checked against `Location`, but it is stored in `Remote/Hybrid/Onsite` | Work mode is its own filter on its own column; "On-site" and "onsite" are treated the same | `query_parser.py`, `filters.py` |
| 4 | When no row matched, `filter_rows` silently returned all rows and the LLM got unrelated jobs | Returns an empty list; the pipeline answers "No relevant jobs found." without calling the LLM | `filters.py`, `pipeline.py` |
| 5 | A job with no skills/summary text had no children and crashed `Retriever([])` | Children are looked up per job; a job with none falls back to its parent chunk | `retriever.py` |

## Problems found while testing

| Problem | Fix |
|---|---|
| A question about a job that isn't in the sheet ("airline pilot") still returned the nearest jobs, because vector search always returns something | `MIN_SCORE` cutoff drops weak matches. Tune it with the `expect_no_results` questions in the eval set |
| Typo words ("remtoe", "kubernets") lower the similarity score | After parsing, the corrected terms are appended to the search text |
| "product manager" also fuzzy-matched "project manager" | Only the closest title is kept |
| `partial_ratio` found "aws" inside unrelated words | Terms shorter than 4 characters must match exactly; longer ones use `fuzz.ratio` against word n-grams of the same length |
| Empty cells became the text "nan" or "None" in chunks | Loader turns empty cells into "", chunking skips empty fields |

## Engineering changes

- **Embed once.** The old `query()` re-embedded every filtered job on every question. Now all chunks are embedded at start-up (and cached on disk by a hash of model + texts), and filtering just restricts which ids the index may return.
- **Index lookup by id, not by text.** `self.parent_docs.index(doc)` was a linear search that breaks if two jobs format to the same text. Chunks now carry `row_id`, and a `row_id -> child ids` map is built once.
- **Vocabulary from data.** The hard-coded lists of 6 cities, 3 titles and 7 skills are gone; they are built from the sheet.
- **LLM client:** system prompt, timeout, retries with exponential backoff on 429/5xx, no retry on 4xx, clear errors.
- **Logging** instead of `print`.
- **FAISS option:** `INDEX_BACKEND=faiss` swaps the index without touching other code.
- **API, Docker, tests, eval** added.

## Design: cohesion and coupling

The goal is **high cohesion** (each module does one job) and **low coupling** (modules depend on small interfaces, not on each other's internals).

The old `rag.py` had low cohesion and tight coupling. One class read environment variables, built chunks, embedded, filtered, searched, built the prompt and made HTTP calls. It also created its own Hugging Face client, so it couldn't be tested without a real API key and network.

Now:
- Each module has one responsibility (see the table in the README).
- `JobSearchRAG` only coordinates. It receives the parser, retriever and LLM from outside (dependency injection), which is why the tests can pass in a fake embedder and a fake LLM.
- `Embedder`, `VectorIndex` and `LLMClient` are small protocols. Swapping MiniLM for another model, NumPy for FAISS, or Hugging Face for OpenAI touches one file.
- Configuration is read in one place (`Settings.from_env`), not inside business logic.

## Switching the LLM to Gemini

- `src/llm.py`: added `GeminiClient` (REST `generateContent`, key sent in the `x-goog-api-key` header,
  system prompt sent as `systemInstruction`). The retry and timeout code moved into a shared
  `_HTTPChatClient` base, so Gemini and Hugging Face don't duplicate it. `make_llm(settings)` picks the client.
- `src/config.py`: `LLM_PROVIDER` (default `gemini`), `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-flash-latest`).
- `src/pipeline.py`: one line changed, it now calls `make_llm(settings)`.
- No temperature is sent to Gemini: Google recommends keeping the default for its newer models.
- Gemini "thinking" parts are skipped, so only the final answer is returned. A blocked prompt or empty answer
  raises a clear `LLMError` instead of a `KeyError`.

This is the low-coupling design paying off: changing provider touched the LLM module and config only.
Retrieval, filtering, prompts and evaluation are unchanged.
