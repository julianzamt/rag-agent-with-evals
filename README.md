# RAG agent with evals

A RAG agent in Python that answers only from a corpus, cites the chunks it used, and declines
when the evidence is not there. It ships with an evaluation suite that measures retrieval,
faithfulness, abstention, cost and latency, and shows which stage failed.

The current corpus is the MDN JavaScript Guide (702 chunks). The code is corpus-agnostic:
everything specific to it lives in [corpus/](corpus/README.md).

Built as the capstone project for ITBA's AI agent development course.

## Results

| Measure | Result |
|---|---|
| Unanswerable questions declined | **13 of 13** (6 by the threshold, 7 by the model) |
| Answerable questions answered | **31 of 32** (one fails in retrieval) |
| Retrieval at `k` 5 | hit rate **0.969**, recall **0.917**, MRR **0.885** |
| Faithfulness (LLM judge, 32 answers) | **5.00 / 5** |
| Relevance (LLM judge, 32 answers) | **4.97 / 5** |
| Latency per question | median **3.28 s**, mean 3.16 s, max 5.03 s |
| Tokens per question | about 1,547 in, 57 out |

Answers measured on 2026-12-31 and retrieval on 2026-12-30, with the committed config, `voyage-4`
embeddings and `gemini-3.5-flash-lite`. One run on a small set (45 questions): indicative only.

**Known limits**

- **One question still fails in retrieval** ("What does the import() expression return?"): no
  relevant chunk reaches the top 5. The model only says the evidence does not cover it, so it
  counts as a miss here. `d-retrieval judge` does score it, because the reply is not the exact
  abstention phrase: that is why the judge covers 32 answers.
- **The judge is the same model that wrote the answers**, so its scores may be generous: it gave
  that answer 5 / 5 on both criteria.

### Fixing over-abstention

The first version declined 5 answerable questions with a relevant chunk in the prompt: all 3
`false_premise` and 2 of the 3 `partial` ones. The system prompt told the model to abstain unless
the evidence fully answered the question. Now it answers the part that is covered, says what is
missing, and corrects false premises.

| Measure | Before | After |
|---|--:|--:|
| Answerable questions answered | 26 of 32 | 31 of 32 (one fails in retrieval) |
| Failures by stage (retrieval / context / generation) | 1 / 0 / 5 | 1 / 0 / 0 |
| Unanswerable questions declined | 13 of 13 | 13 of 13 |
| Faithfulness | 5.00 (26 answers) | 5.00 (32 answers) |
| Relevance | 4.92 (26 answers) | 4.97 (32 answers) |
| Tokens per question, in / out | 1,530 / 42 | 1,547 / 57 |
| Latency, median / mean / max | 1.92 / 2.23 / 11.57 s | 3.28 / 3.16 / 5.03 s |

Median latency went up. The answers are longer, but the runs were on different days, so the cause
is not isolated. The dataset did not change, but the fix targeted failures seen in it, so these
numbers may not generalize.

<details>
<summary>Retrieval by k</summary>

| k | hit rate | recall | precision | MRR |
|--:|--:|--:|--:|--:|
| 1 | 0.812 | 0.596 | 0.812 | 0.812 |
| 3 | 0.969 | 0.849 | 0.438 | 0.885 |
| **5** | **0.969** | **0.917** | **0.294** | **0.885** |
| 10 | 0.969 | 0.969 | 0.163 | 0.885 |

Most questions have only one or two relevant chunks, so precision falls as `k` grows. At `k` 5,
recall is lowest for `multi_chunk` questions (0.708, 4 cases).

</details>

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve top k]
    R --> T{Within max distance?}
    T -- none --> N[No evidence<br/>no LLM call]
    T -- yes --> P[Fit into prompt budget]
    P --> L[LLM answers<br/>from evidence only]
    L -- insufficient --> A[Abstain]
    L -- answered --> C[Check citations]
```

- **Two chances to say no:** a distance threshold before the LLM call, and the model itself after it.
- **Checked citations:** a citation to a chunk the model was never given is flagged in the log.
- **Interchangeable providers:** Google, Bedrock, Anthropic, OpenAI and Ollama for answers; Google,
  OpenAI, Ollama and Voyage for embeddings.
- **Offline tests:** they fake the LLM and embedding providers, so they need no API keys.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .        # re-run after adding a command
cp .env.example .env              # set LLM_PROVIDER, EMBEDDING_PROVIDER and credentials
```

- `LLM_PROVIDER`: `google`, `bedrock`, `anthropic`, `openai` or `ollama`.
- `EMBEDDING_PROVIDER`: `google` (default), `openai`, `ollama` or `voyage` (embeddings only).

## Ask (RAG)

```bash
ask "What is a closure in JavaScript?"
ask --query-variants 3 "How do I loop over my own object?"   # also search N LLM rephrasings
```

For each question: retrieve the top `-k` chunks → drop those beyond `--max-distance` (none
left → "no sufficient evidence", no LLM call) → fit them into `--max-prompt-chars` → answer
only from the evidence with `[n]` citations, or abstain → check the citations.

Each question is appended to `data/rag_log.jsonl` (`--log FILE`, `--no-log`) with retrieved,
in-context and cited chunks and an `outcome`: `answered`, `abstained` or `no_evidence`.
Filters (`--filter`, `--document-id`, `--contains`) work as in `retrieve`.

## Build and inspect the index

```bash
chunk corpus/clean                        # chunking report → corpus/clean.chunks.txt, no API calls
ingest corpus/clean                       # chunk, embed and upsert into ChromaDB
retrieve "closures in loops" -k 5         # show matches with distance, id, metadata, text
retrieve --chunk-id Web/JavaScript/Guide/Closures-000-3f89c664
python scripts/clean_mdn_corpus.py        # regenerate corpus/clean/ from corpus/raw/
```

- After changing a cleaning or chunking rule: clean → `chunk` (commit the report) → `ingest`
  → re-check the eval datasets.
- A collection records its embedding provider and model; ingesting with another one fails,
  so use a new `--collection`.
- `retrieve` filters: `--filter KEY[:OP]=VALUE` (`eq`, `ne`, `in`, `nin`, `gt`, `gte`, `lt`,
  `lte`; repeatable), `--section`, `--document-id`, `--contains`, `--regex`, `--max-distance`.
- Plain-text input: `--strategy paragraphs` or `--strategy characters --chunk-size N --overlap N`.

## Evaluate

Questions come from `eval_dataset` in the config (the full set), except for `judge`, which
defaults to the smaller `judge_dataset` (`corpus/tests/eval5.json`) because it adds an LLM call
per answer. `--dataset FILE` overrides either, e.g. `d-retrieval judge --dataset
corpus/tests/clean.eval.json` to judge the full set.

```bash
d-retrieval check "What is a closure?" Web/JavaScript/Guide/Closures-000-3f89c664
d-retrieval metrics -k 1 3 5     # hit rate, recall, precision, MRR, overall and by kind (no LLM)
d-retrieval metrics --only-failures   # only cases missing a relevant chunk, and must-not-answer
                                      # cases within --max-distance; -v lists all, with distances
d-retrieval stages -v             # first failing stage: retrieval, context or generation
d-retrieval judge                 # faithfulness and relevance 1–5, scored by an LLM (small set)
d-retrieval abstention -v         # must-not-answer questions: declined or (wrongly) answered
d-retrieval cost                  # tokens and USD (needs `pricing` in the config)
d-retrieval latency
```

`stages`, `judge`, `cost` and `latency` run `rag()` on every answerable question, and
`abstention` on every question that must not be answered, so each call costs LLM requests. In
Python, run once with `run_cases()` (`answerable=False` for abstention) and pass the runs to
`stage_report`, `judge_runs`, `cost_report`, `latency_report` or `abstention_report`
(`ia_agents.rag.diagnose`).

The latest measurements are in [Results](#results).

## Configuration

`corpus/rag_config.json` holds the values tuned to the corpus and embedding model:
collection, persist directory, eval datasets, `retrieval` (`k`, `max_distance`,
`max_prompt_chars`), `chunking` sizes and `pricing`. It is the only source of these values:
the code has no numeric defaults, so the file is required and must set every key except
`eval_dataset`, `judge_dataset` and `pricing` (`max_distance` may be `null`: no threshold). A CLI flag overrides
it for one run; `--config FILE` selects another file. In Python, pass `k`, `max_distance` and
`max_prompt_chars` to `rag()` explicitly, e.g. from `load_config()["retrieval"]`. Re-measure
`max_distance` and `max_prompt_chars` when the corpus, embedding model or chunking changes.

## Chat client

```bash
client "My name is Julian"                         # keeps history in data/chat_history.json
client --system "Be brief" --temp 0.3              # no prompt: saves the settings
client --batch "Question 1" "Question 2"           # 1–3 independent queries, no history
client --structured support "My account is locked" # validated Pydantic output
client --tools tickets "What is the status of ticket T-001?"
client --reset-chat | --reset-config | --reset-all
```

- Settings go to `data/global_config.json`; with a prompt, flags apply only to that call.
- `--structured-mode prompt` asks for JSON in the instructions instead of the provider's
  native schema; `--structured-attempts N` (default 3) retries invalid output.
- `tickets` tools are local mocks. Tools and structured output can be combined.
- Transport calls retry up to 3 times with exponential backoff and jitter (`llm/config.py`).

From Python:

```python
from ia_agents.llm import LLMClient
from ia_agents.schemas import SupportQuery

result = LLMClient().generate("My account is locked", schema_model=SupportQuery, tool_groups=["tickets"])
result.structured, result.report
```

## Layout

- `src/ia_agents/llm/`: LLM client, providers, retries, persistence. `cli.py`: `client`.
- `src/ia_agents/rag/`: `preprocess` (chunking), `embed` (embeddings, search),
  `pipeline` (`rag()`), `query_variants`, `diagnose`, and one `*_cli.py` per command.
- `src/ia_agents/schemas/`, `src/ia_agents/tools/`: Pydantic models and tool groups.
- `corpus/`: raw and clean corpus, chunk report, `rag_config.json`, eval datasets.
- `tests/`: offline tests (`python -m unittest discover tests`).
- `data/`: local state, not in Git.

## Design notes

- Retrieved chunks are not deduplicated: on the MDN guide only one real duplicate pair was
  found (a table repeated in the regex cheat sheet), and any useful similarity threshold also
  dropped neighbouring sections with different content. Fix duplicates in the corpus instead.
