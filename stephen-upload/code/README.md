# Agent Memory Thesis — Markdown file vs. a structured keyed store

Benchmark harness for the BSc thesis
**"External Memory for Large Language Model Agents: A Controlled Comparison of a Markdown File and a Structured Keyed Store"**
(Stephen Mathew, Riga Nordic University, 2026).

One agent loop, two interchangeable memory arms, the same model for every
write and every answer. It measures which memory serves an agent better on
**cross-session recall**, **knowledge updates** and **abstention**, and how
that changes as memory grows past the retrieved-token budget.

## The question

Agents forget everything when the context window closes, so frameworks add
external memory. Developers usually pick one of two shapes:

- **Markdown file**: the agent keeps a file (`AGENTS.md`, Cursor
  rules) and edits it as it learns.
- **Structured keyed store**: facts are records `(subject, attribute, value)`
  in a database, queried at retrieval time (Mem0 / Zep style).

There is little measured guidance on when the simple file is enough. This
harness measures it.

## Hypotheses

The approved thesis topic listed five hypotheses. The thesis tests H1, H2 and
H4, stated as in the thesis:

- **H1, recall:** for facts that are stated once and never changed, a
  structured keyed store gives higher recall accuracy than a Markdown file at
  the same retrieval budget.
- **H2, updates:** after a fact is updated, a structured keyed store gives
  fewer stale answers and higher update accuracy than a Markdown file, because
  a new value for an existing key overwrites the old one.
- **H4, scale:** as memory grows, the write cost of a Markdown file grows
  faster than that of a keyed store, and the accuracy of the Markdown file
  falls more.

H3 and H5 were not tested in the thesis. Out of scope here (future work): a
vector arm, a second model, long-document synthesis.

## How the two arms work

| | Markdown arm | Keyed arm |
|---|---|---|
| **Write** | The model rewrites the whole file with the new information, replacing outdated lines (`--md-write rewrite`) | The model extracts `{subject, attribute, value}` records as JSON, shown the existing keys so it can reuse them (`--keyed-write llm`) |
| **Update** | Depends on the model noticing and replacing the old line | Reusing a key overwrites the old value |
| **Failure mode** | Missed replacements; truncated rewrites (counted in `wfail`, falls back to appending) | Extraction errors: wrong or inconsistent keys, unparseable JSON (counted in `wfail`) |
| **Stored as** | Tagged bullet lines `- [s2] fact` | Tagged rows `- [s2] subject / attribute: value` |
| **Retrieval** | Shared policy (below) | Shared policy (below) |

Both arms see the same new information and decide, with the same model, what
to store. Neither gets ground truth.

**Shared retrieval policy** (`select_lines` in `src/memory/mod.rs`): if every
line fits the budget, return them all. Otherwise rank lines by keyword overlap
with the question (ties go to the more recent line) and fill the budget in
that order. The arms differ only in what lines they hold.

## Fairness controls

- One agent loop, one answer prompt, one model. Only the memory arm changes.
- No ground truth for either arm in the main condition. Both write with an LLM call.
- Identical retrieval policy and matched retrieved-token budget.
- Every prompt is in one file, `src/prompts.rs`, quoted verbatim in Annex A of the thesis.
- Temperature 0, pinned model id, repeated runs with standard deviation reported.
- Each raw write and answer is logged to `logs/<run_id>/` for audit.
- **Ablations** for the method chapter: `--md-write append` (Markdown that can
  only append) and `--keyed-write oracle` (keyed store given perfect
  structure). Together they reproduce the naive design and show how much it
  favours the keyed store.

## Scoring

- **Exact judge** (`--judge exact`, default): strict normalized matching. The
  expected answer must appear as a whole phrase ("Room 20" does not match
  "Room 204", "2" does not match "12000 euros"). An answer that also contains
  an outdated value counts as **stale and incorrect**; the agent has to commit.
  On abstention questions, only "I don't know"-style answers count as correct.
- **LLM judge** (`--judge llm`): a fixed yes/no grading prompt
  (`prompts::judge_user`), needed for LongMemEval's free-form answers. Use
  `--judge-model` to grade with a different model than the one being tested.
  It was not used in the thesis runs; the answers the exact judge marked wrong
  were checked by hand instead.

## Task sources

| `--source` | What | Use for |
|---|---|---|
| `sample` | 11 hand-written tasks in `data/*.jsonl` | smoke test |
| `synthetic` | Generated tasks with `n` stored facts, 5 per session and one write per session, deterministic by `--seed` | H1, H2, H4 (memory size vs. budget) |
| `longmemeval` | [LongMemEval](https://github.com/xiaowu0162/LongMemEval) instances, one write per chat session | external validity (not run in the thesis) |

**LongMemEval:** download the dataset from the link above (the oracle variant,
which holds only the evidence sessions, is the affordable one). Check its
licence and the exact file name, put it at `data/longmemeval_oracle.json` or
pass `--longmemeval PATH`. `data/longmemeval_fixture.json` is a tiny made-up
file in the same format, used only by the tests.

## Run it

```bash
cargo test
```

**Dry run.** Uses a stub model with no AWS and no cost. It checks the pipeline
only, so the numbers are not a result:

```bash
cargo run -- --dry-run --source synthetic --sizes 10,50,200
```

**Real run.** Needs AWS credentials and Bedrock access to a supported model in the
region. Many recent models on Bedrock are called by inference-profile id;
list them and pin one exactly:

```bash
aws bedrock list-inference-profiles --region us-east-1
```

```bash
cargo run --release -- --model-id <pinned-id> --source synthetic --sizes 10,50 --synthetic-tasks 5 --repeats 3 --budgets 256,1024
```

**Cost guard:** a real run above 200 model calls stops and prints the planned
count; add `--yes` to proceed. Both task sources write memory once per
session, the way an agent commits memory at the end of a conversation. Writes
still dominate the cost, and Markdown rewrites grow with the file, so start
small.

## Output

The table is printed, and the full report is written to
`results/<run_id>.json`. Columns:

- **acc ± sd**: accuracy, with the standard deviation across repeats.
- **exact**: normalized exact match.
- **stale**: the answer gave an outdated value (the H2 signal; lower is better).
- **wfail**: failed writes (unparseable extraction or truncated rewrite).
- **prompt_tk**: mean prompt tokens per answer.
- **write_tk**: mean tokens per memory write (the write-cost axis for H4).

Latency is in the JSON. It measures the API endpoint, not the harness.

## Reproducibility caveats

Hosted models are not bit-reproducible even at temperature 0, and endpoints get
retired. We pin the model id, log every raw exchange and report variance across
repeats. The thesis states this limitation. Dry-run token counts are
estimates (~4 characters per token); real runs use Bedrock's reported usage.

## Thesis runs

All results reported in the thesis come from these runs:

- Model: `us.amazon.nova-2-lite-v1:0` (Amazon Nova 2 Lite on Amazon Bedrock) for the main runs; `global.amazon.nova-2-lite-v1:0` (same model, global routing) for the two ablations. Temperature 0.
- Settings: `--source synthetic --seed 42 --sizes 10,50,100 --synthetic-tasks 5 --budgets 256,1024 --repeats 2`.
- Result files are in `results/`. The per-call logs of the main and oracle runs are in `logs.zip`; unzip it to get `logs/<run_id>/`.
- Rebuild the main tables from the logs:

```
unzip logs.zip
python3 scripts/aggregate_logs.py markdown=logs/20261208-172949 keyed=logs/20261208-203143-45537 keyed-oracle=logs/20261208-201220
```

Bedrock throttled requests at 20 per minute. The client retries throttled calls with backoff and a 90 s per-attempt timeout; a write that still fails is counted in `wfail` and the run continues. The Markdown main run stopped before writing its results file, so it is scored from its logs.

## funding

As stated in the thesis Introduction, The experiments ran on an AWS account
provided by a project contributor; the billed Bedrock cost was about USD 9.

## Conflict of interest

The author, Stephen Mathew, is a co-founder of Enkeon, a commercial memory
product for AI agents. As agreed with the supervisor: Enkeon is not an arm,
only open-source storage is used, the hypotheses and controls were fixed before
any test run, and the conflict is declared in the thesis Introduction.

## Layout

```
src/
  main.rs         run orchestration, cost guard, results table
  config.rs       CLI flags
  prompts.rs      every prompt sent to a model (quoted in Annex A)
  agent.rs        the single agent loop + audit logging
  model.rs        Bedrock Converse client + dry-run stub
  eval.rs         strict scoring + LLM judge
  metrics.rs      per-condition aggregates, repeat variance
  tasks.rs        task/event types, JSONL loader
  synthetic.rs    deterministic scale generator
  longmemeval.rs  LongMemEval loader
  logging.rs      per-call JSON logs
  memory/
    mod.rs        MemoryArm, shared retrieval policy
    markdown.rs   Arm A: LLM-maintained Markdown file
    keyed.rs      Arm B: SQLite keyed store with LLM extraction
data/
  recall.jsonl, updates.jsonl   sample tasks
  longmemeval_fixture.json      test fixture (not real data)
scripts/
  aggregate_logs.py             rebuilds the thesis tables from the logs
results/                        result files of the thesis runs
logs.zip                        per-call logs of the thesis runs
```
