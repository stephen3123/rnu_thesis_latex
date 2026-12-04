use clap::{Parser, ValueEnum};

/// Where the benchmark tasks come from.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Small hand-written tasks in data/*.jsonl.
    Sample,
    /// Generated tasks with a controlled memory size (see --sizes).
    Synthetic,
    /// LongMemEval instances (see --longmemeval).
    Longmemeval,
}

/// How answers are graded.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum JudgeMode {
    /// Strict string matching (whole-phrase, normalized).
    Exact,
    /// An LLM grader with a fixed prompt (src/prompts.rs).
    Llm,
}

/// How the keyed arm turns new information into records.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyedWrite {
    /// The model extracts subject/attribute/value itself (realistic).
    Llm,
    /// Use the ground-truth structure from the task data (ablation only).
    Oracle,
}

/// How the Markdown arm updates its file.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum MdWrite {
    /// The model rewrites the whole file, replacing outdated lines (realistic).
    Rewrite,
    /// Lines are only ever appended (naive baseline, ablation only).
    Append,
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "agent-memory-thesis",
    about = "Markdown vs. keyed-store external memory benchmark for LLM agents"
)]
pub struct Cli {
    /// Bedrock model id or inference-profile id. Required unless --dry-run.
    /// Pin an exact snapshot for reproducibility.
    #[arg(long)]
    pub model_id: Option<String>,

    /// Model used by --judge llm. Defaults to --model-id.
    #[arg(long)]
    pub judge_model: Option<String>,

    /// AWS region with Bedrock model access enabled.
    #[arg(long, default_value = "us-east-1")]
    pub region: String,

    /// Where tasks come from.
    #[arg(long, value_enum, default_value_t = Source::Sample)]
    pub source: Source,

    /// Task files for --source sample (JSONL, comma-separated).
    #[arg(long, default_value = "data/recall.jsonl,data/updates.jsonl")]
    pub tasks: String,

    /// Memory sizes (number of stored facts) for --source synthetic.
    #[arg(long, default_value = "10,50,200")]
    pub sizes: String,

    /// Tasks per family per size for --source synthetic.
    #[arg(long, default_value_t = 10)]
    pub synthetic_tasks: usize,

    /// Seed for --source synthetic (same seed = same tasks).
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// LongMemEval JSON file for --source longmemeval.
    #[arg(long, default_value = "data/longmemeval_oracle.json")]
    pub longmemeval: String,

    /// Use at most this many LongMemEval instances.
    #[arg(long)]
    pub lme_limit: Option<usize>,

    /// Only these LongMemEval question types (comma-separated), e.g.
    /// "knowledge-update,multi-session,abstention".
    #[arg(long)]
    pub lme_types: Option<String>,

    /// Retrieved-context token budget(s), comma-separated, e.g. "256,1024".
    #[arg(long, default_value = "512")]
    pub budgets: String,

    /// Repeated runs per condition, for variance.
    #[arg(long, default_value_t = 3)]
    pub repeats: usize,

    /// Memory arms to run, comma-separated: markdown,keyed
    #[arg(long, default_value = "markdown,keyed")]
    pub arms: String,

    /// How the keyed arm writes.
    #[arg(long, value_enum, default_value_t = KeyedWrite::Llm)]
    pub keyed_write: KeyedWrite,

    /// How the Markdown arm writes.
    #[arg(long, value_enum, default_value_t = MdWrite::Rewrite)]
    pub md_write: MdWrite,

    /// How answers are graded.
    #[arg(long, value_enum, default_value_t = JudgeMode::Exact)]
    pub judge: JudgeMode,

    /// Max tokens for an answer.
    #[arg(long, default_value_t = 256)]
    pub max_tokens: i32,

    /// Max tokens for a memory write (extraction JSON or rewritten file).
    #[arg(long, default_value_t = 8192)]
    pub write_max_tokens: i32,

    /// Use a local stub model instead of Bedrock (no AWS, no cost).
    /// Checks the pipeline only; the numbers are not a measurement.
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,

    /// Skip the confirmation required for real runs over 200 model calls.
    #[arg(long, default_value_t = false)]
    pub yes: bool,
}

fn split_list(s: &str) -> Vec<String> {
    s.split(',')
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

impl Cli {
    pub fn budget_list(&self) -> Vec<usize> {
        split_list(&self.budgets)
            .iter()
            .filter_map(|s| s.parse().ok())
            .collect()
    }

    pub fn size_list(&self) -> Vec<usize> {
        split_list(&self.sizes)
            .iter()
            .filter_map(|s| s.parse().ok())
            .collect()
    }

    pub fn arm_list(&self) -> Vec<String> {
        split_list(&self.arms)
    }

    pub fn task_list(&self) -> Vec<String> {
        split_list(&self.tasks)
    }

    pub fn lme_type_list(&self) -> Option<Vec<String>> {
        self.lme_types.as_deref().map(split_list)
    }
}
