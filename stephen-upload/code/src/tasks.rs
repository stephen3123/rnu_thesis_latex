use crate::memory::Fact;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;

/// One step in a task: new information arrives (and may be written to
/// memory), or a question is asked (and answered from memory).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Event {
    Statement {
        fact: Fact,
    },
    Question {
        query: String,
        expected: String,
        /// Known-outdated values. An answer containing one is "stale".
        #[serde(default)]
        stale: Vec<String>,
        /// The answer is not in memory; the right reply is "I don't know".
        #[serde(default)]
        abstention: bool,
    },
}

/// An ordered sequence of events across simulated sessions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    /// Question family, e.g. "recall", "updates", or a LongMemEval type.
    pub family: String,
    /// Reporting group, e.g. "sample", "n=200", "lme".
    #[serde(default)]
    pub group: String,
    pub events: Vec<Event>,
}

impl Task {
    pub fn memory_size(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, Event::Statement { .. }))
            .count()
    }

    pub fn question_count(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, Event::Question { .. }))
            .count()
    }
}

/// Load tasks from a JSONL file (one task per line; `//` lines ignored).
pub fn load_tasks(path: &str) -> Result<Vec<Task>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading task file {path}"))?;
    let mut tasks = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        let mut task: Task =
            serde_json::from_str(line).with_context(|| format!("parsing {path}:{}", i + 1))?;
        if task.group.is_empty() {
            task.group = "sample".to_string();
        }
        tasks.push(task);
    }
    Ok(tasks)
}
