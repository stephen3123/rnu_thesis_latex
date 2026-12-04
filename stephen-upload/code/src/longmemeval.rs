//! Loader for LongMemEval (Wu et al., ICLR 2025).
//!
//! Each instance is a chat history split into sessions plus one question.
//! We feed every session to the memory as one write (an agent committing
//! memory at the end of a session), then ask the question. Use the "oracle"
//! file (evidence sessions only) for an affordable run; the "_s" file has
//! about 50 sessions per question.

use crate::memory::Fact;
use crate::tasks::{Event, Task};
use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Deserialize)]
struct Instance {
    question_id: String,
    question_type: String,
    question: String,
    answer: serde_json::Value,
    #[serde(default)]
    question_date: Option<String>,
    #[serde(default)]
    haystack_dates: Vec<String>,
    haystack_sessions: Vec<Vec<Turn>>,
}

#[derive(Deserialize)]
struct Turn {
    role: String,
    content: String,
}

/// Load instances, optionally filtered by question type (abstention questions
/// have type "abstention" here) and capped at `limit`.
pub fn load(path: &str, limit: Option<usize>, types: Option<&[String]>) -> Result<Vec<Task>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading {path} (download LongMemEval first, see README)"))?;
    let instances: Vec<Instance> = serde_json::from_str(&text)
        .with_context(|| format!("parsing {path} as LongMemEval JSON"))?;

    let mut tasks = Vec::new();
    for inst in instances {
        let abstention = inst.question_id.ends_with("_abs");
        let family = if abstention {
            "abstention".to_string()
        } else {
            inst.question_type.clone()
        };
        if let Some(wanted) = types {
            if !wanted.iter().any(|t| *t == family || *t == inst.question_type) {
                continue;
            }
        }
        tasks.push(to_task(inst, family, abstention));
        if limit.is_some_and(|l| tasks.len() >= l) {
            break;
        }
    }
    Ok(tasks)
}

fn to_task(inst: Instance, family: String, abstention: bool) -> Task {
    let mut events = Vec::new();
    for (i, session) in inst.haystack_sessions.iter().enumerate() {
        let statement = session
            .iter()
            .map(|t| format!("{}: {}", t.role, t.content.trim()))
            .collect::<Vec<_>>()
            .join("\n");
        if statement.trim().is_empty() {
            continue;
        }
        events.push(Event::Statement {
            fact: Fact {
                statement,
                session: (i + 1) as u32,
                date: inst.haystack_dates.get(i).cloned(),
                subject: None,
                attribute: None,
                value: None,
                records: Vec::new(),
            },
        });
    }

    let query = match &inst.question_date {
        Some(d) => format!("(Current date: {d}) {}", inst.question),
        None => inst.question.clone(),
    };
    let expected = match inst.answer {
        serde_json::Value::String(s) => s,
        other => other.to_string(),
    };
    events.push(Event::Question {
        query,
        expected,
        stale: Vec::new(),
        abstention,
    });

    Task {
        id: inst.question_id,
        family,
        group: "lme".to_string(),
        events,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/longmemeval_fixture.json");

    #[test]
    fn loads_fixture() {
        let tasks = load(FIXTURE, None, None).unwrap();
        assert_eq!(tasks.len(), 3);
        let ku = &tasks[0];
        assert_eq!(ku.family, "knowledge-update");
        assert_eq!(ku.memory_size(), 2);
        match ku.events.last().unwrap() {
            Event::Question { query, expected, abstention, .. } => {
                assert!(query.starts_with("(Current date: 2023/06/10"));
                assert_eq!(expected, "4");
                assert!(!abstention);
            }
            _ => panic!("last event should be the question"),
        }
        assert_eq!(tasks[2].family, "abstention");
    }

    #[test]
    fn filters_and_limits() {
        let only_abs = load(FIXTURE, None, Some(&["abstention".to_string()])).unwrap();
        assert_eq!(only_abs.len(), 1);
        assert_eq!(load(FIXTURE, Some(1), None).unwrap().len(), 1);
    }
}
