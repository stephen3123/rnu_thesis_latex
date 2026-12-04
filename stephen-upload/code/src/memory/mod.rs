use crate::config::{KeyedWrite, MdWrite};
use crate::model::ModelClient;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub mod keyed;
pub mod markdown;

/// One piece of new information the agent observes in a session. A statement
/// can hold several facts (one per line), written to memory in one call.
///
/// Both arms receive the same `statement` and decide for themselves, with the
/// same model, what to store. The ground-truth fields — a single
/// `subject/attribute/value`, or `records` for a multi-fact statement — are
/// used only by the `--keyed-write oracle` ablation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fact {
    pub statement: String,
    pub session: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribute: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub records: Vec<OracleRecord>,
}

/// Ground-truth structure for one fact inside a multi-fact statement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleRecord {
    pub subject: String,
    pub attribute: String,
    pub value: String,
}

impl Fact {
    /// Session tag shown to the model and stored next to each memory line,
    /// e.g. "s2" or "s2, 2023/05/01".
    pub fn tag(&self) -> String {
        match &self.date {
            Some(d) => format!("s{}, {}", self.session, d),
            None => format!("s{}", self.session),
        }
    }

    /// Ground-truth (subject, attribute, value) triples, or None if the task
    /// data has no structure for this statement.
    pub fn oracle(&self) -> Option<Vec<(&str, &str, &str)>> {
        if !self.records.is_empty() {
            return Some(
                self.records
                    .iter()
                    .map(|r| (r.subject.as_str(), r.attribute.as_str(), r.value.as_str()))
                    .collect(),
            );
        }
        Some(vec![(
            self.subject.as_deref()?,
            self.attribute.as_deref()?,
            self.value.as_deref()?,
        )])
    }
}

#[cfg(test)]
impl Fact {
    pub fn new(statement: &str, session: u32) -> Self {
        Self {
            statement: statement.to_string(),
            session,
            date: None,
            subject: None,
            attribute: None,
            value: None,
            records: Vec::new(),
        }
    }
}

/// What one memory write cost and whether it worked.
#[derive(Debug, Default, Clone)]
pub struct WriteOutcome {
    /// Model tokens (input + output) for LLM writes; an estimate otherwise.
    pub tokens: u64,
    /// The write did not go as intended: unparseable extraction, or a
    /// truncated rewrite that fell back to appending.
    pub failed: bool,
    /// Raw model output, kept for the audit log.
    pub raw: String,
}

/// The two memory arms. Only this component changes between conditions.
pub enum MemoryArm {
    Markdown(markdown::MarkdownMemory),
    Keyed(keyed::KeyedMemory),
}

impl MemoryArm {
    pub fn new(arm: &str, md: MdWrite, kw: KeyedWrite) -> Result<Self> {
        match arm {
            "markdown" => Ok(Self::Markdown(markdown::MarkdownMemory::new(md))),
            "keyed" => Ok(Self::Keyed(keyed::KeyedMemory::new(kw)?)),
            other => bail!("unknown arm: {other}"),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Markdown(_) => "markdown",
            Self::Keyed(_) => "keyed",
        }
    }

    pub async fn write(
        &mut self,
        fact: &Fact,
        model: &ModelClient,
        max_tokens: i32,
    ) -> Result<WriteOutcome> {
        match self {
            Self::Markdown(m) => m.write(fact, model, max_tokens).await,
            Self::Keyed(k) => k.write(fact, model, max_tokens).await,
        }
    }

    /// Both arms use the same retrieval policy (`select_lines`); they differ
    /// only in what lines they hold.
    pub fn retrieve(&self, query: &str, token_budget: usize) -> Result<String> {
        let lines = match self {
            Self::Markdown(m) => m.lines(),
            Self::Keyed(k) => k.lines()?,
        };
        Ok(select_lines(&lines, query, token_budget))
    }

    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::Markdown(m) => {
                m.reset();
                Ok(())
            }
            Self::Keyed(k) => k.reset(),
        }
    }
}

/// Cheap, documented token estimate: ~4 characters per token.
pub fn estimate_tokens(text: &str) -> usize {
    (text.len() + 3) / 4
}

const STOPWORDS: &[&str] = &[
    "the", "and", "what", "which", "who", "whom", "where", "when", "how", "does", "did", "for",
    "are", "was", "were", "has", "have", "had", "with", "from", "that", "this", "your", "you",
    "about", "into", "now", "its", "can", "could", "would", "should", "there", "their", "they",
    "them", "then", "than", "current", "date", "many", "much",
];

/// Lowercased content words (length > 2, no stopwords), de-duplicated.
pub fn keywords(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in text.to_lowercase().split(|c: char| !c.is_alphanumeric()) {
        if w.len() > 2 && !STOPWORDS.contains(&w) && !out.iter().any(|o| o == w) {
            out.push(w.to_string());
        }
    }
    out
}

/// The shared retrieval policy for both arms:
/// 1. if every line fits the budget, return them all;
/// 2. otherwise rank lines by keyword overlap with the query, breaking ties
///    by recency, and take lines in that order until the budget is spent.
///
/// Lines with no overlap rank last, so leftover budget goes to the most recent
/// lines. Selected lines are returned in their original order.
pub fn select_lines(lines: &[String], query: &str, budget: usize) -> String {
    let total: usize = lines.iter().map(|l| estimate_tokens(l) + 1).sum();
    if total <= budget {
        return lines.join("\n");
    }

    let q = keywords(query);
    let mut ranked: Vec<(usize, usize)> = lines
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let ll = l.to_lowercase();
            (q.iter().filter(|t| ll.contains(t.as_str())).count(), i)
        })
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));

    let mut picked = Vec::new();
    let mut used = 0usize;
    for (_, i) in ranked {
        let t = estimate_tokens(&lines[i]) + 1;
        if used + t <= budget {
            picked.push(i);
            used += t;
        }
    }
    picked.sort_unstable();
    picked
        .iter()
        .map(|&i| lines[i].as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keywords_drop_stopwords() {
        assert_eq!(keywords("Which room is the meeting in?"), vec!["room", "meeting"]);
    }

    #[test]
    fn select_returns_everything_when_it_fits() {
        let lines = vec!["- a".to_string(), "- b".to_string()];
        assert_eq!(select_lines(&lines, "x", 100), "- a\n- b");
    }

    #[test]
    fn select_prefers_matching_lines_under_pressure() {
        let mut lines: Vec<String> = (0..50)
            .map(|i| format!("- [s1] filler fact number {i} about nothing"))
            .collect();
        lines.insert(3, "- [s1] maria / office: room 204".to_string());
        let out = select_lines(&lines, "Which office does Maria have?", 30);
        assert!(out.contains("room 204"));
        assert!(estimate_tokens(&out) <= 30);
    }
}
