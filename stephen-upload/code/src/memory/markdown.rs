use super::{estimate_tokens, Fact, WriteOutcome};
use crate::config::MdWrite;
use crate::model::{ModelClient, Purpose};
use crate::prompts;
use anyhow::Result;

/// Arm A — a Markdown memory file, like `AGENTS.md`.
///
/// In `rewrite` mode (the default) the model rewrites the whole file on every
/// write, so it can replace outdated lines the way a real agent edits its
/// memory file. `append` mode is the naive baseline, kept only as an ablation.
pub struct MarkdownMemory {
    mode: MdWrite,
    doc: String,
}

impl MarkdownMemory {
    pub fn new(mode: MdWrite) -> Self {
        Self {
            mode,
            doc: String::new(),
        }
    }

    pub async fn write(
        &mut self,
        fact: &Fact,
        model: &ModelClient,
        max_tokens: i32,
    ) -> Result<WriteOutcome> {
        match self.mode {
            MdWrite::Append => Ok(WriteOutcome {
                tokens: self.append(fact),
                failed: false,
                raw: String::new(),
            }),
            MdWrite::Rewrite => {
                let user = prompts::rewrite_user(&self.doc, &fact.statement, &fact.tag());
                let resp = match model
                    .ask(Purpose::Rewrite, prompts::REWRITE_SYSTEM, &user, max_tokens)
                    .await
                {
                    Ok(r) => r,
                    // Same rule as the keyed arm: a refused call is a failed
                    // write (keep the file, append the fact), not an abort.
                    Err(e) => {
                        eprintln!("\nwrite failed, counted in wfail: {e:#}");
                        self.append(fact);
                        return Ok(WriteOutcome {
                            tokens: 0,
                            failed: true,
                            raw: String::new(),
                        });
                    }
                };
                let new_doc = prompts::strip_fences(&resp.text);
                let failed = resp.truncated || new_doc.trim().is_empty();
                if failed {
                    // Never lose memory to a cut-off rewrite: keep the old file
                    // and append the new information instead.
                    self.append(fact);
                } else {
                    self.doc = new_doc;
                }
                Ok(WriteOutcome {
                    tokens: resp.tokens(),
                    failed,
                    raw: resp.text,
                })
            }
        }
    }

    /// Append each line of the statement as a tagged bullet. Returns the
    /// estimated tokens written.
    fn append(&mut self, fact: &Fact) -> u64 {
        let tag = fact.tag();
        let mut written = 0u64;
        for line in fact.statement.lines().filter(|l| !l.trim().is_empty()) {
            let bullet = format!("- [{tag}] {}", line.trim());
            written += estimate_tokens(&bullet) as u64;
            if !self.doc.is_empty() {
                self.doc.push('\n');
            }
            self.doc.push_str(&bullet);
        }
        written
    }

    pub fn lines(&self) -> Vec<String> {
        self.doc
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.trim().is_empty())
            .map(str::to_string)
            .collect()
    }

    pub fn reset(&mut self) {
        self.doc.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn append_mode_keeps_every_line() {
        let model = ModelClient::stub();
        let mut m = MarkdownMemory::new(MdWrite::Append);
        m.write(&Fact::new("The meeting is in Room A.", 1), &model, 1000)
            .await
            .unwrap();
        m.write(&Fact::new("The meeting is now in Room C.", 2), &model, 1000)
            .await
            .unwrap();
        assert_eq!(m.lines().len(), 2);
        assert!(m.lines()[1].starts_with("- [s2]"));
    }

    #[tokio::test]
    async fn rewrite_mode_replaces_the_file_with_model_output() {
        let model = ModelClient::stub();
        let mut m = MarkdownMemory::new(MdWrite::Rewrite);
        let out = m
            .write(&Fact::new("Jonas prefers tea.", 1), &model, 1000)
            .await
            .unwrap();
        assert!(!out.failed);
        assert!(out.tokens > 0);
        assert_eq!(m.lines(), vec!["- [s1] Jonas prefers tea.".to_string()]);
    }
}
