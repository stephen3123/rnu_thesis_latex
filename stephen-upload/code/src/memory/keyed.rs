use super::{estimate_tokens, Fact, WriteOutcome};
use crate::config::KeyedWrite;
use crate::model::{ModelClient, Purpose};
use crate::prompts;
use anyhow::{anyhow, Result};
use rusqlite::Connection;
use serde::Deserialize;

/// Arm B — a structured keyed store (SQLite, in memory).
///
/// Records are keyed on `(subject, attribute)`. Writing an existing key
/// overwrites it, so an update supersedes the old value. In `llm` mode (the
/// default) the model extracts the records itself and is shown the existing
/// keys so it can reuse them — the same information Mem0-style systems give
/// their extractor. Extraction mistakes therefore count against this arm, as
/// they would in a real system. `oracle` mode uses ground-truth structure and
/// exists only as an ablation.
pub struct KeyedMemory {
    mode: KeyedWrite,
    conn: Connection,
    seq: i64,
}

#[derive(Debug, PartialEq)]
struct Record {
    subject: String,
    attribute: String,
    value: String,
}

impl KeyedMemory {
    pub fn new(mode: KeyedWrite) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "CREATE TABLE facts (
                subject   TEXT NOT NULL,
                attribute TEXT NOT NULL,
                value     TEXT NOT NULL,
                session   INTEGER NOT NULL,
                date      TEXT,
                seq       INTEGER NOT NULL,
                PRIMARY KEY (subject, attribute)
            );",
        )?;
        Ok(Self { mode, conn, seq: 0 })
    }

    pub async fn write(
        &mut self,
        fact: &Fact,
        model: &ModelClient,
        max_tokens: i32,
    ) -> Result<WriteOutcome> {
        match self.mode {
            KeyedWrite::Oracle => {
                let records = fact.oracle().ok_or_else(|| {
                    anyhow!("--keyed-write oracle needs ground-truth structure on every fact; this task data has none")
                })?;
                let mut tokens = 0u64;
                for (s, a, v) in &records {
                    self.upsert(s, a, v, fact)?;
                    tokens += estimate_tokens(&format!("{s}|{a}|{v}")) as u64;
                }
                Ok(WriteOutcome {
                    tokens,
                    failed: false,
                    raw: String::new(),
                })
            }
            KeyedWrite::Llm => {
                let user = prompts::extract_user(&self.keys()?, &fact.statement, &fact.tag());
                let resp = match model
                    .ask(Purpose::Extract, prompts::EXTRACT_SYSTEM, &user, max_tokens)
                    .await
                {
                    Ok(r) => r,
                    // A call the API keeps refusing is a failed write (counted
                    // in wfail), not a reason to abort the whole run.
                    Err(e) => {
                        eprintln!("\nwrite failed, counted in wfail: {e:#}");
                        return Ok(WriteOutcome {
                            tokens: 0,
                            failed: true,
                            raw: String::new(),
                        });
                    }
                };
                let failed = match parse_extraction(&resp.text) {
                    Some(records) => {
                        for r in &records {
                            self.upsert(&r.subject, &r.attribute, &r.value, fact)?;
                        }
                        false
                    }
                    None => true,
                };
                Ok(WriteOutcome {
                    tokens: resp.tokens(),
                    failed,
                    raw: resp.text,
                })
            }
        }
    }

    fn upsert(&mut self, subject: &str, attribute: &str, value: &str, fact: &Fact) -> Result<()> {
        self.seq += 1;
        self.conn.execute(
            "INSERT INTO facts (subject, attribute, value, session, date, seq)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(subject, attribute) DO UPDATE SET
                 value   = excluded.value,
                 session = excluded.session,
                 date    = excluded.date,
                 seq     = excluded.seq;",
            rusqlite::params![
                subject.trim().to_lowercase(),
                attribute.trim().to_lowercase(),
                value.trim(),
                fact.session,
                fact.date.as_deref(),
                self.seq,
            ],
        )?;
        Ok(())
    }

    fn keys(&self) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT subject, attribute FROM facts ORDER BY seq")?;
        let rows = stmt.query_map([], |r| {
            Ok(format!(
                "{} | {}",
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?
            ))
        })?;
        let keys = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(keys)
    }

    /// Every record as a tagged line, oldest write first.
    pub fn lines(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT subject, attribute, value, session, date FROM facts ORDER BY seq",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, u32>(3)?,
                r.get::<_, Option<String>>(4)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (s, a, v, session, date) = row?;
            let tag = match date {
                Some(d) => format!("s{session}, {d}"),
                None => format!("s{session}"),
            };
            out.push(format!("- [{tag}] {s} / {a}: {v}"));
        }
        Ok(out)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.conn.execute("DELETE FROM facts;", [])?;
        self.seq = 0;
        Ok(())
    }
}

#[derive(Deserialize)]
struct Envelope {
    facts: Vec<Extracted>,
}

#[derive(Deserialize)]
struct Extracted {
    subject: String,
    attribute: String,
    value: serde_json::Value,
}

/// Parse the extractor's JSON. `None` means the output was unusable (counted
/// as a failed write); `Some(vec![])` means "nothing worth remembering".
fn parse_extraction(text: &str) -> Option<Vec<Record>> {
    let body = prompts::strip_fences(text);
    let start = body.find('{')?;
    let end = body.rfind('}')?;
    if end < start {
        return None;
    }
    let env: Envelope = serde_json::from_str(&body[start..=end]).ok()?;
    Some(
        env.facts
            .into_iter()
            .map(|e| Record {
                subject: e.subject.trim().to_lowercase(),
                attribute: e.attribute.trim().to_lowercase(),
                value: match e.value {
                    serde_json::Value::String(s) => s.trim().to_string(),
                    other => other.to_string(),
                },
            })
            .filter(|r| !r.subject.is_empty() && !r.value.is_empty())
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fenced_json_and_numbers() {
        let raw = "```json\n{\"facts\": [{\"subject\": \"App\", \"attribute\": \"Version\", \"value\": 1.5}]}\n```";
        assert_eq!(
            parse_extraction(raw),
            Some(vec![Record {
                subject: "app".into(),
                attribute: "version".into(),
                value: "1.5".into()
            }])
        );
        assert_eq!(parse_extraction("not json"), None);
        assert_eq!(parse_extraction("{\"facts\": []}"), Some(vec![]));
    }

    #[tokio::test]
    async fn llm_write_upserts_an_update_onto_the_same_key() {
        let model = ModelClient::stub();
        let mut k = KeyedMemory::new(KeyedWrite::Llm).unwrap();
        k.write(&Fact::new("The meeting is in Room A.", 1), &model, 1000)
            .await
            .unwrap();
        let out = k
            .write(&Fact::new("The meeting is now in Room C.", 2), &model, 1000)
            .await
            .unwrap();
        assert!(!out.failed);
        let lines = k.lines().unwrap();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("room c"));
    }

    #[tokio::test]
    async fn oracle_mode_requires_structure() {
        let model = ModelClient::stub();
        let mut k = KeyedMemory::new(KeyedWrite::Oracle).unwrap();
        assert!(k
            .write(&Fact::new("No structure here.", 1), &model, 1000)
            .await
            .is_err());
    }
}
