use anyhow::{Context, Result};
use aws_sdk_bedrockruntime as bedrock;
use bedrock::types::{
    ContentBlock, ConversationRole, InferenceConfiguration, Message, SystemContentBlock,
};
use std::time::Instant;

/// What a model call is for. Bedrock ignores it; the dry-run stub uses it to
/// pick a behaviour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    Answer,
    Extract,
    Rewrite,
    Judge,
}

/// A single model reply plus the numbers we measure around it.
pub struct ModelResponse {
    pub text: String,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub latency_ms: u128,
    /// The reply hit the max-token limit and is cut off.
    pub truncated: bool,
}

impl ModelResponse {
    pub fn tokens(&self) -> u64 {
        self.input_tokens as u64 + self.output_tokens as u64
    }
}

/// Either a real Bedrock client or the local stub used by `--dry-run`.
pub enum ModelClient {
    Bedrock(BedrockClient),
    Stub,
}

impl ModelClient {
    pub async fn bedrock(region: &str, model_id: &str) -> Result<Self> {
        Ok(Self::Bedrock(BedrockClient::new(region, model_id).await))
    }

    pub fn stub() -> Self {
        Self::Stub
    }

    pub fn label(&self) -> &str {
        match self {
            Self::Bedrock(c) => &c.model_id,
            Self::Stub => "stub",
        }
    }

    pub async fn ask(
        &self,
        purpose: Purpose,
        system: &str,
        user: &str,
        max_tokens: i32,
    ) -> Result<ModelResponse> {
        match self {
            Self::Bedrock(c) => c.ask(system, user, max_tokens).await,
            Self::Stub => Ok(stub::respond(purpose, user)),
        }
    }
}

// ---------------------------------------------------------------------------
// Bedrock Converse
// ---------------------------------------------------------------------------

pub struct BedrockClient {
    client: bedrock::Client,
    model_id: String,
}

impl BedrockClient {
    async fn new(region: &str, model_id: &str) -> Self {
        let conf = aws_config::defaults(aws_config::BehaviorVersion::latest())
            .region(aws_config::Region::new(region.to_string()))
            // Bedrock throttles bursts; adaptive retry backs off and rate-limits.
            .retry_config(aws_config::retry::RetryConfig::adaptive().with_max_attempts(40).with_max_backoff(std::time::Duration::from_secs(30)))
            // A hung request is cut off and retried instead of stalling the run.
            .timeout_config(
                aws_config::timeout::TimeoutConfig::builder()
                    .operation_attempt_timeout(std::time::Duration::from_secs(90))
                    .build(),
            )
            .load()
            .await;
        Self {
            client: bedrock::Client::new(&conf),
            model_id: model_id.to_string(),
        }
    }

    async fn ask(&self, system: &str, user: &str, max_tokens: i32) -> Result<ModelResponse> {
        let start = Instant::now();

        let message = Message::builder()
            .role(ConversationRole::User)
            .content(ContentBlock::Text(user.to_string()))
            .build()
            .context("building user message")?;

        let inference = InferenceConfiguration::builder()
            .max_tokens(max_tokens)
            .temperature(0.0)
            .build();

        // The SDK's own retries can run out on a long run; wait out throttling
        // a few more times before giving up on this one call.
        let mut attempt = 0;
        let resp = loop {
            let sent = self
                .client
                .converse()
                .model_id(&self.model_id)
                .messages(message.clone())
                .system(SystemContentBlock::Text(system.to_string()))
                .inference_config(inference.clone())
                .send()
                .await;
            match sent {
                Ok(r) => break r,
                Err(e) if attempt < 4 && format!("{e:?}").contains("Throttling") => {
                    attempt += 1;
                    tokio::time::sleep(std::time::Duration::from_secs(30 * attempt)).await;
                }
                Err(e) => return Err(e).context("bedrock converse request failed"),
            }
        };

        let latency_ms = start.elapsed().as_millis();

        let text = resp
            .output()
            .and_then(|o| o.as_message().ok())
            .map(|m| {
                m.content()
                    .iter()
                    .filter_map(|c| c.as_text().ok())
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();

        let (input_tokens, output_tokens) = resp
            .usage()
            .map(|u| (u.input_tokens() as u32, u.output_tokens() as u32))
            .unwrap_or((0, 0));

        // The stop_reason accessor is Option-wrapped in some SDK versions and
        // not in others; its Debug output names the variant either way.
        let truncated = format!("{:?}", resp.stop_reason()).contains("MaxTokens");

        Ok(ModelResponse {
            text,
            input_tokens,
            output_tokens,
            latency_ms,
            truncated,
        })
    }
}

// ---------------------------------------------------------------------------
// Dry-run stub. Crude heuristics that exercise every code path (writes,
// retrieval, answering, judging, logging) with no network. NOT a measurement.
// ---------------------------------------------------------------------------

mod stub {
    use super::{ModelResponse, Purpose};
    use crate::memory::{estimate_tokens, keywords};
    use crate::prompts::section;

    pub fn respond(purpose: Purpose, user: &str) -> ModelResponse {
        let text = match purpose {
            Purpose::Answer => answer(user),
            Purpose::Extract => extract(user),
            Purpose::Rewrite => rewrite(user),
            Purpose::Judge => judge(user),
        };
        ModelResponse {
            input_tokens: estimate_tokens(user) as u32,
            output_tokens: estimate_tokens(&text) as u32,
            text,
            latency_ms: 0,
            truncated: false,
        }
    }

    /// Pick the memory line with the most question keywords (first wins ties)
    /// and return its value part.
    fn answer(user: &str) -> String {
        let memory = section(user, "MEMORY");
        let q = keywords(section(user, "QUESTION"));
        let mut best: Option<(&str, usize)> = None;
        for line in memory.lines() {
            let ll = line.to_lowercase();
            let score = q.iter().filter(|t| ll.contains(t.as_str())).count();
            if score > 0 && best.map_or(true, |(_, b)| score > b) {
                best = Some((line, score));
            }
        }
        match best {
            Some((line, _)) => value_of(line),
            None => "I don't know.".to_string(),
        }
    }

    fn extract(user: &str) -> String {
        let facts: Vec<serde_json::Value> = section(user, "NEW INFORMATION")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let (subject, value) = split_fact(l);
                serde_json::json!({"subject": subject, "attribute": "value", "value": value})
            })
            .collect();
        serde_json::json!({ "facts": facts }).to_string()
    }

    /// The stub can't really rewrite, so it appends — the dry run will still
    /// show Markdown going stale. Real models are asked to replace lines.
    fn rewrite(user: &str) -> String {
        let doc = section(user, "CURRENT FILE");
        let doc = if doc == "(empty)" { "" } else { doc };
        let tag = user
            .find("NEW INFORMATION (")
            .and_then(|i| {
                let rest = &user[i + "NEW INFORMATION (".len()..];
                rest.find(')').map(|j| rest[..j].to_string())
            })
            .unwrap_or_default();
        let mut out: Vec<String> = doc.lines().map(str::to_string).collect();
        for line in section(user, "NEW INFORMATION").lines() {
            if !line.trim().is_empty() {
                out.push(format!("- [{tag}] {}", line.trim()));
            }
        }
        out.join("\n")
    }

    fn judge(user: &str) -> String {
        let gold = section(user, "GOLD ANSWER");
        let response = section(user, "RESPONSE");
        let abstention = user.contains("UNANSWERABLE");
        if crate::eval::score(response, gold, &[], abstention).correct {
            "yes".to_string()
        } else {
            "no".to_string()
        }
    }

    fn value_of(line: &str) -> String {
        let mut rest = line.trim().trim_start_matches("- ").trim();
        if rest.starts_with('[') {
            if let Some(i) = rest.find("] ") {
                rest = &rest[i + 2..];
            }
        }
        match rest.rfind(": ") {
            Some(i) => rest[i + 2..].trim().to_string(),
            None => split_fact(rest).1,
        }
    }

    /// "Maria's office is now Room 7." -> ("maria's office", "room 7")
    fn split_fact(statement: &str) -> (String, String) {
        const MARKERS: &[&str] = &[
            " is now ",
            " moved to ",
            " was pushed to ",
            " increased to ",
            " changed to ",
            " is ",
            " are ",
            " was ",
        ];
        let lower = statement.trim().to_lowercase();
        for m in MARKERS {
            if let Some(i) = lower.find(m) {
                let subject = lower[..i].trim().trim_start_matches("the ").to_string();
                let value = lower[i + m.len()..].trim().trim_end_matches('.').to_string();
                return (subject, value);
            }
        }
        let subject = lower.split_whitespace().take(3).collect::<Vec<_>>().join(" ");
        (subject, lower.trim_end_matches('.').to_string())
    }
}
