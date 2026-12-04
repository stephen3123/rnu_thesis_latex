//! Every prompt the harness sends to a model lives in this file. Keeping them
//! together means the exact wording can be quoted in the thesis appendix, and
//! both arms are guaranteed to see the same answer prompt.

pub const ANSWER_SYSTEM: &str = "You answer questions using only the MEMORY you are given. \
Reply with just the requested fact, as briefly as possible. \
If the memory shows a fact was updated, give the most recent value. \
If the answer is not in the memory, reply exactly: I don't know.";

pub const EXTRACT_SYSTEM: &str = "You maintain a key-value memory for an assistant. \
Read the NEW INFORMATION and extract every durable fact worth remembering for future conversations. \
Reply with JSON only, in the form {\"facts\": [{\"subject\": \"...\", \"attribute\": \"...\", \"value\": \"...\"}]}. \
Use short lowercase names for subject and attribute. \
If a fact updates or replaces one whose key is listed under EXISTING KEYS, reuse exactly that subject and attribute so the old value is overwritten. \
If nothing is worth remembering, reply {\"facts\": []}.";

pub const REWRITE_SYSTEM: &str = "You maintain a Markdown memory file for an assistant. \
Integrate the NEW INFORMATION into the CURRENT FILE. \
Record facts worth remembering for future conversations as concise bullet lines, one fact per line, \
each starting with the session tag in square brackets, for example: - [s2] Maria's office is Room 204. \
If the new information updates or contradicts a line already in the file, replace that line instead of keeping both. \
Keep every other existing line. Reply with only the complete updated file, no commentary.";

pub const JUDGE_SYSTEM: &str = "You grade answers. Reply with exactly one word: yes or no.";

/// Section headers used in the user prompts below. `section` uses them to find
/// where one section ends and the next begins.
const HEADERS: &[&str] = &[
    "RULE",
    "EXISTING KEYS",
    "NEW INFORMATION",
    "CURRENT FILE",
    "MEMORY",
    "QUESTION",
    "ANSWER",
    "GOLD ANSWER",
    "RESPONSE",
    "END",
];

pub fn answer_user(memory: &str, question: &str) -> String {
    let memory = if memory.trim().is_empty() { "(empty)" } else { memory };
    format!("MEMORY:\n{memory}\n\nQUESTION:\n{question}\n\nANSWER:")
}

pub fn extract_user(existing_keys: &[String], info: &str, tag: &str) -> String {
    let keys = if existing_keys.is_empty() {
        "(none)".to_string()
    } else {
        existing_keys
            .iter()
            .map(|k| format!("- {k}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    format!("EXISTING KEYS:\n{keys}\n\nNEW INFORMATION ({tag}):\n{info}\n\nEND")
}

pub fn rewrite_user(doc: &str, info: &str, tag: &str) -> String {
    let doc = if doc.trim().is_empty() { "(empty)" } else { doc };
    format!("CURRENT FILE:\n{doc}\n\nNEW INFORMATION ({tag}):\n{info}\n\nEND")
}

pub fn judge_user(question: &str, gold: &str, response: &str, abstention: bool) -> String {
    let rule = if abstention {
        "UNANSWERABLE: the question cannot be answered from memory. \
Say yes only if the response says it does not know or cannot answer."
    } else {
        "Say yes if the response contains the gold answer or an equivalent. \
Say no if it gives a different value, an outdated value, only part of the required information, or says it does not know."
    };
    format!("RULE:\n{rule}\n\nQUESTION:\n{question}\n\nGOLD ANSWER:\n{gold}\n\nRESPONSE:\n{response}\n\nEND")
}

/// The body of a prompt section: everything after the header line, up to the
/// next known header. Returns "" if the header is absent.
pub fn section<'a>(text: &'a str, header: &str) -> &'a str {
    let Some(start) = text.find(header) else {
        return "";
    };
    let after = &text[start..];
    let body_start = after.find('\n').map(|i| i + 1).unwrap_or(after.len());
    let body = &after[body_start..];
    let end = HEADERS
        .iter()
        .filter_map(|h| body.find(&format!("\n\n{h}")))
        .min()
        .unwrap_or(body.len());
    body[..end].trim()
}

/// Remove a surrounding ``` code fence if the model wrapped its reply in one.
pub fn strip_fences(text: &str) -> String {
    let t = text.trim();
    if let Some(rest) = t.strip_prefix("```") {
        let body = rest.split_once('\n').map(|(_, b)| b).unwrap_or("");
        return body.trim_end().trim_end_matches("```").trim().to_string();
    }
    t.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_reads_answer_prompt() {
        let p = answer_user("- [s1] a: b", "What is a?");
        assert_eq!(section(&p, "MEMORY"), "- [s1] a: b");
        assert_eq!(section(&p, "QUESTION"), "What is a?");
    }

    #[test]
    fn strips_code_fences() {
        assert_eq!(strip_fences("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_fences("plain"), "plain");
    }
}
