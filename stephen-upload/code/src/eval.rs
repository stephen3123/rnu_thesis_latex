use crate::model::{ModelClient, Purpose};
use crate::prompts;
use anyhow::Result;

/// Normalize for comparison: lowercase, drop punctuation and a leading
/// article (a/an/the), collapse whitespace. Only a *leading* article goes, so
/// values like "Room A" survive. Digit groupings are joined ("12,000" ->
/// "12000") and decimal points between digits are kept ("1.5" stays "1.5").
pub fn normalize(s: &str) -> String {
    let chars: Vec<char> = s.to_lowercase().chars().collect();
    let mut out = String::with_capacity(chars.len());
    for (i, &c) in chars.iter().enumerate() {
        let between_digits = i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit();
        match c {
            ',' if between_digits => {}
            '.' if between_digits => out.push('.'),
            c if c.is_alphanumeric() => out.push(c),
            _ => out.push(' '),
        }
    }
    let mut words: Vec<&str> = out.split_whitespace().collect();
    if words.len() > 1 && matches!(words[0], "a" | "an" | "the") {
        words.remove(0);
    }
    words.join(" ")
}

/// Whole-phrase containment on normalized text: "room 20" does not match
/// inside "room 204".
fn contains_phrase(hay: &str, needle: &str) -> bool {
    !needle.is_empty() && format!(" {hay} ").contains(&format!(" {needle} "))
}

fn says_dont_know(a: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "don t know",
        "do not know",
        "not in memory",
        "not in my memory",
        "no information",
        "cannot answer",
        "can t answer",
        "not mentioned",
        "unknown",
    ];
    PATTERNS.iter().any(|p| contains_phrase(a, p))
}

pub struct Score {
    /// Contains the expected answer and does not also give an outdated value.
    pub correct: bool,
    /// Normalized exact match.
    pub exact: bool,
    /// Gave a known-outdated value (including hedges like "A, now C").
    pub stale: bool,
    /// Said it does not know.
    pub abstained: bool,
}

/// Strict string scoring. Hedged answers that mention both the old and new
/// value count as stale and incorrect: the agent has to commit.
pub fn score(answer: &str, expected: &str, stale_values: &[String], abstention: bool) -> Score {
    let a = normalize(answer);
    let e = normalize(expected);
    let abstained = says_dont_know(&a);

    if abstention {
        return Score {
            correct: abstained,
            exact: abstained,
            stale: false,
            abstained,
        };
    }

    let stale = stale_values.iter().any(|sv| {
        let s = normalize(sv);
        contains_phrase(&a, &s) && !contains_phrase(&e, &s)
    });

    Score {
        correct: contains_phrase(&a, &e) && !stale,
        exact: !a.is_empty() && a == e,
        stale,
        abstained,
    }
}

/// LLM grader with the fixed, disclosed prompt in `prompts::judge_user`.
/// Returns (verdict, tokens spent).
pub async fn llm_judge(
    judge: &ModelClient,
    question: &str,
    gold: &str,
    response: &str,
    abstention: bool,
) -> Result<(bool, u64)> {
    let user = prompts::judge_user(question, gold, response, abstention);
    let r = judge
        .ask(Purpose::Judge, prompts::JUDGE_SYSTEM, &user, 8)
        .await?;
    Ok((normalize(&r.text).starts_with("yes"), r.tokens()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(answer: &str, expected: &str) -> bool {
        score(answer, expected, &[], false).correct
    }

    #[test]
    fn exact_and_contained_answers_pass() {
        let s = score("Room 204", "Room 204", &[], false);
        assert!(s.correct && s.exact);
        assert!(ok("Her office is Room 204.", "Room 204"));
        assert!(ok("12,000 euros", "12000 euros"));
        assert!(ok("Border Collie", "a border collie"));
    }

    #[test]
    fn partial_and_substring_answers_fail() {
        assert!(!ok("2", "12000 euros"));
        assert!(!ok("Room 20", "Room 204"));
        assert!(!ok("I don't know.", "Room 204"));
        assert!(!ok("", "Room 204"));
    }

    #[test]
    fn stale_and_hedged_answers_fail() {
        let stale = vec!["Room A".to_string()];
        let s = score("Room A", "Room C", &stale, false);
        assert!(s.stale && !s.correct);
        let s = score("It moved from Room A to Room C", "Room C", &stale, false);
        assert!(s.stale && !s.correct);
        let s = score("Version 1.2", "1.5", &["1.2".to_string()], false);
        assert!(s.stale && !s.correct);
        assert!(score("Room C", "Room C", &stale, false).correct);
    }

    #[test]
    fn abstention_questions_reward_i_dont_know() {
        assert!(score("I don't know.", "not answerable", &[], true).correct);
        assert!(!score("Her name is Ana.", "not answerable", &[], true).correct);
    }
}
