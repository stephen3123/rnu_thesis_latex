//! Deterministic task generator with a controlled memory size.
//!
//! Each task stores `n` facts about people across sessions, 5 facts per
//! session and one memory write per session (as an agent committing memory at
//! session end, the same granularity as the LongMemEval loader), then asks
//! one question:
//! - recall: about a fact stated early, with many distractors after it;
//! - updates: about a fact that was changed in a final session.
//!
//! Growing `n` past the token budget is what tests H4 (does Markdown degrade
//! faster as memory grows?). Same seed, same tasks.

use crate::memory::{Fact, OracleRecord};
use crate::tasks::{Event, Task};
use std::collections::HashSet;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick(&mut self, xs: &[&'static str]) -> &'static str {
        xs[self.below(xs.len())]
    }
}

const PEOPLE: &[&str] = &[
    "Maria", "Jonas", "Priya", "Marco", "Aisha", "Lukas", "Chen", "Sofia", "Omar", "Elena",
    "Tomas", "Yuki", "Fatima", "Liam", "Nora", "Mateo", "Ingrid", "Kofi", "Hana", "Ravi",
    "Clara", "Dmitri", "Leila", "Pablo", "Greta", "Arjun", "Mei", "Felix", "Zara", "Hugo",
    "Amara", "Oskar", "Lina", "Jamal", "Freya", "Diego", "Saanvi", "Emil", "Rosa", "Kenji",
];

const CITIES: &[&str] = &[
    "Riga", "Lisbon", "Porto", "Tallinn", "Vilnius", "Krakow", "Ghent", "Bergen", "Malmo",
    "Turku", "Graz", "Brno", "Ljubljana", "Zagreb", "Split", "Valencia", "Bilbao", "Lyon",
    "Nantes", "Leipzig", "Bremen", "Utrecht", "Aarhus", "Tartu", "Kaunas", "Gdansk", "Salzburg",
    "Bologna", "Verona", "Cork",
];

const SURNAMES: &[&str] = &[
    "Novak", "Berzins", "Okafor", "Lindqvist", "Moreau", "Kowalski", "Haddad", "Tanaka",
    "Ferreira", "Petrov", "Schmidt", "Rossi", "Nakamura", "Jensen", "Ozols", "Silva", "Kaplan",
    "Dubois", "Varga", "Horvat", "Larsen", "Costa", "Ivanova", "Meyer", "Quinn", "Reyes",
    "Sato", "Torres", "Weber", "Young",
];

const ADJECTIVES: &[&str] = &[
    "amber", "silent", "rapid", "golden", "hidden", "lunar", "crimson", "frozen", "silver",
    "wild", "quiet", "bright", "iron", "velvet", "hollow", "northern", "copper", "electric",
    "misty", "solar",
];

const ANIMALS: &[&str] = &[
    "falcon", "otter", "lynx", "heron", "badger", "orca", "raven", "bison", "gecko", "marten",
    "puffin", "stoat", "ibis", "jackal", "koala", "lemur", "moose", "newt", "osprey", "panda",
];

const DISHES: &[&str] = &[
    "mushroom risotto", "chicken shawarma", "pad thai", "beet salad", "lentil soup",
    "salmon poke", "veggie burrito", "ramen", "falafel wrap", "caesar salad", "pho",
    "margherita pizza", "bibimbap", "goulash", "paella", "chili con carne", "tofu curry",
    "fish tacos", "pierogi", "shakshuka", "katsu curry", "minestrone", "burrata salad",
    "cobb salad", "dal makhani", "pesto pasta", "tom yum", "gnocchi", "quiche", "dumplings",
];

fn g_room(r: &mut Rng) -> String {
    format!("Room {}", 100 + r.below(900))
}
fn g_extension(r: &mut Rng) -> String {
    format!("ext {}", 1000 + r.below(9000))
}
fn g_parking(r: &mut Rng) -> String {
    format!("P-{}", 1 + r.below(400))
}
fn g_laptop(r: &mut Rng) -> String {
    format!("LT-{}", 10000 + r.below(90000))
}
fn g_locker(r: &mut Rng) -> String {
    format!("locker {}", 1 + r.below(600))
}
fn g_badge(r: &mut Rng) -> String {
    format!("B-{}", 100000 + r.below(900000))
}
fn g_city(r: &mut Rng) -> String {
    r.pick(CITIES).to_string()
}
fn g_codename(r: &mut Rng) -> String {
    format!("{} {}", r.pick(ADJECTIVES), r.pick(ANIMALS))
}
fn g_manager(r: &mut Rng) -> String {
    format!("Dr. {}", r.pick(SURNAMES))
}
fn g_lunch(r: &mut Rng) -> String {
    r.pick(DISHES).to_string()
}

struct Attr {
    name: &'static str,
    gen: fn(&mut Rng) -> String,
}

const ATTRS: &[Attr] = &[
    Attr { name: "office room", gen: g_room },
    Attr { name: "desk extension", gen: g_extension },
    Attr { name: "parking spot", gen: g_parking },
    Attr { name: "laptop asset tag", gen: g_laptop },
    Attr { name: "gym locker", gen: g_locker },
    Attr { name: "badge number", gen: g_badge },
    Attr { name: "home city", gen: g_city },
    Attr { name: "project codename", gen: g_codename },
    Attr { name: "manager", gen: g_manager },
    Attr { name: "usual lunch order", gen: g_lunch },
];

const FACTS_PER_SESSION: usize = 5;

/// Generate `per_family` recall tasks and `per_family` update tasks for each
/// memory size.
pub fn generate(sizes: &[usize], per_family: usize, seed: u64) -> Vec<Task> {
    let max = PEOPLE.len() * ATTRS.len();
    let mut tasks = Vec::new();
    for &n in sizes {
        let n = n.clamp(1, max);
        for k in 0..per_family {
            for (fi, family) in ["recall", "updates"].iter().enumerate() {
                let mut rng = Rng::new(
                    seed ^ (n as u64).wrapping_mul(1_000_003)
                        ^ (k as u64).wrapping_mul(7_919)
                        ^ ((fi as u64 + 1) << 40),
                );
                tasks.push(build(&mut rng, n, k, family));
            }
        }
    }
    tasks
}

/// A value not used yet in this task, so a right answer can't happen by
/// coincidence. Falls back to a repeat if a small value pool is exhausted.
fn fresh(rng: &mut Rng, used: &mut HashSet<String>, attr: usize) -> String {
    for _ in 0..50 {
        let v = (ATTRS[attr].gen)(rng);
        if used.insert(v.clone()) {
            return v;
        }
    }
    (ATTRS[attr].gen)(rng)
}

fn build(rng: &mut Rng, n: usize, k: usize, family: &str) -> Task {
    let mut pairs: Vec<(usize, usize)> = (0..PEOPLE.len())
        .flat_map(|p| (0..ATTRS.len()).map(move |a| (p, a)))
        .collect();
    for i in (1..pairs.len()).rev() {
        let j = rng.below(i + 1);
        pairs.swap(i, j);
    }
    pairs.truncate(n);

    let mut used = HashSet::new();
    let facts: Vec<(usize, usize, String)> = pairs
        .iter()
        .map(|&(p, a)| (p, a, fresh(rng, &mut used, a)))
        .collect();

    let mut events: Vec<Event> = facts
        .chunks(FACTS_PER_SESSION)
        .enumerate()
        .map(|(i, chunk)| session_event(chunk, (i + 1) as u32, false))
        .collect();
    let last_session = n.div_ceil(FACTS_PER_SESSION) as u32;

    let question = if family == "recall" {
        let t = rng.below((n / 5).max(1));
        let (p, a, v) = &facts[t];
        Event::Question {
            query: format!("What is {}'s {}?", PEOPLE[*p], ATTRS[*a].name),
            expected: v.clone(),
            stale: Vec::new(),
            abstention: false,
        }
    } else {
        let t = rng.below(n);
        let (p, a, old) = &facts[t];
        let new = fresh(rng, &mut used, *a);
        events.push(session_event(&[(*p, *a, new.clone())], last_session + 1, true));
        Event::Question {
            query: format!("What is {}'s {}?", PEOPLE[*p], ATTRS[*a].name),
            expected: new,
            stale: vec![old.clone()],
            abstention: false,
        }
    };
    events.push(question);

    Task {
        id: format!("syn-{family}-n{n}-{k}"),
        family: family.to_string(),
        group: format!("n={n}"),
        events,
    }
}

/// One session's worth of facts as a single write: one fact per line, with
/// ground-truth records kept for the oracle ablation.
fn session_event(facts: &[(usize, usize, String)], session: u32, update: bool) -> Event {
    let mut lines = Vec::new();
    let mut records = Vec::new();
    for (p, a, value) in facts {
        let person = PEOPLE[*p];
        let attr = ATTRS[*a].name;
        lines.push(if update {
            format!("{person}'s {attr} is now {value}.")
        } else {
            format!("{person}'s {attr} is {value}.")
        });
        records.push(OracleRecord {
            subject: person.to_lowercase(),
            attribute: attr.to_string(),
            value: value.clone(),
        });
    }
    Event::Statement {
        fact: Fact {
            statement: lines.join("\n"),
            session,
            date: None,
            subject: None,
            attribute: None,
            value: None,
            records,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_tasks() {
        let a = serde_json::to_string(&generate(&[10, 50], 2, 7)).unwrap();
        let b = serde_json::to_string(&generate(&[10, 50], 2, 7)).unwrap();
        assert_eq!(a, b);
        let c = serde_json::to_string(&generate(&[10, 50], 2, 8)).unwrap();
        assert_ne!(a, c);
    }

    #[test]
    fn sizes_and_families_are_right() {
        let tasks = generate(&[10, 200], 3, 1);
        assert_eq!(tasks.len(), 2 * 3 * 2);
        // memory_size counts writes: 200 facts in 40 sessions + 1 update.
        let upd = tasks.iter().find(|t| t.id == "syn-updates-n200-0").unwrap();
        assert_eq!(upd.memory_size(), 41);
        assert_eq!(upd.group, "n=200");
        let rec = tasks.iter().find(|t| t.id == "syn-recall-n10-0").unwrap();
        assert_eq!(rec.memory_size(), 2);
        let stored: usize = rec
            .events
            .iter()
            .filter_map(|e| match e {
                Event::Statement { fact } => fact.oracle().map(|r| r.len()),
                _ => None,
            })
            .sum();
        assert_eq!(stored, 10);
        match rec.events.last().unwrap() {
            Event::Question { stale, .. } => assert!(stale.is_empty()),
            _ => panic!("last event should be the question"),
        }
    }
}
