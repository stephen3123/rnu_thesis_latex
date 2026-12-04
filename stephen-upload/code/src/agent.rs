use crate::eval::{llm_judge, score};
use crate::logging::RunLogger;
use crate::memory::{estimate_tokens, MemoryArm};
use crate::metrics::Agg;
use crate::model::{ModelClient, Purpose};
use crate::prompts;
use crate::tasks::{Event, Task};
use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeMap;

/// (arm, family, group, budget)
pub type Key = (String, String, String, usize);

pub struct RunCfg<'a> {
    pub budgets: &'a [usize],
    pub max_tokens: i32,
    pub write_max_tokens: i32,
    pub judge: Option<&'a ModelClient>,
    pub rep: usize,
}

#[derive(Serialize)]
struct WriteLog<'a> {
    kind: &'static str,
    task: &'a str,
    arm: &'a str,
    rep: usize,
    session: u32,
    statement: &'a str,
    model_output: &'a str,
    tokens: u64,
    failed: bool,
}

#[derive(Serialize)]
struct QuestionLog<'a> {
    kind: &'static str,
    task: &'a str,
    family: &'a str,
    group: &'a str,
    arm: &'a str,
    rep: usize,
    budget: usize,
    query: &'a str,
    expected: &'a str,
    abstention: bool,
    retrieved: &'a str,
    retrieved_tokens: usize,
    answer: &'a str,
    correct: bool,
    exact: bool,
    stale: bool,
    judged_by_llm: bool,
    prompt_tokens: u32,
    output_tokens: u32,
    latency_ms: u128,
}

fn agg_for<'m>(
    aggs: &'m mut BTreeMap<Key, Agg>,
    arm: &str,
    task: &Task,
    budget: usize,
) -> &'m mut Agg {
    aggs.entry((
        arm.to_string(),
        task.family.clone(),
        task.group.clone(),
        budget,
    ))
    .or_insert_with(|| Agg {
        arm: arm.to_string(),
        family: task.family.clone(),
        group: task.group.clone(),
        budget,
        ..Default::default()
    })
}

/// Replay one task through a memory arm. Memory is built once per task and
/// queried at every budget, so write cost doesn't scale with the number of
/// budgets (it is recorded under each budget's condition).
pub async fn run_task(
    task: &Task,
    memory: &mut MemoryArm,
    model: &ModelClient,
    cfg: &RunCfg<'_>,
    aggs: &mut BTreeMap<Key, Agg>,
    logger: &mut RunLogger,
) -> Result<()> {
    memory.reset()?;
    let arm = memory.name();

    for event in &task.events {
        match event {
            Event::Statement { fact } => {
                let out = memory.write(fact, model, cfg.write_max_tokens).await?;
                for &budget in cfg.budgets {
                    let agg = agg_for(aggs, arm, task, budget);
                    agg.write_calls += 1;
                    agg.write_failures += out.failed as usize;
                    agg.sum_write_tokens += out.tokens;
                }
                logger.log(&WriteLog {
                    kind: "write",
                    task: &task.id,
                    arm,
                    rep: cfg.rep,
                    session: fact.session,
                    statement: &fact.statement,
                    model_output: &out.raw,
                    tokens: out.tokens,
                    failed: out.failed,
                })?;
            }
            Event::Question {
                query,
                expected,
                stale,
                abstention,
            } => {
                for &budget in cfg.budgets {
                    let context = memory.retrieve(query, budget)?;
                    let retrieved_tokens = estimate_tokens(&context);
                    let user = prompts::answer_user(&context, query);
                    let resp = model
                        .ask(Purpose::Answer, prompts::ANSWER_SYSTEM, &user, cfg.max_tokens)
                        .await?;

                    let s = score(&resp.text, expected, stale, *abstention);
                    let (correct, judge_tokens) = match cfg.judge {
                        Some(j) => llm_judge(j, query, expected, &resp.text, *abstention).await?,
                        None => (s.correct, 0),
                    };

                    let agg = agg_for(aggs, arm, task, budget);
                    agg.n += 1;
                    agg.correct += correct as usize;
                    agg.exact += s.exact as usize;
                    agg.stale += s.stale as usize;
                    agg.abstained += s.abstained as usize;
                    agg.sum_prompt_tokens += resp.input_tokens as u64;
                    agg.sum_output_tokens += resp.output_tokens as u64;
                    agg.sum_retrieved_tokens += retrieved_tokens as u64;
                    agg.sum_judge_tokens += judge_tokens;
                    agg.sum_latency_ms += resp.latency_ms;
                    agg.record_repeat(cfg.rep, correct);

                    logger.log(&QuestionLog {
                        kind: "question",
                        task: &task.id,
                        family: &task.family,
                        group: &task.group,
                        arm,
                        rep: cfg.rep,
                        budget,
                        query,
                        expected,
                        abstention: *abstention,
                        retrieved: &context,
                        retrieved_tokens,
                        answer: &resp.text,
                        correct,
                        exact: s.exact,
                        stale: s.stale,
                        judged_by_llm: cfg.judge.is_some(),
                        prompt_tokens: resp.input_tokens,
                        output_tokens: resp.output_tokens,
                        latency_ms: resp.latency_ms,
                    })?;
                }
            }
        }
    }
    Ok(())
}
