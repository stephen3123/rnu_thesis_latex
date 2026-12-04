mod agent;
mod config;
mod eval;
mod logging;
mod longmemeval;
mod memory;
mod metrics;
mod model;
mod prompts;
mod synthetic;
mod tasks;

use anyhow::{anyhow, bail, Result};
use clap::Parser;
use config::{Cli, JudgeMode, KeyedWrite, MdWrite, Source};
use memory::MemoryArm;
use metrics::Agg;
use model::ModelClient;
use std::collections::BTreeMap;
use tasks::Task;

const ARMS: &[&str] = &["markdown", "keyed"];
const CONFIRM_ABOVE_CALLS: usize = 200;

fn load_tasks(cli: &Cli) -> Result<Vec<Task>> {
    match cli.source {
        Source::Sample => {
            let mut all = Vec::new();
            for f in cli.task_list() {
                all.extend(tasks::load_tasks(&f)?);
            }
            Ok(all)
        }
        Source::Synthetic => Ok(synthetic::generate(
            &cli.size_list(),
            cli.synthetic_tasks,
            cli.seed,
        )),
        Source::Longmemeval => longmemeval::load(
            &cli.longmemeval,
            cli.lme_limit,
            cli.lme_type_list().as_deref(),
        ),
    }
}

/// Rough number of model calls the run will make, for the cost guard.
fn planned_calls(cli: &Cli, tasks: &[Task], arms: &[String], budgets: usize) -> usize {
    let writes: usize = tasks.iter().map(Task::memory_size).sum();
    let questions: usize = tasks.iter().map(Task::question_count).sum();
    let per_question = budgets * if cli.judge == JudgeMode::Llm { 2 } else { 1 };
    let per_repeat: usize = arms
        .iter()
        .map(|arm| {
            let llm_writes = match arm.as_str() {
                "markdown" => cli.md_write == MdWrite::Rewrite,
                _ => cli.keyed_write == KeyedWrite::Llm,
            };
            (if llm_writes { writes } else { 0 }) + questions * per_question
        })
        .sum();
    per_repeat * cli.repeats
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let arms = cli.arm_list();
    if let Some(bad) = arms.iter().find(|a| !ARMS.contains(&a.as_str())) {
        bail!("unknown arm '{bad}' (expected markdown, keyed)");
    }
    let budgets = cli.budget_list();
    if budgets.is_empty() {
        bail!("--budgets has no valid numbers");
    }
    let tasks = load_tasks(&cli)?;
    if tasks.is_empty() {
        bail!("no tasks loaded; check --source and its paths");
    }
    if cli.source == Source::Longmemeval && cli.judge == JudgeMode::Exact {
        eprintln!("warning: LongMemEval answers are free-form; exact scoring undercounts. Use --judge llm for real runs.");
    }

    let writes: usize = tasks.iter().map(Task::memory_size).sum();
    let questions: usize = tasks.iter().map(Task::question_count).sum();
    let calls = planned_calls(&cli, &tasks, &arms, budgets.len());
    println!(
        "plan: {} tasks, {writes} writes, {questions} questions × {} arm(s) × {} budget(s) × {} repeat(s) → ~{calls} model calls",
        tasks.len(),
        arms.len(),
        budgets.len(),
        cli.repeats
    );
    if !cli.dry_run && calls > CONFIRM_ABOVE_CALLS && !cli.yes {
        bail!(
            "this run makes ~{calls} Bedrock calls, which costs real money. \
Re-run with --yes to go ahead, or shrink it with --lme-limit, --synthetic-tasks, --sizes or --repeats."
        );
    }

    let model = if cli.dry_run {
        ModelClient::stub()
    } else {
        let id = cli.model_id.as_deref().ok_or_else(|| {
            anyhow!("--model-id is required for a real run (a pinned model or inference-profile id; see README). Use --dry-run to test without AWS.")
        })?;
        ModelClient::bedrock(&cli.region, id).await?
    };
    let judge = match cli.judge {
        JudgeMode::Exact => None,
        JudgeMode::Llm if cli.dry_run => Some(ModelClient::stub()),
        JudgeMode::Llm => {
            let id = cli
                .judge_model
                .as_deref()
                .or(cli.model_id.as_deref())
                .ok_or_else(|| anyhow!("--judge llm needs --judge-model or --model-id"))?;
            Some(ModelClient::bedrock(&cli.region, id).await?)
        }
    };

    let run = logging::run_id();
    let mut logger = logging::RunLogger::new(&run)?;
    let mut aggs: BTreeMap<agent::Key, Agg> = BTreeMap::new();

    for arm in &arms {
        for rep in 0..cli.repeats {
            let mut mem = MemoryArm::new(arm, cli.md_write, cli.keyed_write)?;
            let cfg = agent::RunCfg {
                budgets: &budgets,
                max_tokens: cli.max_tokens,
                write_max_tokens: cli.write_max_tokens,
                judge: judge.as_ref(),
                rep,
            };
            for (i, task) in tasks.iter().enumerate() {
                eprint!(
                    "\r{arm:<8} repeat {}/{}  task {}/{}      ",
                    rep + 1,
                    cli.repeats,
                    i + 1,
                    tasks.len()
                );
                agent::run_task(task, &mut mem, &model, &cfg, &mut aggs, &mut logger).await?;
            }
        }
    }
    eprintln!();

    let mut results: Vec<&Agg> = aggs.values().collect();
    results.sort_by_key(|a| (a.arm.clone(), a.family.clone(), group_order(&a.group), a.budget));

    std::fs::create_dir_all("results")?;
    let report = serde_json::json!({
        "run": run,
        "model": model.label(),
        "judge": format!("{:?}", cli.judge),
        "judge_model": judge.as_ref().map(|j| j.label().to_string()),
        "source": format!("{:?}", cli.source),
        "md_write": format!("{:?}", cli.md_write),
        "keyed_write": format!("{:?}", cli.keyed_write),
        "budgets": budgets,
        "repeats": cli.repeats,
        "dry_run": cli.dry_run,
        "conditions": results,
    });
    std::fs::write(
        format!("results/{run}.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;

    print_table(&results, model.label(), &cli, &run);
    Ok(())
}

/// Sort "n=10" before "n=200" (numeric, not lexical).
fn group_order(group: &str) -> (u64, String) {
    let digits: String = group.chars().filter(|c| c.is_ascii_digit()).collect();
    (digits.parse().unwrap_or(0), group.to_string())
}

fn print_table(results: &[&Agg], model: &str, cli: &Cli, run: &str) {
    println!("\n=== Agent memory benchmark — run {run} ===");
    println!(
        "model: {model} · md-write: {:?} · keyed-write: {:?} · judge: {:?} · repeats: {}",
        cli.md_write, cli.keyed_write, cli.judge, cli.repeats
    );
    if cli.dry_run {
        println!("(dry run — stub model; these numbers check the pipeline, they are not a result)");
    }
    println!(
        "\n{:<8} {:<26} {:<7} {:>6} {:>4} {:>14} {:>6} {:>6} {:>5} {:>9} {:>9}",
        "arm", "family", "memory", "budget", "n", "acc ± sd", "exact", "stale", "wfail", "prompt_tk", "write_tk"
    );
    println!("{}", "-".repeat(108));
    for a in results {
        println!(
            "{:<8} {:<26} {:<7} {:>6} {:>4} {:>7.1}% ±{:>4.1} {:>5.1}% {:>5.1}% {:>5} {:>9.0} {:>9.0}",
            a.arm,
            a.family,
            a.group,
            a.budget,
            a.n,
            a.accuracy() * 100.0,
            a.accuracy_sd() * 100.0,
            a.exact_rate() * 100.0,
            a.stale_rate() * 100.0,
            a.write_failures,
            a.mean_prompt_tokens(),
            a.mean_write_tokens(),
        );
    }
    println!("\nraw logs: logs/{run}/    results: results/{run}.json");
}
