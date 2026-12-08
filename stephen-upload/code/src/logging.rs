use anyhow::Result;
use serde::Serialize;
use std::fs;
use std::path::PathBuf;

/// Writes one JSON file per logged record into `logs/<run_id>/`, so every raw
/// request/response is auditable for reproducibility.
pub struct RunLogger {
    dir: PathBuf,
    seq: usize,
}

impl RunLogger {
    pub fn new(run_id: &str) -> Result<Self> {
        let dir = PathBuf::from("logs").join(run_id);
        fs::create_dir_all(&dir)?;
        Ok(Self { dir, seq: 0 })
    }

    pub fn log<T: Serialize>(&mut self, record: &T) -> Result<()> {
        self.seq += 1;
        let path = self.dir.join(format!("{:05}.json", self.seq));
        fs::write(path, serde_json::to_vec_pretty(record)?)?;
        Ok(())
    }
}

/// A timestamp-based run id, e.g. `20261201-143355`.
pub fn run_id() -> String {
    // pid suffix: two runs started in the same second must not share a log folder
    format!("{}-{}", chrono::Utc::now().format("%Y%m%d-%H%M%S"), std::process::id())
}
