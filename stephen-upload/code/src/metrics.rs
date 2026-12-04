use serde::Serialize;

/// Aggregated metrics for one condition: (arm, family, group, budget).
#[derive(Debug, Default, Clone, Serialize)]
pub struct Agg {
    pub arm: String,
    pub family: String,
    pub group: String,
    pub budget: usize,
    pub n: usize,
    pub correct: usize,
    pub exact: usize,
    pub stale: usize,
    pub abstained: usize,
    pub write_calls: usize,
    pub write_failures: usize,
    pub sum_prompt_tokens: u64,
    pub sum_output_tokens: u64,
    pub sum_retrieved_tokens: u64,
    pub sum_write_tokens: u64,
    pub sum_judge_tokens: u64,
    pub sum_latency_ms: u128,
    /// [correct, n] for each repeat, for the across-run standard deviation.
    pub per_repeat: Vec<[usize; 2]>,
}

impl Agg {
    pub fn record_repeat(&mut self, rep: usize, correct: bool) {
        if self.per_repeat.len() <= rep {
            self.per_repeat.resize(rep + 1, [0, 0]);
        }
        self.per_repeat[rep][1] += 1;
        if correct {
            self.per_repeat[rep][0] += 1;
        }
    }

    pub fn accuracy(&self) -> f64 {
        ratio(self.correct, self.n)
    }

    pub fn exact_rate(&self) -> f64 {
        ratio(self.exact, self.n)
    }

    pub fn stale_rate(&self) -> f64 {
        ratio(self.stale, self.n)
    }

    pub fn mean_prompt_tokens(&self) -> f64 {
        mean(self.sum_prompt_tokens as f64, self.n)
    }

    pub fn mean_write_tokens(&self) -> f64 {
        mean(self.sum_write_tokens as f64, self.write_calls)
    }

    /// Sample standard deviation of accuracy across repeats (0 if < 2 runs).
    pub fn accuracy_sd(&self) -> f64 {
        let accs: Vec<f64> = self
            .per_repeat
            .iter()
            .filter(|r| r[1] > 0)
            .map(|r| r[0] as f64 / r[1] as f64)
            .collect();
        if accs.len() < 2 {
            return 0.0;
        }
        let m = accs.iter().sum::<f64>() / accs.len() as f64;
        let var = accs.iter().map(|a| (a - m).powi(2)).sum::<f64>() / (accs.len() - 1) as f64;
        var.sqrt()
    }
}

fn ratio(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        num as f64 / den as f64
    }
}

fn mean(sum: f64, n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        sum / n as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sd_across_repeats() {
        let mut a = Agg::default();
        for (rep, ok) in [(0, true), (0, true), (1, true), (1, false)] {
            a.record_repeat(rep, ok);
        }
        // accuracies 1.0 and 0.5 -> sd = 0.3536
        assert!((a.accuracy_sd() - 0.353_553).abs() < 1e-5);
    }
}
