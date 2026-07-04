#![allow(dead_code)]

use std::time::Instant;

/// Median per-sample `Instant` floor (ns): the overhead the measurement loop adds
/// to every timed op by bracketing it with `Instant::now()` calls. Report this so
/// readers know the absolute floor under the percentiles.
pub fn calibrate_floor_ns(iters: usize) -> u64 {
    let mut s = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        // One intermediate now() stands in for the op; t0.elapsed() is a third
        // now(), so this brackets the same ~2 calls a real sample pays.
        let _ = Instant::now();
        s.push(t0.elapsed().as_nanos() as u64);
    }
    s.sort_unstable();
    s[s.len() / 2]
}

/// Default sample count for [`report_floor_ns`] - enough for a stable median, cheap
/// (sub-millisecond) at startup.
pub const FLOOR_ITERS: usize = 200_000;

/// Measure the per-sample `Instant` floor once and announce it on stderr as a
/// machine-scrapeable `instant_floor_ns=<n>` line.
pub fn report_floor_ns() -> u64 {
    let floor = calibrate_floor_ns(FLOOR_ITERS);
    eprintln!("instant_floor_ns={floor}");
    floor
}

/// Nearest-rank `q`-quantile (`q` in `[0, 1]`) of a pre-sorted slice.
pub fn quantile(sorted: &[u64], q: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = (q * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

/// Mean of a slice.
pub fn mean(xs: &[u64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<u64>() as f64 / xs.len() as f64
}

/// Samples from `R` independent measurement runs, each pre-sorted ascending.
#[derive(Default)]
pub struct Runs {
    runs: Vec<Vec<u64>>,
}

impl Runs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one run's samples (will be sorted if not already).
    pub fn push(&mut self, mut samples: Vec<u64>) {
        samples.sort_unstable();
        self.runs.push(samples);
    }

    pub fn reps(&self) -> usize {
        self.runs.len()
    }

    /// `(median, min, max)` of the per-run `q`-quantile across all runs.
    pub fn quantile(&self, q: f64) -> Spread {
        let mut per_run: Vec<u64> = self.runs.iter().map(|r| quantile(r, q)).collect();
        Spread::of(&mut per_run)
    }

    /// `(median, min, max)` of the per-run mean across all runs.
    pub fn mean(&self) -> SpreadF {
        let mut per_run: Vec<f64> = self.runs.iter().map(|r| mean(r)).collect();
        per_run.sort_by(|a, b| a.partial_cmp(b).unwrap());
        SpreadF {
            median: per_run[per_run.len() / 2],
            min: per_run[0],
            max: per_run[per_run.len() - 1],
        }
    }
}

/// Median + observed range of an integer metric across runs.
#[derive(Clone, Copy)]
pub struct Spread {
    pub median: u64,
    pub min: u64,
    pub max: u64,
}

impl Spread {
    fn of(per_run: &mut [u64]) -> Self {
        per_run.sort_unstable();
        Spread {
            median: per_run[per_run.len() / 2],
            min: per_run[0],
            max: per_run[per_run.len() - 1],
        }
    }
}

/// Median + observed range of a float metric across runs.
#[derive(Clone, Copy)]
pub struct SpreadF {
    pub median: f64,
    pub min: f64,
    pub max: f64,
}

/// Run `one` `reps` times, collecting each run's samples. `one` should build a
/// fresh allocator + pool and return that run's per-op latencies (any order).
pub fn repeat(reps: usize, mut one: impl FnMut() -> Vec<u64>) -> Runs {
    let mut runs = Runs::new();
    for _ in 0..reps {
        runs.push(one());
    }
    runs
}

/// `(median, min, max)` of a float metric (e.g. throughput or success rate)
/// collected once per run.
pub fn spread_f(xs: &mut [f64]) -> SpreadF {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    SpreadF {
        median: xs[xs.len() / 2],
        min: xs[0],
        max: xs[xs.len() - 1],
    }
}

/// `(median, min, max)` of an integer metric collected once per run.
pub fn spread_u(xs: &mut [u64]) -> Spread {
    Spread::of(xs)
}

/// Read a `usize` from an env var, falling back to `default`. Malformed values
/// fail immediately instead of silently changing a benchmark grid.
pub fn env_usize(key: &str, default: usize) -> usize {
    match std::env::var(key) {
        Ok(value) => value
            .parse::<usize>()
            .unwrap_or_else(|_| panic!("{key} contains invalid value {value:?}")),
        Err(_) => default,
    }
}
