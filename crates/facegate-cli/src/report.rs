//! `facegate report`: summarise a report, or gate it against a baseline.

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::Args;
use facegate_core::Config;
use facegate_eval::regression;
use facegate_eval::report::EvalReport;

use crate::eval::print_summary;

#[derive(Args)]
pub struct ReportArgs {
    /// Baseline report; exit non-zero if the current report regresses.
    #[arg(long)]
    compare: Option<PathBuf>,
    /// Report to check (written by `facegate eval`).
    #[arg(long, default_value = "results/latest.json")]
    current: PathBuf,
    /// Tolerated absolute FNMR increase (default: `[regression] tolerance`).
    #[arg(long)]
    tolerance: Option<f64>,
    /// Print the comparison as JSON.
    #[arg(long)]
    json: bool,
}

pub fn run(cfg: &Config, args: &ReportArgs) -> Result<ExitCode> {
    let current = EvalReport::load(&args.current)?;
    let Some(baseline_path) = &args.compare else {
        print_summary(&current);
        return Ok(ExitCode::SUCCESS);
    };
    let baseline = EvalReport::load(baseline_path)?;
    let tolerance = args.tolerance.unwrap_or(cfg.regression.tolerance);
    let cmp = regression::compare(&baseline, &current, tolerance);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&cmp)?);
    } else {
        println!(
            "baseline {} ({} {}) vs current {} ({} {})",
            baseline_path.display(),
            baseline.model.tag,
            baseline.date,
            args.current.display(),
            current.model.tag,
            current.date
        );
        print!("{}", cmp.render());
    }
    Ok(if cmp.pass {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}
