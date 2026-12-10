//! `facegate verify | eval | bench | report`

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::{Parser, Subcommand};
use facegate_core::pipeline::load_rgb;
use facegate_core::{Config, Decision, Engine};

#[derive(Parser)]
#[command(
    name = "facegate",
    version,
    about = "On-device face verification engine"
)]
struct Cli {
    /// Configuration file.
    #[arg(long, global = true, default_value = "configs/default.toml")]
    config: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compare two face images and print the score and decision.
    Verify {
        a: PathBuf,
        b: PathBuf,
        /// Print the outcome as JSON.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    let cfg = Config::load(&cli.config)?;
    match cli.command {
        Command::Verify { a, b, json } => verify(&cfg, &a, &b, json),
    }
}

fn verify(cfg: &Config, a: &PathBuf, b: &PathBuf, json: bool) -> Result<ExitCode> {
    let mut engine = Engine::new(cfg)?;
    let outcome = engine.verify(&load_rgb(a)?, &load_rgb(b)?)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&outcome)?);
    } else {
        match outcome.score {
            Some(s) => println!("score     {s:.4} (threshold {:.4})", outcome.threshold),
            None => println!("score     n/a"),
        }
        match &outcome.decision {
            Decision::Match => println!("decision  MATCH"),
            Decision::NoMatch => println!("decision  NO MATCH"),
            Decision::Rejected { reasons } => {
                println!("decision  REJECTED");
                for r in reasons {
                    println!("  - {r}");
                }
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}
