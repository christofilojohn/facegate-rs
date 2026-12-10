//! ONNX Runtime session construction shared by the detector and embedder.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{anyhow, Context, Result};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;

use crate::config::{ExecutionProvider, RuntimeConfig};

static ENV: OnceLock<Environment> = OnceLock::new();

fn environment() -> Result<&'static Environment> {
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("facegate")
        .build()
        .map_err(|e| anyhow!("creating ONNX Runtime environment: {e}"))?;
    Ok(ENV.get_or_init(|| env))
}

/// Build a session for `model` with the configured threads and execution provider.
pub fn session(model: &Path, rt: &RuntimeConfig) -> Result<Session> {
    if !model.exists() {
        return Err(anyhow!(
            "model {} not found; run scripts/fetch.sh first",
            model.display()
        ));
    }
    let mut builder = Session::builder(environment()?)
        .map_err(|e| anyhow!("session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| anyhow!("optimization level: {e}"))?
        .with_intra_threads(rt.intra_threads.max(1))
        .map_err(|e| anyhow!("intra threads: {e}"))?;

    if rt.execution_provider == ExecutionProvider::Coreml {
        #[cfg(feature = "coreml")]
        {
            builder = builder
                .with_execution_providers([ort::ep::CoreML::default().build().error_on_failure()])
                .map_err(|e| anyhow!("registering CoreML execution provider: {e}"))?;
        }
        #[cfg(not(feature = "coreml"))]
        return Err(anyhow!(
            "execution_provider = \"coreml\" needs a build with `--features coreml`"
        ));
    }

    builder
        .commit_from_file(model)
        .with_context(|| format!("loading model {}", model.display()))
}
