//! ONNX Runtime session construction shared by the detector and embedder.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{anyhow, Context, Result};
use ort::environment::Environment;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel, SessionBuilder};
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

/// Register CoreML restricted to the compute units the provider names.
/// Registration failure is an error rather than a silent CPU fallback, so a
/// "gpu" run can never quietly be a CPU run. CoreML itself still places any
/// op the chosen device does not support on the CPU.
#[cfg(target_vendor = "apple")]
fn with_coreml(builder: SessionBuilder, ep: ExecutionProvider) -> Result<SessionBuilder> {
    use ort::ep::coreml::{ComputeUnits, ModelFormat};
    use ort::ep::CoreML;

    let coreml = match ep {
        ExecutionProvider::Gpu => CoreML::default()
            .with_model_format(ModelFormat::MLProgram)
            .with_compute_units(ComputeUnits::CPUAndGPU),
        ExecutionProvider::Ane => CoreML::default()
            .with_model_format(ModelFormat::MLProgram)
            .with_compute_units(ComputeUnits::CPUAndNeuralEngine),
        _ => CoreML::default(),
    };
    builder
        .with_execution_providers([coreml.build().error_on_failure()])
        .map_err(|e| anyhow!("registering CoreML execution provider: {e}"))
}

#[cfg(not(target_vendor = "apple"))]
fn with_coreml(_builder: SessionBuilder, ep: ExecutionProvider) -> Result<SessionBuilder> {
    Err(anyhow!(
        "execution_provider = \"{}\" uses CoreML and is only available on Apple platforms",
        ep.name()
    ))
}

/// Build a session for `model` with the configured threads and execution provider.
pub fn session(model: &Path, rt: &RuntimeConfig) -> Result<Session> {
    if !model.exists() {
        return Err(anyhow!(
            "model {} not found; run scripts/fetch.sh first",
            model.display()
        ));
    }
    let builder = Session::builder(environment()?)
        .map_err(|e| anyhow!("session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| anyhow!("optimization level: {e}"))?
        .with_intra_threads(rt.intra_threads.max(1))
        .map_err(|e| anyhow!("intra threads: {e}"))?;
    // ort's default device policy is `MaxEfficiency`, which on macOS always
    // registers CoreML. Turn that off so "cpu" means ONNX Runtime's own CPU
    // provider and nothing is accelerated unless the config asks for it.
    let builder = builder
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|e| anyhow!("device policy: {e}"))?;
    let mut builder = if rt.execution_provider == ExecutionProvider::Cpu {
        builder
    } else {
        with_coreml(builder, rt.execution_provider)?
    };

    builder
        .commit_from_file(model)
        .with_context(|| format!("loading model {}", model.display()))
}
