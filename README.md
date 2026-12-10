# facegate-rs

[![CI](https://github.com/christofilojohn/facegate-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/christofilojohn/facegate-rs/actions/workflows/ci.yml)

An on-device face verification engine in Rust: YuNet detection, 5-point alignment, a classical-CV quality gate, ArcFace embeddings, and an evaluation harness built for production decisions (operating points, calibration, cohort slicing, regression checks), with FP32 vs INT8 benchmarks on Apple Silicon.

This README is written as an experiment report. Every number comes from a run on 2026-12-10 and is stored as JSON under [`results/`](results/).

> **Licence of the weights.** The ArcFace model (`w600k_r50.onnx`, InsightFace `buffalo_l`) is released for **non-commercial research only**. The code here is MIT; the weights are not, and nothing in this repository may be used commercially with them. This is not a production biometric system.

## Summary

| Question | Answer | Evidence |
|---|---|---|
| Does the pipeline reproduce ArcFace R50 on LFW? | Yes: **99.85% ± 0.17%** accuracy, FNMR **0.27%** at FMR = 1e-3 | [§5.1](#51-overall) |
| Does a classical quality gate lower FNMR at fixed FMR? | **No**, not on LFW: it rejects 22.0% of pairs and FNMR does not improve | [§5.3](#53-quality-gate-study) |
| Is dynamic INT8 worth shipping? | **Not as built**: 4× smaller, same accuracy, but no faster than FP32 on one CPU thread (86 vs 82 ms), and CoreML cannot accelerate it | [§5.4](#54-fp32-vs-int8) |
| Does hardware acceleration help? | Yes, by a lot: the embedder takes 82 ms on the CPU provider, 1.9 ms under CoreML, and 3.5 ms with CoreML restricted to CPU + GPU, at the same accuracy | [§5.5](#55-gpu-and-neural-engine) |
| Biggest accuracy lever found | Face *selection*, not the model: "largest face" costs 1.3 pp FNMR on LFW | [§5.1](#51-overall) |

> **Correction, 2026-12-10.** Earlier versions of this report labelled some results "CPU" that were not. The `ort` crate's default device policy registers CoreML on macOS unless told otherwise, so every `cpu` run was in fact CoreML (the profiler showed the Neural Engine in use). The claims built on that were wrong: FP32 does not take 1.8 ms on one CPU thread, INT8 is not 31× slower than FP32 on the CPU, and the GPU is not slower than the CPU. The setting is fixed ([`runtime.rs`](crates/facegate-core/src/runtime.rs)), the main LFW evaluation and the `cpu` benchmarks have been re-run on the real CPU provider, and the tables below are relabelled. What has **not** been re-run is listed in [§7](#7-limitations).

## 1. Problem and constraints

Verify that two face images show the same person, entirely on device: no network round trip, bounded latency and memory, and an explicit way to refuse bad captures rather than guess.

The budgets below are **assumptions I set for this exercise**, not requirements from anyone:

| Budget | Assumed target | CPU provider, 1 thread | CoreML |
|---|---|---|---|
| End-to-end latency per image, p95 | < 100 ms | **108.6 ms**, over budget | 7.0 ms |
| Memory | < 500 MB | 338 MB steady state, 392 MB peak | 491 MB steady state; **1119 MB peak** while the model loads, over budget |
| Model size on disk | as small as possible | 174.4 MB embedder + 0.2 MB detector | same |

Measured with FP32 on an M4 Max ([§5.5](#55-gpu-and-neural-engine)). Neither configuration meets both budgets.

A laptop-class M4 Max is not a phone. The latency headroom here should not be read as a mobile result (see [§7](#7-limitations)).

## 2. System

```mermaid
flowchart LR
    A[Image] --> B[Detect<br/>YuNet 640x640]
    B --> C[Select face<br/>largest or centre-most]
    C --> D[Align<br/>5-point Umeyama<br/>to 112x112]
    D --> E[Quality gate<br/>sharpness, exposure,<br/>contrast, size, pose]
    D --> F[Embed<br/>ArcFace R50, 512-d]
    F --> G[L2-normalise]
    G --> H[Cosine score]
    E -->|fail| R[Rejected<br/>with reasons]
    H --> I{score > threshold}
    I -->|yes| M[Match]
    I -->|no| N[No match]
```

```
crates/facegate-core   detect, align, quality, embed, pipeline   (library)
crates/facegate-eval   metrics, 10-fold protocol, calibration, slicing, plots, regression gate
crates/facegate-cli    facegate verify | eval | bench | report
crates/facegate-live   facegate-live: continuous camera verification in a small window
benches/stages.rs      criterion per-stage benchmarks
scripts/fetch.sh       checksum-verified model and LFW download
tools/quantize.py      dynamic INT8 quantization
fixtures/              200-pair embedding fixture and its baseline, for CI
results/               the JSON and plots behind every table below
```

## 3. Method

**Detector.** YuNet (`face_detection_yunet_2023mar.onnx`, opencv_zoo, MIT). The image is letterboxed to 640×640 BGR; the three stride grids (8/16/32) are decoded to boxes and five landmarks, score = √(cls·obj), then greedy NMS at IoU 0.3 ([`detect.rs`](crates/facegate-core/src/detect.rs)).

**Face selection.** Configurable: `largest` (the deployment default, the person closest to the camera) or `center` (nearest the image centre). The LFW protocol uses `center`; [§5.1](#51-overall) explains why this deviates from the original plan.

**Alignment.** Least-squares similarity transform (Umeyama) from the five landmarks to the standard ArcFace 112×112 template, then a bilinear warp with `imageproc` ([`align.rs`](crates/facegate-core/src/align.rs)). A unit test checks that a known point set maps back within 1e-3.

**Quality gate.** Pure Rust, no learned components, computed on the aligned grey crop the embedder sees ([`quality.rs`](crates/facegate-core/src/quality.rs)):

| Check | Definition | Default limit |
|---|---|---|
| Sharpness | variance of the 4-neighbour Laplacian | ≥ 60 |
| Exposure | mean grey level; share of pixels ≤ 5 or ≥ 250 | mean in [50, 205]; clipped ≤ 20% |
| Contrast | standard deviation of grey level | ≥ 25 |
| Face size | inter-ocular distance in source pixels | ≥ 30 px |
| Pose | yaw from the nose offset along the eye line; roll from the eye line | \|yaw\| ≤ 30°, \|roll\| ≤ 25° |

The gate returns `QualityReport { scores, pass, reasons }`. The limits were set once from first principles and unlabelled quality distributions, and were **not tuned against verification labels**. The yaw value is a geometric proxy (it assumes nose-tip depth ≈ half the inter-pupillary distance) and is not calibrated against ground-truth pose.

**Embedder and score.** ArcFace R50 on the aligned RGB crop scaled to [-1, 1]; the 512-d output is L2-normalised and two faces are compared by cosine similarity. Decision rule everywhere: **match iff score > threshold**.

## 4. Evaluation methodology

**Protocol.** LFW, official `pairs.txt`: 6,000 pairs (3,000 genuine, 3,000 impostor) in 10 identity-disjoint folds, 7,701 distinct images. Images are the original (un-funneled) LFW, so detection and alignment are part of what is measured.

**Leakage prevention.** For each held-out fold, every data-dependent choice is made on the other nine folds only: the accuracy threshold, the thresholds at FMR = 1e-2 and 1e-3, and the Platt parameters. Each pair gets exactly one out-of-fold decision. A unit test poisons one fold's impostor scores and asserts that fold's own threshold does not move ([`protocol.rs`](crates/facegate-eval/src/protocol.rs)).

**Operating point.** FMR = 1e-3 is the headline; FMR = 1e-2 is reported alongside. The threshold at a target FMR is the lowest one whose training-fold FMR does not exceed the target. FNMR is pooled over the 3,000 out-of-fold genuine decisions.

**Resolution limit.** With 2,700 training impostors per fold, FMR = 1e-3 allows two false matches, so that threshold is set by the third-highest impostor score. LFW cannot resolve FMR below about 1e-3; the realised FMR is reported next to every FNMR so this is visible.

**Confidence intervals.** 95% percentile bootstrap, 1,000 resamples over genuine pairs, fixed seed. The intervals treat thresholds as fixed.

**Failure to acquire.** A pair with an undetected face is scored as a non-match and counts against FNMR. On LFW this never happened (0 of 7,701 images).

**Calibration.** Platt scaling `P(same) = σ(a·cos + b)` fitted on the training folds with Platt's smoothed targets; expected calibration error (10 equal-width bins) is computed on out-of-fold probabilities.

## 5. Results

### 5.1 Overall

FP32 on the ONNX Runtime CPU provider. Source: [`results/eval_fp32_2026-12-10.json`](results/eval_fp32_2026-12-10.json) (identical copy committed as the regression baseline, [`results/baseline.json`](results/baseline.json)).

| Metric | Value |
|---|---|
| Accuracy (10-fold, threshold from 9 folds) | **99.85% ± 0.17%** |
| AUC | 0.99939 |
| EER | 0.23% |
| FNMR @ FMR = 1e-2 | 0.17% (5/3000), 95% CI 0.03–0.33%; realised FMR 1.03% (31/3000) |
| FNMR @ FMR = 1e-3 | **0.27% (8/3000), 95% CI 0.10–0.47%**; realised FMR 0.10% (3/3000) |
| Threshold @ FMR = 1e-3 | 0.2004 ± 0.0004 across folds. The config's `verify.threshold` is still 0.2014, from the earlier CoreML-backed run |
| ECE, Platt-calibrated | 0.0014 (naive `(cos+1)/2`: 0.3321); Brier 0.0015 |
| Mean score | genuine 0.668, impostor 0.004 |

![ROC](results/plots/roc_compare.png)

**A finding that changed the method.** The plan said "pick the largest face". With that rule the same model (run under CoreML, before the correction above) scores **99.20% ± 0.18%** and FNMR@FMR=1e-3 is **1.57%** (47/3000, CI 1.17–2.03%; [`eval_fp32-largest`](results/eval_fp32-largest_2026-12-10.json)). Inspecting the 47 false non-matches showed that in 39 of them the selected box sat more than 40 px from the centre of the 250-px image: a bystander, not the labelled subject. 1,739 of the 7,701 images contain more than one detected face. LFW crops are centred on the subject, so the protocol's implied rule is "the centre-most face", and switching to it removed 39 of the 47 errors.

**Decision:** keep `largest` as the deployment default (one cooperative user close to the camera) but evaluate LFW with `center`. The general lesson is that face selection was worth 1.3 pp of FNMR here, more than anything else measured in this report.

### 5.2 Per cohort

Pairs are bucketed by the worse image of the pair; FNMR uses the out-of-fold decisions at FMR = 1e-3. Tertile edges come from the data; yaw bins are fixed. Source: [`results/slices.json`](results/slices.json).

| Dimension | Bucket | Range | Genuine pairs | Errors | FNMR | 95% CI |
|---|---|---|---:|---:|---:|---|
| Sharpness (Laplacian var.) | low | 9.4–94.4 | 940 | 0 | 0.00% | 0.00–0.00% |
|  | mid | 94.4–147.2 | 990 | 5 | 0.51% | 0.10–0.91% |
|  | high | 147.2–1173.0 | 1070 | 3 | 0.28% | 0.00–0.65% |
| Exposure (mean grey) | dark | 44.2–95.0 | 864 | 4 | 0.46% | 0.12–0.93% |
|  | mid | 95.0–111.6 | 991 | 3 | 0.30% | 0.00–0.71% |
|  | bright | 111.6–179.5 | 1145 | 1 | 0.09% | 0.00–0.26% |
| Yaw proxy (max \|yaw\|) | < 10° | 0.2–10.0 | 719 | 2 | 0.28% | 0.00–0.70% |
|  | 10–20° | 10.0–20.0 | 1208 | 5 | 0.41% | 0.08–0.83% |
|  | ≥ 20° | 20.0–59.5 | 1073 | 1 | 0.09% | 0.00–0.28% |
| Face size (inter-ocular px) | small | 15.4–38.4 | 965 | 1 | 0.10% | 0.00–0.41% |
|  | medium | 38.4–40.9 | 973 | 3 | 0.31% | 0.00–0.72% |
|  | large | 40.9–54.4 | 1062 | 4 | 0.38% | 0.09–0.75% |

**Reading.** With 8 errors in total, every interval overlaps every other one in its dimension. No cohort is demonstrably worse. The point estimates even run against intuition (the blurriest and most turned thirds have the fewest errors), which is what noise looks like at this sample size. A bootstrap interval of 0.00–0.00% for a zero-error bucket is a known weakness of the percentile bootstrap, not evidence of a zero error rate.

### 5.3 Quality-gate study

**Hypothesis.** Rejecting low-quality captures lowers FNMR at a fixed FMR, at the cost of a measurable rejection rate.

**Method.** Run the 10-fold protocol on all pairs, then again on only the pairs whose two images both pass the gate (thresholds re-derived out of fold, so both sides sit at the same target FMR). The FNMR reduction gets a paired bootstrap CI over genuine pairs. Gate limits are the defaults in [§3](#3-method), fixed before this comparison.

**Results.** Source: `gate_study` in [`results/slices.json`](results/slices.json).

| | All pairs | Gate-passing pairs | FNMR reduction (95% CI) |
|---|---|---|---|
| Genuine pairs | 3000 | 2410 | |
| FNMR @ FMR = 1e-2 | 0.17% (5/3000) | 0.21% (5/2410) | −0.04 pp (−0.08 to −0.01) |
| FNMR @ FMR = 1e-3 | 0.27% (8/3000) | 0.33% (8/2410) | −0.07 pp (−0.12 to −0.02) |

Rejection rate: **888 of 7,701 images (11.5%)** and **1,318 of 6,000 pairs (22.0%**; 590 genuine, 728 impostor). Reasons per image (an image can have several): excess yaw 451, blurry 434, face too small 72, clipped 59, low contrast 16, underexposed 4, excess roll 2.

**Conclusion.** The hypothesis is **not supported on LFW**. The gate discards 590 genuine pairs and removes none of the errors; FNMR is marginally *worse* at both operating points because the same errors are divided by fewer pairs.

One caution from the ablation (run under CoreML, before the correction): under the `largest` selection rule the same gate appeared to work, cutting FNMR@FMR=1e-3 from 1.57% to 0.84% (reduction 0.73 pp, CI 0.39–1.07). That gain was the gate incidentally filtering bystander faces, which tend to be small, blurred or in profile. It was hiding a selection bug rather than improving capture quality.

**Decision.** Do not enable the gate as a rejection step on the strength of this data. Keep it as instrumentation (the cohort table depends on it). The hypothesis deserves a retest on data that actually contains bad captures; LFW is press photography and ArcFace R50 is at its ceiling there.

### 5.4 FP32 vs INT8

`tools/quantize.py` folds BatchNorm into the convolutions and applies ONNX Runtime dynamic quantization (8-bit weights, activation scales computed at run time, no calibration data). Machine: Apple M4 Max, macOS, ONNX Runtime 1.31 via `ort`. Latency is over 300 pipeline runs on 50 LFW images after 20 warm-up runs. Sources: [`results/bench_*.json`](results/), [`results/eval_int8_2026-12-10.json`](results/eval_int8_2026-12-10.json).

| | FP32 | INT8 (dynamic) |
|---|---:|---:|
| Embedder size on disk | 174.4 MB | **43.8 MB** (3.98× smaller) |
| Embed latency p50 / p95, CPU provider, 1 thread | 82.08 / 85.30 ms | 85.83 / 87.90 ms |
| Embed latency p50 / p95, CPU provider, 4 threads | 77.87 / 96.79 ms | 22.16 / 56.71 ms |
| Embed latency p50 / p95, CoreML | **1.90 / 2.07 ms** | 57.89 / 61.30 ms |
| Embed latency p50 / p95, CoreML restricted to CPU + GPU | **3.47 / 3.96 ms** | 55.86 / 59.73 ms |
| Whole pipeline p50 / p95, CPU provider, 1 thread | 104.21 / 108.63 ms | 103.89 / 106.96 ms |
| Peak resident memory, CPU provider | 392 MB | **185 MB** |
| Peak resident memory, CoreML | 1119 MB | **267 MB** |
| LFW accuracy | 99.85% ± 0.17% | 99.85% ± 0.17% |
| FNMR @ FMR = 1e-3 | 0.27% (8/3000), CI 0.10–0.47% | 0.27% (8/3000), CI 0.10–0.47% |
| Realised FMR at that point | 0.10% (3/3000) | 0.13% (4/3000) |

Per-stage latency of the FP32 pipeline on the CPU provider (1 thread), p50 / p95: detect 21.68 / 22.54 ms, align 0.339 / 0.382 ms, quality 0.067 / 0.071 ms, embed 82.08 / 85.30 ms. The embedder is 79% of the pipeline.

**How far to trust the CPU-provider timings.** They come from one run made on battery power. The align and quality stages are plain Rust and do not depend on the provider, yet they measured about twice their usual time during the CPU-provider runs (0.34 ms against 0.15 ms). So the CPU-provider figures may be inflated by up to about 2×, and the 4-thread rows are visibly noisy (p95 far from p50). The ordering of the rows is safe; the exact ratios are not. [`results/criterion_2026-12-10.txt`](results/criterion_2026-12-10.txt) was recorded before the correction, so its "embed" figures are CoreML ones.

**Reading.**
- **Accuracy:** no measurable loss. Both models make eight errors in 3,000 genuine pairs; INT8 has one extra false match in 3,000. (The INT8 evaluation predates the correction: its integer convolutions ran on the CPU provider either way, but any float ops CoreML accepted ran there.)
- **Size and memory:** INT8 is 4× smaller on disk and roughly halves peak memory on either provider.
- **Latency on the CPU provider:** on one thread INT8 is no faster than FP32 (86 vs 82 ms). Dynamic quantization turns each convolution into `ConvInteger` plus a run-time quantize step, which gives back what the 8-bit arithmetic saves. With four threads INT8 was faster at the median (22 vs 78 ms) but that run is too noisy to rely on.
- **Latency with CoreML:** FP32 drops to 1.9 ms; INT8 stays near 57 ms on every CoreML configuration, consistent with CoreML not taking the integer ops and leaving them on the CPU provider.

**Decision.** Ship FP32 wherever CoreML (or another accelerator) is available: it is about 30× faster than dynamic INT8 there. Dynamic INT8 only makes sense when download size or memory is the binding constraint and the device has no accelerator for float convolutions. The right next experiment is **static (QDQ) quantization with a calibration set**, which produces `QLinearConv` ops that mobile runtimes and NPUs accelerate.

### 5.5 GPU and Neural Engine

`execution_provider` (config) or `--ep` (CLI) selects where inference runs. Everything except `cpu` goes through ONNX Runtime's CoreML execution provider, which is linked automatically on Apple targets:

| `--ep` | What it requests |
|---|---|
| `cpu` | ONNX Runtime CPU provider only (automatic device selection switched off) |
| `gpu` | CoreML, MLProgram format, compute units CPU + GPU (Metal) |
| `ane` | CoreML, MLProgram format, compute units CPU + Neural Engine |
| `coreml` | CoreML defaults (NeuralNetwork format, all compute units) |

FP32 pipeline, 1 intra-op thread, 300 runs, p50 / p95 in ms. Sources: [`results/bench_fp32_*_t1.json`](results/).

| Provider | Detect | Embed | Whole pipeline | RSS after runs | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `cpu` | 21.68 / 22.54 | 82.08 / 85.30 | 104.21 / 108.63 | 338 MB | 392 MB |
| `coreml` | 4.42 / 4.91 | **1.90 / 2.07** | **6.54 / 7.03** | 491 MB | 1119 MB |
| `gpu` | 4.33 / 4.95 | 3.47 / 3.96 | 8.16 / 8.65 | 876 MB | 903 MB |
| `ane` | 7.86 / 8.23 | 11.16 / 11.57 | 19.20 / 19.98 | 635 MB | 635 MB |

The `cpu` row carries the caveat in [§5.4](#54-fp32-vs-int8): it may be inflated by up to about 2×.

Accuracy is the same on every provider measured: the full LFW protocol gives **99.85% ± 0.17%** and FNMR@FMR=1e-3 of 0.27% (8/3000) on the CPU provider and with `--ep gpu`, and the GPU run passes the regression gate against the CPU baseline ([`eval_fp32-gpu`](results/eval_fp32-gpu_2026-12-10.json)). The embeddings are not bit-identical between providers. Measured before the correction, between CoreML defaults and the GPU configuration: cosine of the two embeddings of the same image had median 0.99976 and minimum 0.963 over the 7,701 images. The FMR = 1e-3 threshold is 0.2004 on the CPU provider and on the GPU, and was 0.2014 under CoreML defaults. A threshold should be re-derived for the provider it will run on.

**Reading.**
- **CoreML is the big win.** With its defaults the embedder is about 40× faster than the CPU provider and the detector about 5×. Even allowing for the 2× uncertainty on the CPU row, the gap is more than an order of magnitude.
- **The Neural Engine is in use under CoreML defaults.** A profile of a `coreml` run shows time inside the Neural Engine runtime (`ANERuntimeEngine`). I did not measure which share of the model runs there.
- **Restricting CoreML costs speed.** `gpu` (CPU + GPU only) is 1.8× slower on the embedder than the defaults and uses about 390 MB more resident memory. `ane` (MLProgram format, CPU + Neural Engine) is the slowest CoreML option at 11.2 ms, so the model format matters as much as the compute units; I did not isolate the two.
- **Memory is the price.** CoreML defaults peak at 1.1 GB while the session is built, against 392 MB on the CPU provider.
- **What is and is not verified.** A failed CoreML registration is a hard error, so a CoreML run is never silently the CPU provider, and `cpu` now disables automatic device selection, confirmed by profiling (CPU kernels only, no CoreML frames). Per-op device placement under CoreML is CoreML's decision and I did not observe it directly.

**Decision.** The config default stays `cpu`, because it means the same thing on every platform. On Apple hardware use `coreml`: the live app ([§8](#8-reproduce)) does so by default. The peak-memory cost needs measuring on the target device.

### 5.6 Regression gate

`facegate report --compare <baseline>` exits non-zero when FNMR@FMR=1e-3 rises by more than a tolerance (default 0.5 pp absolute, `[regression] tolerance`), or when any cohort's FNMR exceeds `max(baseline CI upper bound, baseline + tolerance)`.

| Comparison against the FP32 (CPU provider) baseline | Overall FNMR | Result |
|---|---|---|
| INT8, full LFW | 0.27% → 0.27% | pass, all 12 cohorts pass |
| `largest` face selection, full LFW | 0.27% → 1.57% | **fail**, overall and 10 of 12 cohorts |
| CI fixture, unchanged | 0.00% → 0.00% | pass |
| CI fixture, embeddings + Gaussian noise σ = 0.06 | 0.00% → 27.00% | **fail** (exit 1) |

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs fmt, clippy and tests, then the gate on [`fixtures/lfw200.json`](fixtures/lfw200.json): precomputed embeddings for the first 10 genuine and 10 impostor pairs of each fold, scored at the frozen threshold 0.2014, so CI downloads neither models nor LFW. A final step asserts that the degraded fixture is rejected. The same checks are an integration test ([`regression_gate.rs`](crates/facegate-cli/tests/regression_gate.rs)).

**Status:** the workflow passes on GitHub, including the degraded-fixture step. The fixture has zero errors among 100 genuine pairs, so the CI gate catches gross regressions (one new error is 1 pp); subtle ones need the full LFW comparison.

## 6. Decisions and what I'd do next

1. **Presentation-attack detection.** Nothing here distinguishes a live face from a photo or a screen. It is the largest gap between this and a deployable verifier, and it needs its own evaluation (APCER/BPCER on a PAD dataset), not LFW.
2. **A harder, more representative benchmark.** LFW is saturated: eight errors cannot rank cohorts or test the quality gate. Next would be IJB-C or a capture set with real blur, low light and pose, where FMR = 1e-4 and below is resolvable and the gate hypothesis can be retested fairly.
3. **Static INT8 quantization** with calibration, then FP16, measured on the same harness. The regression gate already answers "did accuracy move?".
4. **Mobile NPU deployment.** CoreML defaults already use the Neural Engine on the laptop, but the MLProgram + Neural Engine configuration is six times slower ([§5.5](#55-gpu-and-neural-engine)); find out why (static shapes, PReLU, FP16 conversion), then run the detector and embedder through CoreML on an iPhone and NNAPI/QNN on Android, and measure latency, memory and thermal behaviour on device. The laptop numbers here set expectations, not budgets.
5. **Margin-loss fine-tuning.** If target-domain data shows a cohort gap, fine-tune with ArcFace/CosFace loss on in-domain identities and use the cohort table to confirm the gap closes without regressing the others.
6. **Detector cost.** Under CoreML, detection is 68% of FP32 pipeline time, at a fixed 640×640 input. A smaller input or tracking between frames is the cheapest latency win.

## 7. Limitations

- **LFW ceiling and bias.** 3,000 genuine pairs with 8 errors give wide intervals and no cohort resolution. LFW is skewed towards public figures photographed in good conditions and is unbalanced in age, gender and skin tone; nothing here measures demographic differentials. It also has known label noise, which I did not audit; some of the eight errors may be mislabelled pairs.
- **FMR resolution.** 3,000 impostor pairs cannot support claims below FMR ≈ 1e-3. Real systems operate at 1e-5 to 1e-6.
- **Face selection is dataset-specific.** `center` is right for LFW by construction; it is not a general answer.
- **Quality proxies are uncalibrated.** The yaw value is a landmark-geometry proxy; sharpness is measured after resampling to 112×112, so it mixes focus with face size.
- **Benchmarks are one laptop.** M4 Max, batch size 1, no thermal or battery measurement, 300 iterations. The CPU-provider timings were taken on battery and may be inflated by up to about 2× ([§5.4](#54-fp32-vs-int8)).
- **Not re-run since the correction.** The `largest` ablation, the INT8 and GPU evaluations, the criterion file and the CI fixture's embeddings were produced while `cpu` still meant CoreML. The accuracy conclusions they support did not move in the one evaluation that was re-run (same 8 errors in 3,000), but they have not been re-measured on the CPU provider.
- **Non-commercial weights.** The embedder cannot be shipped in a product.
- **Not a production biometric system.** No anti-spoofing, no template protection, no enrolment flow, no security review.

## 8. Reproduce

```bash
scripts/fetch.sh
```

```bash
cargo run --release -p facegate-cli -- eval --protocol lfw
```

That regenerates every FP32 number in §5.1–5.3 (about 35 s on the M4 Max; bootstrap seeds are fixed). For the rest:

```bash
cargo run --release -p facegate-cli -- eval --protocol lfw --face-selection largest
```

```bash
python3 -m venv .venv && .venv/bin/pip install onnx onnxruntime && .venv/bin/python tools/quantize.py
```

```bash
cargo run --release -p facegate-cli -- eval --protocol lfw --embedder models/w600k_r50_int8.onnx --tag int8
```

```bash
scripts/bench.sh
```

```bash
cargo run --release -p facegate-cli -- eval --protocol lfw --ep gpu
```

```bash
cargo run --release -p facegate-cli -- report --compare results/baseline.json --current results/eval_int8_2026-12-10.json
```

```bash
cargo run --release -p facegate-cli -- verify a.jpg b.jpg
```

To try it with a webcam (macOS, needs ffmpeg): save a reference photo, then compare a fresh one against it. Photos stay in `data/camera/`, which is git-ignored.

```bash
scripts/camera.sh enroll
```

```bash
scripts/camera.sh verify
```

For continuous verification there is a small desktop app (macOS for now, also needs ffmpeg). It shows the mirrored camera feed with the face box, the decision, the score against the threshold, the quality-gate reasons and per-frame latency. **Enroll this face** stores the reference; if `data/camera/reference.jpg` already exists it is loaded at start.

```bash
scripts/live.sh
```

A match needs both the current frame and the mean of the last 10 compared frames above the threshold, so the decision is slow to accept and rejects on the first frame that falls below. `scripts/live.sh --no-gui` prints one line per frame instead of opening a window, `--camera 1` picks another camera, `--ep cpu` runs the models on the CPU provider instead of CoreML (the default on macOS), and `--input clip.mp4` plays a video file in place of the camera. This is a demo of the pipeline, not an access-control system: there is no liveness or anti-spoofing check, so a photo of the enrolled person matches.

`scripts/fetch.sh` verifies SHA-256 for every file; the LFW checksums are the ones scikit-learn pins. Report files are named by run date, so a rerun on another day writes new files next to the committed ones.

### Deviations from the original plan

- **Face selection** is configurable and LFW uses `center`, not "largest" ([§5.1](#51-overall)).
- **p50/p95** come from `facegate bench` because criterion reports confidence intervals of the mean/median, not percentiles. Criterion benches are kept as a cross-check.
- **Peak RSS** uses `getrusage`; it matched `/usr/bin/time -l` (1115 MB) on the FP32 run. Steady-state RSS uses the `memory-stats` crate.
- **`thiserror`** is not used; `anyhow` covers the error handling.
