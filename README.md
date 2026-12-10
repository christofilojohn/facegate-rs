# facegate-rs

[![CI](https://github.com/christofilojohn/facegate-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/christofilojohn/facegate-rs/actions/workflows/ci.yml)

An on-device face verification engine in Rust: YuNet detection, 5-point alignment, a classical-CV quality gate, ArcFace embeddings, and an evaluation harness built for production decisions (operating points, calibration, cohort slicing, regression checks), with FP32 vs INT8 benchmarks on Apple Silicon.

This README is written as an experiment report. Every number comes from a run on 2026-12-10 and is stored as JSON under [`results/`](results/).

> **Licence of the weights.** The ArcFace model (`w600k_r50.onnx`, InsightFace `buffalo_l`) is released for **non-commercial research only**. The code here is MIT; the weights are not, and nothing in this repository may be used commercially with them. This is not a production biometric system.

## Summary

| Question | Answer | Evidence |
|---|---|---|
| Does the pipeline reproduce ArcFace R50 on LFW? | Yes: **99.85% ± 0.17%** accuracy, FNMR **0.27%** at FMR = 1e-3 | [§5.1](#51-overall) |
| Does a classical quality gate lower FNMR at fixed FMR? | **No**, not on LFW: it rejects 21.9% of pairs and FNMR does not improve | [§5.3](#53-quality-gate-study) |
| Is dynamic INT8 worth shipping? | **Not as built**: 4× smaller, same accuracy, but the embedder is ~31× slower | [§5.4](#54-fp32-vs-int8) |
| Does it run on the GPU? | Yes, via CoreML: same accuracy, embed 3.5 ms. The CPU is faster on this machine (1.8 ms) | [§5.5](#55-gpu-and-neural-engine) |
| Biggest accuracy lever found | Face *selection*, not the model: "largest face" costs 1.3 pp FNMR on LFW | [§5.1](#51-overall) |

## 1. Problem and constraints

Verify that two face images show the same person, entirely on device: no network round trip, bounded latency and memory, and an explicit way to refuse bad captures rather than guess.

The budgets below are **assumptions I set for this exercise**, not requirements from anyone:

| Budget | Assumed target | Measured (FP32, CPU, 1 thread, M4 Max) |
|---|---|---|
| End-to-end latency per image, p95 | < 100 ms | 6.5 ms |
| Memory | < 500 MB | 486 MB steady state; **1114 MB peak** while the model loads, over budget |
| Model size on disk | as small as possible | 174.4 MB embedder + 0.2 MB detector |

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

Source: [`results/eval_fp32_2026-12-10.json`](results/eval_fp32_2026-12-10.json) (identical copy committed as the regression baseline, [`results/baseline.json`](results/baseline.json)).

| Metric | Value |
|---|---|
| Accuracy (10-fold, threshold from 9 folds) | **99.85% ± 0.17%** |
| AUC | 0.99931 |
| EER | 0.23% |
| FNMR @ FMR = 1e-2 | 0.17% (5/3000), 95% CI 0.03–0.33%; realised FMR 1.07% (32/3000) |
| FNMR @ FMR = 1e-3 | **0.27% (8/3000), 95% CI 0.10–0.47%**; realised FMR 0.10% (3/3000) |
| Threshold @ FMR = 1e-3 | 0.2014 ± 0.0004 across folds (now `verify.threshold` in the config) |
| ECE, Platt-calibrated | 0.0013 (naive `(cos+1)/2`: 0.3321); Brier 0.0015 |
| Mean score | genuine 0.668, impostor 0.004 |

![ROC](results/plots/roc_compare.png)

**A finding that changed the method.** The plan said "pick the largest face". With that rule the same model scores **99.20% ± 0.18%** and FNMR@FMR=1e-3 is **1.57%** (47/3000, CI 1.17–2.03%; [`eval_fp32-largest`](results/eval_fp32-largest_2026-12-10.json)). Inspecting the 47 false non-matches showed that in 39 of them the selected box sat more than 40 px from the centre of the 250-px image: a bystander, not the labelled subject. 1,739 of the 7,701 images contain more than one detected face. LFW crops are centred on the subject, so the protocol's implied rule is "the centre-most face", and switching to it removed 39 of the 47 errors.

**Decision:** keep `largest` as the deployment default (one cooperative user close to the camera) but evaluate LFW with `center`. The general lesson is that face selection was worth 1.3 pp of FNMR here, more than anything else measured in this report.

### 5.2 Per cohort

Pairs are bucketed by the worse image of the pair; FNMR uses the out-of-fold decisions at FMR = 1e-3. Tertile edges come from the data; yaw bins are fixed. Source: [`results/slices.json`](results/slices.json).

| Dimension | Bucket | Range | Genuine pairs | Errors | FNMR | 95% CI |
|---|---|---|---:|---:|---:|---|
| Sharpness (Laplacian var.) | low | 9.4–94.0 | 942 | 0 | 0.00% | 0.00–0.00% |
| | mid | 94.0–146.5 | 988 | 5 | 0.51% | 0.10–0.91% |
| | high | 146.5–1173.0 | 1070 | 3 | 0.28% | 0.00–0.65% |
| Exposure (mean grey) | dark | 44.2–95.2 | 864 | 4 | 0.46% | 0.12–0.93% |
| | mid | 95.2–111.6 | 991 | 3 | 0.30% | 0.00–0.71% |
| | bright | 111.6–178.5 | 1145 | 1 | 0.09% | 0.00–0.26% |
| Yaw proxy (max \|yaw\|) | < 10° | 0.1–10.0 | 728 | 2 | 0.27% | 0.00–0.69% |
| | 10–20° | 10.0–20.0 | 1203 | 5 | 0.42% | 0.08–0.83% |
| | ≥ 20° | 20.0–59.5 | 1069 | 1 | 0.09% | 0.00–0.28% |
| Face size (inter-ocular px) | small | 15.4–38.4 | 962 | 1 | 0.10% | 0.00–0.31% |
| | medium | 38.4–40.9 | 975 | 2 | 0.21% | 0.00–0.51% |
| | large | 40.9–54.4 | 1063 | 5 | 0.47% | 0.09–0.94% |

**Reading.** With 8 errors in total, every interval overlaps every other one in its dimension. No cohort is demonstrably worse. The point estimates even run against intuition (the blurriest and most turned thirds have the fewest errors), which is what noise looks like at this sample size. A bootstrap interval of 0.00–0.00% for a zero-error bucket is a known weakness of the percentile bootstrap, not evidence of a zero error rate.

### 5.3 Quality-gate study

**Hypothesis.** Rejecting low-quality captures lowers FNMR at a fixed FMR, at the cost of a measurable rejection rate.

**Method.** Run the 10-fold protocol on all pairs, then again on only the pairs whose two images both pass the gate (thresholds re-derived out of fold, so both sides sit at the same target FMR). The FNMR reduction gets a paired bootstrap CI over genuine pairs. Gate limits are the defaults in [§3](#3-method), fixed before this comparison.

**Results.** Source: `gate_study` in [`results/slices.json`](results/slices.json).

| | All pairs | Gate-passing pairs | FNMR reduction (95% CI) |
|---|---|---|---|
| Genuine pairs | 3000 | 2412 | |
| FNMR @ FMR = 1e-2 | 0.17% (5/3000) | 0.21% (5/2412) | −0.04 pp (−0.08 to −0.01) |
| FNMR @ FMR = 1e-3 | 0.27% (8/3000) | 0.29% (7/2412) | −0.02 pp (−0.09 to +0.07) |

Rejection rate: **886 of 7,701 images (11.5%)** and **1,316 of 6,000 pairs (21.9%**; 588 genuine, 728 impostor). Reasons per image (an image can have several): excess yaw 448, blurry 434, face too small 71, clipped 59, low contrast 16, underexposed 4, excess roll 2.

**Conclusion.** The hypothesis is **not supported on LFW**. The gate discards 588 genuine pairs and removes one of the eight errors; FNMR does not fall. At FMR = 1e-2 it is marginally *worse* because the same five errors are divided by fewer pairs.

One caution from the ablation: under the `largest` selection rule the same gate appeared to work, cutting FNMR@FMR=1e-3 from 1.57% to 0.84% (reduction 0.73 pp, CI 0.39–1.07). That gain was the gate incidentally filtering bystander faces, which tend to be small, blurred or in profile. It was hiding a selection bug rather than improving capture quality.

**Decision.** Do not enable the gate as a rejection step on the strength of this data. Keep it as instrumentation (the cohort table depends on it). The hypothesis deserves a retest on data that actually contains bad captures; LFW is press photography and ArcFace R50 is at its ceiling there.

### 5.4 FP32 vs INT8

`tools/quantize.py` folds BatchNorm into the convolutions and applies ONNX Runtime dynamic quantization (8-bit weights, activation scales computed at run time, no calibration data). Machine: Apple M4 Max, macOS, ONNX Runtime 1.31 via `ort`. Latency is over 300 pipeline runs on 50 LFW images after 20 warm-up runs. Sources: [`results/bench_*.json`](results/), [`results/eval_int8_2026-12-10.json`](results/eval_int8_2026-12-10.json).

| | FP32 | INT8 (dynamic) |
|---|---:|---:|
| Embedder size on disk | 174.4 MB | **43.8 MB** (3.98× smaller) |
| Embed latency p50 / p95, CPU, 1 thread | **1.83 / 1.92 ms** | 57.01 / 58.65 ms |
| Embed latency p50 / p95, CPU, 4 threads | **1.92 / 2.14 ms** | 34.59 / 36.56 ms |
| Embed latency p50 / p95, GPU (CoreML) | **3.47 / 3.96 ms** | 55.86 / 59.73 ms |
| Whole pipeline p50 / p95, CPU, 1 thread | **6.30 / 6.46 ms** | 61.74 / 63.15 ms |
| Resident memory after the runs | 486 MB | **250 MB** |
| Peak resident memory | 1114 MB | **250 MB** |
| LFW accuracy | 99.85% ± 0.17% | 99.85% ± 0.17% |
| FNMR @ FMR = 1e-3 | 0.27% (8/3000), CI 0.10–0.47% | 0.27% (8/3000), CI 0.10–0.47% |
| Realised FMR at that point | 0.10% (3/3000) | 0.13% (4/3000) |

Per-stage latency of the FP32 pipeline (CPU, 1 thread), p50 / p95: detect 4.28 / 4.39 ms, align 0.151 / 0.168 ms, quality 0.031 / 0.033 ms, embed 1.83 / 1.92 ms. The detector, not the embedder, is the largest stage. Criterion agrees with these medians ([`results/criterion_2026-12-10.txt`](results/criterion_2026-12-10.txt)).

**Reading.**
- **Accuracy:** no measurable loss. The same eight genuine pairs fail under both models; INT8 has one extra false match in 3,000.
- **Size and memory:** INT8 is 4× smaller on disk and roughly halves resident memory. FP32's 1.1 GB peak happens while the session is being built, not during inference.
- **Latency:** INT8 is about **31× slower** on one thread. Dynamic quantization turns each convolution into `ConvInteger` plus a run-time quantize step, and the timings indicate these do not get the optimised kernels the float convolutions do.
- **GPU:** no help for INT8. Its timings on the GPU provider match CPU, consistent with CoreML not taking the integer ops and leaving them on the CPU provider ([§5.5](#55-gpu-and-neural-engine)).
- **About the 1.8 ms:** that is very fast for a ResNet-50 on one thread. This machine reports `FEAT_SME2`, and ONNX Runtime's Arm kernels can use it, which would explain the figure; I did not profile which kernels ran. Do not extrapolate it to phone CPUs.

**Decision.** Ship FP32 where 174 MB is acceptable. Dynamic INT8 is only attractive if download size or memory is the binding constraint and ~60 ms is tolerable. The right next experiment is **static (QDQ) quantization with a calibration set**, which produces `QLinearConv` ops that mobile runtimes and NPUs accelerate.

### 5.5 GPU and Neural Engine

`execution_provider` (config) or `--ep` (CLI) selects where inference runs. Everything except `cpu` goes through ONNX Runtime's CoreML execution provider, which is linked automatically on Apple targets:

| `--ep` | What it requests |
|---|---|
| `cpu` | ONNX Runtime CPU provider |
| `gpu` | CoreML, MLProgram format, compute units CPU + GPU (Metal) |
| `ane` | CoreML, MLProgram format, compute units CPU + Neural Engine |
| `coreml` | CoreML defaults (NeuralNetwork format, all compute units) |

FP32 pipeline, 1 intra-op thread, 300 runs, p50 / p95 in ms. Sources: [`results/bench_fp32_*_t1.json`](results/).

| Provider | Detect | Embed | Whole pipeline | RSS after runs | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `cpu` | 4.28 / 4.39 | **1.83 / 1.92** | **6.30 / 6.46** | 486 MB | 1114 MB |
| `gpu` | 4.33 / 4.95 | 3.47 / 3.96 | 8.16 / 8.65 | 876 MB | 903 MB |
| `ane` | 7.86 / 8.23 | 11.16 / 11.57 | 19.20 / 19.98 | 635 MB | 635 MB |
| `coreml` | 4.42 / 4.91 | 1.90 / 2.07 | 6.54 / 7.03 | 491 MB | 1119 MB |

Accuracy on the GPU is unchanged: the full LFW protocol with `--ep gpu` gives **99.85% ± 0.17%** and FNMR@FMR=1e-3 of 0.27% (8/3000), and passes the regression gate against the CPU baseline ([`eval_fp32-gpu`](results/eval_fp32-gpu_2026-12-10.json)). The embeddings are not bit-identical: cosine between the CPU and GPU embedding of the same image has median 0.99976 and minimum 0.963 over the 7,701 images, and the FMR = 1e-3 threshold moves from 0.2014 to 0.2004. A threshold should be re-derived for the provider it will run on.

**Reading.**
- **The GPU path works but does not pay off here.** The embedder is 1.9× slower on the GPU than on the CPU and uses about 390 MB more resident memory. At batch size 1 on a 112×112 input, dispatch overhead is a large share of a 3 ms call, and this CPU is unusually fast for this workload ([§5.4](#54-fp32-vs-int8)).
- **The detector does not speed up** on the GPU provider (4.33 vs 4.28 ms).
- **`ane` is the slowest option.** Its embed time (11.2 ms) equals what CoreML restricted to CPU-only measured in a one-off probe (11.0 ms), so the embedder is probably not running on the Neural Engine at all.
- **What is and is not verified.** A failed CoreML registration is a hard error, so a `gpu` run is never silently the CPU provider, and the timing and memory differences show CoreML is executing the model. I could not confirm per-op device placement: CoreML decides it, and sampling GPU utilisation during the runs was too noisy to attribute. Treat "runs on the GPU" as "runs under CoreML restricted to CPU + GPU".

**Decision.** Keep `cpu` as the default on this class of machine. The GPU option earns its place on hardware without a fast CPU matrix path, or with batched inputs, and that needs measuring on the target device.

### 5.6 Regression gate

`facegate report --compare <baseline>` exits non-zero when FNMR@FMR=1e-3 rises by more than a tolerance (default 0.5 pp absolute, `[regression] tolerance`), or when any cohort's FNMR exceeds `max(baseline CI upper bound, baseline + tolerance)`.

| Comparison against the FP32 baseline | Overall FNMR | Result |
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
4. **Mobile NPU deployment.** The Neural Engine path is not working for this model as exported ([§5.5](#55-gpu-and-neural-engine)); find out why (static shapes, PReLU, FP16 conversion), then run the detector and embedder through CoreML on an iPhone and NNAPI/QNN on Android, and measure latency, memory and thermal behaviour on device. The laptop numbers here set expectations, not budgets.
5. **Margin-loss fine-tuning.** If target-domain data shows a cohort gap, fine-tune with ArcFace/CosFace loss on in-domain identities and use the cohort table to confirm the gap closes without regressing the others.
6. **Detector cost.** Detection is 68% of FP32 pipeline time, at a fixed 640×640 input. A smaller input or tracking between frames is the cheapest latency win.

## 7. Limitations

- **LFW ceiling and bias.** 3,000 genuine pairs with 8 errors give wide intervals and no cohort resolution. LFW is skewed towards public figures photographed in good conditions and is unbalanced in age, gender and skin tone; nothing here measures demographic differentials. It also has known label noise, which I did not audit; some of the eight errors may be mislabelled pairs.
- **FMR resolution.** 3,000 impostor pairs cannot support claims below FMR ≈ 1e-3. Real systems operate at 1e-5 to 1e-6.
- **Face selection is dataset-specific.** `center` is right for LFW by construction; it is not a general answer.
- **Quality proxies are uncalibrated.** The yaw value is a landmark-geometry proxy; sharpness is measured after resampling to 112×112, so it mixes focus with face size.
- **Benchmarks are one laptop.** M4 Max, batch size 1, no thermal or battery measurement, 300 iterations. Device placement under CoreML is inferred from timings, not observed.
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

A match needs both the current frame and the mean of the last 10 compared frames above the threshold, so the decision is slow to accept and rejects on the first frame that falls below. `scripts/live.sh --no-gui` prints one line per frame instead of opening a window, `--camera 1` picks another camera, and `--input clip.mp4` plays a video file in place of the camera. This is a demo of the pipeline, not an access-control system: there is no liveness or anti-spoofing check, so a photo of the enrolled person matches.

`scripts/fetch.sh` verifies SHA-256 for every file; the LFW checksums are the ones scikit-learn pins. Report files are named by run date, so a rerun on another day writes new files next to the committed ones.

### Deviations from the original plan

- **Face selection** is configurable and LFW uses `center`, not "largest" ([§5.1](#51-overall)).
- **p50/p95** come from `facegate bench` because criterion reports confidence intervals of the mean/median, not percentiles. Criterion benches are kept as a cross-check.
- **Peak RSS** uses `getrusage`; it matched `/usr/bin/time -l` (1115 MB) on the FP32 run. Steady-state RSS uses the `memory-stats` crate.
- **`thiserror`** is not used; `anyhow` covers the error handling.
