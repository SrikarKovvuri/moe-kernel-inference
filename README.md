# HPML Final Project: PhaseMoE — Exploiting Expert Reuse in Small-Batch Mixture-of-Experts Inference

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

## Team Information

- **Team ID:** 35
- **Members:**
  - David Samtani — **dws2141**
  - Srikar Kovvuri — **srk2211**
  - Aedin Pereira — **ap4672**
- **Lead roles:** David — FROST kernel work; Srikar — optimizations; Aedin — evaluations.
- **Confirmed GitHub handles and contact:** Pending confirmation from the team.

### Contribution Statements

The team pair-programmed together on one laptop to use a local GPU available to one member. All three members contributed to environment setup, the baseline, and experiments, with individual leads as described below. These statements reflect the team's account of its work; each member should review their statement before submission.

- **David Samtani:** David led the work with the FROST kernel during the team's shared pair-programming sessions. David also contributed to environment setup, the baseline, and experiments alongside Srikar and Aedin.
- **Srikar Kovvuri:** Srikar led the optimization work during the team's shared pair-programming sessions. Srikar also contributed to environment setup, the baseline, and experiments alongside David and Aedin.
- **Aedin Pereira:** Aedin led evaluations during the team's shared pair-programming sessions. Aedin also contributed to environment setup, the baseline, and experiments alongside David and Srikar.

## Submission Links

| Item | Link / status |
| --- | --- |
| GitHub repository | [SrikarKovvuri/moe-kernel-inference](https://github.com/SrikarKovvuri/moe-kernel-inference) |
| Experiment-tracking dashboard | [Public GitHub Pages dashboard](https://srikarkovvuri.github.io/moe-kernel-inference/) · [static export](results/dashboard/) |
| Existing paper PDF | [PhaseMoE.pdf](output/pdf/PhaseMoE.pdf) · [LaTeX source](paper/PhaseMoE.tex) |
| Final report submission file | Pending final review and placement in `deliverables/` as `Team35_HPML_Final_Report.pdf` |
| Final presentation | Not found in the repository; team must supply `Team35_HPML_Final_Presentation.pptx` or `.pdf` in `deliverables/` |

The current paper is 10 pages, with main content continuing onto page 10 before the references. It needs revision to meet the six-page main-content limit. The LaTeX source does not currently include the dashboard URL or an AI-use appendix.

The current paper is an existing artifact, not a verified CourseWorks submission. The team must confirm the final report and presentation uploaded to CourseWorks are identical to the repository deliverables.

---

## 1. Problem Statement

PhaseMoE targets **inference**, specifically small-batch autoregressive decoding in sparse mixture-of-experts models. The work studies route preparation and expert execution when a few tokens select uneven, overlapping sets of experts. The archived study examines scheduling overhead and repeated expert-weight access, then evaluates specialized routing and eight-row execution paths against production vLLM backends. The project scope and original analysis are documented in the [paper](paper/PhaseMoE.tex), [baseline design](docs/baseline-design.md), and [final H100 study](t8_parity/README.md).

## 2. Model and Setup

| Component | Recorded setup |
| --- | --- |
| Final model | Pretrained **Qwen3.5-35B-A3B**, BF16, full 40-layer language model, tensor parallelism 1; [checkpoint revision and preparation](qwen35_validation/REPRODUCE.md) |
| Earlier model | OLMoE-1B-7B: 64 experts, top-8, hidden width 2048, intermediate width 1024; [baseline design](docs/baseline-design.md) |
| Final software | Python 3.12; PyTorch **2.14.0+cu132**, Triton **3.8.0**, vLLM **0.35.0rc1.dev914+g349acd674**, FlashInfer **0.7.6.post1**; [recorded environment](t8_parity/REPRODUCE.md) |
| Final hardware | One **NVIDIA H100 80 GB** per deployment; two independent serving allocations |
| Additional hardware | L40S and RTX 4060 Laptop; [cross-hardware study](cross_hardware_validation/README.md), [local checks](t8_parity/REPRODUCE.md) |
| Serving inputs | Pinned ShareGPT slice plus curated prompt cohorts; fingerprints and preparation in [workload manifest](qwen35_validation/results/workloads/manifest.json) and [preparation guide](qwen35_validation/REPRODUCE.md) |
| Task evaluation | **128 GSM8K test questions**, selected by SHA-256 ranking, zero-shot, thinking disabled, up to 384 output tokens, concurrency eight; [manifest](t8_parity/gsm_manifest.json), [scorer](t8_parity/gsm.py) |
| Dataset licenses | GSM8K upstream is linked from the [reproduction guide](t8_parity/REPRODUCE.md); licenses for all reused prompt/checkpoint sources still require team review. No new license assertion is made here. |
| Changes from upstream | Worker-local, opt-in hook for eligible eight-row expert calls, installed before CUDA Graph capture; original upstream source is not edited by the research harness. A separate default-off native patch targets a different vLLM pin and is not the measured serving path. [Design](t8_parity/DESIGN.md), [patch status](t8_parity/upstream/README.md) |

The [pinned local development requirements](requirements/validation-linux.txt) describe the RTX 4060 environment, **not** the final H100 stack. Do not use that file as a claim of H100 environment reproduction.

## 3. Baseline, Bottleneck and Optimizations

**Baseline:** Automatic vLLM with FlashInfer CuTeDSL SM90, unchanged model and BF16 precision. The final complete-block baseline averaged **142.34 µs GPU time** across 180 captured cases; stock serving medians at concurrency eight were **841.32** and **865.38 tokens/s** on the two allocations. [Block records](t8_parity/results/blocks.csv), [first serving summary](t8_parity/results/serve_summary.csv), [repeat summary](t8_parity/results/repeat_summary.csv).

**Bottleneck evidence:** The existing [profile and controls](t8_nsight/README.md) distinguish route-map, reduction, and projection-path costs on three captured H100 inputs. The stock path launches four routed kernels versus three for PhaseMoE. The study reports that grouping benefit depends on expert reuse; it does not establish an H100 hardware-counter-based memory-bandwidth diagnosis. H100 Nsight Compute failed, while valid GPU timelines came from CUPTI. See [raw launch records](t8_nsight/results/cupti_kernels.csv) and the separate [RTX 4060 counter study](t8_nsight/COMPUTE.md).

The following summarizes hypotheses and findings already documented in the linked studies; it introduces no new profiling interpretation.

| Hypothesis from the study | Optimization | Predicted effect | Recorded measured effect |
| --- | --- | --- | --- |
| Small batches bound assignments per expert and permit cheaper schedule construction | Standalone schedule builder | Reduce schedule-construction overhead; no preregistered numerical prediction located | Builder 69.05 → 35.29 µs, 1.956×; complete OLMoE block 1.024×. [Recorded comparison](retest_vllm/05_metadata/fixed_mix.csv) |
| Shared expert assignments can be handled inside projections | Implicit ownership/grouping | Avoid a separate schedule while sharing rows; no numerical prediction located | Outcome depends on matched projection geometry and reuse; see [matched study](execution_study/README.md), not a blanket speedup claim |
| A fixed eight-row path can combine ballots, eight-wide tiles, fused activation and ordered reduction | Frozen fused Qwen kernel, arm Y | Reduce complete-block time while preserving the tested arithmetic contract | 142.34 → 129.66 µs; 180/180 exact block outputs. [Block evidence](t8_parity/results/blocks.csv) |
| Complete-block improvements may carry into serving | Hook eligible expert calls before graph capture | Test end-to-end transfer; no universal predicted percentage | C8 paired throughput +7.91% and +5.17%; mixed first-token latency. [Serving study](t8_parity/README.md) |

## 4. Results Summary

Serving values below are medians from the archived summaries. Changes use **median paired ratios**, so they can differ from the ratio of the displayed medians. Negative latency changes mean lower latency.

| Metric and scope | Baseline | Optimized | Change | Source |
| --- | --- | --- | --- | --- |
| Complete-block GPU latency, mean of per-case medians | 142.34 µs | 129.66 µs | 1.098× speedup | [180 cases](t8_parity/results/blocks.csv) |
| C8 throughput, stock-first allocation | 841.32 tokens/s | 908.19 tokens/s | +7.91% paired | [Summary](t8_parity/results/serve_summary.csv) |
| C8 throughput, fused-first allocation | 865.38 tokens/s | 908.80 tokens/s | +5.17% paired | [Summary](t8_parity/results/repeat_summary.csv) |
| C8 inter-token latency p50, stock-first | 8.417 ms | 7.832 ms | −6.96% paired | [Summary](t8_parity/results/serve_summary.csv) |
| C8 inter-token latency p50, fused-first | 8.260 ms | 7.682 ms | −6.86% paired | [Summary](t8_parity/results/repeat_summary.csv) |
| C8 first-token latency p95, fused-first | 147.74 ms | 167.53 ms | +14.68% paired; regression | [Summary](t8_parity/results/repeat_summary.csv) |
| GSM8K accuracy, each allocation | 81/128 (63.3%) | 81/128 (63.3%) | 0 percentage points | [First scores](t8_parity/results/serve_math.csv), [repeat scores](t8_parity/results/repeat_math.csv) |

**Measurement method:** Complete-block results use 31 shuffled CUDA Graph rounds on 180 cases: nine request groups × five layers × four positions. Full-model serving uses five prompt rotations per warmed engine on each of two H100 allocations. Each C8 rotation streams 32 requests × 128 output tokens, greedy decode, prefix caching off, without HTTP. Separate scheduler replay and quality passes are not timed primary requests. Fixed-continuation scoring excludes one warm replay. See the [full timing and warm-up protocol](t8_parity/REPRODUCE.md).

**Headline result:** The archived Qwen3.5 BF16 C8 study reports +5.17% to +7.91% paired throughput on two H100 allocations, with a first-token tail regression on one allocation and incomplete live-response agreement.

No training-time result is claimed. Final-study peak GPU memory is not inferred from a different study's telemetry.

### Frost + CuTeDSL MoE backend for vLLM (separate study)

A separate study adds an opt-in vLLM MoE backend, `--moe-backend flashinfer_frost`,
for BF16 on H100. Below a per-model batch cutoff it runs FlashInfer's Frost
low-latency kernel; above it, the SM90 CuTe DSL MoE. Both read one shared copy
of the expert weights. On one H100 in CUDA-graph mode, decode was faster per
token at small batches: 1.059× on OLMoE (batch 1), 1.070× and 1.069× on
Qwen3-30B-A3B (batches 1 and 2), and 1.066× and 1.076× on Qwen3.5-35B-A3B
(batches 1 and 2). Larger batches, prefill and memory were unchanged.
See the [report](reports/frost-vllm-integration.md) and
[frost_integration/](frost_integration/).

Upstream contributions (FlashInfer):

- [#11051](https://github.com/flashinfer-ai/flashinfer/pull/11051): Frost BF16/FP16
  writes into a caller-provided output buffer (`MoEActivationPack.output`).
  Status: open, under review.
- [#11052](https://github.com/flashinfer-ai/flashinfer/pull/11052): Frost reads the
  SM90 CuTe DSL grouped `[up 32 | gate 32]` FC1 layout directly, so both backends
  share one copy of the expert weights. Status: open, under review.

The vLLM backend itself has not been proposed upstream.

## 5. Repository Structure

```text
.
├── README.md                    # HPML final-project summary
├── PROJECT_HISTORY.md           # Preserved previous README and study index
├── pyproject.toml               # Root package and optional dependencies
├── requirements/                # Pinned local development environment
├── scripts/                     # Root baseline runners and report tools
├── src/phasemoe/                # Conservative OLMoE baseline
├── tests/                       # Root correctness tests
├── docs/                        # Baseline design, plans and cluster guide
├── investigation/               # Independent audit and controlled experiments
├── block_study/                 # Complete-block and scaling measurements
├── retest_vllm/                 # Matched execution and metadata retests
├── vllm_main_integration/        # Production-integration experiments
├── implicit_grouping/           # Implicit ownership experiments
├── cross_hardware_validation/   # L40S/H100 comparisons
├── qwen35_validation/            # Qwen checkpoint, routes and validation
├── t8_dispatch/                 # Eight-row dispatch study
├── t8_parity/                   # Final fused block and serving results
├── t8_nsight/                   # GPU timeline, controls and offline viewer
├── frost_integration/           # Frost + CuTeDSL vLLM backend patches and end-to-end harness
├── h100_profiling/              # H100 layer benchmarks and Frost study results
├── reports/                     # Midpoint report and Frost integration report
├── results/dashboard/           # Static dashboard and archived source data
├── paper/                       # IEEE LaTeX source and vector figures
├── output/pdf/PhaseMoE.pdf       # Existing paper PDF
└── design_mockups/              # Nonfunctional .example sketches; not results
```

`LICENSE`, root `requirements.txt`/`environment.yml`, root `configs/`, and final `deliverables/` are not currently present. Experiment-specific configurations, manifests, and frozen selections are in the study directories. The team must decide whether to consolidate these to meet the submission layout.

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/SrikarKovvuri/moe-kernel-inference.git
cd moe-kernel-inference
python3 -m venv .venv
source .venv/bin/activate
```

For the local Linux/WSL CUDA baseline, install the recorded stack:

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/validation-linux.txt
python -m pip install -e . --no-deps
```

The final H100 study uses the separate stack in Section 2 and its [reproduction guide](t8_parity/REPRODUCE.md). Full-model replication needs an H100 80 GB, the pinned checkpoint, prepared states, and a funded workspace. The CPU audit below needs only Python 3.12 and the standard library; it does not require model weights, CUDA, or cloud credentials.

### 6.2 Data

Weights and original prompt text are not committed. Follow [Qwen environment/data preparation](qwen35_validation/REPRODUCE.md) for checkpoint revision, source prompt fingerprints, private volumes and captured states. [prepare_gsm.py](t8_parity/prepare_gsm.py) reconstructs the pinned 128-question GSM8K input selection:

```bash
python t8_parity/prepare_gsm.py --out /tmp/phasemoe-gsm
```

This preparation accesses upstream data; it is not required for auditing the archived headline results. Review upstream dataset and model licenses before redistributing inputs.

### 6.3 Baseline and Optimized Runs

CPU baseline smoke test:

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,plots]'
python -m pytest -q
python -m phasemoe.benchmark --preset tiny --device cpu --tokens 1 8 \
  --warmup 1 --repetitions 3 --output runs/cpu-smoke.json
```

This validates the root baseline; it does not reproduce the H100 speedup. A fresh baseline/optimized H100 campaign requires the frozen setup and explicit paid-run commands in [t8_parity/REPRODUCE.md](t8_parity/REPRODUCE.md). The campaign compares stock A and fused Y. No paid job is launched by the offline commands below.

### 6.4 Evaluation

```bash
python -m unittest t8_parity.test_gsm t8_parity.test_analysis
python paper/check_results.py
```

For new local CUDA numerical checks, use `python -m t8_parity.test_local` in the recorded CUDA environment. [The guide](t8_parity/REPRODUCE.md) documents six layouts, post-capture slot changes, poisoned unused rows, independent FP32 products, and the H100 task-quality checks.

### 6.5 Profiling

Offline profile audit and viewer regeneration:

```bash
python -m unittest t8_nsight.test_analysis
python t8_nsight/analyze.py
python t8_nsight/viewer.py
```

Open [the offline GPU launch viewer](t8_nsight/results/explore.html) locally. New captures require compatible hardware, original states and the [recorded profiling procedure](t8_nsight/README.md#reproduction). H100 hardware counters remain unavailable in these archives.

### 6.6 Quickstart: Headline Result

These CPU commands **verify the saved headline measurements**; they do not rerun GPU inference or recreate timing samples:

```bash
python paper/check_results.py
python -m unittest t8_parity.test_gsm t8_parity.test_analysis
python -m http.server 8000
```

Open `http://localhost:8000/results/dashboard/`. Audit duration is machine-dependent; no fresh GPU runtime estimate has been measured here. For fresh H100 measurements, follow [the paid reproduction protocol](t8_parity/REPRODUCE.md#paid-reproduction-on-h100).

**Checkpoints:** Not needed for archived-data checks. Fresh inference requires [the pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a); earlier OLMoE studies have their own model manifests.

## 7. Experiment Tracking

- **Dashboard:** [Public GitHub Pages dashboard](https://srikarkovvuri.github.io/moe-kernel-inference/).
- **Platform:** Static HTML/JavaScript export hosted on GitHub Pages; this is an archived-results viewer, not a live logging service.
- **Saved export:** [`results/dashboard/`](results/dashboard/), with source file paths and Git blob SHAs in `data/archive.json`.
- **Run tags:** `stock` = baseline; other Phase 2 variants = candidates. Final H100 comparison uses `A_Y` = stock A versus fused Y, with `serve` and `repeat` identifying the two allocations.
- **Views:** Hardware/workload/concurrency comparison, run table, CSV export, telemetry, quality records, and the final H100 paired summaries.
- **Coverage limits:** Selected archived studies, not every repository run. Training/validation curves are not supplied for this inference study. The final kernel's frozen development selection is in [selection.json](t8_parity/selection.json); the viewer does not present an unrecorded hyperparameter sweep.

The workflow [deploy-dashboard.yml](.github/workflows/deploy-dashboard.yml) publishes only `results/dashboard/`. GitHub Pages is enabled with **Source: GitHub Actions**. [Deployment 50356001204](https://github.com/SrikarKovvuri/moe-kernel-inference/actions/runs/50356001204) succeeded on December 18, 2026; the dashboard and its source data were verified to return HTTP 200 without authentication.

## 8. Correctness, Trade-offs and Observations

**Correctness and quality checks, as reported in the existing studies:**

- Fused Y matched stock bitwise on **180/180 complete-block cases**; the earlier packed X matched **0/180**. [Block data](t8_parity/results/blocks.csv).
- Twenty intermediate probes found zero differing BF16 elements among **3,604,480** compared elements. A separate FP32 reference passed the recorded tolerance checks. [Numerical protocol](t8_parity/REPRODUCE.md), [original analysis](t8_parity/README.md).
- Stock and fused produced identical sequences on all **128 GSM8K questions** in each allocation and both scored **81/128**. The same small question set was reused; this is not proof of general quality equivalence. [Scores](t8_parity/results/serve_math.csv), [repeat](t8_parity/results/repeat_math.csv).
- Timed live C8 responses matched **113/160** and **125/160**. These results remain separate from the bitwise replay and task-quality checks. [Serving summaries](t8_parity/README.md).

**Recorded observations and limitations:**

- **Eight-row specialization:** Complete-block means fell from 142.34 to 129.66 µs under the tested contract. See [design and original explanation](t8_parity/DESIGN.md).
- **Reuse dependence:** Disabling grouping cost 52.032 µs on the 19-expert probe, but did not hurt the 62-expert probe. These are three illustrative inputs, not population frequencies. [Ablation records and interpretation](t8_nsight/README.md).
- **Trade-offs:** The final path is narrowly guarded by executed shape, backend and precision; generalization to other shapes and the separate native H100 patch remains open. C8 first-token p95 regressed by 14.68% in the reversed allocation. [Study disposition](t8_parity/README.md#disposition).
- **What did not work:** Mixed-batch bucketing and several earlier specializations did not beat the chosen grouped controls consistently. Preserve these negative results. [Bucketing report](mixed_batch_bucketing/results/report.md), [down-projection study](occupancy_specialized_down/reports/report.md).
- **Attribution limits:** Do not sum overlapping kernel lifetimes or infer a proven H100 bandwidth reduction from these traces. The existing study separates observations from attribution. [Profiler limitations](t8_nsight/README.md).

![Recorded block and serving comparisons](t8_parity/results/comparison.png)

![Recorded GPU timeline and controls](t8_nsight/results/profile.png)

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?** Yes.

We used Cursor Tab for AI-assisted code completion and help writing code. We also used AI to help organize our thoughts and express our existing ideas in clearer language.

OpenAI Codex / ChatGPT also helped create the experiment dashboard, GitHub Pages workflow, and isolated nonfunctional interface sketches, and helped format and edit this README. Checks performed during that work included syntax validation, archived-result audits, browser checks, and deployment verification. The interface sketches are not experimental evidence.

The team should review this disclosure, add any other AI assistance, and include the same completed disclosure in the final report appendix before submission.

## 10. License and Citation

**License:** No repository-level `LICENSE` file was found. The team must choose a license and review third-party source licenses; this README does not grant a license.

```bibtex
@misc{phasemoe2026hpml,
  title = {PhaseMoE: Exploiting Expert Reuse in Small-Batch Mixture-of-Experts Inference},
  author = {{PhaseMoE Project Team}},
  year = {2026},
  note = {HPML Fall 2026 Final Project, Columbia University},
  url = {https://github.com/SrikarKovvuri/moe-kernel-inference}
}
```

Replace the collective author with confirmed member names if required for the final citation.

**Contact:** Pending team-provided address.

For the full experiment history, original baseline instructions and study index, see [PROJECT_HISTORY.md](PROJECT_HISTORY.md).
