# Formal Verification and Embedded Evaluation of Routing Robustness in Mixture-of-Experts Models for Autonomous Driving


This repository investigates the adversarial robustness of routing in trained condition-specialized Mixture-of-Experts (MoE) models for autonomous-driving perception. It combines empirical black-box attacks, Optimized-CROWN verification of intermediate router representations and routing decisions, and deployment on resource-constrained embedded hardware.

The experiments cover BDD100K and nuImages. They reuse the original trained checkpoints, without retraining, fine-tuning, or quantization. The perception task is image-level multi-label object-presence prediction rather than object localization or semantic segmentation.

## Contents

- [Research objectives](#research-objectives)
- [Model and threat models](#model-and-threat-models)
- [Original experiments](#original-experiments)
- [Embedded hardware deployment](#embedded-hardware-deployment)
- [Results and reproducibility](#results-and-reproducibility)
- [Limitations](#limitations)
- [Citation](#citation)

## Research objectives

The router controls the contribution of the experts to the fused prediction. Earlier black-box evaluations identified routing as a vulnerable component of the studied MoE models. This work investigates where perturbations amplify within the router, whether the clean routing decision remains invariant under bounded feature perturbations, and whether the same verification workload can execute on embedded hardware.

## Model and threat models

The gate operates on the pooled representation produced by a ConvNeXt-V2 Tiny backbone.

```text
RGB image (224 × 224)
  → ConvNeXt-V2 Tiny backbone
  → pooled backbone features (768)
  → LayerNorm
  → Linear (768 → 256)
  → GELU
  → Dropout (identity in evaluation mode)
  → Linear (256 → 3)
  → routing logits
  → softmax expert weights
```

The five observation points are:

| Abbreviation | Implementation identifier | Representation |
| --- | --- | --- |
| BBF | `backbone_features` | Pooled backbone features |
| RN | `router_normalized` | Normalized router input |
| RHA | `router_hidden_affine` | Hidden affine output |
| RHG | `router_hidden_gelu` | GELU activation |
| RL | `router_logits` | Final routing logits |

### Empirical pixel-space attacks

The empirical evaluation targets the clean top-1 route using HopSkipJump (HSJ), Square Attack, and transfer-based PGD. HSJ uses decisions, Square Attack uses scores, and transfer PGD optimizes perturbations against a convolutional surrogate trained on target-router pseudo-labels.

The configured pixel-space budgets are 2/255, 4/255, and 8/255. The model wrapper accepts raw pixel tensors in [0, 1] and applies ImageNet normalization internally. These attacks include the backbone. Inspect the attack implementation when reporting achieved norms and query counts; a configured budget is not necessarily an enforced query limit or a measured count.

### Formal feature-space verification

Formal verification uses `CROWN-Optimized` in auto-LiRPA. For a clean backbone feature vector $h$ with 768 coordinates, define

$$
\epsilon_h=\rho\max(\operatorname{std}(h),10^{-12}),\qquad
\mathcal{H}(h,\rho)=\{h':\lVert h'-h\rVert_\infty\leq\epsilon_h\}.
$$

The standard deviation uses the population convention (`unbiased=False`). The relative radii are $\rho\in\{0.02,0.04,0.08\}$. The verifier computes coordinate bounds at each observation point directly from this common feature box. It does not compose independently certified intervals into a new end-to-end certificate.

Let $r$ be the clean top-1 route and $z_j(h')$ the logit for expert $j$. Routing is certified invariant when

$$
\underline{m}_{r,j}>0\quad\text{for every }j\ne r,
\qquad m_{r,j}(h')=z_r(h')-z_j(h').
$$

The two competing margins are bounded together. Intermediate representations are characterized by interval widths, representation-radius upper bounds and amplification upper bounds, rather than discrete intermediate classes.

**The formal property is conditional on the backbone feature box.** The feature-space radii are not equivalent to the pixel-space attack budgets. The certificates do not establish robustness of the image-to-backbone mapping or of the fused object predictions.

| Verification setting | Value |
| --- | --- |
| Method | `CROWN-Optimized` |
| Relative feature radii | 0.02, 0.04, 0.08 |
| Maximum optimization iterations | 20 |
| Alpha learning rate | 0.1 |
| Bound convolution mode | `matrix` |
| Observation points | BBF, RN, RHA, RHG, RL |
| Random seed | 42 |

Complete branch-and-bound verification is a possible escalation for inconclusive cases, but is not part of the reported Optimized-CROWN deployment experiment.

## Original experiments

### Data and repository layout

The following layout describes the experiment directories and the deployment add-on. Adapt paths to the actual checkout. The baseline projects and datasets must be available separately.

```text
<workspace>/
├── Baseline/
│   ├── BDD100k/
│   └── Nuimages/
├── BDD100K-Gate-Segment-Verification/
│   ├── configs/
│   ├── gateverify/
│   ├── scripts/
│   └── requirements.txt
├── NuImages-Gate-Segment-Verification/
│   ├── configs/
│   ├── gateverify/
│   ├── scripts/
│   └── requirements.txt
└── Optimized-CROWN-Deployment/
    ├── prepare.py
    ├── inference.py
    ├── certify.py
    ├── verifier.py
    ├── compare.py
    ├── common.py
    └── power.py
```

| Dataset | Object-presence targets | Original fixed cohort used in deployment |
| --- | --- | --- |
| BDD100K | Car, pedestrian, traffic sign | First 100 entries of `test_fixed.json` |
| nuImages | Car, pedestrian, traffic cone | First 100 entries of `test_fixed.json` |

BDD100K baseline assets include `scripts/bdd100k_moe_train.py`, `data/metadata_files/metadata/test_fixed.json`, and `train_models/moe_stage3/checkpoints/best.pt` under `Baseline/BDD100k/`. The corresponding nuImages assets are `Scripts/nuimages_moe_train.py`, `metaoutputs/nuimages_metadata/test_fixed.json` and `experiments/nuimages_moe_stage3/checkpoints/best.pt` under `Baseline/Nuimages/`. Retain the checkpoint run configuration and metadata bundle as required by the original loader.

Obtain the datasets from their official providers ([BDD100K](https://www.vis.xyz/bdd100k/) and [nuImages](https://www.nuscenes.org/nuimages)) and observe their access and redistribution terms. Do not publish image-containing cohort archives without permission.

### Installation on the GPU server

Use the existing working verification environment where possible. The reported reference deployment used Python 3.11.15, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, NumPy 2.4.6 and auto-LiRPA 0.7.2. The exact auto-LiRPA source revision was:

```text
5a098e8f9fb5786a428a024981d833d303921f2d
```

For a new server installation, create an isolated Python 3.11 environment and install a CUDA-enabled PyTorch build compatible with the host driver. The following example assumes the reference CUDA 12.4 build is available for the server architecture.

```bash
conda create -n bdd-gate-verifier python=3.11 pip -y
conda activate bdd-gate-verifier
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
cd /path/to/BDD100K-Gate-Segment-Verification
python -m pip install -r requirements.txt
python -m pip install -e .

git clone https://github.com/Verified-Intelligence/auto_LiRPA.git "$HOME/auto_LiRPA-crown"
git -C "$HOME/auto_LiRPA-crown" checkout 5a098e8f9fb5786a428a024981d833d303921f2d
python -m pip install -e "$HOME/auto_LiRPA-crown"
python -m pip check
python -c 'import torch, auto_LiRPA; assert torch.cuda.is_available(); print(torch.__version__, auto_LiRPA.__version__)'
```

Use the recorded package inventory to reproduce exact dependency versions. The commands above are setup guidance, not a fully locked environment. The full Alpha-Beta-CROWN repository is optional for the reported incomplete bound-propagation experiment. Do not replace the pinned auto-LiRPA revision with the latest release without validating the results.

### Configuration

Select the appropriate dataset configuration (`configs/bdd100k_gate.yaml` or `configs/nuimages_gate.yaml`). Copy the example configuration if necessary. Check the baseline training script, run directory, checkpoint, metadata directory, and the paths in `test_fixed.json`. If data have moved, configure the path remapping or update a separate deployment configuration without changing the historical experiment files. The nuImages metadata uses a legacy field named `traffic_sign_present` for traffic-cone presence in the original training pipeline. Verify that semantic mapping before using it. Do not substitute actual traffic-sign annotations for traffic-cone labels.

Keep `project.require_cuda: true` for GPU experiments. Select an available GPU; the logical device `cuda:0` may refer to a different physical GPU when `CUDA_VISIBLE_DEVICES` is set.

### Run order

Run from the appropriate dataset project directory. The BDD100K example below also applies to nuImages with its corresponding directory and configuration.

```bash
conda activate bdd-gate-verifier
CFG=configs/bdd100k_gate.yaml
python scripts/check_setup.py --config "$CFG"
```

Start with a small empirical evaluation:

```bash
python scripts/run_attacks.py --config "$CFG" \
  --attacks hsj square transfer_pgd --max-samples 10
```

After validation, run the configured cohort and all attacks:

```bash
python scripts/run_attacks.py --config "$CFG" --attacks hsj square transfer_pgd
```

An individual attack can be selected with `--attacks hsj`, `--attacks square` or `--attacks transfer_pgd`. Removing `--max-samples` uses the configuration's sample limit, not necessarily the entire dataset. Preserve the final study's attack parameters instead of increasing them arbitrarily.

Run formal verification and generate the report:

```bash
python scripts/run_verification.py --config "$CFG" --max-samples 10
# Use a separate output directory for the final run.
python scripts/run_verification.py --config "$CFG"
python scripts/make_report.py --config "$CFG"
```

Set `project.output_dir` to a new directory before the final run to preserve smoke-test results. Run radii separately through configuration copies if memory is limited.

### Original evaluation metrics and outputs

Empirical metrics include route attack success, clean/adversarial routing margins, Jensen-Shannon divergence, perturbation norms, query accounting, segment cosine similarity and relative L2 drift, downstream multi-label F1, AUROC, average precision, balanced accuracy and calibration metrics. Report failed attack initializations separately. The reporting configuration specifies 2,000 bootstrap resamples and 95% confidence intervals.

Formal metrics include certified and unknown counts, errors, minimum lower routing margins, mean/max coordinate interval widths, representation-radius upper bounds, amplification and runtime. Empirical attack outcomes and feature-space certificates must be reported separately.

```text
<configured-output-directory>/
├── attacks/
│   ├── sample_metrics.csv
│   └── segment_metrics.csv
├── verification/
│   ├── certificates.csv
│   └── segment_bounds.csv
└── report/
    └── generated summaries and plots
```

Consult the report generator for exact output filenames. The original attack pipeline does not preserve the exact adversarial input tensors required for a deterministic replay.

## Embedded hardware deployment

The deployment add-on evaluates two workloads independently: full perception inference through ONNX Runtime and native Optimized-CROWN verification through PyTorch and auto-LiRPA. The latter reuses server-generated feature arrays, rather than running the backbone during each verification attempt. No adversarial attacks are generated on the embedded device in this study.

### Reference platforms

| Component | GPU server reference | Embedded device |
| --- | --- | --- |
| GPU | NVIDIA RTX A6000 | NVIDIA Jetson Orin Nano Developer Kit, 8 GB |
| Architecture | x86-64 | aarch64 |
| Operating system | See recorded server environment | Ubuntu 24.04.5 LTS |
| Jetson Linux (L4T) | Not applicable | R39.2.2 |
| Python | 3.11.15 | 3.12.3 |
| PyTorch (verification) | 2.6.0+cu124 | 2.13.0+cu132 |
| CUDA | 12.4 (PyTorch build) | 13.2 (toolkit 13.2.86) |
| auto-LiRPA | 0.7.2, pinned commit | Same source revision |
| ONNX Runtime | 1.19.2 (CPU export check) | 1.28.0+reachy.jp72.cu132.sm87 |
| NumPy (verification) | 2.4.6 | 2.4.6 |
| NumPy (embedded inference) | Not applicable | 1.26.4 |
| Power mode | Not applicable | 15 W (mode 0 on reference device) |

The hardware comparison uses the RTX A6000 reference run, not the L40S timing results from the earlier manuscript experiment. Jetson software compatibility restrictions are described below. Keep inference and verification in separate environments.

### 1. Prepare matched deployment packs on the GPU server

Clone the existing Conda environment to preserve the original installation. From the workspace containing both dataset projects and the deployment add-on:

```bash
conda create -n crown-deployment --clone bdd-gate-verifier -y
conda activate crown-deployment
python -m pip install onnx==1.19.1 onnxruntime==1.19.2
python -m pip check

export ROOT="$PWD"
export KIT="$ROOT/Optimized-CROWN-Deployment"
export BDD="$ROOT/BDD100K-Gate-Segment-Verification"
export NU="$ROOT/NuImages-Gate-Segment-Verification"
mkdir -p "$KIT/artifacts" "$KIT/results/server" "$KIT/environment"
python -m pip freeze > "$KIT/environment/server_packages.txt"
nvidia-smi > "$KIT/environment/server_gpu.txt"
git -C "$HOME/auto_LiRPA-crown" rev-parse HEAD > "$KIT/environment/verifier_commit.txt"
```

Use the actual auto-LiRPA checkout path in the last command. Prepare dataset-specific deployment YAML files under each project's `configs/` directory, with valid baseline and image paths. Use absolute paths where required by the data loader. The deployment script resolves the dataset project from the configuration file's parent directory.

If using an earlier `prepare.py` that expects `traffic_cone_present`, adapt its metadata lookup only after checking the original nuImages training code. In the verified reference deployment the legacy `traffic_sign_present` field represents traffic cones. The semantic output class remains traffic cone; the original annotations and model weights remain unchanged.

```bash
python "$KIT/prepare.py" --dataset bdd100k \
  --config "$BDD/configs/bdd100k_deployment.yaml" \
  --out "$KIT/artifacts/bdd100k"
python "$KIT/prepare.py" --dataset nuimages \
  --config "$NU/configs/nuimages_deployment.yaml" \
  --out "$KIT/artifacts/nuimages"
```

The named deployment YAML files must be created or supplied before running these commands. Use `--n 3` and separate output directories for a preliminary export test. The default pack size is 100. The script exports the original FP32 model at static batch size one using ONNX opset 17, validates the graph and checks native activations against the segmented router. Each pack contains:

```text
artifacts/<dataset>/
├── perception.onnx    # probabilities, router logits, backbone features
├── cohort.npz         # pixels, labels, features, scales, logits, probabilities, IDs
├── router.npz         # original router parameters
└── manifest.json     # architecture, settings and SHA-256 checksums
```

Preserve the exact packs for the paired experiment. The feature standard deviations and clean route labels are replayed from the server. No independent resampling is performed. Before transfer, validate ONNX inference against the native reference arrays with `atol=2e-5`, `rtol=2e-4` and identical routing and thresholded multi-label predictions.

### 2. Generate server reference certificates

From the deployment directory, first run a three-image pilot for each dataset, then the full reference runs after confirming successful execution.

```bash
cd "$KIT"
set -o pipefail
for ds in bdd100k nuimages; do
  python -u certify.py --pack "artifacts/$ds" \
    --out "results/server/${ds}_pilot" --device cuda:0 \
    --mode full --n 3 --repeats 1 || break
done
```

```bash
for ds in bdd100k nuimages; do
  python -u certify.py --pack "artifacts/$ds" \
    --out "results/server/$ds" --device cuda:0 \
    --mode full --n 100 --repeats 1 \
    2>&1 | tee "results/server/${ds}_full.log" || break
done
```

Check every `summary.csv` for errors and incomplete diagnostics before transferring the reference results. Each full dataset run contains 300 measured cases and 1,500 intermediate bound records. One case comprises the two-margin specification and all five observation-point bound computations. The server reference does not measure power or energy.

### 3. Transfer the deployment package

From the parent directory of `Optimized-CROWN-Deployment`:

```bash
cd "$ROOT"
tar -czf Optimized-CROWN-Jetson-Deployment.tar.gz \
  Optimized-CROWN-Deployment/*.py \
  Optimized-CROWN-Deployment/README.md \
  Optimized-CROWN-Deployment/artifacts \
  Optimized-CROWN-Deployment/results/server \
  Optimized-CROWN-Deployment/environment
sha256sum Optimized-CROWN-Jetson-Deployment.tar.gz \
  > Optimized-CROWN-Jetson-Deployment.tar.gz.sha256
```

Transfer both files to a dedicated directory on the Jetson, using SCP or another trusted file-transfer method. On the Jetson:

```bash
mkdir -p "$HOME/Desktop/Jetson-deployment/Optimized-CROWN"
cd "$HOME/Desktop/Jetson-deployment/Optimized-CROWN"
# Place both transferred files in this directory before continuing.
sha256sum -c Optimized-CROWN-Jetson-Deployment.tar.gz.sha256
tar -xzf Optimized-CROWN-Jetson-Deployment.tar.gz
cd Optimized-CROWN-Deployment
ls -lh artifacts/{bdd100k,nuimages}/
```

Continue only if the checksum passes. Do not publish this archive to a public repository unless the dataset and model licenses permit redistribution.

### 4. Record the embedded configuration

```bash
mkdir -p environment/jetson results/jetson
cat /etc/os-release > environment/jetson/os.txt
cat /etc/nv_tegra_release > environment/jetson/l4t.txt
/usr/local/cuda/bin/nvcc --version > environment/jetson/cuda.txt
sudo nvpmodel -q > environment/jetson/power_mode.txt
sudo jetson_clocks --show > environment/jetson/clocks.txt
free -h
df -h /
timeout 3s tegrastats --interval 100
```

Confirm the 15 W power mode, adequate storage and memory, and the presence of the `VDD_IN` telemetry field. The `timeout` command here only stops the telemetry probe. Do not change clocks or power mode between measurements. Keep the device powered and avoid concurrent workloads.

### 5. Run ONNX inference on the Jetson

Use an ARM64 CUDA-enabled ONNX Runtime build validated for the device. The reference experiment reused the `csa_jetson_env` environment with ONNX Runtime `1.28.0+reachy.jp72.cu132.sm87`. A standard desktop wheel is not a substitute for this build. The wheel is a pre-existing prerequisite; this repository does not establish a fresh installation source for it.

```bash
source "$HOME/csa_jetson_env/bin/activate"
unset PYTHONPATH
python -c 'import onnxruntime as o; print(o.__version__, o.get_available_providers())'
python -m pip freeze > environment/jetson/inference_packages.txt
set -o pipefail
for ds in bdd100k nuimages; do
  python -u inference.py --pack "artifacts/$ds" \
    --out "results/jetson/${ds}_inference" --repeats 3 --duration 20 \
    2>&1 | tee "results/jetson/${ds}_inference.log" || break
done
```

Inspect the two `parity.json` files and confirm that all three floating-point output checks pass, routing and prediction agreement are as expected, and profiling records actual CUDA node execution. Selecting a CUDA provider alone is insufficient to establish GPU placement. The reported profiling runs recorded 412 CUDA-attributed node events per dataset and no CPU-attributed node events.

| Inference measurement parameter | Setting |
| --- | --- |
| Precision | FP32, TF32 disabled |
| Input | Prepared RGB tensors, batch size 1 |
| Predictive consistency | All 100 matched images per dataset |
| Benchmark input sequence | First 32 prepared tensors, cycled |
| Repetitions | 3 per dataset |
| Idle / warm-up / active windows | 10 s / 10 s / at least 20 s |
| Power source | `VDD_IN` module input rail |
| Requested sampling interval | 100 ms |

Latency includes synchronous host-side dispatch and returned outputs (probabilities, logits, features). It excludes image preprocessing, model loading and metric computation. Report mean and P95 latency, throughput, module input power and energy per image. Aggregate the three repetitions using mean and sample standard deviation.

### 6. Configure native Optimized-CROWN verification

ONNX Runtime does not execute the gradient-based bound optimization. Use a separate Python environment. The reference Jetson experiment used the following **experimentally tested but not officially supported** configuration. Prefer a supported native Jetson PyTorch build and a compatible auto-LiRPA environment for new platforms, and validate parity before changing the reference configuration.

```bash
deactivate
python3 -m venv "$HOME/crown_jetson_env"
source "$HOME/crown_jetson_env/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --only-binary=:all: \
  torch==2.13.0+cu132 \
  --index-url https://download.pytorch.org/whl/cu132 \
  --extra-index-url https://pypi.org/simple
python -m pip install --no-cache-dir numpy==2.4.6 appdirs==1.4.4 graphviz==0.21 tqdm==4.70.1

mkdir -p "$HOME/crown_sources"
git clone https://github.com/Verified-Intelligence/auto_LiRPA.git "$HOME/crown_sources/auto_LiRPA"
git -C "$HOME/crown_sources/auto_LiRPA" checkout 5a098e8f9fb5786a428a024981d833d303921f2d
export PYTHONPATH="$HOME/crown_sources/auto_LiRPA"
python -c 'import torch, auto_LiRPA; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), auto_LiRPA.__version__, auto_LiRPA.__file__)'
python -m pip freeze > environment/jetson/packages.txt
python -m pip check > environment/jetson/dependency_check.txt 2>&1
git -C "$HOME/crown_sources/auto_LiRPA" rev-parse HEAD > environment/jetson/verifier_commit.txt
git -C "$HOME/crown_sources/auto_LiRPA" status --short > environment/jetson/verifier_git_status.txt
```

The pinned auto-LiRPA revision declares Python 3.11 and PyTorch below 2.12. Direct source import was used on Jetson without editing its dependency declaration or algorithm. The installed PyTorch wheel warned that SM 8.7 was unsupported, and `pip check` reported an unsupported cuSPARSELt dependency. These warnings remain unresolved; the procedure below validates the specific workload, not general platform support. Do not suppress the warnings or install a CPU fallback.

For earlier deployment scripts that retrieve the verifier version using `md.version('auto-lirpa')`, direct source import does not provide installed-package metadata. Apply the following one-time metadata-only correction if required:

```bash
python - <<'PY'
from pathlib import Path
p = Path('certify.py')
s = p.read_text()
old = "md.version('auto-lirpa')"
new = "__import__('auto_LiRPA').__version__"
if old in s:
    assert s.count(old) == 1
    p.with_suffix('.py.bak').write_text(s)
    p.write_text(s.replace(old, new))
    print('Updated verifier version retrieval only.')
else:
    assert new in s, 'Inspect version retrieval manually.'
PY
python -m py_compile certify.py
```

Run a CUDA bound-optimization smoke test before testing the actual router:

```bash
python - <<'PY'
import torch
from torch import nn
from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device('cuda:0')
model = nn.Sequential(nn.Linear(8,16), nn.ReLU(), nn.Linear(16,3)).to(dev).eval()
x = torch.randn(1,8,device=dev)
bm = BoundedModule(model,x,device=dev,bound_opts={'optimize_bound_args': {'iteration':20,'lr_alpha':0.1}})
bx = BoundedTensor(x,PerturbationLpNorm(norm=float('inf'),eps=0.02))
lb,ub = bm.compute_bounds(x=(bx,),method='CROWN-Optimized')
torch.cuda.synchronize()
with torch.no_grad(): y = model(x)
assert torch.isfinite(lb).all() and torch.isfinite(ub).all()
assert (lb <= ub).all() and (lb <= y+1e-5).all() and (ub >= y-1e-5).all()
print('CUDA Optimized-CROWN smoke test passed')
PY
```

A successful smoke test is not a guarantee of correct operation for every model. Stop if it fails. Validate NumPy-to-CUDA transfers, forward and backward operations, and the real-router pilot before proceeding.

### 7. Pilot verification and telemetry validation

```bash
set -o pipefail
for ds in bdd100k nuimages; do
  python -u certify.py --pack "artifacts/$ds" \
    --out "results/jetson/${ds}_pilot" --device cuda:0 \
    --mode full --n 3 --repeats 1 \
    2>&1 | tee "results/jetson/${ds}_pilot.log" || break
done
```

Compare the nine cases and 45 segment records per dataset against the corresponding server records using image index, radius and repetition as keys (also include the segment name for segment records). Check identical clean routes, radii and certificate outcomes, finite bounds, numerical discrepancies and absence of errors. The full comparison script requires identical cohort size; use the matching server pilot when comparing pilot certificates.

Test energy integration separately:

```bash
python - <<'PY'
from power import Power
from pathlib import Path
import time
with Power(Path('results/jetson/power_smoke.log')) as p:
    t = time.perf_counter()
    time.sleep(10)
    end = time.perf_counter()
    e = p.energy(t,end)
    print('Energy (J):',e,'Mean power (W):',e/(end-t))
PY
```

The reference pilots completed all 18 cases and 90 segment records, with identical certification decisions across platforms. Do not proceed to the full evaluation if the pilot or telemetry checks fail.

### 8. Full embedded verification

Run each dataset sequentially after successful validation. Preserve earlier output directories; scripts require new output paths.

```bash
for ds in bdd100k nuimages; do
  python -u certify.py --pack "artifacts/$ds" \
    --out "results/jetson/$ds" --device cuda:0 \
    --mode full --n 100 --repeats 1 --power \
    2>&1 | tee "results/jetson/${ds}_full.log" || break
done
```

Each radius has one complete warm-up case, a 10-second model-loaded idle measurement and one measured pass through 100 images. The full study comprises 600 measured verification cases and 3,000 segment records on each platform, excluding warm-up. Verification latency includes bound graph construction, optimization, GPU synchronization and retrieval of bounds. It excludes model loading and backbone feature extraction. The active energy window also includes case bookkeeping and progress output. Report mean and P95 over completed cases, throughput over all attempted cases, and errors separately. Peak PyTorch allocation is not total device memory usage.

The `Power` class samples module input power using `tegrastats`, timestamps the samples and integrates power over the measured windows using the trapezoidal rule. For duration $T$, integrated energy $E$ and $N$ attempts or images,

$$
P_{\rm active}=E/T,\qquad e=E/N,\qquad e_{\rm incr}=(E-P_{\rm idle}T)/N.
$$

The idle baseline is condition-specific. Total energy is the primary energy metric. The rail does not measure total carrier-board or wall-plug energy. Telemetry gaps and missing boundary samples must be investigated rather than silently interpolated across long gaps.

An optional `--mode margin` run measures only routing-margin verification and is not comparable to `--mode full`. An optional `--local-features` run consumes Jetson-generated ONNX features from `predictions.npz`; use a separate output directory and report it as a different experiment. Neither optional workload was part of the reported full matched-feature evaluation.

### 9. Compare platforms and preserve results

```bash
mkdir -p results/comparison
for ds in bdd100k nuimages; do
  python compare.py --server "results/server/$ds" \
    --jetson "results/jetson/$ds" \
    --out "results/comparison/${ds}_agreement.csv" || break
done
```

The comparison checks the checkpoint and pack hashes, cohort size, verification settings, source type, auto-LiRPA version, clean routes and perturbation radii. It reports paired certificate agreement and MAE of the minimum lower routing margin for the first pass. Check source commits separately. Compare the intermediate `segments.csv` files by `(index, rho, repeat, segment)` and calculate absolute differences in `mean_width` and `amplification_upper`, without dropping difficult cases. Each dataset-radius-segment combination contains 100 matched records.

## Results and reproducibility

### Reference deployment results

The reported completed runs produced the following certification rates and mean full verification latencies. These are observed reference results, not required target values for other machines.

| Dataset | Relative radius | Certified on both (%) | Server mean (s) | Jetson mean (s) | Jetson energy (J/attempt) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BDD100K | 0.02 | 47 | 9.61 | 51.31 | 308.27 |
| BDD100K | 0.04 | 7 | 10.38 | 51.13 | 304.70 |
| BDD100K | 0.08 | 0 | 10.07 | 51.02 | 302.62 |
| nuImages | 0.02 | 68 | 9.34 | 50.68 | 301.46 |
| nuImages | 0.04 | 37 | 9.11 | 50.56 | 299.78 |
| nuImages | 0.08 | 0 | 9.31 | 50.60 | 302.33 |

Both platforms completed all 600 measured cases and 3,000 intermediate bound records without execution or diagnostic errors. Individual certificate status agreement was 100%. The embedded inference runs preserved the routing decisions and thresholded predictions for all 200 matched images, at approximately 20 images/s. These observations support the feasibility of embedded execution, not real-time per-frame certification.

### Output files

```text
results/
├── server/<dataset>/
│   ├── cases.csv
│   ├── segments.csv
│   ├── summary.csv
│   └── environment.json
├── jetson/<dataset>/
│   ├── cases.csv
│   ├── segments.csv
│   ├── summary.csv
│   ├── environment.json
│   ├── power.csv
│   └── power.log
├── jetson/<dataset>_inference/
│   ├── parity.json
│   ├── predictions.npz
│   ├── hardware.csv
│   ├── power.csv
│   ├── power.log
│   └── placement_*.json
└── comparison/
    ├── bdd100k_agreement.csv
    ├── nuimages_agreement.csv
    └── segment_agreement.csv  # derived analysis, not produced by compare.py
```

The consolidated `Optimized-CROWN-Hardware-Results` archive from the reference study includes the raw results, environment records, manifests and deployment scripts. Its `results/final/` directory contains the following derived manuscript summaries:

| File | Contents |
| --- | --- |
| `inference_hardware_summary.csv` | Mean and sample SD over three hardware repetitions |
| `inference_parity_summary.csv` | Macro F1, output errors and agreement |
| `verification_hardware_summary.csv` | Server and Jetson verification summaries |
| `bdd100k_agreement.csv` | Paired certification comparison |
| `nuimages_agreement.csv` | Paired certification comparison |
| `segment_agreement.csv` | Paired interval-width and amplification comparison |

The consolidation step is post-processing of measured records, not another experiment. Preserve raw records and derive summaries with equal cohort weighting per condition. For inference, aggregate `hardware.csv` columns across repetitions using sample SD (`ddof=1`); do not report the single verification pass as repeated hardware trials. The raw server and embedded `summary.csv` files supply the verification summary. The parity JSON files supply the inference parity summary.

Retain the original deployment packs separately. The results-only archive is insufficient to reproduce execution without the packs or original baseline assets. Preserve exact source revisions, checkpoint and configuration checksums, image IDs, package inventories, runtime warnings, power and clock configuration, and any deployment-only patch. When preparing a public release, exclude private filesystem paths, raw dataset images, credentials, and restricted model or data artifacts. Do not expose private paths embedded in cohort image IDs or logs.

## Limitations

- A `certified` outcome establishes the specified feature-space routing property under the verifier's numerical assumptions. An `unknown` outcome is inconclusive, not proof of vulnerability or a counterexample. An attack failure is not a certificate. Execution and diagnostic errors must be reported separately.
- The configuration includes `timeout_seconds: 300`, but the original verification driver and deployment driver do not enforce a per-case timeout. Do not describe this value as an enforced runtime limit. Unsupported operations and exceptions must not be relabeled as certificates.
- The original HSJ query-budget field is not an enforced query limit in the supplied wrapper; the actual norm and query accounting require inspection. Transfer attack optimization steps do not equal target-model queries. These empirical limitations are independent of the embedded feature-space verification workload.
- The Jetson verifier uses an environment outside the declared Python/PyTorch compatibility range of the pinned auto-LiRPA revision. SM 8.7 and cuSPARSELt warnings remain unresolved. Successful execution and matched numerical results establish evidence for the evaluated workload only.
- Identical certification decisions and small cross-platform discrepancies do not constitute an independent proof of floating-point soundness.
- The matched verification experiment uses shared server-generated features and scales. The independent ONNX inference experiment measures local feature agreement. No end-to-end pixel certificate or locally extracted-feature certification experiment is claimed.
- The verification results use one pass over a fixed cohort of 100 images per dataset; inference timing uses three repetitions. The results do not establish performance across checkpoints, arbitrary hardware, or all dataset images.
- Server energy is not measured. Embedded energy is module input energy, not wall-plug energy. No server-to-Jetson energy savings or real-time verification claim is made.

## Citation

If you use this work, cite the associated manuscript and the original trained MoE baseline. Also cite BDD100K, nuImages, ConvNeXt-V2, HopSkipJump, Square Attack, PGD, auto-LiRPA, and optimized CROWN as appropriate. Cite β-CROWN or BICCOS only when using those methods. Add the final manuscript citation and repository license when available; neither is inferred here.
