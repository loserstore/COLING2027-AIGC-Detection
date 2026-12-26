# Multilingual text detection with three Qwen classifiers

COLING 2027 · AIGCTrustDetect · Shared Task 1 · Phase 2

The system runs Qwen3-8B, Qwen3.5-9B and Qwen3-14B independently on each text. It combines their outputs with a fixed CatBoost and LightGBM ensemble. The [technical report](technical_report.pdf) describes the method. This repository contains training and inference code with portable paths. The official datasets, test predictions, and trained weights are excluded. All commands below run from the repository root on Linux.

## 1. Environment and inputs

The runs used Python 3.10.18, NVIDIA RTX 3090 GPUs with 24 GB each and PyTorch 2.9.1 with CUDA 12.8. Use a compatible NVIDIA driver. Git and a working C++ toolchain are useful for installing dependencies. Use a fresh working directory for each reproduction. Do not reuse score or model caches from a different run.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false
mkdir -p work/data/track1
curl -fL https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json -o work/data/track1/train.json
curl -fL https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json -o work/data/track1/testp2.json
curl -fL https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz -o work/lid.176.ftz
python reproduce.py prepare
```

Official links are provided under [Task 1 downloads](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#downloads). The preparation command downloads three pinned Hugging Face model revisions into `work/hub`, partitions the official training groups with seed 42, checks the split hashes and builds full-data token caches. The test file is read only by inference and output verification. fastText identifies the source language of each training group from its human text. No language ID is used at inference.

## 2. Train the calibration backbones

The first set of classifiers learns on 46,080 texts. Their scores on 11,520 held-out training texts provide the inputs for the tree models. Run the commands sequentially, adjusting the visible GPU indices to the host. For the original training layout, use two GPUs for 8B and 9B and four for 14B. A smaller number of GPUs changes the order of distributed updates.

```bash
CUDA_VISIBLE_DEVICES=0,1 python reproduce.py calibration --key qwen3_8b --devices 2
CUDA_VISIBLE_DEVICES=0,1 python reproduce.py calibration --key qwen35_9b --devices 2
CUDA_VISIBLE_DEVICES=0,1,2,3 python reproduce.py calibration --key qwen3_14b --devices 4
python reproduce.py trees
```

Each run uses 4,320 updates, microbatch 1, effective batch 32, three epochs, 4-bit NF4 with double quantization, BF16 compute and paged 8-bit AdamW. The historical 9B calibration job resumed at step 2,880. A continuous rerun uses the same schedule. The two tree families are trained on identical group-disjoint folds using seeds 13, 42 and 2026. The name `folds/3` is an internal configuration index. It contains 15 CatBoost and 15 LightGBM models. The first two indices of the compatibility metadata are unused.

## 3. Train the full-data backbones

Initialize each adapter from its original model snapshot. None of the calibration adapters are resumed in this stage. Use the same prompt, 1,024-token limit, effective batch 32, seed 42 and a linear decay from a peak learning rate of 0.0001 after 162 warmup steps. Each full run is 5,400 steps. Checkpoints are saved every 450 steps. The launcher checks that the specified number of GPUs matches the visible device count.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 train_track1_full.py --key qwen3_8b --micro 4
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 train_track1_full.py --key qwen3_14b --micro 2
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 train_track1_full.py --key qwen35_9b --micro 2
```

The original 14B run resumed from step 2,700 with microbatch 1 and accumulation 16. To follow this schedule, stop the initial run after the checkpoint marker appears and resume with the same two GPUs. The original 9B run used the optional accelerated kernels for training and reloaded the completed step-5,400 checkpoint in the standard environment for export. For the accelerated 9B training command, use a separate environment inheriting the above dependencies with `flash-linear-attention==0.6.1`, `fla-core==0.6.1` and `causal-conv1d==1.6.2.post1`. Use the standard environment for inference. GPU kernels, RNG state, resumption and library builds can affect numerical reproducibility.

```bash
full=work/runs/track1_full_57600_3epochs_20261221
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 train_track1_full.py --key qwen3_14b --micro 1 --resume "$full/qwen3_14b/model/checkpoint-2700"
```

The last command is an alternative continuation of the interrupted 14B run. Skip it if that run already completed. The full-training program verifies the completion marker, optimizer and RNG files when saving each checkpoint. The wrapper checks the completed adapters against the run metadata.

## 4. Generate predictions

Use one visible 24 GB GPU per invocation. These commands may run sequentially. They score each example independently. Partial files contain 50 records and are safe to resume within the same run. The final command verifies all IDs, probability arrays and tree digests before combining the three sets of scores.

```bash
CUDA_VISIBLE_DEVICES=0 python track1_phase2_full.py qwen3_8b
CUDA_VISIBLE_DEVICES=0 python track1_phase2_full.py qwen35_9b
CUDA_VISIBLE_DEVICES=0 python track1_phase2_full.py qwen3_14b
CUDA_VISIBLE_DEVICES="" python track1_phase2_full.py finish
out=work/runs/track1_phase2_full_20261226
python verify_track1_zip.py work/data/track1/testp2.json "$out/predictions_only.zip"
```

The result is `work/runs/track1_phase2_full_20261226/prediction.json`. The intermediate predictions-only archive is solely for validation. The official Phase 2 submission separately requires the predictions, this repository's technical report, and a one-line URL to the public repository. See the [Codabench submission instructions](https://www.codabench.org/competitions/18996/).

## Scope

The only task training data are the official training triplets. No prediction depends on another test record. The pipeline uses no web or retrieval tools at inference, no test-time adaptation, no group reconstruction and no test-set class quotas. The public code retains the training and inference routines and replaces local server paths with repository-relative paths. Training data, cached probabilities and generated submissions belong under the ignored `work/` directory.
