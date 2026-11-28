# Correction core and training

`operator.py` implements H and corrected B factors. `model.py` adds differentiable low-rank branches to an FP32 server. `data.py` handles query sampling and public adapter lookup. `train.py` trains U/V only. `reliability.py` estimates corrected output-row utility frequencies. `online.py` integrates frozen U/V, reliability-aware document weighting and masked LoRA aggregation.

## Configure before running

All settings are in root config.yaml. Fields marked TODO discuss remain null; training rejects them before preparing data or loading a model. No experiment hyperparameters are inferred from unit-test values.

```bash
python main.py --mode correction_train --model_name llama3.2-1b-instruct --run-id <new-id>
python main.py --mode correction_train --model_name llama3.2-1b-instruct --resume <trusted-local-checkpoint.pt>
```

The correction data split is always `correction.data.split: train`. This entrypoint samples every available train subset; the ordinary `--dataset/--type` arguments do not restrict correction sampling. Test data is never read. A single global seed drives separate reproducible query sampling and training combination RNGs.

Per subset, sample queries_per_subset (currently 3000), then reserve floor(N * reliability_ratio) sampled queries for later reliability statistics. Keep all documents attached to each sampled query. No single-document QA synthesis, retrieval or augmentation is performed. Same-precision combinations share one uniformly sampled precision; mixed combinations uniformly sample each source precision and reject all-identical draws. same_precision_ratio controls the probability of the first category. For a one-document record, only a single-precision combination is possible.

## Public LoRA index

Public document LoRAs must already exist. The index_file JSON has this schema:

```json
{
  "documents": {
    "hotpotqa/bridge/123": {
      "2": {
        "path": "relative/to/index/adapter-folder",
        "base_model_path": "/absolute/path/to/2bit-base",
        "epochs": 3,
        "passage_sha256": "sha256 of canonical UTF-8 passage text",
        "augmentation_sha256": "canonical JSON digest of the first augments entry including id"
      }
    }
  }
}
```

Each selected document needs entries for all configured precisions, including held-out reliability documents. `samples.json` records the exact required document keys and fingerprints. Config epochs must match the index; the value above only illustrates the schema. Missing or invalid entries are listed in missing_loras.json and stop execution before reranker/server loading. Existing motivation adapters are not automatically treated as matching these canonical documents.

Standard PEFT safetensors A/B factors are accepted. Actual alpha/r (or rsLoRA alpha/sqrt(r)) scaling is applied. Rank/alpha patterns, DoRA, bias updates and modules_to_save are rejected. The bank caches up to 32 CPU adapters; original tensors are detached and frozen. Training only registers U/V as trainable parameters.

## Objective and batching

Reranker scores are computed once per selected query, clamped nonnegative and normalized; zero totals fall back to equal weights. Saved weights are reused when resuming.

Server input uses the existing USER_PROMPT_LORA and chat template, without raw passages. Only answer tokens and the ending token contribute to QA cross-entropy; prompt labels are -100. Overlong examples raise an error instead of silently truncating answers. No examples are silently skipped.

Each query has its own adapter combination, so forwards are processed individually. batch_size * gradient_accumulation_steps defines the number of compositions per optimizer step, averaged by query, including a correctly scaled final partial group. The explicit loss adds regularization * sum(U^2 + V^2); optimizer weight_decay is zero. Adam/AdamW otherwise use their library defaults, with configurable constant/linear learning-rate scheduling and no gradient clipping. Server dropout is disabled with eval(); gradients through correction branches remain enabled.

## Checkpoints

Outputs live under correction.save_dir/<run-id>: samples.json, adapter_manifest.json, weights.json, missing_loras.json, metrics.jsonl, run.json, training_contract.json and checkpoint.pt. Checkpoints contain U/V, optimizer, epoch order/position, step, scheduler state, held-out loss history and Python/torch RNG states, but no frozen Server or LoRA weights. Saves occur at optimizer-step boundaries according to checkpoint_every_steps and at epoch end. Resume validates configuration/input fingerprints, restores state and discards metrics beyond the restored step. Use only trusted local checkpoint files. CPU interruption/resume matches uninterrupted training exactly in the tests; GPU bitwise determinism is not asserted.

No public LoRA training, reliability measurement, mask changes, selection changes or online aggregation changes are performed by this entrypoint.

## Validation boundaries

Configuration is checked once at correction_train entry. Prepared datasets follow the existing schema without repeating preparation-time identity checks. Composition order and weights are checked once in CorrectionModel; operator.py handles only detached factors and mathematical computation. Adapter file/config/provenance and finite tensors are checked at lookup/loading, with cached adapters reused across forwards. Shape/lookup mistakes inside the core use native PyTorch/Python errors. Checkpoint fingerprints and non-finite training losses/gradients remain guarded.

## Reliability estimation

Set correction.reliability.checkpoint to the completed trusted local checkpoint.pt and set combinations_per_query. The latter remains TODO discuss until confirmed.

```bash
python main.py --mode correction_reliability --run-id <new-statistics-id>
```

For the production run, independent workers can process the fixed reliability
tasks on multiple GPUs. The controller sums raw positive and total counts
before computing ratios, so GPU-local reliability proportions are never
averaged. A short run can be selected with `--max-tasks` and is allowed to
have incomplete precision coverage; the full run requires coverage for every
target layer and precision.

```bash
python scripts/run_reliability_parallel.py \\
  --run-id <new-statistics-id> \\
  --gpus 3,5,6,7
```

The controller stores shard logs under
`logs/correction-reliability/<run-id>/` and final counts, observations,
reliability vectors, summary statistics and run metadata under
`correction/reliability/<run-id>/`. Each shard is independent and loads the
same frozen best checkpoint. The output is safe to compare with a single-GPU
preflight because every observation has a stable task index.

The checkpoint directory supplies training_contract.json, samples.json, adapter_manifest.json and weights.json. Only partition=reliability queries are evaluated. The checkpoint's original precision list, QA max length, global seed and same_precision_ratio define the protocol; current reliability.combinations_per_query controls repetitions. Saved reranking weights are reused, without reranking or new data sampling. Source model/adapter fingerprints are checked before loading.

The server, original LoRA factors and U/V are frozen. The optional capture interface creates temporary corrected B tensors requiring gradients; each row utility is -sum(gradient * B_hat) across LoRA rank. Gradients already include aggregation weight and LoRA scaling. No mask or rescale factor is introduced, and no regularization loss is used in this measurement.

Every evaluated adapter occurrence increments its source precision's row count. Only utility > 0 increments the positive count; zero counts as nonpositive. Multiple adapters of the same precision each contribute an observation. Unvisited precision causes a coverage error, with raw counts retained, instead of writing a fabricated zero reliability vector.

Output: correction.save_dir/reliability/<run-id>/ contains observations.jsonl, counts.pt, reliability.pt, summary.json and run.json. Both tensor files are keyed by target-layer name and precision; positive/total vectors have length out_features, and reliability.pt additionally contains positive/total ratios in [0,1]. The output therefore aligns with the current B-row mask. No mask-loss or online weighting integration is included.

CPU tests cover signed local effects, finite-difference verification, repeated precision counts, missing coverage and unchanged parameters. Formal estimation requires a completed U/V training run and has not been executed.

## Initial run settings and validation loss

Current config uses p=8, V std=0.01, 1000 queries per subset, held-out ratio 0.2, public LoRA epochs=3, U/V epochs capped at 30 with early stopping, AdamW with explicit L2 coefficient 1e-6 and optimizer weight_decay=0. Batch size 1 with accumulation 8 yields an effective eight-query update. Same-precision ratio is 0.3; mixed is 0.7. Reliability uses eight combinations per held-out query. The reliability checkpoint is the best checkpoint from the completed U/V run.

Linear LR: warm up from zero to the configured peak 1e-4 over ceil(total_optimizer_steps * 0.05) steps, then decay to zero. The scheduler steps after each optimizer update; metrics record the LR used for that update. Checkpoints include scheduler state and are saved every 500 updates and at epoch end.

Held-out QA loss is measured before training and after every epoch using one fixed sampled composition per held-out query and the cached weights. No regularization is included, no gradients are computed, and an independent fixed RNG prevents evaluation from changing training sampling. Results are in validation.json and checkpoint state. This held-out set is also used for reliability, not an independent final benchmark.

## Current incremental public-LoRA workflow

The initial plan is now **1000 queries per each of six subsets**, not 3000. The obsolete sample3000-fixed-v1 directory was deleted before any LoRA training.

```bash
# CPU-only query and task planning (does not require U/V p, LR or optimizer settings).
python main.py --mode correction_prepare_lora --plan-only
# After resolving augmentation gaps and confirming GPU resources:
CUDA_VISIBLE_DEVICES=<gpu> python main.py --mode correction_prepare_lora
# U/V training reads the already prepared plan/index; it does not resample queries.
python main.py --mode correction_train --run-id <uv-run>
```

Current reusable weights: `/data1/liangzhilin/FedMosaic+/correction/lora/<dataset>/<subset>/<doc-id>/<bits>bit/`.
The next plan belongs to `/data1/liangzhilin/FedMosaic+/correction/runs/20260917-c8/plan/`.
Every reuse checks `metadata.json`, `adapter_config.json`, `adapter_model.safetensors`, and the full training contract. Complete matches skip both model loading and training; incomplete or mismatched adapters fail explicitly.

Query selection uses a deterministic random hash order within each frozen source subset, taking its first N entries. The current allocation uses 90% fit and one shared 10% held-out pool for early stopping and reliability. Each precision assignment has an independent seed from query, phase and repetition. The next plan will add eight training combinations per fit query as an explicit hyperparameter.

To expand, increase queries_per_subset and create the corresponding new plan directory; previous plan snapshots remain unchanged. Matching completed weights in the shared store are indexed and reused; only missing pairs need training. U/V rank p, LR, regularization and optimizer settings do not change the public-LoRA storage identity. Public LoRA rank, alpha, LR, epochs, seed, base path or document/augmentation fingerprints change that identity and create distinct weights. Reuse checks metadata and checksums before accepting weights. The current runner is sequential; no multi-process preparation was launched.

Plan files are samples.json, composition_plan.json, augmentations.json, plan_summary.json, missing_augmentations.json and index.json. Index links to its exact samples and plan. Training and reliability use the saved assignments. Runtime random sampling remains only as a fallback for low-level CPU fixtures. Preflight checks the task union only, not all document/precision pairs.

The archived C1 plan generated 37,808 public LoRAs. They were migrated into the shared readable store and remain reusable by future plans. The old plan snapshot and its duplicate index were removed after the archive manifest was written.

## Archived query1000 single-combination plan

The initial 6000 sampled queries are retained in sampled_queries.json for provenance. Effective samples.json now contains 5956 queries (4762 fit, 1194 reliability): 44 queries with an incomplete gold-document augmentation are skipped; nine other queries lose one incomplete background document each. No replacement queries/documents are sampled. Source datasets and retained query roles are unchanged. The fixed plan has 23234 documents and 37808 LoRA tasks, estimated 149612305280 bytes. No incomplete augmentation remains in the effective task set.

Filtering was performed by the private datasets/prep/filter_correction_plan.py; public correction code does not load gold metadata. The completed C1 checkpoint and reliability are archived under `correction/archive/20260914-c1/`. The old plan, diagnostics and duplicate runtime artifacts were removed after archiving.

## Authorized parallel public-LoRA run

Parallel execution is controlled by `scripts/run_public_lora_parallel.sh`:

```bash
./scripts/run_public_lora_parallel.sh \
  --preparation-dir /data1/liangzhilin/FedMosaic+/correction/runs/<date>-c<combos>/plan \
  --run-id public-lora-q1000-<timestamp>
```

The shell script reads the configured GPUs and worker count, partitions the fixed task plan, launches one serial Python worker per slot, retries failed workers once, waits for all workers, and publishes the final index. Python keeps only the single-task LoRA training and metadata logic. Completed adapter metadata is reused on restart, and worker output is written under `logs/correction-public-lora/<run-id>/`.


### CPU LoRA prefetch

`correction.training.prefetch_batches` controls a single CPU loader thread for
fixed-plan U/V training. `1` holds one future logical batch; `0` loads synchronously.
Sampling, U/V updates, validation, and checkpoint contents are unchanged. Resume
rebuilds prefetch from the saved position. Worker errors propagate to the trainer;
early stop closes the loader. Runtime random sampling uses synchronous loading.

Default is **0**: a GPU 6 comparison of identical 20-step runs took 64.28 seconds
without prefetch and 68.01 seconds with depth 1. Losses and final U/V tensors were
identical. This single ordered comparison does not establish a general slowdown,
but provides no evidence to enable prefetch by default. Shared CPU/storage and
Python thread contention may limit overlap; these causes were not isolated.

Reproduce with `python scripts/profile_correction_gpu.py --gpu 6 --compare-prefetch`.
Logs: `logs/correction-profiling/gpu6-20260914T081339Z/run.json`.
The command runs short diagnostic training only and writes separate artifacts.

### Four-GPU U/V training

`correction.training.gpus: [2, 5, 6, 7]` selects one process per GPU for
`scripts/run_correction_ddp.sh`. The existing batch size times accumulation remains
the **global** batch (8). Each rank processes alternating positions from each
fixed global group, normally two queries per optimizer update. Loss scaling uses
the actual global group size, including the final six-query group. QA and L2 both
participate in the DDP graph, so all precision parameters receive synchronized
gradients. CPU prefetch stays disabled for DDP.

Validation partitions held-out queries across ranks and reduces their summed QA
loss. Only rank zero writes metrics and checkpoints. Checkpoints contain each
rank's RNG state; resume uses the same world size and fixed-plan position. The
DDP entry point accepts `--resume /absolute/path/checkpoint.pt` with the original
resolved config.

The launch script first compares serial and distributed real-model training on
8+8+6 queries, including checkpoint resume and held-out loss. Only a successful
check starts the full run. Use a unique run ID; `nohup` or a detached session lets
the coordinator survive SSH disconnection. Logs are under
`logs/correction-training/<run_id>/`; large artifacts use
`/data1/liangzhilin/FedMosaic+/correction/<run_id>/`.

Run `uv-ddp4-20260914T083744Z` passed the four-GPU check. U/V maximum absolute
difference versus serial was 1.01e-7, rank-to-rank difference zero, and validation
loss difference 2.09e-6. Full eight-query batches took 1.10–1.23 seconds in this
short check versus 3.30–3.35 seconds serial; this is not a full-run speed claim.
The background coordinator then started the complete 4,762-query, one-epoch run.

### Fresh 30-epoch run with early stopping (prepared, not launched)

The current config caps training at 30 epochs. Each epoch reuses the first pass's
query/precision pairs and deterministically shuffles query order. Validation and
reliability combinations stay fixed; no new public LoRA tasks are introduced.
`reuse_combinations: true` applies to both plan construction and training-plan
expansion. The original public-LoRA preparation files are preserved.

Learning rate warms from zero to 1e-4 over 30 optimizer steps, then stays constant.
Validation runs at baseline and each epoch end. `patience: 3` stops after three
consecutive epochs without an absolute loss decrease of at least 0.005 from the
last significant-improvement reference. Small cumulative decreases can therefore
reset patience. Any strict new minimum saves `best_checkpoint.pt`, even if its
improvement is smaller than 0.005. Baseline is eligible as best epoch 0.

`checkpoint.pt` retains the latest optimizer/scheduler, epoch totals, per-rank RNG,
and early-stopping state. Best checkpoints use the same format. Validation JSON
records epoch training means, held-out loss, best epoch/loss and patience count.
An already early-stopped checkpoint does not continue training on resume. The
reliability entry point accepts an earlier best checkpoint once its parent run
is completed, including early stopping.

The next run starts with fresh U/V and optimizer state. Only public LoRAs and the
previous run's reranker weights are reused. The weight cache path is explicit in
`correction.training.weights_cache`; cache coverage is checked before use. The
old one-epoch and GPU diagnostic U/V checkpoints were selected for deletion at
the user's request; historical logs, plans and public LoRAs remain.

No new GPU experiment is launched as part of this preparation. Wait for user
confirmation before invoking `scripts/run_correction_ddp.sh` with a new run ID.

### Reliability-aware document mask loss

`train.lambda_reliability: 1e-6` adds the sum of `(1 - R) * sigmoid(10 * mask_B)`
to the existing mask objective. `train.lambda_l1` still multiplies the original
sparsity sum. Hard-forward STE masking, B-row rescaling and bitpacked mask files
are unchanged. The reliability artifact is selected by `train.reliability_file`.

Both document and cluster mask-training functions accept explicit `source_bits`.
This must describe the cluster LoRA's real source precision. Reliability is loaded
once per process, matched by layer name after removing the PEFT prefix, detached,
and aligned with B output rows. There is no fallback to a different precision.
Setting `lambda_reliability` to zero preserves legacy loss and gradients and does
not require the reliability file or source precision.

Training logs include `mask_next_loss`, `mask_sparse_penalty` and
`mask_reliability_penalty` (the latter two include their coefficients). Only mask
logits train; the base model, LoRA A/B and reliability remain frozen.

The main offline workflow now supplies the device's explicitly registered
`source_bits` through cluster and document mask training. No full mask experiment
was launched during code integration.


### Device precision and offline artifact routing

`offline.device_bits` registers devices 0–1 as 2 bit, 2–3 as 3 bit, 4–5 as 4 bit,
and 6–7 as 8 bit. Offline processing groups clusters by precision and loads one
matching GPTQ base at a time. For each cluster, LoRA training is followed by mask
training on that same base, using the matching row reliability. The quantized
base identity must match the requested model. The server's online base remains
FP32.

Offline and online share `artifact_directories` in `src/utils.py`. Artifacts live
under `<artifact_namespace>/<artifact_variant>/<split>/<dataset>/<type>/<model>/`
with `<bits>bit/lora/device=<id>_clu=<id>/` and
`<bits>bit/mask_me=<epochs>lambda_l1=<value>lambda_reliability=<value>/doc_id=<id>.pt`.
Main-result artifacts use the configured short dated variant. The obsolete
`preliminary_test/skip-empty-aug-v1` artifacts were removed.
Changing the reliability coefficient changes the mask directory while retaining
LoRA reuse. Online resolves each document through its owning device to select the
correct precision directory, including when ranking masks from multiple devices.
Existing unqualified directories are not silently reused.

GPTQ PEFT adapter layers are recognized during mask wrapping; mask parameterization,
B-row scaling, and serialized mask format are unchanged. Quantized model loading
accepts the supplied root config directly and never substitutes `selected_bits`
for an explicitly passed device precision. CPU integration tests cover dispatch,
paths, config handling, and GPTQ adapter wrapping. Actual quantized GPU training
and full offline experiments still require their own launch/preflight.

### Online reliability weights and masked correction

`online.correction_checkpoint` and `online.reliability_file` select frozen inputs
loaded once at server startup. Selected document reliability is the mean R over
all retained rows across all target layers, weighted by row count. Weights are
normalized relevance times reliability; zero products fall back to normalized
relevance, and all-zero relevance falls back to uniform weights. Selection itself
is unchanged. Empty selected sets use the FP32 base directly.

For each layer, H = sum(w_i U_bi), followed by
B_hat_i = M_i * [B_i + H (V_bi.T (M_i * B_i))]. The temporary B factor is multiplied
by d/active_rows (zero for an empty mask), then PEFT cat applies the same w_i and
existing LoRA scaling exactly once. The existing unmasked correction training
operator is unchanged. Low-rank matrix products avoid dense d-by-d corrections.

Repeated cluster paths load their original adapter once and copy factors into
independent per-document adapters before any mask/correction is applied. Each
query unloads temporary adapters after generation, including generation errors.
Online results include `aggregation.json` with document IDs, source precisions,
reliability scores, and final weights; provenance records U/V and reliability paths.

CPU tests compare against dense formulas and check PEFT scaling, zero-U reduction,
closed source/output rows, shared clusters, empty sets and query isolation. The
GPU preflight uses real public LoRAs/U/V/reliability with synthetic binary masks;
it is an integration check, not an evaluation of trained document masks or F1.
No full online evaluation was started during implementation.
