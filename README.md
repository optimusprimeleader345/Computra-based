# Mini V-JEPA From Scratch (`Computra-based`)

**Repository:** [https://github.com/optimusprimeleader345/Computra-based](https://github.com/optimusprimeleader345/Computra-based)  
**Project Year:** 2026

An approachable, from-scratch PyTorch implementation of the core ideas behind Meta's **Video Joint Embedding Predictive Architecture (V-JEPA)**: learn a video representation by predicting **latent target features** for masked spatiotemporal regions, rather than reconstructing RGB pixels.

Mini-V-JEPA is deliberately compact enough to study end-to-end, while retaining the engineering habits that make research code useful: configuration-driven experiments, modular masking strategies, EMA target updates, smoke tests, visual diagnostics, and representation-focused evaluation hooks.

> **Scope.** This is an educational implementation inspired by V-JEPA (2026), built to inspect and understand every component rather than reproduce large-scale production training runs.

## Highlights

- **Conv3D Tubelet Embedding** (`VideoPatchEmbed`)
- **Video Vision Transformer** (`VideoViT`) with learned spatiotemporal positional embeddings
- **Latent Predictor** (`Predictor`) conditioned on visible context + target positional embeddings
- **EMA Target Encoder** with optional cosine momentum schedule and RMS parameter-lag tracking
- **Spatiotemporal Masking Suite**: `RandomTubeMask`, `MultiBlockMask`, `VJEPATubeMask`, `CenterVisibleVJEPATubeMask`, `ShortTemporalBlockMask`, `MotionAwareMask`, and `MixedAblationMask`
- **Representation Evaluation**: Frozen linear probing, k-NN classification, retrieval (`Recall@1` / `Recall@5`), effective-rank analysis, context-dependency checks, and wrong-target margin diagnostics

---

## Architecture & Diagrams

### 1. V-JEPA System & Training Loop Architecture

At each training step, `Trainer` samples a spatiotemporal mask, encodes only visible context tokens with the online `context_encoder`, predicts the masked latent features via `Predictor`, and regresses against normalized features produced by the gradient-free EMA `target_encoder`.

```mermaid
flowchart TB
    Video["Input Video Clip [B, C, T, H, W]"]
    Masker["Mask Generator (Tube / Multi-Block / Motion-Aware)"]

    subgraph OnlinePath["Online Branch (Trained via Backprop)"]
        CtxEnc["context_encoder: VideoViT (Visible Tokens Only)"]
        TargetPos["Target Positional Embeddings (pos_embed at target_mask)"]
        Pred["Predictor Transformer (context + mask_token + target_pos)"]
    end

    subgraph TargetPath["Target Branch (No Gradient / Eval Mode)"]
        TgtEnc["target_encoder: VideoViT (Full Clip)"]
        SelectTgt["Select Masked Targets [B, N_tgt, D]"]
    end

    Loss["jepa_loss: MSE(normalize(predicted), normalize(target.detach()))"]
    Opt["AdamW Step (Optional Warmup + Cosine LR)"]
    EMA["update_ema: target = m * target + (1 - m) * context"]
    Diag["Metrics: Loss, Target/Pred Std, Correct Cosine, EMA RMS Lag"]

    Video --> Masker
    Video --> CtxEnc
    Video --> TgtEnc

    Masker -- "visible = ~target_mask" --> CtxEnc
    Masker -- "target_mask" --> TargetPos
    Masker -- "target_mask" --> SelectTgt

    CtxEnc -- "[B, N_ctx, D]" --> Pred
    TargetPos -- "[B, N_tgt, D]" --> Pred
    TgtEnc -- "[B, N, D]" --> SelectTgt

    Pred -- "predicted [B, N_tgt, D]" --> Loss
    SelectTgt -- "target [B, N_tgt, D]" --> Loss

    Loss --> Opt
    Opt -- "Updated Online Weights" --> EMA
    EMA -- "Momentum m (Constant or Cosine)" --> TgtEnc
    EMA --> Diag
    Loss --> Diag
```

### 2. Tensor Shape & Data Flow (112×112 Reference Grid)

With `configs/encoder_112.yaml` (`num_frames=16`, `image_size=112`, `tubelet_size=2`, `patch_size=16`), each clip forms an `8 × 7 × 7 = 392` spatiotemporal tubelet grid:

```mermaid
flowchart LR
    In["Video [B, 3, 16, 112, 112]"] --> Patch["VideoPatchEmbed Conv3d (2x16x16)"]
    Patch --> Grid["Tubelet Grid [B, D, 8, 7, 7]"]
    Grid --> Seq["Flatten + PosEmbed [B, 392, D]"]

    Seq --> Vis["Visible Subset [B, N_ctx, D]"]
    Vis --> Enc["VideoViT Transformer (N_ctx tokens)"]
    Enc --> PredCat["Concat [context, mask_token + target_pos]"]
    PredCat --> PredNet["Predictor Transformer -> Slice Last N_tgt"]
    PredNet --> OutPred["Predicted Latents [B, N_tgt, D]"]

    Seq --> FullTgt["Target VideoViT (All 392 tokens, eval)"]
    FullTgt --> MaskTgt["Target Subset [B, N_tgt, D]"]

    OutPred --> MSE["Unit-Normalized Latent MSE"]
    MaskTgt --> MSE
```

And during downstream evaluation (`linear_probe.py`, `knn.py`, `retrieval.py`), the frozen `context_encoder` processes the full unmasked clip (`visible_mask=None`), mean-pools over the token dimension, and L2-normalizes to produce a `[B, D]` clip embedding.

### 3. Module & Pipeline Architecture

```mermaid
flowchart LR
    Configs["configs/*.yaml (Experiments & Ablations)"] --> Scripts["scripts/ (pretrain, evaluate, linear_probe, audit_masks)"]

    subgraph Core["src/vjepa/"]
        Data["data/ (MovingShapes, MovingMNIST, SSv2, collator)"]
        Masking["masking/ (random_tube, multiblock, ablation)"]
        Models["models/ (VideoPatchEmbed, VideoViT, Predictor, VJEPA)"]
        Losses["losses/ (jepa_loss)"]
        Training["training/ (Trainer, update_ema, schedules)"]
        Eval["evaluation/ (linear_probe, knn, retrieval)"]
        Vis["visualisation/ (training contrast maps, masks, embeddings)"]
    end

    Scripts --> Data
    Scripts --> Masking
    Scripts --> Models
    Scripts --> Training
    Scripts --> Eval
    Scripts --> Vis
    Training --> Losses
    Models --> Masking
```

### Core Components Reference

| Component | File | Role |
| --- | --- | --- |
| `VideoPatchEmbed` | [`src/vjepa/models/patch_embed.py`](src/vjepa/models/patch_embed.py) | Non-overlapping `Conv3d` (`tubelet_size × patch_size × patch_size`) projection from `[B, C, T, H, W]` to `[B, N, D]`. |
| `VideoViT` | [`src/vjepa/models/video_vit.py`](src/vjepa/models/video_vit.py) | Learned `pos_embed`, pre-norm GELU `TransformerEncoder`, optional `visible_mask` filtering, final `LayerNorm`. |
| `Predictor` | [`src/vjepa/models/predictor.py`](src/vjepa/models/predictor.py) | Combines `context` tokens with learnable `mask_token + target_pos` queries and predicts `[B, N_tgt, D]`. |
| `VJEPA` | [`src/vjepa/models/vjepa.py`](src/vjepa/models/vjepa.py) | Wraps online `context_encoder`, frozen `eval()` EMA `target_encoder`, and `predictor`. |
| `jepa_loss` | [`src/vjepa/losses/jepa_loss.py`](src/vjepa/losses/jepa_loss.py) | Unit-normalized MSE in latent space (`F.mse_loss(F.normalize(pred), F.normalize(target.detach()))`). |
| `Trainer` | [`src/vjepa/training/trainer.py`](src/vjepa/training/trainer.py) | Executes forward/backward over single or multi-group masks, LR/EMA schedules, and health metric logging. |
| `ema` & `schedules` | [`src/vjepa/training/ema.py`](src/vjepa/training/ema.py), [`src/vjepa/training/schedules.py`](src/vjepa/training/schedules.py) | `update_ema`, `parameter_rms_distance` lag metric, `cosine_momentum`, and `warmup_cosine_learning_rate`. |

### Model Profiles

| Profile / Config | Input `[T, H, W]` | Token Grid | `embed_dim` | Depth | Heads | Predictor Depth |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `configs/debug.yaml` | `8 × 64 × 64` | `4 × 4 × 4` (64) | 128 | 3 | 4 | 2 |
| Compact SSv2 (`pretrain_something_v2_*.yaml`) | `16 × 112 × 112` | `8 × 7 × 7` (392) | 128 | 3 | 4 | 2 |
| Capacity Scale (`pretrain_something_v2_center_visible_192d4.yaml`) | `16 × 112 × 112` | `8 × 7 × 7` (392) | 192 | 4 | 6 | 2 |
| Reference Encoder (`configs/encoder_112.yaml`) | `16 × 112 × 112` | `8 × 7 × 7` (392) | 384 | 6 | 6 | — |

---

## Why this repository

- A readable path from video clips to patch tokens, masks, latent prediction, and loss.
- Multiple masking styles: random tubes, 3D multi-block masks, V-JEPA two-group tubes, center-visible tubes, short temporal blocks, and raw motion-aware masks.
- Online-context and EMA-target encoders, with a predictor trained in feature space.
- Small scripts that make it easy to overfit one batch before launching a run.

## Quick start

```bash
git clone https://github.com/optimusprimeleader345/Computra-based.git
cd Computra-based
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
python scripts/overfit_batch.py --config configs/debug.yaml
```

The debug configuration uses synthetic clips, so no dataset download is required. For a real dataset, point `data.root` at your dataset directory (e.g., Something-Something V2 or Moving MNIST), or extend `src/vjepa/data/video_dataset.py` for your preferred manifest format.

## Project map

```text
configs/               YAML experiment & ablation configurations
docs/                  Experiment log and V-JEPA notes
notebooks/             Interactive pipeline inspection notebook
scripts/               Pretraining, evaluation, linear probe, masking audit, plotting
src/vjepa/
  data/                Datasets (MovingShapes, MovingMNIST, SSv2), transforms, collator
  masking/             RandomTube, MultiBlock, VJEPATube, CenterVisible, MotionAware, MixedAblation
  models/              VideoPatchEmbed, VideoViT, Predictor, VJEPA wrapper
  losses/              Normalized latent-space MSE (jepa_loss)
  training/            Trainer, EMA updates & RMS lag, LR & momentum schedules
  evaluation/          Frozen linear-probe, k-NN, and retrieval utilities
  visualisation/       Input/mask grids, prediction-contrast maps, training helpers
tests/                 Unit tests for EMA, masking policies, and tensor shapes
```

## Training flow

1. Sample a video clip `[B, 3, T, H, W]` and split it into spatiotemporal tubelets via `VideoPatchEmbed`.
2. Sample one or more disjoint `target_mask` / `visible` splits; encode only visible context tokens with the online `context_encoder`.
3. Encode the full clip with the `target_encoder` (`eval()`, `no_grad`) and slice out target-location features.
4. Predict target-token embeddings from context embeddings and target positional embeddings (`mask_token + target_pos`).
5. Minimize normalized latent-space MSE (`jepa_loss`), step AdamW, and update `target_encoder` weights via EMA (`update_ema`).

## Milestone 2: Video ViT encoder

`VideoViT` implements the encoder backbone: Conv3d tubelet embeddings, a learned positional embedding for every spatiotemporal patch, Transformer encoder blocks (`norm_first=True`, GELU), and final LayerNorm. The reference configuration in `configs/encoder_112.yaml` maps a `[B, 3, 16, 112, 112]` clip to `[B, 392, 384]` video representations (`8 × 7 × 7` tokens).

## Milestone 3: multi-block masking

`MultiBlockMask` draws a small number of large target cuboids across time and space, then returns three aligned views of the same decision (`MaskIndices`): `target_indices`, `context_indices`, and `target_mask`. With the reference token grid (`8 × 7 × 7 = 392`) and an 80% mask ratio, it produces 314 target tokens and 78 context tokens per video. The model must predict the masked latent features from those sparse visible regions, rather than copy local pixels.

For the Something-Something V2 runs, `VJEPATubeMask` uses eight small 15%-area spatial blocks and two large 50%-area spatial blocks, with each mask repeated across the full temporal tubelet axis. The 50% large-block scale is intentionally softened from the original V-JEPA v1 70% setting because this educational run uses a much smaller 7×7 spatial token grid. The two groups are trained as separate feature-prediction objectives. Run `python3 scripts/audit_masks.py` to render a visual audit before a long training run.

## Good first experiments

1. Run `python3 scripts/inspect_synthetic.py` and inspect the generated moving-shapes clips.
2. Run `scripts/overfit_batch.py` and make the loss fall.
3. Change the mask ratio in `configs/debug.yaml`.
4. Compare `random_tube` and `multiblock` masking.
5. Replace synthetic data with a small Something-Something V2 subset.
6. Freeze the encoder and evaluate with a linear probe.

## Stage A: synthetic moving shapes

The default debug dataset (`MovingShapesDataset`) is intentionally a small physics world: a square and a circle move over a black background, bounce off walls, occasionally reverse direction, exchange velocities after collisions, and can disappear behind a central occluder. It creates unlimited deterministic clips with per-frame positions, visibility flags, and ground-truth velocity vectors.

The first pretraining configuration contains 10 balanced initial-motion classes with 750 clips per class (7,500 clips total), at 112×112 resolution and 16 frames per clip. Labels are intentionally ignored during self-supervised pretraining and reserved for later evaluation.

Run the inspector to save a contact sheet to `outputs/stage_a_shapes.png`:

```bash
python3 scripts/inspect_synthetic.py
```

Example diagnostic task: train a small probe on frozen clip features to predict each object's next velocity; compare the error for visible objects and objects emerging from the occluder.

### Inspecting a pretraining run

JEPA predicts latent features, not reconstructed RGB pixels. Each run therefore saves an honest visual storyboard: `input_original_and_masked.png` shows the original clip above the sparse context encoder input. At checkpoints, `prediction_contrast_step_*.png` maps **correct-target cosine minus wrong-target cosine** for every predicted tubelet (red is better-than-wrong; grey is visible context). `prediction_contrast_change_from_0100_*.png` shows the improvement relative to step 100. Run held-out feature prediction evaluation after pretraining:

```bash
python3 scripts/evaluate.py --checkpoint outputs/pretrain_synthetic/checkpoint_last.pt
```

### Moving MNIST pretraining

The standard Moving MNIST file uses 20 grayscale frames per clip. Mini-V-JEPA takes a deterministic 16-frame view and repeats grayscale data into RGB channels, allowing the same video encoder to be used unchanged.

```bash
python3 scripts/pretrain.py --config configs/pretrain_moving_mnist.yaml
```

### Context-dependency evaluation

This evaluation predicts one fixed late, central 3D target block while changing only what the context encoder may see: full spatiotemporal context, same-window spatial context, earlier-frame-only context, or no context. It exposes whether a low JEPA loss relies on motion history, local appearance, or both.

```bash
python3 scripts/evaluate_context.py --checkpoint outputs/pretrain_something_v2_1k_tube/checkpoint_last.pt --samples 100
```

Compare the more discriminating held-out metric—correct-target cosine minus wrong-target cosine—across any matched checkpoints:

```bash
python3 scripts/compare_wrong_target_margin.py \
  --checkpoint outputs/pretrain_something_v2_1k_tube/checkpoint_step_001100.pt \
  --checkpoint outputs/pretrain_something_v2_1k_ema_cosine_2k/checkpoint_step_001100.pt \
  --samples 100 --output outputs/wrong_target_margin_comparison.json
```

For a checkpoint curve that combines held-out margin, frozen linear probing, k-NN classification, and class-based retrieval Recall@1/5 on one fixed split, use `scripts/evaluate_checkpoint_curve.py`. See [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) for the exact 10k-video command and interpretation.

### Linear-probe checkpoint curve

Freeze the encoder, train only one linear classification layer, and use the same 10-class train/validation split at every checkpoint:

```bash
python3 scripts/linear_probe.py --checkpoint outputs/pretrain_something_v2_1k_tube/checkpoint_last.pt
# Later, compare every saved training checkpoint:
python3 scripts/linear_probe.py --checkpoint-dir outputs/pretrain_something_v2_1k_tube
```

### Training-history plot

Each new training report records JEPA loss, EMA momentum, learning rate, actual target-mask ratio, batch correct-target cosine, and the residual online-to-EMA encoder RMS parameter distance (`parameter_rms_distance`). Plot them against global step:

```bash
python3 scripts/plot_training_history.py --metrics outputs/pretrain_something_v2_1k_tube/metrics.jsonl
```

### EMA-schedule experiment

The controlled 2,000-step schedule experiment keeps the data, model, and masks fixed while cosine-ramping target momentum from `0.996` to `0.9999`. It also uses a 100-step learning-rate warm-up from `3e-5` to `3e-4`, followed by cosine decay back to `3e-5`:

```bash
python3 scripts/pretrain.py --config configs/pretrain_something_v2_1k_ema_schedule.yaml
```

### CUDA 10k-video scale-up

`configs/pretrain_something_v2_10k_cuda.yaml` uses ten high-volume Something-Something V2 action classes with 1,000 clips each (10,000 balanced videos total), CUDA-only, for 10,000 updates at batch size 4:

```bash
python3 scripts/pretrain.py --config configs/pretrain_something_v2_10k_cuda.yaml
```

For an NVIDIA L4 with ample memory headroom, use the batch-16 throughput profile (2,500 updates, ~4 passes over the 10k clips):

```bash
python3 scripts/pretrain.py --config configs/pretrain_something_v2_10k_cuda_b16.yaml
```

### Full Something-Something V2, 100k-update experiment

The full-data experiment uses all 174 available SSv2 training classes and videos with batch 16 and 8 decoder workers for 100,000 updates (~1.6M clip exposures):

```bash
python3 scripts/pretrain.py --config configs/pretrain_something_v2_full_cuda_b16_100k.yaml

python3 scripts/evaluate_checkpoint_curve.py \
  --evaluation-config configs/pretrain_something_v2_10k_cuda.yaml \
  --checkpoint outputs/pretrain_something_v2_full_cuda_b16_100k/checkpoint_step_002500.pt \
  --checkpoint outputs/pretrain_something_v2_full_cuda_b16_100k/checkpoint_step_010000.pt \
  --checkpoint outputs/pretrain_something_v2_full_cuda_b16_100k/checkpoint_step_025000.pt \
  --checkpoint outputs/pretrain_something_v2_full_cuda_b16_100k/checkpoint_step_050000.pt \
  --checkpoint outputs/pretrain_something_v2_full_cuda_b16_100k/checkpoint_step_075000.pt \
  --checkpoint outputs/pretrain_something_v2_full_cuda_b16_100k/checkpoint_step_100000.pt \
  --output outputs/pretrain_something_v2_full_cuda_b16_100k/checkpoint_evaluation_curve.json
```

`configs/pretrain_something_v2_full_cuda_b32_50k.yaml` provides a batch-32 throughput profile with the same 1.6M total clip exposures over 50,000 updates.

### Controlled masking ablation

Three 50k-update runs start from the same seed and keep architecture, optimizer, LR/EMA schedules, batch size, full SSv2 data, and held-out probe split fixed:

| Run | Config | Policy |
| --- | --- | --- |
| A | `pretrain_something_v2_mask_ablation_a.yaml` | Current two-group full-temporal V-JEPA tubes (`vjepa_tube`) |
| B | `pretrain_something_v2_mask_ablation_b.yaml` | Current tubes with at least 30% of the central 3×3 region visible in 75% of clips (`center_visible_vjepa_tube`) |
| C | `pretrain_something_v2_mask_ablation_c.yaml` | 50% standard 3D blocks, 30% short temporal blocks, 20% raw-motion-aware blocks (`mixed_ablation`), matched to ~66% mean target ratio |

```bash
python3 scripts/pretrain.py --config configs/pretrain_something_v2_mask_ablation_a.yaml
python3 scripts/pretrain.py --config configs/pretrain_something_v2_mask_ablation_b.yaml
python3 scripts/pretrain.py --config configs/pretrain_something_v2_mask_ablation_c.yaml

python3 scripts/evaluate_checkpoint_curve.py \
  --evaluation-config configs/pretrain_something_v2_10k_cuda.yaml \
  --num-workers 8 \
  --checkpoint outputs/mask_ablation_c_mixed/checkpoint_step_010000.pt \
  --checkpoint outputs/mask_ablation_c_mixed/checkpoint_step_025000.pt \
  --checkpoint outputs/mask_ablation_c_mixed/checkpoint_step_050000.pt \
  --output outputs/mask_ablation_c_mixed/checkpoint_evaluation_curve.json
```

See [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) for ablation metrics and the `192d / 4-layer` follow-up (`configs/pretrain_something_v2_center_visible_192d4.yaml`).

## License

MIT (2026) — add a `LICENSE` file before publishing if you choose a different license.
