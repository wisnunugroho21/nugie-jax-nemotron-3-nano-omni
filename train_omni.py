"""
Staged SFT + RL Utilities for Nemotron 3 Nano Omni.

Implements the SFT curriculum and RL loss helpers from:
  "Nemotron 3 Nano Omni: Efficient and Open Multimodal Intelligence"
  arXiv:2604.24954

== Supervised Fine-Tuning (SFT) — Seven Stages ==

The model is trained in a carefully designed curriculum. Each stage
progressively introduces modalities and increases context length, avoiding
catastrophic forgetting of the base LLM's text capabilities.

  Stage │ Trainable components              │ Context │  Peak LR
  ──────┼───────────────────────────────────┼─────────┼──────────
    0   │ Vision projector only             │  16 K   │ 1e-3
    1   │ LLM + Vision encoder + projector  │  16 K   │ 5e-5
    2   │ Audio projector only              │  16 K   │ 1e-3
    3   │ Audio encoder + projector         │  16 K   │ 2.5e-5
    4   │ All modules                       │  16 K   │ 1e-5
    5   │ All modules                       │  48 K   │ 1e-6
    6   │ All except audio encoder/proj     │  256 K  │ 1e-6

All stages: AdamW (β1=0.9, β2=0.999), cosine LR decay, linear warmup.
Source: Table 6 of arXiv:2604.24954.

== Reinforcement Learning (RL) — Five Stages ==

After SFT, the model is further refined with a staged RL curriculum:
  1. MPO       — Mixed Preference Optimization: DPO + BCO on vision data
  2. Text-RL-1 — GSPO on text reasoning tasks (embeddings frozen)
  3. Image-RL  — Outcome-based GSPO on visual reasoning tasks
  4. Omni-RL   — GSPO on all modalities (~120K prompts, 113 sub-datasets)
  5. Text-RL-2 — Second round of text RL (same as Text-RL-1)

This file includes a runnable SFT pipeline and a documented RL pipeline stub
with objective implementations (DPO/BCO/GSPO).

== Parameter Freezing ==

Frozen parameters are stored as `FrozenParam` instead of `nnx.Param`.
Since `nnx.Optimizer` and `nnx.value_and_grad` only process `nnx.Param`
variables by default, frozen modules are completely excluded from gradient
computation and optimizer updates — no extra logic needed at step time.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Iterator, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from nemotron_omni import NemotronOmniConfig, NemotronOmniModel


# =============================================================================
# Frozen Parameter Type
# =============================================================================


class FrozenParam(nnx.Variable):
    """
    A module parameter that is frozen for the current training stage.

    WHY THIS WORKS — the NNX variable type system:

    In Flax NNX, every learnable weight is stored as an `nnx.Param` variable.
    Key operations (`nnx.value_and_grad` and `nnx.Optimizer`) only interact
    with variables of type `nnx.Param` (the default `wrt=nnx.Param`).

    `FrozenParam` is NOT a subclass of `nnx.Param` — it is a separate type.
    This means:
      - `nnx.state(model, nnx.Param)` does NOT collect FrozenParam variables.
      - `nnx.value_and_grad(fn)(model)` does NOT differentiate through them.
      - `nnx.Optimizer` does NOT create optimizer states for them.

    Gradients still FLOW THROUGH frozen modules during the backward pass
    (e.g., the vision projector gradient flows through the frozen LLM).
    The frozen module's parameters just don't get updated — this is exactly
    the behaviour we want.

    Usage:
        _freeze_vars(model.llm)      # convert Param → FrozenParam
        _unfreeze_vars(model.llm)    # convert FrozenParam → Param
    """


# =============================================================================
# Stage Configuration
# =============================================================================


@dataclass
class StageConfig:
    """
    Hyperparameters for one SFT training stage (Table 6 of arXiv:2604.24954).

    The `train_*` booleans specify which modules receive gradient updates.
    Modules not listed as trainable are frozen via FrozenParam.
    """

    name: str                       # Human-readable stage name
    peak_lr: float                  # Peak learning rate after warmup
    min_lr: float                   # Minimum LR at end of cosine decay
    warmup_fraction: float          # Warmup as fraction of total steps
    weight_decay: float             # AdamW weight decay coefficient
    max_context_len: int            # Maximum sequence length for this stage

    # Which modules are TRAINABLE in this stage (others are frozen)
    train_llm: bool = False
    train_vision_encoder: bool = False
    train_vision_projector: bool = False
    train_audio_encoder: bool = False
    train_audio_projector: bool = False


# All seven SFT stages, in order, with hyperparameters from Table 6.
STAGE_CONFIGS: list[StageConfig] = [
    # ── Stage 0: Vision projector warmup ──────────────────────────────────────
    # The vision encoder and LLM are pre-trained and frozen. Only the 2-layer
    # MLP projector that bridges encoder → LLM is trained. High LR (1e-3) is
    # fine here because the projector starts from scratch and other modules act
    # as a stable anchor. Long 10% warmup avoids early divergence.
    StageConfig(
        name="stage0_vision_proj_warmup",
        peak_lr=1e-3,
        min_lr=1e-5,
        warmup_fraction=0.10,
        weight_decay=0.01,
        max_context_len=16_384,
        train_llm=False,
        train_vision_encoder=False,
        train_vision_projector=True,   # Only this module is trainable
        train_audio_encoder=False,
        train_audio_projector=False,
    ),
    # ── Stage 1: Vision SFT (16k context) ─────────────────────────────────────
    # Now the LLM backbone and vision encoder are thawed to jointly learn
    # vision-language alignment. Lower LR (5e-5) prevents forgetting text.
    # Audio components remain frozen — audio is not introduced until Stage 2-3.
    StageConfig(
        name="stage1_vision_sft_16k",
        peak_lr=5e-5,
        min_lr=0.0,
        warmup_fraction=0.01,
        weight_decay=0.05,
        max_context_len=16_384,
        train_llm=True,
        train_vision_encoder=True,
        train_vision_projector=True,
        train_audio_encoder=False,
        train_audio_projector=False,
    ),
    # ── Stage 2: Audio projector warmup ───────────────────────────────────────
    # Mirror of Stage 0 but for the audio side. Only the audio projector MLP
    # is trained. Everything else (including the LLM) is frozen to preserve the
    # vision-language alignment already learned in Stage 1.
    StageConfig(
        name="stage2_audio_proj_warmup",
        peak_lr=1e-3,
        min_lr=1e-5,
        warmup_fraction=0.10,
        weight_decay=0.01,
        max_context_len=16_384,
        train_llm=False,
        train_vision_encoder=False,
        train_vision_projector=False,
        train_audio_encoder=False,
        train_audio_projector=True,    # Only this module is trainable
    ),
    # ── Stage 3: Audio encoder + projector fine-tuning ────────────────────────
    # Thaw the audio encoder alongside its projector. The LLM and vision
    # components are still frozen. Lower LR (2.5e-5) for encoder fine-tuning.
    StageConfig(
        name="stage3_audio_sft_16k",
        peak_lr=2.5e-5,
        min_lr=0.0,
        warmup_fraction=0.01,
        weight_decay=0.05,
        max_context_len=16_384,
        train_llm=False,
        train_vision_encoder=False,
        train_vision_projector=False,
        train_audio_encoder=True,
        train_audio_projector=True,
    ),
    # ── Stage 4: Omni SFT (16k context) ───────────────────────────────────────
    # All modules are now trained together with multimodal interleaved data.
    # Very low LR (1e-5) keeps the model stable during joint training.
    # Short 16k context for efficiency on multi-modal data.
    StageConfig(
        name="stage4_omni_sft_16k",
        peak_lr=1e-5,
        min_lr=1e-7,
        warmup_fraction=0.01,
        weight_decay=0.05,
        max_context_len=16_384,
        train_llm=True,
        train_vision_encoder=True,
        train_vision_projector=True,
        train_audio_encoder=True,
        train_audio_projector=True,
    ),
    # ── Stage 5: Omni SFT (48k context) ───────────────────────────────────────
    # Context window is extended to 48k to handle longer conversations and
    # documents. Very low LR (1e-6) to avoid forgetting short-context skills.
    StageConfig(
        name="stage5_omni_sft_48k",
        peak_lr=1e-6,
        min_lr=0.0,
        warmup_fraction=0.01,
        weight_decay=0.05,
        max_context_len=49_152,        # 48k tokens
        train_llm=True,
        train_vision_encoder=True,
        train_vision_projector=True,
        train_audio_encoder=True,
        train_audio_projector=True,
    ),
    # ── Stage 6: Omni SFT (256k context) ──────────────────────────────────────
    # Ultra-long context. Audio components are re-frozen because very long audio
    # transcripts are rare and fine-tuning the audio encoder at 256k context
    # would be very expensive with limited benefit. Vision + LLM are kept
    # trainable for long document understanding.
    StageConfig(
        name="stage6_omni_sft_256k",
        peak_lr=1e-6,
        min_lr=0.0,
        warmup_fraction=0.01,
        weight_decay=0.05,
        max_context_len=262_144,       # 256k tokens
        train_llm=True,
        train_vision_encoder=True,
        train_vision_projector=True,
        train_audio_encoder=False,     # Re-frozen: too expensive at 256k context
        train_audio_projector=False,   # Re-frozen along with the audio encoder
    ),
]


# =============================================================================
# Freeze / Unfreeze Parameters
# =============================================================================


def _freeze_vars(module: nnx.Module, _visited: set[int] | None = None) -> None:
    """
    Recursively convert all `nnx.Param` variables in `module` to `FrozenParam`.

    After this call, `nnx.value_and_grad` and `nnx.Optimizer` will skip the
    affected parameters — they are "frozen" for the current training stage.

    The function handles three kinds of children:
      - Direct variable attributes (nnx.Param → FrozenParam in-place)
      - Submodule attributes (nnx.Module → recurse)
      - nnx.List containing modules (iterate and recurse each element)

    A visited-set prevents infinite loops in case of circular references.
    """
    if _visited is None:
        _visited = set()

    obj_id = id(module)
    if obj_id in _visited:
        return
    _visited.add(obj_id)

    for name, value in list(vars(module).items()):
        # Skip private / internal NNX attributes (e.g. _object__state).
        if name.startswith("_"):
            continue

        if isinstance(value, FrozenParam):
            # Already frozen — nothing to do.
            pass
        elif isinstance(value, nnx.Param):
            # Replace nnx.Param with FrozenParam, keeping the tensor value.
            # We use object.__setattr__ to bypass NNX's setattr logic and
            # directly update __dict__, which is what NNX graph traversal reads.
            object.__setattr__(module, name, FrozenParam(value.get_value()))
        elif isinstance(value, nnx.List):
            # nnx.List is also a Module, but we iterate its items explicitly.
            for item in value:
                if isinstance(item, nnx.Module):
                    _freeze_vars(item, _visited)
        elif isinstance(value, nnx.Module):
            # Recurse into any other submodule.
            _freeze_vars(value, _visited)
        elif isinstance(value, list):
            # Plain Python list may contain modules (uncommon but possible).
            for item in value:
                if isinstance(item, nnx.Module):
                    _freeze_vars(item, _visited)


def _unfreeze_vars(module: nnx.Module, _visited: set[int] | None = None) -> None:
    """
    Recursively convert `FrozenParam` back to `nnx.Param` in `module`.

    Call this before starting a stage where this module should be trainable.
    """
    if _visited is None:
        _visited = set()

    obj_id = id(module)
    if obj_id in _visited:
        return
    _visited.add(obj_id)

    for name, value in list(vars(module).items()):
        if name.startswith("_"):
            continue

        if isinstance(value, FrozenParam):
            # Restore from FrozenParam to the default nnx.Param type.
            object.__setattr__(module, name, nnx.Param(value.get_value()))
        elif isinstance(value, nnx.List):
            for item in value:
                if isinstance(item, nnx.Module):
                    _unfreeze_vars(item, _visited)
        elif isinstance(value, nnx.Module):
            _unfreeze_vars(value, _visited)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, nnx.Module):
                    _unfreeze_vars(item, _visited)


def configure_stage_modules(model: NemotronOmniModel, stage: StageConfig) -> None:
    """
    Apply the freeze / unfreeze pattern for a given training stage.

    Each sub-model is either fully unfrozen (trainable) or fully frozen,
    depending on the `train_*` booleans in the stage config.

    This must be called at the start of each stage, BEFORE creating the
    optimizer — because the optimizer only creates states for nnx.Param
    variables present at construction time.
    """
    # Helper: freeze or unfreeze a module based on a boolean flag.
    def _apply(module: nnx.Module, trainable: bool) -> None:
        if trainable:
            _unfreeze_vars(module)
        else:
            _freeze_vars(module)

    _apply(model.llm,              stage.train_llm)
    _apply(model.vision_encoder,   stage.train_vision_encoder)
    _apply(model.vision_projector, stage.train_vision_projector)
    _apply(model.audio_encoder,    stage.train_audio_encoder)
    _apply(model.audio_projector,  stage.train_audio_projector)

    trainable = [
        name for name, flag in [
            ("llm",              stage.train_llm),
            ("vision_encoder",   stage.train_vision_encoder),
            ("vision_projector", stage.train_vision_projector),
            ("audio_encoder",    stage.train_audio_encoder),
            ("audio_projector",  stage.train_audio_projector),
        ] if flag
    ]
    print(f"  [stage {stage.name}] trainable modules: {trainable or '(none)'}")


# =============================================================================
# Learning Rate Schedule
# =============================================================================


def _make_cosine_schedule(
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> optax.Schedule:
    """
    Two-phase LR schedule: linear warmup → cosine decay to min_lr.

    Unlike app.py's create_lr_schedule (which decays to 0), this version
    respects a non-zero `min_lr` floor, matching Table 6 of the paper.

    Phase 1 (0 → warmup_steps):           linear ramp 0 → peak_lr
    Phase 2 (warmup_steps → total_steps): cosine decay peak_lr → min_lr

    The `alpha` parameter of cosine_decay_schedule is the fraction of the
    initial value to keep at the end: peak_lr * alpha = min_lr.
    """
    warmup = optax.linear_schedule(
        init_value=0.0,
        end_value=peak_lr,
        transition_steps=warmup_steps,
    )
    # alpha = min_lr / peak_lr so cosine decays to exactly min_lr.
    alpha = (min_lr / peak_lr) if peak_lr > 0 else 0.0
    decay_steps = max(total_steps - warmup_steps, 1)
    decay = optax.cosine_decay_schedule(
        init_value=peak_lr,
        decay_steps=decay_steps,
        alpha=alpha,
    )
    return optax.join_schedules(
        schedules=[warmup, decay],
        boundaries=[warmup_steps],
    )


# =============================================================================
# Loss Functions
# =============================================================================


def cross_entropy_loss(
    logits: jax.Array,
    labels: jax.Array,
    loss_mask: jax.Array | None = None,
) -> jax.Array:
    """
    Standard language-model cross-entropy with optional per-token loss mask.

    Args:
        logits:    (B, L, vocab_size) — model output logits
        labels:    (B, L) int32       — ground-truth token IDs
        loss_mask: (B, L) float32     — 1.0 for supervised positions, 0.0 to skip
    """
    one_hot = jax.nn.one_hot(labels, logits.shape[-1])
    per_token_loss = optax.softmax_cross_entropy(logits, one_hot)   # (B, L)

    if loss_mask is None:
        return per_token_loss.mean()

    mask = loss_mask.astype(per_token_loss.dtype)
    masked_sum = jnp.sum(per_token_loss * mask)
    denom = jnp.sum(mask)
    # Guard against all-zero masks (e.g., a user-only batch): zero loss means
    # "skip this batch" instead of accidentally supervising masked positions.
    return jnp.where(denom > 0, masked_sum / denom, jnp.zeros((), per_token_loss.dtype))


def multimodal_lm_loss(
    logits_all: jax.Array,
    input_ids: jax.Array,
    n_vision_tokens: int,
    n_audio_tokens: int,
    text_loss_mask: jax.Array | None = None,
) -> jax.Array:
    """
    Language-model loss computed ONLY on the text portion of the sequence.

    The model's full output covers every fused position:
      logits_all: (B, N_vis + N_aud + L, vocab)

    We only supervise TEXT positions because:
      - We have no ground-truth labels for visual or audio prefix positions.
      - Training the model to predict image/audio tokens is not the goal here.

    For position i in the TEXT portion of the fused sequence
    (absolute index = N_vis + N_aud + i):
      → logits_all[:, N_vis + N_aud + i, :] should predict input_ids[:, i+1]

    So we extract L-1 prediction steps from the text region and compare
    against the shifted input_ids as next-token targets.

    Args:
        logits_all:      Full model output, shape (B, N_vis + N_aud + L, vocab)
        input_ids:       Text token IDs only, shape (B, L) int32
        n_vision_tokens: Number of visual prefix tokens prepended per sample
        n_audio_tokens:  Number of audio prefix tokens prepended per sample
        text_loss_mask:  Optional per-token supervision mask, shape (B, L-1)
                         1.0 = supervised (e.g., assistant turns)
                         0.0 = masked out (e.g., user turns)
    """
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, L)")
    if logits_all.ndim != 3:
        raise ValueError("logits_all must have shape (batch, total_T, vocab)")

    if logits_all.shape[0] != input_ids.shape[0]:
        raise ValueError("logits_all and input_ids must have the same batch size")

    L = input_ids.shape[1]
    if L < 2:
        raise ValueError("input_ids length must be at least 2 for next-token loss")

    n_prefix = int(logits_all.shape[1]) - int(L)
    if n_prefix < 0:
        raise ValueError("logits_all sequence length must be >= text sequence length")

    expected_prefix = int(n_vision_tokens + n_audio_tokens)
    if expected_prefix != n_prefix:
        raise ValueError(
            "Prefix token mismatch: "
            f"got n_vision_tokens + n_audio_tokens = {expected_prefix}, "
            f"but logits imply prefix length {n_prefix}."
        )

    # Extract logits for text prediction positions only.
    # Position n_prefix + i predicts text token at position i+1.
    # We have L text tokens → L-1 prediction steps.
    logits_text = logits_all[:, n_prefix : n_prefix + L - 1, :]   # (B, L-1, vocab)

    # Next-token targets: shift input_ids left by one position.
    labels = input_ids[:, 1:]                                       # (B, L-1)

    return cross_entropy_loss(logits_text, labels, loss_mask=text_loss_mask)


# =============================================================================
# Expert Bias Update (Aux-loss-free MoE Load Balancing)
# =============================================================================


def _update_expert_biases(model: NemotronOmniModel) -> None:
    """
    Update expert routing biases after every training step.

    This is the aux-loss-free load balancing mechanism from §2.4 of the paper.
    Each SparseMoE layer records which experts were chosen during the forward
    pass in `moe.last_topk_indices`. After each optimizer step, we nudge the
    bias of over-utilized experts down (making them slightly harder to pick
    next time) and under-utilized experts up.

    This replaces the usual auxiliary loss term entirely — no gradient needed.
    IMPORTANT: Call this AFTER optimizer.update(), not inside the loss function.
    """
    for block in model.llm.blocks:
        # Each block has a .moe attribute (SparseMoE layer).
        block.moe.update_expert_bias(block.moe.last_topk_indices.get_value())


# =============================================================================
# Training Step
# =============================================================================


def train_step(
    model: NemotronOmniModel,
    optimizer: nnx.Optimizer,
    input_ids: jax.Array,
    text_loss_mask: jax.Array | None,
    n_vision_tokens: int = 0,
    n_audio_tokens: int = 0,
    pixel_values: jax.Array | None = None,
    waveform: jax.Array | None = None,
) -> jax.Array:
    """
    One training step: forward → loss → backward → optimizer update.

    The gradient computation and optimizer update are TRANSPARENT to the
    FrozenParam approach: frozen modules simply don't appear in the gradient
    graph (nnx.value_and_grad only differentiates nnx.Param variables).

    NOTE: This function is NOT decorated with @nnx.jit to keep the logic
    readable. In production, wrap the core logic with @nnx.jit per-stage
    (after configure_stage_modules sets up the frozen/unfrozen graph) for
    significant speed improvements.

    Args:
        model:            The multimodal model being trained
        optimizer:        Stage-specific optimizer (AdamW + cosine schedule)
        input_ids:        (B, L) text token IDs
        text_loss_mask:   (B, L-1) optional supervision mask (1=supervised)
        n_vision_tokens:  Number of visual prefix tokens per sample (static int)
        n_audio_tokens:   Number of audio prefix tokens per sample (static int)
        pixel_values:     (B, H, W, 3) images or None for text-only stages
        waveform:         (B, T) audio waveforms or None for text-only stages

    Returns:
        Scalar training loss.
    """
    def loss_fn(model: NemotronOmniModel) -> jax.Array:
        # Full forward pass: [vis_tokens | aud_tokens | text_tokens] → logits
        logits = model(input_ids, pixel_values, waveform)
        # Compute next-token prediction loss on text positions only.
        return multimodal_lm_loss(
            logits, input_ids, n_vision_tokens, n_audio_tokens, text_loss_mask
        )

    # Differentiate w.r.t. nnx.Param only. FrozenParam variables are ignored.
    loss, grads = nnx.value_and_grad(loss_fn)(model)

    # Apply AdamW gradient update to all nnx.Param variables.
    optimizer.update(model, grads)

    # Aux-loss-free MoE load balancing: nudge expert biases post-step.
    _update_expert_biases(model)

    return loss


# =============================================================================
# Stage Optimizer Builder
# =============================================================================


def build_stage_optimizer(
    model: NemotronOmniModel,
    stage_cfg: StageConfig,
    total_steps: int,
) -> nnx.Optimizer:
    """
    Build an AdamW optimizer for one training stage.

    A NEW optimizer is created per stage — this is intentional. Each stage
    has different trainable parameters (due to FrozenParam changes), and
    carrying over Adam's momentum/variance estimates from a different set of
    parameters would be incorrect.

    All stages use AdamW with β1=0.9, β2=0.999 (from §3.1 of the paper).
    The LR schedule is cosine decay with linear warmup.

    Args:
        model:       The model (configure_stage_modules must be called first)
        stage_cfg:   Stage hyperparameters (peak_lr, min_lr, warmup_fraction…)
        total_steps: Number of training steps in this stage
    """
    warmup_steps = max(1, int(stage_cfg.warmup_fraction * total_steps))

    lr_schedule = _make_cosine_schedule(
        peak_lr=stage_cfg.peak_lr,
        min_lr=stage_cfg.min_lr,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
    )

    # AdamW with paper hyperparameters: β1=0.9, β2=0.999.
    # gradient_clip=1.0 is standard practice even if not explicitly stated.
    optimizer_tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            learning_rate=lr_schedule,
            b1=0.9,
            b2=0.999,
            weight_decay=stage_cfg.weight_decay,
        ),
    )

    # nnx.Optimizer wraps the model's nnx.Param variables with optimizer state.
    # `wrt=nnx.Param` ensures FrozenParam variables have NO optimizer state.
    # This is required as of Flax 0.11.0.
    return nnx.Optimizer(model, optimizer_tx, wrt=nnx.Param)


# =============================================================================
# Dummy Batch Helpers
# =============================================================================


class MultimodalBatch(NamedTuple):
    """
    A single training batch for the multimodal model.

    Multimodal tokens (visual/audio) act as a prefix. The loss is only
    computed on text positions, so n_vision_tokens and n_audio_tokens
    tell the loss function where the text region starts.
    """

    input_ids: jax.Array            # (B, L) int32    — text token IDs
    text_loss_mask: jax.Array       # (B, L-1) float32 — 1.0 for supervised positions
    n_vision_tokens: int            # number of visual prefix tokens (Python int)
    n_audio_tokens: int             # number of audio prefix tokens (Python int)
    pixel_values: jax.Array | None  # (B, H, W, 3) float32, or None
    waveform: jax.Array | None      # (B, T) float32, or None


def _estimate_audio_token_count(
    audio_samples: int,
    frame_length: int = 400,
    hop_length: int = 160,
    conv_downsample_layers: int = 3,
) -> int:
    """
    Estimate output token count of the audio encoder from raw sample length.

    Mirrors the implemented pipeline:
      waveform length -> log-mel frame count
      n_frames = floor((T - frame_length) / hop_length) + 1
      then `conv_downsample_layers` stride-2 convs with same padding (ceil/2 each).
    """
    n_frames = (audio_samples - frame_length) // hop_length + 1
    if n_frames <= 0:
        raise ValueError(
            "audio_samples is too small for the configured frame_length/hop_length"
        )
    for _ in range(conv_downsample_layers):
        n_frames = math.ceil(n_frames / 2)
    return n_frames


def make_dummy_text_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    rng_key: jax.Array,
) -> MultimodalBatch:
    """
    Random text-only batch (no images or audio).

    REQUIREMENT: seq_len must be divisible by mamba_chunk_size (default 64).
    Example: seq_len=64, 128, 256, etc.
    """
    input_ids = jax.random.randint(rng_key, (batch_size, seq_len), 0, vocab_size)
    # Supervise all positions (no assistant-only masking in this dummy example).
    loss_mask = jnp.ones((batch_size, seq_len - 1), dtype=jnp.float32)
    return MultimodalBatch(
        input_ids=input_ids,
        text_loss_mask=loss_mask,
        n_vision_tokens=0,
        n_audio_tokens=0,
        pixel_values=None,
        waveform=None,
    )


def make_dummy_vision_batch(
    batch_size: int,
    vocab_size: int,
    rng_key: jax.Array,
    image_size: int = 64,
    chunk_size: int = 64,
) -> MultimodalBatch:
    """
    Random vision-language batch (image + text, no audio).

    SEQUENCE LENGTH CONSTRAINT:
    The total fused length (n_vision_tokens + n_text_tokens) must be divisible
    by mamba_chunk_size (default 64).

    For the default tiny config (patch_size=16, 4× pixel shuffle):
      n_vision_tokens = (image_size / 16)^2 / 4 = (64/16)^2 / 4 = 4

    So with image_size=64 and chunk_size=64:
      n_text = chunk_size - n_vision_tokens = 64 - 4 = 60
    """
    # Compute expected number of visual tokens for this image size.
    patch_size = 16
    pixel_shuffle_factor = 4  # 4× spatial downsampling = 2×2 merge
    n_patches = (image_size // patch_size) ** 2
    n_vision_tokens = n_patches // pixel_shuffle_factor

    # Choose text length so total sequence is divisible by chunk_size.
    text_len = chunk_size - n_vision_tokens
    assert text_len > 0, (
        f"image_size={image_size} → n_vision={n_vision_tokens} tokens already "
        f"exceeds chunk_size={chunk_size}. Increase chunk_size or reduce image_size."
    )

    k1, k2 = jax.random.split(rng_key)
    input_ids = jax.random.randint(k1, (batch_size, text_len), 0, vocab_size)
    pixel_values = jax.random.uniform(k2, (batch_size, image_size, image_size, 3))
    loss_mask = jnp.ones((batch_size, text_len - 1), dtype=jnp.float32)

    return MultimodalBatch(
        input_ids=input_ids,
        text_loss_mask=loss_mask,
        n_vision_tokens=n_vision_tokens,
        n_audio_tokens=0,
        pixel_values=pixel_values,
        waveform=None,
    )


def make_dummy_audio_batch(
    batch_size: int,
    vocab_size: int,
    rng_key: jax.Array,
    audio_samples: int = 16000,
    chunk_size: int = 64,
) -> MultimodalBatch:
    """
    Random audio-language batch (audio + text, no image).

    AUDIO TOKEN COUNT:
    The audio encoder uses a log-mel spectrogram (hop_length=160 at 16kHz
    → 100 mel frames/second) followed by 3 stride-2 conv layers. Each conv
    uses ceiling division, so for 16000 samples (100 mel frames):
      ceil(100/2)=50, ceil(50/2)=25, ceil(25/2)=13 → n_audio_tokens = 13

    The text length is chosen so (n_audio + n_text) is divisible by chunk_size.
    """
    n_audio_tokens = _estimate_audio_token_count(audio_samples)

    # Pad so total sequence is divisible by chunk_size.
    remainder = n_audio_tokens % chunk_size
    text_len = (chunk_size - remainder) if remainder != 0 else chunk_size
    assert text_len > 1, "text_len must be > 1 to have at least one prediction step."

    k1, k2 = jax.random.split(rng_key)
    input_ids = jax.random.randint(k1, (batch_size, text_len), 0, vocab_size)
    waveform = jax.random.uniform(k2, (batch_size, audio_samples)) * 2.0 - 1.0
    loss_mask = jnp.ones((batch_size, text_len - 1), dtype=jnp.float32)

    return MultimodalBatch(
        input_ids=input_ids,
        text_loss_mask=loss_mask,
        n_vision_tokens=0,
        n_audio_tokens=n_audio_tokens,
        pixel_values=None,
        waveform=waveform,
    )


def make_dummy_omni_batch(
    batch_size: int,
    vocab_size: int,
    rng_key: jax.Array,
    image_size: int = 64,
    audio_samples: int = 16000,
    chunk_size: int = 64,
) -> MultimodalBatch:
    """
    Random omni batch: image + audio + text, all three modalities.

    The text length is chosen so (n_vis + n_aud + n_text) % chunk_size == 0.
    """
    # Compute prefix token counts.
    patch_size = 16
    pixel_shuffle_factor = 4
    n_vision_tokens = (image_size // patch_size) ** 2 // pixel_shuffle_factor  # 4

    n_audio_tokens = _estimate_audio_token_count(audio_samples)

    # Determine text length to make total divisible by chunk_size.
    n_prefix = n_vision_tokens + n_audio_tokens
    remainder = n_prefix % chunk_size
    text_len = (chunk_size - remainder) if remainder != 0 else chunk_size
    assert text_len > 1, (
        f"n_vision={n_vision_tokens} + n_audio={n_audio_tokens} = {n_prefix} "
        f"leaves no room for text with chunk_size={chunk_size}."
    )

    k1, k2, k3 = jax.random.split(rng_key, 3)
    input_ids = jax.random.randint(k1, (batch_size, text_len), 0, vocab_size)
    pixel_values = jax.random.uniform(k2, (batch_size, image_size, image_size, 3))
    waveform = jax.random.uniform(k3, (batch_size, audio_samples)) * 2.0 - 1.0
    loss_mask = jnp.ones((batch_size, text_len - 1), dtype=jnp.float32)

    return MultimodalBatch(
        input_ids=input_ids,
        text_loss_mask=loss_mask,
        n_vision_tokens=n_vision_tokens,
        n_audio_tokens=n_audio_tokens,
        pixel_values=pixel_values,
        waveform=waveform,
    )


# =============================================================================
# SFT Stage Training Loop
# =============================================================================


def run_sft_stage(
    model: NemotronOmniModel,
    stage_cfg: StageConfig,
    batch_iter: Iterator[MultimodalBatch],
    total_steps: int,
    log_every: int = 10,
) -> None:
    """
    Train the model for one SFT stage.

    This function:
      1. Configures which modules are frozen/trainable (via FrozenParam)
      2. Creates a fresh optimizer for this stage
      3. Runs the training loop, logging loss periodically

    Args:
        model:       The multimodal model (modified in-place via NNX)
        stage_cfg:   Stage config specifying LR, frozen modules, etc.
        batch_iter:  Iterator yielding MultimodalBatch instances
        total_steps: Number of gradient steps to run
        log_every:   Log loss every this many steps
    """
    print(f"\n{'='*60}")
    print(f"Starting {stage_cfg.name}")
    print(f"  peak_lr={stage_cfg.peak_lr}, min_lr={stage_cfg.min_lr}")
    print(f"  total_steps={total_steps}, warmup={stage_cfg.warmup_fraction*100:.0f}%")
    print(f"{'='*60}")

    # Step 1: Set up frozen/trainable modules for this stage.
    configure_stage_modules(model, stage_cfg)

    # Step 2: Create a fresh optimizer scoped to trainable nnx.Param variables.
    optimizer = build_stage_optimizer(model, stage_cfg, total_steps)

    # Step 3: Training loop.
    losses: list[float] = []
    for step in range(total_steps):
        batch = next(batch_iter)

        loss = train_step(
            model=model,
            optimizer=optimizer,
            input_ids=batch.input_ids,
            text_loss_mask=batch.text_loss_mask,
            n_vision_tokens=batch.n_vision_tokens,
            n_audio_tokens=batch.n_audio_tokens,
            pixel_values=batch.pixel_values,
            waveform=batch.waveform,
        )

        loss_val = float(loss)
        losses.append(loss_val)

        if (step + 1) % log_every == 0 or step == 0:
            recent_avg = sum(losses[-log_every:]) / len(losses[-log_every:])
            print(f"  step {step+1:>4}/{total_steps} | ce={loss_val:.4f} | avg={recent_avg:.4f}")

    avg_loss = sum(losses) / len(losses) if losses else float("nan")
    print(f"\n  [{stage_cfg.name}] done — avg_loss={avg_loss:.4f}")


def run_sft_pipeline(
    model: NemotronOmniModel,
    batch_iters_by_stage: dict[str, Iterator[MultimodalBatch]],
    steps_by_stage: dict[str, int],
) -> None:
    """
    Run all seven SFT stages in sequence, following the paper's curriculum.

    Each stage configures which modules are frozen and creates its own
    optimizer. This is the full SFT training recipe from §3.1 of the paper.

    Args:
        model:                 The multimodal model to train
        batch_iters_by_stage:  Dict mapping stage name → batch iterator
        steps_by_stage:        Dict mapping stage name → number of gradient steps
    """
    for stage_cfg in STAGE_CONFIGS:
        batch_iter = batch_iters_by_stage.get(stage_cfg.name)
        total_steps = steps_by_stage.get(stage_cfg.name, 0)

        if batch_iter is None or total_steps == 0:
            print(f"\nSkipping {stage_cfg.name} (no data or steps=0)")
            continue

        run_sft_stage(
            model=model,
            stage_cfg=stage_cfg,
            batch_iter=batch_iter,
            total_steps=total_steps,
        )

    # After all SFT stages, all modules should be trainable again.
    # Unfreeze everything so the model is ready for RL fine-tuning.
    print("\nSFT pipeline complete — unfreezing all parameters for RL phase.")
    for module in [
        model.llm, model.vision_encoder, model.vision_projector,
        model.audio_encoder, model.audio_projector,
    ]:
        _unfreeze_vars(module)


# =============================================================================
# RL Loss Functions
# =============================================================================


def dpo_loss(
    logits_chosen: jax.Array,
    logits_rejected: jax.Array,
    ref_logits_chosen: jax.Array,
    ref_logits_rejected: jax.Array,
    input_ids_chosen: jax.Array,
    input_ids_rejected: jax.Array,
    beta: float = 0.01,
) -> jax.Array:
    """
    Direct Preference Optimization (DPO) loss.
    Used in Stage 1 of RL (MPO) on vision preference data.

    Reference: Rafailov et al. 2023 "Direct Preference Optimization"

    Formula:
      L_DPO = -E[ log σ( β * ((log π_θ(y_w|x) - log π_ref(y_w|x))
                             - (log π_θ(y_l|x) - log π_ref(y_l|x))) ) ]

    where:
      y_w = chosen (preferred) response
      y_l = rejected (dispreferred) response
      π_θ = current policy (trainable model)
      π_ref = reference policy (frozen base model)
      β = temperature controlling deviation from the reference

    The intuition: maximize the probability of the chosen response relative to
    the rejected one, but penalise straying too far from the reference policy.

    Args:
        logits_chosen:      (B, L_w, V) — policy logits for chosen responses
        logits_rejected:    (B, L_r, V) — policy logits for rejected responses
        ref_logits_chosen:  (B, L_w, V) — reference model logits for chosen
        ref_logits_rejected:(B, L_r, V) — reference model logits for rejected
        input_ids_chosen:   (B, L_w) — token IDs for chosen responses
        input_ids_rejected: (B, L_r) — token IDs for rejected responses
        beta:               KL-regularisation strength (paper: 0.01)

    Returns:
        Scalar DPO loss.
    """
    def _sequence_log_prob(logits: jax.Array, input_ids: jax.Array) -> jax.Array:
        """Sum of log-probabilities over the sequence (sequence-level log π)."""
        # logits[:, :-1, :] predicts input_ids[:, 1:] (next-token prediction)
        log_probs = jax.nn.log_softmax(logits[:, :-1, :], axis=-1)   # (B, L-1, V)
        # Gather the log-prob of the actual next token at each position.
        labels = input_ids[:, 1:]                                     # (B, L-1)
        token_log_probs = jnp.take_along_axis(
            log_probs, labels[..., None], axis=-1
        ).squeeze(-1)                                                  # (B, L-1)
        return token_log_probs.sum(axis=-1)                           # (B,)

    # Compute sequence-level log-probabilities.
    log_pi_chosen   = _sequence_log_prob(logits_chosen,   input_ids_chosen)
    log_pi_rejected = _sequence_log_prob(logits_rejected, input_ids_rejected)
    log_ref_chosen  = _sequence_log_prob(ref_logits_chosen,   input_ids_chosen)
    log_ref_rejected = _sequence_log_prob(ref_logits_rejected, input_ids_rejected)

    # Implicit reward difference (chosen − rejected, adjusted by reference).
    reward_diff = beta * (
        (log_pi_chosen - log_ref_chosen)
        - (log_pi_rejected - log_ref_rejected)
    )

    # DPO loss: negative log-sigmoid of the reward difference.
    return -jax.nn.log_sigmoid(reward_diff).mean()


def bco_loss(
    logits: jax.Array,
    input_ids: jax.Array,
    quality_labels: jax.Array,
    beta: float = 0.01,
) -> jax.Array:
    """
    Binary Classifier Optimization (BCO) loss.
    Used alongside DPO in Stage 1 of RL (MPO).

    BCO treats the problem as binary classification: given a response,
    predict whether it is "accepted" (quality_label=1) or "rejected" (0).
    The model's sequence log-probability serves as the binary score.

    Formula:
      L_BCO = -E[ y * log σ(β * log π_θ(y|x))
                 + (1-y) * log σ(-β * log π_θ(y|x)) ]

    Equivalently, this is a binary cross-entropy where the log-likelihood of
    the response (scaled by β) serves as the logit for the quality classifier.

    Args:
        logits:         (B, L, V) — policy logits for responses
        input_ids:      (B, L) — token IDs for responses
        quality_labels: (B,) float32 — 1.0 for accepted, 0.0 for rejected
        beta:           Scaling factor for the log-likelihood score

    Returns:
        Scalar BCO loss.
    """
    log_probs = jax.nn.log_softmax(logits[:, :-1, :], axis=-1)     # (B, L-1, V)
    labels = input_ids[:, 1:]                                        # (B, L-1)
    token_log_probs = jnp.take_along_axis(
        log_probs, labels[..., None], axis=-1
    ).squeeze(-1)                                                     # (B, L-1)
    seq_log_prob = token_log_probs.sum(axis=-1)                      # (B,)

    # Binary cross-entropy where β * log π is the quality logit.
    quality_logit = beta * seq_log_prob                              # (B,)
    return optax.sigmoid_binary_cross_entropy(
        quality_logit, quality_labels
    ).mean()


def gspo_loss(
    logits: jax.Array,
    ref_logits: jax.Array,
    input_ids: jax.Array,
    rewards: jax.Array,
    epsilon: float = 0.2,
) -> jax.Array:
    """
    Group Sequence Policy Optimization (GSPO) loss.
    Used in Text-RL, Image-RL, and Omni-RL stages.

    Reference: §3.2 of arXiv:2604.24954 and the GSPO paper.

    GSPO differs from PPO in that the importance ratio and clipping are
    applied at the SEQUENCE level (not the token level). This avoids the
    instability of token-level ratios in long-context generation.

    Algorithm:
      1. Generate G=16 responses per prompt from the current policy.
      2. Score each response with a rule-based verifier (reward ∈ {0, 1}).
      3. Normalise rewards within the group: advantage = (r - mean(r)) / std(r)
      4. Compute the sequence-level importance ratio:
             ratio_i = exp(log π_θ(y_i|x) - log π_old(y_i|x))
         where log π is the SUM of token log-probs over the sequence.
      5. Apply PPO-style clipping at sequence level:
             L_GSPO = -E[min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)]

    In this implementation:
      - `logits`     corresponds to the current policy π_θ (the model being trained)
      - `ref_logits` corresponds to the reference/old policy π_old (frozen snapshot)
      - G responses per prompt are packed along the batch dimension

    Args:
        logits:     (B*G, L, V) — current policy logits (B prompts, G responses each)
        ref_logits: (B*G, L, V) — old/reference policy logits
        input_ids:  (B*G, L) — token IDs for all responses
        rewards:    (B*G,) float32 — scalar reward per response (0.0 or 1.0)
        epsilon:    PPO clip ratio (paper uses 0.2)

    Returns:
        Scalar GSPO loss.
    """
    G = 16  # Number of rollouts per prompt (paper §3.2: "16 rollouts per prompt")
    if rewards.shape[0] % G != 0:
        raise ValueError(
            f"rewards batch size ({rewards.shape[0]}) must be divisible by G={G}"
        )
    if logits.shape[0] != rewards.shape[0]:
        raise ValueError("logits and rewards must have the same batch size")
    if ref_logits.shape[0] != rewards.shape[0]:
        raise ValueError("ref_logits and rewards must have the same batch size")
    if input_ids.shape[0] != rewards.shape[0]:
        raise ValueError("input_ids and rewards must have the same batch size")

    def _seq_log_prob(lgs: jax.Array, ids: jax.Array) -> jax.Array:
        """Sum of log-probs over the sequence (sequence-level log π)."""
        log_probs = jax.nn.log_softmax(lgs[:, :-1, :], axis=-1)
        token_lp = jnp.take_along_axis(
            log_probs, ids[:, 1:, None], axis=-1
        ).squeeze(-1)
        return token_lp.sum(axis=-1)  # (B*G,)

    log_pi     = _seq_log_prob(logits,     input_ids)    # current policy
    log_pi_ref = _seq_log_prob(ref_logits, input_ids)    # old/reference policy

    # Sequence-level importance ratio: π_θ / π_old.
    # Clamp log-ratio for numerical stability before exp.
    log_ratio = jnp.clip(log_pi - log_pi_ref, -10.0, 10.0)
    ratio = jnp.exp(log_ratio)                           # (B*G,)

    # Compute group-normalised advantages.
    # Rewards are reshaped to (B, G), normalised within each group of G, then
    # flattened back to (B*G,). This is the "group" in GSPO.
    B = rewards.shape[0] // G
    rewards_grouped = rewards.reshape(B, G)              # (B, G)
    mean_r = rewards_grouped.mean(axis=-1, keepdims=True)
    std_r  = rewards_grouped.std(axis=-1, keepdims=True) + 1e-8
    advantages = ((rewards_grouped - mean_r) / std_r).reshape(-1)  # (B*G,)

    # PPO-style clipped objective at sequence level.
    clipped_ratio = jnp.clip(ratio, 1.0 - epsilon, 1.0 + epsilon)
    policy_loss = jnp.minimum(ratio * advantages, clipped_ratio * advantages)

    # GSPO loss is the negated policy objective (we minimise).
    return -policy_loss.mean()


# =============================================================================
# RL Stage Pipeline (Stubs)
# =============================================================================


def run_rl_pipeline(
    model: NemotronOmniModel,
    config: NemotronOmniConfig,
    rl_steps: int = 100,
) -> None:
    """
    Five-stage RL curriculum following §3.2 of arXiv:2604.24954.

    This function is a STUB — it shows the structure and references but does
    not implement full rollout generation or reward verification, as those
    depend on external verifiers and distributed rollout infrastructure.

    RL hyperparameters (paper §3.2 Table 7):
      - Global batch size: 4096
      - Rollouts per prompt (G): 16
      - Micro-batch size: 1
      - Algorithm: GSPO (Group Sequence Policy Optimization)
      - Optimizer: AdamW, β1=0.9, β2=0.999

    Stage overview:
    ─────────────────────────────────────────────────────────────────────────
    Stage 1 — MPO (Mixed Preference Optimization):
      Data: Vision preference pairs (chosen + rejected responses)
      Loss: α * L_DPO + (1-α) * L_BCO   [α is a mixing weight]
      Purpose: Align model outputs with human preferences on visual tasks

    Stage 2 — Text-RL-1 (GSPO on text):
      Data: Math/reasoning prompts; rewards from rule-based verifiers
      Trainable: LLM parameters only (token embeddings frozen)
      Purpose: Improve text reasoning via outcome-based RL

    Stage 3 — Image-RL (GSPO on visual reasoning):
      Data: Visual reasoning prompts with 5 reward verifier types:
            format, length, binary, score, multi-choice correctness
      Purpose: Extend RL gains to visual question answering

    Stage 4 — Omni-RL (GSPO on all modalities):
      Data: ~120K prompts from 113 sub-datasets (text + image + audio)
      Purpose: Joint optimisation across all modalities

    Stage 5 — Text-RL-2 (second round of text RL):
      Same as Stage 2. Recovers any text reasoning degraded during Omni-RL.
    ─────────────────────────────────────────────────────────────────────────
    """
    rng = jax.random.PRNGKey(0)
    vocab_size = config.llm.vocab_size

    # ── Stage 1: MPO ──────────────────────────────────────────────────────────
    print("\n[RL Stage 1] MPO — Mixed Preference Optimization on vision data")
    print("  Loss: α * L_DPO + (1-α) * L_BCO")
    print("  TODO: plug in real (chosen, rejected) vision response pairs")
    # Example of what the loss call looks like — using dummy tensors here.
    _rng, rng = jax.random.split(rng)
    B, L, V = 2, 16, vocab_size
    dummy_logits = jax.random.normal(_rng, (B, L, V))
    dummy_ids    = jax.random.randint(_rng, (B, L), 0, V)
    # dpo_l = dpo_loss(dummy_logits, dummy_logits, dummy_logits, dummy_logits,
    #                  dummy_ids, dummy_ids, beta=0.01)
    # bco_l = bco_loss(dummy_logits, dummy_ids, jnp.ones(B), beta=0.01)
    # total_mpo = 0.5 * dpo_l + 0.5 * bco_l
    print("  (skipping actual MPO update in stub)")

    # ── Stage 2: Text-RL-1 ────────────────────────────────────────────────────
    print("\n[RL Stage 2] Text-RL-1 — GSPO on text reasoning tasks")
    print("  Trainable: LLM only (embeddings frozen)")
    print("  Rewards: rule-based verifiers (math, code, reasoning)")
    print("  TODO: implement rollout generation and reward verification")
    # During Text-RL, freeze the LLM's token embedding to preserve vocabulary.
    _freeze_vars(model.llm.embedding)
    _freeze_vars(model.vision_encoder)
    _freeze_vars(model.vision_projector)
    _freeze_vars(model.audio_encoder)
    _freeze_vars(model.audio_projector)
    # ... run GSPO updates on text batches with rule-based rewards ...
    print("  (skipping actual Text-RL-1 update in stub)")
    # Restore before next stage.
    _unfreeze_vars(model.llm.embedding)

    # ── Stage 3: Image-RL ─────────────────────────────────────────────────────
    print("\n[RL Stage 3] Image-RL — Outcome-based GSPO on visual reasoning")
    print("  5 verifier types: format, length, binary, score, multi-choice")
    print("  TODO: implement visual verifier pipeline and rollout sampling")
    print("  (skipping actual Image-RL update in stub)")

    # ── Stage 4: Omni-RL ──────────────────────────────────────────────────────
    print("\n[RL Stage 4] Omni-RL — GSPO on all modalities")
    print("  ~120K prompts across 113 sub-datasets (text + image + audio)")
    print("  TODO: implement multimodal rollout sampling + reward composition")
    # Example GSPO loss computation structure:
    # for batch in omni_batches:
    #     rollouts, rewards = generate_rollouts(model, batch.prompts, G=16)
    #     loss = gspo_loss(rollouts.logits, ref_logits, rollouts.ids, rewards)
    #     # + optimizer.update(model, grads)
    print("  (skipping actual Omni-RL update in stub)")

    # ── Stage 5: Text-RL-2 ────────────────────────────────────────────────────
    print("\n[RL Stage 5] Text-RL-2 — Second round of text reasoning RL")
    print("  Same setup as Text-RL-1 — recovers text skills after Omni-RL")
    print("  (skipping actual Text-RL-2 update in stub)")

    print("\nRL pipeline stub complete.")


# =============================================================================
# Main
# =============================================================================


def _make_infinite_batch_iter(
    batch_fn,          # callable() → MultimodalBatch
    rng_key: jax.Array,
) -> Iterator[MultimodalBatch]:
    """
    Yields an infinite stream of batches from a batch factory function.
    Each call gets a fresh random key split from the previous one.
    """
    while True:
        rng_key, use_key = jax.random.split(rng_key)
        yield batch_fn(use_key)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Staged SFT + RL training for Nemotron 3 Nano Omni."
    )
    parser.add_argument(
        "--steps-per-stage",
        type=int,
        default=5,
        help="Number of gradient steps per SFT stage (default: 5 for smoke test)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for training (default: 1)",
    )
    parser.add_argument(
        "--skip-rl",
        action="store_true",
        help="Skip the RL pipeline (SFT only)",
    )
    args = parser.parse_args()

    print("Creating tiny NemotronOmniModel for smoke-test …")
    config = NemotronOmniConfig()
    config.validate()
    rng = nnx.Rngs(0)
    model = NemotronOmniModel(config, rng)

    vocab_size = config.llm.vocab_size
    chunk_size  = config.llm.mamba_chunk_size  # default 64; sequences must be divisible

    B = args.batch_size
    sps = args.steps_per_stage

    print(f"\nConfig: vocab_size={vocab_size}, d_model={config.llm.d_model}, chunk_size={chunk_size}")
    print(f"Training: {sps} steps per stage, batch_size={B}")

    # ── Build batch iterators for each stage ───────────────────────────────────
    # Stages 0, 1: vision-language data
    vision_iter = _make_infinite_batch_iter(
        lambda k: make_dummy_vision_batch(B, vocab_size, k, image_size=64, chunk_size=chunk_size),
        jax.random.PRNGKey(1),
    )
    # Stages 2, 3: audio-language data
    audio_iter = _make_infinite_batch_iter(
        lambda k: make_dummy_audio_batch(B, vocab_size, k, audio_samples=16000, chunk_size=chunk_size),
        jax.random.PRNGKey(2),
    )
    # Stages 4, 5, 6: all-modality data
    omni_iter = _make_infinite_batch_iter(
        lambda k: make_dummy_omni_batch(B, vocab_size, k, image_size=64, audio_samples=16000, chunk_size=chunk_size),
        jax.random.PRNGKey(3),
    )

    # Map each stage name to a batch iterator and step count.
    batch_iters = {
        "stage0_vision_proj_warmup": vision_iter,
        "stage1_vision_sft_16k":     vision_iter,
        "stage2_audio_proj_warmup":  audio_iter,
        "stage3_audio_sft_16k":      audio_iter,
        "stage4_omni_sft_16k":       omni_iter,
        "stage5_omni_sft_48k":       omni_iter,
        "stage6_omni_sft_256k":      omni_iter,
    }
    steps_by_stage = {name: sps for name in batch_iters}

    # ── Run SFT pipeline ────────────────────────────────────────────────────────
    run_sft_pipeline(
        model=model,
        batch_iters_by_stage=batch_iters,
        steps_by_stage=steps_by_stage,
    )

    # ── Run RL pipeline (stub) ──────────────────────────────────────────────────
    if not args.skip_rl:
        run_rl_pipeline(model, config, rl_steps=sps)

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
