import dataclasses
import math
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    # Paired-prompt training runs the same observation/action flow coordinate under
    # the canonical prompt and a semantically equivalent prompt in one 2B forward.
    paired_prompt_training: bool = False
    consistency_loss_weight: float = 0.0
    # symmetric_fm supervises both prompt branches with the shared FM target.
    # teacher_consistency anchors only the canonical branch with FM and trains the
    # paraphrase branch to match a stop-gradient canonical velocity prediction.
    paired_loss_mode: str = "symmetric_fm"
    verified_pair_training: bool = False
    verified_triplet_training: bool = False
    differential_loss_weight: float = 0.0

    # Opt-in factorized velocity: visual/state flow + U(visual/state flow) z(text).
    # Text features are computed by a frozen, independently versioned encoder.
    semantic_rank: int = 0
    semantic_feature_dim: int = 1024
    semantic_cache_path: str = "assets/semantic_interface/t5_large_train_v1.npz"
    # Residual mode retains the original task tokens and computes separate
    # language-conditioned action hidden states for the two prompt branches.
    semantic_preserve_prompt: bool = False
    semantic_residual_scale: float = 1.0
    # Inference intervention: additive logits only for action queries to valid
    # instruction content keys. Zero leaves all existing policies unchanged.
    instruction_attention_bias: float = 0.0
    # Preserve the original joint attention and add a separately normalized
    # action-query -> instruction-key readout in every action-expert block.
    # ``fixed`` injects the language readout with unit gain. ``dynamic`` learns
    # a per-action-token gate from the current action hidden state.
    language_cross_attention: bool = False
    language_cross_attention_gate: str = "fixed"

    # Opt-in instruction-conditioned visual query side branch (JAX Pi0 only).
    # Zero count preserves the original parameter tree and computation.
    visual_query_count: int = 0
    visual_query_width: int = 256
    visual_query_heads: int = 4
    visual_query_layers: int = 1
    visual_query_condition_on_text: bool = True
    visual_query_scale: float = 1.0

    pytorch_compile_mode: str | None = "max-autotune"

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if not math.isfinite(self.differential_loss_weight) or self.differential_loss_weight < 0:
            raise ValueError("Invalid differential loss weight")
        if self.verified_pair_training and (not self.paired_prompt_training or self.semantic_rank or self.pi05):
            raise ValueError("Verified pairs require paired original Pi0")
        if self.differential_loss_weight and not self.verified_pair_training:
            raise ValueError("Differential loss requires verified pairs")
        if self.verified_triplet_training and not self.verified_pair_training:
            raise ValueError("Verified triplets require verified_pair_training")
        if self.consistency_loss_weight < 0:
            raise ValueError("consistency_loss_weight must be non-negative")
        if self.consistency_loss_weight > 0 and not self.paired_prompt_training:
            raise ValueError("A positive consistency_loss_weight requires paired_prompt_training=True")
        if self.paired_loss_mode not in {"symmetric_fm", "teacher_consistency", "canonical_fm"}:
            raise ValueError(f"Unsupported paired_loss_mode: {self.paired_loss_mode}")
        if self.paired_loss_mode != "symmetric_fm" and not self.paired_prompt_training:
            raise ValueError("A non-default paired_loss_mode requires paired_prompt_training=True")
        if self.paired_loss_mode == "teacher_consistency" and self.consistency_loss_weight == 0:
            raise ValueError("teacher_consistency requires a positive consistency_loss_weight")
        if self.paired_loss_mode == "canonical_fm" and self.consistency_loss_weight != 0:
            raise ValueError("canonical_fm requires zero consistency weight")
        if self.semantic_rank < 0 or self.semantic_feature_dim <= 0:
            raise ValueError("Semantic rank must be non-negative and feature dimension positive")
        if self.semantic_rank and self.pi05:
            raise ValueError("The initial semantic-interface experiment supports continuous-state Pi0 only")
        if self.semantic_preserve_prompt and not self.semantic_rank:
            raise ValueError("semantic_preserve_prompt requires a semantic head")
        if not math.isfinite(self.semantic_residual_scale) or self.semantic_residual_scale < 0:
            raise ValueError("semantic_residual_scale must be finite and non-negative")
        if not math.isfinite(self.instruction_attention_bias) or self.instruction_attention_bias < 0:
            raise ValueError("instruction_attention_bias must be finite and non-negative")
        if self.pi05 and self.instruction_attention_bias:
            raise ValueError("The initial instruction-attention intervention is limited to Pi0")
        if self.language_cross_attention_gate not in {"fixed", "dynamic"}:
            raise ValueError("language_cross_attention_gate must be 'fixed' or 'dynamic'")
        if self.language_cross_attention and self.pi05:
            raise ValueError("The initial language cross-attention experiment supports continuous-state Pi0 only")
        if self.visual_query_count < 0:
            raise ValueError("visual_query_count must be non-negative")
        if (
            self.visual_query_width <= 0
            or self.visual_query_width % 4
            or self.visual_query_heads <= 0
            or self.visual_query_width % self.visual_query_heads
            or self.visual_query_layers < 1
        ):
            raise ValueError("Invalid visual query width/heads/layers")
        if not math.isfinite(self.visual_query_scale) or self.visual_query_scale < 0:
            raise ValueError("visual_query_scale must be finite and non-negative")
        if self.visual_query_count and (
            self.pi05 or self.semantic_rank or self.language_cross_attention or self.instruction_attention_bias
        ):
            raise ValueError("Visual query initially supports original Pi0 without other language interventions")
        if self.pytorch_compile_mode is not None:
            assert self.pytorch_compile_mode in [
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ]

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                tokenized_prompt_alt=(
                    jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32)
                    if self.paired_prompt_training
                    else None
                ),
                tokenized_prompt_alt_mask=(
                    jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool)
                    if self.paired_prompt_training
                    else None
                ),
                paired_actions=(
                    jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)
                    if self.verified_pair_training
                    else None
                ),
                tokenized_prompt_third=(
                    jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32)
                    if self.verified_triplet_training
                    else None
                ),
                tokenized_prompt_third_mask=(
                    jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool)
                    if self.verified_triplet_training
                    else None
                ),
                pair_is_negative=(
                    jax.ShapeDtypeStruct([batch_size], jnp.bool_) if self.verified_pair_training else None
                ),
                semantic_features=(
                    jax.ShapeDtypeStruct([batch_size, self.semantic_feature_dim], jnp.float32)
                    if self.semantic_rank
                    else None
                ),
                semantic_features_alt=(
                    jax.ShapeDtypeStruct([batch_size, self.semantic_feature_dim], jnp.float32)
                    if self.semantic_rank and self.paired_prompt_training
                    else None
                ),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if self.language_cross_attention:
            # The new readout and optional gate live inside the scanned LLM
            # tree, but must remain trainable while the pretrained bases stay
            # frozen during LoRA experiments.
            filters.append(nnx.Not(nnx_utils.PathRegex(".*language_.*")))
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)

    def get_action_expert_only_freeze_filter(self) -> nnx.filterlib.Filter:
        """Freeze the complete vision-language prefix while training the full action expert.

        Pi0 stores the PaliGemma and action-expert transformer parameters in a
        single ``PaliGemma/llm`` tree. Expert-specific leaves carry an ``_1``
        component suffix (for example ``mlp_1`` and ``q_einsum_1``). The
        projections outside ``PaliGemma`` are intentionally left trainable.
        """
        paligemma_params_filter = nnx_utils.PathRegex("PaliGemma/.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        return nnx.All(paligemma_params_filter, nnx.Not(action_expert_params_filter))

    def get_vlm_lora_full_action_expert_freeze_filter(self) -> nnx.filterlib.Filter:
        """Train language LoRA adapters together with the full action expert.

        This deliberately freezes SigLIP and the Gemma-2B base parameters. The
        only trainable leaves inside ``PaliGemma`` are Gemma-2B LoRA adapters
        and the full ``_1`` action-expert tree; action/state/time projections
        outside ``PaliGemma`` remain trainable.
        """
        if "lora" not in self.paligemma_variant:
            raise ValueError("VLM LoRA + full Action Expert requires a LoRA PaliGemma variant")
        if "lora" in self.action_expert_variant:
            raise ValueError("VLM LoRA + full Action Expert requires a non-LoRA action expert variant")

        paligemma_params_filter = nnx_utils.PathRegex("PaliGemma/.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        lora_params_filter = nnx_utils.PathRegex(".*lora.*")
        return nnx.All(
            paligemma_params_filter,
            nnx.Not(action_expert_params_filter),
            nnx.Not(lora_params_filter),
        )

    def get_strict_lora_freeze_filter(self) -> nnx.filterlib.Filter:
        """Freeze all PaliGemma base weights and train only LoRA adapters.

        Unlike ``get_freeze_filter``, this also freezes the complete SigLIP
        image encoder. Projection layers outside ``PaliGemma`` remain
        trainable so the resulting policy retains the standard Pi0 interface.
        """
        if "lora" not in self.paligemma_variant or "lora" not in self.action_expert_variant:
            raise ValueError("Strict LoRA requires LoRA variants for both PaliGemma and the Action Expert")
        return nnx.All(
            nnx_utils.PathRegex("PaliGemma/.*"),
            nnx.Not(nnx_utils.PathRegex(".*lora.*")),
        )
