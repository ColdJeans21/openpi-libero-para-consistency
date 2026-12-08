import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_instruction_attention_mask(
    tokens,
    token_mask,
    *,
    prefix_length: int,
    query_length: int,
    key_length: int,
    action_horizon: int,
):
    """Select action-query to instruction-content-key pairs.

    Prefix length is measured from actual embeddings, not a hard-coded camera
    count. This works for both full-sequence training and suffix-only cached
    inference. Original visibility masking is applied afterwards in Gemma.
    """
    if tokens is None or token_mask is None:
        raise ValueError("Actual instruction tokens and masks are required")
    if prefix_length < tokens.shape[-1] or key_length < prefix_length or query_length < action_horizon:
        raise ValueError("Invalid instruction/action attention boundaries")
    content = token_mask & (tokens != 0) & (tokens != 1) & (tokens != 2) & (tokens != 108)
    key_mask = jnp.pad(content, ((0, 0), (prefix_length - tokens.shape[-1], key_length - prefix_length)))
    query_mask = jnp.arange(query_length) >= query_length - action_horizon
    return query_mask[None, :, None] & key_mask[:, None, :]


def make_instruction_attention_bias(
    tokens,
    token_mask,
    *,
    prefix_length: int,
    query_length: int,
    key_length: int,
    action_horizon: int,
    beta: float,
):
    """Bias action-to-content logits, retaining padding/format/state boundaries."""
    mask = make_instruction_attention_mask(
        tokens,
        token_mask,
        prefix_length=prefix_length,
        query_length=query_length,
        key_length=key_length,
        action_horizon=action_horizon,
    )
    return jnp.asarray(beta, jnp.float32) * mask


def paired_flow_matching_losses(
    velocity: at.Float[at.Array, "b ah ad"],
    velocity_alt: at.Float[at.Array, "b ah ad"],
    target_velocity: at.Float[at.Array, "b ah ad"],
    consistency_loss_weight: float,
    loss_mode: str = "symmetric_fm",
) -> tuple[at.Float[at.Array, "b ah"], dict[str, at.Float[at.Array, "b ah"]]]:
    """Combines shared-coordinate flow and prompt-consistency losses.

    In ``symmetric_fm`` mode, both prompt branches receive the same FM target.
    In ``teacher_consistency`` mode, only the canonical branch receives FM
    supervision. The paraphrase branch instead matches a stop-gradient canonical
    prediction, which isolates explicit invariance training from duplicated FM.
    """
    loss_fm = jnp.mean(jnp.square(velocity - target_velocity), axis=-1)
    loss_fm_alt = jnp.mean(jnp.square(velocity_alt - target_velocity), axis=-1)
    loss_consistency = jnp.mean(jnp.square(velocity - velocity_alt), axis=-1)
    if loss_mode == "symmetric_fm":
        loss_total = 0.5 * (loss_fm + loss_fm_alt) + consistency_loss_weight * loss_consistency
    elif loss_mode == "teacher_consistency":
        teacher_consistency = jnp.mean(jnp.square(jax.lax.stop_gradient(velocity) - velocity_alt), axis=-1)
        loss_total = loss_fm + consistency_loss_weight * teacher_consistency
    elif loss_mode == "canonical_fm":
        loss_total = loss_fm
    else:
        raise ValueError(f"Unsupported paired loss mode: {loss_mode}")
    return loss_total, {
        "loss_fm_original": loss_fm,
        "loss_fm_paraphrase": loss_fm_alt,
        "loss_consistency": loss_consistency,
        "loss_total": loss_total,
    }


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.paired_prompt_training = config.paired_prompt_training
        self.consistency_loss_weight = config.consistency_loss_weight
        self.paired_loss_mode = config.paired_loss_mode
        self.verified_pair_training = config.verified_pair_training
        self.verified_triplet_training = config.verified_triplet_training
        self.differential_loss_weight = config.differential_loss_weight
        self.semantic_rank = config.semantic_rank
        self.semantic_preserve_prompt = config.semantic_preserve_prompt
        self.semantic_residual_scale = config.semantic_residual_scale
        self.instruction_attention_bias = config.instruction_attention_bias
        self.language_cross_attention = config.language_cross_attention
        self.visual_query_count = config.visual_query_count
        self.visual_query_scale = config.visual_query_scale
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
                language_cross_attention=config.language_cross_attention,
                language_cross_attention_gate=config.language_cross_attention_gate,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        if self.semantic_rank:
            self.semantic_language_proj = nnx.Linear(config.semantic_feature_dim, self.semantic_rank, rngs=rngs)
            self.semantic_basis_head = nnx.Linear(
                action_expert_config.width,
                config.action_dim * self.semantic_rank,
                kernel_init=nnx.initializers.zeros_init(),
                bias_init=nnx.initializers.zeros_init(),
                rngs=rngs,
            )

        if self.visual_query_count:
            from openpi.models.visual_query import VisualQueryAdapter

            # Allocate AFTER all original parameters to preserve their RNG draws.
            self.visual_query = VisualQueryAdapter(
                paligemma_config.width,
                action_expert_config.width,
                count=config.visual_query_count,
                width=config.visual_query_width,
                heads=config.visual_query_heads,
                layers=config.visual_query_layers,
                condition_on_text=config.visual_query_condition_on_text,
                rngs=rngs,
            )

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None or self.semantic_rank:
            if self.semantic_rank and not self.semantic_preserve_prompt:
                # Fixed PaliGemma encoding of "perform the task\n" (BOS included).
                # Ignore supplied token IDs AND lengths: task text must not leak
                # through embeddings, padding masks, or downstream RoPE positions.
                neutral_ids = jnp.broadcast_to(jnp.array([2, 34688, 573, 6911, 108]), (obs.state.shape[0], 5))
                tokenized_inputs = self.PaliGemma.llm(neutral_ids, method="embed")
                text_mask = jnp.ones(neutral_ids.shape, dtype=jnp.bool_)
            else:
                tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
                text_mask = obs.tokenized_prompt_mask
            tokens.append(tokenized_inputs)
            input_mask.append(text_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        loss, _ = self.compute_loss_with_metrics(rng, observation, actions, train=train)
        return loss

    def _predict_velocity(
        self,
        observation: _model.Observation,
        x_t: _model.Actions,
        time: at.Float[at.Array, " b"],
    ) -> _model.Actions:
        """Predicts the flow velocity at an already constructed flow coordinate."""
        hidden = self._predict_action_hidden(observation, x_t, time)
        return self._velocity_from_hidden(hidden, observation.semantic_features)

    def _predict_action_hidden(self, observation, x_t, time):
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        visual_memory = self._visual_query_memory(observation, prefix_tokens, prefix_mask)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
            attention_bias=self._instruction_bias(
                observation, prefix_tokens.shape[1], input_mask.shape[1], input_mask.shape[1]
            ),
            language_attention_mask=self._language_attention_mask(
                observation, prefix_tokens.shape[1], input_mask.shape[1], input_mask.shape[1]
            ),
        )
        return self._apply_visual_query(suffix_out[:, -self.action_horizon :], visual_memory)

    def _visual_query_memory(self, observation, prefix_tokens, prefix_mask):
        if not self.visual_query_count or self.visual_query_scale == 0:
            return None
        if observation.tokenized_prompt is None or observation.tokenized_prompt_mask is None:
            raise ValueError("Visual query requires the actual prompt and its mask")
        length = observation.tokenized_prompt.shape[1]
        n_visual = prefix_tokens.shape[1] - length
        cameras = len(observation.images)
        if length < 1 or n_visual < 1 or n_visual % cameras:
            raise ValueError("Invalid visual/text prefix boundary")
        b, _, width = prefix_tokens.shape
        tokens = observation.tokenized_prompt
        content = observation.tokenized_prompt_mask & (tokens != 0) & (tokens != 1) & (tokens != 2) & (tokens != 108)
        return self.visual_query.encode(
            prefix_tokens[:, :n_visual].reshape(b, cameras, n_visual // cameras, width),
            prefix_mask[:, :n_visual].reshape(b, cameras, n_visual // cameras),
            prefix_tokens[:, n_visual:],
            content,
            camera_ids=tuple(_model.IMAGE_KEYS.index(name) for name in observation.images),
        )

    def _apply_visual_query(self, hidden, memory):
        if memory is None:
            return hidden
        return hidden + self.visual_query_scale * self.visual_query.residual(hidden, *memory)

    def _instruction_bias(self, observation, prefix_length, query_length, key_length):
        if self.instruction_attention_bias == 0:
            return None
        if self.semantic_rank and not self.semantic_preserve_prompt:
            raise ValueError("Instruction intervention requires the actual language prefix")
        return make_instruction_attention_bias(
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            prefix_length=prefix_length,
            query_length=query_length,
            key_length=key_length,
            action_horizon=self.action_horizon,
            beta=self.instruction_attention_bias,
        )

    def _language_attention_mask(self, observation, prefix_length, query_length, key_length):
        if not self.language_cross_attention:
            return None
        if self.semantic_rank and not self.semantic_preserve_prompt:
            raise ValueError("Language cross-attention requires the actual language prefix")
        return make_instruction_attention_mask(
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            prefix_length=prefix_length,
            query_length=query_length,
            key_length=key_length,
            action_horizon=self.action_horizon,
        )

    def _semantic_code(self, features):
        if features is None:
            raise ValueError("Semantic-interface Pi0 requires frozen semantic_features")
        code = self.semantic_language_proj(features).astype(jnp.float32)
        return code / jnp.maximum(jnp.linalg.norm(code, axis=-1, keepdims=True), 1e-6)

    def _velocity_components(self, hidden):
        base = self.action_out_proj(hidden)
        basis = self.semantic_basis_head(hidden).reshape(*hidden.shape[:-1], self.action_dim, self.semantic_rank)
        return base, basis

    def _velocity_from_hidden(self, hidden, semantic_features=None):
        if not self.semantic_rank or self.semantic_residual_scale == 0:
            return self.action_out_proj(hidden)
        base, basis = self._velocity_components(hidden)
        return base + self.semantic_residual_scale * jnp.einsum(
            "bhdr,br->bhd", basis, self._semantic_code(semantic_features)
        )

    def _make_paired_observation(self, observation: _model.Observation) -> _model.Observation:
        if observation.tokenized_prompt_alt is None or observation.tokenized_prompt_alt_mask is None:
            raise ValueError(
                "paired_prompt_training requires tokenized_prompt_alt and tokenized_prompt_alt_mask in each batch"
            )
        if observation.tokenized_prompt is None or observation.tokenized_prompt_mask is None:
            raise ValueError("paired_prompt_training requires the canonical tokenized prompt")
        if self.semantic_rank and (observation.semantic_features is None or observation.semantic_features_alt is None):
            raise ValueError("Paired semantic training requires both frozen text feature arrays")

        # The first B elements are canonical and the second B are paraphrases. Images
        # are duplicated only after preprocessing, so both language branches see the
        # exact same image augmentation as well as the same state.
        return _model.Observation(
            images={key: jnp.concatenate([value, value], axis=0) for key, value in observation.images.items()},
            image_masks={
                key: jnp.concatenate([value, value], axis=0) for key, value in observation.image_masks.items()
            },
            state=jnp.concatenate([observation.state, observation.state], axis=0),
            tokenized_prompt=jnp.concatenate([observation.tokenized_prompt, observation.tokenized_prompt_alt], axis=0),
            tokenized_prompt_mask=jnp.concatenate(
                [observation.tokenized_prompt_mask, observation.tokenized_prompt_alt_mask], axis=0
            ),
            semantic_features=(
                jnp.concatenate([observation.semantic_features, observation.semantic_features_alt], axis=0)
                if self.semantic_rank
                else None
            ),
        )

    @override
    def compute_loss_with_metrics(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> tuple[at.Float[at.Array, "*b ah"], dict[str, at.Array]]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        if self.verified_pair_training:
            from openpi.models.verified_flow import verified_flow_losses

            if observation.paired_actions is None or observation.pair_is_negative is None:
                raise ValueError("Verified pair labels are missing")
            alt = observation.paired_actions
            paired = self._make_paired_observation(observation)
            x_alt = time_expanded * noise + (1 - time_expanded) * alt
            if self.verified_triplet_training:
                from openpi.models.verified_flow import verified_triplet_losses

                if observation.tokenized_prompt_third is None or observation.tokenized_prompt_third_mask is None:
                    raise ValueError("Verified triplet third prompt is missing")
                third = jax.tree.map(lambda x: x[: actions.shape[0]], paired).replace(
                    tokenized_prompt=observation.tokenized_prompt_third,
                    tokenized_prompt_mask=observation.tokenized_prompt_third_mask,
                )
                tripled = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), paired, third)
                # Rematerialize these extra passes to fit the same logical batch
                # on two 24GB GPUs; this changes compute cost, not the objective.
                predict = jax.checkpoint(self._predict_velocity)
                v1, v2, v3 = jnp.split(
                    predict(
                        tripled,
                        jnp.concatenate([x_t, x_t, x_alt]),
                        jnp.concatenate([time, time, time]),
                    ),
                    3,
                )
                endpoint_pair = self._make_paired_observation(
                    observation.replace(
                        tokenized_prompt_alt=observation.tokenized_prompt_third,
                        tokenized_prompt_alt_mask=observation.tokenized_prompt_third_mask,
                    )
                )
                end1, end3 = jnp.split(
                    predict(
                        endpoint_pair,
                        jnp.concatenate([noise, noise]),
                        jnp.ones((2 * actions.shape[0],)),
                    ),
                    2,
                )
                return verified_triplet_losses(
                    v1,
                    v2,
                    v3,
                    u_t,
                    noise - alt,
                    end1,
                    end3,
                    observation.pair_is_negative,
                    self.consistency_loss_weight,
                    self.differential_loss_weight,
                )
            velocity = self._predict_velocity(paired, jnp.concatenate([x_t, x_alt]), jnp.concatenate([time, time]))
            v, v_alt = jnp.split(velocity, 2)
            # Extra same-coordinate endpoint pass only for R2. Random-time FM is
            # retained for both branches. The endpoint auxiliary is NOT an ODE rollout.
            if self.differential_loss_weight:
                endpoint = self._predict_velocity(
                    paired, jnp.concatenate([noise, noise]), jnp.ones((2 * actions.shape[0],))
                )
                end, end_alt = jnp.split(endpoint, 2)
            else:
                end, end_alt = jnp.zeros_like(v), jnp.zeros_like(v_alt)
            return verified_flow_losses(
                v,
                v_alt,
                u_t,
                noise - alt,
                end,
                end_alt,
                observation.pair_is_negative,
                self.consistency_loss_weight,
                self.differential_loss_weight,
            )

        if self.semantic_rank:
            if self.semantic_preserve_prompt and self.paired_prompt_training:
                paired = self._make_paired_observation(observation)
                hidden = self._predict_action_hidden(paired, jnp.concatenate([x_t, x_t]), jnp.concatenate([time, time]))
                base, basis = self._velocity_components(hidden)
                code = self._semantic_code(paired.semantic_features)
                residual = self.semantic_residual_scale * jnp.einsum("bhdr,br->bhd", basis, code)
                velocity, velocity_alt = jnp.split(base + residual, 2, axis=0)
                loss, metrics = paired_flow_matching_losses(
                    velocity, velocity_alt, u_t, self.consistency_loss_weight, self.paired_loss_mode
                )
                code, code_alt = jnp.split(code, 2, axis=0)
                base, base_alt = jnp.split(base, 2, axis=0)
                metrics.update(
                    {
                        "semantic/code_distance": jnp.mean(jnp.square(code - code_alt)),
                        "semantic/base_consistency": jnp.mean(jnp.square(base - base_alt)),
                        "semantic/base_rms": jnp.sqrt(jnp.mean(jnp.square(base))),
                        "semantic/residual_rms": jnp.sqrt(jnp.mean(jnp.square(residual))),
                        "semantic/basis_rms": jnp.sqrt(jnp.mean(jnp.square(basis))),
                    }
                )
                return loss, metrics
            hidden = self._predict_action_hidden(observation, x_t, time)
            base, basis = self._velocity_components(hidden)
            code = self._semantic_code(observation.semantic_features)
            residual = self.semantic_residual_scale * jnp.einsum("bhdr,br->bhd", basis, code)
            velocity = base + residual
            if self.paired_prompt_training:
                code_alt = self._semantic_code(observation.semantic_features_alt)
                velocity_alt = base + self.semantic_residual_scale * jnp.einsum("bhdr,br->bhd", basis, code_alt)
                loss, metrics = paired_flow_matching_losses(
                    velocity, velocity_alt, u_t, self.consistency_loss_weight, self.paired_loss_mode
                )
                metrics["semantic/code_distance"] = jnp.mean(jnp.square(code - code_alt))
            else:
                loss = jnp.mean(jnp.square(velocity - u_t), axis=-1)
                metrics = {"loss_fm_original": loss, "loss_total": loss}
            metrics.update(
                {
                    "semantic/base_rms": jnp.sqrt(jnp.mean(jnp.square(base))),
                    "semantic/residual_rms": jnp.sqrt(jnp.mean(jnp.square(residual))),
                    "semantic/basis_rms": jnp.sqrt(jnp.mean(jnp.square(basis))),
                }
            )
            return loss, metrics

        if not self.paired_prompt_training:
            v_t = self._predict_velocity(observation, x_t, time)
            loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
            return loss, {"loss_fm_original": loss, "loss_total": loss}

        paired_observation = self._make_paired_observation(observation)
        paired_x_t = jnp.concatenate([x_t, x_t], axis=0)
        paired_time = jnp.concatenate([time, time], axis=0)
        paired_velocity = self._predict_velocity(paired_observation, paired_x_t, paired_time)
        v_t, v_t_alt = jnp.split(paired_velocity, 2, axis=0)
        return paired_flow_matching_losses(
            v_t,
            v_t_alt,
            u_t,
            self.consistency_loss_weight,
            self.paired_loss_mode,
        )

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        # This branch depends on observation/text, not on noisy actions or flow
        # time. Cache once; only its final action readout runs at each Euler step.
        visual_memory = self._visual_query_memory(observation, prefix_tokens, prefix_mask)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
                attention_bias=self._instruction_bias(
                    observation, prefix_tokens.shape[1], suffix_tokens.shape[1], full_attn_mask.shape[-1]
                ),
                language_attention_mask=self._language_attention_mask(
                    observation, prefix_tokens.shape[1], suffix_tokens.shape[1], full_attn_mask.shape[-1]
                ),
            )
            assert prefix_out is None
            hidden = self._apply_visual_query(suffix_out[:, -self.action_horizon :], visual_memory)
            v_t = self._velocity_from_hidden(hidden, observation.semantic_features)

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
