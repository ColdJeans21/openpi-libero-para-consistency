"""Small instruction-conditioned visual readout, without changing the original prefix.

Text conditions query/key attention; the resulting memory contains visual values
only. It is computed once per observation during sampling, then read by each
flow step's action hidden states. This is inspired by instruction-aware querying,
not an implementation or checkpoint of BLIP-2/InstructBLIP.
"""

import math

from flax import nnx
import jax
import jax.numpy as jnp


def position_encoding(length, width):
    """Fixed absolute positions; token permutations are not a bag of words."""
    position = jnp.arange(length, dtype=jnp.float32)[:, None]
    frequency = jnp.exp(-math.log(10000.0) * jnp.arange(width // 2) / max(width // 2 - 1, 1))
    angle = position * frequency[None, :]
    return jnp.concatenate([jnp.sin(angle), jnp.cos(angle)], axis=-1)


class MaskedAttention(nnx.Module):
    def __init__(self, width, heads, *, rngs):
        self.heads = heads
        # Keep explicit zero-initialized biases: the repository checkpoint
        # loader expects the full NNX state, including every Linear bias.
        self.q = nnx.Linear(width, width, rngs=rngs)
        self.k = nnx.Linear(width, width, rngs=rngs)
        self.v = nnx.Linear(width, width, rngs=rngs)
        self.out = nnx.Linear(width, width, rngs=rngs)

    def __call__(self, queries, keys, mask):
        # Mask values as well as scores. Missing views/text cannot contaminate
        # the computation even if their padded features contain nonfinite data.
        keys = jnp.where(mask[..., None], keys, 0)
        b, n, width = queries.shape
        depth = width // self.heads
        q = self.q(queries).reshape(b, n, self.heads, depth)
        k = self.k(keys).reshape(b, keys.shape[1], self.heads, depth)
        v = self.v(keys).reshape(b, keys.shape[1], self.heads, depth)
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(depth)
        weights = jax.nn.softmax(jnp.where(mask[:, None, None, :], logits, -1e30), axis=-1)
        weights = jnp.where(mask[:, None, None, :], weights, 0)
        values = jnp.einsum("bhqk,bkhd->bqhd", weights, v).reshape(b, n, width)
        output = self.out(values)
        return jnp.where(jnp.any(mask, axis=-1)[:, None, None], output, 0)


class QueryBlock(nnx.Module):
    def __init__(self, width, heads, *, rngs):
        self.query_norm = nnx.LayerNorm(width, rngs=rngs)
        self.text_attention = MaskedAttention(width, heads, rngs=rngs)
        self.visual_attention = MaskedAttention(width, heads, rngs=rngs)
        self.mlp_norm = nnx.LayerNorm(width, rngs=rngs)
        self.mlp_in = nnx.Linear(width, 2 * width, rngs=rngs)
        self.mlp_out = nnx.Linear(2 * width, width, rngs=rngs)

    def __call__(self, queries, text, text_mask, vision, vision_mask):
        queries = queries + self.text_attention(self.query_norm(queries), text, text_mask)
        queries = queries + self.mlp_out(jax.nn.gelu(self.mlp_in(self.mlp_norm(queries))))
        visual_values = self.visual_attention(self.query_norm(queries), vision, vision_mask)
        # Query residuals may contain language, but final memory is visual-only.
        return queries + visual_values, visual_values


class VisualQueryAdapter(nnx.Module):
    def __init__(self, input_width, action_width, *, count, width, heads, layers, condition_on_text, rngs):
        self.count = count
        self.width = width
        self.condition_on_text = condition_on_text
        self.queries = nnx.Param(jax.random.normal(rngs.params(), (count, width)) * 0.02)
        self.camera_embedding = nnx.Param(jax.random.normal(rngs.params(), (3, width)) * 0.02)
        self.vision_proj = nnx.Linear(input_width, width, rngs=rngs)
        self.text_proj = nnx.Linear(input_width, width, rngs=rngs)
        self.vision_norm = nnx.LayerNorm(width, rngs=rngs)
        self.text_norm = nnx.LayerNorm(width, rngs=rngs)
        self.text_attention = MaskedAttention(width, heads, rngs=rngs)
        # CheckpointWeightLoader flattens paths with '/'; integer list keys are
        # incompatible with that loader, so use named modules throughout.
        self.blocks = nnx.Dict(**{f"block_{i}": QueryBlock(width, heads, rngs=rngs) for i in range(layers)})
        self.action_proj = nnx.Linear(action_width, width, rngs=rngs)
        self.action_norm = nnx.LayerNorm(width, rngs=rngs)
        self.memory_norm = nnx.LayerNorm(width, rngs=rngs)
        self.action_attention = MaskedAttention(width, heads, rngs=rngs)
        # Only the residual exit is zero; upstream modules are nonzero so the
        # exit receives a gradient immediately, followed by upstream gradients.
        self.output_proj = nnx.Linear(
            width, action_width, kernel_init=nnx.initializers.zeros_init(), rngs=rngs
        )

    def encode(self, vision, vision_mask, text, text_mask, *, camera_ids):
        b, cameras, patches, _ = vision.shape
        side = math.isqrt(patches)
        if side * side != patches or len(camera_ids) != cameras:
            raise ValueError("Visual query requires square patch grids and one ID per camera")
        vision = jnp.where(vision_mask[..., None], vision, 0).astype(jnp.float32)
        vision = self.vision_proj(vision)
        positions = position_encoding(side, self.width // 2)
        grid = jnp.concatenate(
            [
                jnp.broadcast_to(positions[:, None, :], (side, side, self.width // 2)),
                jnp.broadcast_to(positions[None, :, :], (side, side, self.width // 2)),
            ],
            axis=-1,
        ).reshape(patches, self.width)
        vision = vision + grid[None, None] + self.camera_embedding.value[jnp.array(camera_ids)][None, :, None]
        vision = self.vision_norm(vision.reshape(b, cameras * patches, self.width))
        vision_mask = vision_mask.reshape(b, cameras * patches)

        # The parameter-matched ablation masks text BEFORE projection: neither
        # embeddings, their order, nor the prompt mask leak into the new memory.
        if not self.condition_on_text:
            text_mask = jnp.zeros_like(text_mask)
        text = jnp.where(text_mask[..., None], text, 0).astype(jnp.float32)
        text = self.text_proj(text) + position_encoding(text.shape[1], self.width)[None]
        text = self.text_norm(text)
        text = text + self.text_attention(text, text, text_mask)
        queries = jnp.broadcast_to(self.queries.value, (b, self.count, self.width))
        for block in self.blocks.values():
            queries, memory = block(queries, text, text_mask, vision, vision_mask)
        valid = jnp.any(vision_mask, axis=-1)
        return memory, valid

    def residual(self, hidden, memory, valid):
        query = self.action_norm(self.action_proj(hidden.astype(jnp.float32)))
        mask = jnp.broadcast_to(valid[:, None], memory.shape[:2])
        selected = self.action_attention(query, self.memory_norm(memory), mask)
        result = self.output_proj(selected)
        return jnp.where(valid[:, None, None], result, 0).astype(hidden.dtype)
