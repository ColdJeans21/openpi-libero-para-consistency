# ruff: noqa: SLF001
import dataclasses

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import pi0
from openpi.models import pi0_config
from openpi.models.semantic_interface_test import TinyVision
from openpi.models.visual_query import VisualQueryAdapter
from openpi.shared import nnx_utils
from openpi.training import config as training_config
from openpi.training import weight_loaders


def small_adapter(*, conditioned=True):
    return VisualQueryAdapter(
        16, 32, count=4, width=16, heads=4, layers=1, condition_on_text=conditioned, rngs=nnx.Rngs(0)
    )


def inputs():
    vision = jax.random.normal(jax.random.key(1), (2, 3, 4, 16))
    text = jax.random.normal(jax.random.key(2), (2, 6, 16))
    return vision, jnp.ones((2, 3, 4), bool), text, jnp.ones((2, 6), bool)


def test_memory_reads_both_image_and_ordered_text():
    model = small_adapter()
    vision, vm, text, tm = inputs()
    memory, _ = model.encode(vision, vm, text, tm, camera_ids=(0, 1, 2))
    reordered, _ = model.encode(vision, vm, text[:, ::-1], tm, camera_ids=(0, 1, 2))
    changed_image, _ = model.encode(vision[:, :, ::-1], vm, text, tm, camera_ids=(0, 1, 2))
    assert not np.allclose(memory, reordered)
    assert not np.allclose(memory, changed_image)


def test_unconditioned_memory_has_no_text_or_mask_leak():
    model = small_adapter(conditioned=False)
    vision, vm, text, tm = inputs()
    a, _ = model.encode(vision, vm, text, tm, camera_ids=(0, 1, 2))
    b, _ = model.encode(vision, vm, text * 500, jnp.zeros_like(tm), camera_ids=(0, 1, 2))
    np.testing.assert_array_equal(a, b)
    c, _ = model.encode(vision * -1, vm, text, tm, camera_ids=(0, 1, 2))
    assert not np.allclose(a, c)
    original = nnx.state(small_adapter(), nnx.Param).flat_state()
    control = nnx.state(model, nnx.Param).flat_state()
    assert original.keys() == control.keys()
    for path in original:
        np.testing.assert_array_equal(original[path].value, control[path].value)


def test_masked_views_and_text_do_not_leak_or_generate_nan():
    model = small_adapter()
    vision, vm, text, tm = inputs()
    vm = vm.at[:, 2].set(False)
    tm = tm.at[:, -2:].set(False)
    a, _ = model.encode(vision, vm, text, tm, camera_ids=(0, 1, 2))
    b, _ = model.encode(vision.at[:, 2].set(jnp.nan), vm, text.at[:, -2:].set(jnp.nan), tm, camera_ids=(0, 1, 2))
    np.testing.assert_array_equal(a, b)
    model.output_proj.kernel.value = jnp.ones_like(model.output_proj.kernel.value)
    model.output_proj.bias.value = jnp.ones_like(model.output_proj.bias.value)
    model.blocks.block_0.visual_attention.out.bias.value = jnp.ones((16,))
    memory, valid = model.encode(vision, jnp.zeros_like(vm), text, jnp.zeros_like(tm), camera_ids=(0, 1, 2))
    np.testing.assert_array_equal(memory, jnp.zeros_like(memory))
    np.testing.assert_array_equal(model.residual(jnp.ones((2, 3, 32)), memory, valid), jnp.zeros((2, 3, 32)))


@pytest.fixture
def models(monkeypatch):
    monkeypatch.setattr(pi0._siglip, "Module", lambda **kwargs: TinyVision())
    base_config = pi0_config.Pi0Config(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        action_dim=7,
        action_horizon=2,
        max_token_len=6,
        paired_prompt_training=True,
    )
    cfg = dataclasses.replace(base_config, visual_query_count=4, visual_query_width=16)
    base, model = base_config.create(jax.random.key(0)), cfg.create(jax.random.key(0))
    obs = dataclasses.replace(
        cfg.fake_obs(),
        tokenized_prompt=jnp.array([[2, 10, 20, 30, 108, 0]]),
        tokenized_prompt_mask=jnp.array([[True, True, True, True, True, False]]),
        tokenized_prompt_alt=jnp.array([[2, 30, 40, 50, 108, 0]]),
        tokenized_prompt_alt_mask=jnp.array([[True, True, True, True, True, False]]),
    )
    return cfg, base, model, obs


def activate(model):
    model.visual_query.output_proj.kernel.value = (
        jax.random.normal(jax.random.key(99), model.visual_query.output_proj.kernel.shape) * 0.03
    )


def test_initialization_preserves_parameters_prefix_fm_and_sampling(models):
    cfg, base, model, obs = models
    original, updated = nnx.state(base, nnx.Param).flat_state(), nnx.state(model, nnx.Param).flat_state()
    for path in original:
        np.testing.assert_array_equal(original[path].value, updated[path].value)
    for a, b in zip(base.embed_prefix(obs), model.embed_prefix(obs), strict=True):
        np.testing.assert_array_equal(a, b)
    key, actions = jax.random.key(4), cfg.fake_act()
    np.testing.assert_array_equal(base.compute_loss(key, obs, actions), model.compute_loss(key, obs, actions))
    np.testing.assert_array_equal(
        base.sample_actions(key, obs, noise=actions, num_steps=2),
        model.sample_actions(key, obs, noise=actions, num_steps=2),
    )


def test_cached_sampling_matches_uncached_flow_after_activation(models, monkeypatch):
    cfg, base, model, obs = models
    activate(model)
    noise = jax.random.normal(jax.random.key(4), cfg.fake_act().shape)
    expected = noise
    for t in (1.0, 0.5):
        expected = expected - 0.5 * model._predict_velocity(obs, expected, jnp.array([t]))
    calls = []
    original = VisualQueryAdapter.encode

    def capture(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(VisualQueryAdapter, "encode", capture)
    actual = model.sample_actions(jax.random.key(5), obs, noise=noise, num_steps=2)
    assert len(calls) == 1
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    model.visual_query_scale = 0.0
    np.testing.assert_array_equal(
        model.sample_actions(jax.random.key(5), obs, noise=noise, num_steps=2),
        base.sample_actions(jax.random.key(5), obs, noise=noise, num_steps=2),
    )


@pytest.mark.parametrize("mode", ["symmetric_fm", "teacher_consistency", "verified_triplet"])
def test_optimizer_gradient_reaches_new_branch_in_each_loss(models, mode):
    cfg, _, model, obs = models
    model.consistency_loss_weight = 1.0 if mode != "symmetric_fm" else 0.0
    model.paired_loss_mode = "teacher_consistency" if mode == "teacher_consistency" else "symmetric_fm"
    if mode == "verified_triplet":
        model.verified_pair_training = model.verified_triplet_training = True
        model.differential_loss_weight = 0.1
        obs = dataclasses.replace(
            obs,
            paired_actions=cfg.fake_act() * -0.5,
            pair_is_negative=jnp.array([True]),
            tokenized_prompt_third=jnp.array([[2, 60, 70, 80, 108, 0]]),
            tokenized_prompt_third_mask=obs.tokenized_prompt_mask,
        )
    diff = nnx.DiffState(0, nnx_utils.PathRegex("visual_query/.*"))

    def loss(m):
        return m.compute_loss(jax.random.key(6), obs, cfg.fake_act()).mean()

    value, grads = nnx.value_and_grad(loss, argnums=diff)(model)
    assert jnp.isfinite(value)
    exit_grad = grads["visual_query"]["output_proj"]["kernel"].value
    assert jnp.linalg.norm(exit_grad) > 0
    model.visual_query.output_proj.kernel.value -= 0.01 * exit_grad
    value, grads = nnx.value_and_grad(loss, argnums=diff)(model)
    assert jnp.isfinite(value)
    assert jnp.linalg.norm(grads["visual_query"]["vision_proj"]["kernel"].value) > 0
    assert jnp.linalg.norm(grads["visual_query"]["text_proj"]["kernel"].value) > 0


def test_prefix_camera_ids_follow_names_not_iteration_position(models):
    _, _, model, obs = models
    prefix, mask, _ = model.embed_prefix(obs)
    a, valid = model._visual_query_memory(obs, prefix, mask)
    reverse = dataclasses.replace(obs, images=dict(reversed(list(obs.images.items()))))
    prefix, mask, _ = model.embed_prefix(reverse)
    b, valid_b = model._visual_query_memory(reverse, prefix, mask)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(valid, valid_b)


def test_base_checkpoint_merge_and_trained_roundtrip(models):
    cfg, base, model, obs = models
    params = nnx.state(model, nnx.Param).to_pure_dict()
    original = nnx.state(base, nnx.Param).to_pure_dict()
    merged = weight_loaders._merge_params(original, params, missing_regex=".*lora.*|visual_query/.*")
    loaded = cfg.load(merged)
    np.testing.assert_array_equal(
        model.compute_loss(jax.random.key(2), obs, cfg.fake_act()),
        loaded.compute_loss(jax.random.key(2), obs, cfg.fake_act()),
    )
    activate(model)
    restored = cfg.load(nnx.state(model, nnx.Param).to_pure_dict())
    np.testing.assert_array_equal(
        model.sample_actions(jax.random.key(1), obs, num_steps=1),
        restored.sample_actions(jax.random.key(1), obs, num_steps=1),
    )


@pytest.mark.parametrize(
    ("family", "reference"),
    [
        ("paired_fm", "pi0_libero_goal_lora_para_aug"),
        ("r3", "pi0_libero_goal_verified_r3"),
    ],
)
def test_matched_configs_and_trainable_scope(family, reference):
    base = training_config.get_config(reference)
    cfg = training_config.get_config(f"pi0_libero_goal_{family}_visual_query")
    control = training_config.get_config(f"pi0_libero_goal_{family}_visual_query_unconditioned")
    assert cfg.data == control.data == base.data
    assert cfg.model == dataclasses.replace(control.model, visual_query_condition_on_text=True)
    assert base.model == dataclasses.replace(cfg.model, visual_query_count=0)
    assert cfg.batch_size == base.batch_size == 4
    assert cfg.num_train_steps == base.num_train_steps == 30000
    assert cfg.seed == base.seed == 42
    shape = nnx.eval_shape(cfg.model.create, jax.random.key(0))
    trainable = nnx.state(shape, cfg.trainable_filter).flat_state()
    all_adapter = {p for p in nnx.state(shape, nnx.Param).flat_state() if p[0] == "visual_query"}
    assert all_adapter
    assert all_adapter <= trainable.keys()
    assert any(p[:2] == ("PaliGemma", "img") for p in trainable)


@pytest.mark.parametrize(
    "overrides",
    [
        {"visual_query_count": -1},
        {"visual_query_width": 15},
        {"visual_query_heads": 0},
        {"visual_query_scale": float("nan")},
        {"visual_query_count": 4, "pi05": True},
        {"visual_query_count": 4, "language_cross_attention": True},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError, match="[Vv]isual query|visual_query"):
        pi0_config.Pi0Config(**overrides)
