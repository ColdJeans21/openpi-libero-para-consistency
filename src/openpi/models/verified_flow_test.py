import jax
import jax.numpy as jnp
import numpy as np

from openpi.models.verified_flow import verified_flow_losses


def test_correct_targets_zero_and_wrong_shared_offset_is_anchored():
    u = jnp.ones((2, 3, 7))
    alt = u.at[1].set(3.0)
    negative = jnp.array([False, True])
    loss, _ = verified_flow_losses(u, alt, u, alt, u, alt, negative, 1.0, 0.1)
    np.testing.assert_allclose(loss, 0.0)
    loss, metrics = verified_flow_losses(u + 2, alt + 2, u, alt, u + 2, alt + 2, negative, 1.0, 0.1)
    np.testing.assert_allclose(metrics["loss_differential_negative"], 0.0)
    np.testing.assert_allclose(loss, 4.0)


def test_auxiliary_gradients_stop_on_anchor_and_mask_other_edge():
    x = jnp.ones((2, 3, 7))
    negative = jnp.array([False, True])

    def auxiliary(v, other, ep, ep_other):
        _, m = verified_flow_losses(v, other, x, 2 * x, ep, ep_other, negative, 1.0, 0.1)
        return jnp.mean(m["loss_teacher_positive"] + m["loss_differential_negative"])

    g0, g1, g2, g3 = jax.grad(auxiliary, argnums=(0, 1, 2, 3))(x, 3 * x, x, 4 * x)
    np.testing.assert_allclose(g0, 0.0)
    np.testing.assert_allclose(g2, 0.0)
    np.testing.assert_allclose(g1[1], 0.0)
    np.testing.assert_allclose(g3[0], 0.0)
    assert jnp.linalg.norm(g1[0]) > 0
    assert jnp.linalg.norm(g3[1]) > 0


def test_endpoint_sign_and_coordinate_identity():
    a, b, eps = jnp.ones((1, 2, 7)), jnp.full((1, 2, 7), 3.0), jnp.full((1, 2, 7), 0.5)
    u, ub = eps - a, eps - b
    np.testing.assert_allclose(ub - u, a - b)
    # Only tau=1 removes the action label from x_tau.
    assert not jnp.allclose(0.5 * eps + 0.5 * a, 0.5 * eps + 0.5 * b)
    loss, _ = verified_flow_losses(u, ub, u, ub, u, ub, jnp.array([True]), 1.0, 0.1)
    np.testing.assert_allclose(loss, 0.0)


def test_model_forward_uses_two_paths_for_fm_and_same_endpoint_for_diff(monkeypatch):
    from openpi.models import model as observation_model
    from openpi.models.pi0 import Pi0
    from openpi.models.pi0_config import Pi0Config

    c = Pi0Config(action_horizon=2, paired_prompt_training=True, verified_pair_training=True)
    obs = c.fake_obs(2)
    actions = jnp.ones((2, 2, 32))
    alt = actions.at[1].set(3.0)
    obs = obs.replace(paired_actions=alt, pair_is_negative=jnp.array([False, True]))
    monkeypatch.setattr(observation_model, "preprocess_observation", lambda _rng, o, **_kw: o)

    class Probe:
        verified_pair_training = True
        verified_triplet_training = False
        differential_loss_weight = 0.1
        consistency_loss_weight = 1.0
        semantic_rank = 0
        _make_paired_observation = Pi0._make_paired_observation  # noqa: SLF001

        def __init__(self):
            self.calls = []

        def _predict_velocity(self, paired, x, time):
            self.calls.append((paired, x, time))
            return jnp.zeros_like(x)

    probe = Probe()
    loss, _ = Pi0.compute_loss_with_metrics(probe, jax.random.key(12), obs, actions)
    assert loss.shape == (2, 2)
    assert len(probe.calls) == 2
    _, x, t = probe.calls[0]
    np.testing.assert_allclose(x[:2] - x[2:], (1 - t[:2, None, None]) * (actions - alt), atol=1e-6)
    _, endpoint, t1 = probe.calls[1]
    np.testing.assert_array_equal(endpoint[:2], endpoint[2:])
    np.testing.assert_array_equal(t1, 1.0)
    assert probe.calls[0][0].state.shape[0] == 4


def test_triplet_has_no_fm2_no_half_and_masked_negative_gradients():
    from openpi.models.verified_flow import verified_triplet_losses

    z = jnp.zeros((8, 2, 7))
    mask = jnp.arange(8) == 7

    # With auxiliaries off, v2 cannot change the objective. FM1=1,
    # FM3=4 only for the single verified triplet => batch mean 1.5.
    def total(v1, v2, v3):
        loss, _ = verified_triplet_losses(v1, v2, v3, z, z, z, z, mask, 0.0, 0.0)
        return loss.mean()

    np.testing.assert_allclose(total(z + 1, z + 999, z + 2), 1.5)
    g1, g2, g3 = jax.grad(total, argnums=(0, 1, 2))(z + 1, z + 999, z + 2)
    assert jnp.linalg.norm(g1) > 0
    np.testing.assert_array_equal(g2, 0)
    np.testing.assert_array_equal(g3[:7], 0)
    assert jnp.linalg.norm(g3[7]) > 0


def test_triplet_teacher_all_samples_and_differential_stop_gradient():
    from openpi.models.verified_flow import verified_triplet_losses

    x = jnp.ones((2, 3, 7))
    mask = jnp.array([False, True])

    def auxiliary(v1, v2, e1, e3):
        _, m = verified_triplet_losses(v1, v2, x, x, 3 * x, e1, e3, mask, 1.0, 0.1)
        return (m["loss_teacher_positive"] + m["loss_differential_negative"]).mean()

    g1, g2, ge1, ge3 = jax.grad(auxiliary, argnums=(0, 1, 2, 3))(x, 2 * x, x, 5 * x)
    np.testing.assert_array_equal(g1, 0)
    np.testing.assert_array_equal(ge1, 0)
    assert jnp.linalg.norm(g2[0]) > 0
    assert jnp.linalg.norm(g2[1]) > 0
    np.testing.assert_array_equal(ge3[0], 0)
    assert jnp.linalg.norm(ge3[1]) > 0
    _, m = verified_triplet_losses(x, x, 3 * x, x, 3 * x, x, 3 * x, mask, 1.0, 0.1)
    np.testing.assert_array_equal(m["loss_total"], 0)


def test_triplet_model_routes_synonym_and_negative_flow_coordinates(monkeypatch):
    from openpi.models import model as observation_model
    from openpi.models.pi0 import Pi0
    from openpi.models.pi0_config import Pi0Config

    c = Pi0Config(
        action_horizon=2, paired_prompt_training=True, verified_pair_training=True, verified_triplet_training=True
    )
    obs = c.fake_obs(2)
    actions = jnp.ones((2, 2, 32))
    other = actions.at[1].set(3.0)
    obs = obs.replace(
        paired_actions=other,
        pair_is_negative=jnp.array([False, True]),
        tokenized_prompt=jnp.ones_like(obs.tokenized_prompt),
        tokenized_prompt_alt=jnp.full_like(obs.tokenized_prompt_alt, 2),
        tokenized_prompt_third=jnp.full_like(obs.tokenized_prompt_third, 3),
    )
    monkeypatch.setattr(observation_model, "preprocess_observation", lambda _rng, o, **_kw: o)
    # This routing probe records arrays; rematerialization/NNX gradient compatibility
    # is tested separately with a real tiny model, rather than side effects in JAX.
    monkeypatch.setattr(jax, "checkpoint", lambda fn: fn)

    class Probe:
        verified_pair_training = True
        verified_triplet_training = True
        differential_loss_weight = 0.1
        consistency_loss_weight = 1.0
        semantic_rank = 0
        _make_paired_observation = Pi0._make_paired_observation  # noqa: SLF001

        def __init__(self):
            self.calls = []

        def _predict_velocity(self, obs, x, time):
            self.calls.append((obs, x, time))
            return jnp.zeros_like(x)

    p = Probe()
    loss, _ = Pi0.compute_loss_with_metrics(p, jax.random.key(12), obs, actions)
    assert loss.shape == (2, 2)
    assert len(p.calls) == 2
    tripled, x, t = p.calls[0]
    np.testing.assert_array_equal(tripled.tokenized_prompt[:, 0], [1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(x[:2], x[2:4])
    np.testing.assert_allclose(x[:2] - x[4:], (1 - t[:2, None, None]) * (actions - other), atol=1e-6)
    endpoint_obs, endpoint, t1 = p.calls[1]
    np.testing.assert_array_equal(endpoint_obs.tokenized_prompt[:, 0], [1, 1, 3, 3])
    np.testing.assert_array_equal(endpoint[:2], endpoint[2:])
    np.testing.assert_array_equal(t1, 1.0)


def test_triplet_real_nnx_rematerialized_gradient(monkeypatch):
    from flax import nnx

    from openpi.models import pi0
    from openpi.models.pi0_config import Pi0Config
    from openpi.models.semantic_interface_test import TinyVision

    monkeypatch.setattr(pi0._siglip, "Module", lambda **kwargs: TinyVision())  # noqa: SLF001
    c = Pi0Config(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        action_dim=7,
        action_horizon=2,
        max_token_len=4,
        paired_prompt_training=True,
        verified_pair_training=True,
        verified_triplet_training=True,
        consistency_loss_weight=1.0,
        differential_loss_weight=0.1,
    )
    model = c.create(jax.random.key(0))
    obs = c.fake_obs(1).replace(pair_is_negative=jnp.array([True]), paired_actions=jnp.ones((1, 2, 7)))
    actions = jnp.zeros((1, 2, 7))

    def objective(m):
        return m.compute_loss_with_metrics(jax.random.key(2), obs, actions)[0].mean()

    loss, grad = nnx.value_and_grad(objective)(model)
    assert jnp.isfinite(loss)
    assert all(jnp.isfinite(x).all() for x in jax.tree.leaves(grad))
    assert sum(float(jnp.square(x).sum()) for x in jax.tree.leaves(grad)) > 0
