"""R0/R1/R2 objectives. MSE uses all padded dimensions, matching historical FM.

Fixed mixture-frequency weighting is intentional: do not divide by the number
of negative examples in a batch (it varies, and is sometimes zero).
"""

import jax
import jax.numpy as jnp


def verified_flow_losses(v, v_alt, u, u_alt, endpoint, endpoint_alt, negative, teacher_weight, diff_weight):
    fm0 = jnp.mean(jnp.square(v - u), axis=-1)
    fm1 = jnp.mean(jnp.square(v_alt - u_alt), axis=-1)
    mask = negative[..., None]
    teacher = jnp.where(mask, 0.0, jnp.mean(jnp.square(v_alt - jax.lax.stop_gradient(v)), axis=-1))
    # u_alt-u = a-a_alt, since BOTH labels use the same epsilon.
    target = jax.lax.stop_gradient(endpoint + u_alt - u)
    differential = (
        jnp.where(mask, jnp.mean(jnp.square(endpoint_alt - target), axis=-1), 0.0)
        if diff_weight > 0
        else jnp.zeros_like(fm0)
    )
    fm = 0.5 * (fm0 + fm1)
    total = fm + teacher_weight * teacher + diff_weight * differential
    return total, {
        "loss_fm_original": fm0,
        "loss_fm_alt": fm1,
        "loss_fm": fm,
        "loss_teacher_positive": teacher,
        "loss_differential_negative": differential,
        "loss_total": total,
        "negative_pair_fraction": jnp.mean(negative.astype(jnp.float32)),
        "differential_evaluated": jnp.asarray(float(diff_weight > 0)),
    }


def verified_triplet_losses(v1, v2, v3, u1, u3, endpoint1, endpoint3, has_negative, teacher_weight, diff_weight):
    """R3/R4: FM1 + m*FM3 + teacher12 + m*diff13 (NO one-half).

    All terms are averaged over the full logical batch, horizon and padded
    dimensions. Ordinary demonstrations have m=0; verified triplets have m=1.
    The synonymous branch NEVER receives direct FM supervision.
    """
    mask = has_negative[..., None]
    fm1 = jnp.mean(jnp.square(v1 - u1), axis=-1)
    fm3 = jnp.where(mask, jnp.mean(jnp.square(v3 - u3), axis=-1), 0.0)
    teacher = jnp.mean(jnp.square(v2 - jax.lax.stop_gradient(v1)), axis=-1)
    target = jax.lax.stop_gradient(endpoint1 + u3 - u1)
    differential = jnp.where(mask, jnp.mean(jnp.square(endpoint3 - target), axis=-1), 0.0)
    fm = fm1 + fm3
    total = fm + teacher_weight * teacher + diff_weight * differential
    return total, {
        "loss_fm_original": fm1,
        "loss_fm_negative": fm3,
        "loss_fm": fm,
        "loss_teacher_positive": teacher,
        "loss_differential_negative": differential,
        "loss_total": total,
        "negative_pair_fraction": jnp.mean(has_negative.astype(jnp.float32)),
        "differential_evaluated": jnp.asarray(float(diff_weight > 0)),
        "paraphrase_fm_supervised": jnp.asarray(0.0),
    }
