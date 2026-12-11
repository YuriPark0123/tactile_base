import dataclasses

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import pi0_config
from openpi.models import tactile_moe as moe
from openpi.training import weight_loaders

VIEWS = ("base_0_rgb", "left_wrist_0_rgb")


def _moe(*, touch=True, typed=True, router="learned", top_k=2):
    dims = dict.fromkeys(VIEWS, 24) | ({moe.TOUCH: 12} if touch else {})
    m = moe.EvidenceMoE(query_dim=16, source_dims=dims, experts=moe.expert_sources(VIEWS, touch=touch, typed=typed),
                        top_k=top_k, router=router, width=32, num_heads=4, rngs=nnx.Rngs(0))
    m.out.value = jax.random.normal(jax.random.key(9), m.out.value.shape)  # leave the zero init
    return m


def _inputs(*, touch=True, b=3):
    k = jax.random.split(jax.random.key(1), 4)
    src = {v: (jax.random.normal(k[i], (b, 7, 24)), jnp.ones((b, 7), bool)) for i, v in enumerate(VIEWS)}
    if touch:
        src[moe.TOUCH] = (jax.random.normal(k[2], (b, 6, 12)), jnp.ones((b, 6), bool))
    return jax.random.normal(k[3], (b, 5, 16)), src


@pytest.mark.parametrize("expert", range(4))
def test_expert_reads_only_its_evidence(expert):
    m = _moe(router="uniform")
    m.knockout = tuple(i for i in range(4) if i != expert)  # leaves one expert
    h, src = _inputs()
    ref = m(h, src)[0]
    for name in src:
        changed = {**src, name: (src[name][0][::-1], src[name][1])}
        differs = not np.allclose(ref, m(h, changed)[0], atol=1e-5)
        assert differs == (name in m.experts[expert]), (expert, name)


def test_masked_evidence_is_ignored_and_finite():
    m = _moe(router="uniform")
    h, src = _inputs()
    off = {n: (x, jnp.zeros_like(mk)) for n, (x, mk) in src.items()}
    off2 = {n: (x[::-1], mk) for n, (x, mk) in off.items()}
    assert jnp.all(jnp.isfinite(m(h, off)[0]))
    np.testing.assert_allclose(m(h, off)[0], m(h, off2)[0], atol=1e-5)


def test_topk_and_knockout():
    m = _moe()
    h, src = _inputs()
    _, w = m._route(h, src, train=False)
    assert np.all((np.asarray(w) > 0).sum(-1) == 2)
    np.testing.assert_allclose(w.sum(-1), 1.0, atol=1e-6)
    m.knockout = (2,)
    assert np.all(np.asarray(m._route(h, src, train=False)[1])[..., 2] == 0)
    assert np.any(np.asarray(m._route(h, src, train=True)[0])[..., 2] > 0)  # evaluation only


def test_vision_only_has_no_touch():
    m = _moe(touch=False)
    assert all(moe.TOUCH not in e for e in m.experts)
    assert m.router_t is None
    h, src = _inputs(touch=False)
    assert jnp.all(jnp.isfinite(m(h, src)[0]))


def test_routing_loss():
    c = jnp.array([0.0, 0.0, 1.0, 1.0])
    kw = {"mi_weight": 1.0, "balance_weight": 0.0}
    onehot = lambda idx: jnp.repeat(jax.nn.one_hot(jnp.array(idx), 4)[:, None], 5, axis=1)  # noqa: E731
    # fully phase-dependent routing is optimal whichever experts are used; phase-independent routing costs H(C) = ln 2
    np.testing.assert_allclose(moe.routing_loss(onehot([0, 0, 2, 2]), c, **kw), 0.0, atol=1e-5)
    np.testing.assert_allclose(moe.routing_loss(onehot([2, 2, 0, 1]), c, **kw), 0.0, atol=1e-5)
    np.testing.assert_allclose(moe.routing_loss(onehot([1, 1, 1, 1]), c, **kw), np.log(2), atol=1e-5)
    # only one phase in the batch: nothing to separate
    np.testing.assert_allclose(moe.routing_loss(onehot([1, 2, 1, 0]), jnp.ones(4), **kw), 0.0, atol=1e-5)
    bal = {"mi_weight": 0.0, "balance_weight": 1.0}
    np.testing.assert_allclose(moe.routing_loss(onehot([0, 1, 2, 3]), c, **bal), 0.0, atol=1e-5)
    np.testing.assert_allclose(moe.routing_loss(onehot([1, 1, 1, 1]), c, **bal), np.log(4), atol=1e-5)


def _pi0(**kw):
    cfg = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=8,
                               max_token_len=8, discrete_state_input=False, **kw)
    return cfg


def _pure(model):
    return traverse_util.flatten_dict(nnx.state(model).to_pure_dict(), sep="/")


@pytest.mark.parametrize("touch", [True, False])
def test_pi0_starts_as_the_base_model_and_trains(touch, monkeypatch):
    base_cfg = _pi0(tactile_tokens=18 if touch else 0)
    cfg = dataclasses.replace(base_cfg, tactile_moe=True, tactile_moe_width=64, tactile_moe_mi_weight=0.01,
                              tactile_moe_balance_weight=0.001)
    base, model = base_cfg.create(jax.random.key(0)), cfg.create(jax.random.key(5))
    # load the base checkpoint the way training does: everything but tactile_moe/ comes from it
    ref = nnx.state(model).to_pure_dict()
    monkeypatch.setattr(weight_loaders._model, "restore_params", lambda *a, **k: nnx.state(base).to_pure_dict())
    monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda p: p)
    merged = weight_loaders.CheckpointWeightLoader("x").load(ref)
    assert jax.tree.structure(merged) == jax.tree.structure(ref)
    g, s = nnx.split(model)
    s.replace_by_pure_dict(merged)
    model = nnx.merge(g, s)

    obs, act = cfg.fake_obs(4), cfg.fake_act(4)
    obs = dataclasses.replace(obs, contact=jnp.array([0.0, 1.0, 0.0, 1.0]))
    key = jax.random.key(3)
    np.testing.assert_allclose(base.sample_actions(key, obs, num_steps=2), model.sample_actions(key, obs, num_steps=2),
                               atol=1e-6)
    np.testing.assert_allclose(base.compute_loss(key, obs, act), model.compute_loss(key, obs, act), atol=1e-6)

    # gradients: the zero-initialized output first, then (once it is non-zero) every expert and the router
    loss = lambda m: jnp.mean(m.compute_loss(key, obs, act, train=True))  # noqa: E731
    grads = traverse_util.flatten_dict(nnx.grad(loss)(model).to_pure_dict(), sep="/")
    assert np.abs(grads["tactile_moe/out"]).max() > 0
    model.tactile_moe.out.value = 0.01 * jax.random.normal(key, model.tactile_moe.out.value.shape)
    grads = traverse_util.flatten_dict(nnx.grad(loss)(model).to_pure_dict(), sep="/")
    for name in ("q", "v", "ff_in", "ff_out", "out"):
        per_expert = np.abs(grads[f"tactile_moe/{name}"]).max(axis=(1, 2))
        assert np.all(per_expert > 0), (name, per_expert)
    assert np.abs(grads["tactile_moe/router_out"]).max() > 0
    assert all(np.all(np.isfinite(v)) for v in grads.values())

    # a saved parameter tree loads back strictly (no None leaves)
    assert all(v is not None for v in _pure(model).values())
    reloaded = cfg.load(nnx.state(model).to_pure_dict())
    np.testing.assert_allclose(model.sample_actions(key, obs, num_steps=2), reloaded.sample_actions(key, obs, num_steps=2),
                               atol=1e-6)


def test_trainable():
    cfg = pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
                               tactile_tokens=18, tactile_moe=True)
    frozen = nnx.state(nnx.eval_shape(cfg.create, jax.random.key(0)), nnx.All(nnx.Param, cfg.get_freeze_filter()))
    assert all("tactile_moe" not in path for path in frozen.flat_state())


def _sense_cfg(*, touch=True, **kw):
    return _pi0(tactile_tokens=18 if touch else 0, tactile_moe=True, tactile_moe_width=64, tactile_moe_per_sense=True, **kw)


@pytest.mark.parametrize("touch", [True, False])
def test_removed_sense_has_no_influence(touch):
    """keep_senses removes a sense from the whole model: its values no longer change the action, the others still do."""
    model = _sense_cfg(touch=touch).create(jax.random.key(0))
    key = jax.random.key(1)
    model.tactile_moe.out.value = jax.random.normal(key, model.tactile_moe.out.value.shape)
    # SigLIP's output projection is zero-initialized: give the random model image features
    head = model.PaliGemma.img.head["kernel"]
    head.value = 0.05 * jax.random.normal(key, head.value.shape, head.value.dtype)
    b = 2
    obs = model_obs = _sense_cfg(touch=touch).fake_obs(b)
    rnd = lambda i, x: jax.random.normal(jax.random.key(i), x.shape, x.dtype)  # noqa: E731

    def perturb(o, s, seed):
        if s in o.images:
            return dataclasses.replace(o, images={**o.images, s: rnd(seed, o.images[s])})
        return dataclasses.replace(o, tactile=rnd(seed, o.tactile))

    senses = model.senses()
    assert len(senses) == (3 if touch else 2) and len(model.tactile_moe.experts) == len(senses)
    act = lambda o: np.asarray(model.sample_actions(key, o, num_steps=1))  # noqa: E731
    for i, s in enumerate(senses):
        keep = jnp.ones((b, len(senses)), bool).at[:, i].set(False)
        a, c = perturb(model_obs, s, 3), perturb(model_obs, s, 4)
        assert np.abs(act(a) - act(c)).max() > 1e-4, s
        np.testing.assert_allclose(act(model.keep_senses(a, keep)), act(model.keep_senses(c, keep)), atol=1e-6, err_msg=s)
    nothing = model.keep_senses(obs, jnp.zeros((b, len(senses)), bool))
    assert np.all(np.isfinite(act(nothing)))


def test_router_skips_removed_senses():
    cfg = _sense_cfg()
    model = cfg.create(jax.random.key(0))
    obs = model.keep_senses(cfg.fake_obs(2), jnp.array([[True, False, True], [False] * 3]))
    src = model._moe_sources(obs, model._embed_images_text(obs), obs.tactile)  # noqa: SLF001
    p, w = model.tactile_moe._route(jnp.ones((2, 8, 64)), src, train=True)  # noqa: SLF001
    assert np.all(np.asarray(w)[0, :, 1] == 0) and np.all(np.asarray(p)[0, :, 1] < 1e-6)
    np.testing.assert_allclose(np.asarray(w).sum(-1), 1.0, atol=1e-5)


def test_utility_target_prefers_the_useful_expert():
    r = jax.random.normal(jax.random.key(0), (4, 10, 6))
    c = jnp.stack([0 * r, 0.8 * r, -0.5 * r], axis=2)  # useless, useful, harmful
    present = jnp.ones((4, 3), bool)
    loss = lambda logits: jnp.mean(moe.utility_losses(  # noqa: E731
        jax.nn.softmax(jnp.broadcast_to(logits, (4, 10, 3))), c, r, present, solo_weight=0.0, utility_weight=1.0))
    logits = jnp.zeros(3)
    for _ in range(200):
        logits = logits - 1.0 * jax.grad(loss)(logits)
    assert int(jnp.argmax(logits)) == 1 and int(jnp.argmin(logits)) == 2
    solo = moe.utility_losses(jnp.ones((4, 10, 3)) / 3, c, r, jnp.array([[False, True, False]] * 4), solo_weight=1.0,
                              utility_weight=0.0)
    np.testing.assert_allclose(solo, -np.mean((1 - 0.04) * np.asarray(r) ** 2, -1), rtol=1e-4)


def test_sense_model_trains_from_the_base_model():
    kw = {"tactile_moe_solo_weight": 0.1, "tactile_moe_utility_weight": 0.01, "tactile_moe_balance_weight": 0.001}
    cfg = _sense_cfg(sense_drop_prob=0.5, **kw)
    model = cfg.create(jax.random.key(0))
    obs, act, key = cfg.fake_obs(8), cfg.fake_act(8), jax.random.key(2)
    keep = np.asarray(model._random_senses(jax.random.key(1), 4000))  # noqa: SLF001
    assert abs((~keep.all(1)).mean() - 0.5) < 0.03
    assert np.ptp(keep[~keep.all(1)].mean(0)) < 0.06
    model.tactile_moe.out.value = 0.01 * jax.random.normal(key, model.tactile_moe.out.value.shape)
    grads = traverse_util.flatten_dict(nnx.grad(lambda m: jnp.mean(m.compute_loss(key, obs, act, train=True)))(
        model).to_pure_dict(), sep="/")
    assert all(np.all(np.isfinite(v)) for v in grads.values())
    assert np.all(np.abs(grads["tactile_moe/out"]).max(axis=(1, 2)) > 0)
    assert np.abs(grads["tactile_moe/router_out"]).max() > 0
