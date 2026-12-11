"""Evidence-typed mixture of experts between the action expert and the action head (docs/moe.md).

Where ForceVLA (NeurIPS 2025) fuses a force token with the VLM output through interchangeable experts, here every expert
is tied to a *source of evidence* it is allowed to read (head camera / wrist camera / touch / all of them). The action
tokens query the raw evidence again, right before the velocity is decoded, and a router picks top-k experts per action
token:

    h      : action-expert output, [b, T, D]                       (already conditioned on everything, as in pi0.5)
    z_e    = CrossAttn_e(h, evidence_e) ; z_e += FFN_e(z_e)        expert e sees only its own evidence (+ a null token)
    p      = softmax(Router(sg(h), sg(pooled touch)))              [b, T, E]
    w      = renormalized top-k of p
    v_t    = action_out_proj(h + sum_e w_e * Out_e(z_e))           Out_e is zero-initialized: step 0 == base model

* Evidence is taken BEFORE the language model (SigLIP image tokens, AnyTouch2 tokens). The prefix attends to itself in
  both directions, so VLM *outputs* at image positions already contain touch and could not define a "vision" expert.
* The router loss is a mutual-information term (as in Mod-Squad, CVPR 2023) between the contact phase and the expert
  choice. It asks for *different* routing in free space and in contact, but never says which expert contact should use:
  objectives that pushed the policy towards touch lowered success in our experiments (docs/results.md, section 7).

Parameters are plain arrays with a leading expert axis. They live under `tactile_moe/`, which the checkpoint loader
initializes fresh (".*tactile.*") and the freeze filter (".*llm.*") leaves trainable.
"""

from __future__ import annotations

import os

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

TOUCH = "tactile"

# Analysis only (scripts/moe_routing.py): host function receiving the routing weights w [b, T, E] of every forward pass.
GATE_HOOK = None


def expert_sources(views: tuple[str, ...], *, touch: bool, typed: bool) -> tuple[tuple[str, ...], ...]:
    """Evidence each expert may read. Always len(views) + 2 experts, so every variant has the same parameter count in
    its experts. typed: one per camera, touch, all. Without touch (vision-only control) the touch expert reads both
    cameras instead. Untyped: every expert reads everything (ForceVLA-style interchangeable experts)."""
    everything = (*views, TOUCH) if touch else tuple(views)
    n = len(views) + 2
    if not typed:
        return (everything,) * n
    return (*((v,) for v in views), (TOUCH,) if touch else everything, everything)


def utility_losses(p, c, residual, present, *, solo_weight: float, utility_weight: float, block: int = 10):
    """Teach experts and router from the measured usefulness of each sense. All [b, T, E] over action tokens/experts.

    c [b, T, E, A]: velocity correction of each expert alone; residual [b, T, A]: target velocity minus the base
    model's (stop-gradient); present [b, E]: expert's sense is in the input.
    gain_e = |residual|^2 - |residual - c_e|^2 is how much expert e alone reduces the squared action error."""
    present = present[:, None].astype(jnp.float32)
    gain = jnp.mean(2 * residual[:, :, None] * c - jnp.square(c), axis=-1)
    solo = -jnp.sum(gain * present, axis=-1) / jnp.maximum(jnp.sum(present, axis=-1), 1.0)
    # the gain of a single token is dominated by the sampled flow noise: average over blocks of the action chunk
    g = jax.lax.stop_gradient(gain)
    b, t, e = g.shape
    if t % block == 0:
        g = jnp.repeat(jnp.mean(g.reshape(b, t // block, block, e), axis=2), block, axis=1)
    scale = jnp.sqrt(jnp.mean(jnp.square(g))) + 1e-8
    target = jax.nn.softmax(jnp.where(present > 0, g / scale, -1e9), axis=-1)
    ce = -jnp.sum(target * jnp.log(p + 1e-8) * present, axis=-1)
    return solo_weight * solo + utility_weight * ce


def _rms_norm(x, eps: float = 1e-6):
    x = x.astype(jnp.float32)
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + eps)


def routing_loss(p, contact, *, mi_weight: float, balance_weight: float, eps: float = 1e-8):
    """p [b, T, E]: router softmax (before top-k); contact [b] in [0, 1]. Both terms are >= 0 and 0 at their optimum.

    mi:      H(C) - I(C; E) = H(C | E), how uncertain the contact phase remains once the expert is known.
    balance: log E - H(E), guards against experts that are never used (kept weak: usage need not be uniform)."""
    q = jnp.mean(p.astype(jnp.float32), axis=1)  # [b, E]
    c = jnp.clip(contact.astype(jnp.float32), 0.0, 1.0)
    phase = jnp.stack([1.0 - c, c], axis=0)  # [2, b]
    joint = phase @ q / q.shape[0]  # P(C, E), [2, E]
    p_e = jnp.sum(joint, axis=0)
    h_joint = -jnp.sum(joint * jnp.log(joint + eps))
    h_e = -jnp.sum(p_e * jnp.log(p_e + eps))
    return mi_weight * (h_joint - h_e) + balance_weight * (jnp.log(q.shape[-1]) - h_e)


class EvidenceMoE(nnx.Module):
    def __init__(
        self,
        *,
        query_dim: int,
        source_dims: dict[str, int],
        experts: tuple[tuple[str, ...], ...],
        top_k: int,
        router: str,  # "learned" | "uniform" (no routing: every expert, equal weight; capacity control)
        rngs: nnx.Rngs,
        width: int = 512,
        num_heads: int = 8,
        router_width: int = 256,
    ):
        if router not in ("learned", "uniform"):
            raise ValueError(f"Unknown router: {router}")
        if width % num_heads != 0:
            raise ValueError(f"width ({width}) must be divisible by num_heads ({num_heads})")
        if not 1 <= top_k <= len(experts):
            raise ValueError(f"top_k ({top_k}) must be in [1, {len(experts)}]")
        self.sources = tuple(source_dims)
        self.experts = tuple(tuple(e) for e in experts)
        self.top_k = top_k
        self.router = router
        self.num_heads = num_heads
        # Evaluation only: experts removed from the routing, e.g. OPENPI_MOE_KNOCKOUT=2 (see docs/moe.md).
        self.knockout = tuple(int(i) for i in os.environ.get("OPENPI_MOE_KNOCKOUT", "").split(",") if i.strip())
        if any(not 0 <= i < len(experts) for i in self.knockout) or len(set(self.knockout)) >= len(experts):
            raise ValueError(f"Bad OPENPI_MOE_KNOCKOUT {self.knockout} for {len(experts)} experts")

        n = len(experts)

        def dense(*shape, batch_axis=()):
            init = nnx.initializers.variance_scaling(1.0, "fan_in", "truncated_normal", batch_axis=batch_axis)
            return nnx.Param(init(rngs.params(), shape, jnp.float32))

        def zeros(*shape):
            return nnx.Param(jnp.zeros(shape, jnp.float32))

        self.src_proj = nnx.Dict({s: dense(d, width) for s, d in source_dims.items()})
        self.src_embed = zeros(len(self.sources), width)
        self.null = nnx.Param(0.02 * jax.random.normal(rngs.params(), (n, width), jnp.float32))
        self.q = dense(n, query_dim, width, batch_axis=0)
        self.k = dense(n, width, width, batch_axis=0)
        self.v = dense(n, width, width, batch_axis=0)
        self.ff_gate = dense(n, width, 2 * width, batch_axis=0)
        self.ff_in = dense(n, width, 2 * width, batch_axis=0)
        self.ff_out = dense(n, 2 * width, width, batch_axis=0)
        self.out = zeros(n, width, query_dim)
        if router == "learned":
            self.router_h = dense(query_dim, router_width)
            # one pooled vector per finger, so that the router can tell one-sided from two-sided contact
            self.router_t = dense(2 * source_dims[TOUCH], router_width) if TOUCH in source_dims else None
            self.router_bias = zeros(router_width)
            self.router_out = nnx.Param(0.01 * jax.random.normal(rngs.params(), (router_width, n), jnp.float32))

    def present(self, sources):
        """[b, E]: at least one of the expert's sources is in the input."""
        any_ = {s: jnp.any(m, axis=1) for s, (_, m) in sources.items()}
        return jnp.stack([jnp.any(jnp.stack([any_[s] for s in e]), axis=0) for e in self.experts], axis=1)

    def _route(self, h, sources, *, train: bool):
        """Router softmax p and top-k weights w, both [b, T, E]."""
        n = len(self.experts)
        if self.router == "uniform":
            logits = jnp.zeros((*h.shape[:2], n), jnp.float32)
        else:
            # the router only reads the features: neither the flow loss nor the routing loss changes them through it
            x = _rms_norm(jax.lax.stop_gradient(h)) @ self.router_h.value
            if self.router_t is not None:
                tac, mask = sources[TOUCH]
                b, s, d = tac.shape
                pooled = jnp.mean(_rms_norm(jax.lax.stop_gradient(tac)).reshape(b, 2, s // 2, d), axis=2).reshape(b, -1)
                pooled = pooled * mask[:, :1]
                x = x + (pooled @ self.router_t.value)[:, None, :]
            logits = nnx.gelu(x + self.router_bias.value) @ self.router_out.value
        if self.knockout and not train:
            logits = logits.at[..., np.asarray(self.knockout)].set(-1e9)
        # never route to an expert whose evidence is missing (if all are missing: their null tokens, evenly)
        logits = jnp.where(self.present(sources)[:, None], logits, -1e9)
        p = jax.nn.softmax(logits, axis=-1)
        if self.router == "uniform":
            return p, p
        _, top = jax.lax.top_k(p, self.top_k)
        w = p * jnp.sum(jax.nn.one_hot(top, n, dtype=p.dtype), axis=-2)
        return p, w / jnp.sum(w, axis=-1, keepdims=True)

    def __call__(self, h, sources, *, train: bool = False):
        """h: [b, T, D]; sources: name -> (tokens [b, s, d], mask [b, s]). Returns (residual [b, T, D],
        {"p": router softmax [b, T, E], "w": top-k weights [b, T, E], "solo": unweighted expert outputs [b, T, E, D]})."""
        dtype = h.dtype
        b, t, _ = h.shape
        n, heads = len(self.experts), self.num_heads
        ctx, mask, allowed = [], [], []
        for i, name in enumerate(self.sources):
            tokens, m = sources[name]
            ctx.append(_rms_norm(tokens) @ self.src_proj[name].value + self.src_embed.value[i])
            mask.append(m)
            allowed.append(np.repeat(np.array([[name in e] for e in self.experts]), tokens.shape[1], axis=1))
        ctx = _rms_norm(jnp.concatenate(ctx, axis=1))  # [b, S, W]
        # [b, E, S]: an expert never attends to evidence it does not own, nor to masked (dropped) tokens
        attend = jnp.concatenate(mask, axis=1)[:, None, :] & np.concatenate(allowed, axis=1)[None]
        # the null token is always visible, so an expert whose evidence is entirely masked stays well defined
        attend = jnp.concatenate([jnp.ones((b, n, 1), jnp.bool_), attend], axis=-1)

        def split(x):
            return x.reshape(*x.shape[:-1], heads, x.shape[-1] // heads)

        def keys(kernel):
            null = jnp.einsum("ew,ewv->ev", self.null.value, kernel)
            x = jnp.einsum("bsw,ewv->besv", ctx, kernel)
            return split(jnp.concatenate([jnp.broadcast_to(null[None, :, None], (b, n, 1, null.shape[-1])), x], axis=2))

        q = split(jnp.einsum("btd,edw->betw", _rms_norm(h), self.q.value))
        k, v = keys(self.k.value), keys(self.v.value)
        att = jnp.einsum("bethc,beshc->behts", q, k) / jnp.sqrt(q.shape[-1])
        att = jax.nn.softmax(jnp.where(attend[:, :, None, None, :], att, -1e9), axis=-1)
        z = jnp.einsum("behts,beshc->bethc", att, v).reshape(b, n, t, -1)
        y = _rms_norm(z)
        y = nnx.silu(jnp.einsum("betw,ewf->betf", y, self.ff_gate.value)) * jnp.einsum(
            "betw,ewf->betf", y, self.ff_in.value
        )
        z = _rms_norm(z + jnp.einsum("betf,efw->betw", y, self.ff_out.value))

        p, w = self._route(h, sources, train=train)
        if GATE_HOOK is not None:
            jax.debug.callback(GATE_HOOK, w)
        solo = jnp.einsum("betw,ewd->bted", z, self.out.value)
        delta = jnp.einsum("bte,bted->btd", w, solo)
        return delta.astype(dtype), {"p": p, "w": w, "solo": solo}
