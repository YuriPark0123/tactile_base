import dataclasses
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
from openpi.models import tactile_moe as _moe
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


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


class _StateEmbed(nnx.Module):
    """Contact-state distribution [*b, K] -> token [*b, width]. Only a kernel (zero init): nnx.Linear(use_bias=False)
    keeps a `bias: None` entry in the parameter tree, which checkpoints do not store, so Model.load failed on it.
    Parameter path tactile_state_embed/kernel [K, width], the same as the checkpoints trained with nnx.Linear."""

    def __init__(self, k: int, width: int):
        self.kernel = nnx.Param(jnp.zeros((k, width), jnp.float32))

    def __call__(self, q):
        return q @ self.kernel.value


def _l2_normalize(x: at.Float[at.Array, "b d"], eps: float = 1e-6):
    # eps *inside* the rsqrt keeps the gradient finite when a row is (near) zero, unlike x / (norm(x) + eps).
    return x * jax.lax.rsqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True) + eps)


def _cosine_sim(a: at.Float[at.Array, "b d"], b: at.Float[at.Array, "b d"]):
    return jnp.sum(_l2_normalize(a) * _l2_normalize(b), axis=-1)


def _cosine_sim_matrix(x: at.Float[at.Array, "b d"]):
    x = _l2_normalize(x)
    return x @ x.T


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
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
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

        self.tactile_tokens = config.tactile_tokens
        self.tactile_prefix = bool(getattr(config, "tactile_prefix", True))
        self.tactile_dtype = config.dtype
        if config.tactile_tokens > 0:
            width = paligemma_config.width
            self.tactile_norm = nnx.LayerNorm(config.tactile_feature_dim, rngs=rngs)
            if config.tactile_projector == "linear":
                self.tactile_proj_in = nnx.Linear(config.tactile_feature_dim, width, rngs=rngs)
                self.tactile_proj_out = None
            elif config.tactile_projector == "mlp":
                self.tactile_proj_in = nnx.Linear(config.tactile_feature_dim, width, rngs=rngs)
                self.tactile_proj_out = nnx.Linear(width, width, rngs=rngs)
            else:
                raise ValueError(f"Unknown tactile_projector: {config.tactile_projector}")

        # Tactile contrastive (margin) loss + vision feature regularization (see Pi0Config).
        self.tactile_margin_weight = config.tactile_margin_weight
        self.tactile_margin_base = config.tactile_margin_base
        self.tactile_neg_mode = config.tactile_neg_mode
        self.tactile_dref_pct = config.tactile_dref_pct
        self.vision_feature_noise_std = config.vision_feature_noise_std
        self.vision_feature_mask_prob = config.vision_feature_mask_prob
        self.tactile_align_weight = config.tactile_align_weight
        self.tactile_align_temp = config.tactile_align_temp
        self.tactile_align_eef_view = config.tactile_align_eef_view
        self.tactile_align_context_view = config.tactile_align_context_view
        self.tactile_event_weight = config.tactile_event_weight
        self.tactile_event_pos_weight = config.tactile_event_pos_weight
        self.tactile_event_temp = config.tactile_event_temp
        self.tactile_event_classes = int(config.tactile_event_classes)
        self.tactile_event_class_weights = (
            None if config.tactile_event_class_weights is None else tuple(float(w) for w in config.tactile_event_class_weights)
        )
        if config.tactile_tokens > 0 and config.tactile_event_weight > 0.0:
            # name matches CheckpointWeightLoader's ".*tactile.*" missing-regex -> initialised fresh when fine-tuning
            # zero init: logit 0 at the start of fine-tuning, so the new head does not swamp the (small) flow loss
            # gradients of a pretrained model with large random logits
            self.tactile_event_head = nnx.Linear(
                paligemma_config.width,
                1 if config.tactile_event_classes <= 1 else config.tactile_event_classes,
                kernel_init=nnx.initializers.zeros_init(),
                bias_init=nnx.initializers.zeros_init(),
                rngs=rngs,
            )
        self.tactile_state_token = bool(config.tactile_state_token) and config.tactile_tokens > 0 and config.tactile_event_weight > 0.0
        self.tactile_state_teacher = float(config.tactile_state_teacher)
        self.tactile_state_vision_noise_classes = tuple(int(c) for c in config.tactile_state_vision_noise_classes)
        self.vision_view_drop_prob = float(config.vision_view_drop_prob)
        self.vision_view_drop_views = tuple(config.vision_view_drop_views)
        self.vision_view_drop_one = bool(config.vision_view_drop_one)
        self.vision_contact_cut_views = tuple(config.vision_contact_cut_views)
        self.tactile_attn_floor_weight = float(config.tactile_attn_floor_weight)
        self.tactile_attn_floor = float(config.tactile_attn_floor)
        if self.tactile_state_token:
            # zero init: the extra token starts as a zero vector (the fine-tune starts close to the base model)
            self.tactile_state_embed = _StateEmbed(max(2, config.tactile_event_classes), paligemma_config.width)

        self.tactile_moe = None
        if config.tactile_moe:
            touch = config.tactile_tokens > 0
            source_dims = dict.fromkeys(config.tactile_moe_views, paligemma_config.width)
            if touch:
                source_dims[_moe.TOUCH] = config.tactile_feature_dim
            if config.tactile_moe_per_sense:
                experts = tuple((s,) for s in source_dims)
            else:
                experts = _moe.expert_sources(config.tactile_moe_views, touch=touch, typed=config.tactile_moe_typed)
            self.tactile_moe = _moe.EvidenceMoE(
                query_dim=action_expert_config.width,
                source_dims=source_dims,
                experts=experts,
                top_k=config.tactile_moe_top_k,
                router=config.tactile_moe_router,
                width=config.tactile_moe_width,
                rngs=rngs,
            )
        self.tactile_moe_views = tuple(config.tactile_moe_views)
        self.tactile_moe_mi_weight = float(config.tactile_moe_mi_weight)
        self.tactile_moe_balance_weight = float(config.tactile_moe_balance_weight)
        self.tactile_moe_solo_weight = float(config.tactile_moe_solo_weight)
        self.tactile_moe_utility_weight = float(config.tactile_moe_utility_weight)
        self.sense_drop_prob = float(config.sense_drop_prob)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    def _tactile_tokens(self, tactile: at.Float[at.Array, "b t d"]) -> at.Float[at.Array, "b t emb"]:
        """Project cached tactile features to the VLM width (shared by the real and negative forwards)."""
        t = self.tactile_norm(tactile.astype(jnp.float32))
        t = self.tactile_proj_in(t)
        if self.tactile_proj_out is not None:
            t = self.tactile_proj_out(nnx.gelu(t, approximate=True))
        return t.astype(self.tactile_dtype)

    def _embed_images_text(
        self,
        obs: _model.Observation,
        *,
        train: bool = False,
        rng: at.KeyArrayLike | None = None,
        contact_gate: at.Float[at.Array, " b"] | None = None,
    ):
        """Image (post-SigLIP, optionally noised/masked) + language tokens. Independent of tactile, so it is computed
        once and reused across the real/negative tactile forwards of the contrastive loss. Vision noise/mask is scaled
        per-sample by `contact_gate` so vision is left intact until contact begins (base policy stays a normal VLA)."""
        tokens, input_mask, ar_mask = [], [], []
        view_pooled = {}  # clean (pre-aug) per-view pooled image embedding, for the tactile<->eef-view alignment loss
        img_names = list(obs.images)
        aug = train and rng is not None and (self.vision_feature_noise_std > 0 or self.vision_feature_mask_prob > 0)
        view_drop = train and rng is not None and self.vision_view_drop_prob > 0
        if view_drop:
            rng, view_rng = jax.random.split(rng)
            view_rngs = jax.random.split(view_rng, max(len(img_names), 1) + 2)
            if self.vision_view_drop_one:
                elig = [n for n in img_names if not self.vision_view_drop_views or n in self.vision_view_drop_views]
                b0 = next(iter(obs.images.values())).shape[0]
                gate0 = jnp.ones(b0) if contact_gate is None else contact_gate
                drop_any = jax.random.uniform(view_rngs[-1], (b0,)) < self.vision_view_drop_prob * gate0
                which = jax.random.randint(view_rngs[-2], (b0,), 0, max(len(elig), 1))
        rngs = jax.random.split(rng, 2 * max(len(img_names), 1)) if aug else None
        for idx, name in enumerate(img_names):
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            view_pooled[name] = jnp.mean(image_tokens.astype(jnp.float32), axis=1)  # [b, emb], before noise/mask
            imask = einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1])
            if aug:
                if self.vision_feature_noise_std > 0:
                    noise = self.vision_feature_noise_std * jax.random.normal(
                        rngs[2 * idx], image_tokens.shape, dtype=jnp.float32
                    )
                    if contact_gate is not None:
                        noise = noise * contact_gate[:, None, None]
                    image_tokens = image_tokens + noise.astype(image_tokens.dtype)
                if self.vision_feature_mask_prob > 0:
                    drop = self.vision_feature_mask_prob
                    thr = drop if contact_gate is None else drop * contact_gate[:, None]  # [b, 1]
                    keep = jax.random.uniform(rngs[2 * idx + 1], imask.shape) >= thr
                    imask = jnp.logical_and(imask, keep)
            if view_drop and self.vision_view_drop_one and name in elig:
                drop = drop_any & (which == elig.index(name))
                imask = jnp.logical_and(imask, ~drop[:, None])
            elif view_drop and (not self.vision_view_drop_views or name in self.vision_view_drop_views):
                gate = jnp.ones(imask.shape[0]) if contact_gate is None else contact_gate
                drop = jax.random.uniform(view_rngs[idx], (imask.shape[0],)) < self.vision_view_drop_prob * gate
                imask = jnp.logical_and(imask, ~drop[:, None])
            if name in self.vision_contact_cut_views and obs.contact is not None:  # train and inference
                imask = jnp.logical_and(imask, ~(obs.contact > 0.5)[:, None])
            tokens.append(image_tokens)
            input_mask.append(imask)
            ar_mask += [False] * image_tokens.shape[1]
        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]
        return tokens, input_mask, ar_mask, view_pooled

    def _event_logits(self, tactile_tokens):
        """Event head on the pooled projected tactile tokens: [*b, 1] (binary) or [*b, K]."""
        pooled = jnp.mean(tactile_tokens.astype(jnp.float32), axis=1)
        return self.tactile_event_head(_l2_normalize(pooled)) / self.tactile_event_temp

    def _state_distribution(self, logits):
        if self.tactile_event_classes <= 1:
            p = jax.nn.sigmoid(logits[..., 0])
            return jnp.stack([1.0 - p, p], axis=-1)
        return jax.nn.softmax(logits, axis=-1)

    def _assemble_prefix(self, imgtext, tactile, tactile_mask, state_target=None, state_teacher=None):
        """Prepend tactile tokens (OpenVTLA ① token concat) to a precomputed image+text sequence. With
        tactile_state_token, one contact-state token (embedded predicted state distribution) follows the tactile tokens;
        `state_target` [*b, K] / `state_teacher` [*b] (training) replace the prediction by the ground truth per sample."""
        tokens, input_mask, ar_mask = [], [], []
        if self.tactile_tokens > 0 and self.tactile_prefix:
            if tactile is None:
                raise ValueError("Model has a tactile projector but observation.tactile is None")
            tt = self._tactile_tokens(tactile)
            tokens.append(tt)
            tmask = tactile_mask if tactile_mask is not None else jnp.ones(tactile.shape[0], dtype=jnp.bool_)
            input_mask.append(einops.repeat(tmask, "b -> b s", s=tt.shape[1]))
            ar_mask += [False] * tt.shape[1]
            if self.tactile_state_token:
                q = self._state_distribution(self._event_logits(tt))
                if state_target is not None and state_teacher is not None:
                    q = jnp.where(state_teacher[..., None], state_target, q)
                st = self.tactile_state_embed(q.astype(jnp.float32))[:, None, :].astype(tt.dtype)
                tokens.append(st)
                input_mask.append(tmask[:, None])
                ar_mask += [False]
        it_tokens, it_mask, it_ar = imgtext[0], imgtext[1], imgtext[2]
        tokens += it_tokens
        input_mask += it_mask
        ar_mask += it_ar
        return jnp.concatenate(tokens, axis=1), jnp.concatenate(input_mask, axis=1), jnp.array(ar_mask)

    def _moe_sources(self, obs: _model.Observation, imgtext, tactile):
        """Evidence for the MoE experts: image tokens before the language model (with the same camera dropout/cut masks
        as the prefix) and the unprojected AnyTouch2 tokens."""
        sources = {n: (imgtext[0][i], imgtext[1][i]) for i, n in enumerate(obs.images) if n in self.tactile_moe_views}
        if self.tactile_tokens > 0:
            m = obs.tactile_mask if obs.tactile_mask is not None else jnp.ones(tactile.shape[0], dtype=jnp.bool_)
            sources[_moe.TOUCH] = (tactile, einops.repeat(m, "b -> b s", s=tactile.shape[1]))
        return sources

    def senses(self) -> tuple[str, ...]:
        """Independently removable inputs, in the order used by `keep_senses`."""
        return (*self.tactile_moe_views, *((_moe.TOUCH,) if self.tactile_tokens > 0 else ()))

    def keep_senses(self, obs: _model.Observation, keep: at.Bool[at.Array, "b n"]) -> _model.Observation:
        """The observation with the senses where keep is False removed from the whole model (prefix and experts)."""
        k = {s: keep[:, i] for i, s in enumerate(self.senses())}
        masks = {n: m & k[n] if n in k else m for n, m in obs.image_masks.items()}
        new = {"image_masks": masks}
        if _moe.TOUCH in k:
            new["tactile_mask"] = k[_moe.TOUCH] if obs.tactile_mask is None else obs.tactile_mask & k[_moe.TOUCH]
        return dataclasses.replace(obs, **new)

    def _random_senses(self, rng, b: int):
        """[b, n]: all senses, or (with probability sense_drop_prob) a uniformly sized random proper subset."""
        n = len(self.senses())
        r1, r2, r3 = jax.random.split(rng, 3)
        rank = jnp.argsort(jax.random.uniform(r1, (b, n)), axis=1)
        subset = rank < jax.random.randint(r2, (b, 1), 0, n)
        return subset | (jax.random.uniform(r3, (b, 1)) >= self.sense_drop_prob)

    def embed_prefix(
        self, obs: _model.Observation, *, train: bool = False, rng: at.KeyArrayLike | None = None
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        imgtext = self._embed_images_text(obs, train=train, rng=rng)
        return self._assemble_prefix(imgtext, obs.tactile, obs.tactile_mask)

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
        preprocess_rng, noise_rng, time_rng, vision_rng = jax.random.split(rng, 4)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
        if train and self.sense_drop_prob > 0.0:
            vision_rng, sense_rng = jax.random.split(vision_rng)
            observation = self.keep_senses(observation, self._random_senses(sense_rng, observation.state.shape[0]))

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # Image+language and the action suffix do not depend on the tactile input, so build them once and reuse them
        # for both the real and (optionally) the negative tactile forward passes. Vision feature noise/mask is applied
        # here, once, so the real/negative passes differ *only* in the tactile tokens.
        state_target = state_teacher = None
        vision_gate = observation.contact
        if self.tactile_state_token and observation.tactile_event is not None:
            y = observation.tactile_event.astype(jnp.float32)
            known = y >= 0
            k = max(2, self.tactile_event_classes)
            cls = jnp.clip(jnp.round(y), 0, k - 1).astype(jnp.int32)
            state_target = jax.nn.one_hot(cls, k)
            teacher_rng, vision_rng = jax.random.split(vision_rng)
            state_teacher = known & (jax.random.uniform(teacher_rng, y.shape) < self.tactile_state_teacher) if train else None
            if train and self.tactile_state_vision_noise_classes:
                in_cls = jnp.zeros(y.shape, jnp.bool_)
                for c in self.tactile_state_vision_noise_classes:
                    in_cls = in_cls | (cls == c)
                vision_gate = (known & in_cls).astype(jnp.float32)
        imgtext = self._embed_images_text(observation, train=train, rng=vision_rng, contact_gate=vision_gate)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)

        tac_attn = {}
        moe_aux = {}

        def _flow_loss(tactile, with_state=True, capture=False):
            prefix_tokens, prefix_mask, prefix_ar_mask = self._assemble_prefix(
                imgtext, tactile, observation.tactile_mask,
                state_target=state_target if with_state else None, state_teacher=state_teacher if with_state else None,
            )
            input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
            ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
            attn_mask = make_attn_mask(input_mask, ar_mask)
            positions = jnp.cumsum(input_mask, axis=1) - 1
            if capture:  # tactile tokens lead the prefix (+ the contact-state token when enabled)
                _gemma.TAC_ATTN = (self.tactile_tokens + (1 if self.tactile_state_token else 0), self.action_horizon)
            try:
                (_, suffix_out), kv = self.PaliGemma.llm(
                    [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
                )
            finally:
                _gemma.TAC_ATTN = None
            if capture:
                tac_attn["share"] = jnp.mean(kv[0][:, :, 0, 0, 0], axis=0)  # [*b], mean over layers
            h = suffix_out[:, -self.action_horizon :]
            if self.tactile_moe is not None:
                sources = self._moe_sources(observation, imgtext, tactile)
                delta, aux = self.tactile_moe(h, sources, train=train)
                if not moe_aux:  # the first call is the real (not the negative-tactile) pass
                    residual = u_t - self.action_out_proj(h).astype(jnp.float32)
                    moe_aux.update(aux, residual=residual, present=self.tactile_moe.present(sources))
                h = h + delta
            v_t = self.action_out_proj(h)
            return jnp.mean(jnp.square(v_t - u_t), axis=-1)  # [*b, ah]

        chunked_loss = _flow_loss(
            observation.tactile,
            capture=train and self.tactile_attn_floor_weight > 0.0 and self.tactile_tokens > 0 and observation.tactile is not None,
        )

        # Routing loss of the evidence MoE (a batch statistic, added to every sample); also for the vision-only control.
        if (
            train
            and "p" in moe_aux
            and observation.contact is not None
            and self.tactile_moe.router == "learned"
            and (self.tactile_moe_mi_weight > 0.0 or self.tactile_moe_balance_weight > 0.0)
        ):
            chunked_loss = chunked_loss + _moe.routing_loss(
                moe_aux["p"],
                observation.contact,
                mi_weight=self.tactile_moe_mi_weight,
                balance_weight=self.tactile_moe_balance_weight,
            ).astype(chunked_loss.dtype)

        if train and "p" in moe_aux and (self.tactile_moe_solo_weight > 0.0 or self.tactile_moe_utility_weight > 0.0):
            kernel = jax.lax.stop_gradient(self.action_out_proj.kernel.value).astype(jnp.float32)
            chunked_loss = chunked_loss + _moe.utility_losses(
                moe_aux["p"],
                moe_aux["solo"] @ kernel,
                jax.lax.stop_gradient(moe_aux["residual"]),
                moe_aux["present"],
                solo_weight=self.tactile_moe_solo_weight,
                utility_weight=self.tactile_moe_utility_weight,
            ).astype(chunked_loss.dtype)

        # No tactile -> no tactile-based auxiliary losses (also covers vision-only pi05_vision configs).
        if self.tactile_tokens == 0 or observation.tactile is None:
            return chunked_loss

        extra = jnp.zeros(chunked_loss.shape[:-1], dtype=chunked_loss.dtype)  # [*b], accumulates auxiliary terms
        tmask = (
            observation.tactile_mask.astype(chunked_loss.dtype)
            if observation.tactile_mask is not None
            else jnp.ones(chunked_loss.shape[:-1], dtype=chunked_loss.dtype)
        )
        # Contact gating: the auxiliary losses only act once object contact has begun (never after — the gate is
        # computed to turn on no later than contact onset). `contact` is 1 before gating is available.
        gate = tmask if observation.contact is None else tmask * observation.contact.astype(chunked_loss.dtype)

        # (1) Tactile contrastive margin (adaptive). Runs one extra LLM forward with a "wrong" tactile; the required
        # gap scales with how different the negative actually is, so a coincidentally-similar negative contributes ~0.
        if self.tactile_margin_weight > 0.0:
            neg_tactile = self._tactile_negatives(observation.tactile)
            wrong_chunked = _flow_loss(neg_tactile, with_state=False)
            loss_real = jnp.mean(chunked_loss, axis=-1)  # [*b]
            loss_wrong = jnp.mean(wrong_chunked, axis=-1)  # [*b]
            pooled_real = jnp.mean(observation.tactile.astype(jnp.float32), axis=1)  # [*b, d]
            pooled_neg = jnp.mean(neg_tactile.astype(jnp.float32), axis=1)
            dist = 1.0 - _cosine_sim(pooled_real, pooled_neg)  # [*b], in [0, 2]
            d_ref = jax.lax.stop_gradient(jnp.percentile(dist, self.tactile_dref_pct)) + 1e-6
            margin = self.tactile_margin_base * jnp.clip(dist / d_ref, 0.0, 1.0)  # [*b]
            margin_loss = jax.nn.relu(margin + loss_real - loss_wrong) * gate  # [*b], contact-gated
            extra = extra + self.tactile_margin_weight * margin_loss

        # (2) Tactile <-> eef(wrist)-view alignment (InfoNCE over the batch). No extra forward: uses the clean pooled
        # image embeddings already produced by _embed_images_text and the projected tactile tokens.
        if self.tactile_align_weight > 0.0 and self.tactile_align_eef_view in imgtext[3]:
            pooled_tactile = jnp.mean(self._tactile_tokens(observation.tactile).astype(jnp.float32), axis=1)  # [*b, e]
            align_loss = self._alignment_loss(pooled_tactile, imgtext[3]) * gate  # [*b], contact-gated
            extra = extra + self.tactile_align_weight * align_loss

        # (3) Tactile event head: BCE on pooled projected tactile tokens (labels < 0 are unknown and masked).
        if self.tactile_event_weight > 0.0 and observation.tactile_event is not None:
            # unit-norm input + temperature keeps this loss's gradient norm comparable to the fine-tuning flow loss
            # (the projected tokens are large; raw inputs made the global-norm clip shrink the flow gradients)
            logits = self._event_logits(self._tactile_tokens(observation.tactile))  # [*b, 1 or K]
            y = observation.tactile_event.astype(jnp.float32)
            known = (y >= 0).astype(jnp.float32) * tmask
            if self.tactile_event_classes <= 1:
                logit = logits[..., 0]
                y = jnp.clip(y, 0.0, 1.0)
                ev = self.tactile_event_pos_weight * y * jax.nn.softplus(-logit) + (1.0 - y) * jax.nn.softplus(logit)
            else:
                cls = jnp.clip(jnp.round(y), 0, self.tactile_event_classes - 1).astype(jnp.int32)
                logp = jax.nn.log_softmax(logits, axis=-1)
                ev = -jnp.take_along_axis(logp, cls[..., None], axis=-1)[..., 0]
                if self.tactile_event_class_weights is not None:
                    ev = ev * jnp.asarray(self.tactile_event_class_weights, jnp.float32)[cls]
            extra = extra + self.tactile_event_weight * ev * known

        # (4) Tactile attention floor: in contact, lift the action tokens' attention share on touch to a small floor.
        if "share" in tac_attn:
            floor_loss = jax.nn.relu(self.tactile_attn_floor - tac_attn["share"]) * gate  # [*b], contact-gated
            extra = extra + self.tactile_attn_floor_weight * floor_loss

        # Fold the per-sample auxiliary terms into the chunked loss so that jnp.mean(returned) == mean(base) +
        # sum of weighted aux means; keeps the [*b, ah] contract and needs no train-loop change.
        return chunked_loss + extra[..., None]

    def _alignment_loss(self, pooled_tactile, view_pooled):
        """InfoNCE pulling each sample's pooled tactile toward its own wrist(eef)-view embedding and away from other
        samples' wrist views and from its own head/context view (option 1)."""
        t = _l2_normalize(pooled_tactile)  # [b, e]
        e = _l2_normalize(view_pooled[self.tactile_align_eef_view])  # [b, e]
        logits = (t @ e.T) / self.tactile_align_temp  # [b, b]: tactile_i vs wrist_j (positive = diagonal)
        if self.tactile_align_context_view in view_pooled:
            c = _l2_normalize(view_pooled[self.tactile_align_context_view])
            sim_ctx = jnp.sum(t * c, axis=-1, keepdims=True) / self.tactile_align_temp  # [b, 1]: vs head (hard neg)
            logits = jnp.concatenate([logits, sim_ctx], axis=1)  # [b, b+1]
        b = logits.shape[0]
        logp = logits - jax.nn.logsumexp(logits, axis=1, keepdims=True)
        return -logp[jnp.arange(b), jnp.arange(b)]  # [b]

    def _tactile_negatives(self, tactile: at.Float[at.Array, "b t d"]) -> at.Float[at.Array, "b t d"]:
        """A "wrong" tactile for each sample, drawn from the same batch (different episode/time).

        - "batch_roll": the next sample in the batch (simple random negative).
        - "batch_far": the in-batch sample whose pooled tactile feature is farthest away (hardest-to-confuse
          negative), which lowers the chance of a coincidentally-similar false negative.
        """
        if self.tactile_neg_mode == "batch_roll":
            return jnp.roll(tactile, shift=1, axis=0)
        if self.tactile_neg_mode == "batch_far":
            pooled = jnp.mean(tactile.astype(jnp.float32), axis=1)  # [b, d]
            sim = _cosine_sim_matrix(pooled)  # [b, b]
            sim = sim + jnp.eye(sim.shape[0], dtype=sim.dtype) * 1e9  # exclude self (most similar)
            idx = jnp.argmin(sim, axis=1)  # farthest (least similar) in-batch sample
            return tactile[idx]
        raise ValueError(f"Unknown tactile_neg_mode: {self.tactile_neg_mode}")

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        trace: bool = False,
    ) -> _model.Actions:
        """With trace (batch 1, MoE models), also returns test-time indicators: the same noise is denoised with all
        senses and with each sense removed, and the router weights / expert velocity contributions are averaged."""
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
        if trace:  # row 0: all senses (the served action); row 1 + i: sense i removed
            n = len(self.senses())
            keep = jnp.concatenate([jnp.ones((1, n), bool), ~jnp.eye(n, dtype=bool)])
            observation = jax.tree.map(lambda x: jnp.repeat(x, n + 1, axis=0), observation)
            observation = self.keep_senses(observation, keep)
            noise = jnp.repeat(noise, n + 1, axis=0)
            batch_size = n + 1
        n_exp = 0 if self.tactile_moe is None else len(self.tactile_moe.experts)
        acc0 = {k: jnp.zeros((batch_size, n_exp), jnp.float32) for k in ("p", "w", "vel")}

        # first fill KV cache with a forward pass of the prefix
        imgtext = self._embed_images_text(observation)
        prefix_tokens, prefix_mask, prefix_ar_mask = self._assemble_prefix(
            imgtext, observation.tactile, observation.tactile_mask
        )
        moe_sources = None if self.tactile_moe is None else self._moe_sources(observation, imgtext, observation.tactile)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time, acc = carry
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
            )
            assert prefix_out is None
            h = suffix_out[:, -self.action_horizon :]
            if moe_sources is not None:
                delta, aux = self.tactile_moe(h, moe_sources)
                h = h + delta
                if trace:  # per-expert velocity added to the action: |w_e * solo_e @ W_out|, mean over the chunk
                    kernel = self.action_out_proj.kernel.value.astype(jnp.float32)
                    vel = jnp.linalg.norm(jnp.einsum("bte,bted,da->btea", aux["w"], aux["solo"].astype(jnp.float32), kernel), axis=-1)
                    acc = {"p": acc["p"] + aux["p"].mean(1), "w": acc["w"] + aux["w"].mean(1), "vel": acc["vel"] + vel.mean(1)}
            v_t = self.action_out_proj(h)

            return x_t + dt * v_t, time + dt, acc

        def cond(carry):
            x_t, time, _ = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _, acc = jax.lax.while_loop(cond, step, (noise, 1.0, acc0))
        if not trace:
            return x_0
        steps = jnp.round(-1.0 / dt)
        info = {k: v[0] / steps for k, v in acc.items()}
        # how far the chunk moves when one sense is removed (normalized action units, mean over the chunk)
        info["influence"] = jnp.sqrt(jnp.mean(jnp.square(x_0[1:] - x_0[:1]), axis=(1, 2)))
        info["first_step_influence"] = jnp.linalg.norm(x_0[1:, 0] - x_0[:1, 0], axis=-1)
        return x_0[:1], info
