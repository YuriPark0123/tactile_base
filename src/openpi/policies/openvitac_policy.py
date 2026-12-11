"""OpenViTac (Franka + 2 GelSight Mini) policy transforms for pi0.5 and pi0.5 + AnyTouch2 (OpenVTLA-style).

Inference observation keys (sent by the OpenViTac openvtla client):
    observation/state                 float32[8]  7 joints + left finger (m)
    observation/image                 uint8[224,224,3]  head camera
    observation/wrist_image           uint8[224,224,3]  wrist camera
    observation/left_tactile_history  uint8[T,224,224,3]  tactile frames (oldest first, stride already applied)
    observation/right_tactile_history uint8[T,224,224,3]
    observation/left_tactile_background, observation/right_tactile_background uint8[224,224,3]
    prompt                            str
Training additionally provides `observation/tactile_index` (dataset global index) used to fetch cached features.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.tactile import anytouch2 as at2


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def make_openvitac_example(*, tactile: bool = True) -> dict:
    ex = {
        "observation/state": np.zeros(8, np.float32),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }
    if tactile:
        for side in ("left", "right"):
            ex[f"observation/{side}_tactile_history"] = np.random.randint(256, size=(4, 224, 224, 3), dtype=np.uint8)
            ex[f"observation/{side}_tactile_background"] = np.random.randint(256, size=(224, 224, 3), dtype=np.uint8)
    return ex


@dataclasses.dataclass(frozen=True)
class OpenViTacInputs(transforms.DataTransformFn):
    model_type: _model.ModelType
    # None -> vision-only pi0.5. Otherwise an openpi.tactile.anytouch2.TOKEN_MODES key.
    tactile_mode: str | None = None
    # Path of the cached AnyTouch2 feature memmap (training only); for a multi-task mixture one path per dataset,
    # selected by `observation/tactile_dataset`.
    tactile_cache: str | tuple[str, ...] | None = None
    # AnyTouch2 checkpoint used for online encoding (inference only); must match the cache.
    anytouch2_checkpoint: str = "checkpoint-4frames.pth"
    # Replace the tactile history with copies of the current frame (temporal ablation, paper Tab. S6).
    repeat_current_frame: bool = False
    # Path of the cached per-frame contact score [N] in [0,1] (training only). Gates the contact-conditioned
    # auxiliary losses so they only act once object contact has begun. None -> always 1 (no gating).
    contact_cache: str | None = None
    # Per-frame tactile event labels [N] (training only, see Pi0Config.tactile_event_weight), one path per dataset of
    # a mixture (selected like `tactile_cache`). A None entry means "dataset without event file": every frame gets
    # `event_default` (0 = no event; correct for the scripted demonstrations, which never jam). None -> no labels.
    event_cache: str | tuple[str | None, ...] | None = None
    event_default: float = 0.0
    # Touch-based contact detector (scripts/fit_contact_probe.py; npz with mu, sd, w, b): when set, `contact` is 1 where
    # the logistic detector on this frame's AnyTouch2 tokens says "in contact" (held / touching), else 0. Computed from
    # the same features the policy gets, so it is defined for every frame of every dataset (training only).
    contact_probe: str | None = None
    # ...and only while the gripper is not open (finger position state[7] below this, m): the detector, fit on DAgger
    # frames, also fires on the demos' open-gripper approach frames (grasp_chip demos: 99.7% "contact"), where the pads
    # cannot be holding anything. The gripper opens to ~0.038-0.040 m in every task.
    contact_gripper_open: float = 0.035
    # Token mode the contact detector was fit on; used when tactile_mode is None (vision-only model that still needs
    # the touch-based contact gate for training, e.g. the camera-dropout control). The tokens are not given to the model.
    contact_probe_mode: str = "cls_pool2"

    _memmaps: ClassVar[dict] = {}
    _encoders: ClassVar[dict] = {}

    def _probe_contact(self, tokens: np.ndarray) -> np.ndarray:
        """tokens: [2, k, D] cls_pool2 tokens -> 1.0 if the contact detector fires, else 0.0."""
        pr = self._memmaps.get(self.contact_probe)
        if pr is None:
            z = np.load(self.contact_probe)
            pr = {k: np.asarray(z[k], np.float32) for k in ("mu", "sd", "w", "b")}
            self._memmaps[self.contact_probe] = pr
        f = np.asarray(tokens, np.float32).mean(axis=-2).reshape(-1)  # per-sensor mean -> [2 * D]
        return np.float32(float(((f - pr["mu"]) / pr["sd"]) @ pr["w"] + pr["b"]) > 0.0)

    def _contact(self, data: dict) -> np.ndarray:
        """Per-sample contact score in [0,1]. Training reads the cached score; inference defaults to 1 (unused by the
        model at inference, which has no auxiliary losses)."""
        if "observation/tactile_index" in data and self.contact_cache is not None:
            mm = self._memmaps.get(self.contact_cache)
            if mm is None:
                mm = np.load(self.contact_cache, mmap_mode="r")
                self._memmaps[self.contact_cache] = mm
            return np.asarray(mm[int(np.asarray(data["observation/tactile_index"]))], dtype=np.float32)
        return np.float32(1.0)

    def _event(self, data: dict) -> np.ndarray:
        path = self.event_cache
        if not isinstance(path, str):
            path = path[int(np.asarray(data.get("observation/tactile_dataset", 0)))]
        if path is None:
            return np.float32(self.event_default)
        mm = self._memmaps.get(path)
        if mm is None:
            mm = np.load(path, mmap_mode="r")
            self._memmaps[path] = mm
        return np.asarray(mm[int(np.asarray(data["observation/tactile_index"]))], dtype=np.float32)

    def _features(self, data: dict) -> np.ndarray:
        """Returns compact AnyTouch2 features [2, 38, 768]."""
        if "observation/tactile_index" in data:
            if self.tactile_cache is None:
                raise ValueError("tactile_cache is required when training from cached features")
            path = self.tactile_cache
            if not isinstance(path, str):
                path = path[int(np.asarray(data.get("observation/tactile_dataset", 0)))]
            mm = self._memmaps.get(path)
            if mm is None:
                mm = np.load(path, mmap_mode="r")
                self._memmaps[path] = mm
            return np.asarray(mm[int(np.asarray(data["observation/tactile_index"]))])

        # Test-time touch ablation (evaluation only): OPENPI_TACTILE_ABLATION=<.npy of compact features [2, N, D]> replaces
        # every online tactile observation with that fixed frame (e.g. src/openpi/tactile/noncontact_tokens/<task>.npy,
        # a real no-contact frame), so the policy acts as if it never touched anything. Training (cache path) unaffected.
        abl = os.environ.get("OPENPI_TACTILE_ABLATION")
        if abl:
            fixed = self._memmaps.get(("ablation", abl))
            if fixed is None:
                fixed = np.load(abl)
                self._memmaps[("ablation", abl)] = fixed
            return np.asarray(fixed)

        enc = self._encoders.get(self.anytouch2_checkpoint)
        if enc is None:
            enc = at2.AnyTouch2Encoder(at2.AnyTouch2Config(checkpoint=self.anytouch2_checkpoint))
            self._encoders[self.anytouch2_checkpoint] = enc
        frames, bgs = [], []
        for side in ("left", "right"):
            hist = np.asarray(data[f"observation/{side}_tactile_history"])
            if self.repeat_current_frame:
                hist = np.repeat(hist[-1:], hist.shape[0], axis=0)
            frames.append(hist)
            bgs.append(np.asarray(data[f"observation/{side}_tactile_background"]))
        return enc.encode(np.stack(frames), np.stack(bgs))

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])
        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_image, wrist_image, np.zeros_like(base_image))
                image_masks = (np.True_, np.True_, np.False_)
            case _:
                raise ValueError(f"Unsupported model type: {self.model_type}")

        inputs = {
            "state": np.asarray(data["observation/state"], dtype=np.float32),
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }
        if self.tactile_mode is not None:
            tokens = at2.select_tokens(self._features(data), self.tactile_mode)  # [2, k, 768]
            inputs["tactile"] = tokens.reshape(-1, tokens.shape[-1]).astype(np.float32)
            inputs["tactile_mask"] = np.True_
            if self.contact_probe:
                closed = float(np.asarray(data["observation/state"])[7]) < self.contact_gripper_open
                inputs["contact"] = np.float32(closed) * self._probe_contact(tokens)
            else:
                inputs["contact"] = self._contact(data)
            if self.event_cache is not None and "observation/tactile_index" in data:
                inputs["tactile_event"] = self._event(data)
        elif self.contact_probe and ("observation/tactile_index" in data or "observation/left_tactile_history" in data):
            # vision-only model: touch is used only for the contact gate (training cache or online at inference)
            tokens = at2.select_tokens(self._features(data), self.contact_probe_mode)
            closed = float(np.asarray(data["observation/state"])[7]) < self.contact_gripper_open
            inputs["contact"] = np.float32(closed) * self._probe_contact(tokens)

        # Evaluation only: remove senses from the policy input, e.g. OPENPI_DROP_SENSES=grip,touch (docs/moe.md). Only
        # meaningful for models trained with sense dropout (Pi0Config.sense_drop_prob).
        drop = os.environ.get("OPENPI_DROP_SENSES")
        if drop and "observation/tactile_index" not in data:
            for s in drop.split(","):
                match s.strip():
                    case "top":
                        inputs["image_mask"]["base_0_rgb"] = np.False_
                    case "grip":
                        inputs["image_mask"]["left_wrist_0_rgb"] = np.False_
                    case "touch":
                        inputs["tactile_mask"] = np.False_
                    case _:
                        raise ValueError(f"Unknown sense in OPENPI_DROP_SENSES: {s!r}")

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt
        return inputs


@dataclasses.dataclass(frozen=True)
class OpenViTacOutputs(transforms.DataTransformFn):
    action_dim: int = 8

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}


def default_tactile_cache(repo_id: str, checkpoint: str = "checkpoint-4frames.pth") -> str:
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

    return str(HF_LEROBOT_HOME / repo_id / "tactile" / f"anytouch2_{pathlib.Path(checkpoint).stem}.npy")


def default_event_cache(repo_id: str, name: str = "jam") -> str | None:
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

    path = HF_LEROBOT_HOME / repo_id / "tactile" / f"event_{name}.npy"
    return str(path) if path.exists() else None


def default_contact_cache(repo_id: str, checkpoint: str = "checkpoint-4frames.pth") -> str | None:
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

    path = HF_LEROBOT_HOME / repo_id / "tactile" / f"contact_{pathlib.Path(checkpoint).stem}.npy"
    return str(path) if path.exists() else None
