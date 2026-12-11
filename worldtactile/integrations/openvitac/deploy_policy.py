"""OpenViTac adapter for the WorldTactile policy server (runs inside the simulator environment).

Keeps the tactile frames of the episode so each request carries, per finger, the 4-frame clip
(t - 3s, t - 2s, t - s, t) with s = clip_stride, asks the server for a 50-step chunk of absolute joint targets
(7 arm joints + gripper finger position), executes the first `execute_steps` with take_action(qpos), then re-plans.
For the server's tactile prediction log, a request also carries the clip that ends at an earlier request's
frame + target_offset once that window has been observed.
"""
import io
import types
from collections import deque
from multiprocessing.connection import Client

import numpy as np
import torch

from .._base_policy import BasePolicy


def _np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _image(x):
    a = _np(x)
    if a.ndim == 4:
        a = a[0]
    if a.shape[0] == 3 and a.shape[-1] != 3:
        a = np.transpose(a, (1, 2, 0))
    if np.issubdtype(a.dtype, np.floating) and a.max() <= 1.0:
        a = a * 255.0
    return np.ascontiguousarray(np.clip(a, 0, 255).astype(np.uint8)[..., :3])


# Expert hand-over (deploy option `handover: true`, diagnostic setting, not the benchmark protocol): at the start of
# an episode the scripted expert runs until just before the stage named here, then the policy takes over - the
# UniVTAC setting, where the policy only performs the contact phase. The training data are trimmed to the same point.
HANDOVER_STAGE = {
    "insert_USB": ("move", "move_usb_to_play_pre_insert"),                     # USB carried above the red slot
    "gear_assembly": ("move", "lower_and_align_red_gear_phase_above_insert"),  # red gear carried above the shaft
    "empty_can_selection": ("move", "close_"),                                 # gripper around the first can
    "grasp_chip": ("_move_held_chip_linear", "lower_intact_chip_into_tray"),   # chip carried above the plate
}


# `handover: grasp`: hand over just before the expert closes the gripper on the object (the policy also grasps).
HANDOVER_STAGE_GRASP = {
    "grasp_chip": ("_staged_tactile_close", ""),   # gripper lowered around the chip, before the tactile-staged close
    "empty_can_selection": ("move", "close_"),
}


class _Handover(BaseException):  # BaseException: not swallowed by the expert's own `except Exception`
    pass


def _pack(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


class Policy(BasePolicy):
    def __init__(self, args):
        self.args = args
        self.cameras = list(args.get("cameras", ["head", "wrist"]))
        self.execute_steps = int(args.get("execute_steps", 25))
        self.stride = int(args.get("clip_stride", 8))
        self.tactile_key = str(args.get("tactile_key", "rgb_marker"))
        handover = args.get("handover", False)
        self.handover = bool(handover)
        self.handover_stages = HANDOVER_STAGE_GRASP if str(handover) == "grasp" else HANDOVER_STAGE
        # physics_steps: 120 Hz physics steps per policy action. 1 = the benchmark's eval setting; 2 = the timing of
        # the 60 Hz demonstrations (midpoint, then target; only the second step counts toward step_lim) - diagnostic.
        self.physics_steps = int(args.get("physics_steps", 1))
        self.conn = Client((args.get("server_host", "127.0.0.1"), int(args.get("server_port", 6123))),
                           authkey=b"worldtactile")
        self.model = None
        self.reset()

    def reset(self):
        self.queue = deque()
        self.tac = {"left": [], "right": []}
        self.first_request = True
        self.handover_failed = False
        self.request_frames = []  # frames of requests whose target window has not been sent yet
        self.request_steps = {}   # request frame -> action step sent with that request
        self.target_offset = 24   # updated from the server's reply

    def _record_tactile(self, observation):
        for side in ("left", "right"):
            self.tac[side].append(_image(observation["tactile"][f"{side}_tactile"][self.tactile_key]))

    def _clip(self, side, end=None):
        frames = self.tac[side]
        end = len(frames) - 1 if end is None else end
        return np.stack([frames[max(0, end - k * self.stride)] for k in (3, 2, 1, 0)])

    def _request(self, task, observation):
        req = {c: _image(observation["observation"][c]["rgb"]) for c in self.cameras}
        req.update(tac_left=self._clip("left"), tac_right=self._clip("right"),
                   episode_start=np.array(int(self.first_request)),
                   joint=_np(observation["embodiment"]["joint"]).astype(np.float32).reshape(-1)[:8],
                   instruction=np.array(str(getattr(task, "instruction", "") or "")),
                   task=np.array(type(task).__module__.split(".")[-1]),
                   seed=np.array(int(getattr(task.cfg, "seed", -1))), step=np.array(int(task.take_action_cnt)))
        now = len(self.tac["left"]) - 1
        done = [f for f in self.request_frames if f + self.target_offset <= now]
        if done:
            f = max(done)
            end = f + self.target_offset
            # the server keys its pending predictions by the request's action step, not by our frame index (they
            # differ by the expert frames when the expert hands over)
            req.update(tac_left_target=self._clip("left", end), tac_right_target=self._clip("right", end),
                       target_step=np.array(end), target_pred_step=np.array(self.request_steps.get(f, f)))
            self.request_frames = [g for g in self.request_frames if g > f]
        self.first_request = False
        self.request_frames.append(now)
        self.request_steps[now] = int(task.take_action_cnt)
        self.conn.send_bytes(_pack(**req))
        reply = np.load(io.BytesIO(self.conn.recv_bytes()))
        self.target_offset = int(reply["target_offset"])
        return reply["actions"]

    def _run_expert_until_handover(self, task):
        """Run the scripted expert until the hand-over stage, recording tactile frames at 60 Hz for the clip history."""
        name = type(task).__module__.split(".")[-1]
        method, prefix = self.handover_stages[name]
        orig, orig_step = getattr(task, method), task._step
        counter = {"n": 0}

        def guarded(this, *a, **kw):
            tag = kw.get("tag", a[1] if len(a) > 1 else "")
            if str(tag).startswith(prefix):
                raise _Handover()
            return orig(*a, **kw)

        def recording_step(this, *a, **kw):
            out = orig_step(*a, **kw)
            counter["n"] += 1
            if counter["n"] % 2 == 0:  # the demonstrations store every second 120 Hz physics step
                self._record_tactile(task._get_observations())
            return out

        setattr(task, method, types.MethodType(guarded, task))
        task._step = types.MethodType(recording_step, task)
        reached = False
        # Run the expert as in data collection: in eval mode, BaseTask.move() only uses the adaptive (tactile-depth)
        # grasp and percent gripper targets while the task is in its pre-move phase; in the policy phase it treats
        # gripper targets as raw joint positions, and the expert does not grasp the object.
        task._set_phase(task.PHASE_PRE_MOVE)
        try:
            task.pre_move()
            task._play_once()
        except _Handover:
            reached = True
        finally:
            setattr(task, method, orig)
            task._step = orig_step
            task._set_phase(task.PHASE_POLICY)
            task.policy_start_step = int(task.step_count)
            task.policy_step_count = 0
        held = None
        obj = None if self.handover_stages is HANDOVER_STAGE_GRASP else \
            {"insert_USB": "prism", "gear_assembly": "red_gear", "grasp_chip": "active_chip"}.get(name)
        if reached and obj is not None and hasattr(task, obj):
            # is the object actually in the gripper? (the expert can miss or drop it; such episodes are flagged)
            try:
                o, e = getattr(task, obj).get_pose(), task._robot_manager.get_ee_pose()
                p_obj = np.asarray(getattr(o, "p", o), dtype=float).reshape(-1)[:3]
                p_ee = np.asarray(getattr(e, "p", e), dtype=float).reshape(-1)[:3]
                held = dict(object_ee_distance=float(np.linalg.norm(p_obj - p_ee)), object_z=float(p_obj[2]))
            except Exception as exc:  # diagnostics only
                held = dict(error=repr(exc))
        task.metadata["handover"] = dict(stage=prefix, reached=reached, expert_frames=len(self.tac["left"]),
                                         plan_success=bool(getattr(task, "plan_success", True)), held=held)
        print(f"[worldtactile] hand-over before '{prefix}': reached={reached}, expert frames={len(self.tac['left'])}",
              flush=True)
        return reached

    def eval(self, task, observation):
        if self.handover and self.first_request and not self.handover_failed:
            if not self._run_expert_until_handover(task):
                self.handover_failed = True  # recorded in metadata; the episode then runs out holding still (a failure)
            observation = task._get_observations()
        if self.handover_failed:
            hold = _np(observation["embodiment"]["joint"]).astype(np.float32).reshape(-1)[:8]
            return task.take_action(torch.from_numpy(hold).to(task.device), action_type="qpos")
        self._record_tactile(observation)
        if not self.queue:
            self.queue.extend(self._request(task, observation)[: self.execute_steps])
        a = np.asarray(self.queue.popleft(), dtype=np.float32)[:8]
        a[7] = np.clip(a[7], 0.0, float(getattr(task._robot_manager, "gripper_max_qpos", 0.039)))
        if self.physics_steps == 2 and task.take_action_cnt < task.cfg.step_lim and not task.eval_success:
            cur = _np(observation["embodiment"]["joint"]).astype(np.float32).reshape(-1)[:8]
            mid = torch.from_numpy((cur + a) / 2).to(task.device)
            task._robot_manager.set_arm(mid[:-1], vel=None, force=True)
            task._robot_manager.set_gripper(mid[-1], force=True)
            task._step()
        return task.take_action(torch.from_numpy(a).to(task.device), action_type="qpos")

    def close(self):
        self.conn.close()
