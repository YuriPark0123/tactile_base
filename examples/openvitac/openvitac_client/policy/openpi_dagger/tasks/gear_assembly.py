"""gear_assembly DAgger plugin: red gear blocked above the shaft (teeth on teeth) -> lift, re-phase, re-insert, turn.

Base-policy failures (openvtla_gear_assembly, 3/20 on seeds 10000-10019): the red gear is lowered onto the shaft but
stops ~4.6 mm above its assembly height (its teeth rest on the blue gear's teeth: the in-hand yaw is ~2 deg off the
mesh phase). The policy starts the 45 deg turn anyway; with the gears half engaged the red gear walks 3-5 mm off-centre
and the blue gear turns < 30 deg.

Diagnostics (privileged): red_rel = red gear position minus its assembly target (m), red_xy = |red_rel[:2]|,
red_yaw = red gear yaw vs the target (deg), blue_yaw = blue gear yaw vs its reset pose (deg).
Trigger: near the shaft (red_xy < zone_xy) and either
  * blocked: block_dz_min < dz < block_dz_max with < stuck_progress of descent over the last stuck_window policy steps,
  * off-centre: down on the shaft (|dz| < seat_dz) but red_xy > off_xy.
Event rule (tactile label): blocked height (block_dz_min < dz < block_dz_max) or off-centre, near the shaft.
Goal: gear seated (dz < seated_dz) and the pair turned (|blue_yaw| >= 30 deg, opposite to red).
Recovery: re-target the red gear's mesh phase to the blue gear's current rotation (the pair turns 1:1 in opposite
directions), then task._insert_red_gear_onto_base() (lift, carry above the base, align phase, lower). If the gear is
still not seated (it is often tilted in the hand after the policy pressed it onto the teeth): release, retreat,
re-grasp with the scripted approach and insert again. Then the scripted 45 deg wrist turn with the task's gear drive,
as in _play_once (the demonstrations).

r4 triggers (on-policy collection with the DAgger+event r3 model; off unless their windows are > 0 in the config). The
r3 event model's 100-episode failures (seeds 10000-10099) fall into states the r1/r2 triggers never saw:
  * seated_not_turning (7/28): gear held and down on the shaft (dz < block_dz_min, centred) but the pair has not turned
    for turn_stall_steps policy steps -> the scripted 45 deg turn only.
  * stalled_above_shaft (9/28): gear held 1-6 cm above the base, near the shaft, not descending for lift_stall_steps
    -> the r1/r2 recovery (re-insert, wiggle / release + re-grasp if needed, turn).
  * released_near_shaft (5/28): the policy opened the gripper next to the shaft (it imitates the expert's
    release-and-regrasp) and never grasped again, release_stall_steps -> re-grasp in place, re-insert if still up, turn.
  * gear_lost (4/28): gripper closed on nothing (the gear slipped out) for lost_stall_steps after it had been held
    -> re-grasp wherever the gear lies, insert, turn.
Gripper opening (left finger, m): ~0.0106 on the gear, 0 closed on nothing, 0.039 open, 0.02 at reset.
The tactile event label stays `blocked` (a contact property: teeth on teeth / off-centre); the new segments add on-policy
positives and, above all, contrasting seated-and-held frames (label 0) followed by the turn.
"""
from __future__ import annotations

import numpy as np


class Expert:
    def __init__(self, cfg: dict):
        self.zone_xy = float(cfg.get("zone_xy", 0.006))
        self.block_dz_min = float(cfg.get("block_dz_min", 0.0025))
        self.block_dz_max = float(cfg.get("block_dz_max", 0.010))
        self.stuck_window = int(cfg.get("stuck_window", 10))
        self.stuck_progress = float(cfg.get("stuck_progress", 0.0003))
        self.seat_dz = float(cfg.get("seat_dz", 0.005))
        self.off_xy = float(cfg.get("off_xy", 0.0025))
        self.seated_dz = float(cfg.get("seated_dz", 0.002))
        self.regrasp_dz = float(cfg.get("regrasp_dz", 0.002))  # settled re-insert above this -> release + re-grasp
        self.settle_steps = int(cfg.get("settle_steps", 30))  # steps to let the gear settle before judging the insert
        self.wiggle_deg = [float(x) for x in cfg.get("wiggle_deg", [2, -2, 4, -4, 6, -6])]
        self.wiggle_press = float(cfg.get("wiggle_press", 0.0005))  # m pressed below the target height
        self.regrasp_lift = float(cfg.get("regrasp_lift", 0.03))
        # r4 triggers (0 = off)
        self.turn_stall_steps = int(cfg.get("turn_stall_steps", 0))
        self.turn_progress_deg = float(cfg.get("turn_progress_deg", 2.0))
        self.lift_stall_steps = int(cfg.get("lift_stall_steps", 0))
        self.lift_dz_max = float(cfg.get("lift_dz_max", 0.06))
        self.lift_xy_max = float(cfg.get("lift_xy_max", 0.02))
        self.lift_progress = float(cfg.get("lift_progress", 0.001))
        self.release_stall_steps = int(cfg.get("release_stall_steps", 0))
        self.lost_stall_steps = int(cfg.get("lost_stall_steps", 0))
        self.grip_held = (float(cfg.get("grip_held_min", 0.005)), float(cfg.get("grip_held_max", 0.016)))
        self.grip_open = float(cfg.get("grip_open", 0.03))
        self.grip_empty = float(cfg.get("grip_empty", 0.003))
        # r5 contact-state contrast (0 = off): just before the held red gear reaches the teeth, turn the blue gear by
        # +-phase_perturb_deg (half the 12 deg tooth pitch; unrecorded) in a random half of the episodes, so that the
        # red gear lands on the blue gear's teeth (blocked) about as often as it seats. The two states look almost the
        # same to the cameras (~4.5 mm apart) but call for different actions (wiggle vs turn) -> tactile decides.
        # The robot is not moved (r5 smoke seed 20190: turning the wrist instead made the policy hover 17 mm up).
        self.phase_perturb_prob = float(cfg.get("phase_perturb_prob", 0.0))
        self.phase_perturb_deg = float(cfg.get("phase_perturb_deg", 6.0))
        self.phase_perturb_dz = tuple(float(x) for x in cfg.get("phase_perturb_dz", [0.006, 0.015]))
        # "reinsert" (r1/r2): lift, re-phase, insert again; "wiggle_first": wiggle in place (the minimal action for
        # teeth-on-teeth), fall back to the full recovery only if it is still up
        self.blocked_recovery = str(cfg.get("blocked_recovery", "reinsert"))
        self.flush_actions = False  # read by the collector: drop the policy's pending action chunk / ensemble
        self._perturb_seed = None
        self._perturb_plan: tuple[bool, float] | None = None
        self._perturbed = 0.0
        self._reset_hist()

    def _reset_hist(self):
        self._dz_hist: list[float] = []
        self._yaw_hist: list[float] = []
        self._xy_hist: list[float] = []
        self._held_hist: list[bool] = []
        self._open_hist: list[bool] = []
        self._empty_hist: list[bool] = []
        self._ever_held = False

    def reset(self):
        self._reset_hist()
        self._perturbed = 0.0

    def diag(self, task) -> dict:
        target = getattr(task, "_red_gear_assembly_target_pose", None)
        if target is None:
            return {"red_rel": np.full(3, np.nan, np.float32), "red_xy": np.nan, "red_yaw": np.nan, "blue_yaw": np.nan,
                    "grip": np.nan, "phase_perturbed": self._perturbed}
        rel = np.asarray(task.red_gear.get_pose().p - target.p, np.float32)
        _, _, _, red_yaw = task._get_actor_turn_result(task.red_gear, target)
        blue_ref = getattr(task, "_reset_blue_pose", None)
        if blue_ref is None:
            blue_ref = getattr(task, "initial_blue_pose", None)
        _, _, _, blue_yaw = task._get_actor_turn_result(task.blue_gear, blue_ref)
        try:
            grip = float(task._robot_manager.get_gripper_qpos())
        except Exception:
            grip = float("nan")
        return {"red_rel": rel, "red_xy": float(np.linalg.norm(rel[:2])), "red_yaw": float(red_yaw),
                "blue_yaw": float(blue_yaw), "grip": grip, "phase_perturbed": self._perturbed}

    def _blocked_height(self, d) -> bool:
        dz = float(d["red_rel"][2])
        return bool(np.isfinite(dz) and d["red_xy"] < self.zone_xy and self.block_dz_min < dz < self.block_dz_max)

    def _off_centre(self, d) -> bool:
        dz, xy = float(d["red_rel"][2]), d["red_xy"]
        return bool(np.isfinite(dz) and abs(dz) < self.seat_dz and self.off_xy < xy < 4 * self.zone_xy)

    def event_rule(self, d) -> bool:
        return self._blocked_height(d) or self._off_centre(d)

    def goal_reached(self, d) -> bool:
        red, blue, dz = d["red_yaw"], d["blue_yaw"], float(d["red_rel"][2])
        return bool(np.isfinite(dz) and dz < self.seated_dz and abs(blue) >= 30.0 and red * blue < 0.0)

    def _maybe_phase_perturb(self, task, d) -> bool:
        if self.phase_perturb_prob <= 0 or self._perturbed:
            return False
        seed = int(task.cfg.seed)
        if self._perturb_seed != seed:
            rng = np.random.default_rng(seed + 104729)
            self._perturb_seed = seed
            self._perturb_plan = (bool(rng.random() < self.phase_perturb_prob), float(rng.choice([-1.0, 1.0])))
        do, sign = self._perturb_plan
        dz = float(d["red_rel"][2])
        g = float(d.get("grip", np.nan))
        held = bool(np.isfinite(g) and self.grip_held[0] < g < self.grip_held[1])
        if not (do and held and np.isfinite(dz) and d["red_xy"] < self.zone_xy
                and self.phase_perturb_dz[0] < dz < self.phase_perturb_dz[1]):
            return False
        ang = np.deg2rad(sign * self.phase_perturb_deg)
        new_blue = task._rotate_pose_about_world_z(task.blue_gear.get_pose(), ang)
        task.blue_gear.set_pose(new_blue)
        task._actor_manager.update(dt=0.0)
        # The blue gear's reference poses are left as they are: the recovery re-phases the red gear from the blue gear's
        # rotation since reset (which now includes the perturbation), and the turn result is re-referenced at the start
        # of the turn (_record_turn_initial_gear_poses). The 6 deg offset only shifts the |blue yaw| >= 30 goal check of
        # a ~45 deg turn. (r5 smoke seed 20190: moving the references made every re-insert land on the teeth again.)
        self._perturbed = sign
        print(f"[dagger] phase perturbation: blue gear {sign * self.phase_perturb_deg:+.1f} deg at dz {dz * 1000:.1f} mm",
              flush=True)
        return True

    @staticmethod
    def _run(h: list[bool], n: int) -> bool:
        return n > 0 and len(h) >= n and all(h[-n:])

    def trigger(self, task, d) -> str | None:
        if self._maybe_phase_perturb(task, d):
            d.update(self.diag(task))
            self._dz_hist, self._yaw_hist, self._xy_hist = [], [], []  # windows restart from the perturbed state
        dz = float(d["red_rel"][2])
        if not np.isfinite(dz):
            return None
        self._dz_hist.append(dz)
        self._yaw_hist.append(abs(float(d["red_yaw"])))
        self._xy_hist.append(float(d["red_xy"]))
        g = float(d.get("grip", np.nan))
        held = bool(np.isfinite(g) and self.grip_held[0] < g < self.grip_held[1])
        self._held_hist.append(held)
        self._open_hist.append(bool(np.isfinite(g) and g > self.grip_open))
        self._empty_hist.append(bool(np.isfinite(g) and g < self.grip_empty))
        self._ever_held = self._ever_held or held
        if self._off_centre(d):
            return "seated_off_centre"
        w = self._dz_hist[-self.stuck_window:]
        if self._blocked_height(d) and len(w) == self.stuck_window and (w[0] - min(w)) < self.stuck_progress:
            return "blocked_above_shaft"
        if abs(float(d["blue_yaw"])) >= 30.0:  # pair already turned: nothing left to fix
            return None
        n = self.turn_stall_steps
        if (n > 0 and self._run(self._held_hist, n) and dz < self.block_dz_min and d["red_xy"] < self.off_xy
                and max(self._yaw_hist[-n:]) - min(self._yaw_hist[-n:]) < self.turn_progress_deg):
            return "seated_not_turning"
        n = self.lift_stall_steps
        # held still above the shaft for the whole window: the gear stayed in the zone and neither its height nor its
        # horizontal position changed by more than lift_progress (r4 seeds 20062/20063: an xy-only check fired while
        # the policy was still carrying the gear in and lifting it)
        if (n > 0 and self._run(self._held_hist, n) and len(self._xy_hist) >= n
                and all(self.block_dz_max <= z < self.lift_dz_max for z in self._dz_hist[-n:])
                and max(self._xy_hist[-n:]) < self.lift_xy_max
                and max(self._dz_hist[-n:]) - min(self._dz_hist[-n:]) < self.lift_progress
                and max(self._xy_hist[-n:]) - min(self._xy_hist[-n:]) < self.lift_progress):
            return "stalled_above_shaft"
        n = self.release_stall_steps
        if (n > 0 and self._ever_held and self._run(self._open_hist, n) and d["red_xy"] < 2 * self.zone_xy
                and dz < self.block_dz_max):
            return "released_near_shaft"
        n = self.lost_stall_steps
        if n > 0 and self._ever_held and self._run(self._empty_hist, n):
            return "gear_lost"
        return None

    def _dz(self, task) -> float:
        return float(self.diag(task)["red_rel"][2])

    def _wiggle(self, task):
        """Teeth on teeth: holding the gear, turn it to +-2, +-4, +-6 deg (half the 12 deg tooth pitch) from where it
        sits and press it down at each phase until it drops onto the shaft. The blue gear can turn by a few degrees
        while the red one is pushed onto it (r2 seed 20040: 0.6 deg at the takeover, 2.7 deg after the re-insert), so
        the pre-computed phase can be off by more than the mesh tolerance."""
        cur = 0.0
        for target in self.wiggle_deg:
            if not task.plan_success:
                return
            dz = self._dz(task)
            task.move(task.atom.move_by_displacement(rpy=[0.0, 0.0, np.deg2rad(target - cur)], xyz_coord="local"),
                      tag="dagger_wiggle_red_gear", delay=False, time_dilation_factor=0.5)
            cur = target
            press = min(dz, 0.003) + self.wiggle_press
            task.move(task.atom.move_by_displacement(z=-press, xyz_coord="world"),
                      tag="dagger_press_red_gear", delay=False, time_dilation_factor=0.5)
            task.delay(self.settle_steps // 3)
            if self._dz(task) <= self.regrasp_dz:
                return
            # back to the same hand height (the gear is still on the teeth) before turning to the next phase
            task.move(task.atom.move_by_displacement(z=press, xyz_coord="world"),
                      tag="dagger_unpress_red_gear", delay=False, time_dilation_factor=0.5)

    def _rephase_in_place(self, task):
        """Teeth on teeth with the phase error known: turn the held gear by the mesh phase error (the pair meshes 1:1 in
        opposite directions -> the red gear's target phase is -blue_yaw), wrapped to the nearest tooth (12 deg pitch),
        then press it down. The minimal correct action for the blocked state."""
        d = self.diag(task)
        if not (np.isfinite(d["blue_yaw"]) and np.isfinite(d["red_yaw"])):
            return
        delta = (-d["blue_yaw"]) - d["red_yaw"]
        delta = (delta + 6.0) % 12.0 - 6.0
        task.move(task.atom.move_by_displacement(rpy=[0.0, 0.0, np.deg2rad(delta)], xyz_coord="local"),
                  tag="dagger_rephase_red_gear", delay=False, time_dilation_factor=0.5)
        press = min(self._dz(task), 0.006) + self.wiggle_press
        task.move(task.atom.move_by_displacement(z=-press, xyz_coord="world"),
                  tag="dagger_press_red_gear", delay=False, time_dilation_factor=0.5)
        task.delay(self.settle_steps // 3)

    def _turn(self, task):
        task._record_turn_initial_gear_poses()
        task._start_gear_drive()
        task.move(
            task.atom.move_by_displacement(rpy=[0.0, 0.0, np.pi / 4], xyz_coord="local"),
            tag="dagger_turn_red_gear",
            delay=False,
            time_dilation_factor=0.5,
            constraint_pose=[0, 0, 0, 1, 1, 1],
        )
        task._sync_driven_gears_to_gripper()
        task._step(is_save=True)
        task._stop_gear_drive()
        task.delay(10)

    def recover(self, task, reason: str):
        if reason == "seated_not_turning":
            self._turn(task)
            return
        if reason == "blocked_above_shaft" and self.blocked_recovery == "wiggle_first":
            self._rephase_in_place(task)
            if task.plan_success and self._dz(task) > self.regrasp_dz:
                self._wiggle(task)
            if task.plan_success and self._dz(task) <= self.regrasp_dz:
                self._turn(task)
                return
        if reason in ("released_near_shaft", "gear_lost"):
            # get the gear back in hand where it lies (the scripted approach uses its current pose)
            task.move(task.atom.open_gripper(0.5), tag="dagger_open_for_regrasp", delay=False)
            task.move(task.atom.move_by_displacement(z=self.regrasp_lift, xyz_coord="world"), tag="dagger_retreat",
                      delay=False, time_dilation_factor=0.5)
            task._grasp_red_gear(enable_drive=False)
            if not task.plan_success:
                return
            if self._dz(task) <= self.regrasp_dz:
                self._turn(task)
                return
        # The pair meshes 1:1 in opposite directions: if the blue gear has turned by b, the red gear's mesh phase is -b.
        d = self.diag(task)
        target = task._red_gear_assembly_target_pose
        if np.isfinite(d["blue_yaw"]) and abs(d["blue_yaw"]) > 0.05:
            task._red_gear_assembly_target_pose = task._rotate_pose_about_world_z(target, np.deg2rad(-d["blue_yaw"]))
        task._insert_red_gear_onto_base()
        # judge the insertion after the gear has settled (it slides down slowly over ~30 recorded frames)
        task.delay(self.settle_steps)
        if self._dz(task) > self.regrasp_dz and task.plan_success:
            self._wiggle(task)
        if self._dz(task) > self.regrasp_dz and task.plan_success:
            # still up: let go -- released, the gear usually slides down onto the teeth phase by itself (r2 seeds
            # 20032/20035: 3.9 mm while held -> -1.4 mm once released) -- then grasp it again where it is. Only if it is
            # still up after that, insert again (the scripted insert first lifts the gear by 3 cm).
            task.move(task.atom.open_gripper(0.5), tag="dagger_release_red_gear", delay=False)
            task.delay(self.settle_steps)
            task.move(task.atom.move_by_displacement(z=self.regrasp_lift, xyz_coord="world"), tag="dagger_retreat",
                      delay=False, time_dilation_factor=0.5)
            task._grasp_red_gear(enable_drive=False)
            if self._dz(task) > self.regrasp_dz and task.plan_success:
                task._insert_red_gear_onto_base()
                task.delay(self.settle_steps)
        self._turn(task)

    def after_recover(self, task):
        self._reset_hist()
