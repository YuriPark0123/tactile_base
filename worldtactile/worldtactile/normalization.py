"""State / action normalization (openpi-style quantile normalization to [-1, 1]).

state    joint[t] (9)                       -> quantile-normalized with q01/q99 over all frames, clipped to [-1, 1]
actions  joint[t+1 .. t+H] (H, D)           -> arm joints 0..6 as deltas joint[t+k] - joint[t], quantile-normalized
                                               with either per-task, per-chunk-index q01/q99 (delta_q01__<task>,
                                               (H, D)) or, as in openpi, one pooled q01/q99 per joint over all tasks
                                               and chunk positions (delta_q01, (D,));
                                               gripper dimensions (7..) absolute, quantile-normalized with q01/q99
A run's statistics are saved as norm_stats.npz next to its checkpoints.
"""
import numpy as np

ARM = 7  # arm joints; joints 7 and 8 are the fingers


def load_norm_stats(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _q(x, lo, hi):
    return 2 * (x - lo) / (hi - lo) - 1


def _q_inv(x, lo, hi):
    return (x + 1) / 2 * (hi - lo) + lo


def _delta_range(task, stats):
    if f"delta_q01__{task}" in stats:
        return stats[f"delta_q01__{task}"][:, :ARM], stats[f"delta_q99__{task}"][:, :ARM]
    return stats["delta_q01"][None, :ARM], stats["delta_q99"][None, :ARM]


def normalize_state(state, stats):
    return np.clip(_q(state, stats["q01"], stats["q99"]), -1, 1).astype(np.float32)


def normalize_actions(actions, state, task, stats):
    """Absolute joint chunk (H, D) and the current joints (D,) -> model space (H, D)."""
    out = _q(actions, stats["q01"], stats["q99"])
    d = actions[:, :ARM] - state[None, :ARM]
    out[:, :ARM] = _q(d, *_delta_range(task, stats))
    return out.astype(np.float32)


def denormalize_actions(x, state, task, stats):
    """Model-space chunk (H, D) -> absolute joint targets (H, D); inverse of normalize_actions."""
    out = _q_inv(x, stats["q01"], stats["q99"])
    out[:, :ARM] = state[None, :ARM] + _q_inv(x[:, :ARM], *_delta_range(task, stats))
    return out
