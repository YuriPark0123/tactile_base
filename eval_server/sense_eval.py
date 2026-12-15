"""Evaluate the per-sense MoE models (yrpark/*_sense*) as they are uploaded (2026-12-12).

One loop, one model at a time:
  * a poll thread looks at HF every 5 min and downloads every new, completely uploaded model;
  * the main loop evaluates seeds 10000.. up to TARGET episodes. As soon as a new model is downloaded, the running
    evaluation is stopped (once it has MIN_EPS episodes) and the new model starts;
  * nothing new: go on with the model that has the fewest episodes, all to FIRST_GOAL first, then to TARGET. Episodes are
    never repeated.
The evaluation itself runs in a child process (--worker) that reuses eval_queue.py's functions.
Files: sense_status.txt (now), sense_results.txt (per model), sense_eval.log. Started by run_sense_eval.sh (restarts it).
"""
import datetime
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time

import eval_queue as eq

L = eq.L
TARGET, FIRST_GOAL, MIN_EPS, POLL_S, TICK_S, KEEP_FREE_GB = 50, 50, 20, 300, 15, 45
NAME = re.compile(r"^yrpark/(openvtla|pi05-vision)-.*-dagger(_sel)?(_sense_nodrop(_dense)?|_touchmoe)-")  # nodrop only from 2026-12-13; _dense = top_k 3
STATUS, RESULTS = L / "sense_status.txt", L / "sense_results.txt"
eq.STATUS = L / "sense_worker_status.txt"  # do not touch the old queue's files

lock = threading.Lock()
CURRENT = [None]  # rid being evaluated (never deleted for disk space)
models: dict[str, dict] = {}  # rid -> info (+ "dir" once downloaded, "created")


def log(msg):
    print(f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def uploaded(rid):
    """Steps with a complete upload (an upload in progress has no manifest yet or is too small)."""
    files = {s.rfilename: s.size or 0 for s in eq.api.model_info(rid, files_metadata=True).siblings}
    out = []
    for step in sorted({f.split("/")[0] for f in files if f.split("/")[0].isdigit()}, key=int):
        size = sum(v for f, v in files.items() if f.startswith(f"{step}/params/"))
        if (size > 5e9 and f"{step}/params/_METADATA" in files and f"{step}/params/manifest.ocdbt" in files
                and any(f.startswith(f"{step}/assets/") and f.endswith("norm_stats.json") for f in files)):
            out.append(step)
    return out


def poll_once(names):
    # every complete step folder is its own model: step 2999 keeps the repo id as key, a later step (e.g. 4999, longer
    # training pushed to the same repo) is "<repo>@<step>" with tag suffix "-<k>k"; created = when the step appeared
    for m in sorted(eq.api.list_models(author="yrpark", full=True), key=lambda m: m.created_at):
        if not NAME.match(m.id):
            continue
        for step in uploaded(m.id):
            key = m.id if step == "2999" else f"{m.id}@{step}"
            if models.get(key, {}).get("dir"):
                continue
            if SKIP.exists() and key in SKIP.read_text().split():  # skipped models are never downloaded
                continue
            info = eq.parse(m.id, names)
            if info is None:
                log(f"ALERT {m.id}: no matching config")
                break
            created = str(m.created_at) if step == "2999" else str(m.last_modified)
            info |= {"step": step, "n": TARGET, "created": created, "repo": m.id}
            if step != "2999":
                info |= {"rid": key, "tag": f"{info['tag']}-{(int(step) + 1) // 1000}k"}
            log(f"new model {key} (step {step}), downloading")
            free_disk(CURRENT[0])
            d = eq.download(info)
            if d is None:
                log(f"ALERT {key}: download failed, will retry")
                continue
            with lock:
                models[key] = {**info, "dir": str(d)}
            log(f"downloaded {key} ({eq.free_gb():.0f} GB free)")


def poller(names):
    while True:
        try:
            poll_once(names)
        except Exception as e:  # HF hiccup: next round
            log(f"poll failed: {type(e).__name__}: {e}")
        time.sleep(POLL_S)


def outcome(info):
    """(successes, episodes) so far, from the simulator logs."""
    if info["task"] == "grasp_chip":
        p = eq.OV / f"eval_result/openpi/grasp_chip/{info['tag']}/summary.json"
        try:
            r = [x["result"] for x in json.loads(p.read_text())["seeds"].values()]
        except (OSError, ValueError):
            r = []
        return r.count("success"), r.count("success") + r.count("fail")
    runs = L / f"evalnew_{info['tag']}_dirs.txt"
    res = {}
    for d in runs.read_text().split() if runs.exists() else []:
        p = pathlib.Path(d) / "log.log"
        if p.exists():
            res |= dict(re.findall(r"Seed (\d+) (success|failed)", p.read_text(errors="ignore")))
    return sum(v == "success" for v in res.values()), len(res)


# test-time trace (OPENPI_MOE_TRACE): every model gets TRACE_EPS traced episodes before plain balancing goes on.
# TRACE_BASE: per model, its episode count when it was first evaluated with tracing on.
TRACE_EPS = 20  # also the minimum stay per model visit
SKIP = L / "sense_skip.txt"  # model keys (one per line) not to evaluate any more
TRACE_BASE = L / "trace_base.json"


def traced(rid, counts):
    base = json.loads(TRACE_BASE.read_text()) if TRACE_BASE.exists() else {}
    return counts[rid] - base[rid] if rid in base else 0


def choose(ms, counts, given_up):
    """New models first, in upload order; then models with < TRACE_EPS traced episodes; then the fewest episodes."""
    skip = set(SKIP.read_text().split()) if SKIP.exists() else set()  # editable while running
    todo = [m for m in ms.values() if counts[m["rid"]] < TARGET and m["rid"] not in given_up and m["rid"] not in skip]
    new = [m for m in todo if counts[m["rid"]] == 0]
    if new:
        return min(new, key=lambda m: m["created"])
    need = [m for m in todo if traced(m["rid"], counts) < TRACE_EPS]
    if need:
        return min(need, key=lambda m: (traced(m["rid"], counts), counts[m["rid"]]))
    return min(todo, key=lambda m: counts[m["rid"]], default=None)


def should_switch(cur, ms, counts, given_up):
    skip = set(SKIP.read_text().split()) if SKIP.exists() else set()
    if cur["rid"] in skip:
        return True
    others = [r for r in ms if r != cur["rid"] and r not in given_up and counts[r] < TARGET and r not in skip]
    n = counts[cur["rid"]]
    if 0 in [counts[r] for r in others] and n >= MIN_EPS:
        return True
    if traced(cur["rid"], counts) < TRACE_EPS:
        return False  # finish this model's traced episodes first
    if any(traced(r, counts) < TRACE_EPS for r in others):
        return True
    return n >= FIRST_GOAL and any(counts[r] < FIRST_GOAL for r in others)


def snapshot():
    with lock:
        ms = dict(models)
    out = {r: outcome(m) for r, m in ms.items()}
    return ms, out


def report(current, out):
    now = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}"
    lines = [f"{r.split('/')[1]} {s}/{n} ({100 * s / n:.0f}%)" if n else f"{r.split('/')[1]} 0/0" for r, (s, n) in out.items()]
    STATUS.write_text("\n".join([f"updated: {now}", f"current: {current}", *lines]) + "\n")
    RESULTS.write_text("\n".join(lines) + "\n")


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    for pat in ("scripts/eval_policy.py", "scripts/run_force_seeds.py", "scripts/serve_policy.py"):
        eq.kill_pattern(pat)
    time.sleep(10)


def free_disk(keep):
    """Below KEEP_FREE_GB: delete the checkpoints of finished models (they stay on HF)."""
    ms, out = snapshot()
    # most-evaluated first; any model may go (the worker downloads it again from HF when its turn comes)
    for r, m in sorted(ms.items(), key=lambda kv: -out[kv[0]][1]):
        if eq.free_gb() < KEEP_FREE_GB and r != keep and (eq.CK_DIR / m["tag"]).exists():
            eq.shutil.rmtree(eq.CK_DIR / m["tag"], ignore_errors=True)
            log(f"deleted local checkpoint {m['tag']} for disk ({eq.free_gb():.0f} GB free)")


def start_worker(info):
    return subprocess.Popen([sys.executable, __file__, "--worker", json.dumps(info)], start_new_session=True,
                            stdout=open(L / f"sense_worker_{info['tag']}.log", "a"), stderr=subprocess.STDOUT)


def main():
    for pat in ("sense_eval.py --worker", "scripts/eval_policy.py", "scripts/run_force_seeds.py", "scripts/serve_policy.py"):
        eq.kill_pattern(pat)  # left over from a previous run of this script
    names = eq.config_names()
    log(f"start; {sum('_sense' in n for n in names)} sense configs known")
    threading.Thread(target=poller, args=(names,), daemon=True).start()
    fails, given_up = {}, set()
    while True:
        ms, out = snapshot()
        cur = choose(ms, {r: n for r, (_, n) in out.items()}, given_up)
        if cur is None:
            report("waiting for uploads", out)
            time.sleep(TICK_S)
            continue
        CURRENT[0] = cur["rid"]
        free_disk(cur["rid"])
        first = out[cur["rid"]][1]
        base = json.loads(TRACE_BASE.read_text()) if TRACE_BASE.exists() else {}
        if cur["rid"] not in base:
            TRACE_BASE.write_text(json.dumps({**base, cur["rid"]: first}, indent=1))
        log(f"=== {cur['tag']}: from episode {first}")
        proc, changed, seen = start_worker(cur), time.time(), first
        while proc.poll() is None:
            time.sleep(TICK_S)
            ms, out = snapshot()
            s, n = out[cur["rid"]]
            report(f"{cur['tag']} {s}/{n}", out)
            if n != seen:
                seen, changed = n, time.time()
            if should_switch(cur, ms, {r: k for r, (_, k) in out.items()}, given_up):
                log("switching (new model, or this one is ahead of the others)")
                break
            if time.time() - changed > 5400:
                log(f"ALERT {cur['tag']}: no episode finished for 90 min, restarting")
                break
        died = proc.poll() is not None  # the worker ended on its own (not stopped for another model)
        stop(proc)
        s, n = outcome(cur)
        log(f"RESULT {cur['tag']} {s}/{n}")
        if n == first and died:
            fails[cur["rid"]] = fails.get(cur["rid"], 0) + 1
            log(f"ALERT {cur['tag']}: no episode completed (attempt {fails[cur['rid']]}/3), see sense_worker_{cur['tag']}.log")
            if fails[cur["rid"]] >= 3:
                given_up.add(cur["rid"])


def worker(info):
    # test-time trace: per policy call, the action change when each sense is removed + router weights (same action)
    os.environ["OPENPI_MOE_TRACE"] = str(pathlib.Path(__file__).parent / f"trace_{info['tag']}.jsonl")
    os.environ["OPENPI_MOE_TRACE_EVERY"] = "4"  # trace every 4th call: the traced pass is ~2x slower
    if not (pathlib.Path(info["dir"]) / "params").exists() and eq.download(info) is None:  # deleted for disk space
        sys.exit("download failed")
    if not eq.start_server(info, pathlib.Path(info["dir"])):
        sys.exit("server did not start")
    deploy = eq.deploy_yml(info)
    print((eq.eval_chip if info["task"] == "grasp_chip" else eq.eval_policy_runs)(info, deploy), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(json.loads(sys.argv[2]))
    else:
        main()
