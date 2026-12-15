"""Unattended evaluation queue for the B200 models (vision-only DAgger, *_dagger_event_v2*, *_dagger_state_v2*, *_r5, *_sel*, *vdrop*).

Runs forever (nohup; no supervision needed):
  * every 5 min lists yrpark's HF models; pending = matching name, upload finished, not in eval_new_done.txt;
    order: task priority (empty_can, grasp_chip, insert_USB, gear), then upload time;
  * a prefetch thread downloads up to PREFETCH pending checkpoints ahead into CK_DIR while > MIN_FREE_GB stay free;
  * evaluates one model at a time from seed 10000 (same seeds as all earlier runs): empty_can 100, insert_USB 100,
    gear 50, grasp_chip 30 episodes (sized to keep up with one upload per ~3 h);
  * non-chip: scripts/eval_policy.py, relaunched from the first missing seed on "occurred exception" (slow solver
    state) or when log.log has not changed for HANG_MIN minutes; a seed that fails to run 3 times is skipped;
    grasp_chip: scripts/run_force_seeds.py (its own slow-launch retries; resumes from summary.json), restarted if its
    log has not changed for CHIP_HANG_MIN minutes;
  * policy server per model (XLA mem fraction 0.4), restarted once if it does not come up in 15 min;
  * results -> eval_new_results.txt (empty_can also the right-can rate), state -> eval_status.txt, log -> eval_queue.log;
    the local checkpoint is deleted after its evaluation.
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

L = pathlib.Path("/workspace/openpi_data/logs")
TB = pathlib.Path("/workspace/tactile_base")
OV = pathlib.Path("/workspace/OpenViTac")
CK_DIR = pathlib.Path("/workspace/openpi_data/eval_ckpts")
PY = "/root/miniconda3/envs/OpenViTac/bin/python"
RES, DONE, STATUS = L / "eval_new_results.txt", L / "eval_new_done.txt", L / "eval_status.txt"
PRIO = {"gear_assembly": 0, "empty_can_selection": 1, "insert_USB": 2, "grasp_chip": 3}
N_EPS = {"empty_can_selection": 20, "insert_USB": 20, "gear_assembly": 20, "grasp_chip": 20}
TASK_CFG = {"empty_can_selection": "task_config/gelsight_slowreset.yml"}
PREFETCH, MIN_FREE_GB, HANG_MIN, CHIP_HANG_MIN = 4, 15, 30, 60
FIRST_SEED = 10000
# When nothing new is pending: extend the best 20-episode results to EXT_N episodes (seeds 10000..10000+EXT_N-1, the
# first 20 are reused). Candidates: rate >= plain-DAgger rate of the task - EXT_SLACK, best margin first.
EXT_N, EXT_SLACK = 50, 9.0  # 2026-12-07: extend EVERY 20-episode model to 50
DAGGER_RATE = {"empty_can_selection": 0.79, "insert_USB": 0.73, "gear_assembly": 0.57, "grasp_chip": 0.88}
EXT_DONE = L / "eval_ext_done.txt"
# Priority (docs/results.md "필요한 추가 학습"): the claim's models first: single-camera dropout (head / wrist / one, incl.
# the vision-only controls and seed reruns) and the vision-only DAgger on gear's selected data. Everything else (methods
# that already failed: tacattn, event, state, both-camera vdrop, ...) only after them, and never extended to 50.
MAIN_PAT = re.compile(r"(^n0vtla-|vdrop_head|vdrop_wrist|vdrop_one|hcut|wcut|-notouch$)|^pi05-vision-gear_assembly-dagger_sel-r")


def is_main(tag: str) -> bool:
    return bool(MAIN_PAT.search(tag))

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"  # tqdm bars are not thread-safe (prefetch thread + main)
os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
sys.path.insert(0, str(TB / "src"))
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

api = HfApi()
lock = threading.Lock()
ready: dict[str, pathlib.Path] = {}  # repo -> local step dir (download complete)
status = {"current": None, "queue": [], "updated": None}


def log(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)


def write_status(**kw):
    status.update(kw, updated=f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    lines = [f"updated: {status['updated']}", f"current: {status['current']}", "queue (prefetched = *):"]
    lines += [f"  {'*' if r in ready else ' '} {r}" for r in status["queue"]]
    lines += ["", "results so far:"] + ["  " + x for x in RES.read_text().splitlines()]
    STATUS.write_text("\n".join(lines) + "\n")


def config_names():
    out = subprocess.run([str(TB / ".venv/bin/python"), "-c",
                          "from openpi.training import config as c; print('\\n'.join(x.name for x in c._CONFIGS))"],
                         cwd=TB, capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})
    return set(out.stdout.split())


def parse(rid, names):
    n = rid.split("/")[1]
    if not (n.startswith("n0vtla-") or "state_v2" in n or "event_v2" in n or "_r5" in n or "dagger_sel" in n or "dagger_event_sel" in n or "vdrop" in n or "tacattn" in n or "hcut" in n or "wcut" in n or "_moe" in n or "_sense" in n or ("vision" in n and "dagger" in n)):
        return None
    p = n.split("-")
    if p[0] == "n0vtla" and len(p) >= 2:  # SOTA baseline N0-VTLA (sota/n0vtla, docs/sota_n0vtla.md)
        task, cfg, r, kind = p[1], "sim_single_arm_tactile", (p[-1] if len(p) > 2 else "base"), "n0vtla"
        return {"rid": rid, "tag": n, "task": task, "cfg": cfg, "kind": kind, "r": r} if task in PRIO else None
    if p[0] == "openvtla" and len(p) == 4:
        task, cfg, r, kind = p[1], f"openvtla_{p[1]}_{p[2]}", p[3], "tactile"
    elif p[0] == "pi05" and p[1] == "vision" and len(p) >= 4:
        task, r, kind = p[2], p[-1], "vision"
        cfg = f"pi05_vision_{task}_" + "_".join(p[3:-1])  # dagger, dagger_r5, dagger_sel
    else:
        return None
    if task not in PRIO or cfg not in names:
        log(f"skip {rid}: task {task} / config {cfg} unknown")
        return None
    return {"rid": rid, "tag": n, "task": task, "cfg": cfg, "kind": kind, "r": r}


def pending_models(names):
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    out = []
    try:
        models = sorted(api.list_models(author="yrpark", full=True), key=lambda m: m.created_at, reverse=True)
    except Exception as e:  # HF hiccup: try again next round
        log(f"list_models failed: {e}")
        return None
    for m in models:
        if m.id in done:
            continue
        info = parse(m.id, names)
        if info is None:
            continue
        if info["kind"] == "n0vtla" and not pathlib.Path("/root/miniconda3/envs/vtla/bin/python").exists():
            continue  # N0-VTLA serving env not installed yet (docs/sota_n0vtla.md): wait, do not mark failed
        try:
            files = api.list_repo_files(m.id)
        except Exception:
            continue
        steps = sorted({f.split("/")[0] for f in files if f.split("/")[0].isdigit() and ("/params/" in f or f.endswith("/model.safetensors"))}, key=int)
        if steps and any(f.startswith(f"{steps[-1]}/assets/") for f in files):
            info["step"] = steps[-1]
            out.append(info)
    out.sort(key=lambda i: 0 if is_main(i["tag"]) else 1)  # stable: newest first within each priority
    main_n = sum(1 for i in out if is_main(i["tag"]))
    main_n = sum(1 for i in out if is_main(i["tag"]) and not i["tag"].endswith("-notouch"))
    return out[:main_n] + ablation_jobs(names) + out[main_n:]  # new main models, then touch ablation, then the rest


ABL_JOBS = L / "eval_ablation_jobs.txt"  # one HF repo id per line: evaluate it again with touch frozen (no contact)
NONCONTACT = TB / "src/openpi/tactile/noncontact_tokens"


def ablation_jobs(names):
    """Test-time touch ablation: the same checkpoint, every tactile observation replaced by a real no-contact frame of
    the task (OPENPI_TACTILE_ABLATION). Job key = <repo>#notouch, tag = <model>-notouch (own result dirs)."""
    if not ABL_JOBS.exists():
        return []
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    out = []
    for repo in ABL_JOBS.read_text().split():
        key = repo + "#notouch"
        if key in done:
            continue
        n = repo.split("/")[1]
        p = n.split("-")
        if p[0] != "openvtla" or len(p) not in (2, 4):
            continue
        task = p[1]
        cfg = f"openvtla_{task}_{p[2]}" if len(p) == 4 else f"openvtla_{task}"  # len 2 = demo-only baseline
        if cfg not in names:
            log(f"skip ablation {repo}: config {cfg} unknown")
            continue
        info = {"rid": key, "repo": repo, "tag": n + "-notouch", "task": task, "cfg": cfg, "kind": "tactile",
                "r": p[3] if len(p) == 4 else "base", "ablate": str(NONCONTACT / f"{task}.npy")}
        info = with_step(info)
        if info is not None:
            out.append(info)
    return out


def with_step(info):
    try:
        files = api.list_repo_files(info.get("repo", info["rid"]))
    except Exception:
        return None
    steps = sorted({f.split("/")[0] for f in files if f.split("/")[0].isdigit() and ("/params/" in f or f.endswith("/model.safetensors"))}, key=int)
    if steps and any(f.startswith(f"{steps[-1]}/assets/") for f in files):
        info["step"] = steps[-1]
        return info
    return None


# 2026-12-09 user order: (1) main-table models (results.md sections 1-2) still under 50 episodes, extended to 50;
# (2) N0-VTLA USB demo -> DAgger -> DAgger + head-camera drop; (3) everything else as before. Fixed lists, in order.
MAIN_TABLE_EXT = ["yrpark/pi05-vision-insert_USB-dagger_vdrop_head-r1", "yrpark/pi05-vision-grasp_chip-dagger-r2"]
N0_FIRST = ["yrpark/n0vtla-insert_USB", "yrpark/n0vtla-insert_USB-dagger-r1", "yrpark/n0vtla-insert_USB-dagger_vdrop_head-r1"]


def front_items(names, q):
    done = set(EXT_DONE.read_text().split()) if EXT_DONE.exists() else set()
    front = []
    for rid in MAIN_TABLE_EXT:
        info = parse(rid, names) if rid not in done else None
        info = with_step(info) if info is not None else None
        if info is not None:
            info["n"], info["ext"] = EXT_N, True
            front.append(info)
    by_id = {i["rid"]: i for i in q}
    for r in N0_FIRST:
        if r in by_id:
            by_id[r]["n"] = EXT_N  # main-table comparison: 50 episodes directly
            front.append(by_id[r])
    for i in q:
        if i["kind"] == "n0vtla":
            i["n"] = EXT_N  # every N0-VTLA model goes into the main tables: 50 episodes directly
    ids = {i["rid"] for i in front}
    return front, [i for i in q if i["rid"] not in ids]


def extension_candidates(names):
    done = set(EXT_DONE.read_text().split()) if EXT_DONE.exists() else set()
    cands = []
    for line in RES.read_text().splitlines():
        m = re.match(r"(\S+) (\d+)/(\d+)", line)
        if not m or int(m.group(3)) != N_EPS.get(next((t for t in DAGGER_RATE if f"-{t}-" in m.group(1)), ""), -1):
            continue
        rid = "yrpark/" + m.group(1)
        if rid in done:
            continue
        info = parse(rid, names)
        if info is None or info["tag"].endswith("-notouch"):
            continue
        margin = int(m.group(2)) / int(m.group(3)) - DAGGER_RATE[info["task"]]
        if margin >= -EXT_SLACK:
            cands.append((margin, info))
    out = []
    # main-claim models first (the run loop only picks main items while any is queued, and the prefetcher only
    # downloads the first PREFETCH queue items: a main item further back would never be downloaded -> deadlock)
    for margin, info in sorted(cands, key=lambda x: (not is_main(x[1]["tag"]), x[1]["kind"] == "vision", -x[0])):
        info = with_step(info)
        if info is not None:
            info["n"], info["ext"] = EXT_N, True
            out.append(info)
    return out


def free_gb():
    return shutil.disk_usage("/").free / 1e9


def download(info):
    d = CK_DIR / info["tag"]
    for attempt in range(3):
        try:
            snapshot_download(info.get("repo", info["rid"]), local_dir=d,
                              allow_patterns=[f"{info['step']}/params/*", f"{info['step']}/assets/*",
                                              f"{info['step']}/model.safetensors",
                                              f"{info['step']}/_CHECKPOINT_METADATA"])
            return d / info["step"]
        except Exception as e:
            log(f"download {info['rid']} failed ({attempt + 1}/3): {e}")
            time.sleep(60)
    return None


def prefetcher(get_queue):
    while True:
        q = get_queue()
        for i in q[:PREFETCH]:  # partly/fully on disk (e.g. from before a queue restart): finish + verify, no space check
            if i["rid"] not in ready and (CK_DIR / i["tag"]).exists():
                p = download(i)  # snapshot_download resumes partial files and is a quick no-op when complete
                if p is not None:
                    with lock:
                        ready[i["rid"]] = p
                    log(f"found on disk (verified) {i['tag']}")
        todo = [i for i in q[:PREFETCH] if i["rid"] not in ready]
        if todo and free_gb() > MIN_FREE_GB + 7:
            i = todo[0]
            p = download(i)
            if p is not None:
                with lock:
                    ready[i["rid"]] = p
                log(f"prefetched {i['tag']} ({free_gb():.0f} GB free)")
            continue
        time.sleep(60)


def kill_pattern(pattern):
    me = os.getpid()
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    for pid in out:
        if int(pid) != me:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass


def gpu_free_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else -1


def alert(msg):
    log(f"ALERT {msg}")
    (L / "ALERT.txt").open("a").write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")


def start_server(info, step_dir):
    for pat in ("scripts/eval_policy.py", "scripts/run_force_seeds.py"):  # leftover simulators hold GPU memory
        kill_pattern(pat)
    for attempt in range(2):
        kill_pattern("scripts/serve_policy.py")
        kill_pattern("sota/n0vtla/serve_openvitac.py")
        time.sleep(20)
        slog = L / f"serve_{info['tag']}.log"
        slog.unlink(missing_ok=True)
        if info["kind"] == "n0vtla":  # N0-VTLA server in its own conda env (vtla), OpenViTac obs adapter
            n0 = TB / "third_party/N0-VTLA"
            cmd = (f"cd {n0} && {'N0_TACTILE_FREEZE=1 ' if info.get('ablate') else ''}PYTHONPATH={n0} "
                   f"HF_HOME={n0}/models/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VTLA_ATTN_IMPL=eager "
                   f"exec /root/miniconda3/envs/vtla/bin/python {TB}/sota/n0vtla/serve_openvitac.py "
                   f"--dir {step_dir} --port 8000 > {slog} 2>&1")
            proc = subprocess.Popen(cmd, shell=True, start_new_session=True)
        else:
          proc = subprocess.Popen(
            f"cd {TB} && {('OPENPI_TACTILE_ABLATION=' + info['ablate'] + ' ') if info.get('ablate') else ''}"
            f"XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 exec uv run scripts/serve_policy.py --port 8000 policy:checkpoint "
            f"--policy.config {info['cfg']} --policy.dir {step_dir} > {slog} 2>&1",
            shell=True, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 900:
            if slog.exists() and "server listening" in slog.read_text(errors="ignore"):
                return True
            if proc.poll() is not None:  # the server died (e.g. checkpoint does not load): no point waiting
                break
            time.sleep(10)
        log(f"server for {info['tag']} not up (attempt {attempt + 1}); tail: {slog.read_text(errors='ignore')[-300:]}")
    return False


def deploy_yml(info):
    t = info["task"]
    if info["kind"] == "vision":
        src, dbg = OV / f"policy/openpi/abs_joint/deploy_pi05_vision_{t}.yml", f"openpi_obs_pi05_vision_{t}"
    else:
        src, dbg = OV / f"policy/openpi/abs_joint/deploy_openvtla_{t}.yml", f"openpi_obs_openvtla_{t}"
    dst = OV / f"policy/openpi/abs_joint/deploy_{info['tag']}.yml"
    text = src.read_text().replace(f"debug/{dbg}", f"debug/openpi_obs_{info['tag']}")
    if info["kind"] == "vision" and ("cut" in info["tag"] or "touchmoe" in info["tag"]):  # cut: touch for the gate only; touchmoe: touch for the MoE only
        text = text.replace("send_tactile: false", "send_tactile: true")
    dst.write_text(text)
    return dst.relative_to(OV)


def seeds_done(dirs):
    s = set()
    for d in dirs:
        lp = pathlib.Path(d) / "log.log"
        if lp.exists():
            s |= {int(x) for x in re.findall(r"Seed (\d+) (?:success|failed)", lp.read_text(errors="ignore"))}
    return s


def eval_policy_runs(info, deploy):
    t, n = info["task"], info.get("n", N_EPS[info["task"]])
    last = FIRST_SEED + n - 1
    root = OV / f"eval_result/openpi/{t}/deploy_{info['tag']}"
    runlist = L / f"evalnew_{info['tag']}_dirs.txt"
    dirs = runlist.read_text().split() if runlist.exists() else []
    tries: dict[int, int] = {}
    while True:
        done = seeds_done(dirs)
        nxt = next((s for s in range(FIRST_SEED, last + 1) if s not in done and tries.get(s, 0) < 3), None)
        if nxt is None:
            break
        tries[nxt] = tries.get(nxt, 0) + 1
        before = set(glob.glob(f"{root}/*/"))
        elog = L / f"evalnew_{info['tag']}_{nxt}.log"
        proc = subprocess.Popen(
            [PY, "scripts/eval_policy.py", t, TASK_CFG.get(t, "task_config/gelsight.yml"), str(deploy),
             "--start_seed", str(nxt), "--max_seed", str(last), "--total_num", str(last - nxt + 1),
             "--eval_step_timeout_seconds", "0", "--headless"],
            cwd=OV, stdout=open(elog, "w"), stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "OPENVITAC_LIVESTREAM": "0", "OMNI_KIT_ACCEPT_EULA": "yes"})
        d = None
        last_change = time.time()
        last_size = -1
        while proc.poll() is None:
            if d is None:
                new = set(glob.glob(f"{root}/*/")) - before
                if new:
                    d = sorted(new)[0]
                    dirs.append(d)
                    runlist.write_text("\n".join(dirs) + "\n")
            watch = pathlib.Path(d) / "log.log" if d else elog
            size = watch.stat().st_size if watch.exists() else 0
            size += elog.stat().st_size if elog.exists() else 0
            if size != last_size:
                last_size, last_change = size, time.time()
            text = (pathlib.Path(d) / "log.log").read_text(errors="ignore") if d and (pathlib.Path(d) / "log.log").exists() else ""
            if "occurred exception" in text:
                log(f"{info['tag']}: slow-solver exception after seed {nxt} start -> relaunch")
                os.killpg(proc.pid, signal.SIGKILL)
                break
            if time.time() - last_change > HANG_MIN * 60:
                log(f"{info['tag']}: no progress for {HANG_MIN} min -> relaunch")
                os.killpg(proc.pid, signal.SIGKILL)
                break
            write_status(current=f"{info['tag']}: {len(seeds_done(dirs))}/{n} episodes")
            time.sleep(30)
        etext = elog.read_text(errors="ignore") if elog.exists() else ""
        if "cudaError" in etext or "out of memory" in etext.lower():
            alert(f"{info['tag']} seed {nxt}: simulator CUDA error (GPU free {gpu_free_mb()} MB) -> killing stray sims")
            kill_pattern("scripts/run_force_seeds.py")
            for pid in subprocess.run(["pgrep", "-f", "scripts/eval_policy.py"], capture_output=True, text=True).stdout.split():
                if int(pid) != proc.pid:
                    try:
                        os.kill(int(pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        time.sleep(30)
    lines = "".join((pathlib.Path(x) / "log.log").read_text(errors="ignore") for x in dirs if (pathlib.Path(x) / "log.log").exists())
    res = {int(s): r for s, r in re.findall(r"Seed (\d+) (success|failed)", lines)}
    s = sum(1 for v in res.values() if v == "success")
    extra = ""
    if t == "empty_can_selection" and dirs:
        extra = subprocess.run([PY, str(L / "can_selection.py"), *dirs], capture_output=True, text=True).stdout.strip()
    return f"{s}/{len(res)} {extra}".strip(), dirs


def eval_chip(info, deploy):
    n = info.get("n", N_EPS["grasp_chip"])
    out = f"eval_result/openpi/grasp_chip/{info['tag']}"
    clog = L / f"evalnew_{info['tag']}.log"
    while True:
        proc = subprocess.Popen(
            [PY, "scripts/run_force_seeds.py", "--out", out, "--seeds", f"{FIRST_SEED}-{FIRST_SEED + n - 1}", "--",
             "grasp_chip", "task_config/grasp_chip.yml", str(deploy), "--eval_step_timeout_seconds", "0", "--headless"],
            cwd=OV, stdout=open(clog, "a"), stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "OPENVITAC_LIVESTREAM": "0", "OMNI_KIT_ACCEPT_EULA": "yes"})
        last_size, last_change = -1, time.time()
        hung = False
        while proc.poll() is None:
            size = clog.stat().st_size
            if size != last_size:
                last_size, last_change = size, time.time()
            if time.time() - last_change > CHIP_HANG_MIN * 60:
                log(f"{info['tag']}: chip runner silent for {CHIP_HANG_MIN} min -> restart (resumes)")
                os.killpg(proc.pid, signal.SIGKILL)
                kill_pattern("scripts/eval_policy.py grasp_chip")
                hung = True
                break
            sp = OV / out / "summary.json"
            if sp.exists():
                try:
                    k = len(json.loads(sp.read_text())["seeds"])
                    write_status(current=f"{info['tag']}: {k}/{n} seeds")
                except Exception:
                    pass
            time.sleep(60)
        if not hung:
            break
        time.sleep(30)
    s = json.loads((OV / out / "summary.json").read_text())["seeds"]
    v = [x["result"] for x in s.values()]
    return f"{v.count('success')}/{v.count('success') + v.count('fail')}", [out]


def main():
    CK_DIR.mkdir(parents=True, exist_ok=True)
    RES.touch(); DONE.touch()
    names = config_names()
    log(f"start; {len(names)} configs known")
    queue: list[dict] = []
    fails: dict[str, int] = {}

    def get_queue():
        with lock:
            return list(queue)

    threading.Thread(target=prefetcher, args=(get_queue,), daemon=True).start()
    while True:
        q = pending_models(names)
        if q is None:
            time.sleep(300)
            continue
        front, q = front_items(names, q)
        q = front + q
        with lock:
            queue[:] = q
        write_status(queue=[i["rid"] + (" (+30)" if i.get("ext") else "") for i in q])
        if not front and not any(is_main(i["tag"]) for i in q):  # main-claim extensions before low-priority new models
            names = config_names()  # pick up configs added by a git pull
            q = extension_candidates(names) + q
            with lock:
                queue[:] = q
            write_status(queue=[i["rid"] + (" (+30)" if i.get("ext") else "") for i in q])
        with lock:
            # disk: drop prefetched checkpoints of models no longer near the queue head (order changes left 6 GB
            # dirs behind; they are re-downloaded when their turn comes)
            keep = {i["tag"] for i in q[:PREFETCH]}
            for d in CK_DIR.iterdir() if CK_DIR.exists() else []:
                if d.is_dir() and d.name not in keep:
                    shutil.rmtree(d, ignore_errors=True)
                    for k in [k for k, v in ready.items() if str(v).startswith(str(d) + "/")]:
                        ready.pop(k, None)
        if not q:
            write_status(current="idle (waiting for uploads; no extension candidates)")
            time.sleep(300)
            continue
        # Priority first: while any main-claim item is queued, only main items run (a low-priority model never jumps
        # ahead just because it is already downloaded); within that group take the first one that is downloaded.
        group = front[:1] or [i for i in q if is_main(i["tag"])] or q  # fixed-order front list: strictly one by one
        with lock:
            info = next((i for i in group if i["rid"] in ready), group[0])
            step_dir = ready.get(info["rid"])
        if step_dir is None:  # nothing downloaded yet; the prefetch thread works on the queue head
            write_status(current=f"{info['tag']}: downloading")
            time.sleep(60)
            continue
        log(f"=== {info['tag']} ({info['cfg']}, step {info['step']}){' EXTEND to ' + str(info['n']) if info.get('ext') else ''}")
        write_status(current=f"{info['tag']}: starting server")
        if not start_server(info, step_dir):
            fails[info["rid"]] = fails.get(info["rid"], 0) + 1
            alert(f"{info['tag']}: server failed (attempt {fails[info['rid']]}) -> re-download checkpoint")
            with lock:
                ready.pop(info["rid"], None)
            shutil.rmtree(CK_DIR / info["tag"], ignore_errors=True)
            if fails[info["rid"]] >= 2:
                RES.open("a").write(f"{info['tag']} server_failed\n")
                DONE.open("a").write(info["rid"] + "\n")
            continue
        deploy = deploy_yml(info)
        if info["task"] == "grasp_chip":
            r, dirs = eval_chip(info, deploy)
        else:
            r, dirs = eval_policy_runs(info, deploy)
        log(f"{info['tag']} RESULT {r}")
        n_run = int(re.match(r"\s*\d+/(\d+)", r).group(1)) if re.match(r"\s*\d+/(\d+)", r) else 0
        if n_run < info.get("n", N_EPS[info["task"]]) // 2:
            fails[info["rid"]] = fails.get(info["rid"], 0) + 1
            alert(f"{info['tag']}: only {n_run} episodes ran (attempt {fails[info['rid']]}) -> not marked done")
            if not info.get("ext"):
                (L / f"evalnew_{info['tag']}_dirs.txt").unlink(missing_ok=True)
            if fails[info["rid"]] < 2:
                continue
        RES.open("a").write(f"{info['tag']} {r} {' '.join(map(str, dirs))}\n")
        (EXT_DONE if info.get("ext") else DONE).open("a").write(info["rid"] + "\n")
        with lock:
            ready.pop(info["rid"], None)
        shutil.rmtree(CK_DIR / info["tag"], ignore_errors=True)
        write_status(current=None)


if __name__ == "__main__":
    main()
