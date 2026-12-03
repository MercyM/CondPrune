"""Run the seed-17 checkpoint comparison as an independent server job."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

from report import seed_report
from summarize import summarize


THRESHOLD = 2_000_000
ROOT = Path.cwd()
CODE = Path(__file__).resolve().parent
RUN = ROOT / "results/seed17"
STAGE = ROOT / "results/stage_seed17_2m"
WORK = STAGE / "compare17"
MODELS = RUN / "models/sms_seed17"
SMS = Path("/home/zsh/Projects/paper05_hallway_e013279_20261124a/upstream")


def publish(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def status(phase, **details):
    info = dict(phase=phase, updated=datetime.now().astimezone().isoformat(), **details)
    publish(STAGE / "status.json", json.dumps(info, ensure_ascii=False, indent=2).encode())
    print(info, flush=True)


def checkpoint():
    status("waiting_for_first_saved_checkpoint", threshold=THRESHOLD)
    snapshot = STAGE / "checkpoint"
    snapshot.mkdir(exist_ok=True)
    while True:
        options = sorted(int(p.name) for p in MODELS.iterdir()
                         if p.is_dir() and p.name.isdigit() and int(p.name) > THRESHOLD)
        if options:
            steps = options[0]
            origin = MODELS / str(steps)
            # Upstream writes agent.th first and opt.th last. Only the actor is consumed.
            if (origin / "opt.th").is_file():
                actor = (origin / "agent.th").read_bytes()
                digest = hashlib.sha256(actor).hexdigest()
                meta = dict(kind="stage", seed=17, threshold=THRESHOLD, steps=steps,
                            source=str(origin.relative_to(ROOT)), agent_sha256=digest)
                record = snapshot / "checkpoint.json"
                if record.exists() and json.loads(record.read_bytes()) != meta:
                    raise RuntimeError("Stage checkpoint differs from the previously selected snapshot")
                publish(snapshot / "agent.th", actor)
                publish(record, json.dumps(meta, indent=2).encode())
                return snapshot, meta
        time.sleep(45)


def run():
    snapshot, meta = checkpoint()
    WORK.mkdir(exist_ok=True)
    for phase, marker in (("fit", "fit.json"), ("evaluate", "scores.json")):
        status(phase, steps=meta["steps"], agent_sha256=meta["agent_sha256"])
        if not (WORK / marker).is_file():
            args = [sys.executable, "-u", str(CODE/"compare.py"), phase, str(SMS), str(RUN),
                    str(WORK), str(ROOT/"test_scenarios.json"), "--phase-checkpoint", str(snapshot)]
            with (STAGE / (phase + ".log")).open("ab") as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    if (WORK / "actor.sha256").read_text() != meta["agent_sha256"]:
        raise RuntimeError("Paired evaluation actor differs from stage snapshot")
    status("summarize", steps=meta["steps"])
    summarize(STAGE, 17)
    seed_report(WORK, phase=meta)
    products = [p for p in WORK.iterdir() if p.is_file()] + list(snapshot.iterdir())
    files = {str(p.relative_to(STAGE)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in products if not p.name.endswith((".tmp", ".partial"))}
    publish(STAGE / "files.json", json.dumps(files, ensure_ascii=False, indent=2).encode())
    status("completed", steps=meta["steps"], scenarios=256)


if __name__ == "__main__":
    STAGE.mkdir(exist_ok=True)
    with (STAGE/"stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ.update(SC2PATH=str(ROOT/"deps/StarCraftII"), OMP_NUM_THREADS="1",
                          MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        try:
            run()
        except Exception as exc:
            status("failed", error=str(exc))
            raise
