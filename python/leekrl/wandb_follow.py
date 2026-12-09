"""Sends a run's metrics to Weights & Biases from its metrics.jsonl, for runs trained without
--wandb: the whole history, then each new update as it is written, until the last update.

    python -m leekrl.wandb_follow stack-1 41500

The Elo points of the run's curve.txt, if any (lines "... update U against ...: <player> Elo
±"), go as verdict/elo and verdict/elo_error; the judgements of its watcher (watch.txt, see
watch.py) as watch/elo_vs_best, watch/elo_error and watch/update, with the first update
logged after them (W&B cannot add to a step already sent). It stops after the last update, or
after --idle seconds without a new one. Like train.Log, without email, computer name nor paths.
"""

import argparse
import json
import os
import re
import time

from .native import ROOT


def rows(folder):
    """The rows of metrics.jsonl, the last one of each update (a resumed run writes some
    updates again)."""
    found = {}
    with open(folder / "metrics.jsonl", encoding="utf8") as file:
        for line in file:
            line = line.strip()
            if line:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue            # a line being written
                found[row["update"]] = row
    return found


def verdicts(folder):
    """Elo points of curve.txt: {update: (Elo above the reference, error)}."""
    path = folder / "curve.txt"
    points = {}
    if path.is_file():
        for line in path.read_text("utf-8").splitlines():
            match = re.search(r"update (\d+) against.*\.pt\s+(\d+)\s+(\d+)", line)
            if match:
                points[int(match.group(1))] = (int(match.group(2)) - 1000, int(match.group(3)))
    return points


def judgements(folder):
    """The watcher's judgements (see watch.py): {update: (Elo against the best, error)}."""
    path = folder / "watch.txt"
    points = {}
    if path.is_file():
        for line in path.read_text("utf-8").splitlines():
            match = re.search(r"update (\d+): ([+-]\d+) \+- (\d+) Elo", line)
            if match:
                points[int(match.group(1))] = (int(match.group(2)), int(match.group(3)))
    return points


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m leekrl.wandb_follow")
    parser.add_argument("run")
    parser.add_argument("last", type=int, help="the update to stop after")
    parser.add_argument("--every", type=float, default=30, help="seconds between reads")
    parser.add_argument("--idle", type=float, default=600,
                        help="seconds without a new update before stopping (a run stopped early)")
    options = parser.parse_args(arguments)
    folder = ROOT / "runs" / options.run
    config = json.loads((folder / "config.json").read_text("utf-8"))
    config.pop("resume", None)
    # No crash report to W&B's own servers.
    os.environ.setdefault("WANDB_ERROR_REPORTING", "false")
    import wandb
    session = wandb.init(project=config.get("wandb_project", "leekwars-rl"), name=options.run,
                         mode="online", dir=str(folder), config=config,
                         settings=wandb.Settings(host="-", email="-", disable_git=True,
                                                 x_disable_meta=True,
                                                 x_disable_machine_info=True))
    logged, sent, judged, last_new = 0, set(), set(), time.time()
    while True:
        found, points, watched = rows(folder), verdicts(folder), judgements(folder)
        for update in sorted(u for u in found if u > logged):
            metrics = {k: v for k, v in found[update].items() if k != "update"}
            if update in points and update not in sent:
                metrics["verdict/elo"], metrics["verdict/elo_error"] = points[update]
                sent.add(update)
            pending = [u for u in watched if u not in judged and u <= update]
            if pending:
                latest = max(pending)
                metrics["watch/elo_vs_best"], metrics["watch/elo_error"] = watched[latest]
                metrics["watch/update"] = latest
                judged.update(pending)
            session.log(metrics, step=update)
            logged, last_new = update, time.time()
        if logged >= options.last or time.time() - last_new > options.idle:
            break
        time.sleep(options.every)
    session.finish()
    print(f"{options.run}: logged up to update {logged}")


if __name__ == "__main__":
    main()
