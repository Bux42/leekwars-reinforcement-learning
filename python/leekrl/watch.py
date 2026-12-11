"""Stops a training run when it stops improving.

    python -m leekrl.watch stack-3 --every 1000 --window 2000 --fights 1000 --min-gain 15

Every `every` updates, the run's new checkpoint (its average of weights if the run keeps one,
see --ema) plays the checkpoint of `window` updates before, head to head, on mirror fights of
known builds (see ladder.py): that measures how fast the run improves now. When it gains less
than `min_gain` Elo over the window `patience` times in a row, the watcher creates the run's
"stop" file: the run finishes its update, saves a checkpoint and ends. A resumed run counts the
checkpoint it resumed from as its first one. Each judgement goes to runs/<run>/watch.txt.

Judging the rate, rather than each checkpoint against the best one so far, keeps noise from
resetting the count: with many judgements, some lucky ones always look like a new best.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .ladder import Player, play
from .native import ROOT


def checkpoint(folder, update, averaged):
    path = folder / f"checkpoint_{update:06d}.pt"
    return path.with_name(path.stem + "_ema.pt") if averaged else path


def judge(new, old, fights, seed, device):
    """Elo of new over old, its standard error, and new's wins, losses and draws."""
    players = [Player(str(old), device), Player(str(new), device)]
    (_, _, wins, losses, draws), = play(players, fights, seed, device, references=1,
                                        known_probability=1.0, mirror=1.0)
    # wins and losses of old against new.
    total = wins + losses + draws
    score = min(max((losses + draws / 2) / total, 1e-3), 1 - 1e-3)
    elo = 400 * math.log10(score / (1 - score))
    error = 400 / math.log(10) * math.sqrt(score * (1 - score) / total) / (score * (1 - score))
    return elo, error, (losses, wins, draws)


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m leekrl.watch")
    parser.add_argument("run")
    parser.add_argument("--every", type=int, default=1000, help="updates between judgements")
    parser.add_argument("--window", type=int, default=2000,
                        help="updates between the two checkpoints judged")
    parser.add_argument("--fights", type=int, default=1000, help="per judgement, even")
    parser.add_argument("--min-gain", type=float, default=15,
                        help="Elo over the window below which the run is too slow")
    parser.add_argument("--patience", type=int, default=2,
                        help="slow judgements in a row before stopping")
    parser.add_argument("--start", type=int, default=0,
                        help="first update to judge (a multiple of --every): to skip those judged")
    parser.add_argument("--never-stop", action="store_true",
                        help="only judge: the run is never told to stop")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    options = parser.parse_args(arguments)
    folder = ROOT / "runs" / options.run
    while not (folder / "config.json").is_file():
        time.sleep(10)
    config = json.loads((folder / "config.json").read_text("utf-8"))
    averaged = bool(config.get("ema"))
    for name in ("every", "window"):
        if getattr(options, name) % config["save_every"]:
            parser.error(f"--{name} must be a multiple of the run's save_every "
                         f"({config['save_every']})")
    first, source = 0, None
    if config.get("resume"):
        resumed = Path(config["resume"])
        source = resumed.with_name(resumed.stem + "_ema.pt") if averaged else resumed
        if not source.is_file():
            source = resumed
        first = torch.load(resumed, map_location="cpu", weights_only=True)["update"]
    (folder / "stop.by_watch").unlink(missing_ok=True)
    log = open(folder / "watch.txt", "a", encoding="utf8")

    def say(text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def path_of(update):
        return source if update == first and source is not None else \
            checkpoint(folder, update, averaged)

    say(f"watching {options.run}: every {options.every} updates, the checkpoint of "
        f"{options.window} updates before, {options.fights} mirror fights; stop after "
        f"{options.patience} gains under {options.min_gain:g} Elo in a row")
    # Judged at multiples of every, where checkpoints are saved even if the run resumed from
    # elsewhere; the older ones of a resumed run are in its folder already.
    update, slow = (first + options.window) // options.every * options.every - options.every, 0
    if update + options.every <= first:
        update = first // options.every * options.every
    if options.start:
        update = max(update, options.start - options.every)
    while update + options.every <= config["updates"]:
        update += options.every
        new, old = path_of(update), path_of(update - options.window)
        while not new.is_file():
            if (folder / "stop").exists() and not (folder / "stop.by_watch").exists():
                say("the run was stopped by hand")
                return
            time.sleep(15)
        time.sleep(5)                       # the file is complete (os.replace), its twin too
        if not old.is_file():
            # A run from scratch has no checkpoint at its update 0.
            say(f"update {update}: no checkpoint at update {update - options.window} to judge "
                f"against yet")
            continue
        elo, error, (wins, losses, draws) = judge(new, old, options.fights,
                                                  1_000_000 + update, options.device)
        slow = slow + 1 if elo < options.min_gain else 0
        say(f"update {update}: {elo:+.0f} +- {error:.0f} Elo over update "
            f"{update - options.window} ({wins} W, {losses} L, {draws} D): "
            f"{f'slow ({slow} of {options.patience})' if slow else 'improving'}")
        if slow >= options.patience and not options.never_stop:
            (folder / "stop.by_watch").write_text(f"update {update}\n", "utf-8")
            (folder / "stop").write_text("", "utf-8")
            say(f"plateau: the run is told to stop at update {update}")
            return
    say("the run reached its last update")


if __name__ == "__main__":
    main()
