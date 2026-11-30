# Fight Viewer

For debugging purposes, this project can generate the jsons needed for the official viewer to visualize the fights

```
cd python

..\.venv\Scripts\python.exe -m leekrl.peek --checkpoint ../runs/set-1/checkpoint_010000.pt --fights 6 --seed 1000033 --viewer D:/Github/leek-wars-evolve/output
```

Each fight gets its own folder in the viewer's output, named by a random 64-hex id, with `fight.json` and `logs.json`. The same command also writes the peek page of those fights next to the checkpoint (`checkpoint_010000.html` here), or where `--out` says.

Useful options:

- `--seed`: the fights to play. `1000033` gives the fights of the `peek_*.html` pages written during training.
- `--known-probability 1`: every leek plays one of the known builds (`0`: random builds only). 0.02 by default, as in training.
- `--builds "ninja_strenght,Astheo solo"`: known builds by name. Two names: the first for agent 1, the second for agent 2. One name: both play it. More than two: each side draws one of them.
- `--greedy`: the network always takes its likeliest action. By default it samples its actions, as in training, so about a quarter of its decisions are not its favourite one.
- `--search1 64`, `--search2 64`: agent 1, agent 2, or both, search before each decision (64 simulations here), and play the most visited action. `logs.json` then shows the visits next to the network's own probabilities. About 30 seconds per fight with one agent searching 64, on the GPU.
- `--opponent random` or `idle`: team 2 is not the network. It plays itself by default.

`logs.json` shows, at each of the network's decisions, what it thought: its value estimate, the entropy, the probability of the action it took and its three likeliest actions.

This project depends on two other projects, a backend (leekwars-evolve) and a frontend (leekwars-front-local), both are meant to serve & visualize locally generated fights.

Those might not work, and in the future, we need to have them versionned properly.
