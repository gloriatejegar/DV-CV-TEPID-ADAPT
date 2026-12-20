"""Temperature and rank grids, candidate budgets and continuation parents."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent
grid = json.loads((root.parent / "config/grid.json").read_bytes())
strategies = ["fresh_start", "adaptive_temperature_continuation", "adaptive_rank_continuation"]


def tasks():
    cells = {}
    for name, c in grid.items():

        def tag(i, j):
            return f"{name}_b{i}_m{c['ranks'][j]}"

        for i, b in enumerate(c["betas"]):
            for j, m in enumerate(c["ranks"]):
                parent = {strategies[0]: None}
                if i:
                    parent[strategies[1]] = tag(i - 1, j)
                if j:
                    parent[strategies[2]] = tag(i, j - 1)
                cells[tag(i, j)] = dict(
                    name=name,
                    cell=tag(i, j),
                    bi=i,
                    ri=j,
                    beta=b,
                    rank=m,
                    cap=c["budgets"][j][i],
                    parents=parent,
                    reference=c["reference"][i][j],
                )
    return cells
