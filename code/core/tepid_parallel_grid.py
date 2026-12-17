"""Bounded parallel cell tournaments with parent dependency scheduling."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def run_parallel_cell_grid(beta_count, rank_count, workers, strategies_for,
                           run_candidate, finalize_cell, on_candidate, on_finalized):
    """Launch each cell's strategies together and reclaim individual worker slots."""
    if workers < 3:
        raise ValueError("Parallel three-initialization tournaments require at least three workers.")
    pending = {(bi,ri) for bi in range(beta_count) for ri in range(rank_count)}
    finalized = set()
    remaining = {}
    with ThreadPoolExecutor(max_workers=workers) as candidates:
        active = {}
        while pending or active:
            ready = [c for c in sorted(pending,key=lambda c:(sum(c),c))
                     if (c[0]==0 or (c[0]-1,c[1]) in finalized)
                     and (c[1]==0 or (c[0],c[1]-1) in finalized)]
            for cell in ready:
                strategies = tuple(strategies_for(cell))
                if not 1 <= len(strategies) <= 3 or len(set(strategies)) != len(strategies):
                    raise ValueError("A cell requires one to three distinct initialization strategies.")
                # Admit the entire available strategy set together, but charge
                # only its actual live candidates against the resource budget.
                if len(strategies) > workers-len(active):
                    continue
                pending.remove(cell)
                remaining[cell] = len(strategies)
                for strategy in strategies:
                    active[candidates.submit(run_candidate,cell,strategy)] = (cell,strategy)
            if not active:
                raise RuntimeError("No runnable tournament despite unfinished cells.")
            done,_ = wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                cell,strategy = active.pop(future)
                on_candidate(cell,strategy,result)
                remaining[cell] -= 1
                if remaining[cell] == 0:
                    # A completed future always frees the Slurm slot needed
                    # for this cell's short finalization subprocess.
                    finalize_cell(cell)
                    on_finalized(cell)
                    finalized.add(cell)
