"""Bounded parallel cell tournaments with parent dependency scheduling."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Lock


def run_parallel_cell_grid(beta_count, rank_count, workers, strategies_for,
                           run_candidate, finalize_cell, on_candidate, on_finalized):
    """Reserve three candidate slots per cell; publish each parent immediately."""
    if workers < 3:
        raise ValueError("Parallel three-initialization tournaments require at least three workers.")
    pending = {(bi,ri) for bi in range(beta_count) for ri in range(rank_count)}
    finalized = set()
    lock = Lock()

    def tournament(cell):
        strategies = tuple(strategies_for(cell))
        with ThreadPoolExecutor(max_workers=3) as candidates:
            futures = {candidates.submit(run_candidate,cell,strategy):strategy for strategy in strategies}
            while futures:
                done,_ = wait(futures,return_when=FIRST_COMPLETED)
                for future in done:
                    result=future.result()
                    with lock:
                        on_candidate(cell,futures.pop(future),result)
        finalize_cell(cell)
        with lock:
            on_finalized(cell)

    with ThreadPoolExecutor(max_workers=workers//3) as cells:
        active = {}
        while pending or active:
            ready = [c for c in sorted(pending,key=lambda c:(sum(c),c))
                     if (c[0]==0 or (c[0]-1,c[1]) in finalized)
                     and (c[1]==0 or (c[0],c[1]-1) in finalized)]
            for cell in ready[:workers//3-len(active)]:
                pending.remove(cell)
                active[cells.submit(tournament,cell)] = cell
            if not active:
                raise RuntimeError("No runnable tournament despite unfinished cells.")
            done,_ = wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
                finalized.add(active.pop(future))
