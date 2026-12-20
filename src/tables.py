"""Reconstruct the numerical tables from selected circuits and candidate scores."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import math
from layout import root, grid, strategies, tasks

DATA = root.parent / "data"
PF = {
    "PFBQ": "CDX",
    "PFAQ": "CDY",
    "PFSY": "S",
    "PFNU": "Ru",
    "PFN": "R",
    "PFK": "K",
    "PFPX": "DEX",
    "PFPY": "DEY",
}
JCH = {
    "JCHRY": "RSB",
    "JCHRX": "RSB",
    "JCHBSX": "BS",
    "JCHBSY": "BS",
    "JCHZ": "RZ",
    "JCHN": "R",
    "JCHK": "K",
    "JCHCK": "CK",
}
COST = {"CDX": 8, "CDY": 14, "Ru": 2}
RESOURCES = ("bh_lambda_m3_b3_m9", "bkc_kerr_um10_b3_m7", "jch_j05_d0_b3_m9", "pf_d32_b3_m9")


def family(name):
    if name.startswith("JCH"):
        return JCH[name.split("_")[0]]
    if name.startswith("PF"):
        return PF[name]
    return name.removesuffix("U")


def widths(gates, d):
    """Count CV and hybrid gates by qubit support, excluding electronic gates."""
    q = (d - 1).bit_length()
    counts = Counter()
    for gate, n in gates.items():
        if gate in ("RZ", "DEY", "DEX", "Ru"):
            continue
        if gate in ("CDX", "CDY"):
            counts[q + 1] += 4 * n
            if gate == "CDY":
                counts[q] += 2 * n
        elif gate == "RSB":
            counts[q + 1] += n
        elif gate in ("BS", "CK", "S2"):
            counts[2 * q] += n
        else:
            counts[q] += n
    return counts


def qsd(s):
    return (23 * 4**s - 72 * 2**s + 64) // 48


def selection(records):
    spec = tasks()
    attempts = defaultdict(list)
    partial = json.loads((DATA / "selection_proof.json").read_bytes())
    expected = {(k, s) for k, t in spec.items() for s in t["parents"]}
    expected -= {(k, v["active"]) for k, v in partial.items()}
    for row in records:
        k = row["cell"]
        expected.remove((k, row["strategy"]))
        t = spec[k]
        ref = t["reference"]
        trunc = ref["rank_m_free_energy"] - ref["full_free_energy"]
        tau = max(0.1 * trunc, 1e-4) if t["name"] == "pf_high" else max(0.01 * trunc, 1e-10)
        gap = float(row["F"]) - ref["rank_m_free_energy"]
        assert math.isclose(tau, float(row["tau"]), abs_tol=1e-12)
        assert math.isclose(gap, float(row["gap"]), abs_tol=1e-12)
        assert int(row["cap"]) == t["cap"] and (gap <= tau) == bool(int(row["passed"]))
        if gap <= tau:
            attempts[k].append(row)
    assert not expected and attempts.keys() == spec.keys()
    for k, items in attempts.items():
        win = min(
            items, key=lambda a: (int(a["gates"]), float(a["F"]), strategies.index(a["strategy"]))
        )
        if k in partial:
            assert partial[k]["active_checkpoint_cost"] > int(win["gates"])
        yield k, win


def percentages(counts):
    raw = {k: 100 * n / counts.total() for k, n in counts.items()}
    rounded = {k: int(p) for k, p in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - rounded[k], reverse=True)[
        : 100 - sum(rounded.values())
    ]:
        rounded[k] += 1
    for k, n in sorted(counts.items()):
        yield k, n, counts.total(), raw[k], "<1%" if raw[k] < 1 else f"{rounded[k]}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/tables"))
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)

    def save(name, fields, rows):
        with (out / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields.split())
            writer.writerows(rows)

    with (DATA / "checked_candidates.csv").open(newline="") as stream:
        candidates = list(csv.DictReader(stream))
    winners = dict(selection(candidates))
    fresh = {
        a["cell"]: int(a["gates"])
        for a in candidates
        if a["strategy"] == "fresh_start" and int(a["passed"])
    }
    selected = {
        a["cell"]: a
        for a in map(json.loads, (DATA / "rescue_selected.jsonl").read_text().splitlines())
    }
    assert selected.keys() == winners.keys() and len(selected) == 354
    groups = defaultdict(Counter)
    scans = defaultdict(list)
    resources = {}
    for k, row in selected.items():
        final = row["final"]
        win = winners[k]
        encoded = json.dumps(final, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(encoded).hexdigest() == row["final_sha256"]
        assert row["signature"] == win["signature"] and row["strategy"] == win["strategy"]
        gates = Counter(family(name) for name, _, _ in final["selected_gates"])
        native = sum(n * COST.get(g, 1) for g, n in gates.items())
        assert native == final["cost"] == int(win["gates"]) and gates.total() == int(
            win["operations"]
        )
        scan = row["scan"]
        scans[scan].append(row)
        if scan.startswith("bh_"):
            groups["BH_abs" + scan[-1]].update(gates)
        elif scan.startswith("bkc_"):
            groups["BKC_Um" + scan[-2:]].update(gates)
        elif scan.startswith("jch_"):
            groups["JCH_J" + scan[5:7]].update(gates)
        elif scan == "pf_d32":
            groups["PF_D32"].update(gates)
        if k in RESOURCES:
            w = widths(gates, row["D"])
            resources[k] = (
                k,
                row["D"],
                row["beta"],
                row["rank"],
                gates.total(),
                native,
                w.total(),
                json.dumps(dict(w)),
                sum(qsd(s) * n for s, n in w.items()),
            )
    save(
        "I",
        "group gate count total percent display",
        ((group, *line) for group, c in groups.items() for line in percentages(c)),
    )
    assert [resources[k][-1] for k in RESOURCES] == [527840, 97916, 14880, 63772]
    save(
        "VII",
        "cell D beta m operations native cv_hybrid widths CNOT",
        (resources[k] for k in RESOURCES),
    )
    for model, number in zip(("bh", "bkc_kerr", "jch", "pf"), ("III", "IV", "V", "VI")):
        rows = []
        total = best = count = 0
        starts = Counter()
        for name, c in grid.items():
            if c["model"] != model or c["high"]:
                continue
            points = scans[name]
            starts.update(p["strategy"] for p in points)
            for p in points:
                if p["cell"] in fresh:
                    total += fresh[p["cell"]]
                    best += p["final"]["cost"]
                    count += 1
            rows.append(
                (
                    name,
                    min(c["betas"]),
                    max(c["betas"]),
                    len(points),
                    max(p["final"]["cost"] for p in points),
                )
            )
        save(number, "scan beta_min beta_max target_met max_gates", rows)
        print(
            model,
            dict(starts),
            f"{count} successful fresh starts, {100 * (total - best) / total:.1f}% fewer gates",
        )
    with (DATA / "correlation_metrics.csv").open(newline="") as stream:
        metrics = list(csv.DictReader(stream))
    fields = "cell observable beta rank optimization_max_pct optimization_rms_pct truncation_max_pct truncation_rms_pct total_max_pct total_rms_pct"
    for prefix, number in (("bh_", "VIII"), ("pf_", "IX")):
        save(
            number,
            fields,
            (
                [row[k] for k in fields.split()]
                for row in metrics
                if row["cell"].startswith(prefix) and row["rank"] == "9"
            ),
        )
    save(
        "II",
        "sector sideband_pulses shuttle_flips",
        [
            ("fixed number", "2*(N_tot - n_1)", 0),
            ("even parity", "N_tot", 0),
            ("unrestricted", "N_tot", "N_tot"),
        ],
    )
    jch = [selected[f"jch_j05_d{delta}_b0_m9"]["final"]["labels"] for delta in (0, 2)]
    save(
        "XI",
        "k qubits_d0 photons_d0 qubits_d2 photons_d2",
        ((k, a[3:], a[:3], b[3:], b[:3]) for k, (a, b) in enumerate(zip(*jch))),
    )
    labels = selected["pf_d32_b0_m9"]["final"]["labels"]
    save(
        "XII",
        "k electronic n S parity",
        (
            (k, e, n, int(e == "open_triplet"), (-1) ** (n + int(e.startswith("open"))))
            for k, (e, n) in enumerate(labels)
        ),
    )
    save("XIII", "operation family native", ((g, k, COST.get(k, 1)) for g, k in PF.items()))
    print("Verified 276 main and 78 extended selections. Wrote", out)


if __name__ == "__main__":
    main()
