# Intermediate-temperature CV/hybrid circuit resources

This bundle reproduces the four-row manuscript CNOT comparison with standard
Python 3.10 or newer. It does not optimize states, connect to a cluster or require
NumPy. All paths are relative, so it works in the GitHub data directory and in
the Desktop TEPID RESULTS collection.

From this directory, run:

```text
python reproduce_table.py
```

This verifies the bundle hashes, computes each primitive's sweep cost from its
Pauli-weight distribution, rebuilds all four circuit totals and checks the
reference table. The selected input snapshots are self-contained: this command
also works if this directory is copied on its own.

To additionally check the original input datasets and selected gate records:

```text
python reproduce_table.py --check-sources
```

The exact seven original input files are also included under source_data/.
Source checks use these preserved files by default, so they also work in a
standalone copy. To check sibling model folders instead, add --source-root ..
when running from this directory. The expected hashes distinguish this table's
inputs from other historical runs.

From the GitHub repository root, write regenerated outputs under runs/:

```text
python paper_data_and_plots/circuit_resources/reproduce_table.py --check-sources --output-dir runs/circuit_resources
```

The CV_TEPID_ADAPT repository keeps its published data under results/ instead:

```text
python results/circuit_resources/reproduce_table.py --check-sources --output-dir runs/circuit_resources
```

From the Desktop TEPID RESULTS directory, the equivalent command is:

```text
python circuit_resources/reproduce_table.py --check-sources --output-dir circuit_resources/output
```

The optional output directory receives table.tex and results.json. Without
--output-dir, the script only reads files and prints the verified totals.
No Python packages need to be installed.

## Selection and counting

Each case uses the fourth of its six saved inverse-temperature points and its
largest plotted rank. The four full optimized circuits met their rank-aware
targets. Exact full Gibbs ground-state populations range from 31.7% to 43.6%.

| Model case | Cutoff D | Rank m | Inverse temperature | CV/hybrid gates | CNOTs at one sweep |
| --- | ---: | ---: | ---: | ---: | ---: |
| BH, Lambda=-3 | 10 | 9 | beta*J=0.27205644898023773 | 19 | 202992 |
| BKC+Kerr, U/J=-1 | 6 | 7 | beta*J=0.2840699012472818 | 98 | 95326 |
| JCH, J/g=0.5, delta/g=0 | 4 | 9 | beta*g=0.8300357040907619 | 243 | 22908 |
| PF, manuscript D=32 | 32 | 9 | beta*Eh=1.2583468491842853 | 95 | 15760 |

Count only native CV and hybrid primitives and the CNOTs introduced by their
qubit decompositions. Exclude native qubit-only operations, reference loading,
thermal-weight loading, measurement and routing. Retain all saved occurrences,
including inherited/rescue and zero-angle gates. A two-parameter beam splitter
or two-mode squeezer counts as one native gate. Mode phases count as native
gates even though their CNOT cost is zero. The shared unitary is counted once.

At binary cutoff D, use ceil(log2(D)) qubits per mode and retain physical qubits.
The generators are truncated before exponentiation; number-dependent generators
extend diagonally to the full binary register. All-to-all connectivity, arbitrary
single-qubit rotations, no synthesis ancillas and no symmetry compression are
assumed. Each weight-w Pauli rotation costs 2*max(w-1,0) CNOTs, without circuit
cancellations, special-angle reductions or routing. Commuting generators use
one exact sweep; each noncommuting retained generator uses r first-order sweeps.
The one-sweep totals are not accuracy-certified digital realizations.

The selected JCH run has the enlarged Kerr/cross-Kerr pool. Its selected circuit
uses 122 JCHBSY and 121 JCHRY gates, with no Kerr/cross-Kerr occurrences.

The PF row uses PF/manuscript_scan/data/pf_d32.json at revision
5e03da7b7241bddcca0d340a4075b25c3a6aafb2, preserving its historical CR/displacement
decomposition. Of 139 native primitives, retain 56 CR, 28 D, 6 R and 5 S;
exclude 28 fermionic Givens, 4 double-excitation and 12 qubit Z rotations.
The different PF/Section V run uses CD_Z-native accounting and does not produce
this row. Neither dataset is relabeled or overwritten.

## Contents and provenance

- data/selected_circuits.json: selected cells, complete spectra for population
  checks, included/excluded primitive counts, relative source paths and available
  original gate lists/angles. These snapshots reproduce resource counts; they
  do not claim to be complete quantum-state replay checkpoints for every model.
- data/gate_costs.json: gate-to-generator mappings, Pauli-weight multiplicities,
  commuting classifications and synthesis assumptions. CNOT costs are computed
  from these multiplicities, rather than copied from the circuit totals.
- data/reference_results.json: reference circuit totals and population checks.
- data/source_manifest.json: SHA-256 hashes of all original input datasets.
- source_data/: byte-for-byte copies of those seven original input files,
  preserving the directory layout recorded in the source manifest.
- table.tex: the exact reference table regenerated by reproduce_table.py.
- references.bib: the two encoding/product-formula references used in the paper.
- MANIFEST.json: hashes of the bundle files, excluding the manifest itself.

Existing sibling model directories retain their own historical datasets. The
source_data/ copies are the exact inputs for this table, including the recovered
BKC ordered gates and angles, enlarged JCH pool and original PF manuscript data.
They reproduce the same table without replacing older sibling JCH results or
substituting the later PF CD_Z-native run.
