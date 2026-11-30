JCH gate composition

Open gate_composition.txt for the comparison tables. It includes all final
circuits, coldest-temperature endpoints, separate ranks, and exact pool members.

gate_composition.json retains integer counts and full-precision percentages.
selected_final_circuits.json retains the actual ordered gate names in all 96
selected final circuits and the hashes identifying the archived source files.

To reproduce the report anywhere, run:
  python analyze_gate_composition.py

Only Python's standard library is needed. No optimizer or cluster is used.

J/g=0.5 means stronger local g relative to hopping, while J/g=1.5 means stronger
hopping relative to local g. The primary tables keep delta/g=0 and 2 separate.
The all-temperature percentage weights by the gate counts, not equally by cells.
The endpoint table counts only the four ranks at each case's largest beta*g.

The raw initialization does not exclude accepted rescue gates during later
optimization. All gates present in the saved selected circuit are counted,
including inherited/rescue and zero-angle occurrences. Thermal weights,
reference loading, discarded candidates and continuation-only states are not.
