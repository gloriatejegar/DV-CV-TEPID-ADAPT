# PF results printed in the manuscript

These 48 selected points reproduce Figure 8 and Table VI of the supplied
paper. They are the completed D=16 and D=32 jobs at upstream source
`5e03da7b7241bddcca0d340a4075b25c3a6aafb2`, with maximum native counts
753 and 1031. The original data and three reference PDFs were recovered
from the archived workspace report. Additional single-panel PDFs use the
same data and the supplied desktop plotting scripts.

Use `pf_paper_d16` and `pf_paper_d32` with `jobs/run.py`.
`jobs/reproduce.py plots` reuses the desktop PF plotting code with these inputs.
The later desktop dataset remains in the sibling `Section V/` folder.

The original source counts PFBQ=16, PFAQ=22, and the rescue=43, with
native-cost optimization windows, a 500-addition main budget, and the shared
first-success gate ceiling. Its counts must retain that convention.
