# PF results printed in the manuscript

These 48 selected points reproduce Figure 8 and Table VI, with maximum
native counts 753 and 1031 for D=16 and D=32. They retain the original
source metadata and gate accounting. The later desktop data are in the
sibling `Section V/` folder.

`python jobs/reproduce.py plots` reuses the supplied plotting scripts with
these saved inputs. New `pf_d16` and `pf_d32` calculations use the final PF
implementation. The older executable version is no longer included.
