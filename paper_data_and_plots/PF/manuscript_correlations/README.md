# PF dipole correlations printed in the manuscript

The frozen matrices and complex curves reproduce Figures 12-13 and Table VIII.
They use the PF states at source `5e03da7b7241bddcca0d340a4075b25c3a6aafb2`.
At m=9, maximum normalized preparation errors are about 0.0454% at
beta*Eh=2.3626 and 0.000525% at beta*Eh=4.4361.

`jobs/reproduce.py verify` and `correlations` replay the frozen states without
optimization. `plots` draws these inputs using the supplied desktop PF
plotting code. The generated working directory receives those shared scripts.
All raw complex curves and error metrics remain in `data/`.

The later desktop PF correlation data remain in the sibling
`Electronic dipole autocorrelation/` folder.
