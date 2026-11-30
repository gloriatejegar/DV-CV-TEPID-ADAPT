# Portable JCH result figures

- This folder is a report/plotting bundle, not a scientific-code checkout. Do not change repositories or jobs to maintain it.
- Preserve the sibling BKC+Kerr folder. The user requested an analogous JCH folder with the same article plot styling and outside-upper-left panel letters.
- Use only the four completed raw JCH runs submitted on 12 October 2026 at source 24727ee0fa59c7c07df9633c1f8ec5398223996f: jobs 59708451, 59708452, 59708453 and 59708455.
- These are three periodic sites, Q=3, D=4, g=1, complete 38-state sector, ranks 3/5/7/9, eta_rank=0.01, six geometric temperatures. Cases are (J/g,delta/g)=(0.5,0),(1.5,0),(0.5,2),(1.5,2).
- Both fixed physical-gate and main-addition limits were null. The October 12 shared first-success tournament ceiling remained; do not relabel these as later independent-strategy results.
- The four JSON files are validated derived plotting exports, not optimizer checkpoints. Keep full precision and source hashes. All 96 selected cells met target. Preserve selected final gate counts rather than transient checkpoints or continuation-only extensions.
- Energies and free energies use H'=H-omega_c Q. Separate rank truncation from optimization error. D=Q+1 contains the entire fixed-Q sector; no additional local photon-cutoff error exists within it.
- Fidelity uses the squared Uhlmann convention; branch comparisons use exact degenerate energy eigenspaces. Gibbs endpoint relative errors concern free energy, not mean energy.
- Keep title-free 9-point Computer Modern/LaTeX typography, the BKC color cycle/strategy markers, inset rank legend, log beta axes, panel labels outside the upper-left corner, and matched log accuracy axes. Regeneration must not run ADAPT or access a cluster.
- The default state-accuracy figure now shows only (J/g,delta/g)=(0.5,0) and (1.5,2), as contrasting regimes, not a one-parameter causal comparison. Use a 7.1 by 2.65 inch two-panel layout with final beta*g=2.61696980 and 0.80663357. Keep all four thermodynamics PDFs and datasets unchanged. Archive the previous four-case accuracy figure/script rather than erasing them.
- Regenerate with plot_four_panels.py and plot_state_accuracy.py. Validate, render and inspect all five PDFs after changing the scripts.
- In the two-case state-accuracy figure, keep (a) and (b) outside and above their panels at the original upper-left positions. Place only the J/g and delta/g parameters inside the upper-left corner. Keep the numerical data, marker sizes, and matched logarithmic axes unchanged; validate that labels do not overlap points. Thermodynamics panel labels remain outside the axes.
- Synchronize this portable bundle with C:/Users/TESTER/Desktop/TEPID RESULTS/JCH after the October 23 layout updates: plotting scripts, README, AGENTS.md, figures, and the previous-four-case archive. Exclude runtime caches and preserve the existing full-precision datasets; verify matching file hashes after copying.
- Each rank legend entry in the accuracy plot pairs a filled square immediately followed by an open circle. Place one vertical dashed separator before rho_m, halfway between the final eigenstate index and rho_m, so both rho_m and rho_G form a shared Gibbs-state group. Keep the existing PNG preview synchronized with the PDF.
- Use plot_state_accuracy.py --single-panels for the additional j05_d0 and j15_d2 standalone accuracy PDFs. Each is 3.55 inches wide with an inset paired-marker legend, both accuracy axes and the Gibbs separator, and a (b) label above the upper-left corner. Preserve the comparison range shared by the two cases.

- Standalone free-energy PDFs carry (a) above the upper-left corner and use
  a 3.55-inch width, 9-point LaTeX type and their own inset rank legend.
  Regenerate with plot_four_panels.py --free-energy-only --case CASE.
  The cases matching the standalone accuracy panels are jch_j05_d0, jch_j15_d2.
