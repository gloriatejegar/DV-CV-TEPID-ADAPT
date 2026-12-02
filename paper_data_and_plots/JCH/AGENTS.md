# Portable JCH results, refreshed 2 December 2026

- This is a report and plotting bundle, not a scientific-code checkout.
- Use only the new completed jobs 62378237, 62370702, 62370707 and 62370709,
  respectively (J/g,delta/g)=(0.5,0),(1.5,0),(0.5,2),(1.5,2), at revision
  66af6ffa4f52939cbbc335bd6148faa8e264b02f. Do not mix older runs into this folder.
- The user requested replacement of all prior results, with no prior-result
  archive inside this folder. Preserve sibling folders, including BKC+Kerr.
- The pool is fixed_q_kerr_cross_kerr_v1: 24 unit-cost gates, including three
  local Kerr and three unordered-pair cross-Kerr gates. Preserve exact selected
  gate counts, angles, thermal weights, target flags, pool entries and hashes.
- Runs use raw joint-weight initialization, top-five screening, independent
  three-strategy growth and no fixed gate/addition cap. Do not relabel them
  as the old shared-first-success tournament.
- Sector: three periodic sites, Q=3, D=4, g=1, complete dimension 38; ranks
  3/5/7/9, eta_rank=.01, six geometric temperatures at exact 5%-90% population
  endpoints. All 96 selected cells met target.
- Keep H'=H-omega_c Q and the squared Uhlmann fidelity convention. Branch
  comparisons use degenerate eigenspaces. Gibbs-endpoint errors use free energy.
- Keep full precision in JSON/CSV data. Preserve source_results and its hash
  manifest; selected records exclude continuation-only/rescue histories.
- Rebuild data with assemble_data.py, gate reports with
  gate_composition/analyze_gate_composition.py --source-root source_results,
  and figures with plot_four_panels.py and plot_state_accuracy.py. Postprocessing
  must never run ADAPT, modify repositories, submit jobs or require NERSC.
- Preserve title-free 9-point Computer Modern/LaTeX typography, color cycle,
  strategy markers, log beta axes, inset rank legends and outside upper-left
  panel letters. Preserve the two representative accuracy cases, their shared
  log axes, paired square/circle legends and Gibbs-state separator. Move legends
  only when new points would overlap them, then check figure geometry.
- Keep four thermodynamics PDFs, two standalone free-energy PDFs, two standalone
  accuracy PDFs and the two-case accuracy PDF, each with a synchronized PNG.
  Render and visually inspect all nine PDFs after regenerating them.
- Validate collected hashes, independent exact spectra, F=E-S/beta, all 96
  target flags, selected gates, gate-count totals and all 128 accuracy points.
  Never copy caches or Python bytecode into the delivered folder.
