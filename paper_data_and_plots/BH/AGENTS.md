# Minimal portable BH figures

- Match the sibling BKC+Kerr/JCH folder layout: three scripts, README, data and PDFs.
- Keep four case JSON exports plus gate_pool_percentages.json in the root data/
  and nine figure PDFs in
  the root pdf/. The Density and current autocorrelations/ subfolder is a
  separate portable correlation bundle with its own scripts, data/ and pdf/.
- Keep that correlation bundle's finalized interior-temperature -3/+3 states
  distinct from the cold-endpoint accuracy states; its +3 state met target.
  Keep manuscript TeX, ZIPs, previews, full audits and historical results outside
  this Desktop result collection.
- Do not add raw records, provenance directories, tables, ZIPs, PNG previews,
  requirements files, caption fragments, build helpers or shared plotting modules.
- Both plotting scripts are self-contained. The accuracy script additionally
  exports two standalone PDFs with --single-panels.
- Keep the four thermodynamics cases -1,+1,-3,+3 and the two-case accuracy figure
  for -3,+3. Preserve figure style, full precision, inset legends, matched axes,
  and the dagger on the +3 m=9 optimizer-stall checkpoint; never call it converged.
- Describe its observed condition as an optimizer stall above the rank target.
  Preserve the recorded user-requested cancellation and distinguish it from
  a certified automatic plateau stop. Zero-step, above-tolerance rescue
  branches are inconclusive; do not relabel the original stopping reason.
- Full inputs, tables, archives and audits belong in the workspace report outside
  this Desktop folder. Preserve sibling models and all original source records.
- Each rank entry in the state-accuracy legend pairs a filled square immediately
  followed by an open circle. Draw a vertical dashed separator before rho_m,
  halfway between the last eigenstate and rho_m, so rho_m and rho_G form a
  shared Gibbs-state group in both panels. Regenerate with the saved data.
- The optional single-panel PDFs are bh_state_accuracy_lambda_m3.pdf and
  bh_state_accuracy_lambda_p3.pdf. Each has its own inset paired-marker legend,
  both accuracy axes and the Gibbs separator, with a (b) label above the upper-left corner. Their 3.55-inch
  width, 9-point type and shared comparison range support single-column use.

- The gate-pool percentage analysis uses the 95 finalized physical circuits across
  all temperatures and ranks. Pool occurrence counts over total gates, with
  |Lambda|=1 weak and |Lambda|=3 strong. BS counts once for both parameters.
  Exclude the unfinished 654-gate +3 checkpoint. Keep all 12 site-specific
  operators, family summaries, integer counts and source hashes in the data.

- Standalone free-energy PDFs carry (a) above the upper-left corner and use
  a 3.55-inch width, 9-point LaTeX type and their own inset rank legend.
  Regenerate with plot_four_panels.py --free-energy-only --case CASE.
  The cases matching the standalone accuracy panels are bh_lambda_m3, bh_lambda_p3.
