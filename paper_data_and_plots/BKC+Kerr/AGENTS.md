# Portable BKC+Kerr accuracy figure

- Preserve the 36 original selected circuits in data/selected_final_circuits.json,
  including ordered gates, angles, historical protocols and source hashes.
  Rebuild per-circuit counts with analyze_gate_composition.py and verify the
  existing pooled percentages. Never infer individual circuit counts from pooled
  percentages or replace these historical winners with later runs.

- Regenerate the accuracy PDF from the existing, full-precision case JSON files.
- Each rank legend entry pairs a filled square followed immediately by an open
  circle, matching the data symbols and colors. Keep the legend inside its panel.
- Place one vertical dashed separator before rho_m, halfway between the final
  eigenstate index and rho_m. Both rho_m and rho_G belong to the Gibbs-state group.
- Preserve the current model parameters, numerical data, matched logarithmic
  axes, marker sizes, LaTeX typography and outside upper-left panel labels.
- Use plot_state_accuracy.py --single-panels for the additional um05 and um10
  standalone PDFs. Each is 3.55 inches wide, has its own paired-marker legend,
  both accuracy axes and the Gibbs separator, and is labeled (b) above the upper-left corner.

- Standalone free-energy PDFs carry (a) above the upper-left corner and use
  a 3.55-inch width, 9-point LaTeX type and their own inset rank legend.
  Regenerate with plot_four_panels.py --free-energy-only --case CASE.
  The cases matching the standalone accuracy panels are bkc_kerr_um05, bkc_kerr_um10.
