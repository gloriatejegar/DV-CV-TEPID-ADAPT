# Portable PF accuracy figure

- Regenerate from the existing full-precision D=16 and D=32 result exports.
- Each rank legend entry pairs a filled square followed immediately by an open
  circle, matching the plotted data symbols and colors. Keep its inset placement.
- Place a vertical dashed separator before rho_m, halfway between the last
  eigenstate index and rho_m. Both rho_m and rho_G form the Gibbs-state group.
- Preserve the matched logarithmic axes, marker sizes, LaTeX/PGF typography,
  cutoff labels, outside panel letters and numerical data. Refresh the existing
  bundle manifest with verify_bundle.py after validating the regenerated PDF.
- Use plot_state_accuracy.py --single-panels for the additional D=16 and D=32
  standalone accuracy PDFs. Each is 3.55 inches wide and has both accuracy axes,
  its own inset paired-marker legend and the Gibbs separator, with a (b) label above the upper-left corner.
  Keep the paired-figure comparison range in the standalone plots.

- Standalone free-energy PDFs carry (a) above the upper-left corner and use
  a 3.55-inch width, 9-point LaTeX type and their own inset rank legend.
  Regenerate with plot_four_panels.py --free-energy-only --case CASE.
  The cases matching the standalone accuracy panels are pf_d16, pf_d32.
