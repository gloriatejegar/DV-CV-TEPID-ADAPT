# JCH final-circuit gate composition

- Use only the current December results at revision
  66af6ffa4f52939cbbc335bd6148faa8e264b02f and jobs 62378237, 62370702,
  62370707 and 62370709. No older selected circuits belong in this folder.
- Count all physical gates in the 96 selected final winners, including inherited,
  rescue and zero-angle gates. Exclude weights, reference loading, discarded
  trials and continuation-only extensions.
- Keep all eight families and all 24 pool entries, including Kerr, cross-Kerr
  and unused entries. Each gate has one parameter and unit physical cost.
- Primary percentages are 100 * pooled occurrences / summed final Ng. Check
  integer counts against the plotted selected cells and verify percentages
  sum to 100 before display rounding. Keep detunings explicit; additionally
  supply pooled hopping, endpoint, per-rank and per-circuit summaries.
- The flattened [0] register is not physical site zero; physical sites are in
  the saved gate names. All generators preserve total excitation Q.
- Keep a standard-library-only regeneration script, frozen ordered gate names,
  exact source hashes, full-precision JSON and readable text. Use only local
  collected source_results for rebuilding; never optimize or access a cluster.
