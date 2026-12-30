# Release notes

## Unreleased

### Confidence intervals in both solvers

- `conf_level` now sets the nominal coverage of a two-sided interval.
  For example, the default of 0.95 puts 2.5% in each tail. Earlier batch
  fits used 5% in each tail and interchanged the saved upper and lower
  limits. The setting must be strictly between zero and one.
- In `eigs_freq.npz`, `eigs_c_l` and `eigs_c_u` now hold real-valued lower
  and upper limits with the same shape as `eigs`. Streaming fits previously
  saved zeros. The limits use the number of complete windows even when
  only a few modes are retained.
- These estimates follow [Schmidt and Colonius, Eq. 31](https://doi.org/10.2514/1.J058809)
  with twice the number of windows as the degrees of freedom. They assume
  independent Gaussian Fourier realizations. Overlap can reduce the
  effective sample size. The limits do not quantify truncation error.

### Streaming SPOD

- Streaming now uses every complete window at the requested stride, including
  when there is no overlap. Previously a window could start one snapshot late
  each time an accumulator was reused. This could leave the last saved mode
  empty even when enough data was available.
- Recompute streaming fits and their coefficients and reconstructions when
  comparing results across versions. On the 1,000-snapshot flow example with
  64-snapshot windows, 50% overlap and three modes, correcting the window
  positions alone changed the leading value by a median of 1.36% across the
  64 frequency bins and up to 7.16%. The dominant frequency stayed the same.
  Other datasets can differ. The batch window schedule is unchanged.
- Streaming `eigs` and the `eigs` array in `eigs_freq.npz` now contain modal
  energies. Each complete window has equal weight. Earlier versions stored
  singular values with unequal window weights and doubled some Fourier
  amplitudes. Squaring old files cannot recover the new values.
- The first nonzero Fourier realization initializes a unit mode at each
  frequency across all MPI ranks. Zero and repeated realizations no longer
  require division by a zero residual. Single-mode fits are supported.
- Streaming honors `mean_type="zero"` and `"blockwise"`. For `"longtime"`,
  each window still uses the running mean through its last snapshot.
  `ltm_modes.npy` now contains the mean of all snapshots.
- For comparisons with batch SPOD use matching weights and either zero or
  blockwise centering, with data normalization disabled and all modes kept.
  Truncating the streaming basis can change the results.

### Frequency bins in both solvers

- For real data, full spectra now retain the energy of each FFT bin.
  Earlier versions doubled every bin except the first and last.
  One-sided spectra with odd window lengths now include the missing
  negative-frequency contribution in the last bin.
- Even-length one-sided spectra, frequency axes and spatial modes are
  unchanged. The window normalization is unchanged. See the
  [spectrum convention](README.md#interpreting-spod-eigenvalues).
