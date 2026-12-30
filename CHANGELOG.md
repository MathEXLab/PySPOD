# Release notes

## Unreleased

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
