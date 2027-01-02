# Release notes

## Unreleased

### Neural network emulation

- The `ai` extra, `pyspod.emulation` and the training history plotting
  helper have moved out of the core distribution. POD and SPOD still
  compute coefficients and reconstruct fields with the same interfaces.
- For current workflows, install the **PySPOD-emulation** research companion
  separately. Import `Neural_Nets` from `pyspod_emulation.neural_nets` and
  `plot_training_histories` from `pyspod_emulation.plotting`.
- To run existing scripts with their old imports, use a separate environment
  with the [last integrated source](https://github.com/MathEXLab/PySPOD/tree/37a1e1a5b4a8b368046036e078cc907d5d1712fd)
  and install `.[ai]` from that checkout. For the paper, start with the
  [2022 examples](https://github.com/MathEXLab/PySPOD/tree/47baf6fb869fe02e390c644e1c10c2b948d3ba71/tutorials/fluidmechanics).

### Single-precision oblique projection

- With `dtype='single'`, oblique projection now forms and solves the
  weighted normal equations in double precision to avoid amplifying
  roundoff in redundant bases. MPI reductions of these products use
  twice as many bytes. Saved single-precision coefficients keep their
  original type. Both pseudoinverse paths use a numerical rank floor.

### Mode and frequency selection

- Both coefficient methods use the requested zero-based `freq_idx` and
  `modes_idx` in order, including single indices. Alternatively, pass both
  period bounds to use the inclusive range of nearest bins. The exact
  selection is saved in `params_coeffs.yaml`. Use different `savedir` values
  to keep multiple selections with the same frequency endpoints.
- Orthogonality checks now accept scalar indices as well as single-item lists.

### Convolution coefficients and reconstruction

- Recompute convolution coefficients and reconstructions from the original
  fit. Previous versions mixed spatial and frequency indices in `modes_r.npy`
  and saved only rank zero's coefficient contributions in MPI runs.
  Single-mode fits now retain the mode dimension during convolution.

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

### Input snapshots

- SPOD fitting and coefficient routines now reject complex-valued snapshot
  arrays. Earlier fits could cast away the imaginary component and continue.
  A full spectrum of real input remains supported.

### Batch SPOD modes

- Batch SPOD now uses a Hermitian eigensolver for orthogonal directions at
  repeated energies. Unresolved modes are zero-padded and have zero energy.
  Individual phases and bases within tied eigenspaces may change. Recompute
  coefficients when replacing a fitted basis.
- Batch weight normalization now checks each variable's global variance
  using the same shifted moments as streaming. Constant variables cause
  a clear error before division.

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
- Streaming now applies `normalize_data=True` to each window. Previously
  it ignored this option. The divisor is the pointwise sample variance.
- Streaming now uses all snapshots for `normalize_weights=True`. Previously
  it used only the first snapshot. With multiple variables this requires
  an extra pass over the input. For single-pass alternatives see
  [normalization in SPOD](README.md#normalization-in-spod).
- Recompute affected streaming fits and any derived coefficients and
  reconstructions. Both normalization options remain off by default.
  Batch normalization now preserves the caller's original weights and
  scales all spatial points even when single-variable weights omit the
  final singleton axis. Previously only the first spatial slice was scaled.
- With `normalize_data=True`, both solvers reduce cancellation when
  centering single-precision data. Streaming modes now stay zero at
  points excluded by zero spatial weights.
- For comparisons with batch SPOD use matching weights and normalization
  options, zero or blockwise centering and all modes. Truncating the
  streaming basis can change the results.

### Frequency bins in both solvers

- For real data, full spectra now retain the energy of each FFT bin.
  Earlier versions doubled every bin except the first and last.
  One-sided spectra with odd window lengths now include the missing
  negative-frequency contribution in the last bin.
- Even-length one-sided spectra, frequency axes and spatial modes are
  unchanged. The window normalization is unchanged. See the
  [spectrum convention](README.md#interpreting-spod-eigenvalues).
