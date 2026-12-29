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
