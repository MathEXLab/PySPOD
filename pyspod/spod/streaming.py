'''Derived module from spod_base.py for streaming SPOD.'''

# import standard python packages
import os
import time
import numpy as np
from numpy import linalg as la
import pyspod.utils.parallel as utils_par
from pyspod.spod.base import Base



class Streaming(Base):
    '''
    Class that implements a distributed streaming version of the
    Spectral Proper Orthogonal Decomposition algorithm to the input data.

    The computation is performed on the data passed
    to the `fit` method of the `Streaming` class, derived
    from the `Base` class.
    '''

    def _snapshots(self):
        """Reuse the snapshot read by _initialize on each pass."""
        yield self.data
        for ti in range(1, self._nt):
            yield self._reader.get_data(ti)

    def _update_weight_stats(self, stats, snapshot):
        """Merge the local spatial statistics of one snapshot per variable."""
        x = snapshot.reshape(-1, self._nv)
        if not len(x):
            return stats
        # Shifting first keeps the variance of a constant field exactly
        # zero, including when its value is not representable in binary.
        centered = x - x[0].astype(np.float64)
        offset = centered.mean(axis=0)
        mean = x[0] + offset
        centered -= offset
        variance = np.einsum('ij,ij->j', centered, centered) / len(x)
        return utils_par.merge_variances(stats, (len(x), mean, variance))

    def _normalize_streaming_weights(self, stats):
        """Scale the spatial metric by each variable's space-time variance."""
        if self._comm is not None:
            stats = self._comm.allreduce(stats, op=utils_par.merge_variances)
        variance = stats[2]
        if not np.all(np.isfinite(variance) & (variance > 0)):
            raise ValueError("normalize_weights requires positive, finite "
                             "variance for every variable.")
        weights = self._weights.reshape(-1, self._nv) / variance
        self._weights = weights.reshape(-1, 1).astype(self._float, copy=False)
        return variance

    def _update_svd(self, modes, sigma, x):
        '''Append one weighted Fourier realization to a truncated SVD in place.

        Keep singular values of the unscaled columns. This gives every
        window the same weight, with the 1 / n_blocks factor applied once
        to the squared singular values at output.
        '''
        rank = np.count_nonzero(sigma)
        basis = modes[:, :rank]
        if rank:
            # Project twice to keep small residuals orthogonal even when
            # successive Fourier realizations are nearly dependent.
            projection = utils_par.allreduce(basis.conj().T @ x, self._comm)
            x = x - basis @ projection
            correction = utils_par.allreduce(basis.conj().T @ x, self._comm)
            x -= basis @ correction
            projection += correction

        norm_sq = np.array([np.vdot(x, x).real])
        norm = np.sqrt(utils_par.allreduce(norm_sq, self._comm)[0])
        if not rank:
            # The first nonzero column can arrive at a different block at
            # each frequency. Its norm includes all spatial partitions.
            if norm > 0:
                modes[:, 0] = x / norm
                sigma[0] = norm
            return

        # A dependent column contributes energy but no new direction.
        independent = norm > np.finfo(self._float).eps * rank * la.norm(projection)
        rows = rank + int(independent)
        K = np.zeros((rows, rank + 1), dtype=self._complex)
        K[:rank, :rank] = np.diag(sigma[:rank])
        K[:rank, -1] = projection
        if independent:
            K[-1, -1] = norm

        rotation, values, _ = la.svd(K, full_matrices=False)
        keep = min(rows, len(sigma))
        updated = basis @ rotation[:rank, :keep]
        if independent:
            updated += (x / norm)[:, None] * rotation[-1, :keep]
        modes[:, :keep] = updated
        sigma[:keep] = values[:keep]

    def fit(self, data_list):
        '''
        Class-specific method to fit the data matrix using the SPOD
        streaming algorithm.

        Streaming.eigs contains modal energies. With mean_type='longtime',
        each window uses the running mean through its last snapshot.
        Use 'blockwise' or 'zero' to match batch centering in one pass.
        Retaining fewer modes than the number of independent realizations
        can introduce truncation error.

        normalize_data divides by the pointwise sample variance in each
        window. normalize_weights uses the global population variance of
        each variable. For multiple variables only, weight normalization
        requires an extra pass over the snapshots before the SVD.

        :param list data_list: list containing data matrices for which
            to compute the SPOD.
        '''
        start = time.time()

        ## if user forgets to pass list for single data list,
        ## make it to be a list
        if not isinstance(data_list, list): data_list = [data_list]

        ## initialize data and variables
        self._initialize(data_list, streaming = True)

        # Relative variable weights affect the subspace kept at each SVD
        # update. A common scalar can instead be applied at the end.
        weight_stats = (0, 0., 0.)
        scalar_weight = self._normalize_weights and self._nv == 1
        if self._normalize_weights and self._nv > 1:
            self._pr0('- reading snapshots to normalize variable weights')
            for snapshot in self._snapshots():
                weight_stats = self._update_weight_stats(weight_stats, snapshot)
            self._normalize_streaming_weights(weight_stats)
        sqrt_w = np.sqrt(self._weights)

        ## separation between adjacent blocks
        dn = self._n_dft - self._n_overlap

        ## number of blocks being updated in parallel if segments overlap
        n_blocks_par = int(np.ceil(self._n_dft / dn))

        ## sliding, relative time index for each block
        t_idx = -np.arange(n_blocks_par) * dn

        self._pr0(f' ')
        self._pr0(f'Calculating temporal DFT (streaming)')
        self._pr0(f'------------------------------------')

        ## obtain first snapshot to determine data size
        data = self.data  # _initialize has already read the first snapshot
        assert data.shape[0] == 1, 'Data returned should have been a single snapshot'
        flat_dim = int(data[0,...].size)
        n_m_save = self._n_modes_save
        n_freq = self._n_freq

        # Accumulate the temporal Fourier sums without doubling amplitudes.
        # The one-sided convention applies to the final modal energies.
        windowed_dft = self._window * np.fft.fft(np.eye(self._n_dft))[:, :n_freq]
        window_dft = windowed_dft.sum(axis=0)
        x_sum = np.zeros((flat_dim, n_freq, n_blocks_par), dtype=self._complex)
        u_hat = np.zeros((flat_dim, n_freq, n_m_save), dtype=self._complex)
        sigma = np.zeros((n_freq, n_m_save), dtype=self._float)
        mean_dtype = np.float64 if self._normalize_data else data.dtype
        mu = np.zeros((flat_dim, 1), dtype=mean_dtype)
        if self._normalize_data:
            # Keep each partial DFT centered on its running block mean.
            # For sample k (one-based), the mean changes by delta / k.
            # Subtracting that shift from all k contributions gives the
            # coefficient below for delta, avoiding cancellation at close.
            counts = np.arange(1, self._n_dft + 1)[:, None]
            windowed_dft -= windowed_dft.cumsum(axis=0) / counts
            block_mean = np.zeros((flat_dim, n_blocks_par))
            block_m2 = np.zeros_like(block_mean)
        elif self._mean_type == 'blockwise':
            block_sum = np.zeros((flat_dim, n_blocks_par), dtype=data.dtype)

        block_i = 0
        for ti, snapshot in enumerate(self._snapshots()):
            if scalar_weight:
                weight_stats = self._update_weight_stats(weight_stats, snapshot)
            x_new = snapshot.reshape(flat_dim, 1)
            mu += (x_new - mu) / (ti + 1)

            # Update the incomplete DFT sums (Schmidt & Towne, Eq. 17).
            for block_j, index in enumerate(t_idx):
                if index >= 0:
                    if self._normalize_data:
                        # Welford's update for each active window. The
                        # variance is independent of the centering option.
                        mean = block_mean[:, block_j]
                        delta = x_new[:, 0] - mean
                        mean += delta / (index + 1)
                        block_m2[:, block_j] += delta * (x_new[:, 0] - mean)
                        x_sum[:, :, block_j] += windowed_dft[index] * delta[:, None]
                    else:
                        x_sum[:, :, block_j] += windowed_dft[index] * x_new
                        if self._mean_type == 'blockwise':
                            block_sum[:, block_j] += x_new[:, 0]
                if index != self._n_dft - 1:
                    t_idx[block_j] += 1
                    continue

                # This slot restarts every n_blocks_par hops. The next
                # sample is already n_dft steps past its previous start.
                t_idx[block_j] = self._n_dft - n_blocks_par * dn
                block_i += 1
                self._pr0(f'--> Updating left singular vectors; '
                          f' Time {ti} / block {block_i}')

                x_hat = x_sum[:, :, block_j]
                if self._normalize_data:
                    # The DFT is already block-centered. Restore the offset
                    # for other centering choices before dividing by variance.
                    mean = block_mean[:, block_j, None]
                    if self._mean_type == 'longtime':
                        x_hat += (mean - mu) * window_dft
                    elif self._mean_type == 'zero':
                        x_hat += mean * window_dft
                    x_hat /= self._block_variance(block_m2[:, block_j, None])
                    block_mean[:, block_j] = 0
                    block_m2[:, block_j] = 0
                elif self._mean_type == 'longtime':
                    x_hat -= mu * window_dft
                elif self._mean_type == 'blockwise':
                    mean = block_sum[:, block_j, None] / self._n_dft
                    x_hat -= mean * window_dft
                    block_sum[:, block_j] = 0
                x_hat *= self._win_weight / self._n_dft
                for f in range(n_freq):
                    self._update_svd(u_hat[:, f, :], sigma[f],
                                     x_hat[:, f] * sqrt_w[:, 0])
                x_hat.fill(0)

        self._lt_mean = mu.ravel().astype(data.dtype, copy=False)
        if self._mean_type == 'longtime':
            self._t_mean = self._lt_mean
        if scalar_weight:
            # Scaling the metric by 1/variance preserves the weighted
            # singular vectors. Undo the new metric when saving the modes.
            variance = self._normalize_streaming_weights(weight_stats)
            sigma /= np.sqrt(variance[0])
            sqrt_w = np.sqrt(self._weights)
        self._eigs = sigma**2 / block_i
        self._scale_one_sided_energy(self._eigs)

        # Invert the metric on its support. Points excluded by zero
        # quadrature weights already have zero rows in the weighted basis.
        scale = sqrt_w[:, :, None]
        np.divide(u_hat, scale, out=u_hat, where=scale != 0)
        phi = u_hat.swapaxes(0, 1)

        for f in range(n_freq):
            filename = f'freq_idx_{f:08d}.npy'
            path_modes = os.path.join(self._modes_dir, filename)
            shape = [*self._xshape, self._nv, self._n_modes_save]
            if self._comm:
                shape[self._max_axis] = -1
            phif = phi[f,...]
            phif.shape = shape
            utils_par.npy_save(
                self._comm, path_modes, phif, axis=self._max_axis)

        # store and save results
        self._store_and_save()
        self._pr0(f'------------------------------------')
        self._pr0(f' ')
        self._pr0(f'Results saved in folder {self._savedir_sim}')
        self._pr0(f'Time to compute SPOD: {time.time() - start} s.')
        if self._comm: self._comm.Barrier()
        return self
