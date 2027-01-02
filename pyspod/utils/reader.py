import os
import time
import math
import numpy as np
import xarray as xr
import pyspod.utils.parallel as utils_par

try:
    from mpi4py import MPI
except:
    pass

# for MATLAB files
import h5py


_COMPLEX_INPUT = ("PySPOD requires real-valued snapshots. A complex input dtype "
                  "is unsupported, including with fullspectrum=True. "
                  "Pass the real part explicitly only if it is the intended observable.")


def _is_complex_dtype(dtype):
    # MATLAB and NetCDF may store a complex number as a compound pair.
    dtype = np.dtype(dtype)
    return dtype.kind == 'c' or dtype.names in (('real', 'imag'), ('r', 'i'))


def require_real_snapshots(data):
    if _is_complex_dtype(data.dtype):
        raise ValueError(_COMPLEX_INPUT)


########################################################################################
# 1-stage reader
########################################################################################
class reader_1stage():
    def __init__(self, data_list, xdim, dtype, comm, nv, variable=None):
        self._dtype = dtype
        self._comm = comm
        self._max_axis = None
        self._global_shape = None
        self._nt = 0
        self._nv = nv
        self._data = None
        self._flattened = False

        ## if user passes a single dataset, make it a list
        if not isinstance(data_list, list): data_list = [data_list]
        self._data_list = data_list

        # calculate the total number of timesteps and assert that all files have the same spatial shape
        tmp_shape = None
        for d in data_list:
            # Check every source before a real buffer receives any values.
            require_real_snapshots(d)
            if tmp_shape is not None:
                assert d.shape[1:] == tmp_shape[1:], 'All datasets must have the same spatial shape'
            tmp_shape = d.shape
            self._nt += d.shape[0]

        # find spatial properties of the dataset
        data = data_list[0]
        x_tmp = None
        if not isinstance(data[[0],...], np.ndarray):
            x_tmp = data[[0],...].values
        else:
            x_tmp = data[[0],...]

        ## correct last dimension for single variable data
        if self._nv == 1 and (x_tmp.ndim != xdim + 2):
            x_tmp = x_tmp[...,np.newaxis]

        self._nx = x_tmp[0,...,0].size
        self._dim = x_tmp.ndim
        self._shape = x_tmp.shape
        self._xdim = x_tmp[0,...,0].ndim
        self._xshape = x_tmp[0,...,0].shape
        self._is_real = True
        self._max_axis = np.argmax(self._shape[1:])
        del x_tmp
        del data

    def get_data(self, ts = None):
        if ts is None:
            return self.get_data_for_time(0, self.nt)
        else:
            return self.get_data_for_time(ts, ts+1)

    def get_data_for_time(self, ts, te):
        st = time.time()
        utils_par.pr0(f'- distributing data (if parallel)', self._comm)
        tmp_nt = 0
        cum_read = 0
        data = None
        for i, d in enumerate(self._data_list):
            file_ts_start = tmp_nt
            file_ts_end = tmp_nt + d.shape[0]

            read_js = max(ts, file_ts_start)
            read_je = min(te, file_ts_end)

            if read_je > read_js:
                d, _, self._global_shape = \
                    utils_par.distribute_data(data=d, comm=self._comm)
                if data is None:
                    # add extra dimension for 1 variable data
                    shape = (te-ts,) + d.shape[1:]
                    if len(shape) < len(self.shape):
                        shape = (te-ts,) + d.shape[1:] + (1,)
                    data = np.zeros(shape, dtype=self._dtype)

                data_idx = [np.s_[:]]*len(self.shape)
                data_idx[0] = np.s_[cum_read:cum_read+read_je-read_js]
                if len(self.shape) == len(d.shape)+1:
                    data_idx[-1] = 0

                d_idx = [np.s_[:]]*len(d.shape)
                # Source indices are relative to this array, not the output buffer.
                d_idx[0] = np.s_[read_js-file_ts_start:read_je-file_ts_start]
                data[tuple(data_idx)] = d[tuple(d_idx)]

                cum_read += read_je-read_js
            tmp_nt += d.shape[0]
        utils_par.pr0(f'--- reading data (1 stage reader) finished in {time.time()-st:.2f} s', self._comm)
        return data

    @property
    def nt(self):
        return self._nt

    @property
    def max_axis(self):
        return self._max_axis

    @property
    def nx(self):
        return self._nx

    @property
    def dim(self):
        return self._dim

    @property
    def shape(self):
        return self._shape

    @property
    def xdim(self):
        return self._xdim

    @property
    def xshape(self):
        return self._xshape

    @property
    def is_real(self):
        return self._is_real















########################################################################################
# 2-stage reader
########################################################################################
# This reader is meant for reading data where time is the first dimension.
#
# In that case, files are first read based on time:
#   each process has complete spatial data for a limited time range.
# In the second stage, the data is redistributed using MPI based on spatial dimensions:
#   each process has complete data for a subset of space.
#
########################################################################################
def _inspect_file_metadata(filename, variables):
    with xr.open_dataset(filename, cache=False, decode_times=False) as dataset:
        first = dataset[variables[0]]
        dims = first.dims
        shape = first.shape
        for var in variables[1:]:
            if set(dataset[var].dims) != set(first.dims):
                raise ValueError(f'{var} must have the same dimensions as {variables[0]}')
        complex_input = any(_is_complex_dtype(dataset[var].dtype) for var in variables)

    size_gb = os.path.getsize(filename) / 1024 / 1024 / 1024
    return shape, complex_input, size_gb, dims


def _needs_padding(count):
    """Use a derived MPI type when a transfer would exceed the MPI-3 limit."""
    return MPI.VERSION < 4 and count >= np.iinfo(np.int32).max


class reader_2stage():
    def __init__(self, data_list, xdim, dtype, comm, nv, variables, nreaders = None, nchunks = 3, nblocks = 3):
        assert comm is not None, "2-stage reader requires MPI"

        st = time.time()
        self._dtype = dtype
        self._comm = comm
        self._data_list = data_list
        self._nv = nv
        self._file_time = []
        self._shape = None
        self._variables = variables
        self._nreaders = min(nreaders,comm.size) if nreaders else comm.size
        self._nchunks = nchunks
        self._nblocks = nblocks
        self._files_size = 0
        self._flattened = True
        self._is_real = True

        # check required (optional) arguments
        assert variables is not None, 'Variable(s) has to be provided for the 2-stage reader'
        assert isinstance(variables,list), 'Variable(s) has to be provided as a list'

        if len(variables) != nv or not variables:
            raise ValueError('Provide one variable name for each input field.')
        self._max_axes = np.array([1, 0])

        # Check metadata on the owning rank and share any error before
        # starting the point-to-point exchanges in get_data_for_time.
        count, start = utils_par.blockdist(len(data_list), comm.size, comm.rank)
        local_infos = []
        error = None
        for f in data_list[start:start + count]:
            try:
                local_infos.append((f, *_inspect_file_metadata(f, variables)))
            except (KeyError, OSError, ValueError) as exc:
                error = f'Cannot read {f}: {exc}'
                break

        nt = 0
        shape = None
        spatial_dims = None
        for message, infos in comm.allgather((error, local_infos)):
            if message:
                raise ValueError(message)
            for f, file_shape, complex_input, file_size, dims in infos:
                # The first field is time-first. Use its spatial order across
                # files, even when two axes of equal length are permuted.
                if spatial_dims is None:
                    spatial_dims = dims[1:]
                if set(dims[1:]) == set(spatial_dims):
                    sizes = dict(zip(dims, file_shape))
                    dims = (dims[0], *spatial_dims)
                    file_shape = tuple(sizes[dim] for dim in dims)
                if shape is not None and file_shape[1:] != shape[1:]:
                    raise ValueError(f'File {f} has a different spatial shape')
                if complex_input:
                    raise ValueError(_COMPLEX_INPUT)
                shape = file_shape
                self._file_time.append((f, nt, nt + shape[0], dims))
                nt += shape[0]
                self._files_size += file_size

        if nt == 0:
            raise ValueError('At least one input snapshot is required.')
        self._shape = (nt,) + shape[1:] + (self._nv,)
        if self._nblocks < 1:
            raise ValueError('nblocks must be positive.')
        self._nblocks = min(self._nblocks, nt)

        if comm.rank == 0:
            mb_per_chunk_per_reader = 256
            item_size = np.dtype(self._dtype).itemsize
            size_per_ts = np.prod(self._shape[1:])*item_size/1024/1024
            nchunks = int((nt*size_per_ts)/comm.size/mb_per_chunk_per_reader)
            nchunks = max(1, min(nchunks, nt // self._nblocks))
            print(f'I/O: Using {nchunks} chunks ({mb_per_chunk_per_reader} MB per chunk per reader)')

        self._nchunks = comm.bcast(nchunks, root=0)

        self._nx = np.prod(self._shape[1:-1])
        self._dim = len(self._shape)
        self._xdim = self._dim-2
        self._xshape = self._shape[1:-1]
        self._local_shape = None
        utils_par.pr0(f'--- init finished in {time.time()-st:.2f} s', comm)

    def get_data_for_time(self, ts, te):
        if not 0 <= ts <= te <= self.nt:
            raise ValueError(f'Invalid snapshot interval [{ts}, {te}) for {self.nt} snapshots')
        stime = time.time()

        comm = self._comm
        mpi_rank = comm.rank
        mpi_size = comm.size

        mpi_dtype = MPI.FLOAT if self._dtype==np.float32 else MPI.DOUBLE
        n_all_xyz = np.prod(self._shape[1:-1]) # product of spatial dimensions

        # first distribute by the time dimension to maximize contiguous reads and minimize the number of readers per file
        n_dist_time, s_dist_time = utils_par.blockdist(te-ts, self._nreaders, mpi_rank)
        js = ts + s_dist_time
        je = ts + s_dist_time+n_dist_time

        # allocate local data
        n_dist_xyz, _ = utils_par.blockdist(n_all_xyz, mpi_size, mpi_rank)
        self._local_shape = n_dist_xyz

        cum_read = 0
        input_data = np.zeros((n_dist_time,n_all_xyz,self._nv),dtype=self._dtype)

        for k, d_js, d_je, dims in self._file_time:
            read_js = max(d_js, js)
            read_je = min(d_je, je)
            read_cnt = read_je - read_js

            if read_cnt > 0:
                with xr.open_dataset(k, cache=False, decode_times=False) as d:
                    # The MPI partition uses positions with an exclusive stop.
                    span = slice(read_js - d_js, read_je - d_js)
                    dvars = d.isel({dims[0]: span})
                    for idx, var in enumerate(self._variables):
                        # Match named axes before flattening each spatial field.
                        vals = dvars[var].transpose(*dims).values
                        input_data[cum_read:cum_read+read_cnt, :, idx] = vals.reshape(
                            read_cnt, n_all_xyz)
                        del vals
                    cum_read += read_cnt

        utils_par.pr0(f'\t\t I/O took {time.time()-stime} seconds', comm)

        # redistribute the data using MPI - gather all times for a spatial slice
        #
        # size of data to receive (only used by the root rank)
        # each process receives   n0: every other process's len(time)
        #                       x n1: own slice of n_all_xyz OR process 0-sized slice of n_all_xyz (when padding is used)

        max_dist_xyz, _ = utils_par.blockdist(n_all_xyz, mpi_size, 0) # proc 0 has the largest number of elements
        max_dist_time = comm.allreduce(n_dist_time, op=MPI.MAX)

        use_padding = _needs_padding(max_dist_time * mpi_size * max_dist_xyz * self._nv)
        reqs = []

        # mpi4py with MPI >= 4 does not have the limitation of INT32_MAX elements
        if not use_padding:
            utils_par.pr0(f'\t\t Using Irecv/Isend with float/double datatype (MPI-4 available or number of elements < INT32_MAX)', comm)

            # Copy is needed to make the array contiguous
            ztime = time.time()
            s_msgs = {}

            offset = np.zeros(mpi_size+1, dtype=np.int64)
            for irank in range(mpi_size):
                nt,           _ = utils_par.blockdist(te-ts, self._nreaders, irank) # time (distributed on the reader)
                offset[irank+1] = offset[irank] + nt

                n_irank, s_irank = utils_par.blockdist(n_all_xyz, mpi_size, irank)
                s_msgs[irank] = input_data[:,s_irank:s_irank+n_irank,:].copy()

            del input_data
            utils_par.pr0(f'\t\t Copying data {time.time()-ztime} seconds', comm)

            data = np.zeros((te-ts, self._local_shape, self._nv),dtype=self._dtype)
            for irank in range(mpi_size):
                target = data[offset[irank]:offset[irank+1]]
                reqs.append(comm.Irecv([target, mpi_dtype], source=irank))

            for irank in range(mpi_size):
                s_msg = [s_msgs[irank], mpi_dtype]
                reqs.append(comm.Isend(s_msg, dest=irank))

            xtime = time.time()
            MPI.Request.Waitall(reqs)
            utils_par.pr0(f'\t\t Waitall took {time.time()-xtime} seconds', comm)
            utils_par.pr0(f'\t Reading chunk took {time.time()-stime} seconds', comm)
            return data

        # pad to max dimensions and create a datatype to work around the INT32_MAX limitation
        else:
            utils_par.pr0(f'\t\t Using Irecv/Isend with a custom data type (MPI-4 not available and number of elements >= INT32_MAX)', comm)

            ztime = time.time()
            s_msgs = {}
            nreqs = 1024
            t_waitall = 0.
            recvcounts = np.empty(mpi_size, dtype=np.int64)

            for irank in range(mpi_size):
                nt,                _ = utils_par.blockdist(te-ts, self._nreaders, irank) # time (distributed on the reader)
                recvcounts[irank]    = nt*self._nv

                irank_n_xyz, irank_s_xyz = utils_par.blockdist(n_all_xyz, mpi_size, irank)
                s_msgs[irank] = np.zeros((input_data.shape[0],max_dist_xyz,input_data.shape[2]),dtype=self._dtype)
                s_msgs[irank][:,:irank_n_xyz,:] = (input_data[:,irank_s_xyz:irank_s_xyz+irank_n_xyz,:]) # nmax-sized and 0-padded (if needed) array
            del input_data
            utils_par.pr0(f'\t\t Copying data {time.time()-ztime} seconds', comm)

            data_padded = np.zeros((te-ts,max_dist_xyz,self._nv),dtype=self._dtype)
            ftype = mpi_dtype.Create_contiguous(max_dist_xyz).Commit()

            for irank in range(mpi_size):
                s_msg = [s_msgs[irank], ftype]
                r_msg = [data_padded, (recvcounts, None), ftype] if mpi_rank==irank else None
                reqs.append(comm.Igatherv(sendbuf=s_msg, recvbuf=r_msg, root=irank))

                if len(reqs) >= nreqs or irank==mpi_size-1:
                    xtime = time.time()
                    MPI.Request.Waitall(reqs)
                    t_waitall += time.time()-xtime
                    utils_par.pr0(f'\t\t\t Waitall({len(reqs)}) {time.time()-xtime} seconds', comm)
                    reqs = []

            ftype.Free()

            data_padded = data_padded[:,:n_dist_xyz,:]

            utils_par.pr0(f'\t\t Waitall took {t_waitall} seconds', comm)
            utils_par.pr0(f'\t Reading chunk took {time.time()-stime} seconds', comm)

            return data_padded.reshape((te-ts,n_dist_xyz,self._nv))

    def get_data(self, ts = None):
        if ts is None:
            st = time.time()
            nchunks = self._nchunks
            nblks = self._nblocks

            data_dict = {}

            for chunk in range(0,nchunks):

                t_n, t_s = utils_par.blockdist(self.nt, nchunks, chunk)
                t_e = t_s + t_n

                x = self.get_data_for_time(t_s,t_e)

                for blk in range(0,nblks):
                    blk_idx = chunk*nblks + blk

                    blk_t_n, blk_t_s = utils_par.blockdist(t_e-t_s, nblks, blk)
                    blk_t_e = blk_t_s + blk_t_n

                    data_dict[blk_idx] = {}
                    data_dict[blk_idx]['s'] = t_s+blk_t_s
                    data_dict[blk_idx]['e'] = t_s+blk_t_e
                    data_dict[blk_idx]['v'] = x[blk_t_s:blk_t_e].copy()

                    assert data_dict[blk_idx]['v'].shape[0] == data_dict[blk_idx]['e'] - data_dict[blk_idx]['s'], 'ERROR: array shape[0] does not match stored start/end indices'

            total_size = 0
            for blk_idx in data_dict:
                total_size += data_dict[blk_idx]['v'].nbytes
            total_size /= 1024*1024*1024 # GB
            total_size = self._comm.reduce(total_size, op=MPI.SUM, root=0)
            if self._comm.rank == 0:
                t = time.time()-st
                utils_par.pr0(f'I/O time of reading in {nchunks} chunks: {t} seconds, files size {self._files_size:.2f} GB unpacked size {total_size:.2f} GB ({self._files_size/t:.2f} - {total_size/t:.2f} GB/s)', self._comm)
            return data_dict
        else:
            return self.get_data_for_time(ts, ts+1)

    @property
    def nt(self):
        return self._shape[0]

    @property
    def max_axis(self):
        return self._max_axes[-1]

    @property
    def data(self):
        assert self._data is not None, 'Data not read yet or already deleted'
        return self._data

    @data.deleter
    def data(self):
        del self._data
        self._data = None

    @property
    def nx(self):
        return self._nx

    @property
    def dim(self):
        return self._dim

    @property
    def shape(self):
        return self._shape

    @property
    def xdim(self):
        return self._xdim

    @property
    def xshape(self):
        return self._xshape

    @property
    def is_real(self):
        return self._is_real

    def get_sizes(self):
        min_size = self._comm.allreduce(self._data.size, op=MPI.MIN)
        max_size = self._comm.allreduce(self._data.size, op=MPI.MAX)
        tot_size = self._comm.allreduce(self._data.size, op=MPI.SUM)
        return min_size, max_size, tot_size





########################################################################################
# MATLAB reader
# Currently only one file per time step, 3d data only
########################################################################################
class reader_mat():
    def __init__(self, data_list, xdim, dtype, comm, nv):
        assert comm is not None, "MATLAB reader currently requires MPI"

        st = time.time()
        self._dtype = dtype
        self._comm = comm
        self._data_list = data_list
        self._nv = nv
        self._files = sorted(data_list)
        self._shape = None
        self._max_axes = None
        self._files_size = 0
        self._flattened = True
        self._is_real = True
        self._nblocks = 3

        nt = len(data_list)

        # data_list should be a list of filenames
        if comm.rank == 0:
            for f in sorted(data_list):
                # check if file exists
                assert os.path.isfile(f), f'File {f} does not exist'
                #print(f'file {f} exists')
                self._files_size += os.path.getsize(f)/1024/1024/1024 # GB


            # Inspect metadata without reading a full snapshot.
            with h5py.File(data_list[0], "r") as f:
                data = f[next(iter(f))]
                self._is_real = not _is_complex_dtype(data.dtype)
                self._shape = (nt, *data.shape[1:], data.shape[0])

        self._shape = comm.bcast(self._shape, root=0)
        self._is_real = comm.bcast(self._is_real, root=0)
        if not self._is_real:
            raise ValueError(_COMPLEX_INPUT)
        self._max_axes  = np.array([1,0]) # time is the first dimension (not listed), then nvar, then the spatial dimension

        nchunks = 0
        if comm.rank == 0:
            mb_per_chunk_per_reader = 256
            item_size = np.dtype(self._dtype).itemsize
            size_per_ts = np.prod(self._shape[1:])*item_size/1024/1024
            nchunks = int((nt*size_per_ts)/comm.size/mb_per_chunk_per_reader)
            nchunks = max(nchunks,1)
            nchunks = min(nchunks, math.ceil(nt/comm.size))
            print(f'I/O: Using {nchunks} chunks ({mb_per_chunk_per_reader} MB per chunk per reader)')

        self._nchunks = comm.bcast(nchunks, root=0)

        self._nx = np.prod(self._shape[1:-1])
        self._dim = len(self._shape)
        self._xdim = self._dim-2
        self._xshape = self._shape[1:-1]
        self._local_shape = None
        utils_par.pr0(f'--- init finished in {time.time()-st:.2f} s', comm)

    # in this case, "time" is "step" (one file per step)
    def get_data_for_time(self, ts, te):
        stime = time.time()
        comm = self._comm

        mpi_rank = comm.rank
        mpi_size = comm.size

        mpi_dtype = MPI.FLOAT if self._dtype==np.float32 else MPI.DOUBLE
        n_all_xyz = np.prod(self._shape[1:-1]) # product of spatial dimensions

        # fist distribute by the time dimension to maximize contiguous reads and minimize the number of readers per file
        n_dist_time, s_dist_time = utils_par.blockdist(te-ts, mpi_size, mpi_rank)
        js = ts + s_dist_time
        je = ts + s_dist_time+n_dist_time

        # allocate local data
        n_dist_xyz, _ = utils_par.blockdist(n_all_xyz, mpi_size, mpi_rank)
        self._local_shape = n_dist_xyz

        cum_t = 0
        cum_read = 0

        input_data = np.zeros((n_dist_time,n_all_xyz,self._nv),dtype=self._dtype)

        complex_input = False
        for f in self._files:
            d_js = cum_t
            d_je = d_js + 1 # one step per file

            read_js = max(d_js, js)
            read_je = min(d_je, je)

            if read_je > read_js:
                with h5py.File(f, "r") as ff:
                    group_key = list(ff.keys())[0]
                    data = ff.get(group_key)
                    if _is_complex_dtype(data.dtype):
                        complex_input = True
                        break
                    data = np.array(data)
                    data = np.transpose(data, axes=[1, 2, 3, 0])

                    assert np.isfinite(data).all(), f'non-finite data in {f}'

                    input_data[cum_read,...] = data.reshape(-1,self._nv)

                    del data
                    cum_read += 1

            cum_t = cum_t + 1 # one step per file

        # A later snapshot may have a different dtype. Fail collectively
        # before any rank enters the point-to-point redistribution.
        if comm.allreduce(complex_input, op=MPI.LOR):
            raise ValueError(_COMPLEX_INPUT)

        # redistribute the data using MPI - gather all times for a spatial slice
        #
        # size of data to receive (only used by the root rank)
        # each process receives   n0: every other process's len(time)
        #                       x n1: own slice of n_all_xyz OR process 0-sized slice of n_all_xyz (when padding is used)

        max_dist_xyz, _ = utils_par.blockdist(n_all_xyz, mpi_size, 0) # proc 0 has the largest number of elements
        max_dist_time = comm.allreduce(n_dist_time, op=MPI.MAX)

        use_padding = False if MPI.VERSION >= 4 or max_dist_time*mpi_size*max_dist_xyz*self._nv < np.iinfo(np.int32).max else True

        nreqs = 1024
        recvcounts = np.zeros(mpi_size)
        reqs = []

        # mpi4py with MPI >= 4 does not have the limitation of INT32_MAX elements
        if not use_padding:
            utils_par.pr0(f'\t\t Using Irecv/Isend with float/double datatype (MPI-4 available or number of elements < INT32_MAX)', comm)

            # Copy is needed to make the array contiguous
            ztime = time.time()
            s_msgs = {}

            offset = np.zeros(mpi_size+1, dtype=np.int32)
            for irank in range(mpi_size):
                nt,           _ = utils_par.blockdist(te-ts, mpi_size, irank) # time (distributed on the reader)
                offset[irank+1] = offset[irank] + nt

                n_irank, s_irank = utils_par.blockdist(n_all_xyz, mpi_size, irank)
                s_msgs[irank] = input_data[:,s_irank:s_irank+n_irank,:].copy()

            del input_data
            utils_par.pr0(f'\t\t Copying data {time.time()-ztime} seconds', comm)

            data = np.zeros((te-ts, self._local_shape, self._nv),dtype=self._dtype)
            for irank in range(mpi_size):
                reqs.append(comm.Irecv([data[offset[irank]:,:,:],mpi_dtype], source=irank))

            for irank in range(mpi_size):
                s_msg = [s_msgs[irank], mpi_dtype]
                reqs.append(comm.Isend(s_msg, dest=irank))

            xtime = time.time()
            MPI.Request.Waitall(reqs)
            utils_par.pr0(f'\t\t Waitall took {time.time()-xtime} seconds', comm)
            utils_par.pr0(f'\t Reading chunk took {time.time()-stime} seconds', comm)
            return data

        # pad to max dimensions and create a datatype to work around the INT32_MAX limitation
        else:
            utils_par.pr0(f'\t\t Using Irecv/Isend with a custom data type (MPI-4 not available and number of elements >= INT32_MAX)', comm)

            ztime = time.time()
            s_msgs = {}

            for irank in range(mpi_size):
                nt,                _ = utils_par.blockdist(te-ts, mpi_size, irank) # time (distributed on the reader)
                recvcounts[irank]    = nt*self._nv#*max_dist_xyz

                irank_n_xyz, irank_s_xyz = utils_par.blockdist(n_all_xyz, mpi_size, irank)
                s_msgs[irank] = np.zeros((input_data.shape[0],max_dist_xyz,input_data.shape[2]),dtype=self._dtype)
                s_msgs[irank][:,:irank_n_xyz,:] = (input_data[:,irank_s_xyz:irank_s_xyz+irank_n_xyz,:]) # nmax-sized and 0-padded (if needed) array
            del input_data
            utils_par.pr0(f'\t\t Copying data {time.time()-ztime} seconds', comm)

            data_padded = np.zeros((te-ts,max_dist_xyz,self._nv),dtype=self._dtype)
            ftype = mpi_dtype.Create_contiguous(max_dist_xyz).Commit()

            for irank in range(mpi_size):
                s_msg = [s_msgs[irank], ftype]
                r_msg = [data_padded, (recvcounts, None), ftype] if mpi_rank==irank else None
                reqs.append(comm.Igatherv(sendbuf=s_msg, recvbuf=r_msg, root=irank))

                if len(reqs) >= nreqs or irank==mpi_size-1:
                    xtime = time.time()
                    MPI.Request.Waitall(reqs)
                    t_waitall += time.time()-xtime
                    utils_par.pr0(f'\t\t\t Waitall({len(reqs)}) {time.time()-xtime} seconds', comm)
                    reqs = []

            ftype.Free()

            data_padded = data_padded[:,:n_dist_xyz,:]

            utils_par.pr0(f'\t\t Waitall took {t_waitall} seconds', comm)
            utils_par.pr0(f'\t Reading chunk took {time.time()-stime} seconds', comm)

            return data_padded.reshape((te-ts,n_dist_xyz,self._nv))

    def get_data(self, ts = None):
        if ts is None:
            st = time.time()
            nchunks = self._nchunks
            nblks = self._nblocks

            data_dict = {}

            for chunk in range(0,nchunks):

                t_n, t_s = utils_par.blockdist(self.nt, nchunks, chunk)
                t_e = t_s + t_n

                x = self.get_data_for_time(t_s,t_e)

                for blk in range(0,nblks):
                    blk_idx = chunk*nblks + blk

                    blk_t_n, blk_t_s = utils_par.blockdist(t_e-t_s, nblks, blk)
                    blk_t_e = blk_t_s + blk_t_n

                    data_dict[blk_idx] = {}
                    data_dict[blk_idx]['s'] = t_s+blk_t_s
                    data_dict[blk_idx]['e'] = t_s+blk_t_e
                    data_dict[blk_idx]['v'] = x[blk_t_s:blk_t_e].copy()

                    assert data_dict[blk_idx]['v'].shape[0] == data_dict[blk_idx]['e'] - data_dict[blk_idx]['s'], 'ERROR: array shape[0] does not match stored start/end indices'

            total_size = 0
            for blk_idx in data_dict:
                total_size += data_dict[blk_idx]['v'].nbytes
            total_size /= 1024*1024*1024 # GB
            total_size = self._comm.reduce(total_size, op=MPI.SUM, root=0)
            if self._comm.rank == 0:
                t = time.time()-st
                utils_par.pr0(f'I/O time of reading in {nchunks} chunks: {t} seconds, files size {self._files_size:.2f} GB unpacked size {total_size:.2f} GB ({self._files_size/t:.2f} - {total_size/t:.2f} GB/s)', self._comm)
            return data_dict
        else:
            return self.get_data_for_time(ts, ts+1)

    @property
    def nt(self):
        return self._shape[0]

    @property
    def max_axis(self):
        return self._max_axes[-1]

    @property
    def data(self):
        assert self._data is not None, 'Data not read yet or already deleted'
        return self._data

    @data.deleter
    def data(self):
        del self._data
        self._data = None

    @property
    def nx(self):
        return self._nx

    @property
    def dim(self):
        return self._dim

    @property
    def shape(self):
        return self._shape

    @property
    def xdim(self):
        return self._xdim

    @property
    def xshape(self):
        return self._xshape

    @property
    def is_real(self):
        return self._is_real

    def get_sizes(self):
        min_size = self._comm.allreduce(self._data.size, op=MPI.MIN)
        max_size = self._comm.allreduce(self._data.size, op=MPI.MAX)
        tot_size = self._comm.allreduce(self._data.size, op=MPI.SUM)
        return min_size, max_size, tot_size
