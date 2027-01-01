<p>
  <a href="http://MathEXLab.github.io/PySPOD/" target="_blank" >
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MathEXLab/PySPOD/main/readme/logo-dark.svg">
      <img alt="PySPOD, Python Spectral Proper Orthogonal Decomposition, a MathEXLab package" src="https://raw.githubusercontent.com/MathEXLab/PySPOD/main/readme/logo.svg" height="72" />
    </picture>
  </a>
</p>

<p>
  <a href="https://doi.org/10.21105/joss.02862"><img alt="Paper" src="https://img.shields.io/badge/paper-JOSS%202021-blue"></a>
  <a href="https://doi.org/10.1016/j.cpc.2024.109246"><img alt="Paper" src="https://img.shields.io/badge/paper-Comput%20Phys%20Commun%202024-blue"></a>
  <a href="https://github.com/MathEXLab/PySPOD/blob/main/LICENSE.rst"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
  <a href="https://github.com/MathEXLab/PySPOD/actions/workflows/continuous-integration.yml"><img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/MathEXLab/PySPOD/continuous-integration.yml?branch=main&amp;label=tests"></a>
  <a href="https://pypi.org/project/pyspod/"><img alt="PyPI" src="https://img.shields.io/pypi/v/pyspod"></a>
  <a href="https://codecov.io/gh/MathEXLab/PySPOD"><img alt="Coverage" src="https://img.shields.io/codecov/c/github/MathEXLab/PySPOD?label=coverage"></a>
  <a href="https://app.codacy.com/gh/MathEXLab/PySPOD/dashboard"><img alt="Code quality" src="https://img.shields.io/codacy/grade/7ac24e711aea47df806ad52ab067e3a6?label=code%20quality"></a>
</p>

# *PySPOD*: A parallel (distributed) Python SPOD package

*A Python package for spectral proper orthogonal decomposition (SPOD), which extracts the coherent structures of time-resolved data at each frequency, and runs in parallel on large machines.*

---

## What do we implement?

In this package we implement two versions of SPOD, both available as **parallel and distributed** (i.e. they can run on multiple cores/nodes on large-scale HPC machines) via [mpi4py](https://github.com/mpi4py/mpi4py): 

  - **spod_standard**: this is the **batch** algorithm as described in [(Schmidt and Towne, 2019)](https://doi.org/10.1017/jfm.2018.283).
  - **spod_streaming**: that is the **streaming** algorithm presented in [(Schmidt and Towne, 2019)](https://doi.org/10.1017/jfm.2018.283).

We additionally implement the calculation of time coefficients and the reconstruction of the data, given a set of modes $\phi$ and coefficients *a*, as explained in [(Chu and Schmidt, 2021)](10.1007/s00162-021-00588-6) and [(Nekkanti and Schmidt, 2021)](https://doi.org/10.1017/jfm.2021.681). The library comes with a package to emulating the reduced space, that is to forecasting the time coefficients using neural networks, as described in [Lario et al., 2022](https://doi.org/10.1016/j.jcp.2022.111475).

To see how to use the **PySPOD** package, you can look at the [**Tutorials**](tutorials/README.md).

For additional information, you can also consult the PySPOD website: [**http://www.mathexlab.com/PySPOD/**](http://www.mathexlab.com/PySPOD/).

## Input snapshots

Supply real-valued snapshots to both SPOD solvers and to the time
coefficient routines. Arrays with a complex dtype are rejected, even
if their imaginary part is initially zero. If the real part is the
physical quantity of interest, select it explicitly before fitting.
The `fullspectrum` option controls which frequency bins are retained.
Fourier coefficients, SPOD modes and reconstruction coefficients can
still be complex.

## Interpreting SPOD eigenvalues

Each row of `eigs` contains the modal energies at one frequency. Both
solvers divide the windowed Fourier transform by the sum of the window
coefficients before forming modal energies. With all modes, uniform unit
weights and the same centering and windows, the sum over modes agrees
with the sum of [Welch spectra](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)
over spatial points using `scaling="spectrum"`.

For real input, the default one-sided spectrum combines each pair of
positive and negative frequencies. DC and the Nyquist frequency of an
even-length window occur only once. An odd-length window has no Nyquist
bin, so its last positive bin includes its negative partner. With
`fullspectrum=True` both partners are present and neither is doubled.

To compare levels per unit frequency, divide the energies by the window's
equivalent noise bandwidth, `sum(w**2) / (time_step * sum(w)**2)`, where
`w` is the window. For a Hamming window this bandwidth exceeds the bin
spacing, so the raw sum over bins need not equal the data variance.

### Numerical rank of batch modes

At each frequency the batch solver treats energies at or below
`n_blocks * eps * largest_energy` as unresolved. Here `eps` is machine
epsilon for the Gram matrix precision. Their saved mode columns and
energies are zero so that the file shapes stay fixed. Check orthogonality
only among positive-energy modes. When energies coincide, compare the
whole weighted subspace because the basis within it can rotate.

## Normalization in SPOD

Both options default to `False`. They act independently.

* `normalize_data=True` divides each point and variable in each window by
  its temporal **sample variance** (divisor `n_dft - 1`). Points with a
  variance below `4 * np.finfo(float).eps` stay unscaled. Streaming tracks
  this variance separately for every overlapping window in one pass.
* `normalize_weights=True` divides each variable's spatial weights by its
  **population variance** across all points and snapshots, including any
  incomplete final window. Each variable needs a positive, finite variance.

For one variable, streaming applies the weight correction at the end of
the same pass. For multiple variables, the relative weights affect which
modes are retained. Streaming therefore reads the snapshots once to
compute the variances and again to fit the modes. To keep a single pass
when those variances are known, supply weights already divided by the
per-variable variances and leave `normalize_weights=False`.

To compare batch and streaming eigenvalues, use the same weights and
normalization options, keep all modes and set `mean_type` to `"zero"`
or `"blockwise"`. With `"longtime"`, streaming uses the running mean
through the end of each window.

## How to cite this work
Current references to the PySPOD library is:  

```bash
@article{rogowski2024unlocking,
  title={Unlocking massively parallel spectral proper orthogonal decompositions in the PySPOD package},
  author={Rogowski, Marcin and Yeung, Brandon CY and Schmidt, Oliver T and Maulik, Romit and Dalcin, Lisandro and Parsani, Matteo and Mengaldo, Gianmarco},
  journal={Computer Physics Communications},
  pages={109246},
  year={2024},
  publisher={Elsevier}
}
```
```bash
@article{mengaldo2021pyspod,
  title={Pyspod: A python package for spectral proper orthogonal decomposition (spod)},
  author={Mengaldo, Gianmarco and Maulik, Romit},
  journal={Journal of Open Source Software},
  volume={6},
  number={60},
  pages={2862},
  year={2021}
}
```

## What data can we apply SPOD to?

SPOD can be applied to **wide-sense stationary data**. Examples of these arise in different fields, including **fluidmechanics**, and **weather** and **climate**, among others. 

## How do I install the library?

PySPOD requires Python 3.11 or newer. Pull requests and pushes to `main`
and `io` test the serial and MPI core on Python 3.11–3.14 on Linux and
on Python 3.11 and 3.14 on macOS. Weekly and manual runs also test Python
3.12 and 3.13 on macOS. Python 3.15 has an experimental Linux check for
the serial core.

The full test suite and tutorials use datasets from `tests/data`. To run them,
check out the matching Git tag. The distribution archives omit these datasets.

From the top directory of a checkout, install the serial package with

```bash
python -m pip install .
```

For parallel runs, install [Open MPI](https://www.open-mpi.org) or
[MPICH](https://www.mpich.org) and run `python -m pip install '.[mpi]'`.
The optional `ai` extra installs TensorFlow for neural network emulation.
This extra currently requires NumPy below 2.6 because TensorFlow 2.22.1
fails to import with NumPy 2.6. Core and MPI installations can use NumPy 2.6.

To run the serial tests, install `.[test]` and run `python -m pytest tests/`.
To include emulation tests, install `.[test,ai]`. The CI workflow runs those
tests separately on Linux with Python 3.11 and 3.14 and on macOS with Python 3.12.

## Recent works with **PySPOD**

Please, [contact me](mailto:gianmarco.mengaldo@gmail.com) if you used PySPOD for a publication and you want it to be advertised here.

- D.J. Lusher, A. Sansica, N.D. Sandham, J. Meng, B. Siklosi, A. Hashimoto. [OpenSBLI v3.0: High-fidelity multi-block transonic aerofoil CFD simulations using domain specific languages on GPUs](http://doi.org/10.1016/j.cpc.2024.109406) Computer Physics Communications (2025).
- D.J. Lusher, A. Sansica, A. Hashimoto. [Implicit large eddy simulations of three-dimensional turbulent transonic buffet on wide-span infinite wings](https://doi.org/10.1017/jfm.2025.48) Journal of Fluid Mechanics (2025).
- A. Lario, R. Maulik, G. Rozza, G. Mengaldo, [Neural-Network learning of SPOD latent space](https://doi.org/10.1016/j.jcp.2022.111475), Journal of Computational Physics (2022).

## Authors and contributors

**PySPOD** is currently developed and mantained by

  * [G. Mengaldo](mailto:mpegim@nus.edu.sg), National University of Singapore (Singapore).

Current active contributors include:

  * [M. Rogowski](https://mrogowski.github.io), King Abdullah University of Science and Technology (Saudi Arabia).
  * [L. Dalcin](https://cemse.kaust.edu.sa/ecrc/people/person/lisandro-dalcin), King Abdullah University of Science and Technology (Saudi Arabia).
  * [R. Maulik](https://romit-maulik.github.io), Argonne National Laboratory (US).
  * [A. Lario](https://www.math.sissa.it/users/andrea-lario), SISSA (Italy)

## How to contribute

Contributions improving code and documentation, as well as suggestions about new features are more than welcome!

The guidelines to contribute are as follows:
1. open a new issue describing the bug you intend to fix or the feature you want to add.
2. fork the project and open your own branch related to the issue you just opened, and call the branch `fix/name-of-the-issue` if it is a bug fix, or `feature/name-of-the-issue` if you are adding a feature.
3. ensure to use 4 spaces for formatting the code.
4. if you add a feature, it should be accompanied by relevant tests to ensure it functions correctly, while the code continue to be developed.
5. commit your changes with a self-explanatory commit message.
6. push your commits and submit a pull request. Please, remember to rebase properly in order to maintain a clean, linear git history.

[Contact us](mailto:mpegim@nus.edu.sg) by email for further information or questions about **PySPOD** or ways on how to contribute.


## License

See the [LICENSE](LICENSE.rst) file for license rights and limitations (MIT).
