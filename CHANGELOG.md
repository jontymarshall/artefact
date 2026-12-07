# Changelog

All notable changes to artefact are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `make_image(..., noise=..., seed=...)`: a noisy copy of the image, `ModelImage.noisydata`, alongside the noiseless `data`. The noise is Gaussian, convolved with the same beam and scaled to an rms of `noise` in the unit of the image; `ModelImage.noise` holds the rms.
- `make_noise`: a random noise map of a given rms, correlated over a beam, made on a padded grid so the noise is even out to the edges.
- `ModelImage.writeto` writes the noisy map as a second FITS extension, "NOISY", and both headers carry the rms as `NOISE`.
- Noisy 1.3 mm images at a peak signal to noise per beam of 2, 3, 5 and 10 in example 3 and its notebook.
- `make_image(..., beam="visibilities", uvtable=...)`: a synthetic interferometric observation. The model is sampled at the baselines of a uv table (u, v, Re, Im, wgts; u and v in metres, or `uvunit="lambda"` / `"klambda"`) and `data` is the dirty image in mJy per dirty beam, with natural or Briggs (`weighting`, `robust`) weighting. `ModelImage` gains `visibilities` (Jy), `psf` (the dirty beam), `cleanbeam` (a Gaussian fit to it, also in the FITS header) and `uv`. `noise` sets the expected rms of the dirty image: noise is added to each visibility in proportion to 1 / sqrt(wgts), giving `noisyvisibilities` and `noisydata`. If the table holds data, `residuals` are the data minus the model. `dish` attenuates the model by a Gaussian primary beam and `pbcor` divides it out; `dra`, `ddec` offset the star from the phase centre. Pixels too coarse to Nyquist sample the longest baseline raise a warning.
- `sample_visibilities`, `dirty_image`, `imaging_weights`, `fit_beam`, `primary_beam`, `read_uvtable` and `observe_uvtable`; `ModelImage.write_uvtable` writes the (noisy) visibilities as a uv table. The visibilities are computed in numpy and scipy (zero-padded FFT and cubic interpolation, the scheme of galario), with no new dependency; galario itself cannot be installed alongside artefact (no wheels, Python <= 3.9 and NumPy 1 builds only).
- Example 3 and its notebook compare an unconvolved image, a 1" Gaussian beam and a dirty image of the same resolution from a synthetic uv table, and model the visibilities of a noisy observation.

## [1.0.0] - 2026-12-05

First release as an installable package.

### Added
- `dtype="multi"`: discs of several belts (Gaussian, power-law, two-power-law or tabulated) that share one grain size distribution, each with its own relative mass, from `belts` or a JSON `belts_file`.
- `dtype="arbit"`: a tabulated radial profile from `profile_file` or `profile_r` / `profile_sigma`.
- `amin="blowout"`: start the grain size distribution at the radiation-pressure blow-out size.
- `RTModel.make_image` for resolved thermal and scattered-light images, and `ModelImage.writeto` for FITS output.
- `RTModel.calculate_disc_mass`, extending the dust mass to the planetesimal belt (Krivov & Wyatt 2021).
- PHOENIX photosphere fitting (`stype="phoenix"`) and filter-integrated photometry (`Photometer`).
- `artefact-fetch-data` (or `python -m artefact.fetch_data`) downloads the third-party data, which artefact does not ship: filter curves and `filters.yaml` (SVO), astronomical silicate optical constants (Draine 2003), G2V and A0V spectra (BT-NextGen via SVO) and, on request, the PHOENIX grid. Each dataset is made by a script in `artefact/data/` that can also run on its own.
- `ARTEFACT_DATA_DIR`: keep the data in a folder of your choice instead of the package's `data` folder.
- Data files are found by name with `artefact.data_path` and listed with `artefact.list_data`; a missing file's error names the fetch command.
- Four example scripts and Jupyter notebooks: SED modelling, fitting photometry, resolved imaging, and a two-belt system.
- Test suite, CI on Python 3.10-3.13 (Linux, Windows, macOS), and a trusted-publishing release workflow. Tests whose data has not been fetched are skipped (`ARTEFACT_REQUIRE_DATA` makes them fail instead); CI fetches and caches the data.
- `CITATION.cff` and `NOTICE` (copyright, and the sources of the third-party data).

### Changed
- The code is a `src/artefact` package; install it with `pip install artefact`.
- The stellar model is its own class: `StarModel` holds `read_star`, `read_json`, `fit_phoenix` and `scale_star`, and `RTModel.make_star` uses it. `RTModel.scale_star` is now a separate, explicit step; `make_star` no longer scales to the photometry.
- The G2V and A0V spectra are stored as compressed `.npz` archives (about 1.4 MB each instead of 13 MB). `read_star` reads either `.npz` or a text table.
- Dust emission and scattering size their arrays from the real number of annuli, so multi-belt discs work.

### Fixed
- `build_grid` finds the PHOENIX model files again (their file-name pattern matched none, so the grid could not be rebuilt).
- `blowout_size` and `calculate_mass` are no longer compiled with numba, which could not handle them.
- Files named in a parameter file (`composition`, `model`) are looked up in the data directory as well as the working directory.

### Removed
- Scripts using the pre-0.3 API (`RTModel.get_parameters(model, ...)` workflow).
