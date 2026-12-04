# Analytical Radiative Transfer Engine Focused on the Architectures of Circumstellar Things

Radiative transfer code to calculate the continuum emission from a dust disc around a star in the optically thin limit. 

## Introduction ##

The repository contains the artefact code along with worked examples, and scripts that download the third-party data files the code uses (see [Data](#data)). The code can take input stellar models from a variety of sources including direct user defined input, a blackbody assumption, VOSA stellar models (https://svo2.cab.inta-csic.es/theory/newov2/), and from SDB JSON files (https://sdb.drgmk.com). Disc architecture is likewise flexibly defined with 1- and 2- power law models, a Gaussian belt, or user defined distribution. Dust grain scattering and emission is calculated from optical constants using Mie theory with a power law size distribution of dust grains in conjunction with the belt architecture.

If you use artefact in your research, please cite Marshall et al. (2023) (https://ui.adsabs.harvard.edu/abs/2023MNRAS.521.5940M). This code was written by Jonathan Marshall in collaboration with Robin Young and Shane Hengst. Artefact makes use of several Python packages for its calculations, most notably AstroPy, Numpy, SciPy, and MiePython. In the examples given here I have used a version of PySED (https://github.com/jontymarshall/pysed) to obtain stellar data and photometry for HD 104860 from Simbad and Vizier. I also used the Python packages Emcee and Corner to explore parameter space for modelling and return maximum amplitude probability results.

## Installation ##

From PyPI:

```bash
pip install artefact
pip install "artefact[examples]"   # also matplotlib, jupyter, emcee and corner, for the examples
```

From source, for development:

```bash
git clone https://github.com/jontymarshall/artefact.git
cd artefact
pip install -e ".[dev,examples]"
artefact-fetch-data    # the data (see below)
pytest
```

artefact needs Python 3.10 or later. The first import takes a few seconds while numba loads.

## Data ##

The data artefact uses come from third-party sources and are not included in the package. Download them once after installing:

```bash
artefact-fetch-data            # filter curves, astronomical silicate, G2V and A0V spectra (a few minutes)
artefact-fetch-data phoenix    # optional: the PHOENIX grid for stype="phoenix" (a 3.7 GB download)
```

`python -m artefact.fetch_data` does the same. The files go into the package's `data` folder, unless the environment variable `ARTEFACT_DATA_DIR` names another folder: use it if the installed package is read-only, or to keep the data across reinstalls. Set it before importing artefact, and when running `artefact-fetch-data`.

| Dataset | Files | Source |
|---|---|---|
| `filters` | `filters/*.csv`, `filters.yaml` | SVO Filter Profile Service (Rodrigo, Esplin & Jimenez 2012; Rodrigo & Solano 2020); ALMA and Spitzer IRS curves made by the script |
| `astrosil` | `optical_constants/astrosil.lnk` | Draine (2003b, ApJ 598, 1026) astronomical silicate |
| `spectra` | `stellar_models/G2V_spectrum.npz`, `A0V_spectrum.npz` | BT-NextGen (AGSS2009) models (Allard, Homeier & Freytag 2012) from the SVO Theoretical Spectra service |
| `phoenix` | `stellar_models/phoenix_grid.npz` | PHOENIX-ACES-AGSS-COND-2011 spectra (Husser et al. 2013), binned by artefact |

Each is made by a script in `src/artefact/data/` (`fetch_filters.py`, `fetch_astrosil.py`, `fetch_spectra.py`, `fetch_phoenix.py`), which can also be run on its own; the `.txt` note in each folder gives the details. Please cite the sources when you use them.

## Quickstart ##

Once fetched, the dust optical constants (`astrosil`), the stellar spectra (`G2V_spectrum.npz`, `A0V_spectrum.npz`), the PHOENIX grid and the filter curves are found by name from any directory; `artefact.list_data("stellar_models")` lists them. Your own files work too, by path.

```python
import artefact

model = artefact.RTModel()
model.parameters.update(
    stype="spectrum",
    model="G2V_spectrum.npz",  # star
    lstar=1.0,
    rstar=1.0,
    tstar=5770.0,
    dstar=10.0,  # L_sun, R_sun, K, pc
    composition="astrosil",
    density=3.3,  # dust: g cm^-3
    amin=1.0,
    amax=1000.0,
    ngrain=41,
    q=-3.5,  # grain sizes in um, dN/da ~ a^q
    mdust=1e-3,  # Earth masses of dust
    lmin=0.3,
    lmax=3000.0,
    nwav=150,  # wavelength grid in um
    dtype="onepl",
    rin=40.0,
    rout=60.0,
    alpha_out=-1.0,
    nring=31,  # belt in au
)

model.make_star()  # photosphere
model.make_dust()  # grain sizes and numbers
model.read_optical_constants()
model.make_disc()  # annuli
model.calculate_surface_density()
model.calculate_qabs()  # Mie theory
model.calculate_dust_scatter()
model.calculate_dust_emission(mode="full", tolerance=1e-3)
model.flam_to_fnu()  # model.sed_wave (um); sed_star, sed_emit, sed_scat, sed_disc (mJy)

image = model.make_image(
    70.0, inc=60.0, pa=30.0, beam=5.0
)  # resolved image, image.data
```

Worked examples, each as a script in `examples/` and as a Jupyter notebook in `notebooks/`:

1. SED of a star with a single debris belt.
2. Fitting a model to photometry (HD 104860) with lmfit, with the minimum grain size as a free parameter.
3. Resolved images: thermal emission and scattered light, inclination, beams and FITS output.
4. A two-belt system (`dtype="multi"`): SED, fit and images.

Run a script with `python examples/01_sed_single_belt.py`. The examples need the data (`artefact-fetch-data`) and `pip install "artefact[examples]"`.

The tests run without the data: a test that needs a dataset that has not been fetched is skipped, naming the command to fetch it.

API documentation is in the docstrings (`help(artefact.RTModel)`); to build HTML pages, run `pip install pdoc` and `pdoc artefact -o docs`.

## Repository Overview ##

The structure of the repository is laid out as follows:

```
artefact/                       <- repository root
├── pyproject.toml
├── README.md
├── LICENSE
├── NOTICE                      <- copyright, and where the third-party data come from
├── CITATION.cff                <- citation
├── CHANGELOG.md
├── MANIFEST.in                 <- what the sdist includes beyond the wheel
├── .gitattributes  .gitignore
├── .github/workflows/
│   ├── ci.yml                  <- ruff, data fetch, pytest (Python 3.10-3.13, Linux/Windows/macOS), wheel check
│   └── publish.yml             <- build + PyPI trusted publishing on a tagged release
├── src/
│   └── artefact/               <- the only thing that goes in the wheel
│       ├── __init__.py         <- public API and __version__
│       ├── core.py             <- RTModel, StarModel, ModBBModel
│       ├── image.py
│       ├── fitting.py
│       ├── phoenix.py
│       ├── _data.py            <- data_path() resolver, ARTEFACT_DATA_DIR
│       ├── fetch_data.py       <- the artefact-fetch-data command
│       └── data/               <- fetch scripts and notes; the data are downloaded here
│           ├── filters.yaml        (fetched)
│           ├── filters/            <- fetch_filters.py, filters.txt; *.csv (fetched)
│           ├── optical_constants/  <- fetch_astrosil.py, astrosil.txt; astrosil.lnk (fetched)
│           └── stellar_models/     <- fetch_spectra.py, fetch_phoenix.py, stellar_models.txt;
│                                      G2V and A0V spectra, PHOENIX grid (fetched)
├── tests/                      <- conftest.py (skips tests whose data is missing), test_*.py
├── examples/                   <- example scripts, parameter files, photometry, example_utils.py
├── notebooks/                  <- the same examples as Jupyter notebooks
├── docs/                       <- documentation
└── contrib/                    <- unmaintained scripts (ryoung/) and svo_to_npz.py; not packaged
```
