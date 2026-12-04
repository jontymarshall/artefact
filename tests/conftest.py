"""Tests and the third-party data.

artefact does not ship its data (filter curves, optical constants, stellar models);
``artefact-fetch-data`` downloads them. A test that needs data that is not there is
skipped, with the command to fetch it, rather than failed, so the suite runs on a
fresh checkout. There are two ways a test is tied to a dataset:

* automatically: artefact raises FileNotFoundError naming ``artefact-fetch-data``
  (or a path in the data directory) while the test runs;
* explicitly, for a test that would otherwise fail in some other way:
  ``@pytest.mark.data("astrosil")``.

Set ``ARTEFACT_REQUIRE_DATA`` to make missing data a failure instead: ``all``, or a
comma-separated list of datasets (CI uses ``filters,astrosil,spectra``).
"""

import os

import pytest

from artefact._data import DATA_DIR

DATASETS = ("filters", "astrosil", "spectra", "phoenix")
_required = os.environ.get("ARTEFACT_REQUIRE_DATA", "").replace(" ", "")
REQUIRED = (
    set(DATASETS) if _required == "all" else set(filter(None, _required.split(",")))
)
unknown = REQUIRED - set(DATASETS)
if unknown:
    raise ValueError(f"ARTEFACT_REQUIRE_DATA: unknown datasets {sorted(unknown)}")


def dataset_present(name):
    """Whether the files of dataset ``name`` are in the data directory."""
    if name == "filters":
        return (DATA_DIR / "filters.yaml").is_file() and any(
            (DATA_DIR / "filters").glob("*.csv")
        )
    if name == "astrosil":
        return (DATA_DIR / "optical_constants" / "astrosil.lnk").is_file()
    if name == "spectra":
        folder = DATA_DIR / "stellar_models"
        return all((folder / f"{n}_spectrum.npz").is_file() for n in ("G2V", "A0V"))
    if name == "phoenix":
        folder = DATA_DIR / "stellar_models"
        return (folder / "phoenix_grid.npz").is_file() and (
            folder / "phoenix_grid.sha256"
        ).is_file()
    raise ValueError(f"unknown dataset {name!r}")


def missing_dataset(error):
    """The dataset a FileNotFoundError from artefact is about, or None."""
    # artefact's own errors name the fetch command; an OSError from opening a file
    # (e.g. the grid's checksum) carries the path in `filename`
    path = str(error.filename or "")
    message = f"{error} {path}"
    if "artefact-fetch-data" not in message and str(DATA_DIR) not in path:
        return None
    if "PHOENIX" in message or "phoenix_grid" in message:
        return "phoenix"
    if "optical_constants" in message:
        return "astrosil"
    if "stellar_models" in message:
        return "spectra"
    if "filter" in message:
        return "filters"
    return None


def _skip_or_fail(name):
    message = f"needs the {name} data: run `artefact-fetch-data {name}`"
    if name in REQUIRED:
        pytest.fail(message + " (required by ARTEFACT_REQUIRE_DATA)", pytrace=False)
    pytest.skip(message)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "data(*names): the test needs these datasets " + str(DATASETS)
    )


def _missing_data_becomes_skip():
    try:
        return (yield)
    except FileNotFoundError as error:
        name = missing_dataset(error)
        if name is None or dataset_present(name):
            raise
        _skip_or_fail(name)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    # (fixtures are set up here: a module-scoped fixture that failed for want of
    # data re-raises its cached FileNotFoundError for every later test)
    for marker in item.iter_markers("data"):
        for name in marker.args:
            if not dataset_present(name):
                _skip_or_fail(name)
    return (yield from _missing_data_becomes_skip())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    return (yield from _missing_data_becomes_skip())
