"""Locate artefact's data files: the ones fetched with ``artefact-fetch-data``, or
files the user supplies.

The data (filter curves, optical constants, stellar spectra) come from third-party
sources and are not shipped with the package. ``python -m artefact.fetch_data``
downloads them into ``DATA_DIR``.

``DATA_DIR`` is the package's own ``data`` folder, unless the environment variable
``ARTEFACT_DATA_DIR`` names another folder (set it before importing artefact). Use
it when the installed package is read-only, or to keep the data across reinstalls.
"""

import os
from importlib.resources import files
from pathlib import Path

PACKAGE_DATA_DIR = Path(str(files("artefact") / "data"))  # holds the fetch scripts
DATA_DIR = (
    Path(os.environ["ARTEFACT_DATA_DIR"]).expanduser()
    if os.environ.get("ARTEFACT_DATA_DIR")
    else PACKAGE_DATA_DIR
)

KINDS = ("optical_constants", "stellar_models", "filters")
# the notes that say where each kind of data comes from: not data themselves
NOTES = {"filters.txt", "astrosil.txt", "stellar_models.txt"}
FETCH_HINT = (
    "Download the data with `artefact-fetch-data` (or `python -m artefact.fetch_data`)"
    "; the .txt note in each folder of artefact/data says where the data come from."
)


def list_data(kind):
    """
    Names of the data files of one kind in DATA_DIR, for messages and discovery.

    Scripts and notes in the folder are not data and are left out.
    """
    folder = DATA_DIR / kind
    if not folder.is_dir():
        return []
    return sorted(
        p.name
        for p in folder.iterdir()
        if p.is_file() and p.suffix != ".py" and p.name not in NOTES
    )


def data_path(kind, name, suffixes=("",)):
    """
    Resolve ``name`` to an existing file.

    Order of lookup, first hit wins:
      1. ``name`` as given (absolute, or relative to the working directory),
         with each suffix tried in turn;
      2. if ``name`` has no directory part, ``DATA_DIR/kind/name`` with each suffix.
    """
    name = str(name)
    tried = []

    for suffix in suffixes:
        candidate = Path(name + suffix).expanduser()
        tried.append(str(candidate))
        if candidate.is_file():
            return candidate

    if Path(name).name == name:  # bare name, no folders
        for suffix in suffixes:
            candidate = DATA_DIR / kind / (name + suffix)
            tried.append(str(candidate))
            if candidate.is_file():
                return candidate

    available = ", ".join(list_data(kind)) or "none"
    raise FileNotFoundError(
        f"No {kind} file {name!r}. Looked in: {', '.join(tried)}. "
        f"Available {kind}: {available}. {FETCH_HINT}"
    )
