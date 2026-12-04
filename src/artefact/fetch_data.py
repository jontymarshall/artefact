"""Download artefact's data: filter curves, optical constants and stellar models.

    artefact-fetch-data                  filters, astrosil and spectra (a few minutes)
    artefact-fetch-data phoenix          the PHOENIX grid for stype="phoenix" (3.7 GB)
    artefact-fetch-data filters --force  download again what already exists

(``python -m artefact.fetch_data`` does the same.) The data come from third-party
sources and are not shipped with artefact; each is made by a script in the package's
data folder, which says where the data come from:

    filters    data/filters/fetch_filters.py          SVO filter curves, filters.yaml
    astrosil   data/optical_constants/fetch_astrosil.py  Draine (2003) silicate
    spectra    data/stellar_models/fetch_spectra.py   BT-NextGen G2V and A0V spectra
    phoenix    data/stellar_models/fetch_phoenix.py   PHOENIX-ACES grid

The files go to the data directory artefact reads, the package's own data folder
unless the environment variable ARTEFACT_DATA_DIR names another one.
"""

import argparse
import subprocess
import sys

from ._data import DATA_DIR, PACKAGE_DATA_DIR

SCRIPTS = {
    "filters": "filters/fetch_filters.py",
    "astrosil": "optical_constants/fetch_astrosil.py",
    "spectra": "stellar_models/fetch_spectra.py",
    "phoenix": "stellar_models/fetch_phoenix.py",
}
DEFAULT = ("filters", "astrosil", "spectra")  # phoenix only when asked: 3.7 GB


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="artefact-fetch-data",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[1:]),
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=[*SCRIPTS, "all"],
        help=f"what to fetch (default: {' '.join(DEFAULT)}; all adds phoenix)",
    )
    parser.add_argument("--force", action="store_true", help="replace existing files")
    args = parser.parse_args(argv)

    chosen = args.datasets or list(DEFAULT)
    if "all" in chosen:
        chosen = list(SCRIPTS)
    print(f"data directory: {DATA_DIR}")

    status = 0
    for name in dict.fromkeys(chosen):  # in order, once each
        command = [sys.executable, str(PACKAGE_DATA_DIR / SCRIPTS[name])]
        command += ["--dest", str(DATA_DIR)]
        if args.force and name != "phoenix":  # phoenix keeps what it has downloaded
            command.append("--force")
        print(f"--- {name}", flush=True)
        result = subprocess.run(command, check=False)
        status = status or result.returncode
    return status


if __name__ == "__main__":
    sys.exit(main())
