"""Build stellar_models/phoenix_grid.npz, the grid used by ``stype="phoenix"``.

    python fetch_phoenix.py              download the model files, build the grid
    python fetch_phoenix.py --clean      ... then delete the downloaded model files
    python fetch_phoenix.py --dest DIR   work in DIR/stellar_models/

The grid is made from PHOENIX-ACES-AGSS-COND-2011 high-resolution spectra (Husser et
al. 2013, A&A 553, A6; https://phoenix.astro.physik.uni-goettingen.de). This script
downloads the models of the grid below (``TEFF``, ``LOGG``, ``MH``) and the wavelength
file into stellar_models/phoenix/ (594 files, about 3.7 GB; files already there are
not downloaded again), then bins them with ``artefact.phoenix.build_grid`` into
phoenix_grid.npz (2.4 MB) and records its SHA-256 in phoenix_grid.sha256. Once the
grid exists the model files are no longer needed: ``--clean`` removes them.

Needs artefact installed and an internet connection.
"""

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent  # data/stellar_models

BASE_URL = "https://phoenix.astro.physik.uni-goettingen.de/data/HiResFITS"
LIBRARY = "PHOENIX-ACES-AGSS-COND-2011"
WAVE_FILE = f"WAVE_{LIBRARY}.fits"
TIMEOUT_SECONDS = 300

# the grid: PHOENIX's own Teff steps (100 K to 7000 K, 200 K above) in 3000-12000 K
TEFF = list(range(3000, 7000, 100)) + list(range(7000, 12001, 200))
LOGG = [3.5, 4.0, 4.5]
MH = [-0.5, 0.0, 0.5]


def _mh_text(mh):
    return "-0.0" if mh == 0 else f"{mh:+.1f}"


def model_files():
    """(URL, path relative to the phoenix folder) of every file the grid needs."""
    files = [(f"{BASE_URL}/{WAVE_FILE}", Path(WAVE_FILE))]
    for mh in MH:
        folder = f"Z{_mh_text(mh)}"
        for logg in LOGG:
            for teff in TEFF:
                name = f"lte{teff:05d}-{logg:.2f}{_mh_text(mh)}.{LIBRARY}-HiRes.fits"
                files.append(
                    (f"{BASE_URL}/{LIBRARY}/{folder}/{name}", Path(folder, name))
                )
    return files


def download(url, target):
    """Fetch ``url`` to ``target`` through a temporary file, so a broken download
    never leaves a partial file under the real name."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        with open(partial, "wb") as handle:
            shutil.copyfileobj(response, handle)
    partial.replace(target)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[1:]),
    )
    parser.add_argument(
        "--clean", action="store_true", help="delete the model files after the build"
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=HERE.parent,
        help="data directory to write into (default: %(default)s)",
    )
    parser.add_argument(
        "--download-only", action="store_true", help="download, do not build the grid"
    )
    args = parser.parse_args(argv)

    folder = args.dest / "stellar_models"
    raw = folder / "phoenix"
    files = model_files()
    for number, (url, relative) in enumerate(files, start=1):
        target = raw / relative
        if target.exists():
            continue
        print(f"[{number}/{len(files)}] {relative}", flush=True)
        download(url, target)
    if args.download_only:
        return 0

    from artefact.phoenix import build_grid, file_checksum, save_grid

    grid_path = folder / "phoenix_grid.npz"
    print(f"binning the models into {grid_path} (a few minutes)", flush=True)
    save_grid(build_grid(raw), grid_path)
    checksum = file_checksum(grid_path)
    (folder / "phoenix_grid.sha256").write_text(f"{checksum}  {grid_path.name}\n")
    print(f"wrote {grid_path} and phoenix_grid.sha256")

    if args.clean:
        shutil.rmtree(raw)
        print(f"removed {raw}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
