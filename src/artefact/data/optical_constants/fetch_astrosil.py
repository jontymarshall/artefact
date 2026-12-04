"""Make optical_constants/astrosil.lnk from Draine's astronomical silicate table.

    python fetch_astrosil.py              download and write astrosil.lnk (if missing)
    python fetch_astrosil.py --force      write it again
    python fetch_astrosil.py --dest DIR   write DIR/optical_constants/astrosil.lnk

The source is the "astrosilicate" dielectric function of Draine (2003b, ApJ 598,
1026), file callindex.out_silD03 from
https://www.astro.princeton.edu/~draine/dust/dust.diel.html. Its columns are
wavelength (micron), eps_1 - 1, eps_2, Re(m) - 1 and Im(m). artefact reads a
``.lnk`` table of wavelength (micron), n and k, with wavelength ascending:
n = 1 + (Re(m) - 1) and k = Im(m).

Needs only numpy and an internet connection.
"""

import argparse
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent  # data/optical_constants

URL = "https://www.astro.princeton.edu/~draine/dust/diel/callindex.out_silD03"
TARGET = "astrosil.lnk"
HEADER_LINES = 5  # title, grain radius, temperature, number of rows, column names
TIMEOUT_SECONDS = 60


def convert(text):
    """(wavelength_um, n, k), wavelength ascending, from the Draine table's text."""
    lines = text.splitlines()
    expected = int(lines[3].split()[0])  # "     837 = number of wavelengths"
    table = np.loadtxt(lines[HEADER_LINES:], ndmin=2)
    if table.shape != (expected, 5):
        raise ValueError(f"expected {expected} rows of 5 columns, got {table.shape}")
    wave, _eps1, _eps2, n_minus_1, k = table.T
    order = np.argsort(wave)
    return wave[order], 1.0 + n_minus_1[order], k[order]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[1:]),
    )
    parser.add_argument("--force", action="store_true", help="replace an existing file")
    parser.add_argument(
        "--dest",
        type=Path,
        default=HERE.parent,
        help="data directory to write into (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    target = args.dest / "optical_constants" / TARGET
    if target.exists() and not args.force:
        print(f"{target} exists (use --force to replace it)")
        return 0

    with urllib.request.urlopen(URL, timeout=TIMEOUT_SECONDS) as response:
        text = response.read().decode("ascii")
    wave, n, k = convert(text)

    today = datetime.now(timezone.utc).date().isoformat()
    header = (
        "astronomical silicate: wavelength (micron), n, k\n"
        f"Draine (2003b, ApJ 598, 1026), {URL}, downloaded {today}"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        target, np.column_stack([wave, n, k]), fmt="%.6E", delimiter="\t", header=header
    )
    print(f"wrote {target} ({len(wave)} wavelengths)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
