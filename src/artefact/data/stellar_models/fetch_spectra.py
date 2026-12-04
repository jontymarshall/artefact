"""Make the stellar spectra stellar_models/*_spectrum.npz from the SVO.

    python fetch_spectra.py              download the spectra that are missing
    python fetch_spectra.py --force      download them all again
    python fetch_spectra.py --dest DIR   write into DIR/stellar_models/

``SPECTRA`` lists the models: BT-NextGen (AGSS2009) atmospheres (Allard, Homeier &
Freytag 2012) from the SVO Theoretical Spectra service
(https://svo2.cab.inta-csic.es/theory/newov2/). Each is stored as a compressed
NumPy archive with arrays ``wavelength`` (Angstrom), ``flux`` (erg/cm2/s/A) and
``header`` (SVO's comment lines), the format artefact's ``read_star`` expects for
``stype="spectrum"`` with ``model="G2V_spectrum"``. The numbers are SVO's, except
that rows at zero wavelength are dropped.

Needs numpy and astropy (both artefact dependencies) and an internet connection.
"""

import argparse
import io
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io.votable import parse

HERE = Path(__file__).resolve().parent  # data/stellar_models

SSAP_URL = "https://svo2.cab.inta-csic.es/theory/newov2/ssap.php"
MODEL = "bt-nextgen-agss2009"
TIMEOUT_SECONDS = 300

# file name (without .npz) -> (Teff in K, log g, [M/H])
SPECTRA = {
    "G2V_spectrum": (5700, 4.5, 0.0),
    "A0V_spectrum": (10000, 4.5, 0.0),
}


class SpectrumNotFoundError(LookupError):
    """SVO has no model with these parameters."""


def _get(params):
    url = f"{SSAP_URL}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def find_model(teff, logg, meta):
    """SVO's file id of the model with exactly these parameters."""
    answer = _get(
        {
            "model": MODEL,
            "REQUEST": "queryData",
            "teff_min": teff,
            "teff_max": teff,
            "logg_min": logg,
            "logg_max": logg,
            "meta_min": meta,
            "meta_max": meta,
        }
    )
    table = parse(io.BytesIO(answer)).get_first_table().to_table()
    if len(table) != 1:
        raise SpectrumNotFoundError(
            f"{MODEL} teff={teff} logg={logg} meta={meta}: SVO found {len(table)} models"
        )
    reference = str(table["Access.Reference"][0])  # ...ssap.php?model=...&fid=NNNN
    query = urllib.parse.parse_qs(urllib.parse.urlparse(reference).query)
    return query["fid"][0]


def fetch_spectrum(teff, logg, meta):
    """(wavelength, flux, header) of one model, as SVO's text table gives it."""
    text = _get(
        {"model": MODEL, "fid": find_model(teff, logg, meta), "format": "ascii"}
    )
    text = text.decode("ascii")
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    wavelength, flux = np.loadtxt(
        io.StringIO(text), comments="#", usecols=(0, 1), unpack=True
    )
    keep = wavelength > 0
    if keep.sum() < 2 or np.any(np.diff(wavelength[keep]) <= 0):
        raise ValueError(f"{MODEL} teff={teff}: unexpected wavelength column")
    return wavelength[keep], flux[keep], header


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[1:]),
    )
    parser.add_argument("--force", action="store_true", help="replace existing files")
    parser.add_argument(
        "--dest",
        type=Path,
        default=HERE.parent,
        help="data directory to write into (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    folder = args.dest / "stellar_models"
    folder.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, (teff, logg, meta) in SPECTRA.items():
        target = folder / f"{name}.npz"
        if target.exists() and not args.force:
            continue
        try:
            wavelength, flux, header = fetch_spectrum(teff, logg, meta)
        except SpectrumNotFoundError as error:
            failed.append(str(error))
            continue
        np.savez_compressed(
            target, wavelength=wavelength, flux=flux, header=np.array(header)
        )
        print(f"wrote {target.name} ({len(wavelength)} points)")
    for message in failed:
        print("MISSING:", message, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
