"""Build artefact's filter library: the curves in data/filters/ and data/filters.yaml.

    python fetch_filters.py              download what is missing, build ALMA and IRS
    python fetch_filters.py --force      download and build everything again
    python fetch_filters.py --dest DIR   write DIR/filters/*.csv and DIR/filters.yaml

By default the files are written next to this script (the curves) and in its parent
directory (filters.yaml), which is where artefact looks for them.

Three kinds of curve are made:

* ``SVO_FILTERS``: downloaded from the SVO Filter Profile Service
  (http://svo2.cab.inta-csic.es/theory/fps/; Rodrigo, Esplin & Jimenez 2012; Rodrigo &
  Solano 2020), with SVO's detector type and reference wavelength.
* ``ALMA_WINDOWS``: ALMA effective filters, transmission 1 inside each spectral window
  and 0 elsewhere (no atmosphere), as in ampere's gen_alma_effective_filter_curve.py.
* ``IRS_WINDOWS``: top-hat Spitzer IRS band averages (Chen et al. 2014, after Beichman
  et al. 2006).

``BANDS`` and ``PATTERNS`` give the photometry band names that filters.yaml maps to
these curves. Each curve file is named after its filter with "/" written as "_"
(``WISE/WISE.W3`` -> ``WISE_WISE.W3.csv``). It starts with ``# key: value`` lines
(name, detector, reference_um, source), then a ``wavelength_um,transmission`` table.

Needs only numpy and astropy (both artefact dependencies) and an internet connection
for the SVO downloads. A filter SVO cannot supply is reported at the end and the
script exits with status 1.
"""

import argparse
import io
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.io.votable import parse

HERE = Path(__file__).resolve().parent  # data/filters

# ---------------------------------------------------------------------------
# What to build
# ---------------------------------------------------------------------------

# SVO identifiers ("Facility/Instrument.Band") to download
SVO_FILTERS = [
    "2MASS/2MASS.H",
    "2MASS/2MASS.J",
    "2MASS/2MASS.Ks",
    "AKARI/IRC.L18W",
    "AKARI/IRC.S9W",
    "GAIA/GAIA3.G",
    "GAIA/GAIA3.Gbp",
    "GAIA/GAIA3.Grp",
    "Generic/Johnson.B",
    "Generic/Johnson.V",
    "Generic/Stromgren.b",
    "Generic/Stromgren.u",
    "Generic/Stromgren.v",
    "Generic/Stromgren.y",
    "Herschel/Pacs.blue",
    "Herschel/Pacs.green",
    "Herschel/Pacs.red",
    "Herschel/SPIRE.PLW",
    "Herschel/SPIRE.PMW",
    "Herschel/SPIRE.PSW",
    "IRAS/IRAS.100mu",
    "IRAS/IRAS.12mu",
    "IRAS/IRAS.25mu",
    "IRAS/IRAS.60mu",
    "JCMT/SCUBA2.450GHz",
    "JCMT/SCUBA2.850GHz",
    "PAN-STARRS/PS1.g",
    "PAN-STARRS/PS1.i",
    "PAN-STARRS/PS1.r",
    "PAN-STARRS/PS1.y",
    "PAN-STARRS/PS1.z",
    "Spitzer/IRAC.I1",
    "Spitzer/IRAC.I2",
    "Spitzer/IRAC.I3",
    "Spitzer/IRAC.I4",
    "Spitzer/MIPS.24mu",
    "Spitzer/MIPS.70mu",
    "WISE/WISE.W1",
    "WISE/WISE.W2",
    "WISE/WISE.W3",
    "WISE/WISE.W4",
]

# ALMA spectral windows in GHz, (start, end): the standard continuum setup of each band
ALMA_SOURCE = (
    "Standard ALMA continuum spectral windows "
    "(ampere gen_alma_effective_filter_curve.py), no atmosphere"
)
ALMA_WINDOWS: dict[str, tuple[list[tuple[float, float]], str]] = {
    "ALMA/ALMA.B1": ([(35, 37), (37, 39), (39, 41), (41, 43)], ALMA_SOURCE),
    "ALMA/ALMA.B3": ([(85, 87), (87, 89), (97, 99), (99, 101)], ALMA_SOURCE),
    "ALMA/ALMA.B4": ([(137, 139), (139, 141), (149, 151), (151, 153)], ALMA_SOURCE),
    "ALMA/ALMA.B5": ([(195, 197), (197, 199), (207, 209), (209, 211)], ALMA_SOURCE),
    "ALMA/ALMA.B6": ([(213, 214), (214, 216), (228, 230), (230, 232)], ALMA_SOURCE),
    "ALMA/ALMA.B7": (
        [(335.5, 337.5), (337.5, 339.5), (347.5, 349.5), (349.5, 351.5)],
        ALMA_SOURCE,
    ),
    "ALMA/ALMA.B8": ([(397, 399), (399, 401), (409, 411), (411, 413)], ALMA_SOURCE),
    "ALMA/ALMA.B9": (
        [(659, 661), (661, 663), (663, 665), (665, 667),
         (675, 677), (677, 679), (679, 681), (681, 683)],
        ALMA_SOURCE,
    ),
    "ALMA/ALMA.B10": (
        [(849.3, 851.2), (851.3, 853.3), (853.3, 855.2), (855.3, 857.2),
         (865.3, 867.2), (867.3, 869.2), (869.3, 871.2), (871.3, 873.2)],
        ALMA_SOURCE,
    ),
    # REASONS Band 6 (Matra et al. 2025): two 2 GHz windows at 243.1 and 245.1 GHz,
    # two 1.875 GHz windows at 227.2 and 230.1 GHz
    "ALMA/ALMA.B6.REASONS": (
        [(243.1 - 1.0, 243.1 + 1.0), (245.1 - 1.0, 245.1 + 1.0),
         (227.2 - 0.9375, 227.2 + 0.9375), (230.1 - 0.9375, 230.1 + 0.9375)],
        "REASONS survey Band 6 correlator setup (Matra et al. 2025), no atmosphere",
    ),
}  # fmt: skip

# Spitzer IRS band-average windows in micron (Chen et al. 2014; Beichman et al. 2006)
IRS_WINDOWS = {"Spitzer/IRS.13": (8.5, 13.0), "Spitzer/IRS.31": (30.0, 34.0)}

# filters.yaml: photometry band name -> (entry, optional comment). An entry has
#   filter        the curve's name (above)
#   index         reference spectrum F_nu ~ nu^-index (default 0, flat in F_nu)
#   blackbody_k   instead of index: a blackbody reference spectrum of this temperature
#   reference_um  normalisation wavelength of the reference spectrum (default: filter's)
#   monochromatic true for a flat flux density at one wavelength (no filter)
BANDS: dict[str, tuple[dict, str]] = {
    "Gaia.BP": ({"filter": "GAIA/GAIA3.Gbp"}, ""),
    "Gaia.G": ({"filter": "GAIA/GAIA3.G"}, ""),
    "Gaia.RP": ({"filter": "GAIA/GAIA3.Grp"}, ""),
    "Johnson.B": ({"filter": "Generic/Johnson.B"}, ""),
    "Johnson.V": ({"filter": "Generic/Johnson.V"}, ""),
    "Stromgren.u": ({"filter": "Generic/Stromgren.u"}, ""),
    "Stromgren.b": ({"filter": "Generic/Stromgren.b"}, ""),
    "Stromgren.v": ({"filter": "Generic/Stromgren.v"}, ""),
    "Stromgren.y": ({"filter": "Generic/Stromgren.y"}, ""),
    "PS1.g": ({"filter": "PAN-STARRS/PS1.g"}, ""),
    "PS1.r": ({"filter": "PAN-STARRS/PS1.r"}, ""),
    "PS1.i": ({"filter": "PAN-STARRS/PS1.i"}, ""),
    "PS1.z": ({"filter": "PAN-STARRS/PS1.z"}, ""),
    "PS1.y": ({"filter": "PAN-STARRS/PS1.y"}, ""),
    "2MASS.J": ({"filter": "2MASS/2MASS.J"}, ""),
    "2MASS.H": ({"filter": "2MASS/2MASS.H"}, ""),
    "2MASS.Ks": ({"filter": "2MASS/2MASS.Ks"}, ""),
    "WISE.W1": ({"filter": "WISE/WISE.W1", "index": 2}, ""),
    "WISE.W2": ({"filter": "WISE/WISE.W2", "index": 2}, ""),
    "WISE.W3": ({"filter": "WISE/WISE.W3", "index": 2}, ""),
    "WISE.W4": ({"filter": "WISE/WISE.W4", "index": 2}, ""),
    "IRAC.3.6": ({"filter": "Spitzer/IRAC.I1", "index": 1}, ""),
    "IRAC.4.5": ({"filter": "Spitzer/IRAC.I2", "index": 1}, ""),
    "IRAC.5.8": ({"filter": "Spitzer/IRAC.I3", "index": 1}, ""),
    "IRAC.8.0": ({"filter": "Spitzer/IRAC.I4", "index": 1}, ""),
    "AKARI.S9W": ({"filter": "AKARI/IRC.S9W", "index": 1}, ""),
    "AKARI.L18W": ({"filter": "AKARI/IRC.L18W", "index": 1}, ""),
    "IRAS.12": ({"filter": "IRAS/IRAS.12mu", "index": 1}, ""),
    "IRAS.25": ({"filter": "IRAS/IRAS.25mu", "index": 1}, ""),
    "IRAS.60": ({"filter": "IRAS/IRAS.60mu", "index": 1}, ""),
    "IRAS.100": ({"filter": "IRAS/IRAS.100mu", "index": 1}, ""),
    "Spitzer.MIPS24": ({"filter": "Spitzer/MIPS.24mu", "blackbody_k": 10000}, ""),
    "Spitzer.MIPS70": ({"filter": "Spitzer/MIPS.70mu", "blackbody_k": 10000}, ""),
    "MIPS.24um": ({"filter": "Spitzer/MIPS.24mu", "blackbody_k": 10000}, ""),
    "MIPS.70um": ({"filter": "Spitzer/MIPS.70mu", "blackbody_k": 10000}, ""),
    "Spitzer.IRS13": (
        {"filter": "Spitzer/IRS.13"},
        "the Chen et al. (2014) IRS fluxes are averages over 8.5-13 and 30-34 micron "
        "(Beichman et al. 2006)",
    ),
    "Spitzer.IRS31": ({"filter": "Spitzer/IRS.31"}, ""),
    "PACS.70": ({"filter": "Herschel/Pacs.blue", "index": 1}, ""),
    "PACS.100": ({"filter": "Herschel/Pacs.green", "index": 1}, ""),
    "PACS.160": ({"filter": "Herschel/Pacs.red", "index": 1}, ""),
    "PACS.70um": ({"filter": "Herschel/Pacs.blue", "index": 1}, ""),
    "PACS.100um": ({"filter": "Herschel/Pacs.green", "index": 1}, ""),
    "PACS.160um": ({"filter": "Herschel/Pacs.red", "index": 1}, ""),
    "SPIRE.250": ({"filter": "Herschel/SPIRE.PSW", "index": 1}, ""),
    "SPIRE.350": ({"filter": "Herschel/SPIRE.PMW", "index": 1}, ""),
    "SPIRE.500": ({"filter": "Herschel/SPIRE.PLW", "index": 1}, ""),
    "SPIRE.249um": ({"filter": "Herschel/SPIRE.PSW", "index": 1}, ""),
    "SPIRE.350um": ({"filter": "Herschel/SPIRE.PMW", "index": 1}, ""),
    "SPIRE.504um": ({"filter": "Herschel/SPIRE.PLW", "index": 1}, ""),
    "SCUBA-2.450um": ({"filter": "JCMT/SCUBA2.450GHz"}, ""),
    "ALMA.B7.856um": (
        {"filter": "ALMA/ALMA.B7"},
        "Band 7 at the standard continuum windows (Lovell et al. 2021)",
    ),
    "SCUBA-2.850um": ({"filter": "JCMT/SCUBA2.850GHz"}, ""),
}

# band names matched as a regular expression for the whole name, after BANDS
PATTERNS: list[tuple[dict, str]] = [
    (
        {"match": r"^ALMA\.[0-9.]+mm$", "filter": "ALMA/ALMA.B6.REASONS"},
        "the REASONS belt flux at each target's own wavelength, "
        "all from the one Band 6 correlator setup",
    ),
    (
        {"match": r"^IRS\.[0-9.]+um$", "monochromatic": True},
        "the binned Spitzer IRS spectrum and centimetre flux densities (ATCA, VLA)",
    ),
    ({"match": r"^(ATCA|VLA)\.[0-9.]+um$", "monochromatic": True}, ""),
]

YAML_HEADER = """\
# Which filter curve (data/filters/) goes with each photometry band name.
# Written by data/filters/fetch_filters.py: edit BANDS and PATTERNS there, not this file.
#
#   filter       the filter's name in the library: an SVO identifier, or one built by
#                fetch_filters.py (ALMA/..., Spitzer/IRS.13, Spitzer/IRS.31)
#   index        the catalog's reference spectrum: F_nu proportional to nu^-index
#                (0 = flat in F_nu, the default; 1 for IRAS, AKARI, IRAC, PACS and SPIRE;
#                2 for WISE). A catalog flux is the flux density of that spectrum at the
#                band's reference wavelength that gives the observed signal.
#   blackbody_k  instead of `index`: the reference spectrum is a blackbody of this
#                temperature (MIPS: 10000)
#   reference_um the wavelength the reference spectrum is normalised at (default: the
#                filter's own)
#   monochromatic  true for a band that is a flat flux density at one wavelength: it is
#                compared with the model at that wavelength and needs no filter
#
# Fluxes already colour corrected (taken from papers) are compared with the model at the
# reference wavelength; only bands with a flat reference spectrum (index 0) are
# band-integrated whatever their source. Bands without a filter are fitted at their
# wavelength and reported as missing.
"""

# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

SVO_URL = "https://svo2.cab.inta-csic.es/theory/fps/fps.php"
TIMEOUT_SECONDS = 60
ANGSTROM_PER_UM = 1e4
LIGHT_SPEED_UM_GHZ = 299792.458  # wavelength_um = this / frequency_GHz
ALMA_STEP_GHZ = 0.05  # sampling, fine enough to resolve the gaps between windows
ALMA_EDGE = 0.01  # zero samples beyond the outer windows, as a fraction of frequency
TOPHAT_SAMPLES = 200


@dataclass(frozen=True)
class Curve:
    """One filter: transmission against wavelength (micron)."""

    name: str
    wave_um: np.ndarray
    transmission: np.ndarray
    detector: str  # "photon" (photon counter) or "energy" (bolometer)
    reference_um: float | None
    source: str

    def __post_init__(self):
        if self.detector not in ("photon", "energy"):
            raise ValueError(f"{self.name}: unknown detector {self.detector!r}")
        if len(self.wave_um) < 2 or len(self.wave_um) != len(self.transmission):
            raise ValueError(f"{self.name}: needs matching wavelength and transmission")
        if np.any(np.diff(self.wave_um) <= 0):
            raise ValueError(f"{self.name}: wavelengths must increase")


class FilterNotFoundError(LookupError):
    """SVO does not know the filter, or its answer holds no curve."""


def file_name(name):
    """The library file of filter ``name``: "WISE/WISE.W3" -> "WISE_WISE.W3.csv"."""
    return name.replace("/", "_") + ".csv"


def read_name(path):
    """The filter name in a library file's ``# name:`` line, or None."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("#"):
                return None
            key, _, value = line[1:].partition(":")
            if key.strip() == "name":
                return value.strip()
    return None


def fetch_svo(name):
    """Download filter ``name`` from SVO; FilterNotFoundError if it has none."""
    url = f"{SVO_URL}?{urllib.parse.urlencode({'ID': name})}"
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
            content = response.read()
    except urllib.error.URLError as error:
        raise FilterNotFoundError(f"{name}: SVO request failed ({error})") from error
    try:
        votable = parse(io.BytesIO(content))
        table = votable.get_first_table().to_table()
    except Exception as error:  # an HTML error page or an empty answer
        raise FilterNotFoundError(
            f"{name}: unreadable answer from SVO ({type(error).__name__})"
        ) from error
    if len(table) < 2 or "Wavelength" not in table.colnames:
        raise FilterNotFoundError(f"{name}: SVO returned no transmission curve")

    wave = np.asarray(table["Wavelength"], dtype=float) / ANGSTROM_PER_UM
    transmission = np.asarray(table["Transmission"], dtype=float)
    order = np.argsort(wave)
    facts = {
        item.name: item.value
        for item in votable.iter_fields_and_params()
        if hasattr(item, "value")
    }
    reference = facts.get("WavelengthRef")
    today = datetime.now(timezone.utc).date().isoformat()
    return Curve(
        name=name,
        wave_um=wave[order],
        transmission=transmission[order],
        detector="photon" if str(facts.get("DetectorType", "1")) == "1" else "energy",
        reference_um=float(reference) / ANGSTROM_PER_UM if reference else None,
        source=f"SVO filter profile service {SVO_URL}?ID={name}, downloaded {today}",
    )


def alma_curve(name, windows, source):
    """Transmission 1 inside the spectral windows (GHz), 0 between and beyond them.

    Sampled evenly in frequency; the reference wavelength is that of the mean
    frequency inside the windows.
    """
    low = min(start for start, _ in windows)
    high = max(end for _, end in windows)
    frequency = np.arange(
        low * (1 - ALMA_EDGE), high * (1 + ALMA_EDGE) + ALMA_STEP_GHZ, ALMA_STEP_GHZ
    )
    inside = np.zeros_like(frequency, dtype=bool)
    for start, end in windows:
        inside |= (frequency > start) & (frequency < end)
    return Curve(
        name=name,
        wave_um=LIGHT_SPEED_UM_GHZ / frequency[::-1],
        transmission=inside[::-1].astype(float),
        detector="energy",
        reference_um=LIGHT_SPEED_UM_GHZ / float(np.mean(frequency[inside])),
        source=source,
    )


def tophat_curve(name, low_um, high_um, source, samples=TOPHAT_SAMPLES):
    """Equal transmission between two wavelengths (micron), zero just outside."""
    margin = 0.01 * (high_um - low_um)
    wave = np.concatenate(
        ([low_um - margin], np.linspace(low_um, high_um, samples), [high_um + margin])
    )
    transmission = np.concatenate(([0.0], np.ones(samples), [0.0]))
    return Curve(
        name=name,
        wave_um=wave,
        transmission=transmission,
        detector="photon",
        reference_um=(low_um + high_um) / 2,
        source=source,
    )


def built_curves():
    """The ALMA and Spitzer IRS curves, made here rather than downloaded, by name."""
    curves = {
        name: alma_curve(name, windows, source)
        for name, (windows, source) in ALMA_WINDOWS.items()
    }
    for name, (low, high) in IRS_WINDOWS.items():
        source = f"Top hat {low}-{high} micron: Chen et al. (2014) IRS band"
        curves[name] = tophat_curve(name, low, high, source)
    return curves


def write_curve(curve, directory):
    """Save ``curve`` in ``directory`` and return the file's path."""
    lines = [f"# name: {curve.name}", f"# detector: {curve.detector}"]
    if curve.reference_um is not None:
        lines.append(f"# reference_um: {curve.reference_um:.6g}")
    lines.append(f"# source: {curve.source}")
    lines.append("wavelength_um,transmission")
    lines += [
        f"{w:.9g},{t:.6g}"
        for w, t in zip(curve.wave_um, curve.transmission, strict=True)
    ]
    path = directory / file_name(curve.name)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# filters.yaml
# ---------------------------------------------------------------------------


def _yaml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    if any(char in text for char in "\\^$[]{}|*+?()#:,'\"&!%@`"):
        return "'" + text.replace("'", "''") + "'"  # single-quoted: no escapes
    return text


def _flow(entry):
    return "{" + ", ".join(f"{k}: {_yaml_value(v)}" for k, v in entry.items()) + "}"


def write_mapping(path):
    """Write filters.yaml from BANDS and PATTERNS and return its path."""
    lines = [YAML_HEADER.rstrip("\n"), "bands:"]
    for band, (entry, comment) in BANDS.items():
        if comment:
            lines.append(f"  # {comment}")
        lines.append(f"  {_yaml_value(band)}: {_flow(entry)}")
    lines += ["", "patterns:"]
    for entry, comment in PATTERNS:
        if comment:
            lines.append(f"  # {comment}")
        lines.append(f"  - {_flow(entry)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def mapped_filters():
    """Every filter name filters.yaml refers to."""
    entries = [entry for entry, _ in BANDS.values()] + [e for e, _ in PATTERNS]
    return {entry["filter"] for entry in entries if "filter" in entry}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[1:]),
    )
    parser.add_argument(
        "--force", action="store_true", help="replace curves that already exist"
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=HERE.parent,
        help="data directory to write into (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    filter_dir = args.dest / "filters"
    filter_dir.mkdir(parents=True, exist_ok=True)
    have = set() if args.force else {
        name for path in filter_dir.glob("*.csv") if (name := read_name(path))
    }  # fmt: skip
    built = built_curves()

    failed = []
    for name in sorted(set(SVO_FILTERS) | set(built)):
        if name in have:
            continue
        try:
            curve = built[name] if name in built else fetch_svo(name)
        except FilterNotFoundError as error:
            failed.append(str(error))
            continue
        path = write_curve(curve, filter_dir)
        print(f"wrote {path.name} ({len(curve.wave_um)} points, {curve.detector})")

    mapping = write_mapping(args.dest / "filters.yaml")
    print(f"wrote {mapping}")

    unknown = mapped_filters() - set(SVO_FILTERS) - set(built)
    for name in sorted(unknown):
        failed.append(f"{name}: used in BANDS/PATTERNS but not in SVO_FILTERS")
    for message in failed:
        print("MISSING:", message, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
