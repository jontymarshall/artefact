"""Tests for the data resolver (``artefact._data``), the fetch scripts, and the files
they make.

artefact ships no data: ``artefact-fetch-data`` downloads it (see tests/conftest.py
for how tests that need it are skipped when it is missing). These guard the failures
that only show up after ``pip install``: a fetch script or note missing from the
package, data looked for in the wrong place, or a bare name such as
``composition: astrosil`` that is only found when Python runs from the repository.

1. The package's data folder, ``ARTEFACT_DATA_DIR`` and the fetch scripts (offline).
2. ``data_path`` lookup order, suffixes and error messages.
3. The readers use it: ``RTModel.read_optical_constants`` and ``StarModel.read_star``
   / ``read_json``, with fetched names, local files and absolute paths.
"""

import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import artefact as art
from artefact._data import (
    DATA_DIR,
    FETCH_HINT,
    KINDS,
    NOTES,
    PACKAGE_DATA_DIR,
    data_path,
    list_data,
)
from artefact.fetch_data import SCRIPTS

# The files `artefact-fetch-data` makes that the examples and the PHOENIX fit rely
# on, by dataset (see conftest.DATASETS).
EXPECTED = {
    "astrosil": ("optical_constants", ["astrosil.lnk"]),
    "spectra": ("stellar_models", ["A0V_spectrum.npz", "G2V_spectrum.npz"]),
    "phoenix": ("stellar_models", ["phoenix_grid.npz", "phoenix_grid.sha256"]),
}


def load_script(relative):
    """Import a fetch script from the package's data folder (it is not a module)."""
    path = PACKAGE_DATA_DIR / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. The data folder and the fetch scripts
# ---------------------------------------------------------------------------


def test_the_package_holds_the_fetch_scripts_and_notes():
    for relative in SCRIPTS.values():
        assert (PACKAGE_DATA_DIR / relative).is_file(), relative
    for kind in KINDS:
        notes = [p.name for p in (PACKAGE_DATA_DIR / kind).glob("*.txt")]
        assert set(notes) & NOTES, kind


@pytest.mark.parametrize(
    "kind, name",
    [
        pytest.param(kind, n, marks=pytest.mark.data(dataset))
        for dataset, (kind, names) in EXPECTED.items()
        for n in names
    ],
)
def test_fetched_files_are_in_the_data_directory(kind, name):
    assert name in list_data(kind)
    assert (DATA_DIR / kind / name).stat().st_size > 0


@pytest.mark.data("filters")
def test_filter_library_is_fetched():
    curves = list_data("filters")
    assert len(curves) > 10
    assert all(name.endswith(".csv") for name in curves)


def test_list_data_is_sorted_and_only_lists_data_files():
    for kind in KINDS:
        names = list_data(kind)
        assert names == sorted(names)
        assert all((DATA_DIR / kind / name).is_file() for name in names)
        assert not any(name.endswith(".py") or name in NOTES for name in names)


def test_list_data_of_a_missing_folder_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr("artefact._data.DATA_DIR", tmp_path)
    assert list_data("filters") == []


def test_artefact_data_dir_sets_the_data_directory(tmp_path):
    code = (
        "import artefact._data as d, artefact.fitting as f;"
        " print(d.DATA_DIR, f.FILTER_DIR, sep='\\n')"
    )
    env = {**os.environ, "ARTEFACT_DATA_DIR": str(tmp_path)}
    output = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert output == [str(tmp_path), str(tmp_path / "filters")]


@pytest.mark.data("filters")
def test_package_paths_point_at_the_filters():
    from artefact import fitting

    assert fitting.FILTER_DIR.is_dir()
    assert fitting.DEFAULT_MAPPING_PATH.is_file()


@pytest.mark.data("phoenix")
def test_fetched_grid_matches_its_checksum():
    from artefact import phoenix

    phoenix.verify_shipped_grid()


def test_fetch_data_command_lists_every_dataset():
    from artefact import fetch_data

    with pytest.raises(SystemExit) as stop:
        fetch_data.main(["--help"])
    assert stop.value.code == 0
    with pytest.raises(SystemExit):
        fetch_data.main(["no_such_dataset"])


def test_fetch_filters_writes_curves_artefact_can_read(tmp_path):
    from artefact import fitting

    script = load_script(SCRIPTS["filters"])
    curves = script.built_curves()  # ALMA and IRS: made here, no download
    for curve in curves.values():
        path = script.write_curve(curve, tmp_path)
        assert path.name == script.file_name(curve.name)
        assert script.read_name(path) == curve.name
        back = fitting.read_filter(path)
        assert back.name == curve.name and back.detector == curve.detector
        np.testing.assert_allclose(back.wave_um, curve.wave_um, rtol=1e-8)
        np.testing.assert_array_equal(back.transmission, curve.transmission)


def test_fetch_filters_mapping_is_what_artefact_reads(tmp_path):
    from artefact import fitting

    script = load_script(SCRIPTS["filters"])
    mapping = fitting.load_mapping(script.write_mapping(tmp_path / "filters.yaml"))
    assert set(mapping.exact) == set(script.BANDS)
    assert mapping.spec_for("WISE.W3").index == 2.0
    assert mapping.spec_for("MIPS.24um").blackbody_k == 10000
    assert mapping.spec_for("ALMA.1.27mm").filter == "ALMA/ALMA.B6.REASONS"
    assert mapping.spec_for("IRS.12.5um").filter is None  # monochromatic
    # every filter the mapping names is one the script makes
    assert script.mapped_filters() <= set(script.SVO_FILTERS) | set(
        script.built_curves()
    )


def test_fetch_astrosil_converts_the_draine_table():
    script = load_script(SCRIPTS["astrosil"])
    text = (
        " ICOMP=17: Draine 2003 astrosilicate\n"
        "  0.1000 = grain radius (micron)\n"
        "   20.00 = grain temperature (K)\n"
        "       2 = number of wavelengths\n"
        "  wave(um)      eps_1-1    eps_2      Re(n)-1     Im(n)\n"
        "1.000000E+01  1.0E+00 1.0E-01  7.0E-01 9.0E-02\n"
        "1.000000E-01  2.0E+00 2.0E-01  9.0E-01 5.0E-02\n"
    )
    wave, n, k = script.convert(text)
    assert wave.tolist() == [0.1, 10.0]  # ascending
    assert n == pytest.approx([1.9, 1.7])
    assert k == pytest.approx([0.05, 0.09])
    with pytest.raises(ValueError, match="expected 3 rows"):
        script.convert(text.replace("       2 =", "       3 ="))


def test_fetch_phoenix_file_names_match_what_build_grid_reads():
    from artefact import phoenix

    script = load_script(SCRIPTS["phoenix"])
    files = script.model_files()
    assert len(files) == 1 + len(script.TEFF) * len(script.LOGG) * len(script.MH)
    folders = set(phoenix.METALLICITY_FOLDERS.values())
    for _url, relative in files[1:]:
        assert relative.parent.name in folders
        assert phoenix._FILE_NAME.match(relative.name), relative.name
    assert files[0][1].name == phoenix.WAVE_FILE


# ---------------------------------------------------------------------------
# 2. data_path
# ---------------------------------------------------------------------------


@pytest.mark.data("astrosil")
def test_bare_name_resolves_to_the_fetched_file():
    path = data_path("optical_constants", "astrosil", suffixes=(".lnk",))
    assert path == DATA_DIR / "optical_constants" / "astrosil.lnk"
    assert path.is_file()


@pytest.mark.data("astrosil")
def test_bare_name_resolves_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = data_path("optical_constants", "astrosil", suffixes=(".lnk",))
    assert path.is_file()
    assert path.resolve() == (DATA_DIR / "optical_constants" / "astrosil.lnk").resolve()


@pytest.mark.data("spectra")
def test_name_with_extension_needs_no_suffix():
    path = data_path("stellar_models", "G2V_spectrum.npz")
    assert path == DATA_DIR / "stellar_models" / "G2V_spectrum.npz"


@pytest.mark.data("astrosil")
def test_suffixes_are_tried_in_order():
    # "astrosil" itself does not exist, so the empty suffix misses and ".lnk" hits
    path = data_path("optical_constants", "astrosil", suffixes=("", ".lnk"))
    assert path.name == "astrosil.lnk"


def test_absolute_path_with_and_without_suffix(tmp_path):
    target = tmp_path / "mydust.lnk"
    target.write_text("1.0 1.5 0.1\n")

    assert data_path("optical_constants", str(target)) == target
    assert data_path("optical_constants", str(tmp_path / "mydust"), (".lnk",)) == target


def test_local_file_shadows_the_bundled_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "astrosil.lnk").write_text("1.0 1.5 0.1\n")

    path = data_path("optical_constants", "astrosil", suffixes=(".lnk",))
    assert path.resolve() == (tmp_path / "astrosil.lnk").resolve()


def test_name_with_a_folder_does_not_fall_back_to_the_bundled_data():
    with pytest.raises(FileNotFoundError):
        data_path("optical_constants", "somewhere/astrosil", suffixes=(".lnk",))


@pytest.mark.data("astrosil")
def test_missing_file_error_lists_what_was_tried_and_what_is_bundled():
    with pytest.raises(FileNotFoundError) as error:
        data_path("optical_constants", "no_such_dust", suffixes=(".lnk",))

    message = str(error.value)
    assert "no_such_dust.lnk" in message
    assert str(DATA_DIR / "optical_constants") in message
    assert "astrosil.lnk" in message  # the fetched alternatives are named
    assert FETCH_HINT in message  # and how to fetch more


def test_unknown_kind_is_an_error():
    with pytest.raises(FileNotFoundError):
        data_path("not_a_kind", "anything")


def test_directories_are_not_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        data_path("optical_constants", str(tmp_path))


def test_public_helpers_are_exported():
    assert art.data_path is data_path
    assert art.list_data is list_data


# ---------------------------------------------------------------------------
# 3. The readers use it
# ---------------------------------------------------------------------------

STAR = dict(
    stype="blackbody",
    tstar=5772.0,
    rstar=1.0,
    dstar=10.0,
    lmin=0.5,
    lmax=2000.0,
    nwav=40,
)


@pytest.mark.data("astrosil")
def test_bundled_optical_constants_by_bare_name(tmp_path, monkeypatch):
    monkeypatch.chdir(
        tmp_path
    )  # nothing named astrosil here: must come from the package
    model = art.RTModel()
    model.parameters.update({**STAR, "composition": "astrosil"})
    model.make_star()
    model.read_optical_constants()

    assert model.oc_nk.shape == model.sed_wave.shape
    assert np.all(model.oc_nk.real > 0)
    assert np.all(model.oc_nk.imag <= 0)  # n - ik convention


def test_optical_constants_from_a_user_file(tmp_path):
    (tmp_path / "custom.lnk").write_text(
        "# wavelength n k\n0.01 1.5 0.1\n1e5 1.5 0.1\n"
    )
    model = art.RTModel()
    model.parameters.update({**STAR, "composition": str(tmp_path / "custom")})
    model.make_star()
    model.read_optical_constants()

    assert model.oc_nk == pytest.approx(1.5 - 0.1j)


@pytest.mark.data("astrosil")
def test_optical_constants_missing_file_names_the_bundled_ones(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = art.RTModel()
    model.parameters.update({**STAR, "composition": "olivine"})
    model.make_star()
    with pytest.raises(FileNotFoundError, match="astrosil"):
        model.read_optical_constants()


@pytest.mark.data("spectra")
def test_read_star_with_a_bundled_spectrum(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    star = art.StarModel()
    star.parameters = {"model": "G2V_spectrum.npz"}
    waves, spectrum = star.read_star()

    assert waves.min() < 0.5 < 5.0 < waves.max()  # wavelengths are in um
    assert np.all(
        np.diff(waves) >= 0
    )  # non-decreasing: the SVO tables repeat some points
    assert np.all(spectrum >= 0)

    # the extension may be left off
    star.parameters = {"model": "G2V_spectrum"}
    waves_again, spectrum_again = star.read_star()
    assert np.array_equal(waves, waves_again)
    assert np.array_equal(spectrum, spectrum_again)


@pytest.mark.data("spectra")
@pytest.mark.parametrize("name", ["G2V_spectrum", "A0V_spectrum"])
def test_bundled_spectra_are_complete_physical_models(name):
    star = art.StarModel()
    star.parameters = {"model": name}
    waves, spectrum = star.read_star()

    assert len(waves) == len(spectrum) > 100_000
    assert waves.min() < 0.01 and waves.max() > 500.0  # um: UV to far-IR (to ~1 mm)
    assert np.all(np.isfinite(waves)) and np.all(np.isfinite(spectrum))
    assert spectrum.max() > 0.0


def test_read_star_npz_matches_the_text_table(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wave_angstrom = np.array([1e3, 1e4, 1e5, 1e6])
    flux = np.array([3.0, 2.0, 1.0, 0.5])
    np.savetxt(tmp_path / "table.txt", np.c_[wave_angstrom, flux])
    np.savez(tmp_path / "table.npz", wavelength=wave_angstrom, flux=flux)

    from_text = art.StarModel()
    from_text.parameters = {"model": "table.txt"}
    from_npz = art.StarModel()
    from_npz.parameters = {"model": "table.npz"}

    for a, b in zip(from_text.read_star(), from_npz.read_star(), strict=True):
        assert np.array_equal(a, b)


def test_read_star_with_a_local_spectrum(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wave_angstrom = np.array([1e3, 1e4, 1e5])
    np.savetxt(tmp_path / "mystar.txt", np.c_[wave_angstrom, [3.0, 2.0, 1.0]])

    star = art.StarModel()
    star.parameters = {"model": "mystar.txt"}
    waves, spectrum = star.read_star()

    assert waves == pytest.approx(wave_angstrom * 1e-4)
    assert spectrum == pytest.approx(np.array([3.0, 2.0, 1.0]) * art.CGS_FLAM_TO_SI)


@pytest.mark.parametrize("name", ["mystar.json", "mystar"])
def test_read_json_with_and_without_extension(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    data = {"star_spec": {"wavelength": [1.0, 10.0, 100.0], "fnujy": [4.0, 2.0, 1.0]}}
    (tmp_path / "mystar.json").write_text(json.dumps(data))

    star = art.StarModel()
    star.parameters = {"model": name}
    waves, spectrum = star.read_json()

    assert waves == pytest.approx([1.0, 10.0, 100.0])
    expected = np.array([4.0, 2.0, 1.0]) * 1e-26 * art.C_LIGHT / (waves * art.UM) ** 2
    assert spectrum == pytest.approx(expected)
