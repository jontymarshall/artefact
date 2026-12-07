"""Tests for resolved model images (``RTModel.make_image``, ``convolve_beam``).

The expected values come from independent calculations: conservation of the total
flux, the 1 / cos(i) brightening of an inclined optically thin disc checked on
individual pixels, the orientation of the major axis checked by which pixels are
lit, and the exact area normalisation of the beam.
"""

import numpy as np
import pytest

import artefact as art
from artefact import RTModel

UM = art.UM
C = art.C_LIGHT


def rel(expected, tol=1e-6):
    return pytest.approx(expected, rel=tol, abs=0)


PARAMS = dict(
    stype="blackbody", lstar=1.0, rstar=1.0, tstar=5772.0, dstar=10.0,
    lmin=0.5, lmax=2000.0, nwav=200,
    amin=1.0, amax=100.0, density=2.5, ngrain=4, mdust=0.01, q=-3.5,
    dtype="onepl", rin=40.0, rout=80.0, alpha_out=-1.0, nring=30,
)  # fmt: skip


def fake_mie(m, x):
    x = np.asarray(x, dtype=float)
    qext = 2.0 * (1.0 - np.exp(-x))
    return qext, 0.4 * qext, 0.0 * qext, 0.0 * qext


@pytest.fixture
def disc(monkeypatch):
    """A model with thermal emission and scattered light, still in F_lambda."""
    monkeypatch.setattr(art.core, "mie_efficiencies", fake_mie)
    model = RTModel()
    model.parameters.update(PARAMS)
    model.make_star()
    model.make_dust()
    model.oc_nk = np.full(model.sed_wave.shape, 1.5 - 0.1j)
    model.make_disc()
    model.calculate_surface_density()
    model.calculate_qabs()
    model.calculate_dust_emission(mode="bb")
    model.calculate_dust_scatter()
    return model


def total_flux_mjy(model, wavelength, which=("emit", "scat")):
    """Disc flux at one wavelength in mJy, from the summed spectra."""
    spectrum = sum(getattr(model, f"sed_{name}") for name in which)
    if not model._in_fnu:
        spectrum = spectrum * (model.sed_wave * UM) ** 2 / C
    return np.interp(wavelength, model.sed_wave, spectrum)


def ring_flux_mjy(model, wavelength, component="total"):
    """Flux of each annulus in mJy for "emit", "scat" or both ("total")."""
    rings = 0.0
    if component in ("emit", "total"):
        rings = rings + model.sed_ringe.sum(axis=1)
    if component in ("scat", "total"):
        rings = rings + model.sed_rings.sum(axis=1)
    if not model._in_fnu:
        rings = rings * ((model.sed_wave * UM) ** 2 / C)
    return np.array([np.interp(wavelength, model.sed_wave, r) for r in rings])


def phase_weight(cos_theta, g1=art.HG_G1, g2=art.HG_G2, weight=art.HG_WEIGHT):
    """4 pi p(theta): the scattered flux relative to isotropic scattering."""
    return 4 * np.pi * art.two_component_hg(cos_theta, g1, g2, weight)


# ---------------------------------------------------------------------------
# Flux and brightness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("inc,pa", [(0.0, 0.0), (60.0, 33.0), (80.0, 120.0)])
@pytest.mark.parametrize("aspect", [0.0, 0.03, 0.1])
def test_image_conserves_the_thermal_flux(disc, inc, pa, aspect):
    image = disc.make_image(
        70.0, component="emit", inc=inc, pa=pa, npix=200, aspect=aspect
    )
    assert image.data.sum() == rel(total_flux_mjy(disc, 70.0, ("emit",)), 1e-2)


@pytest.mark.parametrize("inc,pa", [(0.0, 0.0), (60.0, 33.0), (80.0, 120.0)])
def test_image_conserves_isotropically_scattered_flux(disc, inc, pa):
    image = disc.make_image(
        24.0, component="scat", inc=inc, pa=pa, npix=200, g1=0.0, g2=0.0
    )
    assert image.data.sum() == rel(total_flux_mjy(disc, 24.0, ("scat",)), 1e-2)


def test_near_edge_on_thick_disc_still_conserves_flux(disc):
    image = disc.make_image(
        70.0, component="emit", inc=86.0, pa=15.0, npix=240, aspect=0.05
    )
    assert image.data.sum() == rel(total_flux_mjy(disc, 70.0, ("emit",)), 3e-2)


def test_image_flux_converges_as_the_pixelation_is_refined(disc):
    expected = total_flux_mjy(disc, 70.0, ("emit",))
    kwargs = dict(component="emit", inc=50.0, pa=20.0)
    coarse = disc.make_image(70.0, npix=60, oversample=1, **kwargs)
    fine = disc.make_image(70.0, npix=240, oversample=3, **kwargs)
    assert abs(fine.data.sum() / expected - 1) < abs(coarse.data.sum() / expected - 1)
    assert fine.data.sum() == rel(expected, 3e-3)


def test_total_image_is_the_sum_of_the_emission_and_scattered_images(disc):
    total = disc.make_image(24.0, component="total", inc=40.0, pa=10.0).data
    emit = disc.make_image(24.0, component="emit", inc=40.0, pa=10.0).data
    scat = disc.make_image(24.0, component="scat", inc=40.0, pa=10.0).data
    assert total == rel(emit + scat, 1e-12)
    assert np.all(emit > 0) or np.any(emit > 0)


def test_inclined_pixel_is_brighter_by_one_over_cos_i_and_matches_the_ring_flux(disc):
    """Surface brightness of an optically thin sheet scales as 1 / cos(i)."""
    npix, c, k, inc = 201, 100, 62, 60.0
    # 1 pixel = 1 au at 10 pc; the thinnest disc allowed (aspect floor 1e-3, so the
    # tolerance covers the O(aspect^2) variation of H across the line of sight)
    kwargs = dict(npix=npix, pixscale=0.1, oversample=1, aspect=0.0, component="emit")
    face_on = disc.make_image(70.0, inc=0.0, **kwargs).data
    tilted = disc.make_image(70.0, inc=inc, pa=90.0, **kwargs).data

    edges = disc.edges
    ring = np.searchsorted(edges, k, side="right") - 1
    flux = ring_flux_mjy(disc, 70.0, "emit")[ring]
    per_area = flux / (np.pi * (edges[ring + 1] ** 2 - edges[ring] ** 2))
    expected_face_on = per_area * 1.0**2  # mJy per 1 au^2 pixel

    assert face_on[c, c - k] == rel(expected_face_on, 1e-5)
    # on the major axis (east-west for PA = 90), then on the minor axis
    assert tilted[c, c - k] == rel(expected_face_on / np.cos(np.radians(inc)), 1e-5)
    assert tilted[c + int(k * np.cos(np.radians(inc))), c] == rel(
        expected_face_on / np.cos(np.radians(inc)), 1e-5
    )


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def lit_extent(data):
    rows, cols = np.nonzero(data)
    return cols.max() - cols.min() + 1, rows.max() - rows.min() + 1  # width, height


def test_image_is_foreshortened_along_the_minor_axis_and_follows_the_position_angle(
    disc,
):
    kwargs = dict(
        npix=201, pixscale=0.1, oversample=1, inc=60.0, aspect=0.0, component="emit"
    )
    width, height = lit_extent(disc.make_image(70.0, pa=90.0, **kwargs).data)
    assert width == pytest.approx(160, abs=3) and height == pytest.approx(80, abs=3)
    width, height = lit_extent(disc.make_image(70.0, pa=0.0, **kwargs).data)
    assert width == pytest.approx(80, abs=3) and height == pytest.approx(160, abs=3)


def test_position_angle_is_measured_east_of_north_with_east_to_the_left(disc):
    image = disc.make_image(
        70.0,
        inc=60.0,
        pa=30.0,
        npix=201,
        pixscale=0.1,
        oversample=1,
        aspect=0.0,
        component="emit",
    ).data
    c = 100
    # The major axis points to (east, north) = (sin 30, cos 30) = (0.5, 0.87):
    # 35 au east and 61 au north of the star, with east to the left.
    assert image[c + 61, c - 35] > 0
    assert image[c + 61, c + 35] == 0  # the mirror image across the north axis


@pytest.mark.parametrize(
    "kwargs", [dict(component="emit"), dict(component="scat", g1=0.0, g2=0.0)]
)
def test_image_is_point_symmetric_about_the_star_without_anisotropy(disc, kwargs):
    image = disc.make_image(
        70.0, inc=55.0, pa=25.0, npix=101, pixscale=0.2, **kwargs
    ).data
    assert image == pytest.approx(image[::-1, ::-1], rel=1e-9, abs=1e-30)


def test_default_field_of_view_holds_the_whole_disc(disc):
    image = disc.make_image(70.0, npix=100, component="emit")
    assert image.pixscale == rel(2.4 * disc.edges[-1] / PARAMS["dstar"] / 100)
    assert np.all(image.data[0] == 0) and np.all(image.data[:, 0] == 0)


# ---------------------------------------------------------------------------
# Star, units and wavelength handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("npix", [100, 101])
def test_star_is_added_as_a_point_source_at_the_centre(disc, npix):
    without = disc.make_image(10.0, npix=npix)
    with_star = disc.make_image(10.0, npix=npix, include_star=True)
    star = np.interp(10.0, disc.sed_wave, disc.sed_star * (disc.sed_wave * UM) ** 2 / C)
    assert (with_star.data - without.data).sum() == rel(star, 1e-9)
    lit = np.argwhere(with_star.data != without.data)
    assert len(lit) == (4 if npix % 2 == 0 else 1)
    assert np.all(np.abs(lit - npix / 2 + 0.5) <= 0.5)


def test_image_is_the_same_before_and_after_flam_to_fnu(disc):
    before = disc.make_image(70.0, inc=45.0, pa=15.0, include_star=True).data
    disc.flam_to_fnu()
    after = disc.make_image(70.0, inc=45.0, pa=15.0, include_star=True).data
    assert after == rel(before, 1e-12)


def test_unit_conversions(disc):
    pix = disc.make_image(70.0, beam=0.8, npix=100, unit="mJy/pixel")
    area = disc.make_image(70.0, beam=0.8, npix=100, unit="mJy/arcsec2")
    per_beam = disc.make_image(70.0, beam=0.8, npix=100, unit="mJy/beam")
    beam_area = np.pi * 0.8**2 / (4 * np.log(2))  # arcsec^2
    assert area.data == rel(pix.data / pix.pixscale**2, 1e-12)
    assert per_beam.data == rel(pix.data * beam_area / pix.pixscale**2, 1e-12)
    assert (pix.unit, area.unit, per_beam.unit) == (
        "mJy/pixel",
        "mJy/arcsec2",
        "mJy/beam",
    )


def test_beam_smooths_the_image_and_conserves_flux(disc):
    sharp = disc.make_image(70.0, npix=200, inc=30.0)
    blurred = disc.make_image(70.0, npix=200, inc=30.0, beam=1.0)
    assert blurred.data.sum() == rel(sharp.data.sum(), 1e-6)
    assert blurred.data.max() < sharp.data.max()


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (dict(component="star"), "component"),
        (dict(wavelength=1e5), "outside the model grid"),
        (dict(wavelength=0.01), "outside the model grid"),
        (dict(inc=90.0), "inc"),
        (dict(inc=-5.0), "inc"),
        (dict(npix=1), "npix"),
        (dict(oversample=0), "oversample"),
        (dict(unit="Jy"), "unit"),
        (dict(unit="mJy/beam"), "needs a beam"),
    ],
)
def test_make_image_rejects_bad_arguments(disc, kwargs, message):
    args = dict(wavelength=70.0)
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        disc.make_image(**args)


def test_make_image_asks_for_the_missing_calculations():
    model = RTModel()
    model.parameters.update(PARAMS)
    with pytest.raises(ValueError, match="make_disc"):
        model.make_image(70.0)
    model.make_star()
    model.make_dust()
    model.make_disc()
    with pytest.raises(ValueError, match="calculate_dust_emission"):
        model.make_image(70.0)


# ---------------------------------------------------------------------------
# convolve_beam and FITS output
# ---------------------------------------------------------------------------


def test_convolve_beam_gaussian_has_the_requested_fwhm_and_conserves_flux():
    image = np.zeros((201, 201))
    image[100, 100] = 5.0
    out = art.convolve_beam(image, 10.0)
    assert out.sum() == rel(5.0, 1e-9)
    profile = out[100, 100:]
    half = np.interp(0.5 * profile[0], profile[::-1], np.arange(len(profile))[::-1])
    assert 2 * half == pytest.approx(10.0, rel=0.03)


def test_convolve_beam_psf_array_matches_the_equivalent_gaussian():
    rng = np.random.default_rng(1)
    image = np.zeros((101, 101))
    image[rng.integers(30, 70, 5), rng.integers(30, 70, 5)] = 1.0
    sigma = 3.0
    y, x = np.mgrid[-20:21, -20:21]
    psf = np.exp(-0.5 * (x**2 + y**2) / sigma**2)
    from_psf = art.convolve_beam(image, 5.0 * psf)  # scale is irrelevant
    from_gauss = art.convolve_beam(image, sigma / art.FWHM_TO_SIGMA)
    assert np.max(np.abs(from_psf - from_gauss)) < 2e-3 * from_gauss.max()


@pytest.mark.parametrize(
    "bad", [0.0, -2.0, np.zeros((5, 5)), np.ones(5), np.ones((4, 4))]
)
def test_convolve_beam_rejects_invalid_beams(bad):
    with pytest.raises(ValueError):
        art.convolve_beam(np.ones((8, 8)), bad)


def test_image_header_describes_a_tangent_plane_with_east_to_the_left(disc):
    image = disc.make_image(70.0, npix=64, pixscale=0.25, beam=1.5, inc=30.0, pa=40.0)
    header = image.header()
    assert header["ASPECT"] == art.ASPECT_RATIO
    assert (header["HGG1"], header["HGG2"], header["HGWEIGHT"]) == (
        art.HG_G1,
        art.HG_G2,
        art.HG_WEIGHT,
    )
    assert header["CDELT1"] == rel(-0.25 / 3600) and header["CDELT2"] == rel(
        0.25 / 3600
    )
    assert header["CRPIX1"] == 32.5 and header["CRPIX2"] == 32.5
    assert header["BUNIT"] == "mJy/pixel" and header["WAVELEN"] == 70.0
    assert header["BMAJ"] == rel(1.5 / 3600) and header["BMIN"] == header["BMAJ"]
    assert (header["INC"], header["PA"]) == (30.0, 40.0)


def test_image_without_a_beam_has_no_beam_keywords(disc):
    assert "BMAJ" not in disc.make_image(70.0).header()
    # thermal emission has no phase function, so no phase keywords either
    assert "HGG1" not in disc.make_image(70.0, component="emit").header()


def test_image_round_trips_through_a_fits_file(disc, tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    image = disc.make_image(70.0, npix=32, beam=1.0)
    path = tmp_path / "disc.fits"
    image.writeto(path)
    with fits.open(path) as hdus:
        assert hdus[0].data == pytest.approx(image.data.astype(np.float32), rel=1e-6)
        assert hdus[0].header["BUNIT"] == "mJy/pixel"
        assert hdus[0].header["CDELT1"] < 0


# ---------------------------------------------------------------------------
# Scale height
# ---------------------------------------------------------------------------


def test_default_aspect_ratio_is_0_03_and_can_come_from_the_parameters(disc):
    default = disc.make_image(70.0, component="emit", inc=50.0, npix=60)
    explicit = disc.make_image(70.0, component="emit", inc=50.0, npix=60, aspect=0.03)
    assert art.ASPECT_RATIO == 0.03 and default.aspect == 0.03
    assert default.data == rel(explicit.data, 1e-12)

    disc.parameters["aspect"] = 0.1
    from_parameters = disc.make_image(70.0, component="emit", inc=50.0, npix=60)
    thick = disc.make_image(70.0, component="emit", inc=50.0, npix=60, aspect=0.1)
    assert from_parameters.aspect == 0.1
    assert from_parameters.data == rel(thick.data, 1e-12)
    assert disc.make_image(70.0, component="emit", npix=60, aspect=0.03).aspect == 0.03


def test_negative_aspect_ratio_is_rejected(disc):
    with pytest.raises(ValueError, match="aspect"):
        disc.make_image(70.0, aspect=-0.1)


def test_scale_height_does_not_change_a_face_on_thermal_image(disc):
    thin = disc.make_image(70.0, component="emit", inc=0.0, npix=100, aspect=0.0)
    thick = disc.make_image(70.0, component="emit", inc=0.0, npix=100, aspect=0.2)
    assert thick.data.sum() == rel(thin.data.sum(), 1e-3)
    # pixels straddling the disc edge may be point-sampled differently; the rest agree
    lit = thin.data > 0
    assert np.median(thick.data[lit] / thin.data[lit]) == rel(1.0, 1e-6)


@pytest.mark.parametrize("aspect", [0.0, 0.2])
def test_minor_axis_spread_follows_the_vertical_structure(disc, aspect):
    """Variance across the major axis is <y^2> cos^2(i) + <z^2> sin^2(i), with
    <y^2> = <r^2> / 2 and <z^2> = aspect^2 <r^2>;
    <r^2> in an annulus is (r1^2 + r2^2) / 2."""
    inc = 80.0
    image = disc.make_image(
        70.0, component="emit", inc=inc, pa=90.0, npix=160, oversample=2, aspect=aspect
    )
    n = image.data.shape[0]
    north = (np.arange(n) + 0.5 - n / 2) * image.pixscale * PARAMS["dstar"]  # au
    variance = np.sum(image.data * north[:, None] ** 2) / image.data.sum()

    edges = disc.edges
    weights = ring_flux_mjy(disc, 70.0, "emit")
    mean_r2 = np.sum(weights * 0.5 * (edges[1:] ** 2 + edges[:-1] ** 2)) / weights.sum()
    c, s = np.cos(np.radians(inc)), np.sin(np.radians(inc))
    assert variance == rel(mean_r2 * (0.5 * c**2 + aspect**2 * s**2), 3e-2)


def test_thicker_disc_is_taller_on_the_sky_but_not_wider(disc):
    kwargs = dict(component="emit", inc=75.0, pa=90.0, npix=200, oversample=1)
    thin = disc.make_image(70.0, aspect=0.0, **kwargs).data
    thick = disc.make_image(70.0, aspect=0.1, **kwargs).data
    width_thin, height_thin = lit_extent(thin > 1e-3 * thin.max())
    width_thick, height_thick = lit_extent(thick > 1e-3 * thick.max())
    assert height_thick > height_thin + 8
    assert width_thick == pytest.approx(width_thin, abs=3)
    assert thick.max() < thin.max()


# ---------------------------------------------------------------------------
# Two-component Henyey-Greenstein phase function
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "g1,g2,weight",
    [(0.0, 0.0, 1.0), (0.7, -0.2, 0.7), (0.9, -0.5, 0.3), (-0.3, 0.4, 0.5)],
)
def test_two_component_hg_is_normalised_over_the_sphere(g1, g2, weight):
    mu = np.linspace(-1.0, 1.0, 400001)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    total = 2 * np.pi * integrate(art.two_component_hg(mu, g1, g2, weight), mu)
    assert total == rel(1.0, 1e-4)


def test_henyey_greenstein_limits_and_closed_form():
    assert art.henyey_greenstein(0.3, 0.0) == rel(1 / (4 * np.pi), 1e-12)
    g = 0.7
    assert art.henyey_greenstein(0.0, g) == rel(
        (1 - g**2) / (4 * np.pi * (1 + g**2) ** 1.5)
    )
    assert art.henyey_greenstein(1.0, g) > art.henyey_greenstein(-1.0, g)
    assert art.henyey_greenstein(-1.0, -g) > art.henyey_greenstein(1.0, -g)
    mixed = art.two_component_hg(0.4, 0.8, -0.3, 0.25)
    assert mixed == rel(
        0.25 * art.henyey_greenstein(0.4, 0.8)
        + 0.75 * art.henyey_greenstein(0.4, -0.3),
        1e-12,
    )
    assert art.two_component_hg(0.4, 0.8, -0.3, 1.0) == rel(
        art.henyey_greenstein(0.4, 0.8), 1e-12
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda: art.henyey_greenstein(0.0, 1.0),
        lambda: art.henyey_greenstein(0.0, -1.2),
        lambda: art.two_component_hg(0.0, 0.5, -0.5, 1.5),
        lambda: art.two_component_hg(0.0, 0.5, -0.5, -0.1),
    ],
)
def test_phase_function_rejects_invalid_parameters(call):
    with pytest.raises(ValueError):
        call()


def test_face_on_thin_disc_scatters_at_ninety_degrees(disc):
    """Starlight reaches a face-on grain from the side: theta = 90 degrees."""
    g1, g2, w = 0.8, -0.3, 0.6
    image = disc.make_image(
        24.0, component="scat", inc=0.0, npix=200, aspect=0.0, g1=g1, g2=g2, hg_weight=w
    )
    expected = total_flux_mjy(disc, 24.0, ("scat",)) * phase_weight(0.0, g1, g2, w)
    assert image.data.sum() == rel(expected, 1e-2)
    assert image.phase == (g1, g2, w)


def test_near_and_far_sides_of_an_inclined_thin_ring_have_the_exact_phase_weights(disc):
    """For a razor-thin disc a grain on the minor axis has cos(theta) = +/- sin(i);
    the side at PA + 90 degrees (east for PA = 0) is nearer the observer."""
    inc, k, c = 60.0, 62, 100
    image = disc.make_image(
        24.0,
        component="scat",
        inc=inc,
        pa=0.0,
        npix=201,
        pixscale=0.1,
        oversample=1,
        aspect=0.0,
    ).data
    edges = disc.edges
    ring = np.searchsorted(edges, k, side="right") - 1
    flux = ring_flux_mjy(disc, 24.0, "scat")[ring]
    isotropic = (
        flux
        / (np.pi * (edges[ring + 1] ** 2 - edges[ring] ** 2))
        / np.cos(np.radians(inc))
    )
    sin_i = np.sin(np.radians(inc))
    east, west = image[c, c - 31], image[c, c + 31]  # minor axis: 62 cos(60) = 31 au
    assert east == rel(isotropic * phase_weight(+sin_i), 1e-4)
    assert west == rel(isotropic * phase_weight(-sin_i), 1e-4)
    assert east > west


def test_forward_scattering_brightens_the_near_side_only_when_anisotropic(disc):
    def east_over_west(**kwargs):
        data = disc.make_image(
            24.0, component="scat", inc=60.0, pa=0.0, npix=200, **kwargs
        ).data
        return data[:, :100].sum() / data[:, 100:].sum()  # east is the left half

    assert east_over_west(g1=0.0, g2=0.0) == rel(1.0, 1e-9)
    assert east_over_west() > 1.5


def test_phase_function_applies_to_scattered_light_only(disc):
    default = disc.make_image(70.0, component="emit", inc=60.0, npix=80)
    changed = disc.make_image(
        70.0, component="emit", inc=60.0, npix=80, g1=0.95, g2=-0.9
    )
    assert changed.data == rel(default.data, 1e-12)
    assert changed.phase is None

    kwargs = dict(inc=60.0, pa=30.0, npix=80)
    total = disc.make_image(24.0, component="total", **kwargs).data
    parts = (
        disc.make_image(24.0, component="emit", **kwargs).data
        + disc.make_image(24.0, component="scat", **kwargs).data
    )
    assert total == rel(parts, 1e-12)


def test_average_over_viewing_directions_recovers_the_isotropic_flux(disc):
    """p integrates to 1 over the sphere, so the scattered flux averaged over
    viewing directions (uniform in cos i) is the isotropic flux."""
    nodes, weights = np.polynomial.legendre.leggauss(8)
    mu, weights = 0.5 * (nodes + 1), 0.5 * weights
    flux = [
        disc.make_image(
            24.0,
            component="scat",
            inc=np.degrees(np.arccos(m)),
            pa=0.0,
            npix=120,
            oversample=1,
            aspect=0.1,
        ).data.sum()
        for m in mu
    ]
    assert np.sum(weights * np.array(flux)) == rel(
        total_flux_mjy(disc, 24.0, ("scat",)), 3e-2
    )


def test_phase_function_parameters_can_come_from_the_model_parameters(disc):
    explicit = disc.make_image(
        24.0, component="scat", inc=50.0, npix=60, g1=0.9, g2=-0.4, hg_weight=0.2
    )
    disc.parameters.update(hg_g1=0.9, hg_g2=-0.4, hg_weight=0.2)
    from_parameters = disc.make_image(24.0, component="scat", inc=50.0, npix=60)
    assert from_parameters.data == rel(explicit.data, 1e-12)
    assert from_parameters.phase == (0.9, -0.4, 0.2)
    override = disc.make_image(
        24.0, component="scat", inc=50.0, npix=60, g1=0.0, g2=0.0
    )
    assert override.phase == (0.0, 0.0, 0.2)


@pytest.mark.parametrize(
    "kwargs", [dict(g1=1.0), dict(g2=-1.5), dict(hg_weight=1.2), dict(nlos=1)]
)
def test_make_image_rejects_invalid_phase_and_sampling_arguments(disc, kwargs):
    with pytest.raises(ValueError):
        disc.make_image(24.0, component="scat", **kwargs)


# ---------------------------------------------------------------------------
# Kernel objects as beams
# ---------------------------------------------------------------------------


class FakeKernel:
    """Stand-in for an astropy Kernel2D, which exposes the kernel as ``.array``."""

    def __init__(self, array):
        self.array = array


def gaussian_array(size=31, sigma=3.0, sigma_y=None):
    y, x = np.mgrid[-(size // 2) : size // 2 + 1, -(size // 2) : size // 2 + 1]
    sigma_y = sigma if sigma_y is None else sigma_y
    return np.exp(-0.5 * ((x / sigma) ** 2 + (y / sigma_y) ** 2))


def test_convolve_beam_accepts_kernel_objects_through_their_array():
    image = np.zeros((81, 81))
    image[30, 40] = 2.0
    psf = gaussian_array()
    assert art.convolve_beam(image, FakeKernel(psf)) == rel(
        art.convolve_beam(image, psf), 1e-12
    )


def test_elliptical_kernel_object_gives_an_elliptical_image_and_beam_area(disc):
    psf = gaussian_array(size=41, sigma=1.5, sigma_y=4.0)
    kernel = FakeKernel(psf)
    kwargs = dict(component="emit", inc=0.0, npix=100)
    plain = disc.make_image(70.0, **kwargs)
    blurred = disc.make_image(70.0, beam=kernel, **kwargs)
    assert blurred.data.sum() == rel(plain.data.sum(), 1e-3)  # a little leaves the edge
    per_beam = disc.make_image(70.0, beam=kernel, unit="mJy/beam", **kwargs)
    assert per_beam.data == rel(blurred.data * (np.sum(psf) / np.max(psf)), 1e-9)
    assert "BMAJ" not in blurred.header()

    probe = np.zeros((101, 101))
    probe[50, 50] = 1.0
    out = art.convolve_beam(probe, kernel)
    assert out.sum() == rel(1.0, 1e-9)
    assert np.sum(out[:, 50] > 0.5 * out.max()) > np.sum(out[50, :] > 0.5 * out.max())


def test_convolve_beam_matches_astropy_for_astropy_kernels():
    conv = pytest.importorskip("astropy.convolution")
    rng = np.random.default_rng(3)
    image = np.zeros((101, 101))
    image[rng.integers(30, 70, 6), rng.integers(30, 70, 6)] = rng.uniform(1, 3, 6)
    for kernel in (
        conv.Gaussian2DKernel(x_stddev=3.0),
        conv.Gaussian2DKernel(x_stddev=4.0, y_stddev=1.5, theta=0.6),
    ):
        expected = conv.convolve_fft(image, kernel, boundary="fill", fill_value=0.0)
        assert art.convolve_beam(image, kernel) == pytest.approx(
            expected, abs=1e-6 * image.max()
        )
    assert art.convolve_beam(image, 3.0 / art.FWHM_TO_SIGMA) == pytest.approx(
        art.convolve_beam(image, conv.Gaussian2DKernel(x_stddev=3.0)),
        abs=2e-3 * image.max(),
    )


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------


def correlation(noisemap, lag, axis):
    """Correlation coefficient of a map with itself shifted by ``lag`` pixels."""
    shifted = np.roll(noisemap, -lag, axis=axis)
    keep = [slice(None), slice(None)]
    keep[axis] = slice(0, -lag)
    a, b = noisemap[tuple(keep)].ravel(), shifted[tuple(keep)].ravel()
    return np.corrcoef(a, b)[0, 1]


def test_make_noise_without_a_beam_is_white_with_the_requested_rms():
    noisemap = art.make_noise((300, 300), None, 0.5, rng=1)
    assert noisemap.shape == (300, 300)
    assert np.std(noisemap) == rel(0.5, 1e-12)
    assert abs(np.mean(noisemap)) < 5 * 0.5 / 300
    for axis in (0, 1):
        assert abs(correlation(noisemap, 1, axis)) < 0.02


@pytest.mark.parametrize("fwhm", [4.0, 8.0])
def test_make_noise_is_correlated_over_the_gaussian_beam(fwhm):
    # White noise smoothed by a Gaussian of standard deviation s has a Gaussian
    # autocorrelation of standard deviation s sqrt(2): exp(-d^2 / 4 s^2) at lag d.
    noisemap = art.make_noise((600, 600), fwhm, 2.0, rng=2)
    assert np.std(noisemap) == rel(2.0, 1e-12)
    sigma = fwhm * art.FWHM_TO_SIGMA
    for lag in (1, int(fwhm / 2), int(fwhm)):
        expected = np.exp(-(lag**2) / (4.0 * sigma**2))
        for axis in (0, 1):
            assert correlation(noisemap, lag, axis) == pytest.approx(expected, abs=0.04)


def test_make_noise_is_as_strong_at_the_edges_as_in_the_centre():
    # Smoothing unpadded white noise would leave the outermost pixels about 20%
    # quieter here, as the beam reaches past the edge.
    maps = [art.make_noise((400, 400), 8.0, 1.0, rng=seed) for seed in range(5)]
    edges = np.concatenate(
        [np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]) for m in maps]
    )
    centre = np.concatenate([m[100:300, 100:300].ravel() for m in maps])
    assert np.std(edges) == pytest.approx(np.std(centre), rel=0.08)


def test_make_noise_psf_array_and_kernel_match_the_equivalent_gaussian():
    sigma = 3.0
    psf = gaussian_array(size=31, sigma=sigma)
    gauss = art.make_noise((500, 500), sigma / art.FWHM_TO_SIGMA, 1.0, rng=4)
    for beam in (psf, FakeKernel(psf)):
        noisemap = art.make_noise((500, 500), beam, 1.0, rng=4)
        assert np.std(noisemap) == rel(1.0, 1e-12)
        for lag in (2, 4):
            assert correlation(noisemap, lag, 1) == pytest.approx(
                correlation(gauss, lag, 1), abs=0.03
            )


def test_make_noise_is_reproducible_with_a_seed():
    first = art.make_noise((50, 60), 3.0, 1.0, rng=7)
    assert first.shape == (50, 60)
    assert np.array_equal(first, art.make_noise((50, 60), 3.0, 1.0, rng=7))
    assert not np.array_equal(first, art.make_noise((50, 60), 3.0, 1.0, rng=8))
    generator = np.random.default_rng(7)
    assert np.array_equal(first, art.make_noise((50, 60), 3.0, 1.0, rng=generator))


@pytest.mark.parametrize("noise", [0.0, -1.0])
def test_make_noise_rejects_a_non_positive_rms(noise):
    with pytest.raises(ValueError, match="noise"):
        art.make_noise((10, 10), 2.0, noise)


def test_image_without_noise_has_no_noisy_map(disc):
    image = disc.make_image(70.0, npix=40, beam=1.0)
    assert image.noisydata is None and image.noise is None
    assert "NOISE" not in image.header()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(beam=1.0),
        dict(beam=1.0, unit="mJy/beam"),
        dict(beam=1.0, unit="mJy/arcsec2"),
        dict(beam=FakeKernel(gaussian_array(size=21, sigma=2.0))),
    ],
)
def test_noisy_image_is_the_noiseless_image_plus_noise_of_the_requested_rms(
    disc, kwargs
):
    clean = disc.make_image(70.0, npix=80, inc=40.0, **kwargs)
    image = disc.make_image(70.0, npix=80, inc=40.0, noise=0.01, seed=5, **kwargs)
    assert np.array_equal(image.data, clean.data)
    assert image.noise == 0.01 and image.unit == clean.unit
    assert np.std(image.noisydata - image.data) == rel(0.01, 1e-9)


def test_noisy_image_noise_follows_the_beam_in_pixels(disc):
    # A 1" beam on 0.1" pixels is 10 pixels across, as in make_noise.
    image = disc.make_image(70.0, npix=100, pixscale=0.1, beam=1.0, noise=1.0, seed=6)
    assert np.allclose(
        image.noisydata - image.data, art.make_noise((100, 100), 10.0, 1.0, rng=6)
    )


def test_noisy_image_is_reproducible_with_a_seed(disc):
    first = disc.make_image(70.0, npix=40, beam=1.0, noise=0.1, seed=11)
    again = disc.make_image(70.0, npix=40, beam=1.0, noise=0.1, seed=11)
    other = disc.make_image(70.0, npix=40, beam=1.0, noise=0.1, seed=12)
    assert np.array_equal(first.noisydata, again.noisydata)
    assert not np.array_equal(first.noisydata, other.noisydata)


def test_peak_signal_to_noise_of_a_noisy_image(disc):
    clean = disc.make_image(1300.0, inc=60.0, beam=1.0, unit="mJy/beam", npix=100)
    for snr in (2.0, 3.0, 5.0, 10.0):
        noise = clean.data.max() / snr
        image = disc.make_image(
            1300.0, inc=60.0, beam=1.0, unit="mJy/beam", npix=100, noise=noise, seed=1
        )
        assert image.data.max() / np.std(image.noisydata - image.data) == rel(snr, 1e-9)


@pytest.mark.parametrize("noise", [0.0, -0.5])
def test_make_image_rejects_a_non_positive_noise(disc, noise):
    with pytest.raises(ValueError, match="noise"):
        disc.make_image(70.0, noise=noise)


def test_noisy_image_header_and_fits_file_carry_the_noise(disc, tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    image = disc.make_image(70.0, npix=32, beam=1.0, noise=0.02, seed=3)
    assert image.header()["NOISE"] == 0.02
    path = tmp_path / "noisy.fits"
    image.writeto(path)
    with fits.open(path) as hdus:
        assert len(hdus) == 2 and hdus[1].name == "NOISY"
        assert hdus[0].data == pytest.approx(image.data.astype(np.float32), rel=1e-6)
        assert hdus[1].data == pytest.approx(
            image.noisydata.astype(np.float32), rel=1e-6
        )
        for hdu in hdus:
            assert hdu.header["NOISE"] == 0.02 and hdu.header["CDELT1"] < 0


# ---------------------------------------------------------------------------
# Interferometric visibilities (beam="visibilities")
# ---------------------------------------------------------------------------

RAD = art.ARCSEC_TO_RAD


def sky_offsets(npix, pixscale):
    """East and north offsets (arcsec) of each pixel, as in ``ModelImage``."""
    offset = (np.arange(npix) - (npix - 1) / 2.0) * pixscale
    north, east = np.meshgrid(offset, -offset, indexing="ij")
    return east, north


def direct_visibilities(image, pixscale, u, v, dra=0.0, ddec=0.0):
    """The visibilities as an explicit sum over pixels, sum I exp(-2 pi i (ul+vm))."""
    east, north = sky_offsets(image.shape[0], pixscale)
    east, north = (east + dra) * RAD, (north + ddec) * RAD
    return np.array(
        [
            np.sum(image * np.exp(-2j * np.pi * (uu * east + vv * north)))
            for uu, vv in zip(u, v, strict=True)
        ]
    )


def random_baselines(n, longest, seed=0):
    """``n`` baselines (wavelengths) uniform in a disc of radius ``longest``."""
    rng = np.random.default_rng(seed)
    radius = longest * np.sqrt(rng.uniform(0.0, 1.0, n))
    angle = rng.uniform(0.0, 2.0 * np.pi, n)
    return radius * np.cos(angle), radius * np.sin(angle)


def gaussian_uvtable(fwhm, field, wavelength=None):
    """
    A dense, regular uv grid whose weights give a Gaussian dirty beam of ``fwhm``.

    The dirty beam is the Fourier transform of the weights, so Gaussian weights of
    standard deviation 1 / (2 pi sigma) in wavelengths, for a beam of standard
    deviation sigma, on a grid much finer than 1 / ``field`` (arcsec) give a
    Gaussian beam over the field. The grid is cut at 4 standard deviations. With
    ``wavelength`` (um), u and v are in metres.
    """
    sigma_uv = 1.0 / (2.0 * np.pi * fwhm * art.FWHM_TO_SIGMA * RAD)
    step = 1.0 / (2.0 * field * RAD)
    grid = np.arange(-4.0 * sigma_uv, 4.0 * sigma_uv + step, step)
    u, v = (axis.ravel() for axis in np.meshgrid(grid, grid))
    keep = np.hypot(u, v) <= 4.0 * sigma_uv
    u, v = u[keep], v[keep]
    wgts = np.exp(-0.5 * (u**2 + v**2) / sigma_uv**2)
    if wavelength is not None:
        u, v = u * wavelength * 1e-6, v * wavelength * 1e-6
    return np.column_stack([u, v, np.zeros_like(u), np.zeros_like(u), wgts])


@pytest.fixture
def thermal(disc):
    """The fixture's 1.3 mm thermal image on a 64 x 64 grid of 0.3" pixels."""
    return disc.make_image(1300.0, component="emit", inc=50.0, pa=30.0, npix=64)


@pytest.mark.parametrize("npix", [32, 33])
@pytest.mark.parametrize("dra,ddec", [(0.0, 0.0), (0.4, -0.25)])
def test_sampled_visibilities_match_the_direct_fourier_sum(npix, dra, ddec):
    rng = np.random.default_rng(3)
    image = rng.uniform(0.0, 1.0, (npix, npix))  # no smoothness to lean on
    pixscale = 0.1
    u, v = random_baselines(200, 0.45 / (pixscale * RAD), seed=npix)
    exact = direct_visibilities(image, pixscale, u, v, dra, ddec)
    vis = art.sample_visibilities(image, pixscale, u, v, dra, ddec)
    assert np.max(np.abs(vis - exact)) < 1e-3 * np.abs(exact).max()


def test_visibilities_of_the_model_image_match_the_direct_fourier_sum(thermal):
    u, v = random_baselines(300, 0.4 / (thermal.pixscale * RAD), seed=4)
    exact = direct_visibilities(thermal.data, thermal.pixscale, u, v)
    vis = art.sample_visibilities(thermal.data, thermal.pixscale, u, v)
    assert np.max(np.abs(vis - exact)) < 2e-4 * np.abs(exact).max()  # sharp edges


def test_zero_spacing_is_the_total_flux_and_visibilities_are_hermitian(thermal):
    zero = art.sample_visibilities(thermal.data, thermal.pixscale, [0.0], [0.0])
    assert zero[0] == pytest.approx(thermal.data.sum(), rel=1e-9)
    u, v = random_baselines(50, 1e5, seed=5)
    forward = art.sample_visibilities(thermal.data, thermal.pixscale, u, v)
    backward = art.sample_visibilities(thermal.data, thermal.pixscale, -u, -v)
    assert np.allclose(backward, np.conj(forward), rtol=0, atol=1e-6 * zero[0].real)


def test_visibilities_of_a_gaussian_follow_its_analytic_transform():
    # A circular Gaussian of standard deviation s (radians) and flux F has
    # V = F exp(-2 pi^2 s^2 (u^2 + v^2)), real for a source at the phase centre.
    npix, pixscale, sigma = 129, 0.05, 0.4  # arcsec
    east, north = sky_offsets(npix, pixscale)
    image = np.exp(-0.5 * (east**2 + north**2) / sigma**2)
    flux = image.sum()
    u, v = random_baselines(200, 2.0 / (2.0 * np.pi * sigma * RAD), seed=6)
    vis = art.sample_visibilities(image, pixscale, u, v)
    analytic = flux * np.exp(-2.0 * np.pi**2 * (sigma * RAD) ** 2 * (u**2 + v**2))
    assert np.max(np.abs(vis - analytic)) < 1e-4 * flux


def test_offset_point_source_has_the_phase_of_its_position():
    npix, pixscale = 33, 0.1
    image = np.zeros((npix, npix))
    image[16 + 3, 16 - 5] = 2.0  # 0.3" north and 0.5" east of the centre
    u, v = random_baselines(100, 4e5, seed=7)
    vis = art.sample_visibilities(image, pixscale, u, v)
    expected = 2.0 * np.exp(-2j * np.pi * (u * 0.5 + v * 0.3) * RAD)
    assert np.allclose(vis, expected, rtol=0, atol=1e-4)


def test_dirty_image_of_a_point_source_peaks_at_its_flux_and_position():
    npix, pixscale = 65, 0.1
    u, v = random_baselines(2000, 3e5, seed=8)
    vis = 3.0 * np.exp(-2j * np.pi * (u * -0.8 + v * 0.5) * RAD)  # 0.8" west
    image = art.dirty_image(u, v, vis, np.ones_like(u), npix, pixscale)
    east, north = sky_offsets(npix, pixscale)
    peak = np.unravel_index(np.argmax(image), image.shape)
    assert image[peak] == rel(3.0, 1e-9)
    assert (east[peak], north[peak]) == (pytest.approx(-0.8), pytest.approx(0.5))
    psf = art.dirty_image(u, v, 1.0, np.ones_like(u), npix, pixscale)
    assert psf[32, 32] == rel(1.0, 1e-12) and psf.max() == psf[32, 32]


@pytest.mark.parametrize("bpa", [0.0, 30.0, 120.0])
def test_fit_beam_recovers_an_elliptical_gaussian_east_of_north(bpa):
    npix, pixscale, bmaj, bmin = 65, 0.05, 0.6, 0.35
    east, north = sky_offsets(npix, pixscale)
    angle = np.radians(bpa)
    along = east * np.sin(angle) + north * np.cos(angle)  # the major axis
    across = east * np.cos(angle) - north * np.sin(angle)
    psf = np.exp(
        -0.5 * (along / (bmaj * art.FWHM_TO_SIGMA)) ** 2
        - 0.5 * (across / (bmin * art.FWHM_TO_SIGMA)) ** 2
    )
    fitted = art.fit_beam(psf, pixscale)
    assert fitted == (pytest.approx(bmaj), pytest.approx(bmin), pytest.approx(bpa))


def test_gaussian_uv_weights_give_a_gaussian_dirty_beam_of_the_planned_size():
    u, v, _, _, wgts = gaussian_uvtable(1.0, field=9.6).T
    psf = art.dirty_image(u, v, 1.0, wgts, 64, 0.15)
    bmaj, bmin, _ = art.fit_beam(psf, 0.15)
    assert bmaj == pytest.approx(1.0, rel=1e-3) and bmin == pytest.approx(1.0, 1e-3)


def test_dirty_image_with_a_gaussian_beam_matches_the_convolved_image(disc):
    # The whole chain, end to end: orientation, units and normalisation. A Gaussian
    # dirty beam of 1" gives the same image as convolution with a 1" beam.
    kwargs = dict(component="emit", inc=50.0, pa=30.0, npix=64, pixscale=0.3)
    convolved = disc.make_image(1300.0, beam=1.0, unit="mJy/beam", **kwargs)
    uvtable = gaussian_uvtable(1.0, field=64 * 0.3, wavelength=1300.0)
    dirty = disc.make_image(1300.0, beam="visibilities", uvtable=uvtable, **kwargs)
    assert dirty.unit == "mJy/beam" and dirty.beam == "visibilities"
    assert np.max(np.abs(dirty.data - convolved.data)) < 0.01 * convolved.data.max()
    assert dirty.cleanbeam[0] == pytest.approx(1.0, rel=1e-3)


def test_make_image_holds_the_model_visibilities_in_jy(disc, thermal):
    uvtable = gaussian_uvtable(1.0, field=19.2)
    image = disc.make_image(
        1300.0,
        component="emit",
        inc=50.0,
        pa=30.0,
        npix=64,
        beam="visibilities",
        uvtable=uvtable,
        uvunit="lambda",
    )
    u, v, wgts = image.uv
    assert np.array_equal(u, uvtable[:, 0]) and np.array_equal(wgts, uvtable[:, 4])
    expected = art.sample_visibilities(thermal.data, thermal.pixscale, u, v) * 1e-3
    assert np.allclose(image.visibilities, expected, rtol=0, atol=1e-12)
    assert image.psf.max() <= 1.0 and image.residuals is None
    assert image.noisydata is None and image.noisyvisibilities is None


def test_uv_in_metres_are_divided_by_the_wavelength():
    table = np.array([[1.3, -2.6, 0.0, 0.0, 1.0], [13.0, 0.0, 1.0, 0.0, 2.0]])
    u, v, re, im, wgts = art.read_uvtable(table, wavelength=1300.0)
    assert u == pytest.approx([1e3, 1e4]) and v == pytest.approx([-2e3, 0.0])
    u_k, *_ = art.read_uvtable(table, uvunit="klambda")
    assert u_k == pytest.approx([1.3e3, 13e3])
    u_l, *_ = art.read_uvtable(table.T, uvunit="lambda")  # five rows also work
    assert u_l == pytest.approx([1.3, 13.0])


def test_read_uvtable_reads_a_file_and_drops_flagged_visibilities(tmp_path):
    path = tmp_path / "vis.txt"
    np.savetxt(
        path,
        [[1.0, 2.0, 0.1, 0.2, 4.0], [3.0, 4.0, 0.3, 0.4, 0.0]],
        header="u v Re Im wgts",
    )
    u, v, re, im, wgts = art.read_uvtable(path, uvunit="lambda")
    assert (u, v, re, im, wgts) == ([1.0], [2.0], [0.1], [0.2], [4.0])


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (dict(uvtable=np.ones((4, 4))), "five columns"),
        (dict(uvtable=np.zeros((3, 5))), "positive weight"),
        (dict(uvtable=np.ones((3, 5)), uvunit="km"), "uvunit"),
        (dict(uvtable=np.ones((3, 5))), "wavelength"),
    ],
)
def test_read_uvtable_rejects_bad_tables(kwargs, message):
    with pytest.raises(ValueError, match=message):
        art.read_uvtable(**kwargs)


def test_briggs_weighting_moves_from_natural_towards_uniform():
    u, v = random_baselines(3000, 2e5, seed=9)
    u, v = u * np.abs(u) / 2e5, v * np.abs(v) / 2e5  # denser at short baselines
    wgts = np.ones_like(u)
    natural = art.imaging_weights(u, v, wgts, 64, 0.1)
    assert np.array_equal(natural, wgts)

    def size(weights):  # geometric mean FWHM of the fitted beam
        bmaj, bmin, _ = art.fit_beam(art.dirty_image(u, v, 1.0, weights, 64, 0.1), 0.1)
        return np.sqrt(bmaj * bmin)

    sizes = [
        size(art.imaging_weights(u, v, wgts, 64, 0.1, "briggs", robust))
        for robust in (2.0, 1.0, 0.0, -1.0, -2.0)
    ]
    assert sizes[0] == pytest.approx(size(wgts), rel=0.01)  # near natural
    assert np.all(np.diff(sizes) < 0.0)


@pytest.mark.parametrize(
    "kwargs", [dict(weighting="uniform"), dict(weighting="briggs", robust=3.0)]
)
def test_imaging_weights_rejects_bad_weighting(kwargs):
    with pytest.raises(ValueError):
        art.imaging_weights([1.0], [1.0], [1.0], 8, 0.1, **kwargs)


def test_noisy_visibilities_give_a_dirty_image_of_the_requested_rms(disc):
    uvtable = gaussian_uvtable(1.0, field=19.2, wavelength=1300.0)
    uvtable[:, 4] *= np.random.default_rng(2).uniform(0.5, 2.0, len(uvtable))
    kwargs = dict(component="emit", npix=64, beam="visibilities", uvtable=uvtable)
    image = disc.make_image(1300.0, noise=0.05, seed=3, **kwargs)
    again = disc.make_image(1300.0, noise=0.05, seed=3, **kwargs)
    assert np.array_equal(image.noisydata, again.noisydata)
    assert np.array_equal(image.data, disc.make_image(1300.0, **kwargs).data)
    # The expected rms is exact; one 64 x 64 map with a 1" beam on 0.3" pixels
    # holds a few hundred independent beams, so it scatters by several per cent.
    assert np.std(image.noisydata - image.data) == pytest.approx(0.05, rel=0.15)
    # The weights written out are those of the added noise, 1 / sigma^2
    sigma = 1.0 / np.sqrt(image.uv[2])
    noise = image.noisyvisibilities - image.visibilities
    assert np.std(noise.real / sigma) == pytest.approx(1.0, rel=0.05)
    assert np.std(noise.imag / sigma) == pytest.approx(1.0, rel=0.05)


def test_expected_rms_of_the_dirty_image_follows_from_the_weights(disc):
    # Averaged over many noise maps, the variance of a pixel is the requested one,
    # also with Briggs weighting and uneven weights.
    u, v = random_baselines(400, 1e5, seed=10)
    wgts = np.random.default_rng(11).uniform(0.2, 5.0, len(u))
    uvtable = np.column_stack([u, v, 0 * u, 0 * u, wgts])
    kwargs = dict(
        component="emit",
        npix=16,
        pixscale=0.5,
        beam="visibilities",
        uvtable=uvtable,
        uvunit="lambda",
        weighting="briggs",
        robust=0.0,
        noise=0.2,
    )
    pixels = np.array(
        [
            (lambda im: (im.noisydata - im.data)[[3, 8, 12], [5, 8, 2]])(
                disc.make_image(1300.0, seed=seed, **kwargs)
            )
            for seed in range(300)
        ]
    )
    assert np.std(pixels, axis=0) == pytest.approx([0.2] * 3, rel=0.1)


def test_residuals_are_the_table_data_minus_the_model(disc, tmp_path):
    uvtable = gaussian_uvtable(1.0, field=19.2, wavelength=1300.0)
    kwargs = dict(component="emit", inc=50.0, npix=64, beam="visibilities")
    observed = disc.make_image(1300.0, uvtable=uvtable, noise=0.05, seed=4, **kwargs)
    path = tmp_path / "observed.txt"
    observed.write_uvtable(path)
    fitted = disc.make_image(1300.0, uvtable=path, **kwargs)
    assert np.allclose(fitted.visibilities, observed.visibilities, atol=1e-12)
    assert np.allclose(
        fitted.residuals,
        observed.noisyvisibilities - observed.visibilities,
        rtol=0,
        atol=1e-9,
    )
    assert np.allclose(fitted.uv[2], observed.uv[2], rtol=1e-6)


def test_primary_beam_attenuates_the_sky_and_pbcor_undoes_it(disc, thermal):
    uvtable = gaussian_uvtable(1.0, field=19.2, wavelength=1300.0)
    kwargs = dict(component="emit", inc=50.0, pa=30.0, npix=64, beam="visibilities")
    attenuated = disc.make_image(1300.0, uvtable=uvtable, dish=12.0, **kwargs)
    corrected = disc.make_image(
        1300.0, uvtable=uvtable, dish=12.0, pbcor=True, **kwargs
    )
    response = art.primary_beam(64, thermal.pixscale, 1300.0, 12.0)
    u, v, _ = attenuated.uv
    expected = art.sample_visibilities(thermal.data * response, thermal.pixscale, u, v)
    assert np.allclose(attenuated.visibilities, expected * 1e-3, rtol=0, atol=1e-12)
    assert np.allclose(corrected.data, attenuated.data / response)


def test_primary_beam_has_a_fwhm_of_1_13_wavelengths_per_dish():
    fwhm = 1.13 * 1300e-6 / 12.0 / RAD  # 25.3" for a 12 m dish at 1.3 mm
    centre = art.primary_beam(65, 0.5, 1300.0, 12.0)
    assert centre[32, 32] == 1.0 and centre.max() == 1.0
    # Pointing half the FWHM to the west puts the image centre at half power
    half = art.primary_beam(65, 0.5, 1300.0, 12.0, dra=fwhm / 2)
    assert half[32, 32] == rel(0.5, 1e-9)
    assert np.unravel_index(np.argmax(half), half.shape)[1] > 32  # west is right


@pytest.mark.filterwarnings("ignore:No clean beam")
def test_nyquist_warning_for_pixels_coarser_than_the_longest_baseline(disc):
    uvtable = np.array([[1e6, 0.0, 0.0, 0.0, 1.0], [0.0, 1e5, 0.0, 0.0, 1.0]])
    with pytest.warns(UserWarning, match="Nyquist"):
        disc.make_image(
            1300.0,
            npix=16,
            pixscale=0.5,
            beam="visibilities",
            uvtable=uvtable,
            uvunit="lambda",
        )


def test_header_of_a_dirty_image_carries_the_clean_beam(disc):
    uvtable = gaussian_uvtable(1.0, field=19.2, wavelength=1300.0)
    image = disc.make_image(1300.0, npix=64, beam="visibilities", uvtable=uvtable)
    header = image.header()
    assert header["BUNIT"] == "mJy/beam"
    assert header["BMAJ"] == rel(image.cleanbeam[0] / 3600)
    assert header["BMIN"] == rel(image.cleanbeam[1] / 3600)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (dict(beam="visibilities"), "needs a uvtable"),
        (dict(beam="alma", uvtable=np.ones((2, 5))), "visibilities"),
        (dict(beam=1.0, uvtable=np.ones((2, 5))), "only used with"),
        (dict(uvtable=np.ones((2, 5))), "only used with"),
        (
            dict(beam="visibilities", uvtable=np.ones((2, 5)), unit="mJy/pixel"),
            "mJy/beam",
        ),
        (dict(beam="visibilities", uvtable=np.ones((2, 5)), pbcor=True), "dish"),
        (dict(beam=1.0, dish=12.0), "dish"),
        (dict(beam="visibilities", uvtable=np.ones((2, 5)), dish=-1.0), "dish"),
    ],
)
def test_make_image_rejects_bad_visibility_arguments(disc, kwargs, message):
    with pytest.raises(ValueError, match=message):
        disc.make_image(1300.0, npix=16, **kwargs)


def test_write_uvtable_needs_visibilities(disc, tmp_path):
    with pytest.raises(ValueError, match="visibilities"):
        disc.make_image(70.0, npix=16).write_uvtable(tmp_path / "none.txt")
