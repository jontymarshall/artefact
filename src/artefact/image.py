import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter, label, map_coordinates
from scipy.signal import fftconvolve

# Defaults for model images
ASPECT_RATIO = 0.03  # scale height over radius, H / r
HG_G1 = 0.7  # forward-scattering asymmetry parameter of the first component
HG_G2 = -0.2  # backward-scattering asymmetry parameter of the second component
HG_WEIGHT = 0.7  # weight of the first component (the second has 1 - weight)
# Limits that keep the line-of-sight integral well conditioned: the depth z is
# divided by sin(i), and a razor-thin disc has a vertical width of aspect * r.
MIN_INC = 1e-4  # radians; face-on images are exact to about 5e-9
MIN_ASPECT = 1e-3

FWHM_TO_SIGMA = 1.0 / np.sqrt(8.0 * np.log(2.0))  # sigma = FWHM * FWHM_TO_SIGMA
ARCSEC_PER_DEG = 3600.0
ARCSEC_TO_RAD = np.pi / (180.0 * ARCSEC_PER_DEG)

# Defaults for synthetic interferometric observations
UV_UNITS = {"m": None, "lambda": 1.0, "klambda": 1e3}  # None: divide by wavelength
WEIGHTINGS = ("natural", "briggs")
ROBUST = 0.5  # Briggs robust parameter, from -2 (near uniform) to 2 (near natural)
PB_FACTOR = 1.13  # primary beam FWHM in units of wavelength / dish diameter
UV_PAD = 4  # zero-padding factor of the image before its Fourier transform


def convolve_beam(image, beam):
    """
    Convolve a flux image (flux per pixel) with a beam, conserving total flux.

    Parameters
    ----------
    image : 2D float array
        Image in flux per pixel.
    beam : float, 2D float array or kernel object
        A float is the FWHM of a circular Gaussian beam in pixels. An array is a
        point-spread function sampled on the same pixels. An object with a 2D
        ``array`` attribute, such as an astropy ``Kernel2D``, is used through that
        array, so ``Gaussian2DKernel(x_stddev, y_stddev, theta)`` gives an
        elliptical beam at any position angle. A PSF must have odd dimensions so
        that its peak is on the central pixel, and is normalised to unit sum.

    Returns
    -------
    convolved : 2D float array
        Image in flux per pixel, with the same shape as ``image``.

    """

    if hasattr(beam, "array"):
        beam = beam.array

    if np.ndim(beam) == 0:
        if beam <= 0:
            raise ValueError(f"Beam FWHM must be positive, got {beam!r}.")
        return gaussian_filter(
            image, sigma=beam * FWHM_TO_SIGMA, mode="constant", cval=0.0
        )

    psf = np.asarray(beam, dtype=float)
    if psf.ndim != 2 or np.sum(psf) <= 0:
        raise ValueError("A PSF must be a 2D array with a positive sum.")
    if psf.shape[0] % 2 == 0 or psf.shape[1] % 2 == 0:
        raise ValueError(f"A PSF must have odd dimensions, got {psf.shape}.")
    return fftconvolve(image, psf / np.sum(psf), mode="same")


def make_noise(shape, beam, noise, rng=None):
    """
    Random noise map with a given rms, correlated over a beam.

    Gaussian white noise is convolved with the beam (see ``convolve_beam``) and
    scaled so that the standard deviation of the map is exactly ``noise``. The white
    noise is drawn on a grid padded by the beam's half-width and then cropped, so the
    noise is the same at the edges of the map as at its centre.

    Parameters
    ----------
    shape : tuple of int
        (rows, columns) of the noise map.
    beam : float, 2D float array, kernel object or None
        As in ``convolve_beam``: a circular Gaussian FWHM in pixels, a PSF array or
        an object with a 2D ``array`` attribute. None gives uncorrelated noise.
    noise : float
        Rms of the map, in the unit of the image it is added to.
    rng : int, numpy Generator or None
        Seed or generator of the random numbers; None draws a fresh seed.

    Returns
    -------
    noisemap : 2D float array
        Noise map with the given shape and a standard deviation of ``noise``.

    """
    if not noise > 0.0:
        raise ValueError(f"'noise' must be positive, got {noise!r}.")
    rng = np.random.default_rng(rng)
    nrow, ncol = (int(n) for n in shape)

    if beam is None:
        noisemap = rng.standard_normal((nrow, ncol))
    else:
        kernel = beam.array if hasattr(beam, "array") else beam
        if np.ndim(kernel) == 0:  # gaussian_filter truncates at 4 sigma
            margin = int(np.ceil(4.0 * kernel * FWHM_TO_SIGMA)) + 1
        else:
            margin = max(np.shape(kernel)) // 2 + 1
        white = rng.standard_normal((nrow + 2 * margin, ncol + 2 * margin))
        noisemap = convolve_beam(white, beam)[margin:-margin, margin:-margin]

    return noisemap * (noise / np.std(noisemap))


def read_uvtable(uvtable, wavelength=None, uvunit="m"):
    """
    Read a table of visibilities u, v, Re, Im, wgts.

    Parameters
    ----------
    uvtable : str, path or array
        A text file (whitespace separated, "#" comments) or an array with five
        columns: u, v, the real and imaginary parts of the visibilities in Jy, and
        their weights, 1 / sigma^2 in 1/Jy^2 with sigma the noise of each part.
        An array may also be given as five rows. Visibilities with a weight of zero
        or less (flagged data) are dropped.
    wavelength : float, optional
        Wavelength in um, needed to convert u and v from metres to wavelengths.
    uvunit : {"m", "lambda", "klambda"}
        Unit of u and v in the table: metres, wavelengths or kilo-wavelengths.

    Returns
    -------
    u, v : 1D float arrays
        Baseline coordinates in wavelengths.
    re, im, wgts : 1D float arrays
        Real and imaginary parts of the visibilities (Jy) and their weights.

    """
    if uvunit not in UV_UNITS:
        raise ValueError(f"'uvunit' must be one of {tuple(UV_UNITS)}, got {uvunit!r}.")
    if isinstance(uvtable, (str, Path)):
        table = np.loadtxt(uvtable, comments="#", ndmin=2)
    else:
        table = np.atleast_2d(np.asarray(uvtable, dtype=float))
    if table.shape[1] != 5 and table.shape[0] == 5:
        table = table.T
    if table.ndim != 2 or table.shape[1] != 5:
        raise ValueError(
            f"A uv table needs five columns u, v, Re, Im, wgts, got shape {table.shape}."
        )

    table = table[table[:, 4] > 0.0]
    if len(table) == 0:
        raise ValueError("The uv table has no visibilities with a positive weight.")
    u, v, re, im, wgts = table.T

    scale = UV_UNITS[uvunit]
    if scale is None:
        if wavelength is None or not wavelength > 0.0:
            raise ValueError("u and v in metres need a positive 'wavelength' in um.")
        scale = 1.0 / (wavelength * 1e-6)
    return u * scale, v * scale, re, im, wgts


def sample_visibilities(image, pixscale, u, v, dra=0.0, ddec=0.0, pad=UV_PAD):
    """
    Sample the Fourier transform of an image at the baselines (u, v).

    The visibility of a sky brightness I at offsets (l, m) east and north of the
    phase centre is V(u, v) = sum I(l, m) exp(-2 pi i (u l + v m)), each pixel being
    a point source at its centre. The image is zero-padded by ``pad``, Fourier
    transformed, and the transform interpolated at (u, v) with cubic splines; the
    phase of the offset between the array and the phase centre is applied exactly.
    This is the scheme of galario (Tazzari et al. 2018), in numpy and scipy.

    Parameters
    ----------
    image : 2D float array
        Flux per pixel, with ``image[row, column]`` north up and east to the left
        and the phase centre at the centre of the array (see ``ModelImage``).
    pixscale : float
        Pixel size in arcsec.
    u, v : float arrays
        Baseline coordinates in wavelengths. Baselines longer than 1 / (2 pixscale)
        are beyond the Nyquist limit of the pixels and are aliased.
    dra, ddec : float
        Offset of the image centre from the phase centre, east and north, in
        arcsec.
    pad : int
        Zero-padding factor: the transform is sampled on a grid ``pad`` times finer
        than the uv cell of the image, which sets the accuracy of the interpolation.

    Returns
    -------
    vis : complex array
        Visibilities in the flux unit of ``image``, with the shape of ``u``.

    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"The image must be 2D, got shape {image.shape}.")
    if int(pad) < 1:
        raise ValueError(f"'pad' must be at least 1, got {pad!r}.")
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    pix = pixscale * ARCSEC_TO_RAD
    nrow, ncol = image.shape
    nv, nu = int(pad) * nrow, int(pad) * ncol

    # Columns increasing to the east, and the central pixel (row, col) at index 0
    # so that the transform varies slowly and interpolates well
    crow, ccol = nrow // 2, ncol // 2
    padded = np.zeros((nv, nu))
    padded[:nrow, :ncol] = image[:, ::-1]
    padded = np.roll(padded, (-crow, -ccol), axis=(0, 1))
    transform = np.fft.fftshift(np.fft.fft2(padded))

    # Grid indices of (u, v): the transform is periodic, one period per 1 / pix
    coords = [
        (v * pix * nv + nv // 2).ravel(),
        (u * pix * nu + nu // 2).ravel(),
    ]
    vis = map_coordinates(transform.real, coords, order=3, mode="grid-wrap") + (
        1j * map_coordinates(transform.imag, coords, order=3, mode="grid-wrap")
    )

    # Position of the central pixel relative to the phase centre, in radians
    east0 = (ccol - (ncol - 1) / 2.0) * pix + dra * ARCSEC_TO_RAD
    north0 = (crow - (nrow - 1) / 2.0) * pix + ddec * ARCSEC_TO_RAD
    vis = vis.reshape(u.shape) * np.exp(-2j * np.pi * (u * east0 + v * north0))
    return vis


def imaging_weights(u, v, wgts, npix, pixscale, weighting="natural", robust=ROBUST):
    """
    Weights of the visibilities in a dirty image.

    Natural weighting uses the visibility weights. Briggs weighting divides each by
    1 + f^2 D, where D is the summed weight in its cell of the uv grid (counting
    both (u, v) and (-u, -v)) and f^2 = (5 10^-robust)^2 / (sum D^2 / sum wgts), as
    in CASA: robust = 2 is close to natural and -2 to uniform weighting.

    Parameters
    ----------
    u, v : 1D float arrays
        Baseline coordinates in wavelengths.
    wgts : 1D float array
        Visibility weights.
    npix : int
        Pixels along each side of the image, which with ``pixscale`` sets the uv
        cell, 1 / (npix pixscale).
    pixscale : float
        Pixel size in arcsec.
    weighting : {"natural", "briggs"}
        Weighting scheme.
    robust : float
        Briggs robust parameter, from -2 to 2.

    Returns
    -------
    weights : 1D float array
        Imaging weight of each visibility.

    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"'weighting' must be one of {WEIGHTINGS}, got {weighting!r}.")
    wgts = np.asarray(wgts, dtype=float)
    if weighting == "natural":
        return wgts.copy()
    if not -2.0 <= robust <= 2.0:
        raise ValueError(f"'robust' must be in [-2, 2], got {robust!r}.")

    cell = 1.0 / (npix * pixscale * ARCSEC_TO_RAD)
    iu = np.rint(np.concatenate([u, -u]) / cell).astype(np.int64)
    iv = np.rint(np.concatenate([v, -v]) / cell).astype(np.int64)
    _, cell_of = np.unique(np.stack([iu, iv]), axis=1, return_inverse=True)
    cell_of = cell_of.ravel()
    density = np.bincount(cell_of, weights=np.concatenate([wgts, wgts]))
    density = density[cell_of[: len(wgts)]]  # summed weight in the cell of each
    f2 = (5.0 * 10.0 ** (-robust)) ** 2 / (np.sum(wgts * density) / np.sum(wgts))
    return wgts / (1.0 + f2 * density)


def dirty_image(u, v, vis, weights, npix, pixscale, chunk=20000):
    """
    Dirty image of visibilities by a direct Fourier transform.

    I(l, m) = sum W Re[V exp(2 pi i (u l + v m))] / sum W, on the pixel grid of
    ``ModelImage`` (north up, east to the left, phase centre at the centre). The
    real part accounts for the conjugate visibilities V(-u, -v). The transform is
    exact (no gridding), and separable in l and m, so it costs npix^2 operations
    per visibility done as matrix products. With ``vis`` = 1 it is the dirty beam,
    with a peak of 1; the dirty image of a point source of flux F at the phase
    centre peaks at F, so the image is in flux per dirty beam.

    Parameters
    ----------
    u, v : 1D float arrays
        Baseline coordinates in wavelengths.
    vis : complex array or scalar
        Visibilities.
    weights : 1D float array
        Imaging weights (see ``imaging_weights``).
    npix : int
        Pixels along each side of the (square) image.
    pixscale : float
        Pixel size in arcsec.
    chunk : int
        Number of visibilities transformed at once, to limit memory.

    Returns
    -------
    image : 2D float array
        Dirty image in the flux unit of ``vis`` per dirty beam.

    """
    u, v = np.ravel(u), np.ravel(v)
    weighted = np.broadcast_to(vis, u.shape) * np.ravel(weights)
    offset = (np.arange(npix) - (npix - 1) / 2.0) * pixscale * ARCSEC_TO_RAD
    east, north = -offset, offset  # of each column and row

    image = np.zeros((npix, npix))
    for start in range(0, len(u), chunk):
        part = slice(start, start + chunk)
        along_east = np.exp(2j * np.pi * u[part, None] * east)
        along_north = np.exp(2j * np.pi * v[part, None] * north)
        image += ((along_north * weighted[part, None]).T @ along_east).real
    return image / np.sum(weights)


def fit_beam(psf, pixscale):
    """
    Gaussian fit to the main lobe of a dirty beam, the clean beam.

    The logarithm of a Gaussian with a peak of 1 at the centre is a quadratic form,
    ln P = -(a x^2 + 2 b x y + c y^2) / 2, fitted by linear least squares to the
    pixels of the main lobe above half the peak.

    Parameters
    ----------
    psf : 2D float array
        Dirty beam with a peak of 1 at the centre of the array (see
        ``dirty_image``), north up and east to the left.
    pixscale : float
        Pixel size in arcsec.

    Returns
    -------
    bmaj, bmin : float
        FWHM of the major and minor axes in arcsec.
    bpa : float
        Position angle of the major axis in degrees east of north, in [0, 180).

    """
    npix_y, npix_x = psf.shape
    offset_x = (np.arange(npix_x) - (npix_x - 1) / 2.0) * pixscale
    offset_y = (np.arange(npix_y) - (npix_y - 1) / 2.0) * pixscale
    north, east = np.meshgrid(offset_y, -offset_x, indexing="ij")

    regions, _ = label(psf > 0.5)
    centre = regions[npix_y // 2, npix_x // 2]
    lobe = (regions == centre) & (centre > 0) & (psf < 1.0)
    if np.count_nonzero(lobe) < 3:
        raise ValueError("The main lobe of the beam is not resolved by the pixels.")

    x, y = east[lobe], north[lobe]
    design = np.stack([x**2, 2.0 * x * y, y**2], axis=1)
    (a, b, c), *_ = np.linalg.lstsq(design, -2.0 * np.log(psf[lobe]), rcond=None)
    variance, axes = np.linalg.eigh(np.linalg.inv([[a, b], [b, c]]))
    if np.any(variance <= 0.0):
        raise ValueError("The main lobe of the beam is not a Gaussian peak.")

    bmin, bmaj = np.sqrt(variance) / FWHM_TO_SIGMA
    major_east, major_north = axes[:, 1]
    bpa = np.degrees(np.arctan2(major_east, major_north)) % 180.0
    return float(bmaj), float(bmin), float(bpa)


def primary_beam(npix, pixscale, wavelength, dish, dra=0.0, ddec=0.0):
    """
    Gaussian primary beam of an antenna on the image grid, with a peak of 1.

    Parameters
    ----------
    npix : int
        Pixels along each side of the (square) image.
    pixscale : float
        Pixel size in arcsec.
    wavelength : float
        Wavelength in um.
    dish : float
        Antenna diameter in metres; the FWHM is 1.13 wavelength / dish.
    dra, ddec : float
        Offset of the image centre from the pointing centre, east and north, in
        arcsec.

    Returns
    -------
    beam : 2D float array
        Primary beam response on the pixels of the image (north up, east left).

    """
    if not dish > 0.0:
        raise ValueError(f"'dish' must be positive, got {dish!r}.")
    fwhm = PB_FACTOR * wavelength * 1e-6 / dish / ARCSEC_TO_RAD  # arcsec
    offset = (np.arange(npix) - (npix - 1) / 2.0) * pixscale
    north, east = offset[:, None] + ddec, -offset[None, :] + dra
    return np.exp(-0.5 * (east**2 + north**2) / (fwhm * FWHM_TO_SIGMA) ** 2)


def observe_uvtable(
    image,
    pixscale,
    wavelength,
    uvtable,
    uvunit="m",
    weighting="natural",
    robust=ROBUST,
    dish=None,
    pbcor=False,
    dra=0.0,
    ddec=0.0,
    noise=None,
    rng=None,
):
    """
    Synthetic interferometric observation of a model image.

    The image, attenuated by the primary beam if ``dish`` is given, is sampled at
    the baselines of ``uvtable`` (``sample_visibilities``) and imaged with the
    chosen weighting (``imaging_weights``, ``dirty_image``). With ``noise``, complex
    Gaussian noise with a standard deviation s / sqrt(wgts) in each part is added
    to the visibilities, where s is set so that the expected rms of the dirty image
    is ``noise``: for imaging weights W, that rms is
    s sqrt(sum(W^2 / wgts)) / sum(W).

    Parameters
    ----------
    image : 2D float array
        Square model image in mJy per pixel (see ``ModelImage``).
    pixscale : float
        Pixel size in arcsec.
    wavelength : float
        Wavelength in um.
    uvtable, uvunit
        Visibility table and the unit of its u and v (see ``read_uvtable``).
    weighting, robust
        Weighting of the dirty image (see ``imaging_weights``).
    dish : float, optional
        Antenna diameter in metres, for the primary beam (see ``primary_beam``).
    pbcor : bool
        Divide the dirty images by the primary beam.
    dra, ddec : float
        Offset of the image centre (the star) from the phase centre, east and
        north, in arcsec. The pointing centre is the phase centre.
    noise : float, optional
        Expected rms of the dirty image in mJy/beam.
    rng : int, numpy Generator or None
        Seed or generator of the noise.

    Returns
    -------
    observed : dict
        ``data`` and ``noisydata``, the dirty images of the model and noisy
        visibilities in mJy per dirty beam, on the image grid centred on the phase
        centre; ``visibilities``, ``noisyvisibilities`` and ``residuals`` (the data
        in ``uvtable`` minus the model, if it holds any) in Jy; ``uv``, the
        baselines in wavelengths and the weights of the visibilities (1 / s^2 of
        the added noise, if any); ``psf``, the dirty beam; and ``cleanbeam``, a
        Gaussian fit to it (see ``fit_beam``). Entries that do not apply are None.

    """
    npix = image.shape[0]
    if image.ndim != 2 or image.shape[1] != npix:
        raise ValueError(f"The image must be square, got shape {image.shape}.")
    u, v, re, im, wgts = read_uvtable(uvtable, wavelength, uvunit)

    longest = np.max(np.hypot(u, v))
    if pixscale * ARCSEC_TO_RAD > 0.5 / longest:
        warnings.warn(
            f"Pixels of {pixscale:.3g} arcsec do not Nyquist sample the longest "
            f"baseline, which needs at most "
            f"{0.5 / longest / ARCSEC_TO_RAD:.3g} arcsec; the visibilities are "
            "aliased.",
            stacklevel=3,
        )

    sky = image
    if dish is not None:
        sky = image * primary_beam(npix, pixscale, wavelength, dish, dra, ddec)
    vis = sample_visibilities(sky, pixscale, u, v, dra, ddec) * 1e-3  # Jy

    weights = imaging_weights(u, v, wgts, npix, pixscale, weighting, robust)
    psf = dirty_image(u, v, 1.0, weights, npix, pixscale)
    data = dirty_image(u, v, vis * 1e3, weights, npix, pixscale)  # mJy/beam
    try:
        cleanbeam = fit_beam(psf, pixscale)
    except ValueError as error:
        warnings.warn(f"No clean beam: {error}", stacklevel=3)
        cleanbeam = None

    noisydata = noisyvis = None
    if noise is not None:
        if not noise > 0.0:
            raise ValueError(f"'noise' must be positive, got {noise!r}.")
        rng = np.random.default_rng(rng)
        scale = noise * 1e-3 * np.sum(weights) / np.sqrt(np.sum(weights**2 / wgts))
        sigma = scale / np.sqrt(wgts)  # Jy, in each of Re and Im
        noisyvis = vis + sigma * (
            rng.standard_normal(vis.shape) + 1j * rng.standard_normal(vis.shape)
        )
        noisydata = dirty_image(u, v, noisyvis * 1e3, weights, npix, pixscale)
        wgts = 1.0 / sigma**2

    if pbcor:
        response = primary_beam(npix, pixscale, wavelength, dish)
        data = data / response
        if noisydata is not None:
            noisydata = noisydata / response

    residuals = None
    if np.any(re) or np.any(im):
        residuals = (re + 1j * im) - vis

    return dict(
        data=data,
        noisydata=noisydata,
        visibilities=vis,
        noisyvisibilities=noisyvis,
        residuals=residuals,
        uv=(u, v, wgts),
        psf=psf,
        cleanbeam=cleanbeam,
    )


def henyey_greenstein(cos_theta, g):
    """
    Henyey-Greenstein phase function, normalised to 1 over the sphere.

    Parameters
    ----------
    cos_theta : float or float array
        Cosine of the scattering angle (1 is forward scattering).
    g : float
        Asymmetry parameter, between -1 (backward) and 1 (forward).

    Returns
    -------
    phase : float or float array
        p(theta) in 1/sr, so that the integral of p over 4 pi sr is 1. An isotropic
        scatterer has 1 / (4 pi).

    """
    if not -1.0 < g < 1.0:
        raise ValueError(f"The asymmetry parameter must be in (-1, 1), got {g!r}.")
    return (1.0 - g**2) / (4.0 * np.pi * (1.0 + g**2 - 2.0 * g * cos_theta) ** 1.5)


def two_component_hg(cos_theta, g1=HG_G1, g2=HG_G2, weight=HG_WEIGHT):
    """
    Two-component Henyey-Greenstein phase function, normalised to 1 over the sphere.

    The sum of a forward-peaked component (``g1``) with weight ``weight`` and a
    backward component (``g2``) with weight ``1 - weight``; see
    ``henyey_greenstein``.

    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"The component weight must be in [0, 1], got {weight!r}.")
    return weight * henyey_greenstein(cos_theta, g1) + (1.0 - weight) * (
        henyey_greenstein(cos_theta, g2)
    )


def disc_surface_brightness(
    p, q, edges, flux_emit, flux_scat, inc, aspect, phase=None, nlos=48, chunk=40000
):
    """
    Flux per unit sky area of a vertically thick, optically thin disc.

    The dust of each annulus has a Gaussian vertical profile with standard
    deviation H = aspect * r. A point (x, y, z) of the disc (x along the major axis,
    y across it in the plane, z vertical) projects onto the sky at
    (p, q) = (x, y cos i + z sin i) and lies s = z cos i - y sin i towards the
    observer. The flux at (p, q) is the integral along the line of sight of the
    emissivity, which is the face-on flux per unit disc area of the annulus times
    the vertical profile. The integral is done over y, within the extent where the
    profile is non-negligible (6 sigma) and the disc exists, with the midpoint rule.

    Scattered light is weighted by 4 pi p(theta), where theta is the angle between
    the direction of the starlight at the grain (away from the star) and the
    direction to the observer, cos(theta) = s / sqrt(x^2 + y^2 + z^2). The side of the
    disc with q < 0 is the near side.

    Parameters
    ----------
    p, q : 1D float arrays
        Sky offsets along and across the major axis, in au.
    edges : float array
        Annulus boundaries in au.
    flux_emit, flux_scat : float arrays
        Face-on thermal and scattered flux per unit disc area of each annulus,
        in mJy / au^2.
    inc : float
        Inclination in radians, greater than zero.
    aspect : float
        Scale height over radius, greater than zero.
    phase : callable or None
        Phase function p(cos theta) in 1/sr, or None for isotropic scattering.
    nlos : int
        Number of line-of-sight samples per pixel.
    chunk : int
        Number of pixels processed at once, to limit memory.

    Returns
    -------
    brightness : 1D float array
        Flux per unit sky area in mJy / au^2, with the shape of ``p``.

    """
    cos_i, sin_i = np.cos(inc), np.sin(inc)
    nring = len(flux_emit)
    rin, rout = edges[0], edges[-1]

    # Extent of the integral over y: the chord of the disc at each p, limited to
    # 6 sigma around the point where the line of sight crosses the mid-plane.
    chord = np.sqrt(np.clip(rout**2 - p**2, 0.0, None))
    y_mid = q / cos_i
    r_ref = np.clip(np.hypot(p, y_mid), rin, rout)
    half = 6.0 * aspect * r_ref * sin_i / cos_i
    lower = np.maximum(y_mid - half, -chord)
    upper = np.minimum(y_mid + half, chord)

    brightness = np.zeros_like(p, dtype=float)
    todo = np.flatnonzero((chord > 0.0) & (upper > lower))
    fraction = (np.arange(nlos) + 0.5) / nlos

    for start in range(0, len(todo), chunk):
        sel = todo[start : start + chunk]
        ps, qs = p[sel, None], q[sel, None]
        width = (upper[sel] - lower[sel])[:, None]
        y = lower[sel, None] + width * fraction

        r = np.hypot(ps, y)
        ring = np.searchsorted(edges, r, side="right") - 1
        inside = (ring >= 0) & (ring < nring)
        ring = np.clip(ring, 0, nring - 1)

        z = (qs - y * cos_i) / sin_i
        height = np.maximum(aspect * r, 1e-12)
        vertical = np.exp(-0.5 * (z / height) ** 2) / (np.sqrt(2.0 * np.pi) * height)

        scattered = flux_scat[ring]
        if phase is not None:
            towards_observer = (qs * cos_i - y) / sin_i
            cos_theta = towards_observer / np.maximum(np.hypot(r, z), 1e-12)
            scattered = scattered * 4.0 * np.pi * phase(cos_theta)

        line = np.where(inside, (flux_emit[ring] + scattered) * vertical, 0.0)
        brightness[sel] = line.sum(axis=1) * (width[:, 0] / nlos) / sin_i

    return brightness


@dataclass
class ModelImage:
    """
    A model image of the disc on a regular sky grid.

    ``data[row, column]`` has north increasing with the row and east decreasing with
    the column, so ``imshow(data, origin="lower")`` shows north up and east left.
    The star is at the centre of the array (with ``beam="visibilities"``, the phase
    centre is).

    Attributes
    ----------
    data : 2D float array
        Image in the unit given by ``unit``.
    pixscale : float
        Pixel size in arcsec.
    wavelength : float
        Wavelength in um.
    unit : str
        "mJy/pixel", "mJy/arcsec2" or "mJy/beam".
    component : str
        "emit", "scat" or "total".
    inc, pa : float
        Inclination and position angle of the disc in degrees.
    beam : float, 2D array, kernel object, str or None
        Beam FWHM in arcsec (or the PSF array or kernel) that the image was
        convolved with, or "visibilities" for a dirty image.
    aspect : float or None
        Scale height over radius that the image was made with.
    phase : tuple or None
        (g1, g2, weight) of the phase function applied to the scattered light, or
        None if the scattering was isotropic or there was none.
    noisydata : 2D float array or None
        ``data`` plus a random noise map correlated over the beam (see
        ``make_noise``), or None if no noise was requested.
    noise : float or None
        Rms of the noise in ``noisydata``, in the unit given by ``unit``.
    visibilities : complex array or None
        Model visibilities in Jy at the baselines ``uv`` (``beam="visibilities"``).
    noisyvisibilities : complex array or None
        ``visibilities`` plus their noise, if noise was requested.
    residuals : complex array or None
        The visibilities of the uv table minus ``visibilities``, if the table holds
        data.
    uv : tuple or None
        (u, v, wgts): the baselines in wavelengths and the weights of the
        visibilities in 1/Jy^2 (those of the added noise, if any).
    psf : 2D float array or None
        Dirty beam, with a peak of 1.
    cleanbeam : tuple or None
        (bmaj, bmin, bpa) of a Gaussian fit to the dirty beam, FWHM in arcsec and
        position angle in degrees east of north.

    """

    data: np.ndarray
    pixscale: float
    wavelength: float
    unit: str
    component: str
    inc: float
    pa: float
    beam: object = None
    aspect: float = None
    phase: tuple = None
    noisydata: np.ndarray = None
    noise: float = None
    visibilities: np.ndarray = None
    noisyvisibilities: np.ndarray = None
    residuals: np.ndarray = None
    uv: tuple = None
    psf: np.ndarray = None
    cleanbeam: tuple = None

    def header(self):
        """Return FITS header cards (a dict) with a tangent-plane offset WCS."""
        npix_y, npix_x = self.data.shape
        cards = {
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CUNIT1": "deg",
            "CUNIT2": "deg",
            "CRVAL1": 0.0,
            "CRVAL2": 0.0,
            "CRPIX1": npix_x / 2.0 + 0.5,
            "CRPIX2": npix_y / 2.0 + 0.5,
            "CDELT1": -self.pixscale / ARCSEC_PER_DEG,
            "CDELT2": self.pixscale / ARCSEC_PER_DEG,
            "BUNIT": self.unit,
            "WAVELEN": float(self.wavelength),
            "COMMENT": f"artefact model image, component {self.component}",
            "INC": float(self.inc),
            "PA": float(self.pa),
        }
        if self.aspect is not None:
            cards["ASPECT"] = float(self.aspect)
        if self.phase is not None:
            cards["HGG1"], cards["HGG2"], cards["HGWEIGHT"] = map(float, self.phase)
        if self.noise is not None:
            cards["NOISE"] = float(self.noise)
        if isinstance(self.beam, (int, float, np.floating)):
            cards["BMAJ"] = cards["BMIN"] = self.beam / ARCSEC_PER_DEG
            cards["BPA"] = 0.0
        if self.cleanbeam is not None:
            bmaj, bmin, bpa = self.cleanbeam
            cards["BMAJ"] = bmaj / ARCSEC_PER_DEG
            cards["BMIN"] = bmin / ARCSEC_PER_DEG
            cards["BPA"] = bpa
        return cards

    def writeto(self, filename, overwrite=True):
        """
        Write the image to a FITS file (requires astropy).

        The noiseless ``data`` is the primary HDU; if there is a ``noisydata`` map it
        is written to a second image extension named "NOISY" with the same header.

        """

        hdus = fits.HDUList([fits.PrimaryHDU(np.asarray(self.data, dtype=np.float32))])
        if self.noisydata is not None:
            hdus.append(
                fits.ImageHDU(
                    np.asarray(self.noisydata, dtype=np.float32), name="NOISY"
                )
            )
        for hdu in hdus:
            for key, value in self.header().items():
                hdu.header[key] = value
        hdus.writeto(filename, overwrite=overwrite)

    def write_uvtable(self, filename, noisy=True):
        """
        Write the visibilities to a text uv table with u, v in metres.

        The columns are u, v (m), Re, Im (Jy) and wgts (1/Jy^2), the format read by
        ``read_uvtable`` and ``make_image(..., uvtable=...)``. With ``noisy`` (and
        noise), the noisy visibilities are written, with the weights of their noise.

        """
        if self.visibilities is None:
            raise ValueError("The image has no visibilities (beam='visibilities').")
        vis = self.visibilities
        if noisy and self.noisyvisibilities is not None:
            vis = self.noisyvisibilities
        u, v, wgts = self.uv
        metres = self.wavelength * 1e-6
        np.savetxt(
            filename,
            np.column_stack([u * metres, v * metres, vis.real, vis.imag, wgts]),
            header=(
                f"artefact model visibilities at {self.wavelength:g} um\n"
                "u [m]  v [m]  Re [Jy]  Im [Jy]  wgts [1/Jy^2]"
            ),
        )
