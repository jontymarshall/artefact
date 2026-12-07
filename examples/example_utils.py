"""
Shared helpers for the artefact example scripts and notebooks.

The helpers only wrap the public ``RTModel`` workflow so the examples stay short:

    run_model()        build and run a complete SED model from a parameter dict
    plot_sed()         plot star, dust emission, scattered light and photometry
    belt_sed()         split a multi-belt model into the SED of each belt
    model_at()         interpolate a model SED onto observed wavelengths
    synthetic_uvtable() random baselines whose dirty beam matches a Gaussian beam
    plot_uv()          the uv coverage of an interferometric image
    plot_visibilities() binned visibilities against deprojected baseline length

Paths are resolved relative to this file, so the examples work from any working
directory. The dust and stellar models are the ones bundled with artefact, given by
bare name (see ``artefact.list_data``); the package must be installed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from artefact import ARCSEC_TO_RAD, FWHM_TO_SIGMA, RTModel

EXAMPLE = Path(__file__).resolve().parent
OUTPUT = EXAMPLE / "output"

# Bare names of bundled files: RTModel appends ".lnk" to ``composition`` itself.
ASTROSIL = "astrosil"
G2V_SPECTRUM = "G2V_spectrum.npz"
A0V_SPECTRUM = "A0V_spectrum.npz"


def base_parameters(**overrides):
    """
    A fast, sensible starting model: a solar twin at 10 pc with a single belt.

    The grids (``nwav``, ``ngrain``, ``nring``) are deliberately coarse so each model
    takes seconds; increase them for publication-quality results.
    """
    parameters = dict(
        # star
        stype="spectrum",  # "blackbody", "spectrum" (SVO), "json" (SDB) or "phoenix"
        model=G2V_SPECTRUM,
        lstar=1.0,  # L_sun
        rstar=1.0,  # R_sun
        tstar=5770.0,  # K
        dstar=10.0,  # pc
        # dust
        composition=ASTROSIL,
        density=3.3,  # g cm^-3
        amin=1.0,  # um
        amax=1000.0,  # um
        ngrain=41,
        q=-3.5,  # dN/da ~ a^q; -3.5 is a collisional cascade
        mdust=1e-3,  # Earth masses of dust between amin and amax
        # wavelength grid
        lmin=0.3,  # um
        lmax=3000.0,  # um
        nwav=150,
        # belt
        dtype="onepl",
        nring=31,
        rin=40.0,  # au
        rout=60.0,  # au
        alpha_out=-1.0,
    )
    parameters.update(overrides)
    return parameters


def two_belt_parameters(
    log_mdust=-1.3,
    q=-3.5,
    warm_fraction=0.02,
    rpeak_warm=5.0,
    rpeak_cold=80.0,
    fwhm_warm=2.0,
    fwhm_cold=30.0,
    amin=2.0,
):
    """
    An F-type star at 30 pc with a warm inner belt and a cold outer belt.

    The belts share one grain size distribution; ``warm_fraction`` is the warm belt's
    share of the total dust mass ``10**log_mdust`` (Earth masses), and ``amin`` is the
    minimum grain size in um. Each belt is a Gaussian ring given by its peak radius
    and FWHM in au.
    """
    return base_parameters(
        stype="blackbody",
        tstar=6700.0,
        rstar=1.6,
        lstar=4.0,
        dstar=30.0,
        amin=amin,
        ngrain=31,
        nwav=120,
        q=q,
        mdust=10**log_mdust,
        dtype="multi",
        belts=[
            dict(
                dtype="gauss",
                rpeak=rpeak_warm,
                rfwhm=fwhm_warm,
                nring=10,
                mass=warm_fraction,
            ),
            dict(
                dtype="gauss",
                rpeak=rpeak_cold,
                rfwhm=fwhm_cold,
                nring=20,
                mass=1.0 - warm_fraction,
            ),
        ],
    )


def run_model(
    parameters,
    photometry=None,
    scale_wave=None,
    emission_mode="full",
    tolerance=1e-3,
):
    """
    Run the full RTModel workflow and return the finished model.

    Parameters
    ----------
    parameters : dict
        Model parameters, see ``base_parameters``.
    photometry : tuple of arrays, optional
        ``(wavelength_um, flux_mJy, uncertainty_mJy)``, attached to the model.
    scale_wave : tuple of float, optional
        ``(lmin, lmax)`` in um. If given, the photosphere is scaled to the photometry
        in this range (needs ``photometry``).
    emission_mode : {"full", "bb"}
        "full" solves the grain temperature with the real absorption efficiencies;
        "bb" uses the blackbody approximation, which is much quicker, so it suits
        fitting loops.
    tolerance : float
        Relative tolerance of the temperature solver.

    Returns
    -------
    RTModel
        With ``sed_wave``, ``sed_star``, ``sed_emit``, ``sed_scat`` and ``sed_disc``
        all in mJy.
    """
    model = RTModel()
    model.parameters.update(parameters)

    if photometry is not None:
        model.obs_wave, model.obs_flux, model.obs_uncs = (
            np.asarray(column, dtype=float) for column in photometry
        )

    model.make_star()
    if scale_wave is not None:
        model.scale_star(lmin=scale_wave[0], lmax=scale_wave[1])

    model.make_dust()
    model.read_optical_constants()
    model.make_disc()
    model.calculate_surface_density()
    model.calculate_qabs()
    model.calculate_dust_scatter()
    model.calculate_dust_emission(mode=emission_mode, tolerance=tolerance)
    model.flam_to_fnu()
    return model


def total_sed(model):
    """
    Star + thermal emission + scattered light in mJy on ``model.sed_wave``.
    """
    return model.sed_star + model.sed_emit + model.sed_scat


def model_at(model, wavelengths):
    """Total model flux (mJy) at the given wavelengths, interpolated in log-log."""
    return np.exp(
        np.interp(np.log(wavelengths), np.log(model.sed_wave), np.log(total_sed(model)))
    )


def belt_sed(model):
    """
    Thermal emission (mJy) of each belt of a multi-belt model.

    ``model.belt_scale[b, i]`` is the fraction of all grains that belt ``b`` puts in
    annulus ``i``, and ``model.scale[i]`` is the total fraction in that annulus, so
    belt ``b`` owns ``belt_scale / scale`` of the light of each annulus. Annuli with
    no dust (the gap between belts) are skipped.

    Returns
    -------
    ndarray, shape (nbelt, nwav)
    """
    per_ring = model.sed_ringe.sum(axis=1)  # (nring, nwav), summed over grain size
    share = np.divide(
        model.belt_scale,
        model.scale[None, :],
        out=np.zeros_like(model.belt_scale),
        where=model.scale[None, :] > 0,
    )
    return share @ per_ring


def plot_sed(model, ax=None, belts=False, title=None):
    """
    Log-log SED with the stellar, thermal and scattered components and the
    photometry.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    wave = model.sed_wave
    ax.loglog(wave, model.sed_star, "k-.", lw=1, label="Photosphere")
    ax.loglog(wave, model.sed_emit, "r:", label="Thermal emission")
    ax.loglog(wave, model.sed_scat, "b:", label="Scattered light")
    ax.loglog(wave, total_sed(model), "k-", label="Total")

    if belts and getattr(model, "belt_scale", None) is not None:
        for index, emission in enumerate(belt_sed(model)):
            ax.loglog(wave, emission, "--", lw=1.2, label=f"Belt {index + 1} emission")

    if model.obs_wave is not None:
        ax.errorbar(
            model.obs_wave,
            model.obs_flux,
            yerr=model.obs_uncs,
            fmt="o",
            mfc="white",
            mec="k",
            ecolor="k",
            label="Photometry",
        )

    disc = np.nanmax(model.sed_emit + model.sed_scat)
    star = np.nanmax(model.sed_star)
    ax.set_xlim(wave[0], wave[-1])
    ax.set_ylim(min(disc, star) * 1e-4, max(disc, star) * 10)
    ax.set_xlabel(r"Wavelength ($\mu$m)")
    ax.set_ylabel("Flux density (mJy)")
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    return ax


def show_image(image, ax=None, log=False, cmap="inferno", title=None, noisy=False):
    """
    Display a ``ModelImage`` with north up and east left, axes in arcsec.

    With ``noisy=True`` the noisy map ``image.noisydata`` is shown instead of the
    noiseless ``image.data`` (needs ``make_image(..., noise=...)``).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    data = image.noisydata if noisy else image.data
    half = 0.5 * data.shape[0] * image.pixscale
    if log:
        positive = data[data > 0]
        vmin = positive.max() * 1e-3 if positive.size else None
        data = np.where(data > vmin, data, vmin) if vmin else data
        norm = plt.matplotlib.colors.LogNorm(vmin=vmin)
    else:
        norm = None

    shown = ax.imshow(
        data,
        origin="lower",
        extent=[half, -half, -half, half],  # east is to the left
        cmap=cmap,
        norm=norm,
    )
    ax.set_xlabel(r"$\Delta$RA (arcsec)")
    ax.set_ylabel(r"$\Delta$Dec (arcsec)")
    ax.set_title(title or f"{image.wavelength:g} $\\mu$m ({image.component})")
    plt.colorbar(shown, ax=ax, label=image.unit, fraction=0.046, pad=0.04)
    return ax


def save_figure(fig, name, outdir=OUTPUT):
    """
    Save ``fig`` as ``outdir/name`` (creating the directory) and return the path.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path


def synthetic_uvtable(beam, wavelength, nvis=20000, seed=0):
    """
    A synthetic uv table whose natural-weighted dirty beam has a FWHM of ``beam``.

    The dirty beam is the Fourier transform of the distribution of baselines, so
    baselines drawn from a circular Gaussian with a standard deviation of
    1 / (2 pi sigma) wavelengths give a main lobe that is a Gaussian of standard
    deviation sigma = beam FWHM_TO_SIGMA. The random sampling and the missing short
    spacings add sidelobes, as for a real array. This is a stand-in for the uv table
    of a real observation, not a model of any array configuration.

    Parameters
    ----------
    beam : float
        FWHM of the beam in arcsec.
    wavelength : float
        Wavelength in um, to give u and v in metres.
    nvis : int
        Number of visibilities.
    seed : int
        Seed of the random baselines.

    Returns
    -------
    uvtable : ndarray, shape (nvis, 5)
        Columns u, v (m), Re, Im (zero) and wgts (one).
    """
    rng = np.random.default_rng(seed)
    sigma_uv = 1.0 / (2.0 * np.pi * beam * FWHM_TO_SIGMA * ARCSEC_TO_RAD)
    u, v = rng.normal(0.0, sigma_uv * wavelength * 1e-6, (2, nvis))
    return np.column_stack([u, v, np.zeros(nvis), np.zeros(nvis), np.ones(nvis)])


def plot_uv(image, ax=None, title="uv coverage"):
    """
    Baselines of an interferometric ``ModelImage`` in kilo-wavelengths, with the
    conjugate points (-u, -v).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    u, v, _ = image.uv
    for sign in (1.0, -1.0):
        ax.plot(sign * u / 1e3, sign * v / 1e3, ",", color="k", alpha=0.3)
    ax.set_aspect("equal")
    ax.invert_xaxis()  # u increases to the east, which is to the left
    ax.set_xlabel(r"u (k$\lambda$)")
    ax.set_ylabel(r"v (k$\lambda$)")
    ax.set_title(title)
    return ax


def plot_visibilities(image, inc=0.0, pa=0.0, ax=None, nbins=30, title=None):
    """
    Real part of the visibilities of a ``ModelImage``, averaged in bins of
    deprojected baseline length, for the model and (if any) the noisy data.

    The baselines are rotated to the major axis at position angle ``pa`` and the
    component across it is shrunk by cos(inc), so that a circular ring seen at
    inclination ``inc`` has visibilities that depend only on this length.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    u, v, wgts = image.uv
    pa_rad, cos_i = np.radians(pa), np.cos(np.radians(inc))
    along = u * np.sin(pa_rad) + v * np.cos(pa_rad)
    across = (u * np.cos(pa_rad) - v * np.sin(pa_rad)) * cos_i
    length = np.hypot(along, across) / 1e3  # k lambda

    edges = np.linspace(0.0, length.max(), nbins + 1)
    centre = 0.5 * (edges[1:] + edges[:-1])
    which = np.clip(np.digitize(length, edges) - 1, 0, nbins - 1)
    count = np.bincount(which, minlength=nbins)
    used = count > 0

    def binned(values, weights):
        total = np.bincount(which, weights=weights * values, minlength=nbins)
        norm = np.bincount(which, weights=weights, minlength=nbins)
        return total[used] / norm[used], 1.0 / np.sqrt(norm[used])

    if image.noisyvisibilities is not None:
        mean, error = binned(image.noisyvisibilities.real * 1e3, wgts * 1e-6)
        ax.errorbar(centre[used], mean, yerr=error, fmt="o", ms=3, color="k",
                    label="Noisy visibilities")  # fmt: skip
    model, _ = binned(image.visibilities.real * 1e3, np.ones_like(wgts))
    ax.plot(centre[used], model, "r-", label="Model")
    ax.axhline(0.0, color="grey", lw=0.5)
    ax.set_xlabel(r"Deprojected baseline (k$\lambda$)")
    ax.set_ylabel("Re(V) (mJy)")
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    return ax
