"""Example 3: resolved model images of a debris belt.

Uses the HD 104860-like belt (60-170 au at 48 pc) to make thermal images at 70 um and
1.3 mm, a scattered-light image at 1.6 um, the effect of inclination and beam size,
writes a FITS file, adds noise to the 1.3 mm image at a range of signal to noise,
compares a Gaussian beam with a synthetic interferometric observation of the same
resolution, and models the visibilities of a noisy observation.

Needs the data: run `artefact-fetch-data` once first (see the README).

Run from anywhere:  python examples/03_resolved_images.py [--no-show]
"""

import argparse
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from example_utils import (
    OUTPUT,
    base_parameters,
    plot_uv,
    plot_visibilities,
    run_model,
    save_figure,
    show_image,
    synthetic_uvtable,
)

import artefact as art


def main(show=True):
    parameters = base_parameters(
        lstar=1.318,
        rstar=0.94,
        tstar=5950.0,
        dstar=48.0,
        amin=4.3,
        mdust=7.2e-3,
        dtype="onepl",
        rin=60.0,
        rout=170.0,
        alpha_out=0.0,
        nring=41,
    )
    model = run_model(parameters)

    # 1. Thermal emission and scattered light at different wavelengths
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    show_image(
        model.make_image(70.0, component="emit", inc=60.0, pa=30.0, beam=5.0),
        ax=axes[0],
        title='70 um thermal, 5" beam',
    )
    show_image(
        model.make_image(1300.0, component="emit", inc=60.0, pa=30.0, beam=1.0),
        ax=axes[1],
        title='1.3 mm thermal, 1" beam',
    )
    show_image(
        model.make_image(1.6, component="scat", inc=60.0, pa=30.0, g1=0.7, g2=-0.2),
        ax=axes[2],
        log=True,
        title="1.6 um scattered light",
    )
    save_figure(fig, "03_images_wavelengths.png")

    # 2. Inclination and position angle (thin disc, no beam)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for ax, inc in zip(axes, (0.0, 45.0, 80.0), strict=False):
        show_image(
            model.make_image(70.0, component="emit", inc=inc, pa=30.0),
            ax=ax,
            title=f"inc = {inc:g} deg",
        )
    save_figure(fig, "03_images_inclination.png")

    # 3. Write a FITS file with a sky WCS in the header
    OUTPUT.mkdir(parents=True, exist_ok=True)
    image = model.make_image(850.0, inc=60.0, pa=30.0, beam=2.0, unit="mJy/beam")
    image.writeto(OUTPUT / "03_hd104860_850um.fits")
    print(f"Wrote {OUTPUT / '03_hd104860_850um.fits'}")

    # 4. Noisy images: the noise is correlated over the beam, and its rms is set as a
    #    fraction of the peak, so the peak signal to noise per beam is 2, 3, 5 and 10
    clean = model.make_image(
        1300.0, component="emit", inc=60.0, pa=30.0, beam=1.0, unit="mJy/beam"
    )
    peak = clean.data.max()
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), layout="constrained")
    for ax, snr in zip(axes, (2.0, 3.0, 5.0, 10.0), strict=False):
        image = model.make_image(
            1300.0,
            component="emit",
            inc=60.0,
            pa=30.0,
            beam=1.0,
            unit="mJy/beam",
            noise=peak / snr,
            seed=1,
        )
        show_image(
            image,
            ax=ax,
            noisy=True,
            title=f"1.3 mm, peak S/N = {snr:g} ({image.noise:.3g} mJy/beam rms)",
        )
    save_figure(fig, "03_images_noise.png")

    # 5. The same disc unconvolved, convolved with a 1" Gaussian beam, and observed
    #    with an interferometer whose dirty beam has a 1" main lobe. The uv table is
    #    synthetic: random baselines from a Gaussian (see ``synthetic_uvtable``).
    #    The dirty image is fainter than the convolved one on extended emission:
    #    with no baseline at zero spacing, the dirty beam has a negative plateau.
    geometry = dict(component="emit", inc=60.0, pa=30.0)
    uvtable = synthetic_uvtable(1.0, 1300.0, nvis=20000, seed=2)
    dirty = model.make_image(1300.0, beam="visibilities", uvtable=uvtable, **geometry)
    bmaj, bmin, bpa = dirty.cleanbeam
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    show_image(model.make_image(1300.0, **geometry), ax=axes[0], title="Unconvolved")
    show_image(
        model.make_image(1300.0, beam=1.0, unit="mJy/beam", **geometry),
        ax=axes[1],
        title='1" Gaussian beam',
    )
    show_image(
        dirty,
        ax=axes[2],
        title=f'Visibilities, dirty beam {bmaj:.2f}" x {bmin:.2f}"',
    )
    save_figure(fig, "03_images_beam_vs_visibilities.png")

    # 6. Visibility modelling: a noisy observation of the disc (peak S/N 10 in the
    #    dirty image), its uv coverage and visibilities, the dirty beam, natural and
    #    Briggs weighting, and the residuals of the model against the "observed"
    #    visibilities written to and read back from a uv table.
    noise = dirty.data.max() / 10.0  # mJy/beam
    observed = model.make_image(
        1300.0,
        beam="visibilities",
        uvtable=uvtable,
        noise=noise,
        seed=3,
        **geometry,
    )
    briggs = model.make_image(
        1300.0,
        beam="visibilities",
        uvtable=uvtable,
        weighting="briggs",
        robust=0.0,
        noise=noise,
        seed=3,
        **geometry,
    )
    path = OUTPUT / "03_hd104860_1300um_uvtable.txt"
    observed.write_uvtable(path)
    print(f"Wrote {path}")
    fitted = model.make_image(1300.0, beam="visibilities", uvtable=path, **geometry)
    u, v, wgts = fitted.uv
    residual_map = art.dirty_image(
        u, v, fitted.residuals * 1e3, wgts, fitted.data.shape[0], fitted.pixscale
    )
    chi2 = np.sum(wgts * np.abs(fitted.residuals) ** 2) / (2 * len(wgts))
    print(f"Reduced chi^2 of the model visibilities: {chi2:.3f}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    plot_uv(observed, ax=axes[0, 0])
    plot_visibilities(observed, inc=60.0, pa=30.0, ax=axes[0, 1],
                      title="Visibilities")  # fmt: skip
    show_image(replace(observed, data=observed.psf, unit="peak"), ax=axes[0, 2],
               cmap="RdBu_r", title="Dirty beam")  # fmt: skip
    show_image(
        observed,
        ax=axes[1, 0],
        noisy=True,
        title=f"Natural ({noise:.3g} mJy/beam rms)",
    )
    bmaj, bmin, _ = briggs.cleanbeam
    show_image(
        briggs,
        ax=axes[1, 1],
        noisy=True,
        title=f'Briggs, robust 0 ({bmaj:.2f}" x {bmin:.2f}")',
    )
    show_image(
        replace(fitted, data=residual_map),
        ax=axes[1, 2],
        cmap="RdBu_r",
        title="Residuals (data - model)",
    )
    save_figure(fig, "03_visibilities.png")

    if show:
        plt.show()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true", help="save figures only")
    args = parser.parse_args()
    main(show=not args.no_show)
