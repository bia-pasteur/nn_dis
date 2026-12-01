import os

import jsonargparse
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from config import GelParams
from data_generation.utils import rigid_and_gaussian_displacement


def create_beads(
    beads: list[tuple[np.ndarray, float, float]],
    shape: tuple[int, int, int],
    dz: float,
) -> np.ndarray:
    nz, ny, nx = shape

    img = np.zeros(shape, dtype=np.float32)

    for center, radius_xy, intensity in beads:
        Rz = radius_xy / dz

        z0 = max(int(np.floor(center[0] - Rz)), 0)
        z1 = min(int(np.ceil(center[0] + Rz)) + 1, nz)
        y0 = max(int(np.floor(center[1] - radius_xy)), 0)
        y1 = min(int(np.ceil(center[1] + radius_xy)) + 1, ny)
        x0 = max(int(np.floor(center[2] - radius_xy)), 0)
        x1 = min(int(np.ceil(center[2] + radius_xy)) + 1, nx)

        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue

        zz, yy, xx = np.meshgrid(
            np.arange(z0, z1), np.arange(y0, y1), np.arange(x0, x1), indexing="ij"
        )
        dist_sq = (
            ((zz - center[0]) * dz) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
        )
        img[z0:z1, y0:y1, x0:x1] += intensity * (dist_sq <= radius_xy**2)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def generate_gel_image(
    rng,
    shape: tuple[int, int, int],
    radius_range: tuple[float, float],
    intensity_range: tuple[float, float],
    n_beads: int,
) -> tuple[np.ndarray, list[tuple[np.ndarray, float, float]]]:
    nz, ny, nx = shape
    dz = nx / nz

    yx_margin = max(radius_range)
    z_margin = yx_margin / dz

    beads = []
    for _ in range(n_beads):
        radius_xy = rng.uniform(*radius_range)

        center = np.array([
            rng.uniform(z_margin, max(nz - z_margin, 1)),
            rng.uniform(yx_margin, max(ny - yx_margin, 1)),
            rng.uniform(yx_margin, max(nx - yx_margin, 1)),
        ])

        intensity = rng.uniform(*intensity_range)
        beads.append((center, radius_xy, intensity))

    img = create_beads(beads, shape, dz)

    return img, beads


def displace_beads(
    beads: list[tuple[np.ndarray, float, float]],
    u: np.ndarray,
) -> list[tuple[np.ndarray, float, float]]:
    centers = np.array([b[0] for b in beads])

    u_at_centers = np.stack(
        [map_coordinates(u[k], centers.T, order=1, mode="nearest") for k in range(3)],
        axis=1,
    )

    return [
        (center + displacement, radius, intensity)
        for (center, radius, intensity), displacement in zip(beads, u_at_centers)
    ]


def main(
    beads_params: GelParams,
):

    for seed in range(beads_params.seeds):
        for n_beads in beads_params.n_beads:
            rng = np.random.default_rng(beads_params.seeds)
            shape = (beads_params.nz, beads_params.ny, beads_params.nx)
            dz = beads_params.nx / beads_params.nz

            img, beads = generate_gel_image(
                rng=rng,
                shape=shape,
                radius_range=(beads_params.radius_min, beads_params.radius_max),
                intensity_range=(
                    beads_params.intensity_min,
                    beads_params.intensity_max,
                ),
                n_beads=n_beads,
            )

            u = rigid_and_gaussian_displacement(
                image=img,
                alpha_min=beads_params.alpha_rigid_min,
                alpha_max=beads_params.alpha_rigid_max,
                beta_min=beads_params.beta_rigid_min,
                beta_max=beads_params.beta_rigid_max,
                gamma_min=beads_params.gamma_rigid_min,
                gamma_max=beads_params.gamma_rigid_max,
                translation_min=beads_params.translation_min,
                translation_max=beads_params.translation_max,
                sigma_gaussian_min=beads_params.sigma_gaussian_min,
                sigma_gaussian_max=beads_params.sigma_gaussian_max,
                alpha_gaussian_min=beads_params.alpha_gaussian_min,
                alpha_gaussian_max=beads_params.alpha_gaussian_max,
                rng=rng,
                scale_z=beads_params.nx / beads_params.nz,
            )

            deformed = create_beads(displace_beads(beads, u), shape, dz)

            img = np.stack([img, deformed], axis=0)
            if beads_params.noise_std > 0:
                img = img + rng.normal(
                    0.0, beads_params.noise_std, size=img.shape
                ).astype(np.float32)

            if beads_params.blur_sigma is not None:
                img = np.stack(
                    [gaussian_filter(im, sigma=beads_params.blur_sigma) for im in img],
                    axis=0,
                )

            if beads_params.save_path is not None:
                os.makedirs(beads_params.save_path, exist_ok=True)
                np.save(
                    os.path.join(
                        beads_params.save_path, f"gel_{seed}_{n_beads}_beads_img.npy"
                    ),
                    img,
                )
                np.save(
                    os.path.join(
                        beads_params.save_path, f"gel_{seed}_{n_beads}_beads_ugt.npy"
                    ),
                    u,
                )

    # import napari

    # if u.shape[0] != 3 and u.shape[-1] == 3:
    #     u = np.moveaxis(u, -1, 0)

    # scale = (4.0, 1.0, 1.0)

    # viewer = napari.Viewer()

    # viewer.add_image(
    #     img,
    #     colormap="gray",
    #     scale=scale,
    # )

    # comp_names = ["u_z", "u_y", "u_x"]
    # for i, name in enumerate(comp_names):
    #     comp = u[i]
    #     vmax = float(np.abs(comp).max()) or 1.0
    #     viewer.add_image(
    #         comp,
    #         name=name,
    #         colormap="coolwarm",
    #         contrast_limits=(-vmax, vmax),
    #         scale=scale,
    #     )

    # viewer.grid.enabled = True
    # viewer.grid.shape = (2, 3)
    # viewer.grid.stride = 1

    # napari.run()


if __name__ == "__main__":
    jsonargparse.auto_cli(main, as_positional=False)
