"""Visualize the displacement, deformation and traction computed by the selected
models on one random cell of the synthetic dataset, with the same pyvista
visualization as in the microscopy case (`show_dis_def_traction`)."""

import random
import re
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from experiments.src.pipeline_methods import (
    erode_anisotropic,
    get_img_dis_model,
)
from experiments.src.plot_functions import show_dis_def_traction
from experiments.src.quantities_computation import (
    compute_normals_from_mask_3d,
    compute_traction_3d,
    deformation,
    strain_mask,
    stress_mask,
)
from scripts.image_preprocessing import reshape_img

FOLDER_SYNTH_IMG = Path("/Users/josephinelahmani/Desktop/data/dataset_3d")
PATH_OF_RESULTS = Path("/Users/josephinelahmani/Desktop/nn_dis/data/computed_flows")
PATHS_TO_MODELS = {
    "train 14_ter": "/Users/josephinelahmani/Desktop/nn_dis/results//train_14_ter",
    # "train 26": "/Users/josephinelahmani/Desktop/nn_dis/results//train_26",
    # "train 26 bis": "/Users/josephinelahmani/Desktop/nn_dis/results//train_26_bis",
    # "train 26 ter": "/Users/josephinelahmani/Desktop/nn_dis/results//train_26_ter",
    # "train 26 4": "/Users/josephinelahmani/Desktop/nn_dis/results//train_26_4",
    "train 26 5": "/Users/josephinelahmani/Desktop/nn_dis/results//train_26_5",
}
OF_FUNCTIONS: list[
    str
] = []  # e.g. ["fista", "hs"]; the flows are read from PATH_OF_RESULTS

RANDOM_SEED = None  # Seed for picking the cell; None picks a new cell at each run
EROSION_ITER = 2  # Erosion of the mask to get the inner boundary for traction
MAX_ARROW = 8.0  # Target length (in grid voxels) of the largest displayed arrow
SAVE_PATH = Path("/Users/josephinelahmani/Desktop/nn_dis/results/plots")


def _load_gt_displacement(path_img: Path) -> np.ndarray:
    """
    Load the Ground-Truth displacement of an image on the (32, 128, 128) grid,
    with the same rescaling as the evaluation pipeline.

    Args:
        path_img (Path): Path to the image.

    Returns:
        np.ndarray: Ground-Truth displacement (3, 1, Z, H, W), components (z, y, x).
    """
    ugt_name = re.sub(r"_img\.npy$", "_ugt.npy", path_img.name)
    ugt_raw = np.load(FOLDER_SYNTH_IMG / ugt_name)

    ugt_pixels = np.stack([ugt_raw[i] for i in range(3)])

    sy = 128 / ugt_pixels[1, 0].shape[1]
    sx = 128 / ugt_pixels[2, 0].shape[2]
    ugt_pixels[1] *= sy
    ugt_pixels[2] *= sx

    return np.stack([reshape_img(ugt_pixels[i, 0], 32) for i in range(3)])[
        :, np.newaxis
    ]


def main():
    rng = random.Random(RANDOM_SEED)
    image_paths = sorted(
        p for p in FOLDER_SYNTH_IMG.iterdir() if p.name.endswith("_img.npy")
    )
    path_img = rng.choice(image_paths)
    print(f"Visualized cell: {path_img.name}")

    match = re.search(r"E_([\d.]+)_nu_([\d.]+)", path_img.name)
    if not match:
        raise ValueError(f"Cannot find E and nu in filename: {path_img.name}")
    E = float(match.group(1))
    nu = float(match.group(2))
    lambda_ = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))

    flows = [("Ground truth", _load_gt_displacement(path_img))]
    img, spacing, mask_ref = None, None, None

    for model_name, model_folder in PATHS_TO_MODELS.items():
        img, spacing, mask, dis_model, _, _ = get_img_dis_model(
            path_img, Path(model_folder)
        )
        if mask_ref is None:
            mask_ref = mask
        flows.append((model_name, dis_model))

    for algorithm in OF_FUNCTIONS:
        h = np.load(PATH_OF_RESULTS / f"flow_{algorithm}_{path_img.name}")
        if algorithm == "fista":
            h = np.stack([h[i] / spacing[i] for i in range(h.shape[0])])
        flows.append((algorithm.upper(), h[:, np.newaxis]))

    mask_eroded = erode_anisotropic(
        mask_ref,
        spacing,
        EROSION_ITER * min(spacing),
    )
    inner_boundary = mask_eroded & ~ndi.binary_erosion(mask_eroded)
    normals = compute_normals_from_mask_3d(mask_eroded)
    normals[:, ~inner_boundary] = 0

    results = {
        "image": img,
        "spacing": spacing,
        "flows": [],
        "def": [],
        "tractions": [],
        "model_names": [],
        "runtime": {},
    }

    max_traction = 0.0
    for name, h in flows:
        h_mask = h * mask_ref
        strain = strain_mask(h_mask, [1, 1, 1], mask_ref)
        stress = stress_mask(strain, mu, lambda_)
        traction = compute_traction_3d(stress[:, :, 0], -normals)

        results["flows"].append(h[:, 0])
        results["def"].append(deformation(strain)[0])
        results["tractions"].append(traction)
        results["model_names"].append(name)

        max_traction = max(max_traction, np.linalg.norm(traction, axis=0).max())

    z_size = spacing[0] / spacing[1]

    # One common arrow factor per quantity, so the arrow sizes are comparable
    # between methods: the largest arrow of each method reaches MAX_ARROW.
    vector_spacing = np.array([1.0, 1.0, z_size])
    max_dis = max(
        np.linalg.norm(f[:, mask_ref].T[:, ::-1] * vector_spacing, axis=1).max()
        for f in results["flows"]
    )

    show_dis_def_traction(
        img=img,
        results=results,
        name=f"synthetic_{path_img.stem}",
        arrow_factor_dis=MAX_ARROW / max_dis,
        stride_dis=4,
        z_size=z_size,
        arrow_factor_trac=[MAX_ARROW / max_traction] * len(results["flows"]),
        stride_trac=2,
        save_path=SAVE_PATH,
        display=False,
        colorbar=True,
        zoom=1.5,
    )


if __name__ == "__main__":
    main()
