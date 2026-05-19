import argparse
import contextlib
import csv
import io
import os
import time
from typing import List, Optional

import cv2
import numpy as np
from tqdm import tqdm

from alignment_pipeline import (
    _as_valid_mask,
    compute_orb_global_alignment,
    list_images,
    read_gray,
    warp_image_and_mask_to_ref,
)


DEFAULT_TOTAL_FOLDER = r"D:\yveFan\260517_connectionAnalysis\260513_XHJ_re_svm_v2"
DEFAULT_SAVE_FOLDER = r"D:\yveFan\260517_connectionAnalysis\260513_XHJ_re_svm_v2_orb_ref_aligned_py"


def image_stem(name: str) -> str:
    return os.path.splitext(name)[0]


def save_u8(path: str, image: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.clip(image, 0, 255).astype(np.uint8))


def save_mask(path: str, mask: np.ndarray) -> None:
    mask_bool = _as_valid_mask(mask, mask.shape, "mask")
    save_u8(path, mask_bool.astype(np.uint8) * 255)


def save_matrix(path: str, matrix: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savetxt(path, np.asarray(matrix, dtype=np.float32), fmt="%.8f")


def create_tar_ref_overlay(tar: np.ndarray, ref_aligned: np.ndarray) -> np.ndarray:
    if tar.shape != ref_aligned.shape:
        raise ValueError(f"overlay shape mismatch: tar={tar.shape}, ref_aligned={ref_aligned.shape}")

    overlay = np.zeros((tar.shape[0], tar.shape[1], 3), dtype=np.uint8)
    overlay[:, :, 2] = np.clip(tar, 0, 255).astype(np.uint8)
    overlay[:, :, 0] = np.clip(ref_aligned, 0, 255).astype(np.uint8)
    return overlay


def find_same_stem_name(names: List[str], preferred_name: str) -> Optional[str]:
    if preferred_name in names:
        return preferred_name

    preferred_stem = image_stem(preferred_name)
    matches = [name for name in names if image_stem(name) == preferred_stem]
    if len(matches) == 1:
        return matches[0]
    return None


def _empty_row(view: str, src_name: str = "", tar_name: str = "") -> dict:
    return {
        "view": view,
        "src_name": src_name,
        "src_mask_name": "",
        "tar_name": tar_name,
        "tar_mask_name": "",
        "status": "",
        "message": "",
        "orb_ct": "",
        "sample_dir": "",
        "tar_path": "",
        "tar_mask_path": "",
        "ref_aligned_path": "",
        "ref_aligned_mask_path": "",
        "ref_to_tar_matrix_path": "",
    }


def build_python_orb_ref_aligned_total_folder(
        total_folder: str,
        save_folder: str,
        max_views: Optional[int] = None,
        max_srcs_per_view: Optional[int] = None,
        max_tars_per_view: Optional[int] = None,
        save_overlay: bool = False,
        overwrite: bool = False,
        verbose_orb: bool = False,
    ) -> List[dict]:
    """
    Generate step-0 Python ORB coarse-alignment data with tar as fixed coords.

    Input layout:
        total_folder/concat_x/src
        total_folder/concat_x/src_mask
        total_folder/concat_x/tar
        total_folder/concat_x/tar_mask

    Output layout:
        save_folder/concat_x/tar_<tar_id>/tar/<tar_id>.png
        save_folder/concat_x/tar_<tar_id>/tar_mask/<tar_id>.png
        save_folder/concat_x/tar_<tar_id>/ref_aligned/<src_id>.png
        save_folder/concat_x/tar_<tar_id>/ref_aligned_mask/<src_id>.png
        save_folder/concat_x/tar_<tar_id>/ref_to_tar_matrix/<src_id>.txt

    Each output sample directory contains one fixed tar image and all refs
    aligned into that tar coordinate system.
    """
    os.makedirs(save_folder, exist_ok=True)
    rows = []

    view_names = [
        name
        for name in os.listdir(total_folder)
        if os.path.isdir(os.path.join(total_folder, name))
    ]
    view_names.sort()
    if max_views is not None:
        view_names = view_names[:max_views]

    for view in tqdm(view_names, desc="views"):
        view_folder = os.path.join(total_folder, view)
        src_folder = os.path.join(view_folder, "src")
        src_mask_folder = os.path.join(view_folder, "src_mask")
        tar_folder = os.path.join(view_folder, "tar")
        tar_mask_folder = os.path.join(view_folder, "tar_mask")

        src_names = list_images(src_folder)
        src_mask_names = list_images(src_mask_folder)
        tar_names = list_images(tar_folder)
        tar_mask_names = list_images(tar_mask_folder)

        if max_srcs_per_view is not None:
            src_names = src_names[:max_srcs_per_view]
        if max_tars_per_view is not None:
            tar_names = tar_names[:max_tars_per_view]

        if not src_names:
            row = _empty_row(view)
            row.update(status="missing_src", message="missing src images")
            rows.append(row)
            continue
        if not src_mask_names:
            row = _empty_row(view)
            row.update(status="missing_src_mask", message="missing src_mask images")
            rows.append(row)
            continue
        if not tar_names:
            row = _empty_row(view)
            row.update(status="missing_tar", message="missing tar images")
            rows.append(row)
            continue

        for tar_name in tqdm(tar_names, desc=view, leave=False):
            tar_stem = image_stem(tar_name)
            tar_mask_name = find_same_stem_name(tar_mask_names, tar_name)
            sample_dir = os.path.join(save_folder, view, f"tar_{tar_stem}")

            if tar_mask_name is None:
                row = _empty_row(view, tar_name=tar_name)
                row.update(
                    status="missing_tar_mask",
                    message=f"missing matching tar_mask for {tar_name}",
                    sample_dir=sample_dir,
                )
                rows.append(row)
                continue

            tar = read_gray(os.path.join(tar_folder, tar_name), "tar")
            tar_mask = read_gray(os.path.join(tar_mask_folder, tar_mask_name), "tar_mask")
            tar_mask_bool = _as_valid_mask(tar_mask, tar.shape, "tar_mask")

            output_tar_path = os.path.join(sample_dir, "tar", f"{tar_stem}.png")
            output_tar_mask_path = os.path.join(sample_dir, "tar_mask", f"{tar_stem}.png")
            if overwrite or not os.path.exists(output_tar_path):
                save_u8(output_tar_path, tar)
            if overwrite or not os.path.exists(output_tar_mask_path):
                save_mask(output_tar_mask_path, tar_mask)

            for src_name in src_names:
                src_stem = image_stem(src_name)
                src_mask_name = find_same_stem_name(src_mask_names, src_name)

                row = _empty_row(view, src_name=src_name, tar_name=tar_name)
                ref_aligned_path = os.path.join(sample_dir, "ref_aligned", f"{src_stem}.png")
                ref_aligned_mask_path = os.path.join(
                    sample_dir,
                    "ref_aligned_mask",
                    f"{src_stem}.png",
                )
                matrix_path = os.path.join(sample_dir, "ref_to_tar_matrix", f"{src_stem}.txt")
                row.update({
                    "src_mask_name": src_mask_name or "",
                    "tar_mask_name": tar_mask_name,
                    "sample_dir": sample_dir,
                    "tar_path": output_tar_path,
                    "tar_mask_path": output_tar_mask_path,
                    "ref_aligned_path": ref_aligned_path,
                    "ref_aligned_mask_path": ref_aligned_mask_path,
                    "ref_to_tar_matrix_path": matrix_path,
                })

                if src_mask_name is None:
                    row.update(
                        status="missing_src_mask",
                        message=f"missing matching src_mask for {src_name}",
                    )
                    rows.append(row)
                    continue

                if (
                    not overwrite
                    and os.path.exists(ref_aligned_path)
                    and os.path.exists(ref_aligned_mask_path)
                    and os.path.exists(matrix_path)
                ):
                    row.update(status="skipped_existing", message="outputs already exist")
                    rows.append(row)
                    continue

                try:
                    ref = read_gray(os.path.join(src_folder, src_name), "ref")
                    ref_mask = read_gray(os.path.join(src_mask_folder, src_mask_name), "ref_mask")
                    ref_mask_bool = _as_valid_mask(ref_mask, ref.shape, "ref_mask")

                    start = time.perf_counter()
                    if verbose_orb:
                        ref_to_tar_matrix = compute_orb_global_alignment(
                            ref_image=tar,
                            tar_image=ref,
                            ref_mask=tar_mask_bool,
                            tar_mask=ref_mask_bool,
                        )
                    else:
                        with contextlib.redirect_stdout(io.StringIO()):
                            ref_to_tar_matrix = compute_orb_global_alignment(
                                ref_image=tar,
                                tar_image=ref,
                                ref_mask=tar_mask_bool,
                                tar_mask=ref_mask_bool,
                            )
                    ref_aligned, ref_aligned_mask = warp_image_and_mask_to_ref(
                        tar_image=ref,
                        tar_mask=ref_mask_bool,
                        global_affine_matrix=ref_to_tar_matrix,
                        ref_shape=tar.shape,
                    )
                    row["orb_ct"] = f"{(time.perf_counter() - start) * 1000:.2f}"

                    save_u8(ref_aligned_path, ref_aligned)
                    save_mask(ref_aligned_mask_path, ref_aligned_mask)
                    save_matrix(matrix_path, ref_to_tar_matrix)

                    if save_overlay:
                        overlay = create_tar_ref_overlay(tar, ref_aligned)
                        overlay_path = os.path.join(sample_dir, "overlay", f"{src_stem}.png")
                        save_u8(overlay_path, overlay)

                    row.update(status="ok", message="")

                except Exception as exc:
                    row.update(status="failed", message=str(exc))
                    tqdm.write(f"{view}/{tar_name}/{src_name}: failed: {exc}")

                rows.append(row)

    summary_path = os.path.join(save_folder, "summary.csv")
    fieldnames = [
        "view",
        "src_name",
        "src_mask_name",
        "tar_name",
        "tar_mask_name",
        "status",
        "message",
        "orb_ct",
        "sample_dir",
        "tar_path",
        "tar_mask_path",
        "ref_aligned_path",
        "ref_aligned_mask_path",
        "ref_to_tar_matrix_path",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved summary: {summary_path}")
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 0: generate Python ORB ref_aligned total_folder with tar as fixed coords."
    )
    parser.add_argument("--total-folder", default=DEFAULT_TOTAL_FOLDER)
    parser.add_argument("--save-folder", default=DEFAULT_SAVE_FOLDER)
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--max-srcs-per-view", type=int, default=None)
    parser.add_argument("--max-tars-per-view", type=int, default=None)
    parser.add_argument("--save-overlay", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose-orb", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_python_orb_ref_aligned_total_folder(
        total_folder=args.total_folder,
        save_folder=args.save_folder,
        max_views=args.max_views,
        max_srcs_per_view=args.max_srcs_per_view,
        max_tars_per_view=args.max_tars_per_view,
        save_overlay=args.save_overlay,
        overwrite=args.overwrite,
        verbose_orb=args.verbose_orb,
    )
