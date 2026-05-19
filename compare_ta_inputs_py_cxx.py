import argparse
import csv
import os
from pathlib import Path
from typing import Optional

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


DEFAULT_TOTAL_FOLDER = r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_svm"
DEFAULT_CXX_INPUT_ROOT = r"C:\Users\15387\projects\260513_XHJ_03data\cxx_tadiff_nocache_inputs_tar"
DEFAULT_REPORT = r"output\compare_ta_inputs_py_cxx.csv"
DEFAULT_MATRIX_TOL = 1e-6


def mask_to_u8(mask: Optional[np.ndarray], shape) -> np.ndarray:
    if mask is None:
        return np.full(shape, 255, dtype=np.uint8)
    mask_bool = _as_valid_mask(mask, shape, "mask")
    return mask_bool.astype(np.uint8) * 255


def read_saved_gray(path: Path, name: str) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"failed to read {name}: {path}")
    return image


def load_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(str(path), dtype=np.float32).reshape(2, 3)


def compare_array(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        return {
            "shape_a": str(tuple(a.shape)),
            "shape_b": str(tuple(b.shape)),
            "max_abs": "",
            "mean_abs": "",
            "count_diff": "",
            "same": False,
            "message": "shape_mismatch",
        }

    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    count_diff = int(np.count_nonzero(diff))
    return {
        "shape_a": str(tuple(a.shape)),
        "shape_b": str(tuple(b.shape)),
        "max_abs": f"{max_abs:.10g}",
        "mean_abs": f"{mean_abs:.10g}",
        "count_diff": count_diff,
        "same": count_diff == 0,
        "message": "",
    }


def add_component_fields(row: dict, prefix: str, stats: dict) -> None:
    row[f"{prefix}_shape_py"] = stats["shape_a"]
    row[f"{prefix}_shape_cxx"] = stats["shape_b"]
    row[f"{prefix}_max_abs"] = stats["max_abs"]
    row[f"{prefix}_mean_abs"] = stats["mean_abs"]
    row[f"{prefix}_count_diff"] = stats["count_diff"]
    row[f"{prefix}_same"] = stats["same"]
    row[f"{prefix}_message"] = stats["message"]


def compare_one(
    sub: str,
    tar_name: str,
    ref: np.ndarray,
    ref_mask_bool: Optional[np.ndarray],
    tar_folder: Path,
    tar_mask_folder: Path,
    cxx_input_root: Path,
    matrix_tol: float,
) -> dict:
    tar_id = Path(tar_name).stem
    item_dir = cxx_input_root / sub / tar_id

    row = {
        "view": sub,
        "tar_name": tar_name,
        "tar_id": tar_id,
        "status": "ok",
        "message": "",
        "input_dir": str(item_dir),
        "all_same": False,
        "matrix_max_abs": "",
    }

    try:
        tar_path = tar_folder / tar_name
        tar_mask_path = tar_mask_folder / tar_name
        if not tar_mask_path.exists():
            raise FileNotFoundError(f"missing tar_mask: {tar_mask_path}")

        tar = read_gray(str(tar_path), "tar")
        tar_mask = read_gray(str(tar_mask_path), "tar_mask")
        tar_mask_bool = _as_valid_mask(tar_mask, tar.shape, "tar_mask")

        tar_to_ref_matrix = compute_orb_global_alignment(
            ref_image=ref,
            tar_image=tar,
            ref_mask=ref_mask_bool,
            tar_mask=tar_mask_bool,
        )
        ref_to_tar_matrix = cv2.invertAffineTransform(tar_to_ref_matrix)

        moving_align, moving_align_mask = warp_image_and_mask_to_ref(
            tar_image=ref,
            tar_mask=ref_mask_bool,
            global_affine_matrix=ref_to_tar_matrix,
            ref_shape=tar.shape,
        )

        py_components = {
            "fixed_img": tar,
            "fixed_mask": mask_to_u8(tar_mask_bool, tar.shape),
            "moving_align_img": moving_align,
            "moving_align_mask": mask_to_u8(moving_align_mask, tar.shape),
        }

        component_same = []
        for name, py_arr in py_components.items():
            cxx_arr = read_saved_gray(item_dir / f"{name}.png", name)
            stats = compare_array(py_arr, cxx_arr)
            add_component_fields(row, name, stats)
            component_same.append(bool(stats["same"]))

        saved_ref_to_tar = load_matrix(item_dir / "ref_to_tar_matrix.txt")
        matrix_diff = np.abs(ref_to_tar_matrix.astype(np.float32) - saved_ref_to_tar)
        row["matrix_max_abs"] = f"{float(matrix_diff.max()):.10g}"

        row["all_same"] = all(component_same) and float(row["matrix_max_abs"]) <= matrix_tol
        if not row["all_same"]:
            row["status"] = "diff"

    except Exception as exc:
        row["status"] = "fail"
        row["message"] = str(exc)

    return row


def compare_all(total_folder: Path, cxx_input_root: Path, report_path: Path, matrix_tol: float) -> int:
    rows = []
    sub_names = [
        name for name in os.listdir(total_folder)
        if (total_folder / name).is_dir()
    ]
    sub_names.sort()

    for sub in tqdm(sub_names, desc="views"):
        sub_folder = total_folder / sub
        src_folder = sub_folder / "src"
        src_mask_folder = sub_folder / "src_mask"
        tar_folder = sub_folder / "tar"
        tar_mask_folder = sub_folder / "tar_mask"

        src_names = list_images(str(src_folder))
        src_mask_names = list_images(str(src_mask_folder))
        tar_names = list_images(str(tar_folder))

        if not src_names or not src_mask_names or not tar_names:
            rows.append({
                "view": sub,
                "tar_name": "",
                "tar_id": "",
                "status": "missing_src_or_tar",
                "message": "missing src/src_mask/tar images",
                "input_dir": "",
                "all_same": False,
                "matrix_max_abs": "",
            })
            continue

        ref = read_gray(str(src_folder / src_names[0]), "ref")
        ref_mask = read_gray(str(src_mask_folder / src_mask_names[0]), "ref_mask")
        ref_mask_bool = _as_valid_mask(ref_mask, ref.shape, "ref_mask")

        for tar_name in tqdm(tar_names, desc=sub, leave=False):
            rows.append(
                compare_one(
                    sub=sub,
                    tar_name=tar_name,
                    ref=ref,
                    ref_mask_bool=ref_mask_bool,
                    tar_folder=tar_folder,
                    tar_mask_folder=tar_mask_folder,
                    cxx_input_root=cxx_input_root,
                    matrix_tol=matrix_tol,
                )
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "view",
        "tar_name",
        "tar_id",
        "status",
        "message",
        "input_dir",
        "all_same",
        "matrix_max_abs",
    ]
    for component in ("fixed_img", "fixed_mask", "moving_align_img", "moving_align_mask"):
        fieldnames.extend([
            f"{component}_shape_py",
            f"{component}_shape_cxx",
            f"{component}_max_abs",
            f"{component}_mean_abs",
            f"{component}_count_diff",
            f"{component}_same",
            f"{component}_message",
        ])

    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ok_count = sum(1 for row in rows if row.get("all_same") is True)
    diff_count = sum(1 for row in rows if row.get("status") == "diff")
    fail_count = sum(1 for row in rows if row.get("status") not in ("ok", "diff"))
    total = len(rows)

    print(f"total_folder:   {total_folder}")
    print(f"cxx_input_root: {cxx_input_root}")
    print(f"matrix_tol:     {matrix_tol}")
    print(f"total:          {total}")
    print(f"all_same:       {ok_count}")
    print(f"diff_count:     {diff_count}")
    print(f"fail_count:     {fail_count}")
    print(f"saved report:   {report_path}")

    return 0 if diff_count == 0 and fail_count == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Python recomputed TA inputs against saved C++ no-cache TA inputs."
    )
    parser.add_argument("--total-folder", default=DEFAULT_TOTAL_FOLDER)
    parser.add_argument("--cxx-input-root", default=DEFAULT_CXX_INPUT_ROOT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--matrix-tol", type=float, default=DEFAULT_MATRIX_TOL)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        compare_all(
            total_folder=Path(args.total_folder),
            cxx_input_root=Path(args.cxx_input_root),
            report_path=Path(args.report),
            matrix_tol=args.matrix_tol,
        )
    )
