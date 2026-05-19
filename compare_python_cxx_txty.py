import argparse
import csv
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from alignment_pipeline import (
    _as_valid_mask,
    _resolve_device,
    _sync_device,
    _torch_from_bool_mask,
    build_masked_image_for_ta_tensor,
    run_ta_patch_alignment_totalMask_tensor,
)


DEFAULT_CXX_INPUT_ROOT = r"C:\Users\15387\projects\260513_XHJ_03data\cxx_tadiff_nocache_inputs_tar"
DEFAULT_CXX_OUTPUT_ROOT = r"C:\Users\15387\projects\260513_XHJ_03data\cxx_tadiff_nocache_output_tar"
DEFAULT_REPORT = r"output\compare_python_cxx_txty.csv"


def list_dirs(folder: Path) -> List[str]:
    if not folder.is_dir():
        return []
    names = [path.name for path in folder.iterdir() if path.is_dir()]
    names.sort()
    return names


def read_gray(path: Path, name: str) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"failed to read {name}: {path}")
    return image


def read_txty(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"missing cxx txty: {path}")
    arr = np.loadtxt(str(path), dtype=np.int32)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    arr = np.asarray(arr, dtype=np.int32).reshape(-1, 2)
    return arr


def compute_python_txty_from_ta_inputs(
    item_dir: Path,
    patch_size: int,
    overlap: int,
    edge_width: int,
    min_nonzero_pixels: int,
    device: torch.device,
) -> Tuple[np.ndarray, int, dict]:
    fixed_img = read_gray(item_dir / "fixed_img.png", "fixed_img")
    fixed_mask = read_gray(item_dir / "fixed_mask.png", "fixed_mask")
    moving_img = read_gray(item_dir / "moving_align_img.png", "moving_align_img")
    moving_mask = read_gray(item_dir / "moving_align_mask.png", "moving_align_mask")

    fixed_mask_bool = _as_valid_mask(fixed_mask, fixed_img.shape, "fixed_mask")
    moving_mask_bool = _as_valid_mask(moving_mask, moving_img.shape, "moving_mask")

    fixed_raw_tensor = torch.from_numpy(fixed_img).to(device=device, dtype=torch.float32)
    fixed_mask_tensor = _torch_from_bool_mask(fixed_mask_bool, fixed_img.shape, device)
    fixed_align_tensor = build_masked_image_for_ta_tensor(
        fixed_raw_tensor,
        fixed_mask_tensor,
        device,
    )

    moving_tensor = torch.from_numpy(moving_img).to(device=device, dtype=torch.float32)
    moving_mask_tensor = _torch_from_bool_mask(moving_mask_bool, moving_img.shape, device)

    # Keep this in sync with patch_orb_tools.py until that threshold is parameterized.
    if min_nonzero_pixels != 1000:
        raise ValueError(
            "Python TA currently uses hard-coded min_nonzero_pixels=1000 in "
            "align_patches_affine_tensor_ct_totalMask."
        )

    translation_list, _tmp_ct_list, record_list, coords, ta_profile = (
        run_ta_patch_alignment_totalMask_tensor(
            tar_align_tensor=moving_tensor,
            tar_align_mask_tensor=moving_mask_tensor,
            ref_align_tensor=fixed_align_tensor,
            ref_alignment_cache=None,
            patch_size=patch_size,
            overlap=overlap,
            device=device,
            edge_width=edge_width,
            is_debug=False,
            return_profile=True,
        )
    )

    _sync_device(device)
    txty = np.asarray(translation_list, dtype=np.int32).reshape(-1, 2)
    return txty, len(coords), ta_profile


def compare_one(
    view: str,
    tar_id: str,
    cxx_input_root: Path,
    cxx_output_root: Path,
    patch_size: int,
    overlap: int,
    edge_width: int,
    min_nonzero_pixels: int,
    device: torch.device,
) -> dict:
    item_dir = cxx_input_root / view / tar_id
    cxx_txty_path = cxx_output_root / view / tar_id / "txty.txt"

    row = {
        "view": view,
        "tar_id": tar_id,
        "status": "ok",
        "message": "",
        "patch_size": patch_size,
        "overlap": overlap,
        "edge_width": edge_width,
        "min_nonzero_pixels": min_nonzero_pixels,
        "python_n": "",
        "cxx_n": "",
        "coords_count": "",
        "same": "false",
        "mismatch_count": "",
        "max_abs_tx": "",
        "max_abs_ty": "",
        "first_mismatch_idx": "",
        "python_first": "",
        "cxx_first": "",
        "python_nonzero_count": "",
        "cxx_nonzero_count": "",
        "ta_align_ct": "",
        "ta_patch_count": "",
    }

    try:
        py_txty, coords_count, ta_profile = compute_python_txty_from_ta_inputs(
            item_dir=item_dir,
            patch_size=patch_size,
            overlap=overlap,
            edge_width=edge_width,
            min_nonzero_pixels=min_nonzero_pixels,
            device=device,
        )
        cxx_txty = read_txty(cxx_txty_path)

        row["python_n"] = int(py_txty.shape[0])
        row["cxx_n"] = int(cxx_txty.shape[0])
        row["coords_count"] = int(coords_count)
        row["python_nonzero_count"] = int(np.count_nonzero(np.any(py_txty != 0, axis=1)))
        row["cxx_nonzero_count"] = int(np.count_nonzero(np.any(cxx_txty != 0, axis=1)))
        row["ta_align_ct"] = f"{float(ta_profile.get('ta_align_ct', 0.0)):.4f}"
        row["ta_patch_count"] = int(ta_profile.get("ta_patch_count", 0))

        if py_txty.shape != cxx_txty.shape:
            row["status"] = "shape_mismatch"
            row["message"] = f"python {py_txty.shape} vs cxx {cxx_txty.shape}"
            return row

        diff = py_txty.astype(np.int32) - cxx_txty.astype(np.int32)
        abs_diff = np.abs(diff)
        mismatch_mask = np.any(diff != 0, axis=1)
        mismatch_count = int(np.count_nonzero(mismatch_mask))

        row["mismatch_count"] = mismatch_count
        row["max_abs_tx"] = int(abs_diff[:, 0].max()) if abs_diff.size else 0
        row["max_abs_ty"] = int(abs_diff[:, 1].max()) if abs_diff.size else 0
        row["same"] = "true" if mismatch_count == 0 else "false"

        if mismatch_count:
            first_idx = int(np.flatnonzero(mismatch_mask)[0])
            row["first_mismatch_idx"] = first_idx
            row["python_first"] = f"{int(py_txty[first_idx, 0])} {int(py_txty[first_idx, 1])}"
            row["cxx_first"] = f"{int(cxx_txty[first_idx, 0])} {int(cxx_txty[first_idx, 1])}"
            row["status"] = "txty_mismatch"
            row["message"] = "txty differs"
        else:
            row["first_mismatch_idx"] = -1

    except Exception as exc:
        row["status"] = "fail"
        row["message"] = str(exc)

    return row


def compare_all(
    cxx_input_root: Path,
    cxx_output_root: Path,
    report_path: Path,
    patch_size: int,
    overlap: int,
    edge_width: int,
    min_nonzero_pixels: int,
    device: torch.device,
    only_view: Optional[str],
    only_tar_id: Optional[str],
    limit: Optional[int],
) -> int:
    rows = []
    for view in tqdm(list_dirs(cxx_input_root), desc="views"):
        if only_view is not None and view != only_view:
            continue
        for tar_id in tqdm(list_dirs(cxx_input_root / view), desc=view, leave=False):
            if only_tar_id is not None and tar_id != only_tar_id:
                continue
            rows.append(
                compare_one(
                    view=view,
                    tar_id=tar_id,
                    cxx_input_root=cxx_input_root,
                    cxx_output_root=cxx_output_root,
                    patch_size=patch_size,
                    overlap=overlap,
                    edge_width=edge_width,
                    min_nonzero_pixels=min_nonzero_pixels,
                    device=device,
                )
            )
            if limit is not None and len(rows) >= limit:
                break
        if limit is not None and len(rows) >= limit:
            break

    report_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "view",
        "tar_id",
        "status",
        "message",
        "patch_size",
        "overlap",
        "edge_width",
        "min_nonzero_pixels",
        "python_n",
        "cxx_n",
        "coords_count",
        "same",
        "mismatch_count",
        "max_abs_tx",
        "max_abs_ty",
        "first_mismatch_idx",
        "python_first",
        "cxx_first",
        "python_nonzero_count",
        "cxx_nonzero_count",
        "ta_align_ct",
        "ta_patch_count",
    ]
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    same_count = sum(row.get("same") == "true" for row in rows)
    mismatch_count = sum(row.get("status") == "txty_mismatch" for row in rows)
    fail_count = sum(row.get("status") not in ("ok", "txty_mismatch") for row in rows)

    print(f"cxx_input_root:  {cxx_input_root}")
    print(f"cxx_output_root: {cxx_output_root}")
    print(f"patch_size:      {patch_size}")
    print(f"overlap:         {overlap}")
    print(f"edge_width:      {edge_width}")
    print(f"total:           {len(rows)}")
    print(f"same_count:      {same_count}")
    print(f"mismatch_count:  {mismatch_count}")
    print(f"fail_count:      {fail_count}")
    print(f"saved report:    {report_path}")

    return 0 if mismatch_count == 0 and fail_count == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Python TA txty against C++ tadiff_nocache_demo txty.txt."
    )
    parser.add_argument("--cxx-input-root", default=DEFAULT_CXX_INPUT_ROOT)
    parser.add_argument("--cxx-output-root", default=DEFAULT_CXX_OUTPUT_ROOT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=16)
    parser.add_argument("--edge-width", type=int, default=7)
    parser.add_argument("--min-nonzero-pixels", type=int, default=1000)
    parser.add_argument("--device", default=None, help="Example: cuda:0 or cpu. Default auto-selects CUDA.")
    parser.add_argument("--view", default=None)
    parser.add_argument("--tar-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = torch.device(args.device) if args.device else _resolve_device(None)
    raise SystemExit(
        compare_all(
            cxx_input_root=Path(args.cxx_input_root),
            cxx_output_root=Path(args.cxx_output_root),
            report_path=Path(args.report),
            patch_size=args.patch_size,
            overlap=args.overlap,
            edge_width=args.edge_width,
            min_nonzero_pixels=args.min_nonzero_pixels,
            device=device,
            only_view=args.view,
            only_tar_id=args.tar_id,
            limit=args.limit,
        )
    )
