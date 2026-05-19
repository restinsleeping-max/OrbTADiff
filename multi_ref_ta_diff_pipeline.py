import argparse
import csv
import os
import time
from dataclasses import dataclass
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
    _translation_slices,
    build_fixed_alignment_cache,
    build_masked_image_for_ta_tensor,
    diff_record_min_max,
    list_images,
    read_gray,
    run_ta_patch_alignment_totalMask_tensor,
)


DEFAULT_TOTAL_FOLDER = r"D:\yveFan\260517_connectionAnalysis\260513_XHJ_re_svm_v2_orb_ref_aligned_py"
DEFAULT_SAVE_FOLDER = r"D:\yveFan\260517_connectionAnalysis\260513_XHJ_re_svm_v2_multi_ref_ta_diff_py"


@dataclass
class SingleRefDiffResult:
    diff_record: np.ndarray
    translation_list: List[Tuple[int, int]]
    coords: List[Tuple[int, int]]
    record_list: List[dict]
    ta_profile: dict
    ta_ct: float
    diff_ct: float


@dataclass
class ConnectedFilterResult:
    opened_diff: np.ndarray
    area_diff: np.ndarray
    length_diff: np.ndarray
    prediction: np.ndarray
    stats: np.ndarray
    centroids: np.ndarray
    kept_area_labels: List[int]
    kept_length_labels: List[int]


@dataclass
class MultiRefDiffResult:
    combined_diff: np.ndarray
    prediction: np.ndarray
    single_results: List[SingleRefDiffResult]
    connected_result: ConnectedFilterResult
    fixed_cache_ct: float
    total_ct: float


def _device_from_gpu_id(gpu_id: Optional[int]) -> torch.device:
    if gpu_id is None:
        return _resolve_device(None)
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def _save_u8(path: str, image: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.clip(image, 0, 255).astype(np.uint8))


def _save_txt_pairs(path: str, values: List[Tuple[int, int]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.asarray(values, dtype=np.int32).reshape(-1, 2)
    np.savetxt(path, arr, fmt="%d")


def _save_stats(path: str, stats: np.ndarray, centroids: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "left", "top", "width", "height", "area", "centroid_x", "centroid_y"])
        for label in range(stats.shape[0]):
            left, top, width, height, area = stats[label].tolist()
            cx, cy = centroids[label].tolist()
            writer.writerow([label, left, top, width, height, area, f"{cx:.8f}", f"{cy:.8f}"])


def build_threshold_diff_record_from_translations(
        fixed_image: np.ndarray,
        moving_align_image: np.ndarray,
        translation_list: List[Tuple[int, int]],
        coords: List[Tuple[int, int]],
        patch_size: int,
        threshold: float,
        fixed_mask: Optional[np.ndarray] = None,
        moving_align_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
    """
    Build one binary diff_record in fixed/tar coordinates from TA translations.

    cv2.threshold semantics are used: diff > threshold becomes 255, otherwise 0.
    Overlapping patch writes are merged by OR/max.
    """
    assert fixed_image.ndim == 2, "fixed_image must be a 2D grayscale image"
    assert moving_align_image.ndim == 2, "moving_align_image must be a 2D grayscale image"
    assert fixed_image.shape == moving_align_image.shape, "moving_align_image must match fixed_image shape"
    assert len(translation_list) == len(coords), "translation_list and coords must have the same length"

    fixed_mask_bool = _as_valid_mask(fixed_mask, fixed_image.shape, "fixed_mask")
    moving_mask_bool = _as_valid_mask(
        moving_align_mask,
        moving_align_image.shape,
        "moving_align_mask",
    )

    diff_record = np.zeros(fixed_image.shape, dtype=np.uint8)

    for i, (y, x) in enumerate(coords):
        tx, ty = translation_list[i]
        slices = _translation_slices((patch_size, patch_size), tx, ty)
        if slices is None:
            continue

        src_y, src_x, dst_y, dst_x = slices
        fixed_patch = fixed_image[y:y + patch_size, x:x + patch_size]
        moving_patch = moving_align_image[y:y + patch_size, x:x + patch_size]

        fixed_sub = fixed_patch[dst_y, dst_x].astype(np.float32)
        moving_sub = moving_patch[src_y, src_x].astype(np.float32)
        diff_sub = np.abs(fixed_sub - moving_sub)
        _, binary_sub = cv2.threshold(diff_sub, threshold, 255, cv2.THRESH_BINARY)
        binary_sub = binary_sub.astype(np.uint8)

        valid_mask = np.ones(binary_sub.shape, dtype=bool)
        if fixed_mask_bool is not None:
            fixed_mask_patch = fixed_mask_bool[y:y + patch_size, x:x + patch_size]
            valid_mask &= fixed_mask_patch[dst_y, dst_x]
        if moving_mask_bool is not None:
            moving_mask_patch = moving_mask_bool[y:y + patch_size, x:x + patch_size]
            valid_mask &= moving_mask_patch[src_y, src_x]

        roi_sub = diff_record[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
        roi_sub[valid_mask] = np.maximum(roi_sub[valid_mask], binary_sub[valid_mask])

    return diff_record


def run_single_ref_aligned_diff(
        tar: np.ndarray,
        tar_mask: np.ndarray,
        ref_aligned: np.ndarray,
        ref_aligned_mask: np.ndarray,
        patch_size: int,
        overlap: int,
        edge_width: int,
        threshold: float,
        device: torch.device,
        fixed_alignment_cache=None,
        is_debug: bool = False,
    ) -> SingleRefDiffResult:
    """
    Run TA and binary patch diff for one ref_aligned image.

    tar is fixed; ref_aligned is moving and already coarse-aligned to tar coords.
    """
    tar_mask_bool = _as_valid_mask(tar_mask, tar.shape, "tar_mask")
    ref_mask_bool = _as_valid_mask(ref_aligned_mask, ref_aligned.shape, "ref_aligned_mask")

    _sync_device(device)
    fixed_align_tensor = None
    if fixed_alignment_cache is None:
        fixed_raw_tensor = torch.from_numpy(tar).to(device=device, dtype=torch.float32)
        fixed_mask_tensor = _torch_from_bool_mask(tar_mask_bool, tar.shape, device)
        fixed_align_tensor = build_masked_image_for_ta_tensor(
            fixed_raw_tensor,
            fixed_mask_tensor,
            device,
        )
    moving_tensor = torch.from_numpy(ref_aligned).to(device=device, dtype=torch.float32)
    moving_mask_tensor = _torch_from_bool_mask(ref_mask_bool, ref_aligned.shape, device)

    _sync_device(device)
    ta_start = time.perf_counter()
    translation_list, _tmp_ct_list, record_list, coords, ta_profile = (
        run_ta_patch_alignment_totalMask_tensor(
            tar_align_tensor=moving_tensor,
            tar_align_mask_tensor=moving_mask_tensor,
            ref_align_tensor=fixed_align_tensor,
            fixed_alignment_cache=fixed_alignment_cache,
            patch_size=patch_size,
            overlap=overlap,
            device=device,
            edge_width=edge_width,
            is_debug=is_debug,
            return_profile=True,
        )
    )
    _sync_device(device)
    ta_ct = (time.perf_counter() - ta_start) * 1000

    diff_start = time.perf_counter()
    diff_record = build_threshold_diff_record_from_translations(
        fixed_image=tar,
        moving_align_image=ref_aligned,
        translation_list=translation_list,
        coords=coords,
        patch_size=patch_size,
        threshold=threshold,
        fixed_mask=tar_mask_bool,
        moving_align_mask=ref_mask_bool,
    )
    diff_ct = (time.perf_counter() - diff_start) * 1000

    return SingleRefDiffResult(
        diff_record=diff_record,
        translation_list=translation_list,
        coords=coords,
        record_list=record_list,
        ta_profile=ta_profile,
        ta_ct=ta_ct,
        diff_ct=diff_ct,
    )


def filter_connected_components(
        combined_diff: np.ndarray,
        open_kernel: int,
        area_thres: int,
        length_thres: int,
        connectivity: int = 8,
    ) -> ConnectedFilterResult:
    """
    Morphological open + connected-component filtering.

    length is defined as max(component_width, component_height), which comes
    directly from cv2.connectedComponentsWithStats.
    """
    assert combined_diff.ndim == 2, "combined_diff must be a 2D binary image"
    combined_u8 = np.where(combined_diff > 0, 255, 0).astype(np.uint8)

    if open_kernel and open_kernel > 1:
        kernel = np.ones((open_kernel, open_kernel), dtype=np.uint8)
        opened_diff = cv2.morphologyEx(combined_u8, cv2.MORPH_OPEN, kernel)
    else:
        opened_diff = combined_u8

    _num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        opened_diff,
        connectivity=connectivity,
    )

    area_diff = np.zeros_like(opened_diff, dtype=np.uint8)
    length_diff = np.zeros_like(opened_diff, dtype=np.uint8)
    kept_area_labels = []
    kept_length_labels = []

    for label in range(1, stats.shape[0]):
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        length = max(width, height)

        if area > area_thres:
            area_diff[labels == label] = 255
            kept_area_labels.append(label)
        if length > length_thres:
            length_diff[labels == label] = 255
            kept_length_labels.append(label)

    prediction = cv2.bitwise_or(area_diff, length_diff)

    return ConnectedFilterResult(
        opened_diff=opened_diff,
        area_diff=area_diff,
        length_diff=length_diff,
        prediction=prediction,
        stats=stats,
        centroids=centroids,
        kept_area_labels=kept_area_labels,
        kept_length_labels=kept_length_labels,
    )


def run_multi_ref_aligned_diff(
        tar: np.ndarray,
        tar_mask: np.ndarray,
        ref_aligned_list: List[np.ndarray],
        ref_aligned_mask_list: List[np.ndarray],
        patch_size: int,
        overlap: int,
        edge_width: int,
        threshold: float,
        open_kernel: int,
        area_thres: int,
        length_thres: int,
        device: torch.device,
        is_debug: bool = False,
    ) -> MultiRefDiffResult:
    assert len(ref_aligned_list) == len(ref_aligned_mask_list), (
        "ref_aligned_list and ref_aligned_mask_list must have the same length"
    )
    assert len(ref_aligned_list) > 0, "at least one ref_aligned image is required"

    start = time.perf_counter()
    _sync_device(device)
    cache_start = time.perf_counter()
    fixed_alignment_cache = build_fixed_alignment_cache(
        fixed_image=tar,
        fixed_mask=tar_mask,
        patch_size=patch_size,
        overlap=overlap,
        device=device,
        edge_width=edge_width,
    )
    _sync_device(device)
    fixed_cache_ct = (time.perf_counter() - cache_start) * 1000

    single_results = []
    diff_records = []

    for ref_aligned, ref_aligned_mask in zip(ref_aligned_list, ref_aligned_mask_list):
        single = run_single_ref_aligned_diff(
            tar=tar,
            tar_mask=tar_mask,
            ref_aligned=ref_aligned,
            ref_aligned_mask=ref_aligned_mask,
            patch_size=patch_size,
            overlap=overlap,
            edge_width=edge_width,
            threshold=threshold,
            device=device,
            fixed_alignment_cache=fixed_alignment_cache,
            is_debug=is_debug,
        )
        single_results.append(single)
        diff_records.append(single.diff_record)

    combined_diff = diff_records[0].copy()
    for diff_record in diff_records[1:]:
        combined_diff = cv2.bitwise_and(combined_diff, diff_record)

    connected_result = filter_connected_components(
        combined_diff=combined_diff,
        open_kernel=open_kernel,
        area_thres=area_thres,
        length_thres=length_thres,
    )
    total_ct = (time.perf_counter() - start) * 1000

    return MultiRefDiffResult(
        combined_diff=combined_diff,
        prediction=connected_result.prediction,
        single_results=single_results,
        connected_result=connected_result,
        fixed_cache_ct=fixed_cache_ct,
        total_ct=total_ct,
    )


def _read_sample(sample_dir: str):
    tar_names = list_images(os.path.join(sample_dir, "tar"))
    tar_mask_names = list_images(os.path.join(sample_dir, "tar_mask"))
    ref_names = list_images(os.path.join(sample_dir, "ref_aligned"))
    ref_mask_names = list_images(os.path.join(sample_dir, "ref_aligned_mask"))

    if len(tar_names) != 1:
        raise ValueError(f"{sample_dir}: expected exactly one tar image, got {len(tar_names)}")
    if len(tar_mask_names) != 1:
        raise ValueError(f"{sample_dir}: expected exactly one tar_mask image, got {len(tar_mask_names)}")
    if not ref_names:
        raise ValueError(f"{sample_dir}: missing ref_aligned images")

    ref_mask_by_stem = {os.path.splitext(name)[0]: name for name in ref_mask_names}
    missing_masks = [
        name for name in ref_names
        if os.path.splitext(name)[0] not in ref_mask_by_stem
    ]
    if missing_masks:
        raise ValueError(f"{sample_dir}: missing ref_aligned_mask for {missing_masks}")

    tar = read_gray(os.path.join(sample_dir, "tar", tar_names[0]), "tar")
    tar_mask = read_gray(os.path.join(sample_dir, "tar_mask", tar_mask_names[0]), "tar_mask")

    ref_aligned_list = []
    ref_mask_list = []
    ref_ids = []
    for ref_name in ref_names:
        ref_id = os.path.splitext(ref_name)[0]
        ref_ids.append(ref_id)
        ref_aligned_list.append(
            read_gray(os.path.join(sample_dir, "ref_aligned", ref_name), "ref_aligned")
        )
        ref_mask_list.append(
            read_gray(
                os.path.join(sample_dir, "ref_aligned_mask", ref_mask_by_stem[ref_id]),
                "ref_aligned_mask",
            )
        )

    return tar, tar_mask, ref_aligned_list, ref_mask_list, ref_ids


def process_multi_ref_total_folder(
        total_folder: str,
        save_folder: str,
        gpu_id: Optional[int],
        patch_size: int,
        overlap: int,
        edge_width: int,
        threshold: float,
        open_kernel: int,
        area_thres: int,
        length_thres: int,
        max_views: Optional[int] = None,
        max_samples_per_view: Optional[int] = None,
        is_debug: bool = False,
    ) -> List[dict]:
    device = _device_from_gpu_id(gpu_id)
    os.makedirs(save_folder, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    view_names = [
        name
        for name in os.listdir(total_folder)
        if os.path.isdir(os.path.join(total_folder, name))
    ]
    view_names.sort()
    if max_views is not None:
        view_names = view_names[:max_views]

    rows = []

    for view in tqdm(view_names, desc="views"):
        view_dir = os.path.join(total_folder, view)
        sample_names = [
            name
            for name in os.listdir(view_dir)
            if os.path.isdir(os.path.join(view_dir, name))
        ]
        sample_names.sort()
        if max_samples_per_view is not None:
            sample_names = sample_names[:max_samples_per_view]

        for sample_name in tqdm(sample_names, desc=view, leave=False):
            sample_dir = os.path.join(view_dir, sample_name)
            item_save_dir = os.path.join(save_folder, view, sample_name)
            row = {
                "view": view,
                "sample": sample_name,
                "status": "ok",
                "message": "",
                "ref_count": "",
                "fixed_cache_ct": "",
                "total_ct": "",
                "combined_nonzero": "",
                "prediction_nonzero": "",
                "component_count": "",
                "kept_area_count": "",
                "kept_length_count": "",
            }

            try:
                tar, tar_mask, refs, ref_masks, ref_ids = _read_sample(sample_dir)
                result = run_multi_ref_aligned_diff(
                    tar=tar,
                    tar_mask=tar_mask,
                    ref_aligned_list=refs,
                    ref_aligned_mask_list=ref_masks,
                    patch_size=patch_size,
                    overlap=overlap,
                    edge_width=edge_width,
                    threshold=threshold,
                    open_kernel=open_kernel,
                    area_thres=area_thres,
                    length_thres=length_thres,
                    device=device,
                    is_debug=is_debug,
                )

                _save_u8(os.path.join(item_save_dir, "combined_diff.png"), result.combined_diff)
                _save_u8(os.path.join(item_save_dir, "opened_diff.png"), result.connected_result.opened_diff)
                _save_u8(os.path.join(item_save_dir, "area_diff.png"), result.connected_result.area_diff)
                _save_u8(os.path.join(item_save_dir, "length_diff.png"), result.connected_result.length_diff)
                _save_u8(os.path.join(item_save_dir, "prediction.png"), result.prediction)
                _save_stats(
                    os.path.join(item_save_dir, "connected_components.csv"),
                    result.connected_result.stats,
                    result.connected_result.centroids,
                )

                for ref_id, single in zip(ref_ids, result.single_results):
                    ref_dir = os.path.join(item_save_dir, "single_ref", ref_id)
                    _save_u8(os.path.join(ref_dir, "diff_record.png"), single.diff_record)
                    _save_txt_pairs(os.path.join(ref_dir, "txty.txt"), single.translation_list)
                    _save_txt_pairs(os.path.join(ref_dir, "coords.txt"), single.coords)

                combined_min, combined_max = diff_record_min_max(result.combined_diff)
                row.update({
                    "ref_count": len(ref_ids),
                    "fixed_cache_ct": f"{result.fixed_cache_ct:.2f}",
                    "total_ct": f"{result.total_ct:.2f}",
                    "combined_nonzero": int(cv2.countNonZero(result.combined_diff)),
                    "prediction_nonzero": int(cv2.countNonZero(result.prediction)),
                    "component_count": int(result.connected_result.stats.shape[0] - 1),
                    "kept_area_count": len(result.connected_result.kept_area_labels),
                    "kept_length_count": len(result.connected_result.kept_length_labels),
                    "combined_min": f"{combined_min:.2f}",
                    "combined_max": f"{combined_max:.2f}",
                })

            except Exception as exc:
                row["status"] = "failed"
                row["message"] = str(exc)
                tqdm.write(f"{view}/{sample_name}: failed: {exc}")

            rows.append(row)

    summary_path = os.path.join(save_folder, "summary.csv")
    fieldnames = [
        "view",
        "sample",
        "status",
        "message",
        "ref_count",
        "fixed_cache_ct",
        "total_ct",
        "combined_nonzero",
        "prediction_nonzero",
        "component_count",
        "kept_area_count",
        "kept_length_count",
        "combined_min",
        "combined_max",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved summary: {summary_path}")
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run multi-ref TA diff from step-0 ref_aligned total_folder."
    )
    parser.add_argument("--total-folder", default=DEFAULT_TOTAL_FOLDER)
    parser.add_argument("--save-folder", default=DEFAULT_SAVE_FOLDER)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=16)
    parser.add_argument("--edge-width", type=int, default=7)
    parser.add_argument("--threshold", type=float, default=128.0)
    parser.add_argument("--open-kernel", type=int, default=3)
    parser.add_argument("--area-thres", type=int, default=25)
    parser.add_argument("--length-thres", type=int, default=25)
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--max-samples-per-view", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_multi_ref_total_folder(
        total_folder=args.total_folder,
        save_folder=args.save_folder,
        gpu_id=args.gpu_id,
        patch_size=args.patch_size,
        overlap=args.overlap,
        edge_width=args.edge_width,
        threshold=args.threshold,
        open_kernel=args.open_kernel,
        area_thres=args.area_thres,
        length_thres=args.length_thres,
        max_views=args.max_views,
        max_samples_per_view=args.max_samples_per_view,
        is_debug=args.debug,
    )
