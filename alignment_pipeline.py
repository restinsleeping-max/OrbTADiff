import csv
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from locate_circuit import orb_one_shot_align_patches
from patch_orb_tools import (
    align_patches_affine_tensor_ct_totalMask,
    extract_patches_by_coords,
    split_into_patches_tenosr,
)
from T_utils import preprocess_template_tensor_v0


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass
class DiffRecordPipelineResult:
    diff_record: object
    diff_record_tensor: Optional[torch.Tensor]
    tar_aligned_patches: List[np.ndarray]
    tmp_ct_list: List[float]
    record_list: List[dict]
    coords: List[Tuple[int, int]]
    global_affine_matrix: np.ndarray
    translation_list: List[Tuple[int, int]]
    matrix_list: List[np.ndarray]
    tar_align: np.ndarray
    tar_align_mask: np.ndarray
    orb_ct: float
    ta_ct: float
    diff_ct: float
    diff_tensor_ct: float
    total_ct: float
    ta_profile: dict


@dataclass
class RefAlignmentCache:
    ref_mask_bool: Optional[np.ndarray]
    ref_masked: np.ndarray
    ref_raw_tensor: torch.Tensor
    ref_align_tensor: torch.Tensor
    ref_mask_tensor: Optional[torch.Tensor]
    ref_tensor: torch.Tensor
    ref_patches: List[torch.Tensor]
    coords: List[Tuple[int, int]]
    template_cache: List[object]
    patch_size: int
    overlap: int
    edge_width: int
    device: torch.device


# Backward-compatible alias with the current TA semantics: this cache stores
# fixed/template-side tensors, patches, and template preprocessing.
FixedAlignmentCache = RefAlignmentCache


def _resolve_device(device: Optional[torch.device]) -> torch.device:
    if device is None:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return device


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _as_valid_mask(mask: Optional[np.ndarray], shape: Tuple[int, int], name: str) -> Optional[np.ndarray]:
    if mask is None:
        return None
    assert mask.ndim == 2, f"{name} must be a 2D grayscale array"
    assert mask.shape == shape, f"{name} shape must be {shape}, got {mask.shape}"
    if mask.dtype == np.bool_:
        return mask
    return mask > 0


def _assert_gray_image(image: np.ndarray, name: str) -> None:
    assert image is not None, f"{name} is None"
    assert image.ndim == 2, f"{name} must be a 2D grayscale array"


def build_masked_image_for_ta(image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Build the mean-centered masked image used by the totalMask TA stage.
    """
    _assert_gray_image(image, "image")
    image_center = image.astype(np.float32, copy=True)
    image_center -= np.mean(image_center)
    if mask is None:
        return image_center

    valid_mask = _as_valid_mask(mask, image.shape, "mask")
    image_center *= valid_mask
    return image_center


def _assert_2d_tensor(tensor: torch.Tensor, name: str) -> None:
    assert isinstance(tensor, torch.Tensor), f"{name} must be a torch.Tensor"
    assert tensor.ndim == 2, f"{name} must be a 2D tensor"


def _ensure_float_tensor(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.device != device or tensor.dtype != torch.float32:
        return tensor.to(device=device, dtype=torch.float32)
    return tensor


def _ensure_bool_tensor(
        mask: Optional[torch.Tensor],
        shape: Tuple[int, int],
        device: torch.device,
        name: str,
    ) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    _assert_2d_tensor(mask, name)
    assert tuple(mask.shape) == shape, f"{name} shape must be {shape}, got {tuple(mask.shape)}"
    if mask.device != device or mask.dtype != torch.bool:
        return mask.to(device=device, dtype=torch.bool)
    return mask


def build_masked_image_for_ta_tensor(
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
    """
    Tensor version of build_masked_image_for_ta. Keeps TA preprocessing on device.
    """
    _assert_2d_tensor(image, "image")
    target_device = device if device is not None else image.device
    image_center = _ensure_float_tensor(image, target_device)
    image_center = image_center - image_center.mean()
    if mask is None:
        return image_center

    valid_mask = _ensure_bool_tensor(mask, tuple(image.shape), target_device, "mask")
    return image_center * valid_mask


def compute_orb_global_alignment(
        ref_image: np.ndarray,
        tar_image: np.ndarray,
        ref_mask: Optional[np.ndarray] = None,
        tar_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
    """
    Compute only the global ORB alignment matrix from tar_image to ref_image.

    Returns:
        A 2x3 cv2.warpAffine matrix.
    """
    _assert_gray_image(ref_image, "ref_image")
    _assert_gray_image(tar_image, "tar_image")
    ref_mask_bool = _as_valid_mask(ref_mask, ref_image.shape, "ref_mask")
    tar_mask_bool = _as_valid_mask(tar_mask, tar_image.shape, "tar_mask")

    if ref_mask_bool is not None and tar_mask_bool is not None:
        ref_for_orb = np.where(ref_mask_bool, ref_image, 0)
        tar_for_orb = np.where(tar_mask_bool, tar_image, 0)
    else:
        ref_for_orb = ref_image
        tar_for_orb = tar_image

    global_affine_matrix_3 = orb_one_shot_align_patches(tar_for_orb, ref_for_orb)
    return np.asarray(global_affine_matrix_3[:2], dtype=np.float32)


def warp_image_and_mask_to_ref(
        tar_image: np.ndarray,
        tar_mask: Optional[np.ndarray],
        global_affine_matrix: np.ndarray,
        ref_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply the global ORB matrix to tar_image and tar_mask in ref coordinates.
    """
    _assert_gray_image(tar_image, "tar_image")
    assert len(ref_shape) == 2, "ref_shape must be (H, W)"
    matrix = np.asarray(global_affine_matrix, dtype=np.float32)
    assert matrix.shape == (2, 3), "global_affine_matrix must be 2x3"

    out_h, out_w = ref_shape
    tar_align = cv2.warpAffine(
        tar_image,
        matrix,
        (out_w, out_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    if tar_mask is not None:
        tar_mask_bool = _as_valid_mask(tar_mask, tar_image.shape, "tar_mask")
        tar_mask_for_warp = tar_mask_bool.astype(np.uint8) * 255
    else:
        tar_mask_for_warp = np.ones(tar_image.shape, dtype=np.uint8) * 255

    tar_align_mask = cv2.warpAffine(
        tar_mask_for_warp,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return tar_align, tar_align_mask


def _translations_to_matrices(translations: List[Tuple[int, int]]) -> List[np.ndarray]:
    return [
        np.array(
            [
                [1.0, 0.0, float(tx)],
                [0.0, 1.0, float(ty)],
            ],
            dtype=np.float32,
        )
        for tx, ty in translations
    ]


def _translate_patch_by_slice(patch: np.ndarray, tx: int, ty: int, fill_value=0) -> np.ndarray:
    h, w = patch.shape[:2]
    out = np.full_like(patch, fill_value)

    slices = _translation_slices((h, w), tx, ty)
    if slices is None:
        return out

    src_y, src_x, dst_y, dst_x = slices
    out[dst_y, dst_x] = patch[src_y, src_x]
    return out


def _translation_slices(shape: Tuple[int, int], tx: int, ty: int):
    h, w = shape
    src_x0 = max(0, -tx)
    src_x1 = min(w, w - tx)
    dst_x0 = max(0, tx)
    dst_x1 = min(w, w + tx)
    src_y0 = max(0, -ty)
    src_y1 = min(h, h - ty)
    dst_y0 = max(0, ty)
    dst_y1 = min(h, h + ty)

    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return None

    return (
        slice(src_y0, src_y1),
        slice(src_x0, src_x1),
        slice(dst_y0, dst_y1),
        slice(dst_x0, dst_x1),
    )


def _translation_valid_mask(shape: Tuple[int, int], tx: int, ty: int) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)

    dst_x0 = max(0, tx)
    dst_x1 = min(w, w + tx)
    dst_y0 = max(0, ty)
    dst_y1 = min(h, h + ty)

    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return mask

    mask[dst_y0:dst_y1, dst_x0:dst_x1] = True
    return mask


def _torch_from_bool_mask(mask: Optional[np.ndarray], shape: Tuple[int, int], device: torch.device):
    if mask is None:
        return None
    mask_bool = _as_valid_mask(mask, shape, "mask")
    return torch.from_numpy(mask_bool).to(device=device, dtype=torch.bool)


def build_ref_alignment_cache(
        ref_image: np.ndarray,
        ref_mask: Optional[np.ndarray],
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
    ) -> RefAlignmentCache:
    """
    Precompute view-level reference tensors, patches, coords, and template cache.
    """
    _assert_gray_image(ref_image, "ref_image")
    assert 0 <= overlap < patch_size, "overlap must be smaller than patch_size"
    assert 0 < patch_size <= ref_image.shape[0] and patch_size <= ref_image.shape[1], (
        "patch_size must not exceed image height or width"
    )

    device = _resolve_device(device)
    ref_mask_bool = _as_valid_mask(ref_mask, ref_image.shape, "ref_mask")
    ref_masked = build_masked_image_for_ta(ref_image, ref_mask_bool)
    ref_raw_tensor = torch.from_numpy(ref_image).to(device=device, dtype=torch.float32)
    ref_mask_tensor = _torch_from_bool_mask(ref_mask_bool, ref_image.shape, device)
    ref_align_tensor = build_masked_image_for_ta_tensor(ref_raw_tensor, ref_mask_tensor, device)
    ref_tensor = ref_align_tensor
    ref_patches, coords = split_into_patches_tenosr(ref_align_tensor, patch_size, overlap)
    template_cache = [
        preprocess_template_tensor_v0(ref_patch, device, edge_width)
        for ref_patch in ref_patches
    ]

    return RefAlignmentCache(
        ref_mask_bool=ref_mask_bool,
        ref_masked=ref_masked,
        ref_raw_tensor=ref_raw_tensor,
        ref_align_tensor=ref_align_tensor,
        ref_mask_tensor=ref_mask_tensor,
        ref_tensor=ref_tensor,
        ref_patches=ref_patches,
        coords=coords,
        template_cache=template_cache,
        patch_size=patch_size,
        overlap=overlap,
        edge_width=edge_width,
        device=device,
    )


def build_fixed_alignment_cache(
        fixed_image: np.ndarray,
        fixed_mask: Optional[np.ndarray],
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
    ) -> FixedAlignmentCache:
    """
    Precompute fixed/template-side tensors, patches, and template cache.

    This is the preferred name for new code. It delegates to the historical
    build_ref_alignment_cache implementation to keep existing callers stable.
    """
    return build_ref_alignment_cache(
        ref_image=fixed_image,
        ref_mask=fixed_mask,
        patch_size=patch_size,
        overlap=overlap,
        device=device,
        edge_width=edge_width,
    )


def run_ta_patch_alignment_totalMask_tensor(
        tar_align_tensor: torch.Tensor,
        tar_align_mask_tensor: Optional[torch.Tensor] = None,
        ref_align_tensor: Optional[torch.Tensor] = None,
        ref_alignment_cache: Optional[RefAlignmentCache] = None,
        fixed_alignment_cache: Optional[FixedAlignmentCache] = None,
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
        is_debug: bool = False,
        return_profile: bool = False,
    ):
    """
    Tensor-only second-stage totalMask patch alignment.

    Inputs are already in the fixed/template coordinate system. New code should
    prefer fixed_alignment_cache; ref_alignment_cache is kept for compatibility.
    """
    _assert_2d_tensor(tar_align_tensor, "tar_align_tensor")
    assert 0 <= overlap < patch_size, "overlap must be smaller than patch_size"
    assert 0 < patch_size <= tar_align_tensor.shape[0] and patch_size <= tar_align_tensor.shape[1], (
        "patch_size must not exceed image height or width"
    )

    device = _resolve_device(device if device is not None else tar_align_tensor.device)
    ta_profile = {}
    shape = tuple(tar_align_tensor.shape)

    if fixed_alignment_cache is not None:
        assert ref_alignment_cache is None, (
            "Use only one of fixed_alignment_cache or ref_alignment_cache"
        )
        ref_alignment_cache = fixed_alignment_cache

    if ref_alignment_cache is not None:
        assert ref_alignment_cache.patch_size == patch_size, "ref_alignment_cache patch_size mismatch"
        assert ref_alignment_cache.overlap == overlap, "ref_alignment_cache overlap mismatch"
        assert ref_alignment_cache.edge_width == edge_width, "ref_alignment_cache edge_width mismatch"
        assert ref_alignment_cache.device == device, "ref_alignment_cache device mismatch"
        assert tuple(ref_alignment_cache.ref_align_tensor.shape) == shape, (
            "ref_alignment_cache ref shape mismatch"
        )
    else:
        assert ref_align_tensor is not None, "ref_align_tensor is required when ref_alignment_cache is None"
        _assert_2d_tensor(ref_align_tensor, "ref_align_tensor")
        assert tuple(ref_align_tensor.shape) == shape, "ref_align_tensor and tar_align_tensor shapes must match"

    _sync_device(device)
    start = time.perf_counter()
    tar_align_tensor = _ensure_float_tensor(tar_align_tensor, device)
    tar_align_mask_tensor = _ensure_bool_tensor(tar_align_mask_tensor, shape, device, "tar_align_mask_tensor")
    if ref_alignment_cache is None:
        ref_align_tensor = _ensure_float_tensor(ref_align_tensor, device)
    _sync_device(device)
    ta_profile["ta_tensor_ct"] = (time.perf_counter() - start) * 1000

    _sync_device(device)
    start = time.perf_counter()
    tar_align_masked = build_masked_image_for_ta_tensor(tar_align_tensor, tar_align_mask_tensor, device)
    _sync_device(device)
    ta_profile["ta_masked_ct"] = (time.perf_counter() - start) * 1000

    _sync_device(device)
    start = time.perf_counter()
    if ref_alignment_cache is not None:
        coords = ref_alignment_cache.coords
        tar_align_patches = extract_patches_by_coords(tar_align_masked, patch_size, coords)
        ref_patches = ref_alignment_cache.ref_patches
        template_cache = ref_alignment_cache.template_cache
    else:
        tar_align_patches, coords = split_into_patches_tenosr(tar_align_masked, patch_size, overlap)
        ref_patches = extract_patches_by_coords(ref_align_tensor, patch_size, coords)
        template_cache = None
    _sync_device(device)
    ta_profile["ta_split_ct"] = (time.perf_counter() - start) * 1000

    _sync_device(device)
    start = time.perf_counter()
    translation_list, tmp_ct_list, record_list = align_patches_affine_tensor_ct_totalMask(
        tar_align_patches,
        ref_patches,
        device,
        is_debug,
        edge_width,
        ref_cache=template_cache,
    )
    _sync_device(device)
    ta_profile["ta_align_ct"] = (time.perf_counter() - start) * 1000

    if tmp_ct_list:
        patch_ct = np.asarray(tmp_ct_list, dtype=np.float32) * 1000
        ta_profile["ta_patch_mean_ct"] = float(patch_ct.mean())
        ta_profile["ta_patch_min_ct"] = float(patch_ct.min())
        ta_profile["ta_patch_max_ct"] = float(patch_ct.max())
    else:
        ta_profile["ta_patch_mean_ct"] = 0.0
        ta_profile["ta_patch_min_ct"] = 0.0
        ta_profile["ta_patch_max_ct"] = 0.0
    ta_profile["ta_patch_count"] = len(tmp_ct_list)

    if return_profile:
        return translation_list, tmp_ct_list, record_list, coords, ta_profile
    return translation_list, tmp_ct_list, record_list, coords


def run_ta_patch_alignment_totalMask(
        ref_image: np.ndarray,
        tar_align: np.ndarray,
        ref_mask: Optional[np.ndarray] = None,
        tar_align_mask: Optional[np.ndarray] = None,
        ref_masked: Optional[np.ndarray] = None,
        ref_alignment_cache: Optional[RefAlignmentCache] = None,
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
        is_debug: bool = False,
        return_profile: bool = False,
    ):
    """
    Run only the second-stage totalMask patch alignment.

    Inputs are already in the ref_image coordinate system; this function does
    not compute or apply ORB.
    """
    _assert_gray_image(ref_image, "ref_image")
    _assert_gray_image(tar_align, "tar_align")
    assert ref_image.shape == tar_align.shape, "tar_align must have the same shape as ref_image"
    assert 0 <= overlap < patch_size, "overlap must be smaller than patch_size"
    assert 0 < patch_size <= ref_image.shape[0] and patch_size <= ref_image.shape[1], (
        "patch_size must not exceed image height or width"
    )

    device = _resolve_device(device)
    if ref_alignment_cache is not None:
        assert ref_alignment_cache.patch_size == patch_size, "ref_alignment_cache patch_size mismatch"
        assert ref_alignment_cache.overlap == overlap, "ref_alignment_cache overlap mismatch"
        assert ref_alignment_cache.edge_width == edge_width, "ref_alignment_cache edge_width mismatch"
        assert ref_alignment_cache.device == device, "ref_alignment_cache device mismatch"
    tar_align_tensor = torch.from_numpy(tar_align).to(device=device, dtype=torch.float32)
    tar_align_mask_bool = _as_valid_mask(tar_align_mask, ref_image.shape, "tar_align_mask")
    tar_align_mask_tensor = _torch_from_bool_mask(tar_align_mask_bool, ref_image.shape, device)

    ref_align_tensor = None
    if ref_alignment_cache is None:
        ref_mask_bool = _as_valid_mask(ref_mask, ref_image.shape, "ref_mask")
        if ref_masked is not None:
            _assert_gray_image(ref_masked, "ref_masked")
            assert ref_masked.shape == ref_image.shape, "ref_masked must have the same shape as ref_image"
            ref_align_tensor = torch.from_numpy(ref_masked).to(device=device, dtype=torch.float32)
        else:
            ref_raw_tensor = torch.from_numpy(ref_image).to(device=device, dtype=torch.float32)
            ref_mask_tensor = _torch_from_bool_mask(ref_mask_bool, ref_image.shape, device)
            ref_align_tensor = build_masked_image_for_ta_tensor(ref_raw_tensor, ref_mask_tensor, device)

    return run_ta_patch_alignment_totalMask_tensor(
        tar_align_tensor=tar_align_tensor,
        tar_align_mask_tensor=tar_align_mask_tensor,
        ref_align_tensor=ref_align_tensor,
        ref_alignment_cache=ref_alignment_cache,
        patch_size=patch_size,
        overlap=overlap,
        device=device,
        edge_width=edge_width,
        is_debug=is_debug,
        return_profile=return_profile,
    )


def build_diff_record_from_aligned_patches(
        ref_image: np.ndarray,
        tar_align: np.ndarray,
        translation_list: List[Tuple[int, int]],
        coords: List[Tuple[int, int]],
        patch_size: int = 512,
        ref_mask: Optional[np.ndarray] = None,
        tar_align_mask: Optional[np.ndarray] = None,
        return_patches: bool = True,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Build full-image float32 diff_record from TA translations and patch coords.
    """
    _assert_gray_image(ref_image, "ref_image")
    _assert_gray_image(tar_align, "tar_align")
    assert ref_image.shape == tar_align.shape, "tar_align must have the same shape as ref_image"
    assert 0 < patch_size <= ref_image.shape[0] and patch_size <= ref_image.shape[1], (
        "patch_size must not exceed image height or width"
    )
    assert len(translation_list) == len(coords), "translation_list and coords must have the same length"

    ref_mask_bool = _as_valid_mask(ref_mask, ref_image.shape, "ref_mask")
    tar_align_mask_bool = _as_valid_mask(tar_align_mask, ref_image.shape, "tar_align_mask")

    diff_record = np.zeros(ref_image.shape, dtype=np.float32)
    tar_aligned_patches = []

    for i, (y, x) in enumerate(coords):
        ref_patch = ref_image[y:y + patch_size, x:x + patch_size]
        tar_patch = tar_align[y:y + patch_size, x:x + patch_size]
        ref_mask_patch = ref_mask_bool[y:y + patch_size, x:x + patch_size] if ref_mask_bool is not None else None
        tar_mask_patch = (
            tar_align_mask_bool[y:y + patch_size, x:x + patch_size]
            if tar_align_mask_bool is not None
            else None
        )

        tx, ty = translation_list[i]
        slices = _translation_slices((patch_size, patch_size), tx, ty)
        if slices is None:
            if return_patches:
                tar_aligned_patches.append(np.zeros_like(tar_patch))
            continue

        src_y, src_x, dst_y, dst_x = slices
        valid_mask = np.ones(ref_patch[dst_y, dst_x].shape, dtype=bool)
        if ref_mask_patch is not None:
            valid_mask &= ref_mask_patch[dst_y, dst_x]
        if tar_mask_patch is not None:
            valid_mask &= tar_mask_patch[src_y, src_x]

        if np.any(valid_mask):
            diff_sub = np.abs(
                ref_patch[dst_y, dst_x].astype(np.float32)
                - tar_patch[src_y, src_x].astype(np.float32)
            )
            roi_sub = diff_record[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
            np.maximum(roi_sub, diff_sub, out=diff_sub)
            roi_sub[valid_mask] = diff_sub[valid_mask]

        if return_patches:
            tar_aligned_patches.append(_translate_patch_by_slice(tar_patch, tx, ty, fill_value=0))

    return diff_record, tar_aligned_patches


# def build_diff_record_tensor_from_translations(
#         ref_tensor: torch.Tensor,
#         tar_align_tensor: torch.Tensor,
#         translation_list: List[Tuple[int, int]],
#         coords: List[Tuple[int, int]],
#         patch_size: int = 512,
#         ref_mask_tensor: Optional[torch.Tensor] = None,
#         tar_align_mask_tensor: Optional[torch.Tensor] = None,
#         device: Optional[torch.device] = None,
#         return_patches: bool = False,
#     ):
#     """
#     Build full-image diff_record from tensors that are already on the target device.
#     """
#     _assert_2d_tensor(ref_tensor, "ref_tensor")
#     _assert_2d_tensor(tar_align_tensor, "tar_align_tensor")
#     assert tuple(ref_tensor.shape) == tuple(tar_align_tensor.shape), (
#         "ref_tensor and tar_align_tensor must have the same shape"
#     )
#     assert 0 < patch_size <= ref_tensor.shape[0] and patch_size <= ref_tensor.shape[1], (
#         "patch_size must not exceed image height or width"
#     )
#     assert len(translation_list) == len(coords), "translation_list and coords must have the same length"

#     target_device = _resolve_device(device if device is not None else ref_tensor.device)
#     shape = tuple(ref_tensor.shape)
#     ref_tensor = _ensure_float_tensor(ref_tensor, target_device)
#     tar_align_tensor = _ensure_float_tensor(tar_align_tensor, target_device)
#     ref_mask_tensor = _ensure_bool_tensor(ref_mask_tensor, shape, target_device, "ref_mask_tensor")
#     tar_align_mask_tensor = _ensure_bool_tensor(
#         tar_align_mask_tensor,
#         shape,
#         target_device,
#         "tar_align_mask_tensor",
#     )

#     diff_record = torch.zeros(shape, dtype=torch.float32, device=target_device)
#     tar_aligned_patches = []

#     for i, (y, x) in enumerate(coords):
#         tx, ty = translation_list[i]
#         slices = _translation_slices((patch_size, patch_size), tx, ty)
#         tar_patch = tar_align_tensor[y:y + patch_size, x:x + patch_size]
#         if slices is None:
#             if return_patches:
#                 tar_aligned_patches.append(torch.zeros_like(tar_patch))
#             continue

#         src_y, src_x, dst_y, dst_x = slices
#         ref_sub = ref_tensor[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
#         tar_sub = tar_patch[src_y, src_x]

#         valid_mask = torch.ones_like(ref_sub, dtype=torch.bool)
#         if ref_mask_tensor is not None:
#             valid_mask &= ref_mask_tensor[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
#         if tar_align_mask_tensor is not None:
#             valid_mask &= tar_align_mask_tensor[y:y + patch_size, x:x + patch_size][src_y, src_x]

#         if torch.any(valid_mask):
#             diff_sub = torch.abs(ref_sub - tar_sub)
#             roi_sub = diff_record[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
#             roi_sub[valid_mask] = torch.maximum(roi_sub[valid_mask], diff_sub[valid_mask])

#         if return_patches:
#             aligned_patch = torch.zeros_like(tar_patch)
#             aligned_patch[dst_y, dst_x] = tar_patch[src_y, src_x]
#             tar_aligned_patches.append(aligned_patch)

#     return diff_record, tar_aligned_patches

def build_diff_record_tensor_from_translations(
        ref_tensor: torch.Tensor,
        tar_align_tensor: torch.Tensor,
        translation_list: List[Tuple[int, int]],
        coords: List[Tuple[int, int]],
        patch_size: int = 512,
        ref_mask_tensor: Optional[torch.Tensor] = None,
        tar_align_mask_tensor: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        return_patches: bool = False,
):
    """
    Build full-image diff_record from tensors that are already on the target device.
    """
    _assert_2d_tensor(ref_tensor, "ref_tensor")
    _assert_2d_tensor(tar_align_tensor, "tar_align_tensor")
    assert tuple(ref_tensor.shape) == tuple(tar_align_tensor.shape), (
        "ref_tensor and tar_align_tensor must have the same shape"
    )
    assert 0 < patch_size <= ref_tensor.shape[0] and patch_size <= ref_tensor.shape[1], (
        "patch_size must not exceed image height or width"
    )
    assert len(translation_list) == len(coords), "translation_list and coords must have the same length"

    target_device = _resolve_device(device if device is not None else ref_tensor.device)
    shape = tuple(ref_tensor.shape)
    ref_tensor = _ensure_float_tensor(ref_tensor, target_device)
    tar_align_tensor = _ensure_float_tensor(tar_align_tensor, target_device)
    ref_mask_tensor = _ensure_bool_tensor(ref_mask_tensor, shape, target_device, "ref_mask_tensor")
    tar_align_mask_tensor = _ensure_bool_tensor(
        tar_align_mask_tensor,
        shape,
        target_device,
        "tar_align_mask_tensor",
    )

    diff_record = torch.zeros(shape, dtype=torch.float32, device=target_device)
    tar_aligned_patches = []

    # new ref line, new tar line
    new_ref_line = torch.zeros(shape, dtype=torch.uint8, device=target_device)
    new_tar_line = torch.zeros(shape, dtype=torch.uint8, device=target_device)

    for i, (y, x) in enumerate(coords):
        tx, ty = translation_list[i]
        slices = _translation_slices((patch_size, patch_size), tx, ty)
        tar_patch = tar_align_tensor[y:y + patch_size, x:x + patch_size]
        if slices is None:
            if return_patches:
                tar_aligned_patches.append(torch.zeros_like(tar_patch))
            continue

        src_y, src_x, dst_y, dst_x = slices
        ref_sub = ref_tensor[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
        tar_sub = tar_patch[src_y, src_x]

        # valid_mask = torch.ones_like(ref_sub, dtype=torch.bool)
        # if ref_mask_tensor is not None:
        #     valid_mask &= ref_mask_tensor[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
        # if tar_align_mask_tensor is not None:
        #     valid_mask &= tar_align_mask_tensor[y:y + patch_size, x:x + patch_size][src_y, src_x]
        # new_ref_line[y:y + patch_size, x:x + patch_size][dst_y, dst_x]=ref_mask_tensor[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
        # new_tar_line[y:y + patch_size, x:x + patch_size][src_y, src_x]=tar_align_mask_tensor[y:y + patch_size, x:x + patch_size][src_y, src_x]

        ##260516 在已有new_line后使用new_line指示valid
        ##现在的语义是ref==fixed tar==moving，那么我们最后得到的应该是一个fixed坐标系下的差分图。
        ## 这样的话用new_ref_line指示diff的有效区域就行
        # valid_mask = torch.ones_like(ref_sub, dtype=torch.bool)
        # valid_mask&=new_ref_line[y:y + patch_size, x:x + patch_size][dst_y,dst_x]
        #反应过来了，这里的new_ref_line已经和valid_mask一个坐标系了，再用后头的dst去切片反而可能越界，还是直接用原先的写法就好
        valid_mask = torch.ones_like(ref_sub, dtype=torch.bool)
        if ref_mask_tensor is not None:
            valid_mask &= ref_mask_tensor[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
            new_ref_line[y:y + patch_size, x:x + patch_size][dst_y, dst_x] = ref_mask_tensor[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
        if tar_align_mask_tensor is not None:
            valid_mask &= tar_align_mask_tensor[y:y + patch_size, x:x + patch_size][src_y, src_x]
            new_tar_line[y:y + patch_size, x:x + patch_size][src_y, src_x] = tar_align_mask_tensor[y:y + patch_size, x:x + patch_size][src_y, src_x]

        if torch.any(valid_mask):
            diff_sub = torch.abs(ref_sub - tar_sub)
            roi_sub = diff_record[y:y + patch_size, x:x + patch_size][dst_y, dst_x]
            roi_sub[valid_mask] = torch.maximum(roi_sub[valid_mask], diff_sub[valid_mask])

        if return_patches:
            aligned_patch = torch.zeros_like(tar_patch)
            aligned_patch[dst_y, dst_x] = tar_patch[src_y, src_x]
            tar_aligned_patches.append(aligned_patch)

    return diff_record, tar_aligned_patches

def build_diff_record_tensor_from_aligned_patches(
        ref_image: np.ndarray,
        tar_align: np.ndarray,
        translation_list: List[Tuple[int, int]],
        coords: List[Tuple[int, int]],
        patch_size: int = 512,
        ref_mask: Optional[np.ndarray] = None,
        tar_align_mask: Optional[np.ndarray] = None,
        device: Optional[torch.device] = None,
        return_patches: bool = False,
    ):
    """
    Build full-image diff_record as a torch tensor using per-patch torch slicing.
    """
    _assert_gray_image(ref_image, "ref_image")
    _assert_gray_image(tar_align, "tar_align")
    assert ref_image.shape == tar_align.shape, "tar_align must have the same shape as ref_image"
    assert 0 < patch_size <= ref_image.shape[0] and patch_size <= ref_image.shape[1], (
        "patch_size must not exceed image height or width"
    )
    assert len(translation_list) == len(coords), "translation_list and coords must have the same length"

    device = _resolve_device(device)
    ref_tensor = torch.from_numpy(ref_image).to(device=device, dtype=torch.float32)
    tar_tensor = torch.from_numpy(tar_align).to(device=device, dtype=torch.float32)
    ref_mask_tensor = _torch_from_bool_mask(ref_mask, ref_image.shape, device)
    tar_mask_tensor = _torch_from_bool_mask(tar_align_mask, ref_image.shape, device)
    return build_diff_record_tensor_from_translations(
        ref_tensor=ref_tensor,
        tar_align_tensor=tar_tensor,
        translation_list=translation_list,
        coords=coords,
        patch_size=patch_size,
        ref_mask_tensor=ref_mask_tensor,
        tar_align_mask_tensor=tar_mask_tensor,
        device=device,
        return_patches=return_patches,
    )


def run_diff_record_pipeline(
        ref_image: np.ndarray,
        tar_image: np.ndarray,
        ref_mask: Optional[np.ndarray] = None,
        tar_mask: Optional[np.ndarray] = None,
        ref_masked: Optional[np.ndarray] = None,
        ref_alignment_cache: Optional[RefAlignmentCache] = None,
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
        is_debug: bool = False,
        return_patches: bool = True,
        use_torch_diff: bool = False,
        return_diff_tensor: bool = False,
        diff_tensor_device: Optional[torch.device] = None,
        output_coord: str = "ref",
    ) -> DiffRecordPipelineResult:
    """
    Production single-image pipeline: ORB -> warp -> TA -> diff_record.
    """
    _assert_gray_image(ref_image, "ref_image")
    _assert_gray_image(tar_image, "tar_image")
    assert 0 <= overlap < patch_size, "overlap must be smaller than patch_size"
    output_coord = output_coord.lower()
    assert output_coord in ("ref", "tar"), "output_coord must be 'ref' or 'tar'"
    if output_coord == "tar":
        ref_alignment_cache = None

    device = _resolve_device(device)
    if output_coord == "ref" and ref_alignment_cache is not None:
        assert ref_alignment_cache.patch_size == patch_size, "ref_alignment_cache patch_size mismatch"
        assert ref_alignment_cache.overlap == overlap, "ref_alignment_cache overlap mismatch"
        assert ref_alignment_cache.edge_width == edge_width, "ref_alignment_cache edge_width mismatch"
        assert ref_alignment_cache.device == device, "ref_alignment_cache device mismatch"
        ref_mask_bool = ref_alignment_cache.ref_mask_bool
        ref_masked_for_align = ref_alignment_cache.ref_masked
        ref_mask_for_diff = ref_mask_bool
    else:
        ref_mask_bool = _as_valid_mask(ref_mask, ref_image.shape, "ref_mask")
        if ref_masked is not None:
            _assert_gray_image(ref_masked, "ref_masked")
            assert ref_masked.shape == ref_image.shape, "ref_masked must have the same shape as ref_image"
            ref_masked_for_align = ref_masked.astype(np.float32, copy=False)
            ref_mask_for_diff = ref_mask_bool if ref_mask_bool is not None else (ref_masked_for_align != 0)
        else:
            ref_masked_for_align = None
            ref_mask_for_diff = ref_mask_bool
    tar_mask_bool = _as_valid_mask(tar_mask, tar_image.shape, "tar_mask")

    _sync_device(device)
    start = time.perf_counter()
    tar_to_ref_matrix = compute_orb_global_alignment(
        ref_image=ref_image,
        tar_image=tar_image,
        ref_mask=ref_mask_bool,
        tar_mask=tar_mask_bool,
    )
    if output_coord == "ref":
        global_affine_matrix = tar_to_ref_matrix
        fixed_image = ref_image
        fixed_mask = ref_mask_for_diff
        moving_align, moving_align_mask = warp_image_and_mask_to_ref(
            tar_image=tar_image,
            tar_mask=tar_mask_bool,
            global_affine_matrix=global_affine_matrix,
            ref_shape=ref_image.shape,
        )
    else:
        global_affine_matrix = cv2.invertAffineTransform(tar_to_ref_matrix)
        fixed_image = tar_image
        fixed_mask = tar_mask_bool
        moving_align, moving_align_mask = warp_image_and_mask_to_ref(
            tar_image=ref_image,
            tar_mask=ref_mask_bool,
            global_affine_matrix=global_affine_matrix,
            ref_shape=tar_image.shape,
        )
    _sync_device(device)
    orb_ct = (time.perf_counter() - start) * 1000

    _sync_device(device)
    start = time.perf_counter()
    ref_raw_tensor = None
    ref_align_tensor = None
    ref_mask_tensor = None
    if output_coord == "ref" and ref_alignment_cache is not None:
        ref_raw_tensor = ref_alignment_cache.ref_raw_tensor
        ref_align_tensor = ref_alignment_cache.ref_align_tensor
        ref_mask_tensor = ref_alignment_cache.ref_mask_tensor
    else:
        ref_raw_tensor = torch.from_numpy(fixed_image).to(device=device, dtype=torch.float32)
        ref_mask_tensor = _torch_from_bool_mask(fixed_mask, fixed_image.shape, device)
        if output_coord == "ref" and ref_masked_for_align is not None:
            ref_align_tensor = torch.from_numpy(ref_masked_for_align).to(device=device, dtype=torch.float32)
        else:
            ref_align_tensor = build_masked_image_for_ta_tensor(ref_raw_tensor, ref_mask_tensor, device)

    tar_align_tensor = torch.from_numpy(moving_align).to(device=device, dtype=torch.float32)
    tar_align_mask_tensor = _torch_from_bool_mask(moving_align_mask, fixed_image.shape, device)
    _sync_device(device)
    tensor_setup_ct = (time.perf_counter() - start) * 1000

    _sync_device(device)
    start = time.perf_counter()
    translation_list, tmp_ct_list, record_list, coords, ta_profile = run_ta_patch_alignment_totalMask_tensor(
        tar_align_tensor=tar_align_tensor,
        tar_align_mask_tensor=tar_align_mask_tensor,
        ref_align_tensor=ref_align_tensor,
        ref_alignment_cache=ref_alignment_cache,
        patch_size=patch_size,
        overlap=overlap,
        device=device,
        edge_width=edge_width,
        is_debug=is_debug,
        return_profile=True,
    )
    _sync_device(device)
    ta_ct = (time.perf_counter() - start) * 1000
    ta_profile["tensor_setup_ct"] = tensor_setup_ct
    ta_profile["ta_total_outer_ct"] = ta_ct
    ta_profile_sum = (
        ta_profile["ta_masked_ct"]
        + ta_profile["ta_tensor_ct"]
        + ta_profile["ta_split_ct"]
        + ta_profile["ta_align_ct"]
    )
    ta_profile["ta_profile_sum_ct"] = ta_profile_sum
    ta_profile["ta_other_ct"] = ta_ct - ta_profile_sum

    _sync_device(device)
    start = time.perf_counter()
    if use_torch_diff:
        target_device = diff_tensor_device if diff_tensor_device is not None else device
        diff_record, tar_aligned_patches = build_diff_record_tensor_from_translations(
            ref_tensor=ref_raw_tensor,
            tar_align_tensor=tar_align_tensor,
            translation_list=translation_list,
            coords=coords,
            patch_size=patch_size,
            ref_mask_tensor=ref_mask_tensor,
            tar_align_mask_tensor=tar_align_mask_tensor,
            device=target_device,
            return_patches=return_patches,
        )
    else:
        diff_record, tar_aligned_patches = build_diff_record_from_aligned_patches(
            ref_image=fixed_image,
            tar_align=moving_align,
            translation_list=translation_list,
            coords=coords,
            patch_size=patch_size,
            ref_mask=fixed_mask,
            tar_align_mask=moving_align_mask,
            return_patches=return_patches,
        )
    _sync_device(device)
    if use_torch_diff and isinstance(diff_record, torch.Tensor):
        _sync_device(diff_record.device)
    diff_ct = (time.perf_counter() - start) * 1000

    diff_record_tensor = None
    diff_tensor_ct = 0.0
    if use_torch_diff:
        diff_record_tensor = diff_record
    elif return_diff_tensor:
        _sync_device(device)
        start = time.perf_counter()
        target_device = diff_tensor_device if diff_tensor_device is not None else device
        diff_record_tensor = torch.from_numpy(diff_record).to(target_device)
        _sync_device(target_device)
        diff_tensor_ct = (time.perf_counter() - start) * 1000
    total_ct = orb_ct + tensor_setup_ct + ta_ct + diff_ct + diff_tensor_ct
    matrix_list = _translations_to_matrices(translation_list)

    return DiffRecordPipelineResult(
        diff_record=diff_record,
        diff_record_tensor=diff_record_tensor,
        tar_aligned_patches=tar_aligned_patches,
        tmp_ct_list=tmp_ct_list,
        record_list=record_list,
        coords=coords,
        global_affine_matrix=global_affine_matrix,
        translation_list=translation_list,
        matrix_list=matrix_list,
        tar_align=moving_align,
        tar_align_mask=moving_align_mask,
        orb_ct=orb_ct,
        ta_ct=ta_ct,
        diff_ct=diff_ct,
        diff_tensor_ct=diff_tensor_ct,
        total_ct=total_ct,
        ta_profile=ta_profile,
    )


def single_align_and_build_diff_record_totalMask(
        ref_image: np.ndarray,
        tar_image: np.ndarray,
        ref_mask: Optional[np.ndarray] = None,
        tar_mask: Optional[np.ndarray] = None,
        ref_masked: Optional[np.ndarray] = None,
        ref_alignment_cache: Optional[RefAlignmentCache] = None,
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
        is_debug: bool = False,
        return_patches: bool = True,
        use_torch_diff: bool = False,
        return_diff_tensor: bool = False,
        diff_tensor_device: Optional[torch.device] = None,
        output_coord: str = "ref",
    ) -> Tuple[np.ndarray, List[np.ndarray], List[float], List[dict], List[Tuple[int, int]]]:
    """
    Compatibility wrapper for existing test code.
    """
    result = run_diff_record_pipeline(
        ref_image=ref_image,
        tar_image=tar_image,
        ref_mask=ref_mask,
        tar_mask=tar_mask,
        ref_masked=ref_masked,
        ref_alignment_cache=ref_alignment_cache,
        patch_size=patch_size,
        overlap=overlap,
        device=device,
        edge_width=edge_width,
        is_debug=is_debug,
        return_patches=return_patches,
        use_torch_diff=use_torch_diff,
        return_diff_tensor=return_diff_tensor,
        diff_tensor_device=diff_tensor_device,
        output_coord=output_coord,
    )
    return (
        result.diff_record,
        result.tar_aligned_patches,
        result.tmp_ct_list,
        result.record_list,
        result.coords,
    )


def list_images(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    names = [name for name in os.listdir(folder) if name.lower().endswith(IMG_EXTS)]
    names.sort()
    return names


def read_gray(path: str, name: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"failed to read {name}: {path}")
    return image


def save_diff_png(path: str, diff_record: np.ndarray, normalize_png: bool = False) -> None:
    
    os.makedirs(os.path.dirname(path), exist_ok=True)
    diff_record = diff_record_to_numpy(diff_record)
    ##260513 标准化改成直方图均衡
    if normalize_png:
        diff_min = float(np.min(diff_record))
        diff_max = float(np.max(diff_record))
        if diff_max > diff_min:
            diff_vis = ((diff_record - diff_min) / (diff_max - diff_min) * 255.0).astype(np.uint8)
            diff_vis = cv2.equalizeHist(diff_vis)
        else:
            diff_vis = np.zeros(diff_record.shape, dtype=np.uint8)
        label_min = 0
        label_max = 255
    else:
        diff_vis = np.clip(diff_record, 0, 255).astype(np.uint8)
        label_min = float(np.min(diff_record))
        label_max = float(np.max(diff_record))

    # #260512 可视化前处理:127阈值二值化+5x5开运算
    # _, diff_vis = cv2.threshold(diff_vis, 128, 255, cv2.THRESH_BINARY)
    # # ##260513 测试一下把阈值开到200
    # # _,diff_vis=cv2.threshold(diff_vis, 200, 255, cv2.THRESH_BINARY)
    # # kernel = np.ones((5, 5), dtype=np.uint8)
    # kernel=np.ones((3,3), dtype=np.uint8)
    # diff_vis = cv2.morphologyEx(diff_vis, cv2.MORPH_OPEN, kernel)

    ##260512 临时存个！=0的txt
    non_zero_count = int(cv2.countNonZero(diff_vis))
    ##260512 在同级目录生成 txt 统计文件
    # 将 .png 后缀替换为 .txt
    txt_path = os.path.splitext(path)[0] + ".txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"non_zero_pixels: {non_zero_count}\n")
        f.write(f"label_min: {label_min:.4f}\n")
        f.write(f"label_max: {label_max:.4f}\n")

    # cv2.imwrite(path, diff_vis)
    ##260512 更新为保存热力图
    # heatmap=cv2.applyColorMap(diff_vis,colormap=cv2.COLORMAP_JET)

    # ##260512 添加colorbar
    # h = heatmap.shape[0]
    # bar_width = 36
    # label_width = 78
    # pad = 10
    # bar_gray = np.linspace(255, 0, h, dtype=np.uint8)[:, None]
    # bar_gray = np.repeat(bar_gray, bar_width, axis=1)
    # colorbar = cv2.applyColorMap(bar_gray, colormap=cv2.COLORMAP_JET)
    # label_panel = np.full((h, label_width, 3), 255, dtype=np.uint8)
    # vis_with_bar = np.concatenate([heatmap, np.full((h, pad, 3), 255, dtype=np.uint8), colorbar, label_panel], axis=1)

    # label_x = heatmap.shape[1] + pad + bar_width + 6
    # mid_value = (label_min + label_max) / 2.0
    # label_specs = [
    #     (f"{label_max:.1f}", 18),
    #     (f"{mid_value:.1f}", h // 2),
    #     (f"{label_min:.1f}", h - 8),
    # ]
    # for text, y in label_specs:
    #     cv2.putText(
    #         vis_with_bar,
    #         text,
    #         (label_x, y),
    #         cv2.FONT_HERSHEY_SIMPLEX,
    #         0.45,
    #         (0, 0, 0),
    #         1,
    #         cv2.LINE_AA,
    #     )
    # cv2.imwrite(path, vis_with_bar)

    # ##260514 关掉颜色条
    # cv2.imwrite(path, heatmap)

    ##260514 直接保存黑白图
    cv2.imwrite(path,diff_vis)


def diff_record_to_numpy(diff_record) -> np.ndarray:
    if isinstance(diff_record, torch.Tensor):
        return diff_record.detach().cpu().numpy()
    return diff_record


def diff_record_min_max(diff_record) -> Tuple[float, float]:
    if isinstance(diff_record, torch.Tensor):
        return float(diff_record.min().item()), float(diff_record.max().item())
    return float(diff_record.min()), float(diff_record.max())


def save_aligned_patches(folder: str, tar_aligned_patches: List[np.ndarray]) -> None:
    os.makedirs(folder, exist_ok=True)
    for i, patch in enumerate(tar_aligned_patches):
        if isinstance(patch, torch.Tensor):
            patch = patch.detach().cpu().numpy()
        patch = np.clip(patch, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(folder, f"patch_{i:02d}.png"), patch)


def _pick_image_name(
        names: List[str],
        preferred_name: str,
        fallback_name: Optional[str] = None,
    ) -> Optional[str]:
    """
    Pick an image from a folder while supporting both one-image-per-view and
    one-image-per-tar coarse-alignment outputs.
    """
    if preferred_name in names:
        return preferred_name
    if fallback_name is not None and fallback_name in names:
        return fallback_name

    preferred_stem = os.path.splitext(preferred_name)[0]
    stem_matches = [name for name in names if os.path.splitext(name)[0] == preferred_stem]
    if len(stem_matches) == 1:
        return stem_matches[0]

    if len(names) == 1:
        return names[0]
    return None


def run_ta_diff_record_pipeline(
        fixed_image: np.ndarray,
        moving_align_image: np.ndarray,
        fixed_mask: Optional[np.ndarray] = None,
        moving_align_mask: Optional[np.ndarray] = None,
        fixed_masked: Optional[np.ndarray] = None,
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
        is_debug: bool = False,
        return_patches: bool = True,
        use_torch_diff: bool = False,
        return_diff_tensor: bool = False,
        diff_tensor_device: Optional[torch.device] = None,
    ) -> DiffRecordPipelineResult:
    """
    TA-only postprocess pipeline.

    fixed_image is the tar-coordinate image. moving_align_image is already
    coarse-aligned into the same tar coordinate system by an external module.
    This function only runs second-stage patch translation and builds diff.
    """
    _assert_gray_image(fixed_image, "fixed_image")
    _assert_gray_image(moving_align_image, "moving_align_image")
    assert fixed_image.shape == moving_align_image.shape, (
        "moving_align_image must already be in fixed_image/tar coordinates"
    )
    assert 0 <= overlap < patch_size, "overlap must be smaller than patch_size"
    assert 0 < patch_size <= fixed_image.shape[0] and patch_size <= fixed_image.shape[1], (
        "patch_size must not exceed image height or width"
    )

    device = _resolve_device(device)
    fixed_mask_bool = _as_valid_mask(fixed_mask, fixed_image.shape, "fixed_mask")
    moving_align_mask_bool = _as_valid_mask(
        moving_align_mask,
        moving_align_image.shape,
        "moving_align_mask",
    )

    _sync_device(device)
    start = time.perf_counter()
    fixed_raw_tensor = torch.from_numpy(fixed_image).to(device=device, dtype=torch.float32)
    fixed_mask_tensor = _torch_from_bool_mask(fixed_mask_bool, fixed_image.shape, device)
    if fixed_masked is not None:
        _assert_gray_image(fixed_masked, "fixed_masked")
        assert fixed_masked.shape == fixed_image.shape, (
            "fixed_masked must have the same shape as fixed_image"
        )
        fixed_align_tensor = torch.from_numpy(fixed_masked).to(device=device, dtype=torch.float32)
    else:
        fixed_align_tensor = build_masked_image_for_ta_tensor(
            fixed_raw_tensor,
            fixed_mask_tensor,
            device,
        )

    moving_align_tensor = torch.from_numpy(moving_align_image).to(device=device, dtype=torch.float32)
    moving_align_mask_tensor = _torch_from_bool_mask(
        moving_align_mask_bool,
        moving_align_image.shape,
        device,
    )
    _sync_device(device)
    tensor_setup_ct = (time.perf_counter() - start) * 1000

    _sync_device(device)
    start = time.perf_counter()
    translation_list, tmp_ct_list, record_list, coords, ta_profile = (
        run_ta_patch_alignment_totalMask_tensor(
            tar_align_tensor=moving_align_tensor,
            tar_align_mask_tensor=moving_align_mask_tensor,
            ref_align_tensor=fixed_align_tensor,
            ref_alignment_cache=None,
            patch_size=patch_size,
            overlap=overlap,
            device=device,
            edge_width=edge_width,
            is_debug=is_debug,
            return_profile=True,
        )
    )
    _sync_device(device)
    ta_ct = (time.perf_counter() - start) * 1000
    ta_profile["tensor_setup_ct"] = tensor_setup_ct
    ta_profile["ta_total_outer_ct"] = ta_ct
    ta_profile_sum = (
        ta_profile["ta_masked_ct"]
        + ta_profile["ta_tensor_ct"]
        + ta_profile["ta_split_ct"]
        + ta_profile["ta_align_ct"]
    )
    ta_profile["ta_profile_sum_ct"] = ta_profile_sum
    ta_profile["ta_other_ct"] = ta_ct - ta_profile_sum

    _sync_device(device)
    start = time.perf_counter()
    if use_torch_diff:
        target_device = diff_tensor_device if diff_tensor_device is not None else device
        diff_record, tar_aligned_patches = build_diff_record_tensor_from_translations(
            ref_tensor=fixed_raw_tensor,
            tar_align_tensor=moving_align_tensor,
            translation_list=translation_list,
            coords=coords,
            patch_size=patch_size,
            ref_mask_tensor=fixed_mask_tensor,
            tar_align_mask_tensor=moving_align_mask_tensor,
            device=target_device,
            return_patches=return_patches,
        )
    else:
        diff_record, tar_aligned_patches = build_diff_record_from_aligned_patches(
            ref_image=fixed_image,
            tar_align=moving_align_image,
            translation_list=translation_list,
            coords=coords,
            patch_size=patch_size,
            ref_mask=fixed_mask_bool,
            tar_align_mask=moving_align_mask_bool,
            return_patches=return_patches,
        )
    _sync_device(device)
    if use_torch_diff and isinstance(diff_record, torch.Tensor):
        _sync_device(diff_record.device)
    diff_ct = (time.perf_counter() - start) * 1000

    diff_record_tensor = None
    diff_tensor_ct = 0.0
    if use_torch_diff:
        diff_record_tensor = diff_record
    elif return_diff_tensor:
        _sync_device(device)
        start = time.perf_counter()
        target_device = diff_tensor_device if diff_tensor_device is not None else device
        diff_record_tensor = torch.from_numpy(diff_record).to(target_device)
        _sync_device(target_device)
        diff_tensor_ct = (time.perf_counter() - start) * 1000

    moving_align_mask_out = (
        moving_align_mask_bool.astype(np.uint8) * 255
        if moving_align_mask_bool is not None
        else np.ones(fixed_image.shape, dtype=np.uint8) * 255
    )
    total_ct = tensor_setup_ct + ta_ct + diff_ct + diff_tensor_ct
    matrix_list = _translations_to_matrices(translation_list)

    return DiffRecordPipelineResult(
        diff_record=diff_record,
        diff_record_tensor=diff_record_tensor,
        tar_aligned_patches=tar_aligned_patches,
        tmp_ct_list=tmp_ct_list,
        record_list=record_list,
        coords=coords,
        global_affine_matrix=np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        ),
        translation_list=translation_list,
        matrix_list=matrix_list,
        tar_align=moving_align_image,
        tar_align_mask=moving_align_mask_out,
        orb_ct=0.0,
        ta_ct=ta_ct,
        diff_ct=diff_ct,
        diff_tensor_ct=diff_tensor_ct,
        total_ct=total_ct,
        ta_profile=ta_profile,
    )


def batch_build_ta_diff_record_totalMask(
        total_folder: str,
        save_folder: str,
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
        is_debug: bool = False,
        normalize_png: bool = False,
        save_png: bool = True,
        save_npy: bool = True,
        save_patches: bool = False,
        warmup_first: bool = False,
        use_torch_diff: bool = False,
        return_diff_tensor: bool = False,
        diff_tensor_device: Optional[torch.device] = None,
    ) -> List[dict]:
    """
    Batch TA-only pipeline for externally coarse-aligned data.

    Expected layout is the same as batch_build_diff_record_totalMask:
        total_folder/view/src
        total_folder/view/src_mask
        total_folder/view/tar
        total_folder/view/tar_mask

    Here tar is the fixed tar-coordinate image, and src is interpreted as the
    externally coarse-aligned moving image already warped into tar coordinates.
    If src contains one image, it is reused for every tar in the view. If src
    contains per-tar images, the tar filename/stem is used for matching.
    """
    device = _resolve_device(device)
    os.makedirs(save_folder, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    rows = []
    warmup_done = False
    sub_names = [name for name in os.listdir(total_folder) if os.path.isdir(os.path.join(total_folder, name))]
    sub_names.sort()

    metric_fields = [
        "total_ct",
        "orb_ct",
        "ta_ct",
        "diff_ct",
        "diff_tensor_ct",
        "tensor_setup_ct",
        "ta_masked_ct",
        "ta_tensor_ct",
        "ta_split_ct",
        "ta_align_ct",
        "ta_other_ct",
        "ta_patch_mean_ct",
        "ta_patch_min_ct",
        "ta_patch_max_ct",
        "ta_patch_count",
        "diff_min",
        "diff_max",
        "patch_count",
        "record_count",
        "coords_count",
    ]

    def make_row(view, tar_name="", moving_name="", status="ok", message=""):
        row = {
            "view": view,
            "tar_name": tar_name,
            "moving_name": moving_name,
            "status": status,
            "message": message,
            "output_coord": "tar",
        }
        row.update({field: "" for field in metric_fields})
        return row

    for sub in tqdm(sub_names, desc="views"):
        sub_folder = os.path.join(total_folder, sub)
        src_folder = os.path.join(sub_folder, "src")
        src_mask_folder = os.path.join(sub_folder, "src_mask")
        tar_folder = os.path.join(sub_folder, "tar")
        tar_mask_folder = os.path.join(sub_folder, "tar_mask")

        src_names = list_images(src_folder)
        src_mask_names = list_images(src_mask_folder)
        tar_names = list_images(tar_folder)
        tar_mask_names = list_images(tar_mask_folder)

        if not src_names:
            tqdm.write(f"{sub}: missing coarse-aligned src image, skipped")
            rows.append(make_row(sub, status="missing_src", message="missing coarse-aligned src image"))
            continue
        if not src_mask_names:
            tqdm.write(f"{sub}: missing src_mask image, skipped")
            rows.append(make_row(sub, status="missing_src_mask", message="missing src_mask image"))
            continue
        if not tar_names:
            tqdm.write(f"{sub}: missing tar images, skipped")
            rows.append(make_row(sub, status="missing_tar", message="missing tar images"))
            continue

        for tar_name in tqdm(tar_names, desc=sub, leave=False):
            tar_id = os.path.splitext(tar_name)[0]
            item_save_folder = os.path.join(save_folder, sub, tar_id)
            moving_name = _pick_image_name(src_names, tar_name)
            moving_mask_name = (
                _pick_image_name(src_mask_names, moving_name, tar_name)
                if moving_name is not None
                else None
            )
            tar_mask_name = _pick_image_name(tar_mask_names, tar_name)

            if moving_name is None:
                msg = "could not uniquely match src image to tar"
                tqdm.write(f"{sub}/{tar_name}: {msg}, skipped")
                rows.append(make_row(sub, tar_name, status="missing_src_match", message=msg))
                continue
            if moving_mask_name is None:
                msg = "could not uniquely match src_mask image"
                tqdm.write(f"{sub}/{tar_name}: {msg}, skipped")
                rows.append(make_row(sub, tar_name, moving_name, "missing_src_mask_match", msg))
                continue
            if tar_mask_name is None:
                msg = "could not uniquely match tar_mask image"
                tqdm.write(f"{sub}/{tar_name}: {msg}, skipped")
                rows.append(make_row(sub, tar_name, moving_name, "missing_tar_mask", msg))
                continue

            fixed = read_gray(os.path.join(tar_folder, tar_name), "tar")
            fixed_mask = read_gray(os.path.join(tar_mask_folder, tar_mask_name), "tar_mask")
            moving_align = read_gray(os.path.join(src_folder, moving_name), "moving_align")
            moving_align_mask = read_gray(
                os.path.join(src_mask_folder, moving_mask_name),
                "moving_align_mask",
            )

            if warmup_first and not warmup_done:
                tqdm.write(f"{sub}/{tar_name}: running TA-only warmup")
                run_ta_diff_record_pipeline(
                    fixed_image=fixed,
                    moving_align_image=moving_align,
                    fixed_mask=fixed_mask,
                    moving_align_mask=moving_align_mask,
                    patch_size=patch_size,
                    overlap=overlap,
                    device=device,
                    edge_width=edge_width,
                    is_debug=False,
                    return_patches=False,
                    use_torch_diff=use_torch_diff,
                    return_diff_tensor=False,
                    diff_tensor_device=diff_tensor_device,
                )
                warmup_done = True

            result = run_ta_diff_record_pipeline(
                fixed_image=fixed,
                moving_align_image=moving_align,
                fixed_mask=fixed_mask,
                moving_align_mask=moving_align_mask,
                patch_size=patch_size,
                overlap=overlap,
                device=device,
                edge_width=edge_width,
                is_debug=is_debug,
                return_patches=save_patches,
                use_torch_diff=use_torch_diff,
                return_diff_tensor=return_diff_tensor,
                diff_tensor_device=diff_tensor_device,
            )

            if save_png:
                save_diff_png(os.path.join(item_save_folder, "diff_record.png"), result.diff_record, normalize_png)
            if save_npy:
                os.makedirs(item_save_folder, exist_ok=True)
                np.save(os.path.join(item_save_folder, "diff_record.npy"), diff_record_to_numpy(result.diff_record))
            if save_patches:
                save_aligned_patches(
                    os.path.join(item_save_folder, "tar_aligned_patches"),
                    result.tar_aligned_patches,
                )

            diff_min, diff_max = diff_record_min_max(result.diff_record)
            row = make_row(sub, tar_name, moving_name)
            row.update({
                "total_ct": f"{result.total_ct:.2f}",
                "orb_ct": f"{result.orb_ct:.2f}",
                "ta_ct": f"{result.ta_ct:.2f}",
                "diff_ct": f"{result.diff_ct:.2f}",
                "diff_tensor_ct": f"{result.diff_tensor_ct:.2f}",
                "tensor_setup_ct": f"{result.ta_profile['tensor_setup_ct']:.2f}",
                "ta_masked_ct": f"{result.ta_profile['ta_masked_ct']:.2f}",
                "ta_tensor_ct": f"{result.ta_profile['ta_tensor_ct']:.2f}",
                "ta_split_ct": f"{result.ta_profile['ta_split_ct']:.2f}",
                "ta_align_ct": f"{result.ta_profile['ta_align_ct']:.2f}",
                "ta_other_ct": f"{result.ta_profile['ta_other_ct']:.2f}",
                "ta_patch_mean_ct": f"{result.ta_profile['ta_patch_mean_ct']:.2f}",
                "ta_patch_min_ct": f"{result.ta_profile['ta_patch_min_ct']:.2f}",
                "ta_patch_max_ct": f"{result.ta_profile['ta_patch_max_ct']:.2f}",
                "ta_patch_count": result.ta_profile["ta_patch_count"],
                "diff_min": f"{diff_min:.2f}",
                "diff_max": f"{diff_max:.2f}",
                "patch_count": len(result.coords),
                "record_count": len(result.record_list),
                "coords_count": len(result.coords),
            })
            rows.append(row)
            tqdm.write(
                f"{sub}/{tar_name}: saved TA-only diff_record, "
                f"moving={moving_name}, "
                f"max={diff_max:.2f}, "
                f"patches={len(result.coords)}, "
                f"ta_ct={result.ta_ct:.2f}ms, "
                f"ta_align_ct={result.ta_profile['ta_align_ct']:.2f}ms, "
                f"diff_ct={result.diff_ct:.2f}ms, "
                f"total_ct={result.total_ct:.2f}ms"
            )

    summary_path = os.path.join(save_folder, "summary.csv")
    fieldnames = [
        "view",
        "tar_name",
        "moving_name",
        "status",
        "message",
        "output_coord",
    ] + metric_fields
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved summary: {summary_path}")
    return rows


def batch_build_diff_record_totalMask(
        total_folder: str,
        save_folder: str,
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
        is_debug: bool = False,
        normalize_png: bool = False,
        save_png: bool = True,
        save_npy: bool = True,
        save_patches: bool = False,
        warmup_first: bool = False,
        use_torch_diff: bool = False,
        return_diff_tensor: bool = False,
        diff_tensor_device: Optional[torch.device] = None,
        output_coord: str = "ref",
    ) -> DiffRecordPipelineResult:
    """
    Production batch pipeline for the existing src/tar directory layout.
    """
    device = _resolve_device(device)
    output_coord = output_coord.lower()
    assert output_coord in ("ref", "tar"), "output_coord must be 'ref' or 'tar'"
    os.makedirs(save_folder, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    ##260514 返回生的diff
    diff_records=[]

    rows = []
    warmup_done = False
    sub_names = [name for name in os.listdir(total_folder) if os.path.isdir(os.path.join(total_folder, name))]
    sub_names.sort()

    for sub in tqdm(sub_names, desc="views"):
        sub_folder = os.path.join(total_folder, sub)
        src_folder = os.path.join(sub_folder, "src")
        src_mask_folder = os.path.join(sub_folder, "src_mask")
        tar_folder = os.path.join(sub_folder, "tar")
        tar_mask_folder = os.path.join(sub_folder, "tar_mask")

        src_names = list_images(src_folder)
        src_mask_names = list_images(src_mask_folder)
        tar_names = list_images(tar_folder)

        if not src_names:
            tqdm.write(f"{sub}: missing src image, skipped")
            continue
        if not src_mask_names:
            tqdm.write(f"{sub}: missing src_mask image, skipped")
            continue
        if not tar_names:
            tqdm.write(f"{sub}: missing tar images, skipped")
            continue

        ref = read_gray(os.path.join(src_folder, src_names[0]), "ref")
        ref_mask = read_gray(os.path.join(src_mask_folder, src_mask_names[0]), "ref_mask")
        ref_alignment_cache = None
        ref_cache_ct = 0.0
        if output_coord == "ref":
            _sync_device(device)
            cache_start = time.perf_counter()
            ref_alignment_cache = build_ref_alignment_cache(
                ref_image=ref,
                ref_mask=ref_mask,
                patch_size=patch_size,
                overlap=overlap,
                device=device,
                edge_width=edge_width,
            )
            _sync_device(device)
            ref_cache_ct = (time.perf_counter() - cache_start) * 1000
            tqdm.write(f"{sub}: built ref cache in {ref_cache_ct:.2f}ms")
        else:
            tqdm.write(f"{sub}: output_coord=tar, ref cache disabled")

        for tar_name in tqdm(tar_names, desc=sub, leave=False):
            tar_mask_path = os.path.join(tar_mask_folder, tar_name)
            if not os.path.exists(tar_mask_path):
                tqdm.write(f"{sub}/{tar_name}: missing tar_mask, skipped")
                rows.append({
                    "view": sub,
                    "tar_name": tar_name,
                    "status": "missing_tar_mask",
                    "output_coord": output_coord,
                    "total_ct": "",
                    "orb_ct": "",
                    "ta_ct": "",
                    "diff_ct": "",
                    "diff_tensor_ct": "",
                    "ref_cache_ct": "",
                    "tensor_setup_ct": "",
                    "ta_masked_ct": "",
                    "ta_tensor_ct": "",
                    "ta_split_ct": "",
                    "ta_align_ct": "",
                    "ta_other_ct": "",
                    "ta_patch_mean_ct": "",
                    "ta_patch_min_ct": "",
                    "ta_patch_max_ct": "",
                    "ta_patch_count": "",
                    "diff_min": "",
                    "diff_max": "",
                    "patch_count": "",
                    "record_count": "",
                    "coords_count": "",
                })
                continue

            tar = read_gray(os.path.join(tar_folder, tar_name), "tar")
            tar_mask = read_gray(tar_mask_path, "tar_mask")
            tar_mask_bool = _as_valid_mask(tar_mask, tar.shape, "tar_mask")
            tar_id = os.path.splitext(tar_name)[0]
            item_save_folder = os.path.join(save_folder, sub, tar_id)

            if warmup_first and not warmup_done:
                tqdm.write(f"{sub}/{tar_name}: running warmup")
                run_diff_record_pipeline(
                    ref_image=ref,
                    tar_image=tar,
                    ref_mask=None if output_coord == "ref" else ref_mask,
                    tar_mask=tar_mask_bool,
                    ref_alignment_cache=ref_alignment_cache,
                    patch_size=patch_size,
                    overlap=overlap,
                    device=device,
                    edge_width=edge_width,
                    is_debug=False,
                    return_patches=False,
                    use_torch_diff=use_torch_diff,
                    return_diff_tensor=False,
                    diff_tensor_device=diff_tensor_device,
                    output_coord=output_coord,
                )
                warmup_done = True

            result = run_diff_record_pipeline(
                ref_image=ref,
                tar_image=tar,
                ref_mask=None if output_coord == "ref" else ref_mask,
                tar_mask=tar_mask_bool,
                ref_alignment_cache=ref_alignment_cache,
                patch_size=patch_size,
                overlap=overlap,
                device=device,
                edge_width=edge_width,
                is_debug=is_debug,
                return_patches=save_patches,
                use_torch_diff=use_torch_diff,
                return_diff_tensor=return_diff_tensor,
                diff_tensor_device=diff_tensor_device,
                output_coord=output_coord,
            )

            ##260514 返回diff_record
            diff_records.append(result.diff_record)


            if save_png:
                save_diff_png(os.path.join(item_save_folder, "diff_record.png"), result.diff_record, normalize_png)
            if save_npy:
                os.makedirs(item_save_folder, exist_ok=True)
                np.save(os.path.join(item_save_folder, "diff_record.npy"), diff_record_to_numpy(result.diff_record))
            if save_patches:
                save_aligned_patches(
                    os.path.join(item_save_folder, "tar_aligned_patches"),
                    result.tar_aligned_patches,
                )

            diff_min, diff_max = diff_record_min_max(result.diff_record)
            rows.append({
                "view": sub,
                "tar_name": tar_name,
                "status": "ok",
                "output_coord": output_coord,
                "total_ct": f"{result.total_ct:.2f}",
                "orb_ct": f"{result.orb_ct:.2f}",
                "ta_ct": f"{result.ta_ct:.2f}",
                "diff_ct": f"{result.diff_ct:.2f}",
                "diff_tensor_ct": f"{result.diff_tensor_ct:.2f}",
                "ref_cache_ct": f"{ref_cache_ct:.2f}",
                "tensor_setup_ct": f"{result.ta_profile['tensor_setup_ct']:.2f}",
                "ta_masked_ct": f"{result.ta_profile['ta_masked_ct']:.2f}",
                "ta_tensor_ct": f"{result.ta_profile['ta_tensor_ct']:.2f}",
                "ta_split_ct": f"{result.ta_profile['ta_split_ct']:.2f}",
                "ta_align_ct": f"{result.ta_profile['ta_align_ct']:.2f}",
                "ta_other_ct": f"{result.ta_profile['ta_other_ct']:.2f}",
                "ta_patch_mean_ct": f"{result.ta_profile['ta_patch_mean_ct']:.2f}",
                "ta_patch_min_ct": f"{result.ta_profile['ta_patch_min_ct']:.2f}",
                "ta_patch_max_ct": f"{result.ta_profile['ta_patch_max_ct']:.2f}",
                "ta_patch_count": result.ta_profile["ta_patch_count"],
                "diff_min": f"{diff_min:.2f}",
                "diff_max": f"{diff_max:.2f}",
                "patch_count": len(result.coords),
                "record_count": len(result.record_list),
                "coords_count": len(result.coords),
            })
            tqdm.write(
                f"{sub}/{tar_name}: saved diff_record, "
                f"max={diff_max:.2f}, "
                f"patches={len(result.coords)}, "
                f"orb_ct={result.orb_ct:.2f}ms, "
                f"ta_ct={result.ta_ct:.2f}ms, "
                f"ta_align_ct={result.ta_profile['ta_align_ct']:.2f}ms, "
                f"diff_ct={result.diff_ct:.2f}ms, "
                f"diff_tensor_ct={result.diff_tensor_ct:.2f}ms, "
                f"total_ct={result.total_ct:.2f}ms"
            )

    summary_path = os.path.join(save_folder, "summary.csv")
    fieldnames = [
        "view",
        "tar_name",
        "status",
        "output_coord",
        "total_ct",
        "orb_ct",
        "ta_ct",
        "diff_ct",
        "diff_tensor_ct",
        "ref_cache_ct",
        "tensor_setup_ct",
        "ta_masked_ct",
        "ta_tensor_ct",
        "ta_split_ct",
        "ta_align_ct",
        "ta_other_ct",
        "ta_patch_mean_ct",
        "ta_patch_min_ct",
        "ta_patch_max_ct",
        "ta_patch_count",
        "diff_min",
        "diff_max",
        "patch_count",
        "record_count",
        "coords_count",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved summary: {summary_path}")
    return rows
    # return diff_records
