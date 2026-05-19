import cv2
import numpy as np
import torch
import os

from alignment_pipeline import run_diff_record_pipeline

# ref_path=r"C:\Users\15387\projects\260512_TaDiff\test_data\back_split\concat_1\src\1.png"
# tar_path=r"C:\Users\15387\projects\260512_TaDiff\test_data\back_split\concat_1\tar\2.png"
# ref_mask_path=r"C:\Users\15387\projects\260512_TaDiff\test_data\back_split\concat_1\src_mask\1.png"
# tar_mask_path=r"C:\Users\15387\projects\260512_TaDiff\test_data\back_split\concat_1\tar_mask\2.png"
# record_png_path=r"C:\Users\15387\projects\260512_TaDiff\output\diff\concat_1\concat_1_2.png"
# record_npy_path=r"C:\Users\15387\projects\260512_TaDiff\output\diff\concat_1\concat_1_2.npy"
# ##260512 加一张用ref_mask遮盖过的diff
# record_masked_png_path=r"C:\Users\15387\projects\260512_TaDiff\output\diff\concat_1\concat_1_2_masked.png"
# patch_overlay_dir=r"C:\Users\15387\projects\260512_TaDiff\output\patch_overlay\concat_1\2"
# patch_sheet_path=r"C:\Users\15387\projects\260512_TaDiff\output\patch_overlay\concat_1\2_contact_sheet.png"

# 基础路径前缀
# base_dir = r"C:\Users\15387\projects\260512_XHJ_data\260512_XHJ_re_pic\concat_3"
base_dir=r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_svm\concat_4"
# 图像路径
ref_path = os.path.join(base_dir, "src", "1.png")
tar_path = os.path.join(base_dir, "tar", "5.png")
# Mask 路径 (假设 mask 文件名与图片文件名一致)
ref_mask_path = os.path.join(base_dir, "src_mask", "1.png")
tar_mask_path = os.path.join(base_dir, "tar_mask", "5.png")
# 输出路径 (建议根据 concat_3 和文件名动态生成，避免覆盖之前的 concat_1 结果)
output_base = r"C:\Users\15387\projects\260513_XHJ_03data\4-1-5_check\concat_4"
record_png_path = os.path.join(output_base, "1_5.png")
record_npy_path = os.path.join(output_base, "1_5.npy")
record_masked_png_path = os.path.join(output_base, "1_5_masked.png")
# Patch 可视化输出路径
# patch_overlay_dir = os.path.join(r"C:\Users\15387\projects\260512_XHJ_data\260512_XHJ_re_pic_res\patch_overlay", "concat_3", "2_36")
# patch_sheet_path = os.path.join(patch_overlay_dir, "contact_sheet.png")
patch_overlay_dir=os.path.join(output_base, "patch_overlay", "concat_4", "1_5")
patch_sheet_path = os.path.join(patch_overlay_dir, "contact_sheet.png")
pre_ta_patch_dir = os.path.join(output_base, "patch_pre_ta", "concat_4", "1_5")
pre_ta_patch_sheet_path = os.path.join(pre_ta_patch_dir, "contact_sheet.png")
pre_ta_overlay_sheet_path = os.path.join(pre_ta_patch_dir, "overlay_contact_sheet.png")
tar_orb_align_path = os.path.join(output_base, "1_5_tar_orb_align.png")


ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
tar = cv2.imread(tar_path, cv2.IMREAD_GRAYSCALE)
ref_mask = cv2.imread(ref_mask_path, cv2.IMREAD_GRAYSCALE)
tar_mask = cv2.imread(tar_mask_path, cv2.IMREAD_GRAYSCALE)

assert ref is not None
assert tar is not None
assert ref_mask is not None
assert tar_mask is not None

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _to_uint8_image(image):
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    return np.clip(image, 0, 255).astype(np.uint8)


def create_patch_overlay(ref_patch, aligned_patch):
    ref_patch = _to_uint8_image(ref_patch)
    aligned_patch = _to_uint8_image(aligned_patch)
    overlay = np.zeros((ref_patch.shape[0], ref_patch.shape[1], 3), dtype=np.uint8)
    overlay[:, :, 2] = ref_patch
    overlay[:, :, 0] = aligned_patch
    return overlay


def save_patch_overlays(ref_image, tar_aligned_patches, coords, record_list, patch_size, save_dir, sheet_path):
    os.makedirs(save_dir, exist_ok=True)
    overlays = []

    for i, (y, x) in enumerate(coords):
        ref_patch = ref_image[y:y + patch_size, x:x + patch_size]
        overlay = create_patch_overlay(ref_patch, tar_aligned_patches[i])
        rec = record_list[i] if i < len(record_list) else {}
        label = (
            f"id={i:02d} y={y} x={x} "
            f"tx={rec.get('tx', '')} ty={rec.get('ty', '')} "
            f"score={float(rec.get('best_score', 0)):.3f}"
        )
        cv2.putText(
            overlay,
            label,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        save_path = os.path.join(save_dir, f"patch_{i:02d}_overlay.png")
        cv2.imwrite(save_path, overlay)
        overlays.append(overlay)

    if not overlays:
        return

    cols = int(np.ceil(np.sqrt(len(overlays))))
    rows = int(np.ceil(len(overlays) / cols))
    h, w = overlays[0].shape[:2]
    sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, overlay in enumerate(overlays):
        row = i // cols
        col = i % cols
        sheet[row * h:(row + 1) * h, col * w:(col + 1) * w] = overlay

    os.makedirs(os.path.dirname(sheet_path), exist_ok=True)
    cv2.imwrite(sheet_path, sheet)


def save_pre_ta_patches(ref_image, tar_align, coords, patch_size, save_dir, sheet_path, overlay_sheet_path):
    os.makedirs(save_dir, exist_ok=True)
    patch_tiles = []
    overlay_tiles = []

    for i, (y, x) in enumerate(coords):
        ref_patch = ref_image[y:y + patch_size, x:x + patch_size]
        tar_patch = tar_align[y:y + patch_size, x:x + patch_size]

        patch_tile = _to_uint8_image(tar_patch)
        overlay = create_patch_overlay(ref_patch, tar_patch)
        label = f"id={i:02d} y={y} x={x} before_TA"

        cv2.putText(
            patch_tile,
            label,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            255,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            label,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.imwrite(os.path.join(save_dir, f"patch_{i:02d}_tar_orb.png"), patch_tile)
        cv2.imwrite(os.path.join(save_dir, f"patch_{i:02d}_overlay_before_ta.png"), overlay)
        patch_tiles.append(cv2.cvtColor(patch_tile, cv2.COLOR_GRAY2BGR))
        overlay_tiles.append(overlay)

    if not patch_tiles:
        return

    cols = int(np.ceil(np.sqrt(len(patch_tiles))))
    rows = int(np.ceil(len(patch_tiles) / cols))
    h, w = patch_tiles[0].shape[:2]

    patch_sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    overlay_sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, (patch_tile, overlay_tile) in enumerate(zip(patch_tiles, overlay_tiles)):
        row = i // cols
        col = i % cols
        patch_sheet[row * h:(row + 1) * h, col * w:(col + 1) * w] = patch_tile
        overlay_sheet[row * h:(row + 1) * h, col * w:(col + 1) * w] = overlay_tile

    cv2.imwrite(sheet_path, patch_sheet)
    cv2.imwrite(overlay_sheet_path, overlay_sheet)


result = run_diff_record_pipeline(
    ref_image=ref,
    tar_image=tar,
    ref_mask=ref_mask,
    tar_mask=tar_mask,
    patch_size=512,
    overlap=16,
    device=device,
    edge_width=5,
    is_debug=True,
)

diff_record = result.diff_record
print("diff_record:", diff_record.shape, diff_record.dtype, diff_record.min(), diff_record.max())
print("patch count:", len(result.tar_aligned_patches))
print("record count:", len(result.record_list))
print("coords count:", len(result.coords))
print(f"orb_ct: {result.orb_ct:.2f} ms")
print(f"ta_ct: {result.ta_ct:.2f} ms")
print(f"diff_ct: {result.diff_ct:.2f} ms")
print(f"diff_tensor_ct: {result.diff_tensor_ct:.2f} ms")
print(f"total_ct: {result.total_ct:.2f} ms")
print(f"ta_masked_ct: {result.ta_profile['ta_masked_ct']:.2f} ms")
print(f"ta_tensor_ct: {result.ta_profile['ta_tensor_ct']:.2f} ms")
print(f"ta_split_ct: {result.ta_profile['ta_split_ct']:.2f} ms")
print(f"ta_align_ct: {result.ta_profile['ta_align_ct']:.2f} ms")
print(f"ta_other_ct: {result.ta_profile['ta_other_ct']:.2f} ms")
print(f"ta_patch_mean_ct: {result.ta_profile['ta_patch_mean_ct']:.2f} ms")
print(f"ta_patch_min_ct: {result.ta_profile['ta_patch_min_ct']:.2f} ms")
print(f"ta_patch_max_ct: {result.ta_profile['ta_patch_max_ct']:.2f} ms")
print(f"ta_patch_count: {result.ta_profile['ta_patch_count']}")

##260512  为了让可视化效果显著加了个归一化
# diff_vis = cv2.normalize(diff_record, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
##260512 测试关掉归一化
diff_vis = diff_record
os.makedirs(os.path.dirname(record_png_path), exist_ok=True)
cv2.imwrite(record_png_path, diff_vis)
np.save(record_npy_path, diff_record)
cv2.imwrite(tar_orb_align_path, _to_uint8_image(result.tar_align))

save_pre_ta_patches(
    ref_image=ref,
    tar_align=result.tar_align,
    coords=result.coords,
    patch_size=512,
    save_dir=pre_ta_patch_dir,
    sheet_path=pre_ta_patch_sheet_path,
    overlay_sheet_path=pre_ta_overlay_sheet_path,
)

save_patch_overlays(
    ref_image=ref,
    tar_aligned_patches=result.tar_aligned_patches,
    coords=result.coords,
    record_list=result.record_list,
    patch_size=512,
    save_dir=patch_overlay_dir,
    sheet_path=patch_sheet_path,
)
