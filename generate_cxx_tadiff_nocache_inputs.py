import argparse
import csv
import os
import time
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
DEFAULT_SAVE_FOLDER = r"C:\Users\15387\projects\260513_XHJ_03data\cxx_tadiff_nocache_inputs_tar"
DEFAULT_CXX_OUTPUT_FOLDER = r"C:\Users\15387\projects\260513_XHJ_03data\cxx_tadiff_nocache_output_tar"
DEFAULT_CXX_EXE = r"C:\Users\15387\projects\260512_TaDiff\260513_TADiff_demo\build\Release\tadiff_nocache_demo.exe"


def save_u8(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed: {path}")


def mask_to_u8(mask: Optional[np.ndarray], shape) -> np.ndarray:
    if mask is None:
        return np.full(shape, 255, dtype=np.uint8)
    mask_bool = _as_valid_mask(mask, shape, "mask")
    return mask_bool.astype(np.uint8) * 255


def matrix_to_text(matrix: np.ndarray) -> str:
    return "\n".join(
        " ".join(f"{float(v):.8f}" for v in row)
        for row in matrix
    )


def ps_quote(path: str) -> str:
    return '"' + path.replace('"', '`"') + '"'


def make_cxx_command(
    exe_path: Path,
    fixed_img: Path,
    fixed_mask: Path,
    moving_align_img: Path,
    moving_align_mask: Path,
    cxx_output_folder: Path,
    view: str,
    tar_id: str,
    patch_size: int,
    overlap: int,
    edge_width: int,
    min_nonzero_pixels: int,
    use_cuda: bool,
    gpu_id: int,
    normalize_png: bool,
    input_range_0_255: bool,
) -> str:
    args = [
        ps_quote(str(exe_path)),
        ps_quote(str(fixed_img)),
        ps_quote(str(fixed_mask)),
        ps_quote(str(moving_align_img)),
        ps_quote(str(moving_align_mask)),
        ps_quote(str(cxx_output_folder)),
        ps_quote(view),
        ps_quote(tar_id),
        "tar",
        str(patch_size),
        str(overlap),
        str(edge_width),
        str(min_nonzero_pixels),
        "1" if use_cuda else "0",
        str(gpu_id),
        "1" if normalize_png else "0",
        "1" if input_range_0_255 else "0",
    ]
    return "& " + " ".join(args)


def generate_inputs(
    total_folder: Path,
    save_folder: Path,
    cxx_output_folder: Path,
    cxx_exe: Path,
    patch_size: int,
    overlap: int,
    edge_width: int,
    min_nonzero_pixels: int,
    use_cuda: bool,
    gpu_id: int,
    normalize_png: bool,
    input_range_0_255: bool,
) -> None:
    save_folder.mkdir(parents=True, exist_ok=True)
    cxx_output_folder.mkdir(parents=True, exist_ok=True)

    rows = []
    commands = [
        "$ErrorActionPreference = 'Stop'",
        "",
    ]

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
            })
            continue

        ref = read_gray(str(src_folder / src_names[0]), "ref")
        ref_mask = read_gray(str(src_mask_folder / src_mask_names[0]), "ref_mask")
        ref_mask_bool = _as_valid_mask(ref_mask, ref.shape, "ref_mask")

        for tar_name in tqdm(tar_names, desc=sub, leave=False):
            tar_mask_path = tar_mask_folder / tar_name
            tar_id = Path(tar_name).stem
            item_dir = save_folder / sub / tar_id

            row = {
                "view": sub,
                "tar_name": tar_name,
                "tar_id": tar_id,
                "status": "ok",
                "message": "",
                "output_coord": "tar",
                "input_dir": str(item_dir),
                "cxx_output_dir": str(cxx_output_folder / sub / tar_id),
                "orb_ct": "",
                "fixed_img": str(item_dir / "fixed_img.png"),
                "fixed_mask": str(item_dir / "fixed_mask.png"),
                "moving_align_img": str(item_dir / "moving_align_img.png"),
                "moving_align_mask": str(item_dir / "moving_align_mask.png"),
                "tar_to_ref_matrix": str(item_dir / "tar_to_ref_matrix.txt"),
                "ref_to_tar_matrix": str(item_dir / "ref_to_tar_matrix.txt"),
                "cxx_command": "",
            }

            try:
                if not tar_mask_path.exists():
                    raise FileNotFoundError(f"missing tar_mask: {tar_mask_path}")

                tar = read_gray(str(tar_folder / tar_name), "tar")
                tar_mask = read_gray(str(tar_mask_path), "tar_mask")
                tar_mask_bool = _as_valid_mask(tar_mask, tar.shape, "tar_mask")

                t0 = time.perf_counter()
                tar_to_ref_matrix = compute_orb_global_alignment(
                    ref_image=ref,
                    tar_image=tar,
                    ref_mask=ref_mask_bool,
                    tar_mask=tar_mask_bool,
                )
                ref_to_tar_matrix = cv2.invertAffineTransform(tar_to_ref_matrix)

                ref_align_in_tar, ref_mask_align_in_tar = warp_image_and_mask_to_ref(
                    tar_image=ref,
                    tar_mask=ref_mask_bool,
                    global_affine_matrix=ref_to_tar_matrix,
                    ref_shape=tar.shape,
                )
                row["orb_ct"] = f"{(time.perf_counter() - t0) * 1000:.2f}"

                fixed_img_path = item_dir / "fixed_img.png"
                fixed_mask_path = item_dir / "fixed_mask.png"
                moving_img_path = item_dir / "moving_align_img.png"
                moving_mask_path = item_dir / "moving_align_mask.png"

                save_u8(fixed_img_path, tar)
                save_u8(fixed_mask_path, mask_to_u8(tar_mask_bool, tar.shape))
                save_u8(moving_img_path, ref_align_in_tar)
                save_u8(moving_mask_path, mask_to_u8(ref_mask_align_in_tar, tar.shape))

                (item_dir / "tar_to_ref_matrix.txt").write_text(
                    matrix_to_text(tar_to_ref_matrix),
                    encoding="utf-8",
                )
                (item_dir / "ref_to_tar_matrix.txt").write_text(
                    matrix_to_text(ref_to_tar_matrix),
                    encoding="utf-8",
                )

                command = make_cxx_command(
                    exe_path=cxx_exe,
                    fixed_img=fixed_img_path,
                    fixed_mask=fixed_mask_path,
                    moving_align_img=moving_img_path,
                    moving_align_mask=moving_mask_path,
                    cxx_output_folder=cxx_output_folder,
                    view=sub,
                    tar_id=tar_id,
                    patch_size=patch_size,
                    overlap=overlap,
                    edge_width=edge_width,
                    min_nonzero_pixels=min_nonzero_pixels,
                    use_cuda=use_cuda,
                    gpu_id=gpu_id,
                    normalize_png=normalize_png,
                    input_range_0_255=input_range_0_255,
                )
                row["cxx_command"] = command
                commands.append(command)

            except Exception as exc:
                row["status"] = "fail"
                row["message"] = str(exc)

            rows.append(row)

    summary_path = save_folder / "summary.csv"
    fieldnames = [
        "view",
        "tar_name",
        "tar_id",
        "status",
        "message",
        "output_coord",
        "input_dir",
        "cxx_output_dir",
        "orb_ct",
        "fixed_img",
        "fixed_mask",
        "moving_align_img",
        "moving_align_mask",
        "tar_to_ref_matrix",
        "ref_to_tar_matrix",
        "cxx_command",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    command_path = save_folder / "run_cxx_tadiff_nocache.ps1"
    command_path.write_text("\n".join(commands) + "\n", encoding="utf-8")

    print(f"saved inputs: {save_folder}")
    print(f"saved summary: {summary_path}")
    print(f"saved cxx command script: {command_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate ref->tar ORB coarse-aligned inputs for tadiff_nocache_demo.exe."
    )
    parser.add_argument("--total-folder", default=DEFAULT_TOTAL_FOLDER)
    parser.add_argument("--save-folder", default=DEFAULT_SAVE_FOLDER)
    parser.add_argument("--cxx-output-folder", default=DEFAULT_CXX_OUTPUT_FOLDER)
    parser.add_argument("--cxx-exe", default=DEFAULT_CXX_EXE)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=16)
    parser.add_argument("--edge-width", type=int, default=7)
    parser.add_argument("--min-nonzero-pixels", type=int, default=1000)
    parser.add_argument("--use-cuda", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--normalize-png", type=int, default=0)
    parser.add_argument("--input-range-0-255", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_inputs(
        total_folder=Path(args.total_folder),
        save_folder=Path(args.save_folder),
        cxx_output_folder=Path(args.cxx_output_folder),
        cxx_exe=Path(args.cxx_exe),
        patch_size=args.patch_size,
        overlap=args.overlap,
        edge_width=args.edge_width,
        min_nonzero_pixels=args.min_nonzero_pixels,
        use_cuda=bool(args.use_cuda),
        gpu_id=args.gpu_id,
        normalize_png=bool(args.normalize_png),
        input_range_0_255=bool(args.input_range_0_255),
    )
