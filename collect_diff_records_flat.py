import argparse
import os
import shutil
from typing import List


# DEFAULT_INPUT_ROOT = r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_output\diff_pic"
# DEFAULT_OUTPUT_DIR = r"C:\Users\15387\projects\260513_XHJ_03data\260513_exam_pic"
# DEFAULT_INPUT_ROOT=r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_output\diff_svm_tar_noheatmap"
# DEFAULT_OUTPUT_DIR=r"C:\Users\15387\projects\260513_XHJ_03data\260513_exam_svm_tar_noheatmap"
# DEFAULT_INPUT_ROOT=r"C:\Users\15387\projects\260513_XHJ_03data\cxx_tadiff_nocache_output_tar"
# DEFAULT_OUTPUT_DIR=r"C:\Users\15387\projects\260513_XHJ_03data\cxx_svm_diff_raw"
DEFAULT_INPUT_ROOT=r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_output\diff_svm_tar_lxl_py"
DEFAULT_OUTPUT_DIR=r"C:\Users\15387\projects\260513_XHJ_03data\260516_exam_svm_tar\py_lxl_tar"
DEFAULT_IMAGE_NAME = "diff_record.png"
# ##260514 移动npy
###注意：这里的npy没有过阈值+开运算
# DEFAULT_IMAGE_NAME = "diff_record.npy"


def list_dirs(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    names = [name for name in os.listdir(folder) if os.path.isdir(os.path.join(folder, name))]
    names.sort()
    return names


def collect_diff_records_flat(
    input_root: str = DEFAULT_INPUT_ROOT,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    image_name: str = DEFAULT_IMAGE_NAME,
) -> int:
    """
    Copy images like <input_root>/concat_2/4/diff_record.png to
    <output_dir>/concat_2_4.png for quick visual inspection.
    """
    if not os.path.isdir(input_root):
        raise FileNotFoundError(f"input_root does not exist: {input_root}")

    os.makedirs(output_dir, exist_ok=True)
    copied = 0

    for concat_name in list_dirs(input_root):
        concat_dir = os.path.join(input_root, concat_name)
        for sample_name in list_dirs(concat_dir):
            src_path = os.path.join(concat_dir, sample_name, image_name)
            if not os.path.isfile(src_path):
                continue

            dst_name = f"{concat_name}_{sample_name}.png"
            # ##260514 移动npy
            # dst_name=f"{concat_name}_{sample_name}.npy"
            dst_path = os.path.join(output_dir, dst_name)
            shutil.copy2(src_path, dst_path)
            copied += 1

    return copied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy nested diff_record.png files into one folder with concat_sample names."
    )
    parser.add_argument("--input-root", default=DEFAULT_INPUT_ROOT, help="Root folder such as diff_svm.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Flat output folder.")
    parser.add_argument("--image-name", default=DEFAULT_IMAGE_NAME, help="Image filename to collect.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    count = collect_diff_records_flat(
        input_root=args.input_root,
        output_dir=args.output_dir,
        image_name=args.image_name,
    )
    print(f"Copied {count} images to: {args.output_dir}")
