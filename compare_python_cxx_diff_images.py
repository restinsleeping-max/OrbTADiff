import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, Tuple

import cv2
import numpy as np


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

DEFAULT_PYTHON_DIR = r"C:\Users\15387\projects\260513_XHJ_03data\260513_exam_svm_tar\edgewidth7_raw"
DEFAULT_CXX_DIR = r"C:\Users\15387\projects\260513_XHJ_03data\cxx_svm_diff"
DEFAULT_REPORT = r"output\compare_python_cxx_diff_images.csv"


def iter_image_files(root: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*" if recursive else "*"
    for path in root.glob(pattern):
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            yield path


def build_name_map(root: Path, recursive: bool, match_by: str) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    duplicates = []

    for path in iter_image_files(root, recursive):
        if match_by == "relative":
            key = path.relative_to(root).as_posix()
        elif match_by == "name":
            key = path.name
        else:
            raise ValueError(f"unsupported match_by: {match_by}")

        if key in mapping:
            duplicates.append(key)
        mapping[key] = path

    if duplicates:
        preview = ", ".join(sorted(set(duplicates))[:10])
        raise RuntimeError(
            f"duplicate keys found under {root} with match_by={match_by}: {preview}"
        )

    return mapping


def read_image_f32(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"failed to read image: {path}")
    return image.astype(np.float32, copy=False)


def compare_one(py_path: Path, cxx_path: Path, tol: float) -> Tuple[dict, bool]:
    py_img = read_image_f32(py_path)
    cxx_img = read_image_f32(cxx_path)

    row = {
        "name": py_path.name,
        "python_path": str(py_path),
        "cxx_path": str(cxx_path),
        "status": "ok",
        "shape_python": str(tuple(py_img.shape)),
        "shape_cxx": str(tuple(cxx_img.shape)),
        "max_abs": "",
        "mean_abs": "",
        "rmse": "",
        "nonzero_abs_count": "",
        "pass": "false",
        "message": "",
    }

    if py_img.shape != cxx_img.shape:
        row["status"] = "shape_mismatch"
        row["message"] = "image shapes differ"
        return row, False

    diff = np.abs(py_img - cxx_img)
    max_abs = float(np.max(diff)) if diff.size else 0.0
    mean_abs = float(np.mean(diff)) if diff.size else 0.0
    rmse = float(math.sqrt(float(np.mean(diff * diff)))) if diff.size else 0.0
    nonzero_abs_count = int(np.count_nonzero(diff > tol))
    passed = max_abs <= tol

    row.update({
        "max_abs": f"{max_abs:.10g}",
        "mean_abs": f"{mean_abs:.10g}",
        "rmse": f"{rmse:.10g}",
        "nonzero_abs_count": nonzero_abs_count,
        "pass": "true" if passed else "false",
    })

    if not passed:
        row["status"] = "value_mismatch"
        row["message"] = f"max_abs {max_abs:.10g} > tol {tol:.10g}"

    return row, passed


def compare_dirs(
    python_dir: Path,
    cxx_dir: Path,
    report_path: Path,
    tol: float,
    recursive: bool,
    match_by: str,
) -> int:
    if not python_dir.is_dir():
        raise FileNotFoundError(f"python_dir does not exist: {python_dir}")
    if not cxx_dir.is_dir():
        raise FileNotFoundError(f"cxx_dir does not exist: {cxx_dir}")

    py_map = build_name_map(python_dir, recursive, match_by)
    cxx_map = build_name_map(cxx_dir, recursive, match_by)

    all_keys = sorted(set(py_map) | set(cxx_map))
    rows = []
    pass_count = 0
    fail_count = 0
    missing_python = 0
    missing_cxx = 0
    global_max_abs = 0.0
    worst_name = ""

    for key in all_keys:
        if key not in py_map:
            rows.append({
                "name": key,
                "python_path": "",
                "cxx_path": str(cxx_map[key]),
                "status": "missing_python",
                "shape_python": "",
                "shape_cxx": "",
                "max_abs": "",
                "mean_abs": "",
                "rmse": "",
                "nonzero_abs_count": "",
                "pass": "false",
                "message": "missing in python dir",
            })
            missing_python += 1
            fail_count += 1
            continue

        if key not in cxx_map:
            rows.append({
                "name": key,
                "python_path": str(py_map[key]),
                "cxx_path": "",
                "status": "missing_cxx",
                "shape_python": "",
                "shape_cxx": "",
                "max_abs": "",
                "mean_abs": "",
                "rmse": "",
                "nonzero_abs_count": "",
                "pass": "false",
                "message": "missing in cxx dir",
            })
            missing_cxx += 1
            fail_count += 1
            continue

        row, passed = compare_one(py_map[key], cxx_map[key], tol)
        row["name"] = key
        rows.append(row)

        if passed:
            pass_count += 1
        else:
            fail_count += 1

        if row["max_abs"] != "":
            max_abs = float(row["max_abs"])
            if max_abs > global_max_abs:
                global_max_abs = max_abs
                worst_name = key

    report_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name",
        "python_path",
        "cxx_path",
        "status",
        "shape_python",
        "shape_cxx",
        "max_abs",
        "mean_abs",
        "rmse",
        "nonzero_abs_count",
        "pass",
        "message",
    ]
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"python_dir: {python_dir}")
    print(f"cxx_dir:    {cxx_dir}")
    print(f"tol:        {tol}")
    print(f"matched/missing total: {len(all_keys)}")
    print(f"pass_count: {pass_count}")
    print(f"fail_count: {fail_count}")
    print(f"missing_python: {missing_python}")
    print(f"missing_cxx: {missing_cxx}")
    print(f"global_max_abs: {global_max_abs:.10g}")
    if worst_name:
        print(f"worst_name: {worst_name}")
    print(f"saved report: {report_path}")

    return 0 if fail_count == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare same-named Python/C++ diff images and check max abs error."
    )
    parser.add_argument("--python-dir", default=DEFAULT_PYTHON_DIR)
    parser.add_argument("--cxx-dir", default=DEFAULT_CXX_DIR)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument(
        "--match-by",
        choices=("name", "relative"),
        default="name",
        help="Use basename matching for flat folders, or relative path matching for mirrored trees.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        compare_dirs(
            python_dir=Path(args.python_dir),
            cxx_dir=Path(args.cxx_dir),
            report_path=Path(args.report),
            tol=args.tol,
            recursive=args.recursive,
            match_by=args.match_by,
        )
    )
