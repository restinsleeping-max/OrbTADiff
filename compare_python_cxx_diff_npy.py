import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np


DEFAULT_PYTHON_ROOT = r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_output\diff_svm"
DEFAULT_CXX_ROOT = r"C:\Users\15387\projects\260513_XHJ_03data\cxx_tadiff_nocache_output_tar"
DEFAULT_REPORT = r"output\compare_python_cxx_diff_npy.csv"


def iter_npy_files(root: Path, npy_name: str) -> Iterable[Path]:
    for path in root.rglob(npy_name):
        if path.is_file():
            yield path


def build_relative_map(root: Path, npy_name: str) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    duplicates = []

    for path in iter_npy_files(root, npy_name):
        key = path.relative_to(root).as_posix()
        if key in mapping:
            duplicates.append(key)
        mapping[key] = path

    if duplicates:
        preview = ", ".join(sorted(set(duplicates))[:10])
        raise RuntimeError(f"duplicate relative npy paths under {root}: {preview}")

    return mapping


def squeeze_image_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == 1:
        return arr[0, 0]
    if arr.ndim == 3 and arr.shape[0] == 1:
        return arr[0]
    return arr


def compare_one(py_path: Path, cxx_path: Path, tol: float) -> Tuple[dict, bool]:
    py_arr = squeeze_image_array(np.load(py_path)).astype(np.float32, copy=False)
    cxx_arr = squeeze_image_array(np.load(cxx_path)).astype(np.float32, copy=False)

    row = {
        "name": py_path.relative_to(py_path.parents[2]).as_posix() if len(py_path.parents) >= 3 else py_path.name,
        "python_path": str(py_path),
        "cxx_path": str(cxx_path),
        "status": "ok",
        "shape_python": str(tuple(py_arr.shape)),
        "shape_cxx": str(tuple(cxx_arr.shape)),
        "dtype_python": str(py_arr.dtype),
        "dtype_cxx": str(cxx_arr.dtype),
        "max_abs": "",
        "mean_abs": "",
        "rmse": "",
        "argmax_y": "",
        "argmax_x": "",
        "python_at_argmax": "",
        "cxx_at_argmax": "",
        "count_abs_gt_tol": "",
        "pass": "false",
        "message": "",
    }

    if py_arr.shape != cxx_arr.shape:
        row["status"] = "shape_mismatch"
        row["message"] = "array shapes differ"
        return row, False

    diff = np.abs(py_arr - cxx_arr)
    if diff.size == 0:
        max_abs = 0.0
        mean_abs = 0.0
        rmse = 0.0
        max_idx = (0, 0)
    else:
        flat_idx = int(np.argmax(diff))
        max_idx = np.unravel_index(flat_idx, diff.shape)
        max_abs = float(diff[max_idx])
        mean_abs = float(np.mean(diff))
        rmse = float(math.sqrt(float(np.mean(diff * diff))))

    passed = max_abs <= tol
    count_abs_gt_tol = int(np.count_nonzero(diff > tol))

    y = int(max_idx[0]) if len(max_idx) >= 1 else 0
    x = int(max_idx[1]) if len(max_idx) >= 2 else 0

    row.update({
        "max_abs": f"{max_abs:.10g}",
        "mean_abs": f"{mean_abs:.10g}",
        "rmse": f"{rmse:.10g}",
        "argmax_y": y,
        "argmax_x": x,
        "python_at_argmax": f"{float(py_arr[max_idx]):.10g}" if diff.size else "",
        "cxx_at_argmax": f"{float(cxx_arr[max_idx]):.10g}" if diff.size else "",
        "count_abs_gt_tol": count_abs_gt_tol,
        "pass": "true" if passed else "false",
    })

    if not passed:
        row["status"] = "value_mismatch"
        row["message"] = f"max_abs {max_abs:.10g} > tol {tol:.10g}"

    return row, passed


def compare_roots(
    python_root: Path,
    cxx_root: Path,
    report_path: Path,
    tol: float,
    npy_name: str,
) -> int:
    if not python_root.is_dir():
        raise FileNotFoundError(f"python_root does not exist: {python_root}")
    if not cxx_root.is_dir():
        raise FileNotFoundError(f"cxx_root does not exist: {cxx_root}")

    py_map = build_relative_map(python_root, npy_name)
    cxx_map = build_relative_map(cxx_root, npy_name)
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
                "dtype_python": "",
                "dtype_cxx": "",
                "max_abs": "",
                "mean_abs": "",
                "rmse": "",
                "argmax_y": "",
                "argmax_x": "",
                "python_at_argmax": "",
                "cxx_at_argmax": "",
                "count_abs_gt_tol": "",
                "pass": "false",
                "message": "missing in python root",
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
                "dtype_python": "",
                "dtype_cxx": "",
                "max_abs": "",
                "mean_abs": "",
                "rmse": "",
                "argmax_y": "",
                "argmax_x": "",
                "python_at_argmax": "",
                "cxx_at_argmax": "",
                "count_abs_gt_tol": "",
                "pass": "false",
                "message": "missing in cxx root",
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
        "dtype_python",
        "dtype_cxx",
        "max_abs",
        "mean_abs",
        "rmse",
        "argmax_y",
        "argmax_x",
        "python_at_argmax",
        "cxx_at_argmax",
        "count_abs_gt_tol",
        "pass",
        "message",
    ]
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"python_root: {python_root}")
    print(f"cxx_root:    {cxx_root}")
    print(f"npy_name:    {npy_name}")
    print(f"tol:         {tol}")
    print(f"total_keys:  {len(all_keys)}")
    print(f"pass_count:  {pass_count}")
    print(f"fail_count:  {fail_count}")
    print(f"missing_python: {missing_python}")
    print(f"missing_cxx:    {missing_cxx}")
    print(f"global_max_abs: {global_max_abs:.10g}")
    if worst_name:
        print(f"worst_name: {worst_name}")
    print(f"saved report: {report_path}")

    return 0 if fail_count == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Python/C++ nested diff_record.npy outputs by relative path."
    )
    parser.add_argument("--python-root", default=DEFAULT_PYTHON_ROOT)
    parser.add_argument("--cxx-root", default=DEFAULT_CXX_ROOT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--tol", type=float, default=1)
    parser.add_argument("--npy-name", default="diff_record.npy")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        compare_roots(
            python_root=Path(args.python_root),
            cxx_root=Path(args.cxx_root),
            report_path=Path(args.report),
            tol=args.tol,
            npy_name=args.npy_name,
        )
    )
