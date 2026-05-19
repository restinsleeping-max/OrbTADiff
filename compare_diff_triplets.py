import argparse
import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# DEFAULT_ROOT = r"C:\Users\15387\projects\260512_XHJ_data\260512_XHJ_re_output"
# DEFAULT_ROOT=r"C:\Users\15387\projects\260512_XHJ_data\260513_anomoly_output"
DEFAULT_ROOT=r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_output"
DEFAULT_OUTPUT_NAME = "diff_triplet_compare"
DEFAULT_SOURCES = ("diff_pic", "diff_svm", "diff_pca")
DEFAULT_LABELS = ("pic", "svm", "pca")


def natural_key(text: str) -> Tuple:
    """Sort names like concat_2 before concat_10, and 8 before 27."""
    parts = []
    current = ""
    is_digit = False
    for ch in text:
        ch_is_digit = ch.isdigit()
        if current and ch_is_digit != is_digit:
            parts.append(int(current) if is_digit else current.lower())
            current = ch
        else:
            current += ch
        is_digit = ch_is_digit
    if current:
        parts.append(int(current) if is_digit else current.lower())
    return tuple(parts)


def collect_diff_records(root_dir: str, source_name: str) -> Dict[Tuple[str, str], str]:
    """Collect diff_record.png files as {(view, sample): image_path}."""
    source_dir = os.path.join(root_dir, source_name)
    records: Dict[Tuple[str, str], str] = {}
    if not os.path.isdir(source_dir):
        return records

    for view in sorted(os.listdir(source_dir), key=natural_key):
        view_dir = os.path.join(source_dir, view)
        if not os.path.isdir(view_dir):
            continue
        for sample in sorted(os.listdir(view_dir), key=natural_key):
            sample_dir = os.path.join(view_dir, sample)
            image_path = os.path.join(sample_dir, "diff_record.png")
            if os.path.isfile(image_path):
                records[(view, sample)] = image_path
    return records


def add_title_bar(image: np.ndarray, label: str, bar_height: int = 42) -> np.ndarray:
    """Add a small title strip above one image panel."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    titled = np.full((image.shape[0] + bar_height, image.shape[1], 3), 255, dtype=np.uint8)
    titled[bar_height:, :, :] = image
    cv2.putText(
        titled,
        label,
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return titled


def resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    """Resize while preserving aspect ratio when source images are not identical sizes."""
    if image.shape[0] == height:
        return image
    width = max(1, int(round(image.shape[1] * height / image.shape[0])))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def make_triplet_image(
    image_paths: Sequence[str],
    labels: Sequence[str],
    show_title: bool = True,
    gap: int = 8,
) -> np.ndarray:
    """Read three images and concatenate them horizontally for visual comparison."""
    images: List[np.ndarray] = []
    for path in image_paths:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to read image: {path}")
        images.append(image)

    target_height = max(image.shape[0] for image in images)
    images = [resize_to_height(image, target_height) for image in images]
    if show_title:
        images = [add_title_bar(image, label) for image, label in zip(images, labels)]

    gap_block = np.full((images[0].shape[0], gap, 3), 255, dtype=np.uint8)
    pieces: List[np.ndarray] = []
    for idx, image in enumerate(images):
        if idx > 0:
            pieces.append(gap_block)
        pieces.append(image)
    return np.hstack(pieces)


def build_diff_triplet_comparison(
    root_dir: str,
    output_dir: Optional[str] = None,
    sources: Sequence[str] = DEFAULT_SOURCES,
    labels: Sequence[str] = DEFAULT_LABELS,
    show_title: bool = True,
) -> List[dict]:
    """Build side-by-side diff_record.png triplets for matching view/sample folders."""
    assert len(sources) == len(labels), "sources and labels must have the same length"
    if output_dir is None:
        output_dir = os.path.join(root_dir, DEFAULT_OUTPUT_NAME)
    os.makedirs(output_dir, exist_ok=True)

    source_records = [collect_diff_records(root_dir, source) for source in sources]
    all_keys = set()
    for records in source_records:
        all_keys.update(records.keys())

    rows: List[dict] = []
    for view, sample in sorted(all_keys, key=lambda item: (natural_key(item[0]), natural_key(item[1]))):
        paths = [records.get((view, sample)) for records in source_records]
        missing = [sources[i] for i, path in enumerate(paths) if path is None]

        out_sample_dir = os.path.join(output_dir, view, sample)
        os.makedirs(out_sample_dir, exist_ok=True)
        out_path = os.path.join(out_sample_dir, "diff_triplet.png")

        row = {
            "view": view,
            "sample": sample,
            "status": "missing" if missing else "ok",
            "missing_sources": ";".join(missing),
            "output_path": out_path if not missing else "",
        }

        if missing:
            rows.append(row)
            continue

        triplet = make_triplet_image(paths, labels, show_title=show_title)
        cv2.imwrite(out_path, triplet)
        rows.append(row)

    summary_path = os.path.join(output_dir, "summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["view", "sample", "status", "missing_sources", "output_path"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concatenate matching diff_record.png files from pic/svm/pca diff outputs."
    )
    parser.add_argument("--root", default=DEFAULT_ROOT, help="Root folder containing diff_pic/diff_svm/diff_pca.")
    parser.add_argument("--output", default=None, help="Output folder. Defaults to <root>/diff_triplet_compare.")
    parser.add_argument(
        "--sources",
        nargs=3,
        default=list(DEFAULT_SOURCES),
        help="Three source folders under root, in display order.",
    )
    parser.add_argument(
        "--labels",
        nargs=3,
        default=list(DEFAULT_LABELS),
        help="Panel labels matching --sources.",
    )
    parser.add_argument("--no-title", action="store_true", help="Do not add title bars above panels.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result_rows = build_diff_triplet_comparison(
        root_dir=args.root,
        output_dir=args.output,
        sources=args.sources,
        labels=args.labels,
        show_title=not args.no_title,
    )
    ok_count = sum(row["status"] == "ok" for row in result_rows)
    missing_count = sum(row["status"] != "ok" for row in result_rows)
    output_dir = args.output or os.path.join(args.root, DEFAULT_OUTPUT_NAME)
    print(f"Saved {ok_count} triplets to: {output_dir}")
    if missing_count:
        print(f"Skipped {missing_count} incomplete records. See summary.csv for details.")
