import os
import numpy as np
import pandas as pd


def save_debug_records(
    save_folder: str,
    view: str,
    tar_name: str,
    record_list: list,
    coords1: list,
    all_rows: list
):
    """
    将单张 tar 图像产生的 patch 实验结果写入内存统计表 + 保存 score_map

    参数:
        save_folder : 总输出目录
        view        : 当前视角名
        tar_name    : 当前 tar 文件名，如 001.jpg
        record_list : align_patches_mask 返回的记录列表
        coords1     : patch 坐标列表
        all_rows    : 总表缓存(list)，外层传入
    """

    tar_stem = os.path.splitext(tar_name)[0]

    # 当前图像的 score_map 保存目录
    map_dir = os.path.join(
        save_folder,
        "debug",
        view,
        tar_stem
    )
    os.makedirs(map_dir, exist_ok=True)

    for rec in record_list:

        pid = rec["patch_id"]

        # coords1 中通常是 (x0,y0) 或 (x0,y0,x1,y1)
        coord = coords1[pid]

        if len(coord) == 2:
            x0, y0 = coord
        else:
            x0, y0 = coord[0], coord[1]

        row = {
            "view": view,
            "tar_name": tar_name,
            "patch_id": pid,
            "x0": x0,
            "y0": y0,

            "tx": rec["tx"],
            "ty": rec["ty"],

            "best_idx": rec["best_idx"],
            "best_score": rec["best_score"],
            "peak_gap": rec["peak_gap"],

            "cost_time_ms": rec["cost_time"]
        }

        all_rows.append(row)

        # 保存 score_map
        np.save(
            os.path.join(map_dir, f"patch_{pid:02d}.npy"),
            rec["score_map"]
        )


def finalize_debug_csv(
    save_folder: str,
    all_rows: list
):
    """
    所有图像处理结束后统一写 summary.csv
    """

    debug_dir = os.path.join(save_folder, "debug")
    os.makedirs(debug_dir, exist_ok=True)

    df = pd.DataFrame(all_rows)

    df.to_csv(
        os.path.join(debug_dir, "summary.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print(f"实验统计已保存，共 {len(df)} 条记录")