from alignment_pipeline import batch_build_ta_diff_record_totalMask
import torch


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    batch_build_ta_diff_record_totalMask(
        # 输入目录结构保持和 test_diff_pipeline.py 的 total_folder 一致:
        #   concat_x/src        粗对齐后的 moving/ref 图, 已经在 tar 坐标系下
        #   concat_x/src_mask   粗对齐后的 moving/ref mask, 已经在 tar 坐标系下
        #   concat_x/tar        fixed/tar 原图
        #   concat_x/tar_mask   fixed/tar mask
        #
        # src/src_mask 可以每个 view 只有一张图, 也可以按 tar 文件名逐张对应.
        total_folder=r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_svm_coarse_aligned",
        save_folder=r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_output\diff_svm_tar_lxl_py_ta_only",
        patch_size=512,
        overlap=16,
        device=device,
        edge_width=7,
        is_debug=False,
        normalize_png=False,
        save_png=True,
        save_npy=True,
        save_patches=False,
        warmup_first=True,
        use_torch_diff=True,
        return_diff_tensor=True,
    )
