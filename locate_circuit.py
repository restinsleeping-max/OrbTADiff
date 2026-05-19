# from utils.orb_match import build_orb, match_descriptors, estimate_affine, read_image, write_image
# from utils.orb_match_sift_corse import resize_short_side, transform_matrix_scale
##260414 把locate_circuit移动到了utils中,相对引用改一下
from orb_match import build_orb, match_descriptors, estimate_affine, read_image, write_image
from orb_match_sift_corse import resize_short_side, transform_matrix_scale

import cv2
import numpy as np
import os


def compute_backprojection_error(kp1, kp2, matches, mask, H):
    """
    计算 RANSAC 内点的反投误差

    Args:
        kp1: src 关键点列表
        kp2: dst 关键点列表
        matches: 所有匹配点
        mask: RANSAC 内点 mask
        H: 3x3 仿射变换矩阵（resize 坐标系下）

    Returns:
        平均反投误差（像素）
    """
    if mask is None:
        return float('inf')

    inlier_indices = np.where(mask == 1)[0]
    if len(inlier_indices) == 0:
        return float('inf')

    errors = []
    for idx in inlier_indices:
        m = matches[idx]
        # src 关键点（queryIdx -> kp1）
        pt1 = np.array(kp1[m.queryIdx].pt)
        # 将 src 点通过 H 投影到 dst 坐标系
        pt1_h = np.append(pt1, 1)
        projected = H @ pt1_h
        projected_2d = projected[:2] / projected[2]
        # 实际 dst 关键点（trainIdx -> kp2）
        pt2 = np.array(kp2[m.trainIdx].pt)
        # 计算欧氏距离
        error = np.linalg.norm(projected_2d - pt2)
        errors.append(error)

    return float(np.mean(errors))


def orb_one_shot_align(src_path: str, dst_path: str, output_dir: str = r"D:\Circuit_compare\data\output") -> tuple:
    """
    ##注意：260416 修改了src和dst的逻辑
    使用 ORB 一次定位对齐 src 到 dst

    Args:
        src_path: 源图像路径（将被变换）
        dst_path: 目标图像路径（参考）
        output_dir: 输出目录

    Returns:
        (3x3 仿射矩阵, 对齐后的图像)
    """
    print(f"=== ORB 一次定位对齐 ===")
    print(f"源图像: {src_path}")
    print(f"目标图像: {dst_path}")

    # 读取原图
    src_orig = read_image(src_path)
    dst_orig = read_image(dst_path)
    print(f"原图尺寸: src={src_orig.shape[1]}x{src_orig.shape[0]}, dst={dst_orig.shape[1]}x{dst_orig.shape[0]}")

    # resize 到短边 1024 用于特征匹配
    src, src_scale = resize_short_side(src_orig, 1024)
    dst, dst_scale = resize_short_side(dst_orig, 1024)
    print(f"Resize 后尺寸: src={src.shape[1]}x{src.shape[0]} (scale={src_scale:.3f}), dst={dst.shape[1]}x{dst.shape[0]} (scale={dst_scale:.3f})")

    # 使用 ORB 检测特征
    orb = build_orb(n_features=5000)

    kp1, desc1 = orb.detectAndCompute(src, None)
    kp2, desc2 = orb.detectAndCompute(dst, None)

    print(f"检测到特征点: src={len(kp1)}, dst={len(kp2)}")

    if desc1 is None or desc2 is None:
        print("错误: 未能提取 ORB 特征")
        return None, None

    # 匹配特征
    good_matches = match_descriptors(desc1, desc2, ratio=0.75)
    print(f"好的匹配点: {len(good_matches)}")

    if len(good_matches) < 3:
        print("错误: 匹配点过少")
        return None, None

    # RANSAC 估计仿射变换
    H, mask = estimate_affine(kp1, kp2, good_matches, ransac_reproj_threshold=3.0)

    if H is None:
        print("错误: RANSAC 估计失败")
        return None, None

    inlier_count = np.count_nonzero(mask) if mask is not None else 0
    print(f"内点数: {inlier_count}/{len(good_matches)} ({inlier_count/len(good_matches)*100:.1f}%)")

    # 计算反投误差（RANSAC 内点）
    backproj_error = compute_backprojection_error(kp1, kp2, good_matches, mask, H)
    print(f"反投误差: {backproj_error:.3f} px")

    # 将变换矩阵从 resize 后坐标 scale 回原图坐标
    H_orig = transform_matrix_scale(H, src_scale, src_scale, dst_scale, dst_scale)
    print(f"已 scale 变换矩阵回原图分辨率")

    # 使用原图进行仿射变换
    aligned = cv2.warpAffine(src_orig, H_orig[:2, :], (dst_orig.shape[1], dst_orig.shape[0]))

    # 保存结果
    os.makedirs(output_dir, exist_ok=True)

    src_name = os.path.splitext(os.path.basename(src_path))[0]
    dst_name = os.path.splitext(os.path.basename(dst_path))[0]

    # # 保存变换矩阵（包含反投误差）
    # matrix_path = os.path.join(output_dir, f"transform_{dst_name}_{backproj_error:.3f}.npy")
    # np.save(matrix_path, H_orig)
    # print(f"已保存变换矩阵: {matrix_path} (backproj_error={backproj_error:.3f})")

    # # 保存对齐图像
    # aligned_path = os.path.join(output_dir, f"aligned_{dst_name}.png")
    # write_image(aligned_path, aligned)
    # print(f"已保存对齐图像: {aligned_path}")

    # # 保存可视化（半透明重叠原图）
    # overlay = cv2.addWeighted(dst_orig, 0.5, aligned, 0.5, 0)
    # vis_path = os.path.join(output_dir, f"vis_{src_name}_to_{dst_name}.png")
    # cv2.imwrite(vis_path, overlay)
    # print(f"已保存可视化: {vis_path}")

    # # 保存红蓝色叠加可视化（与 orb_match.py 一致：fixed红色，aligned蓝色）
    # vis_image = np.zeros((dst_orig.shape[0], dst_orig.shape[1], 3), dtype=np.int32)
    # fixed_mask = (dst_orig != 0)
    # vis_image[fixed_mask] = [255, 0, 0]  # fixed 红色
    # aligned_mask = (aligned != 0)
    # vis_image[aligned_mask] += [0, 0, 255]  # aligned 蓝色
    # diff_path = os.path.join(output_dir, f"vis_diff_{src_name}_to_{dst_name}.png")
    # cv2.imwrite(diff_path, np.clip(vis_image, 0, 255).astype(np.uint8))
    # print(f"已保存红蓝色叠加: {diff_path}")

    ##260416 测试 修改了保存逻辑
    # 保存对齐图像
    aligned_path = os.path.join(output_dir, f"{src_name}.png")
    write_image(aligned_path, aligned)
    print(f"已保存对齐图像: {aligned_path}")

    return H_orig, aligned


#260416 学长的代码处理的是path,没办法直接拿给子图用,这里做一点输入输出的改动
def orb_one_shot_align_patches(src_orig: np.ndarray, dst_orig: np.ndarray) -> np.ndarray:
    """
    使用 ORB 一次定位对齐 src 到 dst(输入为图像)

    Args:
        src_orig: 源图像（将被变换）
        dst_orig: 目标图像（参考）

    Returns:
        H_orig: 3x3 仿射矩阵
    """
    print(f"=== ORB 一次定位对齐 ===")
    # print(f"源图像: {src_path}")
    # print(f"目标图像: {dst_path}")

    # # 读取原图
    # src_orig = read_image(src_path)
    # dst_orig = read_image(dst_path)
    # print(f"原图尺寸: src={src_orig.shape[1]}x{src_orig.shape[0]}, dst={dst_orig.shape[1]}x{dst_orig.shape[0]}")

    # resize 到短边 1024 用于特征匹配
    src, src_scale = resize_short_side(src_orig, 1024)
    dst, dst_scale = resize_short_side(dst_orig, 1024)
    print(f"Resize 后尺寸: src={src.shape[1]}x{src.shape[0]} (scale={src_scale:.3f}), dst={dst.shape[1]}x{dst.shape[0]} (scale={dst_scale:.3f})")

    # 使用 ORB 检测特征
    # orb = build_orb(n_features=5000)
    ##限制特征点数量
    # orb=build_orb(n_features=2000)
    # orb=build_orb(
    #     n_features=10000,
    #     fast_threshold=5
    # )
    orb=build_orb(
        n_features=5000,
        fast_threshold=10,
    )
    # orb=build_orb(
    #     n_features=5000,
    #     fast_threshold=10,
    #     patch_size=61,
    # )


    kp1, desc1 = orb.detectAndCompute(src, None)
    kp2, desc2 = orb.detectAndCompute(dst, None)

    # ##260416 临时 可视化特征点
    # img_kp_1 = cv2.drawKeypoints(
    #     src, kp1, None,
    #     color=(0,255,0),
    #     flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS
    # )
    # cv2.imshow("Keypoints", img_kp_1)
    # # img_kp_1_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v2\drawKeyPonits\src_kp.png"
    # # img_kp_1_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v3\drawKeyPonits\src_kp.png"
    # img_kp_1_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v4\drawKeyPonits\src_kp.png"
    # os.makedirs(os.path.dirname(img_kp_1_path), exist_ok=True)
    # cv2.imwrite(img_kp_1_path, img_kp_1)
    # # cv2.waitKey(0)
    # img_kp_2 = cv2.drawKeypoints(
    #     dst, kp2, None,
    #     color=(0,255,0),
    #     flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS
    # )
    # cv2.imshow("Keypoints", img_kp_2)
    # # cv2.waitKey(0)
    # # img_kp_2_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v2\drawKeyPonits\tar_kp.png"
    # # img_kp_2_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v3\drawKeyPonits\tar_kp.png"
    # img_kp_2_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v4\drawKeyPonits\tar_kp.png"
    # cv2.imwrite(img_kp_2_path, img_kp_2)
    # ##260416 临时 可视化匹配的特征点

    print(f"检测到特征点: src={len(kp1)}, dst={len(kp2)}")

    if desc1 is None or desc2 is None:
        print("错误: 未能提取 ORB 特征")
        return None, None

    # 匹配特征
    good_matches = match_descriptors(desc1, desc2, ratio=0.75)
    # good_matches = match_descriptors(desc1, desc2, ratio=0.6)
    print(f"好的匹配点: {len(good_matches)}")

    if len(good_matches) < 3:
        print("错误: 匹配点过少")
        return None, None
    
    # ##260416 临时 可视化匹配的特征点
    # goods_matches = [m for i, m in enumerate(good_matches)]
    # img_inliers = cv2.drawMatches(
    #     src, kp1,
    #     dst, kp2,
    #     goods_matches, None,
    #     flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    # )
    # # good_matches_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v2\drawMatches\good_matches.png"
    # # good_matches_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v3\drawMatches\good_matches.png"
    # good_matches_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v4\drawMatches\good_matches.png"
    # os.makedirs(os.path.dirname(good_matches_path), exist_ok=True)
    # # cv2.imshow("Inlier Matches", img_inliers)
    # cv2.imwrite(good_matches_path, img_inliers)
    # ##260616 临时 可视化匹配的特征点end

    # RANSAC 估计仿射变换
    H, mask = estimate_affine(kp1, kp2, good_matches, ransac_reproj_threshold=3.0)
    # H,mask=estimate_affine(kp1, kp2, good_matches, ransac_reproj_threshold=9.0)


    # ##260416 临时 可视化匹配的特征点
    # inlier_matches = [m for i, m in enumerate(good_matches) if mask[i]]
    # img_inliers = cv2.drawMatches(
    #     src, kp1,
    #     dst, kp2,
    #     inlier_matches, None,
    #     flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    # )
    # # inlier_matches_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v2\drawMatches\inlier_matches.png"
    # # inlier_matches_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v3\drawMatches\inlier_matches.png"
    # inlier_matches_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_v4\drawMatches\inlier_matches.png"
    # os.makedirs(os.path.dirname(inlier_matches_path), exist_ok=True)
    # # cv2.imshow("Inlier Matches", img_inliers)
    # cv2.imwrite(inlier_matches_path, img_inliers)
    # ##260416 临时 可视化匹配的特征点end

    if H is None:
        print("错误: RANSAC 估计失败")
        return None, None

    inlier_count = np.count_nonzero(mask) if mask is not None else 0
    print(f"内点数: {inlier_count}/{len(good_matches)} ({inlier_count/len(good_matches)*100:.1f}%)")

    # 计算反投误差（RANSAC 内点）
    backproj_error = compute_backprojection_error(kp1, kp2, good_matches, mask, H)
    print(f"反投误差: {backproj_error:.3f} px")

    # 将变换矩阵从 resize 后坐标 scale 回原图坐标
    H_orig = transform_matrix_scale(H, src_scale, src_scale, dst_scale, dst_scale)
    print(f"已 scale 变换矩阵回原图分辨率")

    # # 使用原图进行仿射变换
    # aligned = cv2.warpAffine(src_orig, H_orig[:2, :], (dst_orig.shape[1], dst_orig.shape[0]))

    # # 保存结果
    # os.makedirs(output_dir, exist_ok=True)

    # src_name = os.path.splitext(os.path.basename(src_path))[0]
    # dst_name = os.path.splitext(os.path.basename(dst_path))[0]

    # # 保存变换矩阵（包含反投误差）
    # matrix_path = os.path.join(output_dir, f"transform_{dst_name}_{backproj_error:.3f}.npy")
    # np.save(matrix_path, H_orig)
    # print(f"已保存变换矩阵: {matrix_path} (backproj_error={backproj_error:.3f})")

    # # 保存对齐图像
    # aligned_path = os.path.join(output_dir, f"aligned_{dst_name}.png")
    # write_image(aligned_path, aligned)
    # print(f"已保存对齐图像: {aligned_path}")

    # # 保存可视化（半透明重叠原图）
    # overlay = cv2.addWeighted(dst_orig, 0.5, aligned, 0.5, 0)
    # vis_path = os.path.join(output_dir, f"vis_{src_name}_to_{dst_name}.png")
    # cv2.imwrite(vis_path, overlay)
    # print(f"已保存可视化: {vis_path}")

    # # 保存红蓝色叠加可视化（与 orb_match.py 一致：fixed红色，aligned蓝色）
    # vis_image = np.zeros((dst_orig.shape[0], dst_orig.shape[1], 3), dtype=np.int32)
    # fixed_mask = (dst_orig != 0)
    # vis_image[fixed_mask] = [255, 0, 0]  # fixed 红色
    # aligned_mask = (aligned != 0)
    # vis_image[aligned_mask] += [0, 0, 255]  # aligned 蓝色
    # diff_path = os.path.join(output_dir, f"vis_diff_{src_name}_to_{dst_name}.png")
    # cv2.imwrite(diff_path, np.clip(vis_image, 0, 255).astype(np.uint8))
    # print(f"已保存红蓝色叠加: {diff_path}")

    # return H_orig, aligned
    ##260414 只需要拿到仿射变换矩阵就行
    return H_orig


def batch_align(src_folder: str, dst_folder: str, output_dir: str) -> int:
    """
    批量处理：一张 src 图对齐到多张 dst 图

    Args:
        src_folder: 源图像文件夹（只有一张图）
        dst_folder: 目标图像文件夹（多张图）
        output_dir: 输出目录

    Returns:
        成功处理的数量
    """
    # 获取 src 图像（只有一张）
    src_files = []
    for f in os.listdir(src_folder):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            src_files.append(os.path.join(src_folder, f))

    # 获取所有 dst 图像
    dst_files = []
    for f in os.listdir(dst_folder):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            dst_files.append(os.path.join(dst_folder, f))

    if len(src_files) == 0:
        print("错误: src 文件夹中没有图像")
        return 0

    src_path = src_files[0]
    print(f"源图像: {src_path}")
    print(f"目标图像数量: {len(dst_files)}")

    success = 0
    for dst_path in sorted(dst_files):
        print(f"\n处理: {os.path.basename(dst_path)}")
        try:
            # H, _ = orb_one_shot_align(src_path, dst_path, output_dir)
            ##260416 测试，先做一下多张图片对齐到一张图片
            H,_=orb_one_shot_align(dst_path,src_path, output_dir)
            ##260416 测试end
            if H is not None:
                success += 1
        except Exception as e:
            print(f"错误: {e}")

    return success


if __name__ == "__main__":
    # # 单张处理模式
    # dst_img_path = r"F:\chunhua_caiji\20260410\线路检测-漏失数据-0410_resized\OK\concat_40.jpg"
    # src_img_path = r"F:\chunhua_caiji\20260410\线路检测-漏失数据-0410_resized\NG\concat_40.jpg"
    # output_dir = r"D:\Circuit_compare\data_resized\output_0410"
    # H, aligned = orb_one_shot_align(src_img_path, dst_img_path, output_dir)
    # if H is not None:
    #     print("\n对齐成功!")
    #     print(f"变换矩阵:\n{H}")
    # else:
    #     print("\n对齐失败!")

    # # 文件夹批量处理模式
    # src_folder = r"F:\chunhua_caiji\20260410\线路检测-漏失数据-0410_resized\NG"
    # dst_folder = r"F:\chunhua_caiji\20260410\线路检测-漏失数据-0410_resized\OK"
    # output_dir = r"D:\Circuit_compare\data_resized\output_short_1024_0410"

    src_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch\front_concat_45\src"
    dst_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch\front_concat_45\tar"
    output_dir=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch\front_concat_45\tar_aligned"

    print("=" * 60)
    print("ORB 一次定位对齐 - 批量处理模式")
    print("=" * 60)

    success = batch_align(src_folder, dst_folder, output_dir)
    print(f"\n完成，成功处理 {success} 对图像")
