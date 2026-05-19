#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ORB 特征匹配和图像对齐组件
用于图像配准、特征提取和仿射变换估计
"""

import os
import re
import random
import time
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass

import cv2
import numpy as np

# ===================== 基础工具函数 =====================

def read_image(path: str) -> np.ndarray:
    """
    读取图像文件（始终以灰度读取）
    
    Args:
        path: 图像路径
    
    Returns:
        灰度图像数组
    
    Raises:
        FileNotFoundError: 无法读取图像
    """
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return img


def write_image(path: str, image: np.ndarray) -> None:
    """
    保存图像到文件
    
    Args:
        path: 保存路径
        image: 图像数组
    """
    ext = os.path.splitext(path)[1].lower()
    encode_param = []
    if ext in [".jpg", ".jpeg"]:
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    
    to_write = image
    if len(image.shape) == 3 and image.shape[2] == 3:
        to_write = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    _, buf = cv2.imencode(ext if ext else ".png", to_write, encode_param)
    buf.tofile(path)


def build_sift(n_features: int) -> cv2.SIFT:
    """
    创建 SIFT 检测器 / 描述子
    """
    try:
        sift = cv2.SIFT_create(
            nfeatures=n_features if n_features > 0 else 0,
            nOctaveLayers=3,
            contrastThreshold=0.04,
            edgeThreshold=12,
            sigma=1.6,
        )
    except AttributeError:
        raise RuntimeError("需要安装 opencv-contrib-python 才能使用 SIFT")
    return sift


def extract_number_from_filename(filename: str) -> Optional[int]:
    """
    从文件名中提取数字索引
    
    Args:
        filename: 文件名
    
    Returns:
        提取的数字索引，找不到返回 None
    """
    match = re.search(r'_(\d+)_pred\.', filename)
    if match:
        return int(match.group(1))
    match = re.search(r'sliced_(\d+)\.', filename)
    if match:
        return int(match.group(1))
    match = re.search(r'_(\d+)\.(png|jpg|jpeg)$', filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def extract_index_from_image_name(image_name: str) -> Optional[str]:
    """
    从图片名中提取最后一个下划线后的数字，用于匹配预存ORB特征文件夹
    
    Args:
        image_name: 图片名（不含扩展名），例如 "concat_16"
    
    Returns:
        提取的数字字符串，例如 "16"，找不到返回 None
    """
    # 找到最后一个下划线的位置
    last_underscore_idx = image_name.rfind('_')
    if last_underscore_idx == -1:
        return None
    
    # 提取最后一个下划线后的部分
    suffix = image_name[last_underscore_idx + 1:]
    
    # 检查是否为纯数字
    if suffix.isdigit():
        return suffix
    
    return None


def find_images_by_index(folder: str) -> Dict[int, str]:
    """
    按索引查找图像文件
    
    Args:
        folder: 文件夹路径
    
    Returns:
        索引到图像路径的映射
    """
    result = {}
    if not os.path.isdir(folder):
        print(f"警告: 文件夹不存在: {folder}")
        return result
    
    for filename in os.listdir(folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            index = extract_number_from_filename(filename)
            if index is not None:
                full_path = os.path.join(folder, filename)
                if index not in result:
                    result[index] = full_path
    return result


# ===================== ORB 特征相关 =====================

def build_orb(
    n_features: int,
    scale_factor: float = 1.2,
    n_levels: int = 8,
    edge_threshold: int = 31,
    first_level: int = 0,
    wta_k: int = 2,
    score_type: int = cv2.ORB_HARRIS_SCORE,
    patch_size: int = 31,
    fast_threshold: int = 20
) -> cv2.ORB:
    """
    创建 ORB 检测器
    
    Args:
        n_features: 特征点最大数量
        scale_factor: 金字塔层之间的缩放因子
        n_levels: 金字塔层数
        edge_threshold: 边缘阈值
        first_level: 金字塔的起始层级
        wta_k: 产生定向 BRIEF 描述子的点数
        score_type: 评分类型
        patch_size: 描述子 patch 大小
        fast_threshold: FAST 角点检测阈值
    
    Returns:
        ORB 检测器
    """
    n = n_features if n_features > 0 else 10000
    return cv2.ORB_create(
        nfeatures=n,
        scaleFactor=scale_factor,
        nlevels=n_levels,
        edgeThreshold=edge_threshold,
        firstLevel=first_level,
        WTA_K=wta_k,
        scoreType=score_type,
        patchSize=patch_size,
        fastThreshold=fast_threshold
    )


def load_orb_from_xml(xml_path: str) -> Tuple[Optional[list], Optional[np.ndarray], Optional[dict]]:
    """
    从 XML 文件读取预保存的 ORB 特征
    
    Args:
        xml_path: XML 文件路径
    
    Returns:
        (keypoints_list, descriptors, info_dict)
        info_dict 包含: {'center_x', 'center_y', 'box_size', 'scale'}
    """
    if not os.path.exists(xml_path):
        print(f"警告: XML文件不存在: {xml_path}")
        return None, None, None
    
    try:
        fs = cv2.FileStorage(xml_path, cv2.FileStorage_READ)
        keypoints_mat = fs.getNode("keypoint").mat()
        descriptors = fs.getNode("descroption").mat()
        info_mat = fs.getNode("info").mat()
        fs.release()
        
        if keypoints_mat is None or descriptors is None or info_mat is None:
            print(f"警告: XML文件格式错误: {xml_path}")
            return None, None, None
        
        keypoints = []
        for i in range(keypoints_mat.shape[0]):
            kp = cv2.KeyPoint(
                x=float(keypoints_mat[i, 0]),
                y=float(keypoints_mat[i, 1]),
                size=float(keypoints_mat[i, 2]),
                angle=float(keypoints_mat[i, 3]),
                response=float(keypoints_mat[i, 4]),
                octave=int(keypoints_mat[i, 5]),
                class_id=int(keypoints_mat[i, 6])
            )
            keypoints.append(kp)
        
        info_dict = {
            'center_x': float(info_mat[0, 0]),
            'center_y': float(info_mat[0, 1]),
            'box_size': float(info_mat[0, 2]),
            'scale': float(info_mat[0, 3])
        }
        
        return keypoints, descriptors, info_dict
        
    except Exception as e:
        print(f"读取XML文件失败 {xml_path}: {e}")
        return None, None, None


def match_descriptors(desc1: np.ndarray, desc2: np.ndarray, ratio: float, use_sift: bool = False) -> list:
    """
    使用 BF 匹配器进行描述子匹配
    
    Args:
        desc1: 第一组描述子
        desc2: 第二组描述子
        ratio: Lowe's ratio 阈值
        use_sift: 是否使用SIFT（True使用L2距离，False使用Hamming距离）
    
    Returns:
        好的匹配列表
    """
    if use_sift:
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    else:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def estimate_affine(
    keypoints1: list,
    keypoints2: list,
    matches: list,
    ransac_reproj_threshold: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    使用 RANSAC 估计仿射变换矩阵
    
    Args:
        keypoints1: 第一组关键点
        keypoints2: 第二组关键点
        matches: 匹配列表
        ransac_reproj_threshold: RANSAC 重投影阈值
    
    Returns:
        (3x3 仿射矩阵, 内点 mask)
    """
    if len(matches) < 3:
        return None, None
    
    pts1 = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    
    H, mask = cv2.estimateAffine2D(
        pts1, pts2, 
        method=cv2.RANSAC, 
        ransacReprojThreshold=ransac_reproj_threshold
    )
    
    if H is not None:
        H = np.vstack([H, [0, 0, 1]])
    
    return H, mask


# ===================== 图像缩放和变换 =====================

def resize_short_side(image: np.ndarray, short_side: int) -> Tuple[np.ndarray, float]:
    """
    按短边缩放图像
    
    Args:
        image: 输入图像
        short_side: 目标短边长度
    
    Returns:
        (缩放后的图像, 缩放比例)
    """
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return image, 1.0
    
    scale = short_side / min(h, w)
    if scale == 1.0:
        return image, 1.0
    
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    return resized, scale


def transform_matrix_scale(
    H: np.ndarray,
    moving_scale_x: float,
    moving_scale_y: float,
    fixed_scale_x: float = 1.0,
    fixed_scale_y: float = 1.0
) -> np.ndarray:
    """
    将变换矩阵从缩放坐标系转换到原始坐标系
    
    Args:
        H: 变换矩阵
        moving_scale_x: moving 图像 X 方向缩放
        moving_scale_y: moving 图像 Y 方向缩放
        fixed_scale_x: fixed 图像 X 方向缩放
        fixed_scale_y: fixed 图像 Y 方向缩放
    
    Returns:
        转换后的变换矩阵
    """
    T_moving = np.array([
        [moving_scale_x, 0, 0],
        [0, moving_scale_y, 0],
        [0, 0, 1]
    ], dtype=np.float64)
    
    T_fixed_inv = np.array([
        [1.0 / fixed_scale_x, 0, 0],
        [0, 1.0 / fixed_scale_y, 0],
        [0, 0, 1]
    ], dtype=np.float64)
    
    return T_fixed_inv @ H @ T_moving


def extract_patch(image: np.ndarray, x: int, y: int, size: int) -> Optional[np.ndarray]:
    """
    从图像中提取 patch
    
    Args:
        image: 输入图像
        x: 左上角 X 坐标
        y: 左上角 Y 坐标
        size: patch 大小
    
    Returns:
        提取的 patch，如果超出边界返回 None
    """
    h, w = image.shape[:2]
    if x < 0 or y < 0 or x + size > w or y + size > h:
        return None
    return image[y:y+size, x:x+size]


# ===================== 对齐参数和函数 =====================

@dataclass
class AlignParams:
    """对齐参数配置"""
    coarse_short_side: int = 128
    patch_size: int = 1024
    num_patches: int = 50
    n_features: int = 0
    ratio: float = 0.8
    ransac_thresh: float = 3.0
    um_per_pixel_moving: float = 3.5
    um_per_pixel_fixed: float = 3.5
    use_dynamic_threshold: bool = False
    scale: float = 0.25
    num_candidates: int = 100
    # ORB 参数
    orb_scale_factor: float = 1.2
    orb_n_levels: int = 8
    orb_edge_threshold: int = 31
    orb_first_level: int = 0
    orb_wta_k: int = 2
    orb_score_type: int = cv2.ORB_HARRIS_SCORE
    orb_patch_size: int = 31
    orb_fast_threshold: int = 20
    is_debug: bool = False


def coarse_align(
    moving: np.ndarray,
    fixed: np.ndarray,
    short_side: int = 128,
    n_features: int = 0,
    ratio: float = 0.8,
    ransac_thresh: float = 3.0,
    um_per_pixel_moving: float = 3.5,
    um_per_pixel_fixed: float = 3.5,
    orb_scale_factor: float = 1.2,
    orb_n_levels: int = 8,
    orb_edge_threshold: int = 31,
    orb_first_level: int = 0,
    orb_wta_k: int = 2,
    orb_score_type: int = cv2.ORB_HARRIS_SCORE,
    orb_patch_size: int = 31,
    orb_fast_threshold: int = 20
) -> Optional[np.ndarray]:
    """
    粗对齐：resize 到小尺寸后进行 SIFT 匹配
    
    Args:
        moving: 移动图像
        fixed: 固定图像
        short_side: 缩放后的短边长度
        n_features: SIFT特征点数量（0表示不限制）
        ratio: Lowe's ratio 阈值
        ransac_thresh: RANSAC 重投影阈值
        um_per_pixel_moving: moving图像每像素微米数
        um_per_pixel_fixed: fixed图像每像素微米数
        其他ORB参数保留以保持接口兼容性，但不会被使用
    
    Returns:
        3x3 仿射变换矩阵，失败返回 None
    """
    print("  步骤1: 粗对齐（resize到小尺寸，DPI对齐，使用SIFT）...")
    
    fixed_resized, fixed_scale = resize_short_side(fixed, short_side)
    target_scale = fixed_scale * (um_per_pixel_moving / um_per_pixel_fixed)
    
    moving_resized = cv2.resize(
        moving,
        (int(round(moving.shape[1] * target_scale)), int(round(moving.shape[0] * target_scale))),
        interpolation=cv2.INTER_LINEAR
    )
    moving_scale = target_scale

    print(f"    调试信息: resize后图像尺寸 - moving: {moving_resized.shape}, fixed: {fixed_resized.shape}")

    # 使用 SIFT 进行粗对齐（与 main/sift_ori_debug_presave_hot.py 一致）
    sift = build_sift(n_features)
    
    kp1, desc1 = sift.detectAndCompute(moving_resized, None)
    kp2, desc2 = sift.detectAndCompute(fixed_resized, None)

    print(f"    检测到关键点数量: moving={len(kp1) if kp1 is not None else 0}, fixed={len(kp2) if kp2 is not None else 0}")
    
    if desc1 is None or desc2 is None:
        print("    警告: 未能在resize后的图像中检测到足够的 SIFT 特征")
        return None

    good_matches = match_descriptors(desc1, desc2, ratio, use_sift=True)
    if len(good_matches) < 3:
        print(f"    警告: 有效匹配过少: {len(good_matches)} (<3)")
        return None

    H_resized, mask = estimate_affine(kp1, kp2, good_matches, ransac_thresh)
    if H_resized is None:
        print("    警告: RANSAC 未能估计到有效的变换矩阵")
        return None

    H_coarse = transform_matrix_scale(H_resized, moving_scale, moving_scale, fixed_scale, fixed_scale)
    print(f"    成功，内点数: {np.count_nonzero(mask) if mask is not None else 0}")
    
    return H_coarse


def hierarchical_align(
    moving: np.ndarray,
    fixed: np.ndarray,
    params: AlignParams,
    presaved_sift_folder: Optional[str] = None,
    moving_image_name: Optional[str] = None,
    is_debug: bool = False,
    output_folder: str = ".",
    index: int = 0
) -> Optional[np.ndarray]:
    """
    分层对齐流程
    
    Args:
        moving: 移动图像（灰度）
        fixed: 固定图像（灰度）
        params: 对齐参数
        presaved_sift_folder: 预保存 ORB 特征文件夹
        moving_image_name: 移动图像名称
        is_debug: 是否输出调试信息
        output_folder: 输出文件夹
        index: 图像索引
    
    Returns:
        3x3 仿射变换矩阵，失败返回 None
    """
    # 确保为灰度
    if len(moving.shape) == 3:
        moving = cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY)
    if len(fixed.shape) == 3:
        fixed = cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY)
    coarse_start_time = time.time()
    print(f"  粗对齐开始时间: {coarse_start_time}")
    # 粗对齐
    H_coarse = coarse_align(
        moving, fixed,
        short_side=params.coarse_short_side,
        n_features=params.n_features,
        ratio=params.ratio,
        ransac_thresh=params.ransac_thresh,
        um_per_pixel_moving=params.um_per_pixel_moving,
        um_per_pixel_fixed=params.um_per_pixel_fixed,
        orb_scale_factor=params.orb_scale_factor,
        orb_n_levels=params.orb_n_levels,
        orb_edge_threshold=params.orb_edge_threshold,
        orb_first_level=params.orb_first_level,
        orb_wta_k=params.orb_wta_k,
        orb_score_type=params.orb_score_type,
        orb_patch_size=params.orb_patch_size,
        orb_fast_threshold=params.orb_fast_threshold,
    )
    coarse_end_time = time.time()
    print(f"  粗对齐结束时间: {coarse_end_time}")
    print(f"  粗对齐时间: {coarse_end_time - coarse_start_time}")
    if H_coarse is None:
        print("  粗对齐失败，无法继续")
        return None

    # 应用粗对齐
    print(f"  步骤2: 应用粗对齐矩阵到moving原图...")
    moving_coarse_aligned = cv2.warpAffine(
        moving, H_coarse[:2, :], (fixed.shape[1], fixed.shape[0])
    )

    # ##260416 临时:缓存中间粗对齐结果
    # if is_debug:
    #     coarse_aligned_folder = r"C:\Users\15387\projects\orb\Circuit_compare\test\coarse_aligned"
    #     os.makedirs(coarse_aligned_folder, exist_ok=True)
    #     write_image(os.path.join(coarse_aligned_folder, f"{index}_coarse_aligned.png"), moving_coarse_aligned)

    # 检查是否使用预保存的 ORB 特征
    use_presaved = False
    xml_files = []
    orb_feature_folder_name = None
    
    if presaved_sift_folder is not None and moving_image_name is not None:
        # 从图片名中提取最后一个下划线后的数字
        index_str = extract_index_from_image_name(moving_image_name)
        if index_str:
            orb_feature_folder_name = str(f"sliced_{index_str}")
            sift_subfolder = os.path.join(presaved_sift_folder, orb_feature_folder_name)
            print(f"  尝试匹配预存ORB特征: 图片名={moving_image_name}, 提取索引={index_str}, 查找文件夹={sift_subfolder}")
        else:
            # 如果提取不到数字，回退到使用完整图片名
            orb_feature_folder_name = moving_image_name
            sift_subfolder = os.path.join(presaved_sift_folder, orb_feature_folder_name)
            print(f"  无法从图片名提取索引，使用完整图片名: {moving_image_name}")
        
        if os.path.exists(sift_subfolder):
            xml_files = sorted([f for f in os.listdir(sift_subfolder) if f.endswith('.xml')])
            if len(xml_files) > 0:
                use_presaved = True
                print(f"  步骤3: 使用预保存的ORB特征进行匹配（{len(xml_files)}个文件）...")
            else:
                print(f"  警告: 在预存ORB特征文件夹中未找到XML文件: {sift_subfolder}")
                print(f"  将回退到随机采样模式")
        else:
            print(f"  警告: 预存ORB特征子文件夹不存在: {sift_subfolder}")
            print(f"  将回退到随机采样模式")
    elif presaved_sift_folder is not None:
        print(f"  警告: 指定了预存ORB特征文件夹，但moving_image_name为None")
        print(f"  将回退到随机采样模式")
    
    all_moving_points = []
    all_fixed_points = []
    fixed_h, fixed_w = fixed.shape[:2]
    
    if use_presaved:
        # 使用预保存的 ORB 特征
        orb = build_orb(
            params.n_features, params.orb_scale_factor, params.orb_n_levels,
            params.orb_edge_threshold, params.orb_first_level, params.orb_wta_k,
            params.orb_score_type, params.orb_patch_size, params.orb_fast_threshold
        )
        
        # 使用之前确定的文件夹名
        if orb_feature_folder_name is None:
            orb_feature_folder_name = moving_image_name
        sift_subfolder = os.path.join(presaved_sift_folder, orb_feature_folder_name)
        matched_regions = 0
        
        for idx, xml_file in enumerate(xml_files[:params.num_patches]):
            xml_path = os.path.join(sift_subfolder, xml_file)
            
            kp_moving, desc_moving, info = load_orb_from_xml(xml_path)
            if kp_moving is None or desc_moving is None or info is None:
                continue
            
            center_x_orig = info['center_x']
            center_y_orig = info['center_y']
            hot_box_size = info['box_size']
            hot_scale = info['scale']
            
            # 映射到 fixed 坐标系
            center_moving_homo = np.array([center_x_orig, center_y_orig, 1.0])
            center_fixed_homo = H_coarse @ center_moving_homo
            center_fixed = center_fixed_homo[:2] / center_fixed_homo[2]
            
            box_half = int(hot_box_size / 2)
            x1 = int(center_fixed[0] - box_half)
            y1 = int(center_fixed[1] - box_half)
            x2 = int(center_fixed[0] + box_half)
            y2 = int(center_fixed[1] + box_half)
            
            # 边界检查
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(fixed_w, x2)
            y2 = min(fixed_h, y2)
            
            if x2 - x1 < 100 or y2 - y1 < 100:
                continue
            
            fixed_patch = fixed[y1:y2, x1:x2]
            target_size = int(round(hot_box_size * hot_scale))
            fixed_patch_resized = cv2.resize(fixed_patch, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            
            kp_fixed_resized, desc_fixed = orb.detectAndCompute(fixed_patch_resized, None)
            
            if desc_fixed is None or len(kp_fixed_resized) < 3:
                continue
            
            good_matches = match_descriptors(desc_moving, desc_fixed, params.ratio)
            
            if len(good_matches) < 3:
                continue
            
            patch_w = x2 - x1
            patch_h = y2 - y1
            scale_x = patch_w / target_size
            scale_y = patch_h / target_size
            
            for match in good_matches:
                moving_pt_scaled = kp_moving[match.queryIdx].pt
                moving_pt = np.array([
                    moving_pt_scaled[0] / hot_scale,
                    moving_pt_scaled[1] / hot_scale
                ])
                
                fixed_pt_resized = kp_fixed_resized[match.trainIdx].pt
                fixed_pt_patch = np.array([
                    fixed_pt_resized[0] * scale_x,
                    fixed_pt_resized[1] * scale_y
                ])
                fixed_pt = np.array([
                    fixed_pt_patch[0] + x1,
                    fixed_pt_patch[1] + y1
                ])
                
                all_moving_points.append(moving_pt)
                all_fixed_points.append(fixed_pt)
            
            matched_regions += 1
        
        print(f"  完成特征匹配，共处理 {matched_regions} 个区域，总匹配点对: {len(all_moving_points)}")
    
    else:
        # 随机采样模式
        print(f"  步骤3: 随机采样{params.num_candidates}个区域...")
        
        moving_h, moving_w = moving_coarse_aligned.shape[:2]
        max_x = max(0, fixed_w - params.patch_size)
        max_y = max(0, fixed_h - params.patch_size)
        
        if max_x <= 0 or max_y <= 0:
            print("    警告: fixed图像太小，无法采样patch")
            return H_coarse
        
        # 缩放图像
        fixed_resized = cv2.resize(
            fixed, 
            (int(fixed_w * params.scale), int(fixed_h * params.scale)),
            interpolation=cv2.INTER_AREA
        )
        moving_resized = cv2.resize(
            moving_coarse_aligned,
            (int(moving_w * params.scale), int(moving_h * params.scale)),
            interpolation=cv2.INTER_AREA
        )
        
        # 候选区域采样
        candidate_patches = []
        orb = build_orb(params.n_features)
        
        for i in range(params.num_candidates):
            fixed_x = random.randint(0, max_x)
            fixed_y = random.randint(0, max_y)
            
            fixed_patch = extract_patch(
                fixed_resized,
                int(fixed_x * params.scale),
                int(fixed_y * params.scale),
                params.patch_size
            )
            if fixed_patch is None:
                continue
            
            moving_patch = extract_patch(
                moving_resized,
                int(fixed_x * params.scale),
                int(fixed_y * params.scale),
                params.patch_size
            )
            if moving_patch is None:
                continue
            
            # 计算描述子数量
            kp, desc = orb.detectAndCompute(moving_patch, None)
            desc_count = len(desc) if desc is not None else 0
            
            candidate_patches.append({
                'fixed_x': fixed_x,
                'fixed_y': fixed_y,
                'fixed_patch': fixed_patch,
                'moving_patch': moving_patch,
                'desc_count': desc_count
            })
        
        if len(candidate_patches) == 0:
            print("    警告: 未能提取到有效的patch")
            return H_coarse
        
        # 选择描述子最多的区域
        candidate_patches.sort(key=lambda x: x['desc_count'], reverse=True)
        selected_patches = candidate_patches[:params.num_patches]
        
        print(f"  步骤4: 选择描述子最多的前{len(selected_patches)}个区域进行匹配...")
        
        for patch_info in selected_patches:
            fixed_x = patch_info['fixed_x']
            fixed_y = patch_info['fixed_y']
            fixed_patch = patch_info['fixed_patch']
            moving_patch = patch_info['moving_patch']
            
            # 在 patch 上进行特征匹配
            kp1, desc1 = orb.detectAndCompute(moving_patch, None)
            kp2, desc2 = orb.detectAndCompute(fixed_patch, None)
            
            if desc1 is None or desc2 is None or len(desc1) < 3 or len(desc2) < 3:
                continue
            
            good_matches = match_descriptors(desc1, desc2, params.ratio)
            if len(good_matches) < 3:
                continue
            
            for match in good_matches:
                moving_pt_patch = np.array([kp1[match.queryIdx].pt[0], kp1[match.queryIdx].pt[1]])
                fixed_pt_patch = np.array([kp2[match.trainIdx].pt[0], kp2[match.trainIdx].pt[1]])
                
                # 转换到原图坐标
                fixed_pt_global = np.array([
                    fixed_pt_patch[0] / params.scale + fixed_x,
                    fixed_pt_patch[1] / params.scale + fixed_y
                ], dtype=np.float64)
                
                moving_pt_in_fixed = np.array([
                    moving_pt_patch[0] / params.scale + fixed_x,
                    moving_pt_patch[1] / params.scale + fixed_y,
                    1.0
                ], dtype=np.float64)
                
                moving_pt_global_homogeneous = np.linalg.inv(H_coarse) @ moving_pt_in_fixed
                moving_pt_global = np.array([
                    moving_pt_global_homogeneous[0] / moving_pt_global_homogeneous[2],
                    moving_pt_global_homogeneous[1] / moving_pt_global_homogeneous[2]
                ])
                
                all_moving_points.append(moving_pt_global)
                all_fixed_points.append(fixed_pt_global)
    
    # RANSAC 估计最终变换矩阵
    print(f"  步骤5: 使用RANSAC从{len(all_moving_points)}个匹配点对计算全局仿射变换矩阵...")
    
    if len(all_moving_points) < 3:
        print("  警告: 收集到的匹配点对太少，使用粗对齐结果")
        return H_coarse
    
    pts_moving = np.float32(all_moving_points).reshape(-1, 1, 2)
    pts_fixed = np.float32(all_fixed_points).reshape(-1, 1, 2)
    
    ransac_thresh = params.ransac_thresh
    if params.use_dynamic_threshold:
        max_dim = max(fixed.shape[0], fixed.shape[1], moving.shape[0], moving.shape[1])
        dynamic_thresh = max(ransac_thresh, max_dim * 0.0005)
        dynamic_thresh = min(dynamic_thresh, max_dim * 0.002)
        ransac_thresh = dynamic_thresh
        print(f"    使用动态RANSAC阈值: {ransac_thresh:.2f}")
    
    ##260413 尝试替换
    H_fine, mask = cv2.estimateAffine2D(
        pts_moving, pts_fixed,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh
    )
    # H_fine,mask=cv2.estimateAffinePartial2D(
    #     pts_moving, pts_fixed,
    #     method=cv2.RANSAC,
    #     ransacReprojThreshold=ransac_thresh
    # )
    H_fine_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_affineMatrix\without_SH.npy"
    # H_fine_path=r"C:\Users\15387\projects\orb\Circuit_compare\test_affineMatrix\with_SH.npy"
    np.save(H_fine_path, H_fine)
    ##260413 尝试替换end

    
    if H_fine is None:
        print("  警告: RANSAC估计失败，使用粗对齐结果")
        return H_coarse
    
    H_fine = np.vstack([H_fine, [0, 0, 1]])
    inlier_count = np.count_nonzero(mask) if mask is not None else len(all_moving_points)
    inlier_ratio = inlier_count / len(all_moving_points) * 100
    print(f"  成功，内点数: {inlier_count}/{len(all_moving_points)} ({inlier_ratio:.1f}%)")
    
    return H_fine


def align_images(
    moving: np.ndarray,
    fixed: np.ndarray,
    params: AlignParams
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    对齐两张图像
    
    Args:
        moving: 移动图像
        fixed: 固定图像
        params: 对齐参数
    
    Returns:
        (3x3 仿射矩阵, 对齐后的图像)，失败返回 (None, None)
    """
    if len(moving.shape) == 3:
        moving = cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY)
    if len(fixed.shape) == 3:
        fixed = cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY)
    
    H = hierarchical_align(moving, fixed, params)
    
    if H is None:
        return None, None
    
    aligned = cv2.warpAffine(moving, H[:2, :], (fixed.shape[1], fixed.shape[0]))
    return H, aligned


def process_single_pair(
    moving_path: str,
    fixed_path: str,
    output_dir: str,
    index: int,
    params: AlignParams,
    presaved_sift_folder: Optional[str] = None,
    is_debug: bool = False
) -> bool:
    """
    处理单个图像对
    
    Args:
        moving_path: 移动图像路径
        fixed_path: 固定图像路径
        output_dir: 输出目录
        index: 图像索引
        params: 对齐参数
        presaved_sift_folder: 预保存 ORB 特征文件夹
        is_debug: 是否输出调试信息
    
    Returns:
        是否成功
    """
    try:
        print(f"\n处理序号 {index}:")
        print(f"  移动图: {moving_path}")
        print(f"  固定图: {fixed_path}")

        moving = read_image(moving_path)
        fixed = read_image(fixed_path)

        print(f"  移动图尺寸: {moving.shape[1]}x{moving.shape[0]}")
        print(f"  固定图尺寸: {fixed.shape[1]}x{fixed.shape[0]}")

        moving_image_name = os.path.splitext(os.path.basename(moving_path))[0]
        
        H_final = hierarchical_align(
            moving, fixed, params,
            presaved_sift_folder=presaved_sift_folder,
            moving_image_name=moving_image_name,
            output_folder=output_dir,
            index=index
        )

        if H_final is None:
            print("  ✗ 对齐失败")
            return False

        aligned = cv2.warpAffine(
            moving, H_final[:2, :], (fixed.shape[1], fixed.shape[0])
        )
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存变换矩阵
        npy_path = os.path.join(output_dir, f"transform_{index}.npy")
        np.save(npy_path, H_final)
        print(f"  ✓ 已保存变换矩阵: {npy_path}")

        # 保存可视化结果
        vis_image = np.zeros((fixed.shape[0], fixed.shape[1], 3), dtype=np.int32)
        fixed_mask = (fixed != 0)
        vis_image[fixed_mask] = [255, 0, 0]
        aligned_mask = (aligned != 0)
        vis_image[aligned_mask] += [0, 0, 255]
        vis_image_uint8 = np.clip(vis_image, 0, 255).astype(np.uint8)
        
        from PIL import Image
        vis_image_pil = Image.fromarray(vis_image_uint8, mode='RGB')
        vis_path = os.path.join(output_dir, f"concat_{index}.png")
        vis_image_pil.save(vis_path)
        print(f"  ✓ 已保存可视化结果: {vis_path}")

        return True

    except Exception as e:
        print(f"  ✗ 处理失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def batch_align(
    moving_folder: str,
    fixed_folder: str,
    output_dir: str,
    params: AlignParams,
    presaved_sift_folder: Optional[str] = None,
    is_debug: bool = False
) -> int:
    """
    批量对齐图像
    
    Args:
        moving_folder: 移动图像文件夹
        fixed_folder: 固定图像文件夹
        output_dir: 输出目录
        params: 对齐参数
        presaved_sift_folder: 预保存 ORB 特征文件夹
        is_debug: 是否输出调试信息
    
    Returns:
        成功处理的图像对数量
    """
    moving_images = find_images_by_index(moving_folder)
    fixed_images = find_images_by_index(fixed_folder)
    
    common_indices = sorted(set(moving_images.keys()) & set(fixed_images.keys()))
    
    print(f"找到 {len(moving_images)} 张移动图片")
    print(f"找到 {len(fixed_images)} 张固定图片")
    print(f"匹配的图片对: {len(common_indices)} 对")
    
    if len(common_indices) == 0:
        print("警告: 没有找到匹配的图片对！")
        return 0
    
    success_count = 0
    for idx in common_indices:
        if process_single_pair(
            moving_images[idx],
            fixed_images[idx],
            output_dir,
            idx,
            params,
            presaved_sift_folder,
            is_debug
        ):
            success_count += 1
    
    return success_count


if __name__ == "__main__":
    """
    示例入口：
      - 使用 SIFT 进行第一次粗定位
      - 使用 ORB 进行第二步精定位
      - 根据索引（如 concat_1 / sliced_1）匹配 moving / fixed 图像
    请根据自己的路径修改下面示例参数后直接运行本文件。
    """
    # ===== 用户需根据实际数据修改的路径 =====
    # moving_folder: Gerber 切片（作为 moving）
    # moving_folder = r"F:\chunhua_test\1219gerber\export\dm1123\front\match_sliced"
    moving_folder=r"C:\Users\15387\projects\orb\Circuit_compare\src_svm"
    # fixed_folder: SVM 二值图或其他 CAM 图（作为 fixed）
    # fixed_folder = r"F:\chunhua_caiji\1219\线路-淳华-DM1123-外层-1219-1\正面_resized\1_svm_bagging"
    fixed_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_svm"
    # 输出变换矩阵与（可选）对齐图像的目录
    # output_dir = r"F:\chunhua_caiji\1219\线路-淳华-DM1123-外层-1219-1\正面_resized\1_orb_sift_corse"
    output_dir=r"C:\Users\15387\projects\orb\Circuit_compare\test_affineMatrix"
    # 预保存 ORB 特征的文件夹（如有则填写，没有可设为 None）
    # presaved_sift_folder = r"F:\chunhua_test\1219gerber\export\dm1123\front\match_orb"
    presaved_sift_folder = None

    # ===== 对齐参数示例 =====
    align_params = AlignParams(
        coarse_short_side=512,       # SIFT 粗定位时的短边尺寸
        patch_size=614,              # ORB 精定位 patch 大小
        num_patches=100,             # ORB 精定位 patch 数量
        n_features=0,                # 0 表示使用默认 / 尽可能多的特征
        ratio=0.8,                   # SIFT / ORB 匹配 ratio
        ransac_thresh=10.0,          # RANSAC 阈值
        um_per_pixel_moving=10.0,    # DPI 信息（如不清楚可保持一致）
        um_per_pixel_fixed=10.0,
        scale=0.3,                   # ORB 精定位中用于候选区域采样的缩放
        use_dynamic_threshold=False, # 是否使用动态 RANSAC 阈值
    )

    print("=" * 60)
    print("SIFT+ORB 图像对齐示例（orb_match_sift_corse）")
    print("=" * 60)
    print(f"moving_folder : {moving_folder}")
    print(f"fixed_folder  : {fixed_folder}")
    print(f"output_dir    : {output_dir}")
    print(f"presaved_sift : {presaved_sift_folder}")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)
    start_time = time.time()
    success = batch_align(
        moving_folder=moving_folder,
        fixed_folder=fixed_folder,
        output_dir=output_dir,
        params=align_params,
        presaved_sift_folder=presaved_sift_folder,
        is_debug=False,
    )
    print(f"\n对齐完成，成功处理 {success} 对图片，用时 {time.time() - start_time:.2f} 秒")
