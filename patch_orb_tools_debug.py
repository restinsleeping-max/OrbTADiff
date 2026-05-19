import cv2
import os
import numpy as np
from tqdm import tqdm
import time
import torch
from typing import Tuple,List,Optional

from locate_circuit import orb_one_shot_align_patches
# from patch_orb_tools import align_patches_affine_tensor_ct,split_into_patches_tenosr
# from patch_orb_tools import align_patches_txty
# from patch_orb_tools import align_patches_mask,extract_patches_by_coords
from save_statistic import *
from patch_orb_tools import align_patches_affine_tensor_ct_totalMask,extract_patches_by_coords,split_into_patches_tenosr


def _as_valid_mask(mask: Optional[np.ndarray], shape: Tuple[int, int], name: str) -> Optional[np.ndarray]:
    """
    将 bool、0/1、0/255 等形式的 mask 统一为 bool mask。
    """
    if mask is None:
        return None
    assert mask.ndim == 2, f"{name} 必须是灰度/二维数组"
    assert mask.shape == shape, f"{name} shape 必须是 {shape}, 当前为 {mask.shape}"
    return mask > 0


def _build_masked_image(image: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """
    按当前 debug 流程构造均值化后 masked 图。
    """
    image_center = image.astype(np.float32) - np.mean(image)
    if mask is None:
        return image_center.astype(np.float32)

    valid_mask = mask > 0
    masked = np.zeros_like(image_center, dtype=np.float32)
    masked[valid_mask] = image_center[valid_mask]
    return masked


def build_diff_record_from_aligned_patches(
        ref_image: np.ndarray,
        tar_align: np.ndarray,
        matrix_list: List[np.ndarray],
        coords: List[Tuple[int, int]],
        patch_size: int = 512,
        ref_mask: Optional[np.ndarray] = None,
        tar_align_mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    使用二阶段 patch 平移矩阵构造整图级连续差异图。

    Args:
        ref_image: 参考灰度图，shape 为 (H, W)。
        tar_align: 已经 ORB 粗对齐到 ref_image 坐标系的测试灰度图。
        matrix_list: align_patches_affine_tensor_ct_totalMask 返回的 patch 级 2x3 矩阵。
        coords: split_into_patches_tenosr 返回的左上角坐标列表，坐标顺序为 (y, x)。
        patch_size: patch 边长。
        ref_mask: 可选参考图有效区域 mask，支持 bool、0/1、0/255。
        tar_align_mask: 可选已 ORB warp 到 ref 坐标系的 tar mask。

    Returns:
        diff_record: np.float32 整图连续差异强度图。
        tar_aligned_patches: 使用 matrix_list 对 tar_align 原图 patch warp 后的列表。
    """
    assert ref_image.ndim == 2, "ref_image 必须是灰度/二维数组"
    assert tar_align.ndim == 2, "tar_align 必须是灰度/二维数组"
    assert ref_image.shape == tar_align.shape, "tar_align 必须已经对齐到 ref_image 的 shape"
    assert 0 < patch_size <= ref_image.shape[0] and patch_size <= ref_image.shape[1], "patch_size 必须不大于图像高宽"
    assert len(matrix_list) == len(coords), "matrix_list 与 coords 长度必须一致"

    ref_mask_bool = _as_valid_mask(ref_mask, ref_image.shape, "ref_mask")
    tar_align_mask_bool = _as_valid_mask(tar_align_mask, ref_image.shape, "tar_align_mask")

    ref_patches = extract_patches_by_coords(ref_image, patch_size, coords)
    tar_align_patches = extract_patches_by_coords(tar_align, patch_size, coords)
    ref_mask_patches = extract_patches_by_coords(ref_mask_bool, patch_size, coords) if ref_mask_bool is not None else [None] * len(coords)
    tar_mask_patches = extract_patches_by_coords(tar_align_mask_bool, patch_size, coords) if tar_align_mask_bool is not None else [None] * len(coords)

    diff_record = np.zeros(ref_image.shape, dtype=np.float32)
    tar_aligned_patches = []
    ones_patch = np.ones((patch_size, patch_size), dtype=np.uint8)

    for i, (y, x) in enumerate(coords):
        matrix = np.asarray(matrix_list[i], dtype=np.float32)
        assert matrix.shape == (2, 3), f"matrix_list[{i}] 必须是 2x3 矩阵"

        ref_patch = np.asarray(ref_patches[i])
        tar_patch = np.asarray(tar_align_patches[i])

        tar_patch_aligned = cv2.warpAffine(
            tar_patch,
            matrix,
            (patch_size, patch_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )
        tar_aligned_patches.append(tar_patch_aligned)

        tar_mask_patch_aligned = None
        if tar_mask_patches[i] is not None:
            tar_mask_patch_aligned = cv2.warpAffine(
                tar_mask_patches[i].astype(np.uint8),
                matrix,
                (patch_size, patch_size),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            ) > 0

        shift_valid_mask = cv2.warpAffine(
            ones_patch,
            matrix,
            (patch_size, patch_size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        ) > 0

        valid_mask = shift_valid_mask
        if ref_mask_patches[i] is not None:
            valid_mask = valid_mask & (ref_mask_patches[i] > 0)
        if tar_mask_patch_aligned is not None:
            valid_mask = valid_mask & tar_mask_patch_aligned

        diff_patch = np.abs(
            ref_patch.astype(np.float32) - tar_patch_aligned.astype(np.float32)
        )
        diff_patch[~valid_mask] = 0

        roi = diff_record[y:y + patch_size, x:x + patch_size]
        roi = np.maximum(roi, diff_patch)
        diff_record[y:y + patch_size, x:x + patch_size] = roi

    return diff_record, tar_aligned_patches


def single_align_and_build_diff_record_totalMask(
        ref_image: np.ndarray,
        tar_image: np.ndarray,
        ref_mask: Optional[np.ndarray] = None,
        tar_mask: Optional[np.ndarray] = None,
        ref_masked: Optional[np.ndarray] = None,
        patch_size: int = 512,
        overlap: int = 16,
        device: Optional[torch.device] = None,
        edge_width: int = 5,
        is_debug: bool = False
    ) -> Tuple[np.ndarray, List[np.ndarray], List[float], List[dict], List[Tuple[int, int]]]:
    """
    ORB 粗对齐 + totalMask 二阶段 patch 对齐后，构造整图级 diff_record。

    返回的 diff_record 是 np.float32 连续差异强度图，不做二值化、阈值化或连通域分析。
    coords 沿用 split_into_patches_tenosr 的 (y, x) 顺序。
    """
    assert ref_image.ndim == 2, "ref_image 必须是灰度/二维数组"
    assert tar_image.ndim == 2, "tar_image 必须是灰度/二维数组"
    assert 0 <= overlap < patch_size, "overlap 必须小于 patch_size"
    assert 0 < patch_size <= ref_image.shape[0] and patch_size <= ref_image.shape[1], "patch_size 必须不大于 ref_image 高宽"

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ref_mask_bool = _as_valid_mask(ref_mask, ref_image.shape, "ref_mask")
    tar_mask_bool = _as_valid_mask(tar_mask, tar_image.shape, "tar_mask")

    if ref_masked is not None:
        assert ref_masked.ndim == 2, "ref_masked 必须是灰度/二维数组"
        assert ref_masked.shape == ref_image.shape, "ref_masked shape 必须与 ref_image 一致"
        ref_masked_for_align = ref_masked.astype(np.float32)
        ref_mask_for_diff = ref_mask_bool if ref_mask_bool is not None else (ref_masked_for_align != 0)
    else:
        ref_masked_for_align = _build_masked_image(ref_image, ref_mask_bool)
        ref_mask_for_diff = ref_mask_bool

    if ref_mask_bool is not None and tar_mask_bool is not None:
        tar_only_mask = np.where(tar_mask_bool, tar_image, 0)
        ref_only_mask = np.where(ref_mask_bool, ref_image, 0)
        global_affine_matrix_3 = orb_one_shot_align_patches(tar_only_mask, ref_only_mask)
    else:
        global_affine_matrix_3 = orb_one_shot_align_patches(tar_image, ref_image)

    global_affine_matrix = global_affine_matrix_3[:2]
    tar_align = cv2.warpAffine(
        tar_image,
        global_affine_matrix,
        (ref_image.shape[1], ref_image.shape[0])
    )

    if tar_mask is not None:
        tar_mask_for_warp = tar_mask_bool.astype(np.uint8) * 255
    else:
        tar_mask_for_warp = np.ones(tar_image.shape, dtype=np.uint8) * 255

    if tar_mask_for_warp is not None:
        tar_align_mask = cv2.warpAffine(
            tar_mask_for_warp,
            global_affine_matrix,
            (ref_image.shape[1], ref_image.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    tar_align_masked = _build_masked_image(tar_align, tar_align_mask)

    tar_align_tensor = torch.from_numpy(tar_align_masked).to(device, dtype=torch.float32)
    ref_tensor = torch.from_numpy(ref_masked_for_align).to(device, dtype=torch.float32)

    tar_align_patches, coords = split_into_patches_tenosr(tar_align_tensor, patch_size, overlap)
    ref_patches = extract_patches_by_coords(ref_tensor, patch_size, coords)

    matrix_list, tmp_ct_list, record_list = align_patches_affine_tensor_ct_totalMask(
        tar_align_patches,
        ref_patches,
        device,
        is_debug,
        edge_width
    )

    diff_record, tar_aligned_patches = build_diff_record_from_aligned_patches(
        ref_image=ref_image,
        tar_align=tar_align,
        matrix_list=matrix_list,
        coords=coords,
        patch_size=patch_size,
        ref_mask=ref_mask_for_diff,
        tar_align_mask=tar_align_mask
    )

    return diff_record, tar_aligned_patches, tmp_ct_list, record_list, coords


# def single_align_affine_tensor_ct(patch_size:int,overlap:int,ref_image:np.ndarray,tar_image:np.ndarray,device:torch.device,is_debug:bool=False,edge_witdh:int=5
#                                ) -> Tuple[List[torch.Tensor],float]:
#     """
#     更新，整图搬运到tensor-gpu
#     逻辑和test_align_affine同步,辅助后续的批量处理

#     Args:
#         patch_size: patch大小
#         overlap: patch重叠大小
#         ref_image: 参考图像
#         tar_image: 目标图像
#         # save_dir: 保存目录
#         # id: 当前标识符
#         device: 运行设备
#         is_debug: 是否开启debug模式
#         edge_witdh: 边缘宽度

#     Returns:
#         tar_aligned_patches: 对齐后的 patch 列表
#         boost_cnt_ratio: debug模式下返回cnt_ratio，默认返回占位符-1
#         ct_list: 测试T_align_tensor函数的ct列表
#     """
#     # save_aligned_patches_dir=os.path.join(save_dir,id)
#     # os.makedirs(save_aligned_patches_dir,exist_ok=True)

    
#     # t0 = time.perf_counter()
#     global_affine_matrix_3=orb_one_shot_align_patches(tar_image,ref_image)
#     global_affine_matrix=global_affine_matrix_3[:2]
#     ##ORB阶段
#     # t1=time.perf_counter()
    
#     tar_align=cv2.warpAffine(tar_image,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))
#     ##仿射
#     # t2=time.perf_counter()

#     # tar_align_patches,coords1=split_into_patches(tar_align,patch_size,overlap)
#     # ref_patches,coords2=split_into_patches(ref_image,patch_size,overlap)  


#     # ##260419 整图搬运+切成视图
#     ##tips:这里要改成float类型后面才能做卷积运算
#     tar_align_tensor=torch.from_numpy(tar_align).to(device,dtype=torch.float32)
#     ref_tensor=torch.from_numpy(ref_image).to(device,dtype=torch.float32)
#     # ##260420 改成半精度试试
#     # tar_align_tensor=torch.from_numpy(tar_align).to(device,dtype=torch.float16)
#     # ref_tensor=torch.from_numpy(ref_image).to(device,dtype=torch.float16)
#     tar_align_patches,coords1=split_into_patches_tenosr(tar_align_tensor,patch_size,overlap)
#     ref_patches,coords2=split_into_patches_tenosr(ref_tensor,patch_size,overlap)
#     #切图
#     # t3=time.perf_counter()


#     # tar_aligned_patches,single_ratio=align_patches_affine(tar_align_patches,ref_patches,global_affine_matrix,is_debug)

#     ##GPU计时
#     # if device.type=="cuda":
#     #     torch.cuda.synchronize()
#     #     t4=time.perf_counter()



#     # # ##260419 传入device
#     # ##260420 测试层次搜索
#     tar_aligned_patches,single_ratio,tmp_ct_list=align_patches_affine_tensor_ct(tar_align_patches,ref_patches,device,is_debug,edge_witdh)

#     # ##260424 骗一下封装先拿到npy
#     # total_matrix_list=[]
#     # txty_list=align_patches_txty(tar_align_patches,ref_patches,device,is_debug,edge_witdh)
#     # for i in range(len(txty_list)):
#     #     tx,ty=txty_list[i]
#     #     trans_matrix=np.array([[1,0,tx],[0,1,ty],[0,0,1]])
#     #     ##先做orb再做平移
#     #     total_matrix=np.matmul(trans_matrix,global_affine_matrix_3)
#     #     total_matrix_list.append(total_matrix)

#     # #260424 临时 暂存npy用来测试原图
#     # base_dir=r"C:\Users\15387\projects\orb\toV2\tst_npy"
#     # base_name="total_list_0.npy"
#     # base_cnt=0
#     # while os.path.exists(os.path.join(base_dir,base_name)):
#     #     base_cnt+=1
#     #     base_name=f"matrix_list_{base_cnt}.npy"
#     # savepath=os.path.join(base_dir,base_name)
#     # np.save(savepath,total_matrix_list)
#     # tar_aligned_patches,single_ratio,tmp_ct_list=[],-1,[]

#     ##二次对齐
#     # if device.type=="cuda":
#     #     torch.cuda.synchronize()
#     #     t5=time.perf_counter()
    
#     # print(f"ORB耗时: {(t1-t0)*1000:.2f} ms")
#     # print(f"warpAffine耗时: {(t2-t1)*1000:.2f} ms")
#     # print(f"tensor准备耗时: {(t3-t2)*1000:.2f} ms")
#     # print(f"GPU二次对齐耗时: {(t5-t4)*1000:.2f} ms")

    
#     return tar_aligned_patches,single_ratio,tmp_ct_list


# def batch_align_affine_ct():
#     """
#     批量处理
#     """
#     ##260417 临时 测试时间和提升比例
#     cost_time_list=[]
#     ##260417 临时end

#     ##260419 老师说对了确实该移动到device
#     device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     ##260420 缓存速度最优算法
#     torch.backends.cudnn.benchmark=True

#     ##260421 测试T_align_tensor速度
#     TA_ct_list=[]

#     # patch_size=512
#     # patch_size=1024
#     patch_size=int(512/0.15)
#     overlap=0
#     # is_debug=True
#     is_debug=False
#     total_boost_cnt_ratio_list=[]
#     # file_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized"
#     # save_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_TA"
#     # file_folder=r"C:\Users\15387\projects\260424_dm1141\test_015_output"
#     # save_folder=r"C:\Users\15387\projects\260424_dm1141\test_015_output_res"
#     file_folder=r"C:\Users\15387\projects\260424_dm1141\test_100_output"
#     save_folder=r"C:\Users\15387\projects\260424_dm1141\test_100_output_res"
#     # ##260424 发现view2/40这张图有大问题，测试bug中
#     # file_folder=r"C:\Users\15387\projects\260424_dm1141\midcheck\test_015_output"
#     # save_folder=r"C:\Users\15387\projects\260424_dm1141\midcheck\test_015_output_res"
#     # ##260424 使用xhj师兄给的测试图
#     # file_folder=r"C:\Users\15387\projects\260424_xhj\424"
#     # save_folder=r"C:\Users\15387\projects\260424_xhj\424_res"
#     os.makedirs(save_folder,exist_ok=True)

#     sub_file_folders=os.listdir(file_folder)
#     sub_file_folders.sort()

#     for sub in sub_file_folders:
#         sub_boost_list=[]
#         sub_file_folder=os.path.join(file_folder,sub)
#         src_file_folder=os.path.join(sub_file_folder,"src")
#         tar_file_folder=os.path.join(sub_file_folder,"tar")
#         sub_save_folder=os.path.join(save_folder,sub)

#         src_path=os.path.join(src_file_folder,os.listdir(src_file_folder)[0])
#         src_img=cv2.imread(src_path,cv2.IMREAD_GRAYSCALE)
#         # ##260420 resize加速
#         # src_img=cv2.resize(src_img,(src_img.shape[1]//2,src_img.shape[0]//2),interpolation=cv2.INTER_NEAREST)

#         # ##260424 师兄给的图是0.3倍的，手动resize一下
#         # src_img=cv2.resize(src_img,(src_img.shape[1]//2,src_img.shape[0]//2),interpolation=cv2.INTER_NEAREST)

#         tar_paths=os.listdir(tar_file_folder)
#         tar_paths=[f for f in tar_paths if f.endswith(".jpg")]
#         tar_paths.sort()
#         for tar_path in tar_paths:
#             tar_path=os.path.join(tar_file_folder,tar_path)
#             tar_img=cv2.imread(tar_path,cv2.IMREAD_GRAYSCALE)

#             # ##260424 0.3倍手动resize
#             # tar_img=cv2.resize(tar_img,(src_img.shape[1]//2,src_img.shape[0]//2),interpolation=cv2.INTER_NEAREST)

#             # ##260420 resize加速
#             # tar_img=cv2.resize(tar_img,(src_img.shape[1]//2,src_img.shape[0]//2),interpolation=cv2.INTER_NEAREST)

#             id=os.path.basename(tar_path).split(".")[0]

#             # ##260417 临时 测试时间
#             # start_time=time.time()

#             # # tar_aligned_patches,boost_cnt_ratio=single_align_affine(patch_size,overlap,src_img,tar_img,sub_save_folder,id,is_debug)
#             # ##260419 改为传入device的格式
#             # # tar_aligned_patches,boost_cnt_ratio=single_align_affine(patch_size,overlap,src_img,tar_img,device,is_debug)
#             # ##260419 改为tensor
#             # tar_aligned_patches,boost_cnt_ratio=single_align_affine_tensor(patch_size,overlap,src_img,tar_img,device,is_debug)

#             # # 260417 临时 测试时间
#             # end_time=time.time()
#             # cost_time=end_time-start_time
#             # cost_time_list.append(cost_time)

#             # ========= GPU准确计时开始 =========
#             if device.type == "cuda":
#                 torch.cuda.synchronize()
#             start_time = time.perf_counter()

#             # tar_aligned_patches,boost_cnt_ratio=single_align_affine(patch_size,overlap,src_img,tar_img,device,is_debug)
#             ew=5
#             # ew=7
#             # ew=11
#             # ew=21
#             # ew=31
#             # ##260424
#             # ew=64
#             tar_aligned_patches, boost_cnt_ratio,tmp_ct_list = single_align_affine_tensor_ct(patch_size,overlap,src_img,tar_img,device,is_debug,ew)


#             # # ##260420 测试层次搜索的版本
#             # ew=2 ##控制粗对齐窗口，对应到原图相当于ew==4
#             # tar_aligned_patches,boost_cnt_ratio=single_align_affine_tensor(patch_size,overlap,src_img,tar_img,device,is_debug,ew)

#             ##260421 把tmp加入到TA_list
#             TA_ct_list.extend(tmp_ct_list)

#             if device.type == "cuda":
#                 torch.cuda.synchronize()
#             end_time = time.perf_counter()
#             # ========= GPU准确计时结束 =========
#             cost_time=end_time-start_time
#             cost_time_list.append(cost_time)

#             sub_boost_list.append(boost_cnt_ratio)

#             ##260417 临时 写入tar_aligned_patches
#             for i,patch in enumerate(tar_aligned_patches):
#                 save_aligned_patches_dir=os.path.join(sub_save_folder,id)
#                 os.makedirs(save_aligned_patches_dir,exist_ok=True)
#                 save_aligned_patches_path=os.path.join(save_aligned_patches_dir,f"patch_{i}.png")
#                 ##260419 适配
#                 if isinstance(patch,torch.Tensor):
#                     patch=patch.cpu().numpy()
#                 cv2.imwrite(save_aligned_patches_path,patch)
        
#         sub_boost_ratio=np.mean(sub_boost_list)
#         tqdm.write(f"当前图像{sub}的提升比例:{sub_boost_ratio}")
#         total_boost_cnt_ratio_list.append(sub_boost_ratio)
    
#     tqdm.write(f"总提升比例:{np.mean(total_boost_cnt_ratio_list)}")

#     # print(f"（去掉前三次后）平均耗时:{np.mean(cost_time_list[:3])*1000}ms")
#     print(f"(去掉前三次后)在子图做T_align_tenosr平均耗时:{np.mean(TA_ct_list[3:])*1000}ms")
#     return tar_aligned_patches


# def single_align_affine_tensor_matrix(patch_size:int,overlap:int,ref_image:np.ndarray,tar_image:np.ndarray,device:torch.device,is_debug:bool=False,edge_witdh:int=5
#                                ) -> List[np.ndarray]:
#     """
#     260425 拿到矩阵的写法
#     更新，整图搬运到tensor-gpu
#     逻辑和test_align_affine同步,辅助后续的批量处理

#     Args:
#         patch_size: patch大小
#         overlap: patch重叠大小
#         ref_image: 参考图像
#         tar_image: 目标图像
#         # save_dir: 保存目录
#         # id: 当前标识符
#         device: 运行设备
#         is_debug: 是否开启debug模式
#         edge_witdh: 边缘宽度

#     Returns:
#         patches_matrix_list: 各个子图的变换矩阵
#     """
#     global_affine_matrix_3=orb_one_shot_align_patches(tar_image,ref_image)
#     global_affine_matrix=global_affine_matrix_3[:2]

#     tar_align=cv2.warpAffine(tar_image,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))


#     # ##260419 整图搬运+切成视图
#     ##tips:这里要改成float类型后面才能做卷积运算
#     tar_align_tensor=torch.from_numpy(tar_align).to(device,dtype=torch.float32)
#     ref_tensor=torch.from_numpy(ref_image).to(device,dtype=torch.float32)

#     tar_align_patches,coords1=split_into_patches_tenosr(tar_align_tensor,patch_size,overlap)
#     ref_patches,coords2=split_into_patches_tenosr(ref_tensor,patch_size,overlap)

#     total_matrix_list=[]
#     txty_list=align_patches_txty(tar_align_patches,ref_patches,device,is_debug,edge_witdh)
#     for i in range(len(txty_list)):
#         tx,ty=txty_list[i]
#         trans_matrix=np.array([[1,0,tx],[0,1,ty],[0,0,1]],dtype=np.float32)
#         total_matrix_list.append(trans_matrix)
#         # # ##先做orb再做平移
#         # # total_matrix=trans_matrix@global_affine_matrix_3
#         # ##这里的矩阵计算有问题，需要先把图像移动到以左上角(0,0)为原点
#         # x0,y0 = coords1[i]

#         # to_local = np.array([[1,0,-x0],
#         #                     [0,1,-y0],
#         #                     [0,0,1]])

#         # back = np.array([[1,0,x0],
#         #                 [0,1,y0],
#         #                 [0,0,1]])

#         # trans = np.array([[1,0,tx],
#         #                 [0,1,ty],
#         #                 [0,0,1]])

#         # total_matrix = back @ trans @ to_local @ global_affine_matrix_3
#         # total_matrix_list.append(total_matrix)
#         # tx, ty = txty_list[i]
#         # x0, y0 = coords1[i]

#         # # patch坐标 -> 整图坐标
#         # S = np.array([
#         #     [1, 0, x0],
#         #     [0, 1, y0],
#         #     [0, 0, 1]
#         # ], dtype=np.float32)

#         # # 整图坐标 -> patch坐标
#         # S_inv = np.array([
#         #     [1, 0, -x0],
#         #     [0, 1, -y0],
#         #     [0, 0, 1]
#         # ], dtype=np.float32)

#         # # patch局部平移
#         # T = np.array([
#         #     [1, 0, tx],
#         #     [0, 1, ty],
#         #     [0, 0, 1]
#         # ], dtype=np.float32)

#         # # 最终作用于 patch 的矩阵
#         # # total_matrix = T @ S_inv @ global_affine_matrix_3 @ S
#         # ##先测orb阶段吧
#         # total_matrix=S_inv@global_affine_matrix_3@S

#         # total_matrix_list.append(total_matrix)
#         ##orb阶段做的是全图对齐，拿到的矩阵直接给patch用有很多问题，这里还是分段做吧

#         ##还是只测试第二阶段的平移吧，orb粗对齐结果可以预先储存下来

#     return total_matrix_list

# def batch_align_affine_matirx():
#     """
#     批量处理
#     """
#     ##260417 临时 测试时间和提升比例
#     cost_time_list=[]
#     ##260417 临时end

#     ##260419 老师说对了确实该移动到device
#     device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     ##260420 缓存速度最优算法
#     torch.backends.cudnn.benchmark=True

#     patch_size=512
#     # patch_size=1024
#     overlap=0
#     # is_debug=True
#     is_debug=False
#     file_folder=r"C:\Users\15387\projects\260424_dm1141\test_015_output"
#     save_folder=r"C:\Users\15387\projects\260424_dm1141\test_015_output_matrix"
#     os.makedirs(save_folder,exist_ok=True)

#     sub_file_folders=os.listdir(file_folder)
#     sub_file_folders.sort()

#     for sub in sub_file_folders:
#         sub_boost_list=[]
#         sub_file_folder=os.path.join(file_folder,sub)
#         src_file_folder=os.path.join(sub_file_folder,"src")
#         tar_file_folder=os.path.join(sub_file_folder,"tar")
#         sub_save_folder=os.path.join(save_folder,sub)

#         src_path=os.path.join(src_file_folder,os.listdir(src_file_folder)[0])
#         src_img=cv2.imread(src_path,cv2.IMREAD_GRAYSCALE)
#         tar_paths=os.listdir(tar_file_folder)
#         tar_paths=[f for f in tar_paths if f.endswith(".jpg")]
#         tar_paths.sort()

#         for tar_path in tar_paths:
#             tar_path=os.path.join(tar_file_folder,tar_path)
#             tar_img=cv2.imread(tar_path,cv2.IMREAD_GRAYSCALE)

#             id=os.path.basename(tar_path).split(".")[0]

#             # ##260417 临时 测试时间
#             # start_time=time.time()

#             # # tar_aligned_patches,boost_cnt_ratio=single_align_affine(patch_size,overlap,src_img,tar_img,sub_save_folder,id,is_debug)
#             # ##260419 改为传入device的格式
#             # # tar_aligned_patches,boost_cnt_ratio=single_align_affine(patch_size,overlap,src_img,tar_img,device,is_debug)
#             # ##260419 改为tensor
#             # tar_aligned_patches,boost_cnt_ratio=single_align_affine_tensor(patch_size,overlap,src_img,tar_img,device,is_debug)

#             # # 260417 临时 测试时间
#             # end_time=time.time()
#             # cost_time=end_time-start_time
#             # cost_time_list.append(cost_time)

#             # ========= GPU准确计时开始 =========
#             if device.type == "cuda":
#                 torch.cuda.synchronize()
#             start_time = time.perf_counter()

#             # tar_aligned_patches,boost_cnt_ratio=single_align_affine(patch_size,overlap,src_img,tar_img,device,is_debug)
#             ew=5
#             # ew=7
#             # ew=11
#             # ew=21
#             # ew=31
#             # ##260424
#             # ew=64
#             # tar_aligned_patches, boost_cnt_ratio,tmp_ct_list = single_align_affine_tensor_ct(patch_size,overlap,src_img,tar_img,device,is_debug,ew)
#             patches_matrix_list=single_align_affine_tensor_matrix(patch_size,overlap,src_img,tar_img,device,is_debug,ew)


#             # # ##260420 测试层次搜索的版本
#             # ew=2 ##控制粗对齐窗口，对应到原图相当于ew==4
#             # tar_aligned_patches,boost_cnt_ratio=single_align_affine_tensor(patch_size,overlap,src_img,tar_img,device,is_debug,ew)



#             if device.type == "cuda":
#                 torch.cuda.synchronize()
#             end_time = time.perf_counter()
#             # ========= GPU准确计时结束 =========
#             cost_time=end_time-start_time
#             cost_time_list.append(cost_time)


#             ##260425 临时 把矩阵写入npy
#             for i,patch in enumerate(patches_matrix_list):
#                 save_aligned_matrics_dir=os.path.join(sub_save_folder,id)
#                 os.makedirs(save_aligned_matrics_dir,exist_ok=True)
#                 save_aligned_matrics_path=os.path.join(save_aligned_matrics_dir,f"patch_{i}.npy")
#                 np.save(save_aligned_matrics_path,patch)
        

#     return None


# ###260428 新增参数mask
# def single_align_affine_tensor_mask(
#     patch_size:int,
#     overlap:int,
#     ref_image:np.ndarray,
#     tar_image:np.ndarray,
#     mask:np.ndarray,
#     device:torch.device,
#     is_debug:bool=False,
#     edge_witdh:int=5
# )->Tuple[List[torch.Tensor],List,List]:
#     """
#     orb全图对齐+处理单张图片到多张子图，调用 align_patches_mask
#     """
#     ##tar全图对齐
#     global_affine_matrix_3=orb_one_shot_align_patches(tar_image,ref_image)
#     global_affine_matrix=global_affine_matrix_3[:2]
#     tar_align=cv2.warpAffine(tar_image,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))

#     ##转为tensor
#     tar_align_tensor=torch.from_numpy(tar_align).to(device,dtype=torch.float32)
#     ref_tensor=torch.from_numpy(ref_image).to(device,dtype=torch.float32)
#     mask_tensor=torch.from_numpy(mask).to(device,dtype=torch.float32)

#     ##切割成patch块
#     tar_align_patches,coords1=split_into_patches_tenosr(tar_align_tensor,patch_size,overlap)
#     # ref_patches,coords2=split_into_patches_tenosr(ref_tensor,patch_size,overlap)
#     # mask_patches,coords3=split_into_patches_tenosr(mask_tensor,patch_size,overlap)
#     ##260428 更新为按照coords切割
#     ref_patches=extract_patches_by_coords(ref_tensor,patch_size,coords1)
#     mask_patches=extract_patches_by_coords(mask_tensor,patch_size,coords1)

#     ##传入对齐函数
#     tar_aligned_patches,record_list=align_patches_mask(tar_align_patches,ref_patches,mask_patches,device,is_debug,edge_witdh)

#     return tar_aligned_patches,record_list,coords1

# def batch_align_mask(
#         # tar_folder:str,
#         # ref_folder:str,
#         # mask_folder:str,
#         total_folder:str,
#         save_folder:str,
#         patch_size:int,
#         overlap:int,
#         device:torch.device,
#         is_debug:bool=False,
#         edge_witdh:int=5
# ):
#     """
#     如果开了debug则在save_folder中生成save_folder/debug并储存数据
#     批量处理带mask的图像对齐
#     """
#     all_rows=[]

#     ##视图名
#     view_list=os.listdir(total_folder)
#     for view in view_list:
#         view_folder=os.path.join(total_folder,view)
#         sub_save_folder=os.path.join(save_folder,view)
#         # ##文件类型名
#         # type_list=os.listdir(view_folder)
#         # for type_name in type_list:
#         #     type_folder=os.path.join(view_folder,type_name)
#         tar_folder=os.path.join(view_folder,"tar")
#         src_folder=os.path.join(view_folder,"src")
#         mask_folder=os.path.join(view_folder,"mask")
        
#         ##读取src图
#         src_names=os.listdir(src_folder)
#         src_names=[f for f in src_names if f.endswith(".jpg")]
#         src_name=src_names[0]
#         src_path=os.path.join(src_folder,src_name)
#         src_img=cv2.imread(src_path,cv2.IMREAD_GRAYSCALE)
#         ##读取mask图
#         mask_path=os.path.join(mask_folder,src_name)
#         # mask=cv2.imread(mask_path,cv2.IMREAD_GRAYSCALE)
#         ##260429 把mask从0/255变成0/1
#         mask_0255=cv2.imread(mask_path,cv2.IMREAD_GRAYSCALE)
#         mask=mask_0255.astype(np.float32)/255.0
        
#         ##分别读取tar图
#         tar_names=os.listdir(tar_folder)
#         tar_names=[f for f in tar_names if f.endswith(".jpg")]
#         tar_names.sort()
#         for tar_name in tar_names:
#             tar_path=os.path.join(tar_folder,tar_name)
#             tar_img=cv2.imread(tar_path,cv2.IMREAD_GRAYSCALE)
#             ##batch
#             tar_aligned_patches,record_list,coords1=single_align_affine_tensor_mask(patch_size,overlap,src_img,tar_img,mask,device,is_debug,edge_witdh)
#             if is_debug:
#                 save_debug_records(
#                     save_folder=save_folder,
#                     view=view,
#                     tar_name=tar_name,
#                     record_list=record_list,
#                     coords1=coords1,
#                     all_rows=all_rows
#                 )


#             ##260428 临时 写入tar_aligned_patches
#             id=os.path.basename(tar_path).split(".")[0]
#             for i,patch in enumerate(tar_aligned_patches):
#                 save_aligned_patches_dir=os.path.join(sub_save_folder,id)
#                 os.makedirs(save_aligned_patches_dir,exist_ok=True)
#                 save_aligned_patches_path=os.path.join(save_aligned_patches_dir,f"patch_{i}.png")
#                 ##260419 适配
#                 if isinstance(patch,torch.Tensor):
#                     patch=patch.cpu().numpy()
#                 cv2.imwrite(save_aligned_patches_path,patch)
        

#     if is_debug:
#         finalize_debug_csv(save_folder, all_rows)


# def single_align_affine_tensor_ct_totalMask(
#         patch_size:int,
#         overlap:int,
#         ref_image:np.ndarray,
#         tar_image:np.ndarray,
#         ref_masked:np.ndarray,
#         tar_mask:np.ndarray,
#         device:torch.device,
#         is_debug:bool=False,
#         edge_witdh:int=5
#     ) -> Tuple[List[np.ndarray],List[float]]:
#     """
#     orb需要用到mask前的tar原图，这里先把mask相关信息传进来等后续操作

#     Args:
#         patch_size: patch大小
#         overlap: patch重叠大小
#         ref_img: 参考图像
#         tar_image: 目标图像
#         ref_masked: 已均值化+掩码遮盖的参考图像
#         tar_mask: 目标图像掩码
#         # save_dir: 保存目录
#         # id: 当前标识符
#         device: 运行设备
#         is_debug: 是否开启debug模式
#         edge_width: 边缘宽度

#     Returns:
#         tar_aligned_patches: 对齐后的 patch 列表
#         boost_cnt_ratio: debug模式下返回cnt_ratio，默认返回占位符-1
#         ct_list: 测试T_align_tensor函数的ct列表
#     """

#     global_affine_matrix_3=orb_one_shot_align_patches(tar_image,ref_image)
#     global_affine_matrix=global_affine_matrix_3[:2]
    
#     tar_align=cv2.warpAffine(tar_image,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))
#     tar_align_mask=cv2.warpAffine(tar_mask,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))
#     ##260429 基于tar_align_mask对tar_align做均值化+掩码
#     tar_align_mean=np.mean(tar_align)
#     tar_align_center=tar_align-tar_align_mean
#     tar_align_valid_mask=tar_align_mask>0
#     tar_align_masked=np.zeros_like(tar_align_center)
#     tar_align_masked[tar_align_valid_mask]=tar_align_center[tar_align_valid_mask]

    

#     # # ##260419 整图搬运+切成视图
#     # ##tips:这里要改成float类型后面才能做卷积运算
#     # tar_align_tensor=torch.from_numpy(tar_align).to(device,dtype=torch.float32)
#     # ref_tensor=torch.from_numpy(ref_image).to(device,dtype=torch.float32)
#     ##260429 传入变为masked
#     tar_align_tensor=torch.from_numpy(tar_align_masked).to(device,dtype=torch.float32)
#     ref_tensor=torch.from_numpy(ref_masked).to(device,dtype=torch.float32)

#     tar_align_patches,coords1=split_into_patches_tenosr(tar_align_tensor,patch_size,overlap)
#     ref_patches,coords2=split_into_patches_tenosr(ref_tensor,patch_size,overlap)
#     #切图
#     # # ##260419 传入device
#     # ##260420 测试层次搜索
#     matrix_list,tmp_ct_list,record_list=align_patches_affine_tensor_ct_totalMask(tar_align_patches,ref_patches,device,is_debug,edge_witdh)
#     ##二次对齐
#     # if device.type=="cuda":
#     #     torch.cuda.synchronize()
#     #     t5=time.perf_counter()
    
#     # print(f"ORB耗时: {(t1-t0)*1000:.2f} ms")
#     # print(f"warpAffine耗时: {(t2-t1)*1000:.2f} ms")
#     # print(f"tensor准备耗时: {(t3-t2)*1000:.2f} ms")
#     # print(f"GPU二次对齐耗时: {(t5-t4)*1000:.2f} ms")

#     ##260429 使用得到的矩阵映射tar_align_ori_patches
#     # tar_align_ori_tensor=torch.from_numpy(tar_align).to(device,dtype=torch.float32)
#     # tar_align_ori_patches=extract_patches_by_coords(tar_align_ori_tensor,patch_size,coords1)
#     tar_align_ori_patches=extract_patches_by_coords(tar_align,patch_size,coords1)
#     tar_aligned_patches=[]
#     for i,patch in enumerate(tar_align_ori_patches):
#         # patch=patch.cpu().numpy()
#         patch=cv2.warpAffine(patch,matrix_list[i],(patch_size,patch_size))
#         tar_aligned_patches.append(patch)

#     return tar_aligned_patches,tmp_ct_list,record_list,coords1


# def batch_align_affine_ct_totalMask(file_folder,save_folder,patch_size,overlap,device,is_debug,edge_width):
#     """
#     批量处理
#     这次是带了tar和src两组mask的版本，不需要src_masked在tar上滑动了，直接拿老代码逻辑就行
#     """
#     ##260417 临时 测试时间和提升比例
#     cost_time_list=[]
#     ##260417 临时end
#     ##260429 保存统计信息
#     all_rows=[]

#     ##260419 老师说对了确实该移动到device
#     device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     ##260420 缓存速度最优算法
#     torch.backends.cudnn.benchmark=True

#     ##260421 测试T_align_tensor速度
#     TA_ct_list=[]
#     os.makedirs(save_folder,exist_ok=True)

#     sub_file_folders=os.listdir(file_folder)
#     sub_file_folders.sort()

#     for sub in sub_file_folders:
#         sub_boost_list=[]
#         sub_file_folder=os.path.join(file_folder,sub)
#         src_file_folder=os.path.join(sub_file_folder,"src")
#         tar_file_folder=os.path.join(sub_file_folder,"tar")
#         ##260429 读取mask里面的内容
#         src_mask_folder=os.path.join(sub_file_folder,"src_mask")
#         tar_mask_folder=os.path.join(sub_file_folder,"tar_mask")
#         sub_save_folder=os.path.join(save_folder,sub)

#         src_path=os.path.join(src_file_folder,os.listdir(src_file_folder)[0])
#         src_img=cv2.imread(src_path,cv2.IMREAD_GRAYSCALE)
#         ##260429 基于src_mask对src_img做均值化+掩码遮罩
#         src_mask_path=os.path.join(src_mask_folder,os.listdir(src_mask_folder)[0])
#         src_mask=cv2.imread(src_mask_path,cv2.IMREAD_GRAYSCALE) 
#         ##均值化
#         src_mean=np.mean(src_img)
#         src_center=src_img-src_mean
#         ##遮罩
#         src_valid_mask=src_mask>0
#         src_masked=np.zeros_like(src_center)
#         src_masked[src_valid_mask]=src_center[src_valid_mask]


#         tar_names=os.listdir(tar_file_folder)
#         tar_names=[f for f in tar_names if f.endswith(".jpg")]
#         tar_names.sort()
#         for tar_name in tar_names:
#             tar_path=os.path.join(tar_file_folder,tar_name)
#             tar_img=cv2.imread(tar_path,cv2.IMREAD_GRAYSCALE)
#             tar_mask_path=os.path.join(tar_mask_folder,tar_name)
#             tar_mask=cv2.imread(tar_mask_path,cv2.IMREAD_GRAYSCALE)


#             id=os.path.basename(tar_path).split(".")[0]

#             # ========= GPU准确计时开始 =========
#             if device.type == "cuda":
#                 torch.cuda.synchronize()
#             start_time = time.perf_counter()

#             # ew=5
#             tar_aligned_patches,tmp_ct_list,record_list,coords1 = single_align_affine_tensor_ct_totalMask(
#                 patch_size,overlap,
#                 src_img,tar_img,
#                 src_masked,tar_mask,
#                 device,
#                 is_debug,
#                 edge_width)
#             if is_debug:
#                 save_debug_records(
#                     save_folder=save_folder,
#                     view=sub,
#                     tar_name=tar_name,
#                     record_list=record_list,
#                     coords1=coords1,
#                     all_rows=all_rows
#                 )

#             TA_ct_list.extend(tmp_ct_list)

#             if device.type == "cuda":
#                 torch.cuda.synchronize()
#             end_time = time.perf_counter()
#             # ========= GPU准确计时结束 =========

#             cost_time=end_time-start_time
#             cost_time_list.append(cost_time)
#             # sub_boost_list.append(boost_cnt_ratio)

#             ##260417 临时 写入tar_aligned_patches
#             for i,patch in enumerate(tar_aligned_patches):
#                 save_aligned_patches_dir=os.path.join(sub_save_folder,id)
#                 os.makedirs(save_aligned_patches_dir,exist_ok=True)
#                 save_aligned_patches_path=os.path.join(save_aligned_patches_dir,f"patch_{i}.png")
#                 ##260419 适配
#                 if isinstance(patch,torch.Tensor):
#                     patch=patch.cpu().numpy()
#                 cv2.imwrite(save_aligned_patches_path,patch)
        
#         sub_boost_ratio=np.mean(sub_boost_list)
#         tqdm.write(f"当前图像{sub}的提升比例:{sub_boost_ratio}")
#     #     total_boost_cnt_ratio_list.append(sub_boost_ratio)
    
#     # tqdm.write(f"总提升比例:{np.mean(total_boost_cnt_ratio_list)}")

#     # print(f"（去掉前三次后）平均耗时:{np.mean(cost_time_list[:3])*1000}ms")
#     print(f"(去掉前三次后)在子图做T_align_tenosr平均耗时:{np.mean(TA_ct_list[3:])*1000}ms")

#     ##260429 统计
#     if is_debug:
#         finalize_debug_csv(save_folder, all_rows)

#     return tar_aligned_patches


def single_align_mask_orb(
        patch_size:int,
        overlap:int,
        ref_image:np.ndarray,
        tar_image:np.ndarray,
        ref_masked:np.ndarray,
        ref_mask:np.ndarray,
        tar_mask:np.ndarray,
        device:torch.device,
        is_debug:bool=False,
        edge_witdh:int=5
    ) -> Tuple[List[np.ndarray],List[float],List[dict],List[np.ndarray]]:
    """
    orb需要用到mask前的tar原图，这里先把mask相关信息传进来等后续操作

    Args:
        patch_size: patch大小
        overlap: patch重叠大小
        ref_img: 参考图像
        tar_image: 目标图像
        ref_masked: 已均值化+掩码遮盖的参考图像
        ref_mask: 参考图像掩码
        tar_mask: 目标图像掩码
        # save_dir: 保存目录
        # id: 当前标识符
        device: 运行设备
        is_debug: 是否开启debug模式
        edge_width: 边缘宽度

    Returns:
        tar_aligned_patches: 对齐后的 patch 列表
        ct_list: 测试T_align_tensor函数的ct列表
        record_list: 调试记录列表
        coords1: 参考图像坐标列表
    """

    ##新增一段遮盖后的ORB 
    tar_valid_mask=tar_mask>0
    ref_valid_mask=ref_mask>0
    tar_only_mask=np.where(tar_valid_mask,tar_image,0)
    ref_only_mask=np.where(ref_valid_mask,ref_image,0)
    global_affine_matrix_3=orb_one_shot_align_patches(tar_only_mask,ref_only_mask)


    ##orb不接受均值化后的张量(不能有负数)
    # global_affine_matrix_3=orb_one_shot_align_patches(tar_image,ref_image)
    global_affine_matrix=global_affine_matrix_3[:2]

    ##260430 baseline
    tar_align=cv2.warpAffine(tar_image,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))
    tar_align_mask=cv2.warpAffine(tar_mask,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))
    ##260429 基于tar_align_mask对tar_align做均值化+掩码
    tar_align_mean=np.mean(tar_align)
    tar_align_center=tar_align-tar_align_mean
    tar_align_valid_mask=tar_align_mask>0
    tar_align_masked=np.zeros_like(tar_align_center)
    tar_align_masked[tar_align_valid_mask]=tar_align_center[tar_align_valid_mask]
    tar_align_tensor=torch.from_numpy(tar_align_masked).to(device,dtype=torch.float32)
    ref_tensor=torch.from_numpy(ref_masked).to(device,dtype=torch.float32)

    # tar_align=cv2.warpAffine(tar_image,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))
    # tar_align_mask=cv2.warpAffine(tar_mask,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))
    # ##260429 基于tar_align_mask对tar_align做均值化+掩码
    # tar_align_mean=np.mean(tar_align)
    # tar_align_center=tar_align-tar_align_mean
    # tar_align_valid_mask=tar_align_mask>0
    # tar_align_masked=np.zeros_like(tar_align_center)
    # tar_align_masked[tar_align_valid_mask]=tar_align_center[tar_align_valid_mask]

    # ##260429 把tar的均值化+掩码放在global_orb之前,待会儿用tar_masked+ref_masked来做ORB
    # ##260429 tar_mask做tar的均值化+掩码
    # tar_mean=np.mean(tar_image)
    # tar_center=tar_image-tar_mean
    # tar_valid_mask=tar_mask>0
    # tar_masked=np.zeros_like(tar_center)
    # tar_masked[tar_valid_mask]=tar_center[tar_valid_mask]
    # ##用masked对齐
    # global_affine_matrix_3=orb_one_shot_align_patches(tar_masked,ref_masked)
    # global_affine_matrix=global_affine_matrix_3[:2]
    # ##对齐masked
    # tar_align_masked=cv2.warpAffine(tar_masked,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))
    # ##260429 前面把这一步注释掉了,用之前单独开一下
    # tar_align=cv2.warpAffine(tar_image,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))

    # # ##260419 整图搬运+切成视图
    # ##tips:这里要改成float类型后面才能做卷积运算
    # tar_align_tensor=torch.from_numpy(tar_align).to(device,dtype=torch.float32)
    # ref_tensor=torch.from_numpy(ref_image).to(device,dtype=torch.float32)
    # ##260429 传入变为masked
    # tar_align_tensor=torch.from_numpy(tar_align_masked).to(device,dtype=torch.float32)
    # ref_tensor=torch.from_numpy(ref_masked).to(device,dtype=torch.float32)

    # ###260430 这段的计算逻辑有问题,不需要重复计算掩码步骤,可以只在valid区域算均值化
    ##260430 !!这个地方的逻辑好像有问题,更新成这一版计算之后算出来的得分和上面那一版在全图上均值化的结果差好多,现在还没查出原因来
    # tar_masked_mean=np.mean(tar_only_mask[tar_valid_mask])
    # tar_masked_centered=np.zeros_like(tar_only_mask)
    # tar_masked_centered[tar_valid_mask]=tar_only_mask[tar_valid_mask]-tar_masked_mean
    # tar_align_masked_centered=cv2.warpAffine(tar_masked_centered,global_affine_matrix,(ref_masked.shape[1],ref_masked.shape[0]))
    # tar_align_tensor=torch.from_numpy(tar_align_masked_centered).to(device,dtype=torch.float32)
    # ref_tensor=torch.from_numpy(ref_masked).to(device,dtype=torch.float32)


    tar_align_patches,coords1=split_into_patches_tenosr(tar_align_tensor,patch_size,overlap)
    ref_patches,coords2=split_into_patches_tenosr(ref_tensor,patch_size,overlap)
    #切图
    # # ##260419 传入device
    # ##260420 测试层次搜索
    matrix_list,tmp_ct_list,record_list=align_patches_affine_tensor_ct_totalMask(tar_align_patches,ref_patches,device,is_debug,edge_witdh)
    ##二次对齐
    # if device.type=="cuda":
    #     torch.cuda.synchronize()
    #     t5=time.perf_counter()
    
    # print(f"ORB耗时: {(t1-t0)*1000:.2f} ms")
    # print(f"warpAffine耗时: {(t2-t1)*1000:.2f} ms")
    # print(f"tensor准备耗时: {(t3-t2)*1000:.2f} ms")
    # print(f"GPU二次对齐耗时: {(t5-t4)*1000:.2f} ms")

    ##260429 使用得到的矩阵映射tar_align_ori_patches
    # tar_align_ori_tensor=torch.from_numpy(tar_align).to(device,dtype=torch.float32)
    # tar_align_ori_patches=extract_patches_by_coords(tar_align_ori_tensor,patch_size,coords1)

    ##260430 临时 为了保存可视化结果这里要引入初对齐后原图
    tar_align=cv2.warpAffine(tar_image,global_affine_matrix,(ref_image.shape[1],ref_image.shape[0]))
    tar_align_ori_patches=extract_patches_by_coords(tar_align,patch_size,coords1)
    tar_aligned_patches=[]
    for i,patch in enumerate(tar_align_ori_patches):
        # patch=patch.cpu().numpy()
        patch=cv2.warpAffine(patch,matrix_list[i],(patch_size,patch_size))
        tar_aligned_patches.append(patch)

    return tar_aligned_patches,tmp_ct_list,record_list,coords1


def batch_align_mask_orb(file_folder,save_folder,patch_size,overlap,device,is_debug,edge_width):
    """
    批量处理
    这次尝试在orb之前就做mask
    """
    ##260417 临时 测试时间和提升比例
    cost_time_list=[]
    ##260417 临时end
    ##260429 保存统计信息
    all_rows=[]

    ##260419 老师说对了确实该移动到device
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ##260420 缓存速度最优算法
    torch.backends.cudnn.benchmark=True

    ##260421 测试T_align_tensor速度
    TA_ct_list=[]
    os.makedirs(save_folder,exist_ok=True)

    sub_file_folders=os.listdir(file_folder)
    sub_file_folders.sort()

    for sub in sub_file_folders:
        # sub_boost_list=[]
        sub_file_folder=os.path.join(file_folder,sub)
        src_file_folder=os.path.join(sub_file_folder,"src")
        tar_file_folder=os.path.join(sub_file_folder,"tar")
        ##260429 读取mask里面的内容
        src_mask_folder=os.path.join(sub_file_folder,"src_mask")
        tar_mask_folder=os.path.join(sub_file_folder,"tar_mask")
        sub_save_folder=os.path.join(save_folder,sub)

        src_path=os.path.join(src_file_folder,os.listdir(src_file_folder)[0])
        src_img=cv2.imread(src_path,cv2.IMREAD_GRAYSCALE)
        ##260429 基于src_mask对src_img做均值化+掩码遮罩
        src_mask_path=os.path.join(src_mask_folder,os.listdir(src_mask_folder)[0])
        src_mask=cv2.imread(src_mask_path,cv2.IMREAD_GRAYSCALE) 
        ##均值化
        src_mean=np.mean(src_img)
        src_center=src_img-src_mean
        ##遮罩
        src_valid_mask=src_mask>0
        src_masked=np.zeros_like(src_center)
        src_masked[src_valid_mask]=src_center[src_valid_mask]

        if not os.path.exists(tar_file_folder):
            tqdm.write(f"{sub} 缺少tar文件")
            continue
        tar_names=os.listdir(tar_file_folder)
        tar_names=[f for f in tar_names if f.endswith(".jpg") or f.endswith(".png")]
        tar_names.sort()
        for tar_name in tar_names:
            tar_path=os.path.join(tar_file_folder,tar_name)
            tar_img=cv2.imread(tar_path,cv2.IMREAD_GRAYSCALE)
            tar_mask_path=os.path.join(tar_mask_folder,tar_name)
            tar_mask=cv2.imread(tar_mask_path,cv2.IMREAD_GRAYSCALE)
            ##260429 基于tar_mask对tar_img做均值化+掩码
            tar_mean=np.mean(tar_img)
            tar_center=tar_img-tar_mean
            tar_valid_mask=tar_mask>0
            tar_masked=np.zeros_like(tar_center)
            tar_masked[tar_valid_mask]=tar_center[tar_valid_mask]


            id=os.path.basename(tar_path).split(".")[0]

            # ========= GPU准确计时开始 =========
            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.perf_counter()

            # ew=5
            tar_aligned_patches,tmp_ct_list,record_list,coords1 = single_align_mask_orb(
                patch_size,overlap,
                src_img,tar_img,
                src_masked,
                src_mask,tar_mask,
                device,
                is_debug,
                edge_width)
            if is_debug:
                save_debug_records(
                    save_folder=save_folder,
                    view=sub,
                    tar_name=tar_name,
                    record_list=record_list,
                    coords1=coords1,
                    all_rows=all_rows
                )

            TA_ct_list.extend(tmp_ct_list)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            # ========= GPU准确计时结束 =========

            cost_time=end_time-start_time
            cost_time_list.append(cost_time)
            # sub_boost_list.append(boost_cnt_ratio)

            ##260417 临时 写入tar_aligned_patches
            for i,patch in enumerate(tar_aligned_patches):
                save_aligned_patches_dir=os.path.join(sub_save_folder,id)
                os.makedirs(save_aligned_patches_dir,exist_ok=True)
                save_aligned_patches_path=os.path.join(save_aligned_patches_dir,f"patch_{i:02d}.png")
                ##260419 适配
                if isinstance(patch,torch.Tensor):
                    patch=patch.cpu().numpy()
                cv2.imwrite(save_aligned_patches_path,patch)
        
        # sub_boost_ratio=np.mean(sub_boost_list)
        # tqdm.write(f"当前图像{sub}的提升比例:{sub_boost_ratio}")
    #     total_boost_cnt_ratio_list.append(sub_boost_ratio)
    
    # tqdm.write(f"总提升比例:{np.mean(total_boost_cnt_ratio_list)}")

    # print(f"（去掉前三次后）平均耗时:{np.mean(cost_time_list[:3])*1000}ms")
    print(f"(去掉前三次后)在子图做T_align_tenosr平均耗时:{np.mean(TA_ct_list[3:])*1000}ms")

    ##260429 统计
    if is_debug:
        finalize_debug_csv(save_folder, all_rows)

    return tar_aligned_patches




if __name__=="__main__":
    # total_folder=r"test_data\back_split"
    # save_folder=r"test_data\back_split_res"
    # total_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_split"
    # save_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_split_res"
    # total_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_split"
    # save_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_split_res"
    total_folder=r"C:\Users\15387\projects\260512_XHJ_data\260512_XHJ_re_pic"
    save_folder=r"C:\Users\15387\projects\260512_XHJ_data\260512_XHJ_re_pic_res"
    patch_size=512
    overlap=0
    device=torch.device("cuda:0")
    is_debug=True
    # is_debug=False
    edge_width=5
    batch_align_mask_orb(total_folder,save_folder,patch_size,overlap,device,is_debug,edge_width)
    
