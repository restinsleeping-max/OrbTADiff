import os
import cv2
import numpy as np
from typing import List, Tuple
from pathlib import Path
from tqdm import tqdm


##1.拆分滑窗v2,不要填灰,触及边界了就回退n长度
def split_into_patches(
    image: np.ndarray,
    patch_size: int,
    overlap: int = 0,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """
    将图像切分为带 overlap 的 patch
    要求是预留overlap接口，
    若切图时步长不能整除则回退n长度直到取整

    Args:
        image: 输入图像 (H, W, C) 或 (H, W)
        patch_size: patch边长
        overlap: 重叠大小（0 <= overlap < patch_size）

    Returns:
        patches: patch列表
        coords: 每个patch左上角在原图中的坐标 (y, x)
    """

    assert 0 <= overlap < patch_size, "overlap 必须小于 patch_size"

    H, W = image.shape[:2]
    stride = patch_size - overlap

    ##计算range
    if H<patch_size:
        y_range=[0]
    else:
        #预生成range,若range的边界未覆盖底部则计算回退
        y_range=list(range(0,H-patch_size+1,stride))
        if y_range[-1]+patch_size<H:
            y_range.append(H-patch_size)

    if W<patch_size:
        x_range=[0]
    else:
        #预生成range,若range的边界未覆盖底部则计算回退
        x_range=list(range(0,W-patch_size+1,stride))
        if x_range[-1]+patch_size<W:
            x_range.append(W-patch_size)

    # ---- 切 patch ----
    patches = []
    coords = []

    for y in y_range:
        for x in x_range:
            patch = image[y:y + patch_size, x:x + patch_size]
            patches.append(patch)
            coords.append((y, x))  # 记录左上角位置

    return patches, coords



def single_split(image_path:str,save_dir:str):
    patch_size=512
    overlap=0
    # image_path=r"C:\Users\15387\projects\orb\test_v8\tar\2_resized.png"
    # save_dir=r"C:\Users\15387\projects\orb\test_v9"
    image=cv2.imread(image_path,cv2.IMREAD_GRAYSCALE)

    # ##260424 0.3resize
    # image=cv2.resize(image,(image.shape[1]//2,image.shape[0]//2),interpolation=cv2.INTER_NEAREST)
    # save_patches_dir=os.path.join(save_dir,"patches_tar")
    save_patches_dir=os.path.join(save_dir,"patches_src")
    # save_patches_dir=os.path.join(save_dir,"patches_mask")
    save_coords_dir=os.path.join(save_dir,"coords")
    os.makedirs(save_patches_dir,exist_ok=True)
    os.makedirs(save_coords_dir,exist_ok=True)
    
    # patches,coords,padded=split_into_patches(image,patch_size,overlap)
    patches,coords=split_into_patches(image,patch_size,overlap)
    for i,patch in enumerate(patches):
        patch_coords=image[coords[i][0]:coords[i][0]+patch_size,coords[i][1]:coords[i][1]+patch_size]
        # if patch-patch_coords is not None:
        if np.any(patch!=patch_coords):
            # print("patch-patch_coords is not None")
            raise ValueError("裁剪出来的子图和索引对不上")
        save_patches_path=os.path.join(save_patches_dir,f"patch_{i:02d}.png")
        # save_croods_path=os.path.join(save_coords_dir,f"patch_{i:02d}_coord.png")
        cv2.imwrite(save_patches_path,patch)
        # cv2.imwrite(save_croods_path,patch_coords)
    
    # print("测试split模块完成")

def batch_split(src_folder:str,save_folder:str):
    view_list=os.listdir(src_folder)
    for view_name in view_list:
        view_folder=os.path.join(src_folder,view_name,"src")
        save_dir=os.path.join(save_folder,view_name,"src")
        ##260429 生成mask子图
        # view_folder=os.path.join(src_folder,view_name,"mask")
        # img_name=os.listdir(view_folder)[0]
        img_files=[f for f in os.listdir(view_folder) if f.endswith(".jpg") or f.endswith(".png")]
        img_name=img_files[0]
        img_path=os.path.join(view_folder,img_name)
        # single_split(img_path,view_folder)
        single_split(img_path,save_dir)
    # input("检查")
    



def single_mask_split(image_path:str,save_dir:str):
    patch_size=512
    overlap=0
    image=cv2.imread(image_path,cv2.IMREAD_GRAYSCALE)

    # save_patches_dir=os.path.join(save_dir,"patches_src")
    # save_patches_dir=os.path.join(save_dir,"patches_mask")
    # ##260430 拿到上一级文件夹名字
    # p=Path(image_path)
    # save_patches_dir=os.path.join(save_dir,p.parent.name)

    # save_coords_dir=os.path.join(save_dir,"coords")
    # os.makedirs(save_patches_dir,exist_ok=True)
    # os.makedirs(save_coords_dir,exist_ok=True)

    os.makedirs(save_dir,exist_ok=True)
    # patches,coords,padded=split_into_patches(image,patch_size,overlap)
    patches,coords=split_into_patches(image,patch_size,overlap)
    ##260430 拿到图片名
    p=Path(image_path)
    p_name=p.name.split(".")[0]
    for i,patch in enumerate(patches):
        patch_coords=image[coords[i][0]:coords[i][0]+patch_size,coords[i][1]:coords[i][1]+patch_size]
        # if patch-patch_coords is not None:
        if np.any(patch!=patch_coords):
            # print("patch-patch_coords is not None")
            raise ValueError("裁剪出来的子图和索引对不上")
        # save_patches_path=os.path.join(save_patches_dir,f"patch_{i}.png")
        # save_patches_path=os.path.join(save_dir,p_name,f"patch_{i}.png")
        save_patches_dir=os.path.join(save_dir,p_name)
        os.makedirs(save_patches_dir,exist_ok=True)
        save_patches_path=os.path.join(save_patches_dir,f"patch_{i:02d}.png")
        # save_croods_path=os.path.join(save_coords_dir,f"patch_{i}_coord.png")
        cv2.imwrite(save_patches_path,patch)
        # cv2.imwrite(save_croods_path,patch_coords)
    
    # print("测试split模块完成")

def batch_mask_split(src_folder:str,save_folder:str):
    view_list=os.listdir(src_folder)
    for view_name in view_list:
        # view_folder=os.path.join(src_folder,view_name,"src")
        ##260429 生成mask子图
        # view_folder=os.path.join(src_folder,view_name,"mask")
        # img_name=os.listdir(view_folder)[0]
        # img_files=[f for f in os.listdir(view_folder) if f.endswith(".jpg")]
        # img_name=img_files[0]
        # img_path=os.path.join(view_folder,img_name)
        # single_split(img_path,view_folder)
        src_mask_folder=os.path.join(src_folder,view_name,"src_mask")
        tar_mask_folder=os.path.join(src_folder,view_name,"tar_mask")
        if not os.path.exists(tar_mask_folder):
            continue
        src_mask_names=os.listdir(src_mask_folder)
        src_mask_save_folder=os.path.join(save_folder,view_name,"src_mask_patch")
        for src_mask_name in src_mask_names:
            src_mask_path=os.path.join(src_mask_folder,src_mask_name)
            single_mask_split(src_mask_path,src_mask_save_folder)
        tar_mask_names=os.listdir(tar_mask_folder)
        tar_mask_save_folder=os.path.join(save_folder,view_name,"tar_mask_patch")
        for tar_mask_name in tar_mask_names:
            tar_mask_path=os.path.join(tar_mask_folder,tar_mask_name)
            single_mask_split(tar_mask_path,tar_mask_save_folder)
    # input("检查")



if __name__ == "__main__":
    # total_folder=r"test_data\back_split"
    # save_folder=r"test_data\back_patches"
    # total_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_split"
    # save_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_patches"
    total_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_split"
    save_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_patches"
    batch_split(total_folder,save_folder)
    batch_mask_split(total_folder,save_folder)