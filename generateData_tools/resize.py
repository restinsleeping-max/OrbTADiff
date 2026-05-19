import cv2
import numpy as np
import os
import re
from tqdm import tqdm


def batch_resize(src_folder: str, tar_folder: str,ratio:float) -> None:
    src_name_list=os.listdir(src_folder)
    for src_name in src_name_list:
        src_path=os.path.join(src_folder,src_name)
        tar_path=os.path.join(tar_folder,src_name)
        img=cv2.imread(src_path)
        h,w=img.shape[:2]
        tar_w=int(w*ratio)
        tar_h=int(h*ratio)
        resized_img=cv2.resize(img,(tar_w,tar_h),interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(tar_path,resized_img)
    # input("请输入任意字符以继续...")
    


# 使用示例
if __name__ == "__main__":
    # 读取图像
    ratio=0.5   ##这里是把0.3倍图像转成0.15倍图像
    # src_dir=r"test_data\back\back"
    # mask_dir=r"test_data\back_mask\back"
    # tar_dir=r"test_data\back_resized"
    # src_dir=r"C:\Users\15387\projects\260430_dm\1141\改良光照_ok_with_locate_0422\dm1141_OK\back\back"
    # mask_dir=r"C:\Users\15387\projects\260430_dm\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_mask\back"
    # tar_dir=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_resized"
    src_dir=r"C:\Users\15387\projects\260430_dm\1141\改良光照_ok_with_locate_0422\dm1141_OK\front\front"
    mask_dir=r"C:\Users\15387\projects\260430_dm\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_mask\front"
    tar_dir=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_resized"
    os.makedirs(tar_dir,exist_ok=True)
    view_folder_list=os.listdir(src_dir)
    for view_folder in tqdm(view_folder_list,total=len(view_folder_list)):
        src_folder=os.path.join(src_dir,view_folder)
        mask_folder=os.path.join(mask_dir,view_folder)
        tar_folder=os.path.join(tar_dir,view_folder,"pic")
        tar_mask_folder=os.path.join(tar_dir,view_folder,"mask")
        os.makedirs(tar_folder,exist_ok=True)
        os.makedirs(tar_mask_folder,exist_ok=True)
        batch_resize(src_folder,tar_folder,ratio)
        batch_resize(mask_folder,tar_mask_folder,ratio)
