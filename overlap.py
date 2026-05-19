import numpy as np
import cv2
import os
from tqdm import tqdm

def create_rgb_overlay(ref_img, aligned_img):
    """
    将参考图放入红色通道，对齐图放入蓝色通道，生成叠加图。
    绿色通道留空（黑色）。
    
    Args:
        ref_img: 参考图 (灰度图, uint8)
        aligned_img: 对齐后的图 (灰度图, uint8)
        
    Returns:
        overlay_img: BGR格式的叠加图
    """
    # 确保两张图尺寸一致
    if ref_img.shape != aligned_img.shape:
        # 如果尺寸不一致，强制resize aligned_img 到 ref_img 的大小
        aligned_img = cv2.resize(aligned_img, (ref_img.shape[1], ref_img.shape[0]))

    h, w = ref_img.shape
    
    # 创建全黑的三通道图像 (H, W, 3)
    overlay_img = np.zeros((h, w, 3), dtype=np.uint8)
    
    # OpenCV 默认是 BGR 顺序
    overlay_img[:, :, 2] = aligned_img
    overlay_img[:, :, 0] = ref_img

    # aligned_mask=aligned_img>0
    # ref_mask=ref_img>0
    # overlay_img[aligned_mask,2]=255
    # overlay_img[ref_mask,0]=255
    
    return overlay_img

def overlap_main(ref_folder,res_folder,save_folder,base_ratio=None):
    """  
    叠加显示的主函数

    Args:
        ref_folder: 参考文件所在文件夹路径
        res_folder: res文件所在文件夹路径
        save_folder: 保存对齐结果图片的文件夹路径
        base_ratio: 把大图resize成小图再计算变换矩阵

    从ref里找到每个view_(/d+)的参考图，然后在view里寻找view_(/d+)文件夹，对其子文件夹下的图片进行对齐
    """
    # from utils import resize_image_scale
    view_names=os.listdir(ref_folder)

    ##260408 初始化一个评估用的列表
    eval_list=[]
    ct_list=[]

    for view_name in tqdm(view_names,total=len(view_names),desc='可视化中'):
        #拿到参考图
        concat_name=view_name.replace("view","concat")
        ref_path=os.path.join(ref_folder,view_name)
        ref_img_ori=cv2.imread(ref_path,cv2.IMREAD_GRAYSCALE)

        #遍历需要匹配的图像
        file_name=os.path.join(res_folder,view_name)
        res_img=cv2.imread(file_name,cv2.IMREAD_GRAYSCALE)

        overlay_img=create_rgb_overlay(ref_img_ori,res_img)
        # overlay_img=ref_img_ori-res_img


        ##先打开保存看一下对其效果
        os.makedirs(save_folder,exist_ok=True)
        save_path=os.path.join(save_folder,concat_name)
        cv2.imwrite(save_path,overlay_img)



if __name__ == '__main__':
    # base_ratio=0.125    #图像缩小到八分之一
    # base_ratio=1 ##b不做变换
    # res_folder=r"C:\Users\15387\AppData\baidunetdisk\dm1123M\resized_output\reorganized_output\front_res_v4"
    # ref_folder=r"C:\Users\15387\AppData\baidunetdisk\dm1123M\resized_output\reorganized_output\front_ref"
    # save_folder=r"C:\Users\15387\AppData\baidunetdisk\dm1123M\resized_output\reorganized_output\front_overlap_v4"
    # # os.makedirs(save_folder, exist_ok=True)
    # overlap_main(ref_folder,res_folder,save_folder,base_ratio)

    # ref_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_v6_stepwise\patches_src"
    # aligned_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_v6_stepwise\aligned_patches"
    # save_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_v6_stepwise\overlap"
    # ref_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_v6_stepwise\patches_src"
    # aligned_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_v5\aligned_patches"
    # save_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_v5\overlap"
    # ref_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_v7_stepwise\patches_src"
    # aligned_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_v7_stepwise\aligned_patches"
    # save_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_v7_stepwise\overlap"
    # ref_folder=r"C:\Users\15387\projects\orb\test_v8\patches_src"
    # aligned_folder=r"C:\Users\15387\projects\orb\test_v8\aligned_patches"
    # save_folder=r"C:\Users\15387\projects\orb\test_v8\overlap"
    # ref_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized\back_concat_25\src\patches_src"
    # aligned_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res\back_concat_25\4"
    # save_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_vis\back_concat_25\4"
    # ref_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized\front_concat_16\src\patches_src"
    # aligned_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res\front_concat_16\4"
    # save_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_vis\front_concat_16\4"
    # overlap_main(ref_folder,aligned_folder,save_folder)
    # orb_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_orb\front_concat_45\5"
    # aligned_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res\front_concat_45\5"
    # save_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_orbMtVis\front_concat_45\5"
    # overlap_main(orb_folder,aligned_folder,save_folder)
    # ref_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized\front_concat_45\src\patches_src"
    # orb_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_orb\front_concat_45\5"
    # save_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_orb_vis\front_concat_45\5"
    # ref_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized\front_concat_45\src\patches_src"
    # orb_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_orb\front_concat_45\5"
    # save_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_orb_vis\front_concat_45\5"
    # overlap_main(ref_folder,orb_folder,save_folder)
    # ref_src_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized"
    # tar_src_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_TA"
    # save_src_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_TA_vis"
    # ref_src_folder=r"C:\Users\15387\projects\260424_dm1141\test_015_output"
    # tar_src_folder=r"C:\Users\15387\projects\260424_dm1141\test_015_output_res"
    # save_src_folder=r"C:\Users\15387\projects\260424_dm1141\test_015_output_res_vis"
    # ref_src_folder=r"C:\Users\15387\projects\260424_dm1141\midcheck\test_015_output"
    # tar_src_folder=r"C:\Users\15387\projects\260424_dm1141\midcheck\test_015_output_res"
    # save_src_folder=r"C:\Users\15387\projects\260424_dm1141\midcheck\test_015_output_res_vis"
    # ref_src_folder=r"C:\Users\15387\projects\260424_xhj\424"
    # tar_src_folder=r"C:\Users\15387\projects\260424_xhj\424_res"
    # save_src_folder=r"C:\Users\15387\projects\260424_xhj\424_res_vis"
    # sub_src_names=os.listdir(ref_src_folder)
    # for name in sub_src_names:
    #     sub_src_folder=os.path.join(ref_src_folder,name)
    #     ref_folder=os.path.join(sub_src_folder,"src","patches_src")
    #     sub_tar_folder=os.path.join(tar_src_folder,name)
    #     pic_names=os.listdir(sub_tar_folder)
    #     for pic_name in pic_names:
    #         tar_folder=os.path.join(sub_tar_folder,pic_name)
    #         save_folder=os.path.join(save_src_folder,name,pic_name)
    #         overlap_main(ref_folder,tar_folder,save_folder)
    # tensor_src_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_TA_tensor"
    # ori_src_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_TA"
    # save_src_folder=r"C:\Users\15387\projects\orb\Circuit_compare\test_data\test_batch_resized_res_TA_overlap"
    # sub_src_names=os.listdir(tensor_src_folder)
    # for name in sub_src_names:
    #     sub_tensor_folder=os.path.join(tensor_src_folder,name)
    #     sub_ori_folder=os.path.join(ori_src_folder,name)
    #     sub_save_folder=os.path.join(save_src_folder,name)
    #     pic_names=os.listdir(sub_ori_folder)
    #     for pic_name in pic_names:
    #         tensor_folder=os.path.join(sub_tensor_folder,pic_name)
    #         ori_folder=os.path.join(sub_ori_folder,pic_name)
    #         save_folder=os.path.join(save_src_folder,name,pic_name)
    #         overlap_main(tensor_folder,ori_folder,save_folder)

    # patches_folder=r"test_data\back_patches"
    # result_folder=r"test_data\back_split_res"
    # overlap_folder=r"test_data\back_split_res_overlap"
    # patches_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_patches"
    # result_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_split_res"
    # overlap_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_split_res_overlap"
    patches_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_patches"
    result_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_split_res"
    overlap_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_split_res_overlap"
    sub_view_names=os.listdir(patches_folder)
    for view_name in sub_view_names:
        patch_dir=os.path.join(patches_folder,view_name,'src','patches_src')

        sub_result_folder=os.path.join(result_folder,view_name)
        if not os.path.exists(sub_result_folder):
            continue
        sub_overlap_folder=os.path.join(overlap_folder,view_name)
        for res_name in os.listdir(sub_result_folder):
            # patch_names=os.listdir(os.path.join(sub_patch_folder,pic_name))
            res_dir=os.path.join(sub_result_folder,res_name)
            overlap_dir=os.path.join(sub_overlap_folder,res_name)
            overlap_main(res_dir,patch_dir,overlap_dir)


