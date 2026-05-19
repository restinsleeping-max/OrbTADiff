import cv2
import os
import shutil
from tqdm import tqdm

def split_into_ref_tar(src_folder:str,save_folder:str):
    src_view_list=os.listdir(src_folder)
    for view_name in tqdm(src_view_list,total=len(src_view_list),desc="处理中"):
        view_path=os.path.join(src_folder,view_name)
        src_name_list=os.listdir(view_path)

        ref_name=src_name_list[0]
        ref_path=os.path.join(src_folder,view_name,ref_name)

        save_ref_folder=os.path.join(save_folder,view_name,"src")
        save_tar_folder=os.path.join(save_folder,view_name,"tar")
        os.makedirs(save_ref_folder,exist_ok=True)
        os.makedirs(save_tar_folder,exist_ok=True)

        save_ref_path=os.path.join(save_ref_folder,ref_name)
        shutil.copy(ref_path,save_ref_path)
        
        for tar_name in src_name_list[1:]:
            tar_path=os.path.join(src_folder,view_name,tar_name)
            save_tar_path=os.path.join(save_tar_folder,tar_name)
            shutil.copy(tar_path,save_tar_path)

def split_mask_into_ref_tar(src_folder:str,save_folder:str):
    src_view_list=os.listdir(src_folder)
    for view_name in tqdm(src_view_list,total=len(src_view_list),desc="处理中"):
        view_path=os.path.join(src_folder,view_name)
        src_name_list=os.listdir(view_path)

        ref_name=src_name_list[0]
        ref_path=os.path.join(src_folder,view_name,ref_name)

        save_ref_folder=os.path.join(save_folder,view_name,"src_mask")
        save_tar_folder=os.path.join(save_folder,view_name,"tar_mask")
        os.makedirs(save_ref_folder,exist_ok=True)
        os.makedirs(save_tar_folder,exist_ok=True)

        save_ref_path=os.path.join(save_ref_folder,ref_name)
        shutil.copy(ref_path,save_ref_path)
        
        for tar_name in src_name_list[1:]:
            tar_path=os.path.join(src_folder,view_name,tar_name)
            save_tar_path=os.path.join(save_tar_folder,tar_name)
            shutil.copy(tar_path,save_tar_path)

def split_resized_into_src_tar(file_folder:str,save_folder:str,sub_name:str):
    view_names=os.listdir(file_folder)
    for view_name in tqdm(view_names,total=len(view_names),desc="处理中"):
        view_path=os.path.join(file_folder,view_name)
        # src_name_list=os.listdir(view_path)
        # ref_name=src_name_list[0]
        ###260512 这个地方记得改后缀
        # pic_folder=os.path.join(view_path,"pic")
        # pic_folder=os.path.join(view_path,"svm")
        # pic_folder=os.path.join(view_path,"pca")
        ##260513 干脆统一后缀
        pic_folder=os.path.join(view_path,sub_name)
        mask_folder=os.path.join(view_path,"mask")
        pic_names=os.listdir(pic_folder)
        src_name=pic_names[0]
        ##拿到src的路径
        src_path=os.path.join(pic_folder,src_name)
        src_mask_path=os.path.join(mask_folder,src_name)

        ##造一下src_save
        save_src_folder=os.path.join(save_folder,view_name,"src")
        save_src_mask_folder=os.path.join(save_folder,view_name,"src_mask")
        os.makedirs(save_src_folder,exist_ok=True)
        os.makedirs(save_src_mask_folder,exist_ok=True)
        shutil.copy(src_path,os.path.join(save_src_folder,src_name))
        shutil.copy(src_mask_path,os.path.join(save_src_mask_folder,src_name))

        ##造tar路径
        for tar_name in pic_names[1:]:
            tar_path=os.path.join(pic_folder,tar_name)
            tar_mask_path=os.path.join(mask_folder,tar_name)
            save_tar_folder=os.path.join(save_folder,view_name,"tar")
            save_tar_mask_folder=os.path.join(save_folder,view_name,"tar_mask")
            os.makedirs(save_tar_folder,exist_ok=True)
            os.makedirs(save_tar_mask_folder,exist_ok=True)
            shutil.copy(tar_path,os.path.join(save_tar_folder,tar_name))
            shutil.copy(tar_mask_path,os.path.join(save_tar_mask_folder,tar_name))



if __name__=="__main__":
    # src_folder=r"C:\Users\15387\projects\orb\260430_toV6\test_data\back\back"
    # mask_folder=r"C:\Users\15387\projects\orb\260430_toV6\test_data\back_mask\back"
    # save_src_folder=r"C:\Users\15387\projects\orb\260430_toV6\test_data\back_split\back"
    # save_mask_folder=r"C:\Users\15387\projects\orb\260430_toV6\test_data\back_mask_split\back"
    # split_into_ref_tar(src_folder,save_src_folder)
    # split_mask_into_ref_tar(mask_folder,save_mask_folder)
    # resized_folder=r"test_data\back_resized"
    # split_folder=r"test_data\back_split"
    # resized_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_resized"
    # split_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\back_split"
    # resized_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_resized"
    # split_folder=r"C:\Users\15387\projects\260430_dm_test\1141\改良光照_ok_with_locate_0422\dm1141_OK\front_split"
    # split_resized_into_src_tar(resized_folder,split_folder)
    # re_folder=r"C:\Users\15387\projects\260512_XHJ_data\260512_XHJ_re"
    # split_folder=r"C:\Users\15387\projects\260512_XHJ_data\260512_XHJ_re_pic"
    # split_folder=r"C:\Users\15387\projects\260512_XHJ_data\260512_XHJ_re_svm"
    # split_folder=r"C:\Users\15387\projects\260512_XHJ_data\260512_XHJ_re_pca"
    # re_folder=r"C:\Users\15387\projects\260513_XHJ_05data\260513_XHJ_re"
    # # split_folder=r"C:\Users\15387\projects\260513_XHJ_05data\260513_XHJ_re_pic"
    # # split_folder=r"C:\Users\15387\projects\260513_XHJ_05data\260513_XHJ_re_svm"
    # split_folder=r"C:\Users\15387\projects\260513_XHJ_05data\260513_XHJ_re_pca"
    re_folder=r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re"
    split_folder=r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re_pca"
    sub_name="pca"
    split_resized_into_src_tar(re_folder,split_folder,sub_name)