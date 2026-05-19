import os
import cv2
import numpy as np
from typing import List, Tuple

# 配置路径
# FOLDER_A = r"C:\Users\15387\projects\260513_XHJ_03data\260513_exam_svm\edgewidth7"
# FOLDER_B = r"C:\Users\15387\projects\260513_XHJ_03data\260513_exam_svm\edgewidth15"
FOLDER_A=r"C:\Users\15387\projects\260513_XHJ_03data\260513_exam_svm_tar\edgewidth7_raw"
FOLDER_B=r"C:\Users\15387\projects\260513_XHJ_03data\260513_exam_svm_tar\cxx_svm_diff"
OUTPUT_DIR = r"C:\Users\15387\projects\260513_XHJ_03data\260513_exam_svm_tar\compare_py_cxx"

def get_image_files(folder: str) -> List[str]:
    """获取文件夹下所有支持的图片文件名"""
    if not os.path.isdir(folder):
        return []
    exts = ('.png', '.jpg', '.jpeg', '.bmp')
    return [f for f in os.listdir(folder) if f.lower().endswith(exts)]

def resize_to_match_height(img_a: np.ndarray, img_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """将两张图片调整为相同的高度，以便水平拼接"""
    h_a, w_a = img_a.shape[:2]
    h_b, w_b = img_b.shape[:2]
    
    if h_a == h_b:
        return img_a, img_b
    
    # 以较高的那个为基准，或者以较矮的为基准？通常以较矮的为准避免放大模糊，或者统一缩放
    # 这里我们选择统一缩放到两者中较小的高度，保持比例
    target_h = min(h_a, h_b)
    
    w_a_new = int(w_a * (target_h / h_a))
    w_b_new = int(w_b * (target_h / h_b))
    
    img_a_resized = cv2.resize(img_a, (w_a_new, target_h), interpolation=cv2.INTER_AREA)
    img_b_resized = cv2.resize(img_b, (w_b_new, target_h), interpolation=cv2.INTER_AREA)
    
    return img_a_resized, img_b_resized

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    files_a = get_image_files(FOLDER_A)
    files_b = set(get_image_files(FOLDER_B)) # 转为集合加速查找
    
    matched_count = 0
    missing_count = 0
    
    print(f"开始在 {FOLDER_A} 和 {FOLDER_B} 之间匹配图片...")
    
    for filename in files_a:
        path_a = os.path.join(FOLDER_A, filename)
        path_b = os.path.join(FOLDER_B, filename)
        
        if filename not in files_b:
            missing_count += 1
            continue
            
        # 读取图片
        img_a = cv2.imread(path_a)
        img_b = cv2.imread(path_b)
        
        if img_a is None or img_b is None:
            print(f"警告: 无法读取图片 {filename}")
            continue
            
        # 调整高度一致
        img_a_resized, img_b_resized = resize_to_match_height(img_a, img_b)
        
        # 添加标签 (可选)
        h, w_a = img_a_resized.shape[:2]
        _, w_b = img_b_resized.shape[:2]
        
        # 创建白色背景用于放标签
        label_h = 30
        bg_a = np.ones((label_h, w_a, 3), dtype=np.uint8) * 255
        bg_b = np.ones((label_h, w_b, 3), dtype=np.uint8) * 255
        
        cv2.putText(bg_a, "py", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.putText(bg_b, "cxx", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        # 垂直拼接标签和图片
        panel_a = np.vstack([bg_a, img_a_resized])
        panel_b = np.vstack([bg_b, img_b_resized])
        
        # 水平拼接
        combined = np.hstack([panel_a, panel_b])
        
        # 保存
        output_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(output_path, combined)
        matched_count += 1
        
    print(f"处理完成！")
    print(f"成功拼接: {matched_count} 张")
    print(f"未找到匹配: {missing_count} 张")
    print(f"结果已保存至: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()