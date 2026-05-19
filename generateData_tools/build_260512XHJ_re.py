import os
import shutil
from pathlib import Path
from tqdm import tqdm # 建议安装 tqdm 以显示进度条: pip install tqdm
import cv2

def batch_swap_and_copy(root_src_dir: str, root_dst_dir: str):
    """
    批量交换二级目录结构并复制文件。
    
    逻辑：
    源: root_src_dir / A / B / *.png
    目标: root_dst_dir / B / A / *.png
    
    参数:
    root_src_dir: 原始根目录 (例如: C:/.../260512_XHJ)
    root_dst_dir: 目标根目录 (例如: C:/.../260512_XHJ_re)
    """
    src_root = Path(root_src_dir)
    dst_root = Path(root_dst_dir)
    
    if not src_root.exists():
        print(f"错误: 源根目录不存在 -> {src_root}")
        return

    # 创建目标根目录
    dst_root.mkdir(parents=True, exist_ok=True)
    
    # 获取所有第一级子文件夹 (即 "A")
    level_1_dirs = [d for d in src_root.iterdir() if d.is_dir()]
    
    if not level_1_dirs:
        print("警告: 源根目录下没有找到子文件夹。")
        return

    print(f"发现 {len(level_1_dirs)} 个一级目录，开始批量处理...")

    total_files = 0
    
    # 使用 tqdm 显示整体进度
    for dir_a in tqdm(level_1_dirs, desc="Processing Level-1 Dirs"):
        name_a = dir_a.name
        
        # 获取第二级子文件夹 (即 "B")
        level_2_dirs = [d for d in dir_a.iterdir() if d.is_dir()]
        
        for dir_b in level_2_dirs:
            name_b = dir_b.name
            
            # 定义源路径和目标路径
            src_path = dir_a / name_b       # .../A/B
            dst_path = dst_root / name_b / name_a # .../re/B/A
            
            # 检查源路径下是否有图片
            image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
            try:
                src_files = [f for f in src_path.iterdir() if f.suffix.lower() in image_extensions]
            except Exception:
                continue
                
            if not src_files:
                continue
                
            # 创建目标目录
            dst_path.mkdir(parents=True, exist_ok=True)
            
            # 复制文件
            for src_file in src_files:
                file_stem = src_file.stem
                new_filename = f"{file_stem}.png"
                dst_file = dst_path / new_filename
                
                try:
                    # 1. 读取图像 (自动解码)
                    img = cv2.imread(str(src_file), cv2.IMREAD_UNCHANGED)
                    if img is None:
                        print(f"无法读取图像: {src_file}")
                        continue
                        
                    # 2. 写入图像 (重新编码为 PNG)
                    # cv2.imwrite 会根据后缀 .png 自动选择 PNG 编码器
                    cv2.imwrite(str(dst_file), img)
                    total_files += 1
                except Exception as e:
                    print(f"转换失败 {src_file}: {e}")

    print(f"\n处理完成！")
    print(f"目标根目录: {dst_root}")
    print(f"总共复制文件数: {total_files}")

if __name__ == "__main__":
    # # 配置路径
    # source_root = r"C:\Users\15387\projects\260512_XHJ"
    # target_root = r"C:\Users\15387\projects\260512_XHJ_re"
    # source_root=r"C:\Users\15387\projects\260513_XHJ_05data\260513_XHJ"
    # target_root=r"C:\Users\15387\projects\260513_XHJ_05data\260513_XHJ_re"
    source_root = r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ"
    target_root = r"C:\Users\15387\projects\260513_XHJ_03data\260513_XHJ_re"
    
    batch_swap_and_copy(
        root_src_dir=source_root,
        root_dst_dir=target_root
    )