# OrbTADiff

一个使用 ORB 粗对齐 + 枚举平移量细对齐后，通过对对齐后图像作差来生成 diff 图并做连通域分析的 Python 程序。

## 项目功能
1. 在+-edge_width内枚举平移量来对齐两张等大图片
2. (这里沿用了胡嵩学长的ORB粗对齐代码)利用ORB做整图对齐search->templ后,将图像切割成多个子图search_patches和templ_patches,
    再利用枚举平移的方法来二次对齐各个子图
3. 支持按mask指定对齐时的有效区域


## Tips
1. 传入二次对齐的核心函数前对于图像做了均值化操作,在二次对齐时张量内部会有负值元素
2. 二次对齐用于衡量对齐效果的得分函数为CCORR_NORM(0~1,越高越好)
3. 不做均值化的话,原图中的"像素值0"与"掩码"的向量含义相同,对于有大面积0的两张不同图像对齐时会有异常

## 最小测试流程：
0. 保证当前目录为260512_TaDiff
1. 安装相关环境
2. 按照流程步骤更新路径并运行


## 流程步骤
1. 检查数据.假设已经拿到260512_TaDiff\test_data

<details>
<summary>📁总数据集文件test_data</summary>
其中
test_data/back/back为原图
test_data/back_mask/back为有效区域掩码图

```bash
test_data
+---back
|   \---back
|       +---concat_1
|       |       1.png
|       |       2.png
|       |
|       +...
|
\---back_mask
    \---back
        +---concat_1
        |       1.png
        |       2.png
        |
        +...

```
</details>

2. 打开generateData_tools\resize.py,将其中参数更新为真实参数,运行
示例:
    ratio=0.5       -->>这里是把0.3倍图像转成0.15倍图像
    src_dir=r"test_data\back\back"      -->>这里是原始图像路径
    mask_dir=r"test_data\back_mask\back"    -->>这里是原始图像对应的掩码图路径
    tar_dir=r"test_data\back_resized"       -->>这里是处理后的pic和mask保存路径

<details>

```shell
python generateData_tools/resize.py
```

<summary>📁输入文件夹test_data\back\back和test_data\back_mask\back已在1中展示</summary>

<summary>📁输出文件夹test_data\back_resized</summary>

```bash
test_data\back_resized
+---concat_1
|   +---mask
|   |       1.png
|   |       2.png
|   |
|   \---pic
|           1.png
|           2.png
|
+---concat_2
|   +---mask
|   |       2.png
|   |       3.png
|   |
|   \---pic
|           2.png
|           3.png
|
+...
```

</details>


3. 打开generateData_tools\build_src&&tar.py,将其中参数更新为真实参数,运行
示例：
    resized_folder=r"test_data\back_resized"    -->上一步中得到的resize后pic+mask
    split_folder=r"test_data\back_split"    -->这一步的结果文件夹

<details>

```shell
python generateData_tools/build_src_tar.py
```

<summary>📁输入文件夹test_data\back_resized已在2中展示</summary>

<summary>📁输出文件夹test_data\back_split</summary>

```bash
test_data\back_split
+---concat_1
|   +---src
|   |       1.png
|   |
|   +---src_mask
|   |       1.png
|   |
|   +---tar
|   |       2.png
|   |
|   \---tar_mask
|           2.png
|
+...
|
\---concat_4
    +---src
    |       1.png
    |
    +---src_mask
    |       1.png
    |
    +---tar
    |       2.png
    |       3.png
    |
    \---tar_mask
            2.png
            3.png
```

</details>

4. 打开patch_orb_tools_debug.py，把其中参数更新为真实参数,运行
示例：
    total_folder=r"test_data\back_split"    -->上一步中得到的结果文件夹,内含分好了的src和tar,其中src一张,tar可以是多张
    save_folder=r"test_data\back_split_res"     -->保存结果文件夹
    patch_size=512      -->二次对齐时剪裁子图的大小
    overlap=0       -->预留的"剪裁子图时允许重叠"的接口,但开发过程中没有用到过
    device=torch.device("cuda:0")   -->使用GPU且指定设备号
    is_debug=True   -->是否开启debug模式,这里开了debug的话会测量核心函数T_align_tenosr_FFT_totalMask平均ct(打印)以及各步骤ct(存入summary.csv)
    edge_width=5    --->剪裁templ用到的边缘宽度,相当于允许的平移量(+-edge_width)
<details>

```shell
python patch_orb_tools_debug.py
```

<summary>📁输入文件夹test_data\back_split已在2中展示</summary>

<summary>📁输出文件夹test_data\back_split_res结构如下</summary>

```bash
test_data\back_split_res
+---concat_1
|   \---2
|           patch_0.png
|           patch_1.png
|           ...
|
+...
|
\---debug
    |   summary.csv
    |
    +---concat_1
    |   \---2
    |           patch_00.npy
    |           patch_01.npy
    |           patch_02.npy
    |           patch_03.npy
    |
    +...
```
</details>

## diff_record 最小调用示例

`diff_record` 是连续值差异强度图,保存 png 时只对可视化副本做归一化,不改变 npy 中的原始数值。

```python
import cv2
import numpy as np
import torch
from alignment_pipeline import single_align_and_build_diff_record_totalMask

ref = cv2.imread("ref.png", cv2.IMREAD_GRAYSCALE)
tar = cv2.imread("tar.png", cv2.IMREAD_GRAYSCALE)
ref_mask = cv2.imread("ref_mask.png", cv2.IMREAD_GRAYSCALE)
tar_mask = cv2.imread("tar_mask.png", cv2.IMREAD_GRAYSCALE)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

diff_record, tar_aligned_patches, tmp_ct_list, record_list, coords = (
    single_align_and_build_diff_record_totalMask(
        ref_image=ref,
        tar_image=tar,
        ref_mask=ref_mask,
        tar_mask=tar_mask,
        patch_size=512,
        overlap=16,
        device=device,
        edge_width=5,
        is_debug=True,
    )
)

diff_vis = cv2.normalize(diff_record, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite("diff_record.png", diff_vis)
np.save("diff_record.npy", diff_record)
```

## 生产管线

`alignment_pipeline.py` 将流程拆成 ORB、warp、TA、diff_record 四段,方便单独测试或替换其中某一段。

```python
from alignment_pipeline import (
    compute_orb_global_alignment,
    warp_image_and_mask_to_ref,
    run_ta_patch_alignment_totalMask,
    build_diff_record_from_aligned_patches,
    run_diff_record_pipeline,
    batch_build_diff_record_totalMask,
)
```

单图生产入口:

```python
result = run_diff_record_pipeline(
    ref_image=ref,
    tar_image=tar,
    ref_mask=ref_mask,
    tar_mask=tar_mask,
    patch_size=512,
    overlap=16,
    device=device,
    edge_width=5,
    is_debug=False,
)

diff_record = result.diff_record
```

批量生产入口:

```python
batch_build_diff_record_totalMask(
    total_folder=r"test_data\back_split",
    save_folder=r"output\diff_batch",
    patch_size=512,
    overlap=16,
    device=device,
    edge_width=5,
    is_debug=False,
    normalize_png=False,
    save_png=True,
    save_npy=True,
    save_patches=False,
    warmup_first=True,
    use_torch_diff=False,
    return_diff_tensor=False,
)
```

批量运行后会在 `save_folder/summary.csv` 中写出 `orb_ct`、`ta_ct`、`diff_ct`、`total_ct`,单位均为 ms。其中 `orb_ct` 包含 ORB 矩阵计算和全局 warp,`ta_ct` 包含 masked patch 准备和二阶段对齐,`diff_ct` 包含整图 `diff_record` 构建。

`ta_ct` 还会拆分为:

```text
ta_masked_ct       构造 ref/tar masked 图
ta_tensor_ct       numpy 转 torch tensor 并搬到 device
ta_split_ct        split/extract patch
ta_align_ct        align_patches_affine_tensor_ct_totalMask 总耗时
ta_other_ct        TA 外层总耗时减去上述四项后的残差
ta_patch_mean_ct   tmp_ct_list 中单 patch 对齐均值
ta_patch_min_ct    tmp_ct_list 中单 patch 对齐最小值
ta_patch_max_ct    tmp_ct_list 中单 patch 对齐最大值
ta_patch_count     tmp_ct_list 中实际计时 patch 数
```

当前生产管线中已对外围耗时做了几处优化:同一 view 下的 `ref_masked`、`ref_tensor`、`ref_patches` 和 TA `ref_cache` 会在批量流程中缓存复用,这部分一次性成本会写入 `ref_cache_ct`;TA masked 图构造使用连续数组乘法替代布尔索引写回;diff 阶段遇到整数平移矩阵时使用 slice 替代 `cv2.warpAffine`,非整数或非平移矩阵会自动回退到 `cv2.warpAffine`。`warmup_first=True` 会用首张 tar 先跑一遍不保存结果的预热流程,用于降低 CUDA/FFT 首次调用长尾对正式 CSV 计时的影响。

批量流程默认只在 `save_patches=True` 时返回并保存 `tar_aligned_patches`;如果只需要 `diff_record`,会跳过这些 patch 临时数组的构造。

如果后续流程希望继续使用 tensor,可以打开 `use_torch_diff=True`。此时 diff 阶段会用 torch slice 在 `device` 上直接构建 `diff_record`,并在 `result.diff_record_tensor` 中返回同一个 tensor;只有 `save_png=True` 或 `save_npy=True` 时才会为了保存转回 numpy。当前 torch diff 路径只支持现有 TA 输出的整数平移矩阵,其它矩阵类型会报错以避免静默走错结果。

5. (这里开始是对上面的得到的结果做可视化来验证效果) 这一步的效果是把子图裁出来
如果有需要的话可以自己改一下代码把tar的子图也生成出来
打开generateData_tools\build_src_patches.py,替换其中的参数为真实参数,运行
示例:
    total_folder=r"test_data\back_split"    -->保存split数据的文件夹
    save_folder=r"test_data\back_patches"   -->保存patch数据的文件夹

<details>

```shell
pyton generateData_tools/build_src_patches.py
```

<summary>输入文件夹test_data\back_split已在3中展示</summary>

<summary>输出文件夹test_data\back_patches</summary>

```bash
test_data\back_patches
+---concat_1
|   +---src
|   |   +---coords
|   |   \---patches_src
|   |           patch_00.png
|   |           patch_01.png
|   |           patch_02.png
|   |           patch_03.png
|   |           patch_04.png
|   |          ...
|   |
|   +---src_mask_patch
|   |   \---1
|   |           patch_00.png
|   |           patch_01.png
|   |           patch_02.png
|   |           patch_03.png
|   |           patch_04.png
|   |           ...
|   |
|   \---tar_mask_patch
|       \---2
|               patch_00.png
|               patch_01.png
|               patch_02.png
|               patch_03.png
|               patch_04.png
|               ...
|
+...
```

</details>

6. 打开overlap.py,将其中参数更新为真实参数,运行
示例:
    patches_folder=r"test_data\back_patches"        -->保存patch数据的文件夹,这里要用到其中的src_patch,用tar_align_patch_res和src_patch叠加展示对齐效果
    result_folder=r"test_data\back_split_res"       -->保存对齐结果的数据集,这里用到tar_align_patch_res
    overlap_folder=r"test_data\back_split_res_overlap"      -->保存对齐结果数据集

<details>

```shell
pyton overlap.py
```

<summary>输入文件夹test_data\back_patches已在5中展示</summary>
<summary>输入文件夹test_data\back_split_res已在4中展示</summary>

<summary>输出文件夹test_data\back_split_res_overlap</summary>

```bash
test_data\back_split_res_overlap
+---concat_1
|   \---2
|           patch_00.png
|           patch_01.png
|           patch_02.png
|           patch_03.png
|           patch_04.png
|           ...
|
+...
```

</details>

## 核心模块T_align_tensor的代码层面简要介绍
1.传入均值化+mask之后的templ和search
2.按照edge_width对templ的上下做裁剪,得到templ_crop
3.利用templ_crop在search上滑动,计算每种重合的CCORR_NORM得分
    3.1 加速:CCORR_NORM可以拆分成 templ_crop和search的点积\templ_crop的模长\search的模长
    3.2 templ_crop和search的点积:用卷积或FFT模拟,其中如果卷积核templ_crop小于一定阈值卷积快\否则FFT快
    3.3 templ_crop模长:通用的,可以提前计算而非每张图像单独算
    3.4 search模长:可以用卷积/FFT在search**2上模拟,但对于CCORR_NORM来讲可以用积分图(如果时CCOEFF_NORM的话得另外处理)
4.选出CCORR_NORM得分最高的idx反推最佳平移量tx\ty
