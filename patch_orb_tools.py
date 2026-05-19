import numpy as np
import cv2
from typing import Tuple, Optional, Dict, List,Union
from tqdm import tqdm
import torch
import torch.nn.functional as F
import time
import os


##260418 测试 只做加速后的平移抖动
from T_utils import T_align_tenosr_FFT,TemplateCache,preprocess_template_tensor
from T_utils import T_align_tenosr_FFT_txty
from T_utils import T_align_tenosr_mask_replace0
from T_utils import preprocess_template_tensor_v0,T_align_tenosr_FFT_totalMask

##工具函数，用来辅助后续算得分
def CCORR_NORM_tensor(img1, img2, mask=None, eps=1e-8):
    # img1 = img1.float()
    # img2 = img2.float()

    if mask is not None:
        mask = mask.float()
        img1 = img1 * mask
        img2 = img2 * mask

    num = torch.sum(img1 * img2)
    den = torch.sqrt(torch.sum(img1**2) * torch.sum(img2**2) + eps)

    return num / den

##工具函数，用来辅助后面的resize
def resize_patches(patches:List[torch.Tensor]):
    new_patches=[]
    for patch in patches:
        if patch.dim()==2:
            patch = patch.unsqueeze(0).unsqueeze(0)
        patch = F.interpolate(patch,size=(256,256),mode="bilinear")
        new_patches.append(patch)

    return new_patches



# ---- 计算需要 padding 到多少 ----
def compute_padded_size(size,patch_size,stride):
    """
    split_into_patches的辅助函数
    """
    if size <= patch_size:
        return patch_size
    else:
        n = int(np.ceil((size - patch_size) / stride)) + 1
        return (n - 1) * stride + patch_size



##1.拆分滑窗v3,读取tensor,返回tensor视图
def split_into_patches_tenosr(
    image: torch.Tensor,
    patch_size: int,
    overlap: int = 0,
) -> Tuple[List[torch.Tensor], List[Tuple[int, int]]]:
    """
    更新成读取tensor的版本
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

##260428 新增基于coords切割子图
def extract_patches_by_coords(
        image: Union[torch.Tensor,np.ndarray],
        patch_size: int,
        coords: List[Tuple[int, int]]
)->List[torch.Tensor]:
    """
    根据给定的坐标列表从图像中提取patches
    
    Args:
        image: 输入图像 tensor (H, W) 或 (H, W, C)
        coords: patch左上角坐标列表 [(y1, x1), (y2, x2), ...]
        patch_size: patch边长
    
    Returns:
        patches: 提取的patch列表
    """
    patches = []
    for y, x in coords:
        patch = image[y:y + patch_size, x:x + patch_size]
        patches.append(patch)
    return patches


##260419 更新为传入tensor视图
##260420 加入缓存机制
def align_patches_affine_tensor_ct(
    patches1: List[torch.Tensor],
    patches2: List[torch.Tensor],
    device: torch.device,
    is_debug: bool = False,
    edge_width: int = 5,
    ref_cache: Optional[List[TemplateCache]]=None
) -> Tuple[List[torch.Tensor], float, List[float]]:
    """
    从align_patches更改而来的适配带输入全局矩阵的函数
    对齐的批处理流程，调用抖动窗口TRS_utils在得到的全局解global_affine_matrix上面做优化
    这里沿用上面hierarchical_align对齐的逻辑，第一个位置放待对齐的图像tar，第二个放参考图像ref
    
    Args:
        patches1: patch列表1
        patches2: patch列表2
        device: 运行设备
        is_debug: 是否保存中间结果
        edge_width: 边缘宽度，用来指示平移抖动时需要枚举的平移量[-ew,ew]
        ref_cache: ref图上的多张模板缓存列表
        ct_list: 批量对齐时T_align_tensor接口测试结果

    Returns:
        aligned_patches: 对齐后的 patch 列表
        cnt_ratio:统计二次对齐后有提升的子图比例,若is_debug=True则返回cnt_ratio,否则返回占位符-1
        new_ct_list: 批量对齐时T_align_tensor接口测试结果
    """
    #初始化
    aligned_patches=[]
    cnt=0
    cnt_ratio=-1


    # ##260420 做resize
    # resized_patches1 = F.interpolate(
    #     patches1.float(), 
    #     size=256, 
    #     mode="nearest", 
    #     align_corners=False
    # )
    # resized_patches2=F.interpolate(
    #     patches2.float(), 
    #     size=256, 
    #     mode="nearest", 
    #     align_corners=False
    # )
    # ##这玩意儿是list来着，另外写函数吧
    # resized_patches1=resize_patches(patches1)
    # resized_patches2=resize_patches(patches2)

    ##260424 关掉resize
    
    ##260420 预生成
    if ref_cache is None:
        ##2604201218 写到这里
        # print("没有传入模板缓存，开始预生成模板缓存")
        ref_cache=[]
        for ref_patch in patches2:
            cache=preprocess_template_tensor(ref_patch,device,edge_width)
            ref_cache.append(cache)
        # ##260420 resize
        # for ref_patch in resized_patches2:
        #     cache=preprocess_template_tensor(ref_patch,device,edge_width)
        #     ref_cache.append(cache)


    ##260421 测试接口
    patches_ct_list=[]
    #遍历
    for i in tqdm(range(len(patches1)),total=len(patches1),desc="步骤2: 批量对齐子图中"):
        
        tar_patch=patches1[i]
        ref_patch=patches2[i]
        # ##260420 做resize
        # tar_patch=resized_patches1[i]
        # ref_patch=resized_patches2[i]

        # align_matrix=T_align_tenosr(tar_patch,ref_patch,device)
        # aligned_patch=cv2.warpAffine(patches1[i],align_matrix,(patches1[i].shape[1],patches1[i].shape[0]))
        ##要改成torch
        # h,w=patches1[i].shape
        # tar_expand=tar_patch.unsqueeze(0)
        # grid = F.affine_grid(align_matrix, size=(img.shape[0], img.shape[1], out_h, out_w), align_corners=False)
        # out = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        ##260421 测试单独测算T_align_tensor接口
        if device==torch.device("cuda"):
            torch.cuda.synchronize()
        p1=time.perf_counter()        

        ##260419 干脆别用仿射了，直接用平移torch.roll
        #250420 新增缓存
        # tx,ty=T_align_tenosr(tar_patch,ref_patch,device,is_debug,edge_width,ref_cache[i])
        ##250423 测试FFT
        tx,ty,best_score=T_align_tenosr_FFT(tar_patch,ref_patch,device,is_debug,edge_width,ref_cache[i])
        # ##260420 这里算出来的txty是在resize坐标系下的，这里要还原回原坐标系
        # tx,ty=tx*2,ty*2
        ##260420 新增层次搜索
        # tx,ty=T_align_tensor_v2(tar_patch,ref_patch,device,is_debug,edge_width,ref_cache[i])

        ##260421 单独测算T_align_tensor接口
        if device==torch.device("cuda"):
            torch.cuda.synchronize()
        p2=time.perf_counter()

        patches_ct_list.append(p2-p1)

        # aligned_patch=torch.roll(patches1[i],(ty,tx),dims=(0,1))
        ##260421 这个地方直接用roll得到的图片若是越界不能正确填灰，图片有效区域可能会变小，这里换个方式做映射


        ##260422 查询得知这个grid方法要的平移量要是比例且范围落在(-1,1)之间，上面用错了
        h,w=patches1[i].shape[-2:]
        tx_float=-2*float(tx)/w
        ty_float=-2*float(ty)/h

        ##260424 按照老师的说法我的函数只需要返回到matrix这一步就好了
        matrix=torch.tensor([
            [1.0,0.0,tx_float],
            [0.0,1.0,ty_float]
        ],device=patches1[i].device,dtype=patches1[i].dtype
        )

        grid=F.affine_grid(
            matrix.unsqueeze(0),
            size=(1,1,h,w),
            align_corners=False
            )   #(1,512,512,2),第四个维度是xy坐标
        
        aligned_patch=F.grid_sample(
            patches1[i].unsqueeze(0).unsqueeze(0).float(),
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        ).squeeze(0).squeeze(0)

        # # # input("检查")



        # # debug逻辑：监测CCORR_NORM得分
        # # 1.拿到patch1&&patch2的CCORR_NORM得分score1
        # # 2.拿到align_patch1&&patch2的CCORR_NORM得分score2
        # # 3.if score2<score1:抛出异常
        # if is_debug:
        #     score1=CCORR_NORM_tensor(patches1[i],patches2[i])
        #     score2=CCORR_NORM_tensor(aligned_patch,patches2[i])

        #     if score2<score1:
        #         # raise ValueError("二阶段对齐后CCORR_NORM得分反而变低了，请检查结果")
        #         # tqdm.write(f"二阶段对齐后CCORR_NORM得分反而降低，请检查结果")
        #         ##260417 使用stepwise逻辑后搜索不一定过原点，这里改成如果不对返回原patches
        #         aligned_patches.append(patches1[i])
        #     elif score2>score1:
        #         # print(f"二阶段对齐后CCORR_NORM得分上升{score2-score1}")
        #         # tqdm.write(f"二阶段对齐后CCORR_NORM得分上升{score2-score1}")
        #         ##260417 临时，统计批量运行时当前代码对于多少patch可以提升对齐效果
        #         cnt+=1
        #         aligned_patches.append(aligned_patch)
        #     else:
        #         aligned_patches.append(aligned_patch)

        # else:
        #     ##测试
        #     # valid_mask=patches1[i]>0
        #     # h,w=patches1[i].shape
        #     # valid_mask=torch.zeros_like(patches1[i],dtype=torch.bool)
        #     # valid_mask[edge_width:h-edge_width,edge_width:w-edge_width]=True
        #     # score1=CCORR_NORM_tensor(patches1[i],patches2[i],valid_mask)
        #     # score2=CCORR_NORM_tensor(aligned_patch,patches2[i],valid_mask)
        #     score1=CCORR_NORM_tensor(patches1[i],patches2[i])
        #     score2=CCORR_NORM_tensor(aligned_patch,patches2[i])
        #     if score2<score1:
        #         aligned_patches.append(patches1[i])
        #     else:
        #         aligned_patches.append(aligned_patch)


        # score1=CCORR_NORM_tensor(patches1[i],patches2[i])
        # score2=CCORR_NORM_tensor(aligned_patch,patches2[i])
        #260424 直接返回aligned_patch
        aligned_patches.append(aligned_patch)
        # #测试发现在templ_crop小图上的对齐得分最高不一定在templ上对齐得分高
        ##CCORR得分！=实际对齐效果
        ##已修复，改成了用均值化后的图像

        # ##260424 存一份orb
        # aligned_patches.append(patches1[i])

    cnt_ratio=cnt/len(patches1) if is_debug else -1

    ##260421 测试T_align_tensor接口
    # tqdm.write(f"T_align_tensor接口测试结果(不含前三次):{np.mean(patches_ct_list[3:])*1000}ms")
    return aligned_patches,cnt_ratio,patches_ct_list


def align_patches_txty(
    patches1: List[torch.Tensor],
    patches2: List[torch.Tensor],
    device: torch.device,
    is_debug: bool = False,
    edge_width: int = 5,
    ref_cache: Optional[List[TemplateCache]]=None
) -> List[Tuple[int,int]]:
    """
    在ORB对齐结果上+-5寻找最优平移量
    从align_patches_affine_tensor_ct修改而来的，只返回平移量txty的函数
    第一个位置放待对齐的图像tar，第二个放参考图像ref
    
    Args:
        patches1: patch列表1
        patches2: patch列表2
        device: 运行设备
        is_debug: 是否保存中间结果
        edge_width: 边缘宽度，用来指示平移抖动时需要枚举的平移量[-ew,ew]
        ref_cache: ref图上的多张模板缓存列表
        ct_list: 批量对齐时T_align_tensor接口测试结果

    Returns:
        List[Tuple[int,int]]: 储存最优平移量的列表
    """
    ##260424 存储txty
    txty_list=[]

    ##260420 预生成
    if ref_cache is None:
        # print("没有传入模板缓存，开始预生成模板缓存")
        ref_cache=[]
        for ref_patch in patches2:
            cache=preprocess_template_tensor(ref_patch,device,edge_width)
            ref_cache.append(cache)

    #遍历
    for i in tqdm(range(len(patches1)),total=len(patches1),desc="步骤2: 批量对齐子图中"):
        
        tar_patch=patches1[i]
        ref_patch=patches2[i]

        ##250423 测试FFT
        tx,ty=T_align_tenosr_FFT_txty(tar_patch,ref_patch,device,is_debug,edge_width,ref_cache[i])
        txty_list.append((tx,ty))


    # #260424 临时 暂存npy用来测试原图
    # base_dir=r"C:\Users\15387\projects\orb\toV2\tst_npy"
    # base_name="txty_list_0.npy"
    # base_cnt=0
    # while os.path.exists(os.path.join(base_dir,base_name)):
    #     base_cnt+=1
    #     base_name=f"txty_list_{base_cnt}.npy"
    # savepath=os.path.join(base_dir,base_name)
    # np.save(savepath,txty_list)

    return txty_list
    

##260428 写外层封装
def align_patches_mask(
    patches1: List[torch.Tensor],
    patches2: List[torch.Tensor],
    mask_patches:List[torch.Tensor],
    device: torch.device,
    is_debug: bool = False,
    edge_width: int = 5,
    ref_cache: Optional[List[TemplateCache]]=None
) -> List[Tuple[int,int]]:
    """
    对于单张图像的25张子图做批量对齐的程序，这里适配mask模式且基于debug打开了相关存储
    """
    ###260428 测试数据缓存
    aligned_patches=[]
    record_list=[]
    # txty_list=[]
    # best_idx_list=[]
    # score_map_list=[]
    # cost_time_list=[]

    ##260428 tips 这里还没写生成缓存逻辑

    #遍历子图
    for i in range(len(patches1)):
        tar_patch=patches1[i]
        ref_patch=patches2[i]
        mask_patch=mask_patches[i]
        cache = ref_cache[i] if ref_cache is not None else None
        res_dict=T_align_tenosr_mask_replace0(tar_patch,ref_patch,mask_patch,device,is_debug,edge_width,cache)
        tx=res_dict['tx']
        ty=res_dict['ty']
        best_idx=res_dict['best_idx']
        score_map=res_dict['score_map']
        cost_time=res_dict['cost_time']

        ##260428 我该怎么用这些已知信息呢？
        score_map_flatten=score_map.flatten()
        best_score=score_map_flatten[best_idx]
        sorted_vals = np.sort(score_map_flatten)[::-1]
        peak_gap=sorted_vals[0]-sorted_vals[1]
        record={
            'patch_id':i,
            'best_score':best_score,
            'best_idx':best_idx,
            'tx':tx,
            'ty':ty,
            'score_map':score_map,
            'cost_time':cost_time,
            'peak_gap':peak_gap
        }
        record_list.append(record)
        

        ##260422 查询得知这个grid方法要的平移量要是比例且范围落在(-1,1)之间，上面用错了
        h,w=patches1[i].shape[-2:]
        tx_float=-2*float(tx)/w
        ty_float=-2*float(ty)/h

        ##260424 按照老师的说法我的函数只需要返回到matrix这一步就好了，后续内容为测试效果用，具体给出什么函数看届时需求
        matrix=torch.tensor([
            [1.0,0.0,tx_float],
            [0.0,1.0,ty_float]
        ],device=patches1[i].device,dtype=patches1[i].dtype
        )

        grid=F.affine_grid(
            matrix.unsqueeze(0),
            size=(1,1,h,w),
            align_corners=False
            )   #(1,512,512,2),第四个维度是xy坐标
        
        aligned_patch=F.grid_sample(
            patches1[i].unsqueeze(0).unsqueeze(0).float(),
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        ).squeeze(0).squeeze(0)

        aligned_patches.append(aligned_patch)

    return aligned_patches,record_list


##260429 配合mask方案的比例过滤
def valid_ratio(patch:torch.Tensor)->float:
    """
    计算前景面积占比
    Args:
        patch: patch张量

    Returns:
        float: 占比
    """
    non_zero_count = torch.count_nonzero(patch).item()
    total_pixels = patch.numel()

    return non_zero_count / total_pixels

##260429 配合带mask的方案
def align_patches_affine_tensor_ct_totalMask(
    patches1: List[torch.Tensor],
    patches2: List[torch.Tensor],
    device: torch.device,
    is_debug: bool = False,
    edge_width: int = 5,
    ref_cache: Optional[List[TemplateCache]]=None
) -> Tuple[List[Tuple[int, int]], List[float], List[dict]]:
    """
    适配带mask的方案
    对齐的批处理流程，调用抖动窗口TRS_utils在得到的全局解global_affine_matrix上面做优化
    这里沿用上面hierarchical_align对齐的逻辑，第一个位置放待对齐的图像tar，第二个放参考图像ref
    
    Args:
        patches1: patch列表1
        patches2: patch列表2
        device: 运行设备
        is_debug: 是否保存中间结果
        edge_width: 边缘宽度，用来指示平移抖动时需要枚举的平移量[-ew,ew]
        ref_cache: ref图上的多张模板缓存列表
        ct_list: 批量对齐时T_align_tensor接口测试结果

    Returns:
        translation_list: 每个patch的整数平移量(tx, ty)
        patches_ct_list: 批量对齐时T_align_tensor接口测试结果
        record_list: 调试和统计信息
    """

    ##260420 预生成
    if ref_cache is None:
        ##2604201218 写到这里
        # print("没有传入模板缓存，开始预生成模板缓存")
        ref_cache=[]
        for ref_patch in patches2:
            cache=preprocess_template_tensor_v0(ref_patch,device,edge_width)
            ref_cache.append(cache)


    ##260421 测试接口
    patches_ct_list=[]

    translation_list=[]
    record_list=[]
    min_nonzero_pixels = 1000

    #遍历
    for i in tqdm(range(len(patches1)),total=len(patches1),desc="步骤2: 批量对齐子图中"):
        
        tar_patch=patches1[i]
        ref_patch=patches2[i]

        # ##补充:如果tar或ref上的有效区域小于一定比例则跳过
        # if valid_ratio(tar_patch)>0.001 and valid_ratio(ref_patch)>0.001:
        #     pass
        # else:
        #     continue
        ##改成固定值1k像素
        # # if tar_patch.numel()<1000 or ref_patch.numel()<1000:
        # if tar_patch.count_nonzero()<1000 or ref_patch.count_nonzero()<1000:
        #     translation_list.append((0, 0))
        #     record={
        #         'patch_id':i,
        #         'best_score':-1,
        #         'best_idx':-1,
        #         'tx':0,
        #         'ty':0,
        #         'score_map':np.array([]),
        #         'cost_time':{},
        #         'peak_gap':-1
        #     }
        #     record_list.append(record)
        #     continue
                # ##补充:如果tar或ref上的有效区域小于一定比例则跳过
        if edge_width > 0:
            ref_center_patch = ref_patch[..., edge_width:-edge_width, edge_width:-edge_width]
        else:
            ref_center_patch = ref_patch
        if (
            tar_patch.count_nonzero() < min_nonzero_pixels
            or ref_patch.count_nonzero() < min_nonzero_pixels
            or ref_center_patch.count_nonzero() < min_nonzero_pixels
        ):
            translation_list.append((0, 0))
            record={
                'patch_id':i,
                'best_score':-1,
                'best_idx':-1,
                'tx':0,
                'ty':0,
                'score_map':np.array([]),
                'cost_time':{},
                'peak_gap':-1
            }
            record_list.append(record)
            continue

        # ##260429 检查
        # if i==5:
        #     input("检查")

        ##260421 测试单独测算T_align_tensor接口
        if device==torch.device("cuda"):
            torch.cuda.synchronize()
        p1=time.perf_counter()        

        ##260429 改成带丰富返回的debug版
        res_dict=T_align_tenosr_FFT_totalMask(
            tar_patch,ref_patch,device,is_debug,edge_width,ref_cache[i]
        )

        ##260421 单独测算T_align_tensor接口
        if device==torch.device("cuda"):
            torch.cuda.synchronize()
        p2=time.perf_counter()
        patches_ct_list.append(p2-p1)

        tx=res_dict['tx']
        ty=res_dict['ty']
        tx=int(round(tx))
        ty=int(round(ty))
        best_idx=res_dict['best_idx']
        score_map=res_dict['score_map']
        cost_time=res_dict['cost_time']
        ##260428 我该怎么用这些已知信息呢？
        score_map_flatten=score_map.flatten()
        best_score=score_map_flatten[best_idx]
        sorted_vals = np.sort(score_map_flatten)[::-1]
        # peak_gap=sorted_vals[0]-sorted_vals[1]
        ##260430 把peak_gap从和次高值的差改成和不做二次对齐的差
        ##tips:对于现在这个ew=5的情况,(0,0)落在60处
        # peak_gap=sorted_vals[0]-score_map_flatten[60]
        ##还是改通用一点吧
        length=len(score_map_flatten)
        peak_gap=sorted_vals[0]-score_map_flatten[length//2]

        # ##260429 临时 强制存一份orb的结果
        # tx=0
        # ty=0
        # best_idx=-1
        # best_score=-1
        # score_map=np.array([])
        # cost_time={}
        # peak_gap=-1

        record={
            'patch_id':i,
            'best_score':best_score,
            'best_idx':best_idx,
            'tx':tx,
            'ty':ty,
            'score_map':score_map,
            'cost_time':cost_time,
            'peak_gap':peak_gap
        }
        record_list.append(record)




        # ##260422 查询得知这个grid方法要的平移量要是比例且范围落在(-1,1)之间，上面用错了
        # h,w=patches1[i].shape[-2:]
        # tx_float=-2*float(tx)/w
        # ty_float=-2*float(ty)/h

        # ##260424 按照老师的说法我的函数只需要返回到matrix这一步就好了
        # matrix=torch.tensor([
        #     [1.0,0.0,tx_float],
        #     [0.0,1.0,ty_float]
        # ],device=patches1[i].device,dtype=patches1[i].dtype
        # )

        translation_list.append((tx, ty))

    return translation_list,patches_ct_list,record_list

