import torch
import numpy as np
import cv2
import torch.nn.functional as F 
from typing import Tuple,Optional,Dict
import time
from tqdm import tqdm


#一.预处理得到堆叠窗口
##1.读取得到searh_patch和templ_patch
##2.得到templ_patch上(ew,ew,h-ew,w-ew)区域的templ_crop(1,1,h-2ew,w-2ew)
##3.对search_patch做pad+unfold得到并堆叠search_patches(n,1,h,w)
##4.裁剪search_patches得到search_patches_crop(n,1,h-2ew,w-2ew)
#二.计算相关系数
##5.计算templ_crop_norm(1)和search_patches_crop_norm(n)
##6.利用广播计算dot_templ_search(n)
##7.计算all_CCORR_NORM=dot_templ_search/(templ_crop_norm*search_patches_crop_norm) (n)
#三.得到最大相关系数的索引
##8.best_idx=np.argmax(all_CCORR_NORM)
#Q.我拿到了索引,该怎么获得最佳匹配的txty呢?
#A.我总共会枚举(2*ew+1)*(2*ew+1)种可能的txty,best_idx/(2*ew+1)得到ty，best_idx%(2*ew+1)得到tx
##9.拿到padded图上最佳txty,还原回到原始图上(-=ew)


##260420 缓存模板
##260420 为了适配双层搜索,这里再加一个对half的缓存
###templ_norm.sqrt!=templ_half_norm&&templ_crop.crop!=templ_half_crop
class TemplateCache:
    """
    用于缓存模板预处理结果的容器
    """
    def __init__(self,templ_crop:torch.Tensor,templ_norm:torch.Tensor,templ_half_crop:torch.Tensor=None,templ_half_norm:torch.Tensor=None):
        self.templ_crop=templ_crop
        self.templ_norm=templ_norm
        self.templ_half_crop=templ_half_crop
        self.templ_half_norm=templ_half_norm


##260420 缓存模板
def preprocess_template_tensor_v0(templ_patch:torch.Tensor,device:torch.device,ew:int=5)->TemplateCache:
    """
    预处理模板，得到模板裁剪后的模板和模板裁剪后的模板norm

    Args:
        templ_patch: 模板子图
        device: 运行设备
        ew: 填充图的边缘宽度

    Returns:
        templ_crop: 模板裁剪后的模板
        templ_norm: 模板裁剪后的模板norm
    """
    H,W=templ_patch.shape[-2:]
    if templ_patch.dim()==2:
        templ=templ_patch.unsqueeze(0).unsqueeze(0)
    else:
        templ=templ_patch
    templ_crop = templ[:, :, ew:H-ew, ew:W-ew]
    templ_norm=torch.norm(templ_crop)
    templ_half=F.avg_pool2d(templ,2,2)
    templ_half_crop = templ_half[:, :, ew//2:H-ew//2, ew//2:W-ew//2]
    templ_half_norm=torch.norm(templ_half_crop)

    return TemplateCache(templ_crop,templ_norm,templ_half_crop,templ_half_norm)

##260424 缓存模板，换成CCOEFF需要的templ
def preprocess_template_tensor(templ_patch:torch.Tensor,device:torch.device,ew:int=5)->TemplateCache:
    """
    预处理模板，得到模板裁剪后的模板和模板裁剪后的模板norm，此处为均值化之后的缓存

    Args:
        templ_patch: 模板子图
        device: 运行设备
        ew: 填充图的边缘宽度

    Returns:
        templ_crop: 模板裁剪后的模板
        templ_norm: 模板裁剪后的模板norm
    """
    H,W=templ_patch.shape[-2:]
    if templ_patch.dim()==2:
        templ=templ_patch.unsqueeze(0).unsqueeze(0)
    else:
        templ=templ_patch
    templ_center=templ-templ.mean(dim=(2,3),keepdim=True)
    templ_crop = templ_center[:, :, ew:H-ew, ew:W-ew]
    templ_norm=torch.norm(templ_crop)
    # templ_mean=templ.mean(dim=(2,3),keepdim=True)
    # templ.sub_(templ_mean)
    # templ_crop = templ[:, :, ew:H-ew, ew:W-ew]
    # templ_norm=torch.norm(templ_crop)

    return TemplateCache(templ_crop,templ_norm)


##260420 加入缓存机制
def T_align_tenosr(
    search_patch: torch.Tensor,
    templ_patch: torch.Tensor,
    device: torch.device,
    is_debug: bool = False,
    ew: int = 5,
    templ_cache: Optional[TemplateCache]=None
) -> Tuple[int,int]:
    # search = torch.from_numpy(search_patch.astype(np.float32))[None,None].to(device)
    # templ  = torch.from_numpy(templ_patch.astype(np.float32))[None,None].to(device)


    ##260420 加入缓存机制
    if templ_cache is not None:
        templ_crop=templ_cache.templ_crop
        templ_norm=templ_cache.templ_norm
    else:
        print(f"没有找到预先缓存的templ，请检查")
        if templ_patch.dim()==2:
            templ=templ_patch.unsqueeze(0).unsqueeze(0)
        else:
            templ=templ_patch
        H,W=templ.shape[-2:]
        templ_crop=templ[:,:,ew:H-ew,ew:W-ew]
        templ_norm=torch.norm(templ_crop)

    ##260419 现在NONE没了，这里手动unsqueeze一下吧
    if search_patch.dim()==2:
        search=search_patch.unsqueeze(0).unsqueeze(0)
    else:
        search=search_patch
    # templ=templ_patch.unsqueeze(0).unsqueeze(0)


    ##260419 不做下采样
    # H, W = templ_patch.shape
    # ew=ew_ori
    # ##260419 尝试下采样
    # search = F.avg_pool2d(search, 2, 2)
    # templ  = F.avg_pool2d(templ, 2, 2)
    # H, W = templ.shape[-2:]
    # ew=ew_ori//2


    # #1.模板裁边 
    # templ_crop = templ[:, :, ew:H-ew, ew:W-ew]
    # Hc = H - 2*ew
    # Wc = W - 2*ew

    ##260419 尝试使用更小的中心区域
    # center_crop=500
    # center_crop=460
    # center_crop=320
    # center_crop=256
    # start=(H-center_crop)//2
    # end=start+center_crop
    # templ=templ[:,:,start:end,start:end]
    # search=search[:,:,start:end,start:end]
    # templ_crop=templ[:,:,ew:center_crop-ew,ew:center_crop-ew]

    ##260419 这段还原unfold的逻辑是多余的
    # #2.搜索对象填充+裁边
    # search_pad = F.pad(search, (ew,ew,ew,ew), mode="constant", value=0)
    # # search_pad 也裁掉外围 ew
    # # 保证每个位置对应原 unfold 后再 crop 的区域
    # search_valid = search_pad[:, :, ew:ew+Hc+2*ew, ew:ew+Wc+2*ew]
    


    ##260419 添加步长\空洞卷积参数
    s=1
    # d=2
    # dot
    # dot = F.conv2d(search_valid, templ_crop)
    ##260419 更新到步长为2
    # dot=F.conv2d(search_valid, templ_crop,stride=s)
    if is_debug and device.type=="cuda":
        torch.cuda.synchronize()
        t1=time.perf_counter()
        dot=F.conv2d(search, templ_crop,stride=s)
        torch.cuda.synchronize()
        t2=time.perf_counter()
        # dot = F.conv2d(search_valid, templ_crop,stride=s,dilation=d)

        # norm
        # templ_norm = torch.norm(templ_crop)
        ##260420 更新为使用缓存的norm
        
        # torch.cuda.synchronize()
        t3=time.perf_counter()

        # ones = torch.ones_like(templ_crop)
        # # energy = F.conv2d(search_valid**2, ones)
        # ##260419 更新到步长为2
        # # energy = F.conv2d(search_valid**2, ones,stride=s)

        torch.cuda.synchronize()
        t4=time.perf_counter()
        # energy = F.conv2d(search**2, ones,stride=s)
        # energy = F.conv2d(search_valid**2, ones,stride=s,dilation=d)
        ##260420 把energy从用卷积算多次累加改成用前缀和算一次累加
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0)
        kH, kW = templ_crop.shape[-2:]
        energy = (
            integ[kH:, kW:]
            - integ[:-kH, kW:]
            - integ[kH:, :-kW]
            + integ[:-kH, :-kW]
        )
        energy = energy.unsqueeze(0).unsqueeze(0)
        torch.cuda.synchronize()
        t5=time.perf_counter()

        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm * search_norm + 1e-6)
        torch.cuda.synchronize()
        t6=time.perf_counter()
        tqdm.write(f"dot耗时: {(t2-t1)*1000:.2f} ms")
        tqdm.write(f"norm耗时: {(t3-t2)*1000:.2f} ms")
        tqdm.write(f"energy耗时: {(t5-t4)*1000:.2f} ms")
        tqdm.write(f"score耗时: {(t6-t5)*1000:.2f} ms")

    else:
        dot=F.conv2d(search, templ_crop,stride=s)
        # templ_norm=templ_crop.norm()
        ##260420 使用缓存
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0) ##给左上边界填0
        kH, kW = templ_crop.shape[-2:]
        energy = (integ[kH:, kW:]-integ[:-kH,kW:]-integ[kH:,:-kW]+integ[:-kH,:-kW])
        energy = energy.unsqueeze(0).unsqueeze(0)
        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm *search_norm+ 1e-6)



    score2d = score[0,0]

    best = torch.argmax(score2d)

    # tx = best % (2*ew+1) - ew
    # ty = best // (2*ew+1) - ew
    # ##260419 更新到步长为2
    ##这里的输出数量减少了，相对关系也得改
    size = score2d.shape[1]
    tx = (best % size)*s-ew
    ty = (best // size)*s-ew

    # #260419 下采样了，这里还得把txty*2
    # tx,ty=tx*2,ty*2

    # # search -> templ
    # M = torch.tensor([
    #     [1,0,-tx.item()],
    #     [0,1,-ty.item()]
    # ], dtype=torch.float32)

    # return M

    ##260419 返回平移量
    return -tx.item(),-ty.item()


def fft_xcorr2d_valid(search, templ,is_debug:bool=False):
    # search: [1,1,H,W]
    # templ : [1,1,kH,kW]

    H, W   = search.shape[-2:]
    kH, kW = templ.shape[-2:]

    # full size
    FH = H + kH - 1
    FW = W + kW - 1
    
    if is_debug:
        if search.device.type=="cuda":
            torch.cuda.synchronize()
        t1=time.perf_counter()
        # zero pad 到 full size
        S = torch.fft.rfft2(search, s=(FH, FW))
        if search.device.type=="cuda":
            torch.cuda.synchronize()
        t2=time.perf_counter()
        T = torch.fft.rfft2(templ,  s=(FH, FW))
        if search.device.type=="cuda":
            torch.cuda.synchronize()
        t3=time.perf_counter()

        # correlation = conj(template)
        Y = S * torch.conj(T)
        if search.device.type=="cuda":
            torch.cuda.synchronize()
        t4=time.perf_counter()

        full = torch.fft.irfft2(Y, s=(FH, FW))

        if search.device.type=="cuda":
            torch.cuda.synchronize()
        t5=time.perf_counter()
        tqdm.write(f"对search做fft耗时: {(t2-t1)*1000:.2f} ms")
        tqdm.write(f"对templ做fft耗时: {(t3-t2)*1000:.2f} ms")
        tqdm.write(f"频域S,T乘法耗时: {(t4-t3)*1000:.2f} ms")
        tqdm.write(f"频域乘法结果逆变换耗时: {(t5-t4)*1000:.2f} ms")
    else:
        S=torch.fft.rfft2(search,s=(FH, FW))
        T=torch.fft.rfft2(templ,s=(FH, FW))
        Y=S * torch.conj(T)
        full=torch.fft.irfft2(Y,s=(FH, FW))

    # valid区域裁切
    # dot = full[:, :, kH-1:H, kW-1:W]
    ###269423 查了半天发现是索引切错了，这里要切左上角
    dot=full[:,:,0:H-kH+1,0:W-kW+1]

    return dot

##260423 尝试把dot处的卷积替换成FFT
def T_align_tenosr_FFT_v0(
    search_patch: torch.Tensor,
    templ_patch: torch.Tensor,
    device: torch.device,
    is_debug: bool = False,
    ew: int = 5,
    templ_cache: Optional[TemplateCache]=None
) -> Tuple[int,int]:
    # search = torch.from_numpy(search_patch.astype(np.float32))[None,None].to(device)
    # templ  = torch.from_numpy(templ_patch.astype(np.float32))[None,None].to(device)


    ##260420 加入缓存机制
    if templ_cache is not None:
        templ_crop=templ_cache.templ_crop
        templ_norm=templ_cache.templ_norm
    else:
        print(f"没有找到预先缓存的templ，请检查")
        if templ_patch.dim()==2:
            templ=templ_patch.unsqueeze(0).unsqueeze(0)
        else:
            templ=templ_patch
        H,W=templ.shape[-2:]
        templ_crop=templ[:,:,ew:H-ew,ew:W-ew]
        templ_norm=torch.norm(templ_crop)

    ##260419 现在NONE没了，这里手动unsqueeze一下吧
    if search_patch.dim()==2:
        search=search_patch.unsqueeze(0).unsqueeze(0)
    else:
        search=search_patch
    
    ##260419 添加步长\空洞卷积参数
    s=1
    # d=2
    ##260419 更新到步长为2
    # dot=F.conv2d(search_valid, templ_crop,stride=s)
    if is_debug and device.type=="cuda":
        torch.cuda.synchronize()
        t1=time.perf_counter()
        # dot=F.conv2d(search, templ_crop,stride=s)
        #260423 改成傅里叶
        # dot=fft_xcorr2d_valid(search, templ_crop,is_debug)
        ##260423 这里不能用is_debug，不然FFT内部的输出计时和同步计时耽搁dot的计时;后续要测自己写True
        dot=fft_xcorr2d_valid(search, templ_crop)
        # ##260423 意识到傅里叶不需要用crop
        # if templ_patch.dim()==2:
        #     templ=templ_patch.unsqueeze(0).unsqueeze(0)
        # else:
        #     templ=templ_patch
        # dot=fft_xcorr2d_valid(search, templ)
        ##发现还是要crop的
        # ##240423 发现傅里叶的数值不对，这里生成一下卷积的数值做比对
        # dot_conv=F.conv2d(search, templ_crop,stride=s)


        torch.cuda.synchronize()
        t2=time.perf_counter()
        # dot = F.conv2d(search_valid, templ_crop,stride=s,dilation=d)

        # norm
        # templ_norm = torch.norm(templ_crop)
        ##260420 更新为使用缓存的norm
        
        # torch.cuda.synchronize()
        t3=time.perf_counter()

        # ones = torch.ones_like(templ_crop)
        # # energy = F.conv2d(search_valid**2, ones)
        # ##260419 更新到步长为2
        # # energy = F.conv2d(search_valid**2, ones,stride=s)

        torch.cuda.synchronize()
        t4=time.perf_counter()
        # ##260421 发现缩小图像后energy的计算速度又和dot一个量级了，试试改回卷积会不会有变化
        # ones = torch.ones_like(templ_crop)
        # energy = F.conv2d(search**2, ones,stride=s)

        ##260420 把energy从用卷积算多次累加改成用前缀和算一次累加
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0)
        kH, kW = templ_crop.shape[-2:]
        energy = (
            integ[kH:, kW:]
            - integ[:-kH, kW:]
            - integ[kH:, :-kW]
            + integ[:-kH, :-kW]
        )
        energy = energy.unsqueeze(0).unsqueeze(0)
        
        torch.cuda.synchronize()
        t5=time.perf_counter()

        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm * search_norm + 1e-6)
        torch.cuda.synchronize()
        t6=time.perf_counter()
        tqdm.write(f"dot耗时: {(t2-t1)*1000:.2f} ms")
        tqdm.write(f"norm耗时: {(t3-t2)*1000:.2f} ms")
        tqdm.write(f"energy耗时: {(t5-t4)*1000:.2f} ms")
        tqdm.write(f"score耗时: {(t6-t5)*1000:.2f} ms")

    else:
        # dot=F.conv2d(search, templ_crop,stride=s)
        ##260423 尝试把dot处的卷积替换成FFT
        dot=fft_xcorr2d_valid(search, templ_crop)
        # templ_norm=templ_crop.norm()
        ##260420 使用缓存
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0) ##给左上边界填0
        kH, kW = templ_crop.shape[-2:]
        energy = (integ[kH:, kW:]-integ[:-kH,kW:]-integ[kH:,:-kW]+integ[:-kH,:-kW])
        energy = energy.unsqueeze(0).unsqueeze(0)
        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm *search_norm+ 1e-6)



    score2d = score[0,0]

    best = torch.argmax(score2d)
    ##260422 计算最优得分
    best_score=score2d.flatten()[best].item()

    # tx = best % (2*ew+1) - ew
    # ty = best // (2*ew+1) - ew
    # ##260419 更新到步长为2
    ##这里的输出数量减少了，相对关系也得改
    size = score2d.shape[1]
    tx = (best % size)*s-ew
    ty = (best // size)*s-ew
    #260419 返回平移量
    return -tx.item(),-ty.item(),best_score
    # ##260423 不用debug就把best_score关了吧
    # return -tx.item(),-ty.item()

##260424 对于大面积为0的情况适应不好，尝试换成CCOEFF_NORMED评分
##260423 尝试把dot处的卷积替换成FFT
def T_align_tenosr_FFT(
    search_patch: torch.Tensor,
    templ_patch: torch.Tensor,
    device: torch.device,
    is_debug: bool = False,
    ew: int = 5,
    templ_cache: Optional[TemplateCache]=None
) -> Tuple[int,int]:
    # search = torch.from_numpy(search_patch.astype(np.float32))[None,None].to(device)
    # templ  = torch.from_numpy(templ_patch.astype(np.float32))[None,None].to(device)

    
    ##260420 加入缓存机制
    if templ_cache is not None:
        templ_crop=templ_cache.templ_crop
        templ_norm=templ_cache.templ_norm
    else:
        print(f"没有找到预先缓存的templ，请检查")
        if templ_patch.dim()==2:
            templ=templ_patch.unsqueeze(0).unsqueeze(0)
        else:
            templ=templ_patch
        H,W=templ.shape[-2:]
        templ_crop=templ[:,:,ew:H-ew,ew:W-ew]
        templ_norm=torch.norm(templ_crop)

    ##260429 若templ_crop为空则跳过
    if templ_crop.numel()==0:
        return 0,0,0

    # ##260424 先不改外面的缓存机制，手动模拟CCOEFF看一眼效果
    # if templ_patch.dim()==2:
    #     templ=templ_patch.unsqueeze(0).unsqueeze(0)
    # else:
    #     templ=templ_patch
    # H,W=templ.shape[-2:]
    # templ_center=templ-templ.mean(dim=(2,3),keepdim=True)
    # templ=templ_center
    # templ_crop=templ[:,:,ew:H-ew,ew:W-ew]
    # templ_norm=templ_crop.norm()
    ##测试发现换成CCOEFF之后对于大面积0的情况适应好了很多，保留吧

    ##260419 现在NONE没了，这里手动unsqueeze一下吧
    if search_patch.dim()==2:
        search=search_patch.unsqueeze(0).unsqueeze(0)
    else:
        search=search_patch

    ##260424 对于search也改成search_center
    ##tips::这个地方的算法不是严格的CCOEFF，严格CCOEFF要的是滑窗上的均值，而我这里对search做了全局的均值来加速
    ###效果上更接近于把零值区域转成-mean
    # torch.cuda.synchronize()
    # p1=time.perf_counter()
    # search_center=search-search.mean(dim=(2,3),keepdim=True)
    # search=search_center
    # torch.cuda.synchronize()
    # p2=time.perf_counter()
    # search_mean=search.mean(dim=(2,3),keepdim=True)
    # search.sub_(search_mean)
    # torch.cuda.synchronize()
    # p3=time.perf_counter()

    # tqdm.write(f"第一种耗时{(p2-p1)*1000:.2f}ms")
    # tqdm.write(f"第二种耗时{(p3-p2)*1000:.2f}ms")

    # ##260424 用sub写法
    # search_mean=search.mean(dim=(2,3),keepdim=True)
    # search.sub_(search_mean)
    ##260424 只在返回矩阵时用sub吧，这套debug逻辑下后续还要用search呢
    search_center=search-search.mean(dim=(2,3),keepdim=True)
    search=search_center



    
    ##260419 添加步长\空洞卷积参数
    s=1
    # d=2
    ##260419 更新到步长为2
    # dot=F.conv2d(search_valid, templ_crop,stride=s)
    if is_debug and device.type=="cuda":
        torch.cuda.synchronize()
        t1=time.perf_counter()
        # dot=F.conv2d(search, templ_crop,stride=s)
        #260423 改成傅里叶
        # dot=fft_xcorr2d_valid(search, templ_crop,is_debug)
        ##260423 这里不能用is_debug，不然FFT内部的输出计时和同步计时耽搁dot的计时;后续要测自己写True
        dot=fft_xcorr2d_valid(search, templ_crop)
        # ##260423 意识到傅里叶不需要用crop
        # if templ_patch.dim()==2:
        #     templ=templ_patch.unsqueeze(0).unsqueeze(0)
        # else:
        #     templ=templ_patch
        # dot=fft_xcorr2d_valid(search, templ)
        ##发现还是要crop的
        # ##240423 发现傅里叶的数值不对，这里生成一下卷积的数值做比对
        # dot_conv=F.conv2d(search, templ_crop,stride=s)


        torch.cuda.synchronize()
        t2=time.perf_counter()
        # dot = F.conv2d(search_valid, templ_crop,stride=s,dilation=d)

        # norm
        # templ_norm = torch.norm(templ_crop)
        ##260420 更新为使用缓存的norm
        
        # torch.cuda.synchronize()
        t3=time.perf_counter()

        # ones = torch.ones_like(templ_crop)
        # # energy = F.conv2d(search_valid**2, ones)
        # ##260419 更新到步长为2
        # # energy = F.conv2d(search_valid**2, ones,stride=s)

        torch.cuda.synchronize()
        t4=time.perf_counter()
        # ##260421 发现缩小图像后energy的计算速度又和dot一个量级了，试试改回卷积会不会有变化
        # ones = torch.ones_like(templ_crop)
        # energy = F.conv2d(search**2, ones,stride=s)

        ##260420 把energy从用卷积算多次累加改成用前缀和算一次累加
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0)
        kH, kW = templ_crop.shape[-2:]
        energy = (
            integ[kH:, kW:]
            - integ[:-kH, kW:]
            - integ[kH:, :-kW]
            + integ[:-kH, :-kW]
        )
        energy = energy.unsqueeze(0).unsqueeze(0)
        
        torch.cuda.synchronize()
        t5=time.perf_counter()

        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm * search_norm + 1e-6)
        torch.cuda.synchronize()
        t6=time.perf_counter()
        tqdm.write(f"dot耗时: {(t2-t1)*1000:.2f} ms")
        tqdm.write(f"norm耗时: {(t3-t2)*1000:.2f} ms")
        tqdm.write(f"energy耗时: {(t5-t4)*1000:.2f} ms")
        tqdm.write(f"score耗时: {(t6-t5)*1000:.2f} ms")

    else:
        # dot=F.conv2d(search, templ_crop,stride=s)
        ##260423 尝试把dot处的卷积替换成FFT
        dot=fft_xcorr2d_valid(search, templ_crop)
        # templ_norm=templ_crop.norm()
        ##260420 使用缓存
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0) ##给左上边界填0
        kH, kW = templ_crop.shape[-2:]
        energy = (integ[kH:, kW:]-integ[:-kH,kW:]-integ[kH:,:-kW]+integ[:-kH,:-kW])
        energy = energy.unsqueeze(0).unsqueeze(0)
        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm *search_norm+ 1e-6)



    score2d = score[0,0]

    best = torch.argmax(score2d)
    ##260422 计算最优得分
    best_score=score2d.flatten()[best].item()

    # tx = best % (2*ew+1) - ew
    # ty = best // (2*ew+1) - ew
    # ##260419 更新到步长为2
    ##这里的输出数量减少了，相对关系也得改
    size = score2d.shape[1]
    tx = (best % size)*s-ew
    ty = (best // size)*s-ew
    #260419 返回平移量
    return -tx.item(),-ty.item(),best_score
    # ##260423 不用debug就把best_score关了吧
    # return -tx.item(),-ty.item()


##260424 对于大面积为0的情况适应不好，尝试换成CCOEFF_NORMED评分
##260423 尝试把dot处的卷积替换成FFT
def T_align_tenosr_FFT_txty(
    search_patch: torch.Tensor,
    templ_patch: torch.Tensor,
    device: torch.device,
    is_debug: bool = False,
    ew: int = 5,
    templ_cache: Optional[TemplateCache]=None
) -> Tuple[int,int]:
    ##260420 加入缓存机制
    if templ_cache is not None:
        templ_crop=templ_cache.templ_crop
        templ_norm=templ_cache.templ_norm
    else:
        print(f"没有找到预先缓存的templ，请检查")
        if templ_patch.dim()==2:
            templ=templ_patch.unsqueeze(0).unsqueeze(0)
        else:
            templ=templ_patch
        H,W=templ.shape[-2:]
        templ_crop=templ[:,:,ew:H-ew,ew:W-ew]
        templ_norm=torch.norm(templ_crop)

    if search_patch.dim()==2:
        search=search_patch.unsqueeze(0).unsqueeze(0)
    else:
        search=search_patch
    search_center=search-search.mean(dim=(2,3),keepdim=True)
    search=search_center

    if is_debug and device.type=="cuda":
        torch.cuda.synchronize()
        t1=time.perf_counter()
        dot=fft_xcorr2d_valid(search, templ_crop)


        torch.cuda.synchronize()
        t2=time.perf_counter()
        
        # torch.cuda.synchronize()
        t3=time.perf_counter()
        torch.cuda.synchronize()
        t4=time.perf_counter()
        ##260420 把energy从用卷积算多次累加改成用前缀和算一次累加
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0)
        kH, kW = templ_crop.shape[-2:]
        energy = (
            integ[kH:, kW:]
            - integ[:-kH, kW:]
            - integ[kH:, :-kW]
            + integ[:-kH, :-kW]
        )
        energy = energy.unsqueeze(0).unsqueeze(0)
        
        torch.cuda.synchronize()
        t5=time.perf_counter()

        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm * search_norm + 1e-6)
        torch.cuda.synchronize()
        t6=time.perf_counter()
        tqdm.write(f"dot耗时: {(t2-t1)*1000:.2f} ms")
        tqdm.write(f"norm耗时: {(t3-t2)*1000:.2f} ms")
        tqdm.write(f"energy耗时: {(t5-t4)*1000:.2f} ms")
        tqdm.write(f"score耗时: {(t6-t5)*1000:.2f} ms")

    else:
        # dot=F.conv2d(search, templ_crop,stride=s)
        ##260423 尝试把dot处的卷积替换成FFT
        dot=fft_xcorr2d_valid(search, templ_crop)
        # templ_norm=templ_crop.norm()
        ##260420 使用缓存
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0) ##给左上边界填0
        kH, kW = templ_crop.shape[-2:]
        energy = (integ[kH:, kW:]-integ[:-kH,kW:]-integ[kH:,:-kW]+integ[:-kH,:-kW])
        energy = energy.unsqueeze(0).unsqueeze(0)
        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm *search_norm+ 1e-6)



    score2d = score[0,0]

    best = torch.argmax(score2d)
    size = score2d.shape[1]
    tx = (best % size)-ew
    ty = (best // size)-ew
    return -tx.item(),-ty.item()



##260428 尝试加入遮罩，此处的实验为把mask背景区域设为0
##点积：用遮罩后的templ_masked在search_patch上进行滑动得到一个(1,1,11,11)矩阵，这里先用卷积实现
##templ_masked模长：这个是通用的(1)，用norm算就行
##search_masked模长：用mask在search**2上滑动得到(1,1,11,11)，也用卷积实现
##-》score
def T_align_tenosr_mask_replace0_v0(
    search_patch: torch.Tensor,
    templ_patch: torch.Tensor,
    templ_patch_mask:torch.Tensor,
    device: torch.device,
    is_debug: bool = False,
    ew: int = 5,
    templ_cache: Optional[TemplateCache]=None
# ) -> Tuple[int,int]:
)->Dict:
    """
    带mask支持的模板匹配，可以屏蔽templ上的无关区域
    此处的做法为将templ上的无关区域置为0
    对于templ和search会做均值化
    计算得分时有：
    ##点积dot：用遮罩后的templ_masked在search_patch上进行滑动得到一个(1,1,11,11)矩阵，这里先用卷积实现
    ##templ_masked模长templ_norm：这个是通用的(1)，用norm算就行
    ##search_masked模长search_norm：用mask在search**2上滑动得到(1,1,11,11)，也用卷积实现
    """
    # search = torch.from_numpy(search_patch.astype(np.float32))[None,None].to(device)
    # templ  = torch.from_numpy(templ_patch.astype(np.float32))[None,None].to(device)


    # ##260420 加入缓存机制
    # if templ_cache is not None:
    #     templ_crop=templ_cache.templ_crop
    #     templ_norm=templ_cache.templ_norm
    # else:
    #     print(f"没有找到预先缓存的templ，请检查")
    #     if templ_patch.dim()==2:
    #         templ=templ_patch.unsqueeze(0).unsqueeze(0)
    #     else:
    #         templ=templ_patch
    #     H,W=templ.shape[-2:]
    #     templ_crop=templ[:,:,ew:H-ew,ew:W-ew]
    #     templ_norm=torch.norm(templ_crop)

    ##260428 测试阶段，关掉缓存机制，手动生成需要的templ_crop_masked和templ_norm_masked
    if templ_patch.dim()==2:
        H,W=templ_patch.shape
        # templ_masked=templ_patch[templ_patch_mask]  ##期望(H,W)
        # templ_masked_expand=templ_masked.unsqueeze(0).unsqueeze(0)
        # templ_crop_masked=templ_masked_expand[:,:,ew:H-ew,ew:W-ew]

        ##260428 均值化
        # templ_masked=templ_patch[templ_patch_mask]
        # templ_masked_expand=templ_masked.unsqueeze(0).unsqueeze(0)
        # templ_center_masked=templ_masked_expand-templ_masked_expand.mean(dim=(2,3),keepdim=True)
        # templ_crop_masked = templ_center_masked[:, :, ew:H-ew, ew:W-ew]

        templ=templ_patch.unsqueeze(0).unsqueeze(0)

            
    else:
        # raise ValueError('与期望不符合，templ_patch.dim()!=2')
        templ=templ_patch

    # ##260428 遮盖+均值化
    # templ_masked=templ*templ_patch_mask.unsqueeze(0).unsqueeze(0)
    # templ_center_masked=templ_masked-templ_masked.mean(dim=(2,3),keepdim=True)
    # templ_crop_masked = templ_center_masked[:, :, ew:H-ew, ew:W-ew]

    ##260429 检查数值结果发现需要的应该是先均值化再遮盖
    templ_center=templ-templ.mean(dim=(2,3),keepdim=True)
    templ_center_masked=templ_center*templ_patch_mask.unsqueeze(0).unsqueeze(0)
    templ_crop_masked = templ_center_masked[:, :, ew:H-ew, ew:W-ew]
    


    ##260419 现在NONE没了，这里手动unsqueeze一下吧
    if search_patch.dim()==2:
        search=search_patch.unsqueeze(0).unsqueeze(0)
    else:
        search=search_patch
    # templ=templ_patch.unsqueeze(0).unsqueeze(0)

    ##260428 均值化 --->和上面的做法相对应，也是全局均值化，然后再做遮盖
    search_center=search-search.mean(dim=(2,3),keepdim=True)
    search=search_center

    ##260428 检查
    # input("检查search和templ形状和内容")


    ##260419 添加步长\空洞卷积参数
    s=1
    if is_debug and device.type=="cuda":
        torch.cuda.synchronize()
        t1=time.perf_counter()
        # dot=F.conv2d(search, templ_crop,stride=s)
        ##260428 
        dot=F.conv2d(search,templ_crop_masked,stride=s) ##->期望(1,1,11,11)
        torch.cuda.synchronize()
        t2=time.perf_counter()
        # dot = F.conv2d(search_valid, templ_crop,stride=s,dilation=d)

        # norm
        # templ_norm = torch.norm(templ_crop)
        ##260420 更新为使用缓存的norm
        ##260428 改用masked norm
        
        # torch.cuda.synchronize()
        t3=time.perf_counter()

        # ones = torch.ones_like(templ_crop)
        # # energy = F.conv2d(search_valid**2, ones)
        # ##260419 更新到步长为2
        # # energy = F.conv2d(search_valid**2, ones,stride=s)

        ##260428 计算templ_norm
        templ_norm_masked=torch.norm(templ_crop_masked)

        ##260429 这里算出来的templ_nrom有点奇怪，用energy计算试试效果是否一致
        templ_energy=(templ_crop_masked**2).sum()
        templ_norm_masked_2=torch.sqrt(templ_energy)

        torch.cuda.synchronize()
        t4=time.perf_counter()
        # energy = F.conv2d(search**2, ones,stride=s)
        # energy = F.conv2d(search_valid**2, ones,stride=s,dilation=d)
        # ##260420 把energy从用卷积算多次累加改成用前缀和算一次累加
        # sq = search.float().square()[0,0]   # H,W
        # # 积分图
        # integ = sq.cumsum(0).cumsum(1)
        # # padding一圈方便索引
        # integ = F.pad(integ, (1,0,1,0),mode="constant",value=0)
        # kH, kW = templ_crop.shape[-2:]
        # energy = (
        #     integ[kH:, kW:]
        #     - integ[:-kH, kW:]
        #     - integ[kH:, :-kW]
        #     + integ[:-kH, :-kW]
        # )
        # energy = energy.unsqueeze(0).unsqueeze(0)
        ##260428 改成卷积在search**2上用和templ_crop_masked等大的croped_mask卷积
        expanded_mask=templ_patch_mask.unsqueeze(0).unsqueeze(0)
        croped_mask=expanded_mask[:,:,ew:H-ew,ew:W-ew]
        energy=F.conv2d(search**2,croped_mask,stride=s) ##期望(1,1,11,11)
        # search_norm=torch.sqrt(energy + 1e-6)   ##(1,1,11,11)
        ##260429 对于几乎全0的模而言1e-6太大了
        search_norm=torch.sqrt(energy)

        torch.cuda.synchronize()
        t5=time.perf_counter()

        # score = dot / (templ_norm * search_norm + 1e-6)
        # score=dot/(templ_norm_masked*search_norm+1e-6)
        ##260429 同理
        score=dot/(templ_norm_masked*search_norm+1e-6)
        torch.cuda.synchronize()
        t6=time.perf_counter()
        # tqdm.write(f"dot耗时: {(t2-t1)*1000:.2f} ms")
        # tqdm.write(f"norm耗时: {(t3-t2)*1000:.2f} ms")
        # tqdm.write(f"energy耗时: {(t5-t4)*1000:.2f} ms")
        # tqdm.write(f"score耗时: {(t6-t5)*1000:.2f} ms")

    # else:
    #     dot=F.conv2d(search, templ_crop,stride=s)
    #     # templ_norm=templ_crop.norm()
    #     ##260420 使用缓存
    #     sq = search.float().square()[0,0]   # H,W
    #     # 积分图
    #     integ = sq.cumsum(0).cumsum(1)
    #     # padding一圈方便索引
    #     integ = F.pad(integ, (1,0,1,0),mode="constant",value=0) ##给左上边界填0
    #     kH, kW = templ_crop.shape[-2:]
    #     energy = (integ[kH:, kW:]-integ[:-kH,kW:]-integ[kH:,:-kW]+integ[:-kH,:-kW])
    #     energy = energy.unsqueeze(0).unsqueeze(0)
    #     search_norm=torch.sqrt(energy + 1e-6)
    #     score = dot / (templ_norm *search_norm+ 1e-6)



    score2d = score[0,0]

    best = torch.argmax(score2d)

    # tx = best % (2*ew+1) - ew
    # ty = best // (2*ew+1) - ew
    # ##260419 更新到步长为2
    ##这里的输出数量减少了，相对关系也得改
    size = score2d.shape[1]
    tx = (best % size)*s-ew
    ty = (best // size)*s-ew

    # #260419 下采样了，这里还得把txty*2
    # tx,ty=tx*2,ty*2

    # # search -> templ
    # M = torch.tensor([
    #     [1,0,-tx.item()],
    #     [0,1,-ty.item()]
    # ], dtype=torch.float32)

    # return M

    # ##260419 返回平移量
    # return -tx.item(),-ty.item()
    ##260428 返回调试用信息
    return {
        "tx":-tx.item(),
        "ty":-ty.item(),
        "best_idx":best.item(),
        "score_map":score2d.detach().cpu().numpy(),
        "cost_time":{
            "dot":f"{(t2-t1)*1000:.2f}ms",
            "templ_norm":f"{(t3-t2)*1000:.2f}ms",
            "search_norm":f"{(t4-t3)*1000:.2f}ms",
            "score":f"{(t6-t5)*1000:.2f}ms"
        }
    }

##260428 尝试加入遮罩，此处的实验为把mask背景区域设为0
##点积：用遮罩后的templ_masked在search_patch上进行滑动得到一个(1,1,11,11)矩阵，这里先用卷积实现
##templ_masked模长：这个是通用的(1)，用norm算就行
##search_masked模长：用mask在search**2上滑动得到(1,1,11,11)，也用卷积实现
##-》score
def T_align_tenosr_mask_replace0(
    search_patch: torch.Tensor,
    templ_patch: torch.Tensor,
    templ_patch_mask:torch.Tensor,
    device: torch.device,
    is_debug: bool = False,
    ew: int = 5,
    templ_cache: Optional[TemplateCache]=None
# ) -> Tuple[int,int]:
)->Dict:
    """
    带mask支持的模板匹配，可以屏蔽templ上的无关区域
    此处的做法为将templ上的无关区域置为0
    对于templ和search会做均值化
    计算得分时有：
    ##点积dot：用遮罩后的templ_masked在search_patch上进行滑动得到一个(1,1,11,11)矩阵，这里先用卷积实现
    ##templ_masked模长templ_norm：这个是通用的(1)，用norm算就行
    ##search_masked模长search_norm：用mask在search**2上滑动得到(1,1,11,11)，也用卷积实现
    """
    # search = torch.from_numpy(search_patch.astype(np.float32))[None,None].to(device)
    # templ  = torch.from_numpy(templ_patch.astype(np.float32))[None,None].to(device)


    # ##260420 加入缓存机制
    # if templ_cache is not None:
    #     templ_crop=templ_cache.templ_crop
    #     templ_norm=templ_cache.templ_norm
    # else:
    #     print(f"没有找到预先缓存的templ，请检查")
    #     if templ_patch.dim()==2:
    #         templ=templ_patch.unsqueeze(0).unsqueeze(0)
    #     else:
    #         templ=templ_patch
    #     H,W=templ.shape[-2:]
    #     templ_crop=templ[:,:,ew:H-ew,ew:W-ew]
    #     templ_norm=torch.norm(templ_crop)

    ##260428 测试阶段，关掉缓存机制，手动生成需要的templ_crop_masked和templ_norm_masked
    if templ_patch.dim()==2:
        H,W=templ_patch.shape
        # templ_masked=templ_patch[templ_patch_mask]  ##期望(H,W)
        # templ_masked_expand=templ_masked.unsqueeze(0).unsqueeze(0)
        # templ_crop_masked=templ_masked_expand[:,:,ew:H-ew,ew:W-ew]

        ##260428 均值化
        # templ_masked=templ_patch[templ_patch_mask]
        # templ_masked_expand=templ_masked.unsqueeze(0).unsqueeze(0)
        # templ_center_masked=templ_masked_expand-templ_masked_expand.mean(dim=(2,3),keepdim=True)
        # templ_crop_masked = templ_center_masked[:, :, ew:H-ew, ew:W-ew]

        templ=templ_patch.unsqueeze(0).unsqueeze(0)

            
    else:
        # raise ValueError('与期望不符合，templ_patch.dim()!=2')
        templ=templ_patch

    # ##260428 遮盖+均值化
    # templ_masked=templ*templ_patch_mask.unsqueeze(0).unsqueeze(0)
    # templ_center_masked=templ_masked-templ_masked.mean(dim=(2,3),keepdim=True)
    # templ_crop_masked = templ_center_masked[:, :, ew:H-ew, ew:W-ew]

    ##260429 检查数值结果发现需要的应该是先均值化再遮盖
    templ_center=templ-templ.mean(dim=(2,3),keepdim=True)
    # ##260429 关掉均值化试试
    # templ_center=templ
    ##260429 检查发现templ_patch_mask用的是0/255，忘记转换成0/1了
    templ_center_masked=templ_center*(templ_patch_mask.unsqueeze(0).unsqueeze(0))
    templ_crop_masked = templ_center_masked[:, :, ew:H-ew, ew:W-ew]

    ##260429 (详见260429.txt) 为了避免浮点精度导致后续的dot在0上算出来值，这里对浮点数0做严格0处理
    expanded_mask=templ_patch_mask.unsqueeze(0).unsqueeze(0)
    croped_mask=expanded_mask[:,:,ew:H-ew,ew:W-ew]
    ##生成严格0/1的mask和templ_crop
    croped_mask=torch.where(croped_mask>0.5,torch.ones_like(croped_mask),torch.zeros_like(croped_mask))
    templ_crop_masked=torch.where(croped_mask>0.5,templ_crop_masked,torch.zeros_like(templ_crop_masked))
    


    ##260419 现在NONE没了，这里手动unsqueeze一下吧
    if search_patch.dim()==2:
        search=search_patch.unsqueeze(0).unsqueeze(0)
    else:
        search=search_patch
    # templ=templ_patch.unsqueeze(0).unsqueeze(0)

    ##260428 均值化 --->和上面的做法相对应，也是全局均值化，然后再做遮盖
    search_center=search-search.mean(dim=(2,3),keepdim=True)
    # ##260429 关掉均值化试试
    # search_center=search
    search=search_center

    ##260428 检查
    # input("检查search和templ形状和内容")


    ##260419 添加步长\空洞卷积参数
    s=1
    if is_debug and device.type=="cuda":
        torch.cuda.synchronize()
        t1=time.perf_counter()
        # dot=F.conv2d(search, templ_crop,stride=s)
        ##260428 
        dot=F.conv2d(search,templ_crop_masked,stride=s) ##->期望(1,1,11,11)
        torch.cuda.synchronize()
        t2=time.perf_counter()
        # dot = F.conv2d(search_valid, templ_crop,stride=s,dilation=d)

        # norm
        # templ_norm = torch.norm(templ_crop)
        ##260420 更新为使用缓存的norm
        ##260428 改用masked norm
        
        # torch.cuda.synchronize()
        t3=time.perf_counter()

        # ones = torch.ones_like(templ_crop)
        # # energy = F.conv2d(search_valid**2, ones)
        # ##260419 更新到步长为2
        # # energy = F.conv2d(search_valid**2, ones,stride=s)

        ##260428 计算templ_norm
        templ_norm_masked=torch.norm(templ_crop_masked)

        # ##260429 这里算出来的templ_nrom有点奇怪，用energy计算试试效果是否一致
        # ##--》测试发现是mask用成了0/255
        # templ_energy=(templ_crop_masked**2).sum()
        # templ_norm_masked_2=torch.sqrt(templ_energy)

        torch.cuda.synchronize()
        t4=time.perf_counter()
        # energy = F.conv2d(search**2, ones,stride=s)
        # energy = F.conv2d(search_valid**2, ones,stride=s,dilation=d)
        # ##260420 把energy从用卷积算多次累加改成用前缀和算一次累加
        # sq = search.float().square()[0,0]   # H,W
        # # 积分图
        # integ = sq.cumsum(0).cumsum(1)
        # # padding一圈方便索引
        # integ = F.pad(integ, (1,0,1,0),mode="constant",value=0)
        # kH, kW = templ_crop.shape[-2:]
        # energy = (
        #     integ[kH:, kW:]
        #     - integ[:-kH, kW:]
        #     - integ[kH:, :-kW]
        #     + integ[:-kH, :-kW]
        # )
        # energy = energy.unsqueeze(0).unsqueeze(0)
        ##260428 改成卷积在search**2上用和templ_crop_masked等大的croped_mask卷积
        # expanded_mask=templ_patch_mask.unsqueeze(0).unsqueeze(0)
        # croped_mask=expanded_mask[:,:,ew:H-ew,ew:W-ew]
        ##260429 移动到上边，因为严格0这一步要用到croped_mask
        energy=F.conv2d(search**2,croped_mask,stride=s) ##期望(1,1,11,11)
        # search_norm=torch.sqrt(energy + 1e-6)   ##(1,1,11,11)
        ##260429 对于几乎全0的模而言1e-6太大了
        search_norm=torch.sqrt(energy)

        torch.cuda.synchronize()
        t5=time.perf_counter()

        # score = dot / (templ_norm * search_norm + 1e-6)
        # score=dot/(templ_norm_masked*search_norm+1e-6)
        ##260429 同理
        score=dot/(templ_norm_masked*search_norm+1e-6)
        torch.cuda.synchronize()
        t6=time.perf_counter()
        # tqdm.write(f"dot耗时: {(t2-t1)*1000:.2f} ms")
        # tqdm.write(f"norm耗时: {(t3-t2)*1000:.2f} ms")
        # tqdm.write(f"energy耗时: {(t5-t4)*1000:.2f} ms")
        # tqdm.write(f"score耗时: {(t6-t5)*1000:.2f} ms")

    # else:
    #     dot=F.conv2d(search, templ_crop,stride=s)
    #     # templ_norm=templ_crop.norm()
    #     ##260420 使用缓存
    #     sq = search.float().square()[0,0]   # H,W
    #     # 积分图
    #     integ = sq.cumsum(0).cumsum(1)
    #     # padding一圈方便索引
    #     integ = F.pad(integ, (1,0,1,0),mode="constant",value=0) ##给左上边界填0
    #     kH, kW = templ_crop.shape[-2:]
    #     energy = (integ[kH:, kW:]-integ[:-kH,kW:]-integ[kH:,:-kW]+integ[:-kH,:-kW])
    #     energy = energy.unsqueeze(0).unsqueeze(0)
    #     search_norm=torch.sqrt(energy + 1e-6)
    #     score = dot / (templ_norm *search_norm+ 1e-6)



    score2d = score[0,0]

    best = torch.argmax(score2d)

    # tx = best % (2*ew+1) - ew
    # ty = best // (2*ew+1) - ew
    # ##260419 更新到步长为2
    ##这里的输出数量减少了，相对关系也得改
    size = score2d.shape[1]
    tx = ((best % size)*s-ew).item()
    ty = ((best // size)*s-ew).item()

    ##260429 发现对于遮盖掉的子图（best==0）会返回txty==5，另外写个默认返回
    if best.item()==0:
        tx=0
        ty=0

    # #260419 下采样了，这里还得把txty*2
    # tx,ty=tx*2,ty*2

    # # search -> templ
    # M = torch.tensor([
    #     [1,0,-tx.item()],
    #     [0,1,-ty.item()]
    # ], dtype=torch.float32)

    # return M

    # ##260419 返回平移量
    # return -tx.item(),-ty.item()
    ##260428 返回调试用信息
    return {
        # "tx":-tx.item(),
        # "ty":-ty.item(),
        ##我们需要的是从search->templ的平移量，上面算的是templ->seaerch的平移量
        "tx":-tx,
        "ty":-ty,
        "best_idx":best.item(),
        "score_map":score2d.detach().cpu().numpy(),
        "cost_time":{
            "dot":f"{(t2-t1)*1000:.2f}ms",
            "templ_norm":f"{(t3-t2)*1000:.2f}ms",
            "search_norm":f"{(t4-t3)*1000:.2f}ms",
            "score":f"{(t6-t5)*1000:.2f}ms"
        }
    }


##260429 把那个统计机制装上去
def T_align_tenosr_FFT_totalMask(
    search_patch: torch.Tensor,
    templ_patch: torch.Tensor,
    device: torch.device,
    is_debug: bool = False,
    ew: int = 5,
    templ_cache: Optional[TemplateCache]=None
) -> Dict:
    # search = torch.from_numpy(search_patch.astype(np.float32))[None,None].to(device)
    # templ  = torch.from_numpy(templ_patch.astype(np.float32))[None,None].to(device)

    
    ##260420 加入缓存机制
    if templ_cache is not None:
        templ_crop=templ_cache.templ_crop
        templ_norm=templ_cache.templ_norm
    else:
        print(f"没有找到预先缓存的templ，请检查")
        if templ_patch.dim()==2:
            templ=templ_patch.unsqueeze(0).unsqueeze(0)
        else:
            templ=templ_patch
        H,W=templ.shape[-2:]
        templ_crop=templ[:,:,ew:H-ew,ew:W-ew]
        templ_norm=torch.norm(templ_crop)

    # ##260429 若templ_crop为空则跳过
    # if templ_crop.numel()==0:
    #     return 0,0,0

    # ##260424 先不改外面的缓存机制，手动模拟CCOEFF看一眼效果
    # if templ_patch.dim()==2:
    #     templ=templ_patch.unsqueeze(0).unsqueeze(0)
    # else:
    #     templ=templ_patch
    # H,W=templ.shape[-2:]
    # templ_center=templ-templ.mean(dim=(2,3),keepdim=True)
    # templ=templ_center
    # templ_crop=templ[:,:,ew:H-ew,ew:W-ew]
    # templ_norm=templ_crop.norm()
    ##测试发现换成CCOEFF之后对于大面积0的情况适应好了很多，保留吧

    ##260419 现在NONE没了，这里手动unsqueeze一下吧
    if search_patch.dim()==2:
        search=search_patch.unsqueeze(0).unsqueeze(0)
    else:
        search=search_patch

    ##260424 对于search也改成search_center
    ##tips::这个地方的算法不是严格的CCOEFF，严格CCOEFF要的是滑窗上的均值，而我这里对search做了全局的均值来加速
    ###效果上更接近于把零值区域转成-mean
    # torch.cuda.synchronize()
    # p1=time.perf_counter()
    # search_center=search-search.mean(dim=(2,3),keepdim=True)
    # search=search_center
    # torch.cuda.synchronize()
    # p2=time.perf_counter()
    # search_mean=search.mean(dim=(2,3),keepdim=True)
    # search.sub_(search_mean)
    # torch.cuda.synchronize()
    # p3=time.perf_counter()

    # tqdm.write(f"第一种耗时{(p2-p1)*1000:.2f}ms")
    # tqdm.write(f"第二种耗时{(p3-p2)*1000:.2f}ms")

    # ##260424 用sub写法
    # search_mean=search.mean(dim=(2,3),keepdim=True)
    # search.sub_(search_mean)
    # ##260424 只在返回矩阵时用sub吧，这套debug逻辑下后续还要用search呢
    # search_center=search-search.mean(dim=(2,3),keepdim=True)
    # search=search_center
    ##260430 传入时就已经做好均值化+mask了



    
    ##260419 添加步长\空洞卷积参数
    s=1
    # d=2
    ##260419 更新到步长为2
    # dot=F.conv2d(search_valid, templ_crop,stride=s)
    if is_debug and device.type=="cuda":
    # if True:
        torch.cuda.synchronize()
        t1=time.perf_counter()
        # dot=F.conv2d(search, templ_crop,stride=s)
        #260423 改成傅里叶
        # dot=fft_xcorr2d_valid(search, templ_crop,is_debug)
        ##260423 这里不能用is_debug，不然FFT内部的输出计时和同步计时耽搁dot的计时;后续要测自己写True
        dot=fft_xcorr2d_valid(search, templ_crop)
        # ##260423 意识到傅里叶不需要用crop
        # if templ_patch.dim()==2:
        #     templ=templ_patch.unsqueeze(0).unsqueeze(0)
        # else:
        #     templ=templ_patch
        # dot=fft_xcorr2d_valid(search, templ)
        ##发现还是要crop的
        # ##240423 发现傅里叶的数值不对，这里生成一下卷积的数值做比对
        # dot_conv=F.conv2d(search, templ_crop,stride=s)


        torch.cuda.synchronize()
        t2=time.perf_counter()
        # dot = F.conv2d(search_valid, templ_crop,stride=s,dilation=d)

        # norm
        # templ_norm = torch.norm(templ_crop)
        ##260420 更新为使用缓存的norm
        
        # torch.cuda.synchronize()
        t3=time.perf_counter()

        # ones = torch.ones_like(templ_crop)
        # # energy = F.conv2d(search_valid**2, ones)
        # ##260419 更新到步长为2
        # # energy = F.conv2d(search_valid**2, ones,stride=s)

        torch.cuda.synchronize()
        t4=time.perf_counter()
        # ##260421 发现缩小图像后energy的计算速度又和dot一个量级了，试试改回卷积会不会有变化
        # ones = torch.ones_like(templ_crop)
        # energy = F.conv2d(search**2, ones,stride=s)

        ##260420 把energy从用卷积算多次累加改成用前缀和算一次累加
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0)
        kH, kW = templ_crop.shape[-2:]
        energy = (
            integ[kH:, kW:]
            - integ[:-kH, kW:]
            - integ[kH:, :-kW]
            + integ[:-kH, :-kW]
        )
        energy = energy.unsqueeze(0).unsqueeze(0)
        
        torch.cuda.synchronize()
        t5=time.perf_counter()

        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm * search_norm + 1e-6)
        torch.cuda.synchronize()
        t6=time.perf_counter()
        # tqdm.write(f"dot耗时: {(t2-t1)*1000:.2f} ms")
        # tqdm.write(f"norm耗时: {(t3-t2)*1000:.2f} ms")
        # tqdm.write(f"energy耗时: {(t5-t4)*1000:.2f} ms")
        # tqdm.write(f"score耗时: {(t6-t5)*1000:.2f} ms")
        score2d = score[0,0]

        # best = torch.argmax(score2d)

        # torch.cuda.synchronize()
        # t7=time.perf_counter()
        # # ##260422 计算最优得分
        # # best_score=score2d.flatten()[best].item()

        # # tx = best % (2*ew+1) - ew
        # # ty = best // (2*ew+1) - ew
        # # ##260419 更新到步长为2
        # ##这里的输出数量减少了，相对关系也得改
        # size = score2d.shape[1]
        # tx = (best % size)*s-ew
        # ty = (best // size)*s-ew
        # torch.cuda.synchronize()
        # t8=time.perf_counter()

        ##260430 先把best从gpu上搬下来,不要做cpu和gpu的混合标量运算
        best_tensor=score2d.argmax()
        best=best_tensor.item()
        torch.cuda.synchronize()
        t7=time.perf_counter()

        size=score2d.shape[1]
        tx=(best%size)*s-ew
        ty=(best//size)*s-ew
        torch.cuda.synchronize()
        t8=time.perf_counter()


        return {
            ##我们需要的是从search->templ的平移量，上面算的是templ->seaerch的平移量
            # "tx":-tx.item(),
            # "ty":-ty.item(),
            # "best_idx":best.item(),
            "tx":-tx,
            "ty":-ty,
            "best_idx":best,
            "score_map":score2d.detach().cpu().numpy(),
            "cost_time":{
                "dot":f"{(t2-t1)*1000:.2f}ms",
                "templ_norm":f"{(t3-t2)*1000:.2f}ms",
                "search_norm":f"{(t4-t3)*1000:.2f}ms",
                "score":f"{(t6-t5)*1000:.2f}ms",
                "argmax":f"{(t7-t6)*1000:.2f}ms",
                "txty":f"{(t8-t7)*1000:.2f}ms"
            }
        }

    else:
        # dot=F.conv2d(search, templ_crop,stride=s)
        ##260423 尝试把dot处的卷积替换成FFT
        dot=fft_xcorr2d_valid(search, templ_crop)
        # templ_norm=templ_crop.norm()
        ##260420 使用缓存
        sq = search.float().square()[0,0]   # H,W
        # 积分图
        integ = sq.cumsum(0).cumsum(1)
        # padding一圈方便索引
        integ = F.pad(integ, (1,0,1,0),mode="constant",value=0) ##给左上边界填0
        kH, kW = templ_crop.shape[-2:]
        energy = (integ[kH:, kW:]-integ[:-kH,kW:]-integ[kH:,:-kW]+integ[:-kH,:-kW])
        energy = energy.unsqueeze(0).unsqueeze(0)
        search_norm=torch.sqrt(energy + 1e-6)
        score = dot / (templ_norm *search_norm+ 1e-6)

        score2d = score[0,0]
        best = torch.argmax(score2d)
        ##260422 计算最优得分
        best_score=score2d.flatten()[best].item()
        # ##260419 更新到步长为2
        ##这里的输出数量减少了，相对关系也得改
        size = score2d.shape[1]
        tx = (best % size)*s-ew
        ty = (best // size)*s-ew
        return {
            ##我们需要的是从search->templ的平移量，上面算的是templ->seaerch的平移量
            "tx":-tx.item(),
            "ty":-ty.item(),
            "best_idx":best.item(),
            "score_map":score2d.detach().cpu().numpy(),
            "cost_time":{}
        }