#!/usr/bin/env python3
"""
手机拍摄屏幕视频 → 去摩尔纹 → 输出视频
支持批量处理，自动分块，进度条显示

用法：
    python process_video.py \
        --input  video.mp4 \
        --output video_demoired.mp4 \
        --weights models/demoire.pth \
        --device cuda
"""

import cv2, torch, os, yaml, argparse, math
import numpy as np
from collections import OrderedDict
from tqdm import tqdm
import torch.nn.functional as F

# ── FPro 架构（想用 Restormer 可以互换） ──
from basicsr.models.archs.FPro_arch import FPro
# from basicsr.models.archs.Restormer_arch import Restormer

# ── 瓦片推理工具函数 ──
def splitimage(imgtensor, crop_size=128, overlap_size=64):
    _, C, H, W = imgtensor.shape
    hstarts = [x for x in range(0, H, crop_size - overlap_size)]
    while hstarts and hstarts[-1] + crop_size >= H:
        hstarts.pop()
    hstarts.append(H - crop_size)
    wstarts = [x for x in range(0, W, crop_size - overlap_size)]
    while wstarts and wstarts[-1] + crop_size >= W:
        wstarts.pop()
    wstarts.append(W - crop_size)
    starts = []
    split_data = []
    for hs in hstarts:
        for ws in wstarts:
            split_data.append(imgtensor[:, :, hs:hs + crop_size, ws:ws + crop_size])
            starts.append((hs, ws))
    return split_data, starts

def get_scoremap(H, W, C, B=1, is_mean=True):
    score = torch.ones((B, C, H, W))
    if not is_mean:
        center_h, center_w = H / 2, W / 2
        for h in range(H):
            for w in range(W):
                score[:, :, h, w] = 1.0 / (math.sqrt((h - center_h)**2 + (w - center_w)**2 + 1e-6))
    return score

def mergeimage(split_data, starts, crop_size=128, resolution=(1, 3, 128, 128)):
    B, C, H, W = resolution
    device = split_data[0].device if split_data else 'cpu'
    merge_img = torch.zeros((B, C, H, W), device=device)
    tot_score = torch.zeros((B, C, H, W), device=device)
    scoremap = get_scoremap(crop_size, crop_size, C, B=B, is_mean=True).to(device)
    for simg, (hs, ws) in zip(split_data, starts):
        merge_img[:, :, hs:hs + crop_size, ws:ws + crop_size] += scoremap * simg
        tot_score[:, :, hs:hs + crop_size, ws:ws + crop_size] += scoremap
    return merge_img / tot_score

def process_tiled(model, img_t, tile_size=256, overlap=32):
    _, _, H, W = img_t.shape
    if H <= tile_size and W <= tile_size:
        return model(img_t)
    splits, starts = splitimage(img_t, tile_size, overlap)
    out_patches = [model(s) for s in splits]
    return mergeimage(out_patches, starts, tile_size, resolution=(1, img_t.shape[1], H, W))

parser = argparse.ArgumentParser()
parser.add_argument('--input',  required=True, help='输入视频路径')
parser.add_argument('--output', required=True, help='输出视频路径')
parser.add_argument('--weights', default='./models/demoire.pth')
parser.add_argument('--yaml', default='Options/RealDemoiring_FPro.yml')
parser.add_argument('--device', default='cuda')
parser.add_argument('--max_w', type=int, default=None,
                    help='长边最大尺寸，超出时自动缩放。不指定则保持原始分辨率')
parser.add_argument('--tile', type=int, default=256,
                    help='推理瓦片尺寸（FSPG 固定权重限制，必须=256）')
parser.add_argument('--overlap', type=int, default=32,
                    help='瓦片重叠像素，减少拼接痕迹')
args = parser.parse_args()

# CUDA 不可用时自动回退 CPU
if args.device == 'cuda' and not torch.cuda.is_available():
    print("⚠️  CUDA 不可用，自动回退到 CPU（推理会非常慢）")
    args.device = 'cpu'

# ── 1. 加载模型 ──
print("[1/4] 加载模型...")
with open(args.yaml) as f:
    cfg = yaml.load(f, Loader=yaml.FullLoader)
cfg['network_g'].pop('type')

# 二选一：FPro 或 Restormer
model = FPro(**cfg['network_g'])
# model = Restormer(**cfg['network_g'])

ckpt = torch.load(args.weights, map_location=args.device)
# 兼容 'params' 和 'state_dict' 两种键名
sd = ckpt.get('params', ckpt.get('state_dict', ckpt))
# 处理 DataParallel 保存的权重（去掉 'module.' 前缀）
new_sd = OrderedDict()
for k, v in sd.items():
    new_sd[k[7:] if k.startswith('module.') else k] = v
model.load_state_dict(new_sd, strict=False)
model = model.to(args.device).eval()
print("   模型加载完成，参数数:", sum(p.numel() for p in model.parameters()))

# ── 2. 读取视频 ──
print("[2/4] 读取视频...")
cap = cv2.VideoCapture(args.input)
fps  = int(cap.get(cv2.CAP_PROP_FPS))
w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# 如果指定了 max_w 且分辨率超出限制，等比缩放
scale = 1.0
if args.max_w is not None and max(w, h) > args.max_w:
    scale = args.max_w / max(w, h)
    w, h = int(w * scale), int(h * scale)
    print(f"   原始分辨率 {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
          f"，缩放至 {w}×{h}")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
out = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

# ── 3. 逐帧处理 ──
print(f"[3/4] 开始处理 {total_frames} 帧...")
for idx in tqdm(range(total_frames), desc='去摩尔纹'):
    ret, frame = cap.read()
    if not ret: break

    # 缩放
    if scale != 1.0:
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

    # BGR → RGB → Tensor [0,1]
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t   = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(args.device)

    # 填充至 8 的倍数（Restormer 要求）
    h_orig, w_orig = t.shape[2:]
    pad_h = (8 - h_orig % 8) % 8
    pad_w = (8 - w_orig % 8) % 8
    t = F.pad(t, (0, pad_w, 0, pad_h), mode='reflect')

    # 瓦片推理（FSPG 固定权重限制，必须用 256×256 瓦片）
    with torch.no_grad():
        out_t = process_tiled(model, t, tile_size=args.tile, overlap=args.overlap)

    # 去除填充
    out_t = out_t[:, :, :h_orig, :w_orig]

    # Tensor → numpy → BGR
    out_t = out_t.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    out_frame = cv2.cvtColor((out_t * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    # 时域平滑（可选）：与上一帧以 0.1 的比例融合，减少闪烁
    if idx > 0:
        out_frame = cv2.addWeighted(out_frame, 0.9, prev_frame, 0.1, 0)
    prev_frame = out_frame.copy()

    out.write(out_frame)

cap.release()
out.release()
print(f"[4/4] ✅ 完成！已保存至 {args.output}")



# python process_video.py \
#         --input  Videos/video.mp4 \
#         --output video_demoired.mp4 \
#         --weights ./models/demoire.pth \
#         --max_w 1920

# python process_video.py \
#         --input Videos/xlsx1.mp4 \
#         --output results/xlsx1_demoired.mp4 \
#         --weights ./models/demoire.pth