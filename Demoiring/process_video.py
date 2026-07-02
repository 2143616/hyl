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
from tqdm import tqdm

# ── FPro 架构（想用 Restormer 可以互换） ──
from basicsr.models.archs.FPro_arch import FPro
# from basicsr.models.archs.Restormer_arch import Restormer

parser = argparse.ArgumentParser()
parser.add_argument('--input',  required=True, help='输入视频路径')
parser.add_argument('--output', required=True, help='输出视频路径')
parser.add_argument('--weights', default='./models/demoire.pth')
parser.add_argument('--yaml', default='Options/RealDemoiring_FPro.yml')
parser.add_argument('--device', default='cuda')
parser.add_argument('--max_w', type=int, default=1920,
                    help='长边最大尺寸，超出的自动缩放（省钱省显存）')
args = parser.parse_args()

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
model.load_state_dict(sd, strict=False)
model = model.to(args.device).eval()
print("   模型加载完成，参数数:", sum(p.numel() for p in model.parameters()))

# ── 2. 读取视频 ──
print("[2/4] 读取视频...")
cap = cv2.VideoCapture(args.input)
fps  = int(cap.get(cv2.CAP_PROP_FPS))
w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# 如果分辨率过大，等比缩放
scale = 1.0
if max(w, h) > args.max_w:
    scale = args.max_w / max(w, h)
    w, h = int(w * scale), int(h * scale)
    print(f"   原始分辨率 {cap.get(3):.0f}×{cap.get(4):.0f}"
          f"，缩放至 {w}×{h}")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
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
    t = torch.nn.functional.pad(t, (0, pad_w, 0, pad_h), mode='reflect')

    # 推理
    with torch.no_grad():
        out_t = model(t)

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