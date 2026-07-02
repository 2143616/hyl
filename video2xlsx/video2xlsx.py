#!/usr/bin/env python3
"""
video2xlsx — 从视频中提取表格数据（通过视觉模型）

从屏幕录制视频中提取 xlsx 表格数据，使用 OpenCode Go 的多模态模型逐帧分析。

用法:
    python video2xlsx.py <视频路径> [选项]

示例:
    python video2xlsx.py xlsx1.mp4 -o xlsx1.xlsx
    python video2xlsx.py xlsx1.mp4 --model minimax-m3 --fps 0.5
"""

import argparse
import base64
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ── 依赖检查 ──────────────────────────────────────────────────────────────

try:
    from openai import OpenAI
except ImportError:
    print("❌ 缺少 openai 库，请安装: pip install openai")
    sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    print("❌ 缺少 tqdm 库，请安装: pip install tqdm")
    sys.exit(1)

try:
    from openpyxl import Workbook
except ImportError:
    print("❌ 缺少 openpyxl 库，请安装: pip install openpyxl")
    sys.exit(1)


# ═════════════════════════════════════════════════════════════════════════
# 领域模型
# ═════════════════════════════════════════════════════════════════════════

@dataclass
class VideoMeta:
    """视频元数据"""
    duration: float      # 秒
    width: int
    height: int
    fps: float
    total_frames: int


@dataclass
class Config:
    """从默认值 / 环境变量 / CLI 参数归并的配置"""
    # 视频处理
    video_path: str
    frame_fps: float = 0.5
    frame_quality: int = 5
    keep_frames: bool = False
    frames_dir: Optional[str] = None

    # API
    model: str = "minimax-m3"
    api_key: str = ""
    api_base: str = "https://opencode.ai/zen/go/v1"
    batch_size: int = 2
    max_tokens: int = 16384
    request_timeout: int = 180
    max_batches: int = 0

    # 输出
    output_path: str = "extracted.xlsx"

    # 内部
    retry_count: int = 3
    retry_base_delay: int = 5

    # 代理环境变量 — 请求期间临时屏蔽
    PROXY_VARS: list[str] = field(default_factory=lambda: [
        "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
        "ALL_PROXY", "all_proxy",
    ])

    @classmethod
    def from_cli(cls) -> "Config":
        parser = argparse.ArgumentParser(
            description="从视频中提取表格数据（通过视觉模型）",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""\
示例:
  %(prog)s xlsx1.mp4
  %(prog)s xlsx1.mp4 -o xlsx1.xlsx
  %(prog)s xlsx1.mp4 --model minimax-m3 --fps 2
        """,
        )
        parser.add_argument("video", help="视频文件路径")
        parser.add_argument("-o", "--output", default="extracted.xlsx", help="输出 xlsx 文件路径")
        parser.add_argument("--model", default="minimax-m3", help="视觉模型 (默认: minimax-m3)")
        parser.add_argument("--fps", type=float, default=0.5, help="每秒提取帧数 (默认: 0.5)")
        parser.add_argument("--batch-size", type=int, default=2, help="每批处理的帧数 (默认: 2)")
        parser.add_argument("--max-tokens", type=int, default=16384, help="最大输出 token 数 (默认: 16384)")
        parser.add_argument("--api-key", help="API Key (默认从 OPENCODE_GO_API_KEY / OPENCODE_API_KEY 读取)")
        parser.add_argument("--api-base", default="https://opencode.ai/zen/go/v1", help="API 地址 (默认: https://opencode.ai/zen/go/v1)")
        parser.add_argument("--keep-frames", action="store_true", help="保留提取的帧图片")
        parser.add_argument("--frames-dir", help="帧图片保存目录（不指定则使用临时目录）")
        parser.add_argument("--timeout", type=int, default=180, help="单次 API 请求超时秒数 (默认: 180)")
        parser.add_argument("--quality", type=int, default=5, help="帧 JPEG 质量 2-31，越小越高质但越慢 (默认: 5)")
        parser.add_argument("--max-batches", type=int, default=0, help="最多处理批次数，0=全部 (默认: 0)")

        args = parser.parse_args()

        # API key 优先级：CLI > 环境变量
        api_key = args.api_key or cls._env_api_key()

        return cls(
            video_path=os.path.abspath(args.video),
            frame_fps=args.fps,
            frame_quality=args.quality,
            keep_frames=args.keep_frames,
            frames_dir=args.frames_dir,
            model=args.model,
            api_key=api_key,
            api_base=args.api_base,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            request_timeout=args.timeout,
            max_batches=args.max_batches,
            output_path=os.path.abspath(args.output),
        )

    @staticmethod
    def _env_api_key() -> str:
        for var in ["OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"]:
            key = os.environ.get(var)
            if key:
                return key
        return ""


# ═════════════════════════════════════════════════════════════════════════
# 视频工具类
# ═════════════════════════════════════════════════════════════════════════

class VideoAnalyzer:
    """调用 ffprobe 提取视频元信息"""

    @staticmethod
    def check_ffmpeg() -> bool:
        """检查 ffmpeg / ffprobe 是否可用"""
        try:
            subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    @classmethod
    def analyze(cls, video_path: str) -> VideoMeta:
        """返回视频元数据"""
        cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_streams", "-show_format", video_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(result.stdout)

        video_stream = None
        for s in info.get("streams", []):
            if s["codec_type"] == "video":
                video_stream = s
                break

        if not video_stream:
            raise ValueError("未找到视频流")

        duration = float(video_stream.get("duration", info["format"].get("duration", 0)))
        width = video_stream.get("width", 0)
        height = video_stream.get("height", 0)
        fps = eval(video_stream.get("r_frame_rate", "0/1"))
        total_frames = int(video_stream.get("nb_frames", 0))
        if total_frames == 0:
            total_frames = int(duration * fps)

        return VideoMeta(
            duration=duration,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
        )


class FrameExtractor:
    """调用 ffmpeg 按指定 fps 抽帧"""

    def __init__(self, config: Config):
        self.config = config

    def extract(self, video_path: str, output_dir: str) -> list[str]:
        """抽帧，返回排序后的帧文件路径列表"""
        output_pattern = os.path.join(output_dir, "frame_%04d.jpg")
        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", f"fps={self.config.frame_fps}",
            "-q:v", str(self.config.frame_quality),
            "-y",
            output_pattern,
        ]

        meta = VideoAnalyzer.analyze(video_path)
        expected_frames = int(meta.duration * self.config.frame_fps)

        process = subprocess.Popen(cmd, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)

        pbar = tqdm(
            total=expected_frames,
            desc="🎬 提取帧",
            unit="帧",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]",
        )

        last_count = 0
        while process.poll() is None:
            time.sleep(0.5)
            try:
                current = len([f for f in os.listdir(output_dir) if f.endswith(".jpg")])
                if current > last_count:
                    pbar.update(current - last_count)
                    last_count = current
            except FileNotFoundError:
                pass

        process.wait()
        try:
            final = len([f for f in os.listdir(output_dir) if f.endswith(".jpg")])
            if final > last_count:
                pbar.update(final - last_count)
        except FileNotFoundError:
            pass
        pbar.close()

        all_files = sorted(os.listdir(output_dir))
        return sorted(
            [os.path.join(output_dir, f) for f in all_files if f.endswith(".jpg")]
        )


# ═════════════════════════════════════════════════════════════════════════
# 提示词管理
# ═════════════════════════════════════════════════════════════════════════

class PromptManager:
    """加载和管理 system / user 提示词"""

    PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

    def __init__(self, prompt_dir: Optional[Path] = None):
        self.prompt_dir = prompt_dir or self.PROMPT_DIR

    def load(self) -> tuple[str, str]:
        """返回 (system_prompt, user_template)"""
        prompt_file = self.prompt_dir / "prompt.md"
        with open(prompt_file, encoding="utf-8") as f:
            content = f.read()

        sections: dict[str, list[str]] = {}
        current_key: Optional[str] = None
        for line in content.split("\n"):
            if line.startswith("# "):
                current_key = line[2:].strip()
                sections[current_key] = []
            elif current_key:
                sections[current_key].append(line)

        system_prompt = "\n".join(sections.get("System Prompt", [])).strip()
        user_template = "\n".join(sections.get("User Prompt", [])).strip()
        return system_prompt, user_template


# ═════════════════════════════════════════════════════════════════════════
# API 调用
# ═════════════════════════════════════════════════════════════════════════

class VisionAPIClient:
    """封装对 OpenAI 兼容视觉模型的调用（含重试 + 代理屏蔽）"""

    def __init__(self, config: Config):
        self.config = config
        self._saved_proxies: dict[str, Optional[str]] = {}

    def __enter__(self):
        # 临时取出代理环境变量，避免请求走代理
        for v in self.config.PROXY_VARS:
            self._saved_proxies[v] = os.environ.pop(v, None)
        return self

    def __exit__(self, *exc_info):
        for v in self.config.PROXY_VARS:
            val = self._saved_proxies.get(v)
            if val is not None:
                os.environ[v] = val

    def _build_client(self) -> OpenAI:
        return OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.api_base,
            max_retries=0,
        )

    def _call(self, client: OpenAI, model: str, messages: list, max_tokens: int, timeout: int) -> str:
        kwargs = dict(model=model, messages=messages, max_tokens=max_tokens, timeout=timeout)
        if model.startswith("qwen"):
            kwargs["extra_body"] = {"enable_thinking": False}
        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    def _call_with_retry(
        self, client: OpenAI, model: str, messages: list,
        max_tokens: int, timeout: int, batch_label: str,
    ) -> str:
        for attempt in range(1, self.config.retry_count + 1):
            try:
                return self._call(client, model, messages, max_tokens, timeout)
            except Exception as e:
                err_str = str(e)
                should_retry = (
                    "503" in err_str or "500" in err_str or "502" in err_str
                    or "504" in err_str or "timeout" in err_str.lower()
                    or "temporarily unavailable" in err_str.lower()
                )
                if not should_retry or attempt == self.config.retry_count:
                    raise
                delay = self.config.retry_base_delay * attempt
                tqdm.write(f"  ⚠️  {batch_label} 第 {attempt} 次失败（{e}），{delay}s 后重试...")
                time.sleep(delay)
        raise RuntimeError("unreachable")

    def send_batch(
        self, frame_paths: list[str], batch_start: int, batch_end: int,
        system_prompt: str, user_template: str, total_frames: int,
    ) -> str:
        """发送一批帧给模型，返回原始响应文本"""
        batch_label = f"第 {batch_start}-{batch_end} 帧"
        tqdm.write(f"  📷 {batch_label}: 编码中 ({len(frame_paths)} 帧)...")

        user_content: list[dict] = [
            {
                "type": "text",
                "text": user_template.format(
                    start_frame=batch_start,
                    end_frame=batch_end,
                    total_frames=total_frames,
                ),
            }
        ]
        for fp in frame_paths:
            try:
                b64 = base64.b64encode(open(fp, "rb").read()).decode("utf-8")
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                })
            except Exception as e:
                tqdm.write(f"  ⚠️  编码失败 {fp}: {e}")

        tqdm.write(f"  🔄 {batch_label}: 发送 API 请求...")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        client = self._build_client()
        return self._call_with_retry(
            client, self.config.model, messages,
            self.config.max_tokens, self.config.request_timeout, batch_label,
        )


# ═════════════════════════════════════════════════════════════════════════
# 响应解析
# ═════════════════════════════════════════════════════════════════════════

class ResponseParser:
    """清洗 LLM 输出并解析为 CSV 行列表"""

    @staticmethod
    def clean(raw: str) -> str:
        """去除 think 标签、markdown 代码块、帧描述前缀等噪音"""
        # 先提取 think 内容作为后备
        think_match = re.search(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
        think_content = think_match.group(1) if think_match else ""

        # 去除 think 标签
        text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
        text = re.sub(r"^```(?:csv)?\s*\n", "", text, flags=re.MULTILINE)
        text = re.sub(r"\n```\s*(\n|$)", "\n", text)
        text = text.strip()

        lines = text.split("\n")
        while lines and (
            lines[0].strip().startswith("Frame")
            or lines[0].strip().startswith("第")
            or lines[0].strip().startswith("Let me")
            or lines[0].strip().startswith("The user")
            or lines[0].strip().startswith("I'll")
            or lines[0].strip().startswith("I can")
            or lines[0].strip().startswith("Looking")
        ):
            lines.pop(0)
        result = "\n".join(lines).strip()

        # 如果清洗后为空，尝试从 think 标签中提取
        if not result and think_content:
            result = self._extract_from_think(think_content)
        return result

    @staticmethod
    def _extract_from_think(think_content: str) -> str:
        """从 minimax think 标签中提取 'Row N: val1, val2, ...' 数据"""
        row_pattern = re.compile(
            r"^\s*(?:Row|行)?\s*(\d+)\s*[:：]\s*(.+)$",
            re.MULTILINE | re.IGNORECASE,
        )
        matches = row_pattern.findall(think_content)
        if not matches:
            return ""

        rows_by_num: dict[int, str] = {}
        for num_str, data in matches:
            num = int(num_str)
            data = data.strip()
            if not data or data.endswith(","):
                continue
            data = re.sub(r"[A-Z]=", "", data)
            rows_by_num[num] = data

        if not rows_by_num:
            return ""

        sorted_rows = [rows_by_num[k] for k in sorted(rows_by_num)]

        # 推断最常见列数
        col_counts: dict[int, int] = {}
        for r in sorted_rows:
            n = len(r.split(","))
            col_counts[n] = col_counts.get(n, 0) + 1
        best_cols = max(col_counts, key=lambda k: col_counts[k])

        valid_rows = [r for r in sorted_rows if len(r.split(",")) == best_cols]
        if len(valid_rows) < 2:
            return ""

        header = ",".join(chr(65 + i) for i in range(best_cols))
        return header + "\n" + "\n".join(valid_rows)

    @staticmethod
    def parse_csv(text: str) -> list[list[str]]:
        """尝试用逗号 / Tab 分隔解析 CSV，返回行列表"""
        for delimiter in [",", "\t"]:
            try:
                reader = csv.reader(io.StringIO(text), delimiter=delimiter, skipinitialspace=True)
                rows = [row for row in reader if any(cell.strip() for cell in row)]
                if len(rows) >= 2 and len(rows[0]) >= 2:
                    return rows
            except Exception:
                continue
        return []


# ═════════════════════════════════════════════════════════════════════════
# 表格提取器
# ═════════════════════════════════════════════════════════════════════════

class TableExtractor:
    """将帧批量发送给视觉模型，聚合、解析、去重后返回最终表格"""

    def __init__(self, config: Config, prompt_mgr: PromptManager):
        self.config = config
        self.prompt_mgr = prompt_mgr

    def extract(self, frame_paths: list[str]) -> list[list[str]]:
        """主入口：返回去重后的 CSV 行列表"""
        system_prompt, user_template = self.prompt_mgr.load()
        total_frames = len(frame_paths)

        # 分 batch
        batches: list[list[str]] = []
        for i in range(0, total_frames, self.config.batch_size):
            batches.append(frame_paths[i: i + self.config.batch_size])

        raw_parts: list[str] = []
        batch_pbar = tqdm(
            total=total_frames,
            desc="🧠 分析帧",
            unit="帧",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )

        with VisionAPIClient(self.config) as api:
            for batch_idx, batch in enumerate(batches):
                if self.config.max_batches and batch_idx >= self.config.max_batches:
                    tqdm.write(f"  🛑 达到最大批次数 {self.config.max_batches}，停止处理")
                    break

                start_frame = batch_idx * self.config.batch_size + 1
                end_frame = min((batch_idx + 1) * self.config.batch_size, total_frames)

                try:
                    raw = api.send_batch(
                        frame_paths=batch,
                        batch_start=start_frame,
                        batch_end=end_frame,
                        system_prompt=system_prompt,
                        user_template=user_template,
                        total_frames=total_frames,
                    )
                    raw_parts.append(raw)
                    batch_pbar.update(len(batch))
                    tqdm.write(f"  ✅ 第 {start_frame}-{end_frame} 帧 → {len(raw)} 字符")
                except Exception as e:
                    batch_pbar.update(len(batch))
                    tqdm.write(
                        f"  ❌ 第 {start_frame}-{end_frame} 帧 请求失败"
                        f"（已重试 {self.config.retry_count} 次）: {e}"
                    )

        batch_pbar.close()

        if not raw_parts:
            print("⚠️ 未能从视频中提取到任何数据")
            return []

        # ── 解析并合并 ──
        all_rows: list[list[str]] = []
        for part in raw_parts:
            cleaned = ResponseParser.clean(part)
            rows = ResponseParser.parse_csv(cleaned)
            if rows:
                tqdm.write(f"  📊 解析到 {len(rows)} 行（{len(rows[0])} 列）")
                all_rows.extend(rows)
            else:
                tqdm.write(f"  ⚠️  无法解析为 CSV，跳过 {len(cleaned)} 字符")

        if not all_rows:
            print("⚠️ 未能解析到任何表格数据")
            return []

        # 去重：以第一行为表头，后续相同表头 + 数据去重
        header = all_rows[0]
        seen: set[tuple[str, ...]] = set()
        merged = [header]
        for row in all_rows[1:]:
            key = tuple(row)
            if key not in seen and row != header:
                seen.add(key)
                merged.append(row)

        print(f"  📊 合并后共 {len(merged)} 行（含表头），{len(header)} 列")
        return merged


# ═════════════════════════════════════════════════════════════════════════
# 输出写入
# ═════════════════════════════════════════════════════════════════════════

class XLSXWriter:
    """将 CSV 行列表写入 xlsx 文件"""

    @staticmethod
    def write(rows: list[list[str]], output_path: str):
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        wb = Workbook()
        ws = wb.active
        assert ws is not None
        for row in rows:
            ws.append(row)

        wb.save(output_path)
        print(f"\n📄 表格已保存到: {output_path}")
        print(f"   共 {len(rows)} 行 × {len(rows[0])} 列")


# ═════════════════════════════════════════════════════════════════════════
# 顶层编排器
# ═════════════════════════════════════════════════════════════════════════

class Video2XLSXPipeline:
    """
    视频 → 帧 → 视觉 AI → CSV 行 → xlsx 的完整流水线编排器。
    持有所有子组件，提供 run() 入口。
    """

    def __init__(self, config: Config):
        self.config = config
        self.analyzer = VideoAnalyzer()
        self.frame_extractor = FrameExtractor(config)
        self.prompt_mgr = PromptManager()
        self.table_extractor = TableExtractor(config, self.prompt_mgr)
        self.writer = XLSXWriter()

    def run(self) -> int:
        """执行流水线，成功返回 0，出错返回 1"""
        # ── 前置校验 ──
        if not VideoAnalyzer.check_ffmpeg():
            print("❌ 未找到 ffmpeg，请先安装: sudo apt install ffmpeg")
            return 1

        if not os.path.isfile(self.config.video_path):
            print(f"❌ 视频文件不存在: {self.config.video_path}")
            return 1

        if not self.config.api_key:
            print(
                "❌ 未提供 API Key。请通过 --api-key 参数或设置环境变量:\n"
                "   export OPENCODE_GO_API_KEY=sk-xxx\n"
                "   export OPENCODE_API_KEY=sk-xxx"
            )
            return 1

        # ── 视频信息 ──
        meta = VideoAnalyzer.analyze(self.config.video_path)
        self._print_video_info(meta)

        # ── 准备输出帧目录 ──
        if self.config.frames_dir:
            frame_dir = self.config.frames_dir
            os.makedirs(frame_dir, exist_ok=True)
        else:
            frame_dir = tempfile.mkdtemp(prefix="video2xlsx_")

        try:
            # ── 抽帧 ──
            print("⏳ 正在提取视频帧...")
            frame_files = self.frame_extractor.extract(self.config.video_path, frame_dir)
            print(f"   ✅ 共提取 {len(frame_files)} 帧\n")

            if not frame_files:
                print("❌ 未能提取任何帧")
                return 1

            # ── AI 分析 ──
            print("⏳ 正在使用 AI 模型分析帧并提取表格数据...")
            rows = self.table_extractor.extract(frame_files)

            if rows:
                self.writer.write(rows, self.config.output_path)
            else:
                print("\n⚠️  未提取到表格数据")
        finally:
            self._cleanup_frames(frame_dir)

        return 0

    def _print_video_info(self, meta: VideoMeta):
        print(f"\n{'=' * 50}")
        print(f"🎥 视频信息")
        print(f"{'=' * 50}")
        print(f"   路径: {self.config.video_path}")
        print(f"   时长: {meta.duration:.1f} 秒")
        print(f"   分辨率: {meta.width}x{meta.height}")
        print(f"   帧率: {meta.fps:.1f} fps")
        print(f"   总帧数: {meta.total_frames}")
        print(f"\n⚙️  配置")
        print(f"   模型: {self.config.model}")
        print(f"   提取帧率: {self.config.frame_fps} fps")
        print(f"   每批帧数: {self.config.batch_size}")
        print(f"   JPEG 质量: {self.config.frame_quality}")
        print(f"   输出文件: {self.config.output_path}")
        print(f"{'=' * 50}\n")

    def _cleanup_frames(self, frame_dir: str):
        if not self.config.keep_frames and not self.config.frames_dir:
            shutil.rmtree(frame_dir, ignore_errors=True)
            print("   🧹 临时帧文件已清理")
        elif self.config.keep_frames:
            print(f"   📂 帧文件保留在: {frame_dir}")


# ═════════════════════════════════════════════════════════════════════════
# CLI 入口
# ═════════════════════════════════════════════════════════════════════════

def main():
    config = Config.from_cli()
    pipeline = Video2XLSXPipeline(config)
    sys.exit(pipeline.run())


if __name__ == "__main__":
    main()
