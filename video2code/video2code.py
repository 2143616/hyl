#!/usr/bin/env python3
"""
video2code — 从视频中提取代码（通过视觉模型）

从屏幕录制视频中提取代码，使用 OpenCode Go 的多模态模型逐帧分析。

用法:
    python video2code.py <视频路径> [选项]

示例:
    python video2code.py demo.mp4 -o extracted_code.py
    python video2code.py demo.mp4 --model minimax-m3 --fps 0.5
    python video2code.py demo.mp4 --api-key YOUR_KEY --no-batch
"""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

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


# ── 默认配置 ──────────────────────────────────────────────────────────────

DEFAULT_MODEL = "kimi-k2.7-code"
API_BASE_URL = "https://opencode.ai/zen/go/v1"
RETRY_COUNT = 3
RETRY_BASE_DELAY = 5
HARDCODED_API_KEY = "sk-g4h7fpSoTI6S4kNxPe1Ih0Tt6hQllg2x3BC1kqAl24YWsbM1101yHF7yPKTWGjpM"


# ── 辅助函数 ──────────────────────────────────────────────────────────────

# ============================================================================
# 数据类 & 业务类
# ============================================================================

from dataclasses import dataclass, field


@dataclass
class VideoMetadata:
    """视频元信息：时长、分辨率、帧率、总帧数"""
    path: str
    duration: float
    width: int
    height: int
    fps: float
    total_frames: int

    def aspect_ratio(self) -> float:
        """宽高比"""
        return self.width / self.height

    def is_landscape(self) -> bool:
        """是否横屏"""
        return self.width >= self.height

    def estimated_extract_count(self, target_fps: float) -> int:
        """按目标帧率估算可提取帧数"""
        return int(self.duration * target_fps)

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "duration": self.duration,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "total_frames": self.total_frames,
        }

    def __str__(self) -> str:
        return (
            f"VideoMetadata(path={self.path!r}, "
            f"duration={self.duration:.1f}s, "
            f"resolution={self.width}x{self.height}, "
            f"fps={self.fps:.1f}, "
            f"frames={self.total_frames})"
        )


@dataclass
class ExtractionConfig:
    """提取参数配置"""
    model: str = DEFAULT_MODEL
    api_key: str = ""
    api_base: str = API_BASE_URL
    target_fps: float = 1.0
    batch_size: int = 10
    max_tokens: int = 8192
    request_timeout: int = 180
    jpeg_quality: int = 5
    keep_frames: bool = False
    frames_dir: str = ""
    output_path: str = "extracted_code.py"

    def __post_init__(self):
        if not self.api_key:
            self.api_key = get_api_key()
        if not self.api_key:
            self.api_key = HARDCODED_API_KEY

    def display_summary(self) -> str:
        lines = [
            f"模型: {self.model}",
            f"提取帧率: {self.target_fps} fps",
            f"每批帧数: {self.batch_size}",
            f"JPEG 质量: {self.jpeg_quality}",
            f"输出文件: {os.path.abspath(self.output_path)}",
        ]
        return "\n".join(lines)


class ApiClient:
    """封装 OpenAI 客户端，带重试和代理管理"""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = API_BASE_URL,
        model: str = DEFAULT_MODEL,
    ):
        self.api_key = api_key or get_api_key() or HARDCODED_API_KEY
        self.base_url = base_url
        self.model = model
        self._client: "OpenAI | None" = None
        self._saved_proxy: dict[str, str | None] = {}

    @property
    def client(self) -> "OpenAI":
        if self._client is None:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                max_retries=0,
            )
        return self._client

    def clear_proxy(self):
        """临时清除 SOCKS 代理环境变量"""
        socks_vars = [
            "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
            "ALL_PROXY", "all_proxy",
        ]
        self._saved_proxy = {v: os.environ.pop(v, None) for v in socks_vars}

    def restore_proxy(self):
        """恢复 SOCKS 代理环境变量"""
        for var, val in self._saved_proxy.items():
            if val is not None:
                os.environ[var] = val
        self._saved_proxy.clear()

    def call_with_retry(
        self,
        messages: list[dict],
        max_tokens: int = 8192,
        timeout: int = 180,
        batch_label: str = "",
    ) -> str:
        """带重试的单次 API 调用"""
        kwargs = dict(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        if self.model.startswith("qwen"):
            kwargs["extra_body"] = {"enable_thinking": False}

        last_err = None
        for attempt in range(1, RETRY_COUNT + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except Exception as e:
                last_err = e
                err_str = str(e)
                should_retry = any(
                    code in err_str
                    for code in ("503", "500", "502", "504")
                ) or any(
                    keyword in err_str.lower()
                    for keyword in ("timeout", "temporarily unavailable")
                )
                if not should_retry or attempt == RETRY_COUNT:
                    raise
                delay = RETRY_BASE_DELAY * attempt
                tqdm.write(
                    f"  ⚠️  {batch_label} 第 {attempt} 次失败（{e}），{delay}s 后重试..."
                )
                time.sleep(delay)
        raise RuntimeError("unreachable")


class FrameExtractor:
    """从视频中提取帧（ffmpeg）"""

    def __init__(self, quality: int = 5):
        self.quality = quality

    def get_metadata(self, video_path: str) -> VideoMetadata:
        """获取视频元信息"""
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

        duration = float(
            video_stream.get("duration", info["format"].get("duration", 0))
        )
        width = video_stream.get("width", 0)
        height = video_stream.get("height", 0)
        fps = eval(video_stream.get("r_frame_rate", "0/1"))
        total_frames = int(video_stream.get("nb_frames", 0))
        if total_frames == 0:
            total_frames = int(duration * fps)

        return VideoMetadata(
            path=video_path,
            duration=duration,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
        )

    def extract(
        self,
        video_path: str,
        output_dir: str,
        target_fps: float = 1.0,
        show_progress: bool = True,
    ) -> list[str]:
        """提取帧，返回帧文件路径列表"""
        output_pattern = os.path.join(output_dir, "frame_%04d.jpg")
        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", f"fps={target_fps}",
            "-q:v", str(self.quality),
            "-y",
            output_pattern,
        ]

        meta = self.get_metadata(video_path)
        expected = meta.estimated_extract_count(target_fps)

        process = subprocess.Popen(
            cmd, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        )

        if show_progress:
            pbar = tqdm(
                total=expected,
                desc="🎬 提取帧",
                unit="帧",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]",
            )
        else:
            pbar = None

        last_count = 0
        while process.poll() is None:
            time.sleep(0.5)
            try:
                current = len([
                    f for f in os.listdir(output_dir) if f.endswith(".jpg")
                ])
                if pbar and current > last_count:
                    pbar.update(current - last_count)
                    last_count = current
            except FileNotFoundError:
                pass

        process.wait()
        try:
            final = len([
                f for f in os.listdir(output_dir) if f.endswith(".jpg")
            ])
            if pbar and final > last_count:
                pbar.update(final - last_count)
        except FileNotFoundError:
            pass

        if pbar:
            pbar.close()

        all_files = sorted(os.listdir(output_dir))
        return sorted([
            os.path.join(output_dir, f)
            for f in all_files
            if f.endswith(".jpg")
        ])


class FrameEncoder:
    """帧图片 → base64 编码"""

    @staticmethod
    def encode(frame_path: str) -> str:
        """单帧编码"""
        with open(frame_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    @staticmethod
    def encode_batch(frame_paths: list[str]) -> list[str]:
        """批量编码"""
        results = []
        for fp in frame_paths:
            try:
                results.append(FrameEncoder.encode(fp))
            except Exception:
                results.append("")
        return results

    @staticmethod
    def to_data_url(b64: str) -> str:
        """base64 → data: URL"""
        return f"data:image/jpeg;base64,{b64}"

    @staticmethod
    def build_image_content(b64: str) -> dict:
        """构建单张图片的 API content 块"""
        return {
            "type": "image_url",
            "image_url": {"url": FrameEncoder.to_data_url(b64)},
        }


class PromptManager:
    """提示词管理：加载、模板渲染"""

    def __init__(self, prompt_dir: str | None = None):
        if prompt_dir is None:
            prompt_dir = str(Path(__file__).resolve().parent / "prompts")
        self.prompt_dir = prompt_dir
        self._system_prompt: str = ""
        self._user_template: str = ""
        self._loaded = False

    @property
    def system_prompt(self) -> str:
        if not self._loaded:
            self.load()
        return self._system_prompt

    @property
    def user_template(self) -> str:
        if not self._loaded:
            self.load()
        return self._user_template

    def load(self, filename: str = "prompt.md"):
        """从 markdown 文件加载 System Prompt 和 User Prompt"""
        prompt_path = Path(self.prompt_dir) / filename
        with open(prompt_path, encoding="utf-8") as f:
            content = f.read()

        sections: dict[str, list[str]] = {}
        current_key = None
        for line in content.split("\n"):
            if line.startswith("# "):
                current_key = line[2:].strip()
                sections[current_key] = []
            elif current_key:
                sections[current_key].append(line)

        self._system_prompt = "\n".join(
            sections.get("System Prompt", [])
        ).strip()
        self._user_template = "\n".join(
            sections.get("User Prompt", [])
        ).strip()
        self._loaded = True

    def render_user_prompt(
        self,
        start_frame: int,
        end_frame: int,
        total_frames: int,
    ) -> str:
        """渲染 User Prompt 模板"""
        return self.user_template.format(
            start_frame=start_frame,
            end_frame=end_frame,
            total_frames=total_frames,
        )

    def build_messages(
        self,
        start_frame: int,
        end_frame: int,
        total_frames: int,
        image_b64_list: list[str],
    ) -> list[dict]:
        """构建完整的 messages（system + user with images）"""
        text = self.render_user_prompt(start_frame, end_frame, total_frames)
        user_content: list[dict] = [{"type": "text", "text": text}]
        for b64 in image_b64_list:
            if b64:
                user_content.append(FrameEncoder.build_image_content(b64))
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]


class CodeCleaner:
    """清理 LLM 输出中的非代码内容"""

    @staticmethod
    def clean(text: str) -> str:
        """去除 <think> 块、markdown 围栏、分析描述行"""
        text = re.sub(
            r"<think>.*?</think>", "", text, flags=re.DOTALL
        )
        text = re.sub(
            r"^```(?:python)?\s*\n", "", text, flags=re.MULTILINE
        )
        text = re.sub(r"\n```\s*$", "", text)

        lines = text.split("\n")
        noise_prefixes = (
            "Frame", "第", "Let me", "The user", "I'll", "I can", "Looking",
        )
        while lines and lines[0].strip().startswith(noise_prefixes):
            lines.pop(0)
        return "\n".join(lines).strip()

    @staticmethod
    def clean_batch(parts: list[str]) -> list[str]:
        """批量清理"""
        return [CodeCleaner.clean(p) for p in parts]


class CodeMerger:
    """合并多段代码片段"""

    @staticmethod
    def merge(parts: list[str]) -> str:
        """按顺序合并，跳过重复/被覆盖的段"""
        merged = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if part in merged:
                continue
            if merged and merged.rstrip().endswith(part.rstrip()):
                continue
            if merged:
                merged += "\n\n"
            merged += part
        return merged

    @staticmethod
    def estimate_total_chars(parts: list[str]) -> int:
        """估算合并后总字符数"""
        return sum(len(p) for p in parts)


class BatchProcessor:
    """分批处理帧 → API 调用 → 代码收集"""

    def __init__(
        self,
        api_client: ApiClient,
        prompt_manager: PromptManager,
        batch_size: int = 10,
        max_tokens: int = 8192,
        request_timeout: int = 180,
    ):
        self.api = api_client
        self.prompts = prompt_manager
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout

    def process(
        self,
        frame_paths: list[str],
    ) -> list[str]:
        """处理所有帧，返回各批次代码片段列表"""
        total = len(frame_paths)
        batches: list[list[str]] = []
        for i in range(0, total, self.batch_size):
            batches.append(frame_paths[i : i + self.batch_size])

        code_parts: list[str] = []
        batch_pbar = tqdm(
            total=total,
            desc="🧠 分析帧",
            unit="帧",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )

        for batch_idx, batch in enumerate(batches):
            start = batch_idx * self.batch_size + 1
            end = min((batch_idx + 1) * self.batch_size, total)
            label = f"第 {start}-{end} 帧"

            tqdm.write(f"  📷 {label}: 编码中 ({len(batch)} 帧)...")
            b64_list = FrameEncoder.encode_batch(batch)

            tqdm.write(f"  🔄 {label}: 发送 API 请求...")
            messages = self.prompts.build_messages(
                start_frame=start,
                end_frame=end,
                total_frames=total,
                image_b64_list=b64_list,
            )

            try:
                code_part = self.api.call_with_retry(
                    messages=messages,
                    max_tokens=self.max_tokens,
                    timeout=self.request_timeout,
                    batch_label=label,
                )
                code_parts.append(code_part)
                batch_pbar.update(len(batch))
                tqdm.write(f"  ✅ {label} → {len(code_part)} 字符")
            except Exception as e:
                batch_pbar.update(len(batch))
                tqdm.write(
                    f"  ❌ {label} 请求失败（已重试 {RETRY_COUNT} 次）: {e}"
                )

        batch_pbar.close()
        return code_parts


class ProgressTracker:
    """进度追踪器（非 tqdm 封装）"""

    def __init__(self):
        self._lock = threading.Lock()
        self._total_frames: int = 0
        self._processed_frames: int = 0
        self._start_time: float | None = None

    def start(self, total_frames: int):
        with self._lock:
            self._total_frames = total_frames
            self._processed_frames = 0
            self._start_time = time.time()

    def update(self, frames: int):
        with self._lock:
            self._processed_frames += frames

    @property
    def progress_pct(self) -> float:
        if self._total_frames == 0:
            return 0.0
        return self._processed_frames / self._total_frames * 100

    @property
    def elapsed_seconds(self) -> float:
        if self._start_time is None:
            return 0.0
        return time.time() - self._start_time

    @property
    def estimated_remaining_seconds(self) -> float | None:
        if self._processed_frames == 0:
            return None
        rate = self._processed_frames / self.elapsed_seconds
        remaining = self._total_frames - self._processed_frames
        return remaining / rate if rate > 0 else None

    def summary(self) -> dict:
        return {
            "total": self._total_frames,
            "processed": self._processed_frames,
            "progress_pct": self.progress_pct,
            "elapsed_s": self.elapsed_seconds,
            "eta_s": self.estimated_remaining_seconds,
        }


class CodeWriter:
    """代码文件写入"""

    @staticmethod
    def save(code: str, output_path: str) -> str:
        """保存代码到文件，返回绝对路径"""
        import re
        code = re.sub(r"<think>.*?</think>", "", code, flags=re.DOTALL)
        code = code.strip()
        output_path = os.path.abspath(output_path)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(code)
        return output_path

    @staticmethod
    def save_with_metadata(
        code: str,
        output_path: str,
        metadata: VideoMetadata | None = None,
    ) -> dict:
        """保存代码并返回文件信息"""
        abs_path = CodeWriter.save(code, output_path)
        info = {
            "path": abs_path,
            "char_count": len(code),
            "line_count": len(code.splitlines()),
        }
        if metadata:
            info["source_video"] = metadata.to_dict()
        return info


class VideoProcessor:
    """视频处理流水线：提取帧 → 编码 → API 调用 → 清洗 → 合并 → 保存"""

    def __init__(self, config: ExtractionConfig):
        self.config = config
        self.frame_extractor = FrameExtractor(quality=config.jpeg_quality)
        self.api_client = ApiClient(
            api_key=config.api_key,
            base_url=config.api_base,
            model=config.model,
        )
        self.prompt_manager = PromptManager()
        self.batch_processor = BatchProcessor(
            api_client=self.api_client,
            prompt_manager=self.prompt_manager,
            batch_size=config.batch_size,
            max_tokens=config.max_tokens,
            request_timeout=config.request_timeout,
        )
        self.progress = ProgressTracker()

    def run(self, video_path: str) -> str:
        """执行完整流水线，返回提取的代码"""
        # 1. 获取元信息
        meta = self.frame_extractor.get_metadata(video_path)

        # 2. 提取帧
        if self.config.frames_dir:
            frame_dir = self.config.frames_dir
            os.makedirs(frame_dir, exist_ok=True)
        else:
            frame_dir = tempfile.mkdtemp(prefix="video2code_")

        frame_files = self.frame_extractor.extract(
            video_path=video_path,
            output_dir=frame_dir,
            target_fps=self.config.target_fps,
            show_progress=True,
        )

        # 3. 处理帧 → 代码
        self.api_client.clear_proxy()
        try:
            self.progress.start(len(frame_files))
            code_parts = self.batch_processor.process(frame_files)
        finally:
            self.api_client.restore_proxy()

        # 4. 清洗 & 合并
        cleaned = CodeCleaner.clean_batch(code_parts)
        merged = CodeMerger.merge(cleaned)

        # 5. 环境 & 保存
        if not self.config.keep_frames and not self.config.frames_dir:
            import shutil
            shutil.rmtree(frame_dir, ignore_errors=True)

        if not merged:
            return ""

        CodeWriter.save(merged, self.config.output_path)
        return merged

    def run_with_cleanup(self, video_path: str) -> str:
        """运行流水线，失败时确保临时目录被清理"""
        if self.config.frames_dir:
            frame_dir = self.config.frames_dir
            os.makedirs(frame_dir, exist_ok=True)
        else:
            frame_dir = tempfile.mkdtemp(prefix="video2code_")

        try:
            frame_files = self.frame_extractor.extract(
                video_path=video_path,
                output_dir=frame_dir,
                target_fps=self.config.target_fps,
                show_progress=True,
            )
            if not frame_files:
                return ""

            self.api_client.clear_proxy()
            try:
                self.progress.start(len(frame_files))
                code_parts = self.batch_processor.process(frame_files)
            finally:
                self.api_client.restore_proxy()

            cleaned = CodeCleaner.clean_batch(code_parts)
            merged = CodeMerger.merge(cleaned)

            if merged:
                CodeWriter.save(merged, self.config.output_path)
            return merged

        finally:
            if not self.config.keep_frames and not self.config.frames_dir:
                import shutil
                shutil.rmtree(frame_dir, ignore_errors=True)

def check_ffmpeg() -> bool:
    """检查 ffmpeg 是否可用"""
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def get_api_key() -> str:
    """从环境变量获取 API Key，优先 OPENCODE_GO_API_KEY 再 OPENCODE_API_KEY"""
    for env_var in ["OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"]:
        key = os.environ.get(env_var)
        if key:
            return key
    return ""


def get_video_info(video_path: str) -> dict:
    """获取视频元信息（时长、分辨率、帧率、总帧数）"""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", video_path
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

    return {
        "duration": duration,
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
    }


def extract_frames(
    video_path: str,
    output_dir: str,
    fps: float = 1.0,
    quality: int = 2,
    pbar: bool = True,
) -> list[str]:
    """
    使用 ffmpeg 从视频中提取帧

    性能提示: quality=2 是最高质量，但很慢；设为 5~8 可大幅提速且画质基本无损。
    """
    output_pattern = os.path.join(output_dir, "frame_%04d.jpg")
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"fps={fps}",
        "-q:v", str(quality),
        "-y",
        output_pattern,
    ]

    video_info = get_video_info(video_path)
    expected_frames = int(video_info["duration"] * fps)

    process = subprocess.Popen(
        cmd,
        stderr=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )

    # ── 轮询输出目录中的 .jpg 文件数作为进度 ──
    if pbar:
        pbar_obj = tqdm(
            total=expected_frames,
            desc="🎬 提取帧",
            unit="帧",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]",
        )
    else:
        pbar_obj = None

    last_count = 0
    while process.poll() is None:
        time.sleep(0.5)
        try:
            current = len([f for f in os.listdir(output_dir) if f.endswith(".jpg")])
            if pbar_obj and current > last_count:
                pbar_obj.update(current - last_count)
                last_count = current
        except FileNotFoundError:
            pass

    # ffmpeg 完成，做最后一次更新
    process.wait()
    try:
        final = len([f for f in os.listdir(output_dir) if f.endswith(".jpg")])
        if pbar_obj and final > last_count:
            pbar_obj.update(final - last_count)
    except FileNotFoundError:
        pass

    if pbar_obj:
        pbar_obj.close()

    # 收集生成的帧文件
    all_files = sorted(os.listdir(output_dir))
    frame_files = sorted(
        [os.path.join(output_dir, f) for f in all_files if f.endswith(".jpg")]
    )

    return frame_files


def encode_frame(frame_path: str) -> str:
    """将帧编码为 base64"""
    with open(frame_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _load_prompts():
    """从 prompt.md 加载 system prompt 和 user prompt 模板"""
    prompt_path = Path(__file__).resolve().parent / "prompts" / "prompt.md"
    with open(prompt_path, encoding="utf-8") as f:
        content = f.read()

    sections = {}
    current_key = None
    for line in content.split("\n"):
        if line.startswith("# "):
            current_key = line[2:].strip()
            sections[current_key] = []
        elif current_key:
            sections[current_key].append(line)

    system_prompt = "\n".join(sections.get("System Prompt", [])).strip()
    user_template = "\n".join(sections.get("User Prompt", [])).strip()
    return system_prompt, user_template


def _call_api(client, model, messages, max_tokens, timeout):
    """单次 API 调用，直接抛出异常"""
    kwargs = dict(model=model, messages=messages, max_tokens=max_tokens, timeout=timeout)
    if model.startswith("qwen"):
        kwargs["extra_body"] = {"enable_thinking": False}
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def _call_api_with_retry(client, model, messages, max_tokens, timeout, batch_label):
    """带重试的 API 调用，503/5xx 自动重试"""
    last_err = None
    for attempt in range(1, RETRY_COUNT + 1):
        try:
            return _call_api(client, model, messages, max_tokens, timeout)
        except Exception as e:
            last_err = e
            err_str = str(e)
            should_retry = (
                "503" in err_str
                or "500" in err_str
                or "502" in err_str
                or "504" in err_str
                or "timeout" in err_str.lower()
                or "temporarily unavailable" in err_str.lower()
            )
            if not should_retry or attempt == RETRY_COUNT:
                raise
            delay = RETRY_BASE_DELAY * attempt
            tqdm.write(f"  ⚠️  {batch_label} 第 {attempt} 次失败（{e}），{delay}s 后重试...")
            time.sleep(delay)
    raise RuntimeError("unreachable")  # should never get here


def extract_code_from_frames(
    frame_paths: list[str],
    model: str = DEFAULT_MODEL,
    api_key: str = "",
    base_url: str = API_BASE_URL,
    batch_size: int = 10,
    max_tokens: int = 8192,
    request_timeout: int = 180,
) -> str:
    """将帧发送给视觉模型，提取代码"""
    if not api_key:
        api_key = get_api_key()
    if not api_key:
        print("❌ 未找到 API Key，请设置 OPENCODE_GO_API_KEY 或 OPENCODE_API_KEY")
        sys.exit(1)

    # 临时清除 SOCKS 代理
    _socks_vars = ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"]
    _saved = {v: os.environ.pop(v, None) for v in _socks_vars}

    client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0)

    system_prompt, user_template = _load_prompts()

    total_frames = len(frame_paths)

    # 分批
    batches = []
    for i in range(0, total_frames, batch_size):
        batches.append(frame_paths[i: i + batch_size])

    all_code_parts = []
    batch_pbar = tqdm(
        total=total_frames,
        desc="🧠 分析帧",
        unit="帧",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
    )

    for batch_idx, batch in enumerate(batches):
        start_frame = batch_idx * batch_size + 1
        end_frame = min((batch_idx + 1) * batch_size, total_frames)
        batch_label = f"第 {start_frame}-{end_frame} 帧"

        # 编码帧
        tqdm.write(f"  📷 {batch_label}: 编码中 ({len(batch)} 帧)...")
        user_content = [
            {
                "type": "text",
                "text": user_template.format(
                    start_frame=start_frame, end_frame=end_frame, total_frames=total_frames
                ),
            }
        ]
        for frame_path in batch:
            try:
                img_b64 = encode_frame(frame_path)
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                })
            except Exception as e:
                tqdm.write(f"  ⚠️  编码失败 {frame_path}: {e}")

        # API 调用（带重试）
        tqdm.write(f"  🔄 {batch_label}: 发送 API 请求...")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        try:
            code_part = _call_api_with_retry(
                client, model, messages, max_tokens, request_timeout, batch_label
            )
            all_code_parts.append(code_part)
            batch_pbar.update(len(batch))
            tqdm.write(f"  ✅ {batch_label} → {len(code_part)} 字符")
        except Exception as e:
            batch_pbar.update(len(batch))
            tqdm.write(f"  ❌ {batch_label} 请求失败（已重试 {RETRY_COUNT} 次）: {e}")

    batch_pbar.close()

    # ── 恢复 SOCKS 代理 ──
    for var, val in _saved.items():
        if val is not None:
            os.environ[var] = val

    # ── 合并代码 ──
    if not all_code_parts:
        print("⚠️ 未能从视频中提取到任何代码")
        return ""

    # 清理每段输出：去除 <think> 块、markdown 包裹
    cleaned_parts = [_clean_code(part) for part in all_code_parts]

    # 按批次顺序合并，跳过已被前面覆盖的重复段
    merged = ""
    for part in cleaned_parts:
        part = part.strip()
        if not part:
            continue
        if part in merged:
            continue
        if merged and merged.rstrip().endswith(part.rstrip()):
            continue
        if merged:
            merged += "\n\n"
        merged += part

    if not merged:
        print("⚠️ 清理后无有效代码")
        return ""

    return merged


def _clean_code(text: str) -> str:
    """去除 LLM 输出中残留的非代码内容：<think> 块、markdown 代码围栏"""
    # 去除 <think>...</think> 块（含多行）
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # 去除 markdown 代码围栏 ```python / ```
    text = re.sub(r"^```(?:python)?\s*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n```\s*$", "", text)
    # 去除开头的分析描述行（以 "Frame" 或 "第" 开头且不含代码特征的行）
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
    return "\n".join(lines).strip()








    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"\n📄 代码已保存到: {output_path}")
    print(f"   总字符数: {len(code)}")


# ── 主函数 ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="从视频中提取代码（通过视觉模型）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s demo.mp4
  %(prog)s demo.mp4 -o code.py
  %(prog)s demo.mp4 --model minimax-m3 --fps 2
  %(prog)s demo.mp4 --api-key sk-xxx --keep-frames
        """,
    )
    parser.add_argument("video", help="视频文件路径")
    parser.add_argument("-o", "--output", default="extracted_code.py", help="输出代码文件路径")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"视觉模型 (默认: {DEFAULT_MODEL})")
    parser.add_argument("--fps", type=float, default=1.0, help="每秒提取帧数 (默认: 1.0)")
    parser.add_argument("--batch-size", type=int, default=10, help="每批处理的帧数 (默认: 10)")
    parser.add_argument("--max-tokens", type=int, default=8192, help="最大输出 token 数 (默认: 8192)")
    parser.add_argument("--api-key", help="API Key (默认从 OPENCODE_GO_API_KEY / OPENCODE_API_KEY 读取)")
    parser.add_argument("--api-base", default=API_BASE_URL, help=f"API 地址 (默认: {API_BASE_URL})")
    parser.add_argument("--keep-frames", action="store_true", help="保留提取的帧图片")
    parser.add_argument("--frames-dir", help="帧图片保存目录（不指定则使用临时目录）")
    parser.add_argument("--timeout", type=int, default=180, help="单次 API 请求超时秒数 (默认: 180)")
    parser.add_argument("--quality", type=int, default=5, help="帧 JPEG 质量 2-31，越小越高质但越慢 (默认: 5)")

    args = parser.parse_args()

    if not check_ffmpeg():
        print("❌ 未找到 ffmpeg，请先安装: sudo apt install ffmpeg")
        sys.exit(1)

    video_path = os.path.abspath(args.video)
    if not os.path.isfile(video_path):
        print(f"❌ 视频文件不存在: {video_path}")
        sys.exit(1)

    api_key = args.api_key or get_api_key() or HARDCODED_API_KEY
    if not api_key:
        print(
            "❌ 未提供 API Key。请通过 --api-key 参数或设置环境变量:\n"
            "   export OPENCODE_GO_API_KEY=sk-xxx\n"
            "   export OPENCODE_API_KEY=sk-xxx"
        )
        sys.exit(1)

    video_info = get_video_info(video_path)
    print(f"\n{'='*50}")
    print(f"🎥 视频信息")
    print(f"{'='*50}")
    print(f"   路径: {video_path}")
    print(f"   时长: {video_info['duration']:.1f} 秒")
    print(f"   分辨率: {video_info['width']}x{video_info['height']}")
    print(f"   帧率: {video_info['fps']:.1f} fps")
    print(f"   总帧数: {video_info['total_frames']}")
    print(f"\n⚙️  配置")
    print(f"   模型: {args.model}")
    print(f"   提取帧率: {args.fps} fps")
    print(f"   每批帧数: {args.batch_size}")
    print(f"   JPEG 质量: {args.quality}")
    print(f"   输出文件: {os.path.abspath(args.output)}")
    print(f"{'='*50}\n")

    if args.frames_dir:
        frame_dir = args.frames_dir
        os.makedirs(frame_dir, exist_ok=True)
    else:
        frame_dir = tempfile.mkdtemp(prefix="video2code_")

    try:
        print("⏳ 正在提取视频帧...")
        frame_files = extract_frames(
            video_path=video_path,
            output_dir=frame_dir,
            fps=args.fps,
            quality=args.quality,
            pbar=True,
        )
        print(f"   ✅ 共提取 {len(frame_files)} 帧\n")

        if not frame_files:
            print("❌ 未能提取任何帧")
            sys.exit(1)

        print("⏳ 正在使用 AI 模型分析帧并提取代码...")
        code = extract_code_from_frames(
            frame_paths=frame_files,
            model=args.model,
            api_key=api_key,
            base_url=args.api_base,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            request_timeout=args.timeout,
        )

        if code:
            save_code(code, args.output)
        else:
            print("\n⚠️  未提取到代码")

    finally:
        if not args.keep_frames and not args.frames_dir:
            import shutil
            shutil.rmtree(frame_dir, ignore_errors=True)
            print("   🧹 临时帧文件已清理")
        elif args.keep_frames:
            print(f"   📂 帧文件保留在: {frame_dir}")


if __name__ == "__main__":
    main()


# python video2code.py video_demoired.mp4 -o extracted_code.py --fps 0.5 --batch-size 5 --timeout 600 --model minimax-m3
