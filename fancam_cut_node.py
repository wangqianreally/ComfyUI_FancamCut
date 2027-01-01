import os
import shutil
import subprocess
import tempfile
import time
import numpy as np
import cv2
import torch
from scipy.ndimage import gaussian_filter1d, median_filter
import folder_paths
from comfy.utils import ProgressBar
from server import PromptServer
from aiohttp import web

try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None

try:
    from comfy_api.input_impl import VideoFromFile
except ImportError:
    VideoFromFile = None

_FACE_APP_CACHE = None
_NVENC_AVAILABLE_CACHE = None

_MP4_COPY_AUDIO_CODECS = {"aac", "mp3", "alac", "ac3", "eac3"}


@PromptServer.instance.routes.post("/fancamcut/select_video")
async def select_local_video(request):
    def open_dialog():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            file_path = filedialog.askopenfilename(
                title="选择要裁切的视频文件（支持 4GB+ 大视频直读）",
                filetypes=[
                    ("视频文件", "*.mp4 *.mkv *.mov *.avi *.ts *.webm *.flv *.m4v"),
                    ("所有文件", "*.*")
                ]
            )
            root.destroy()
            return file_path or ""
        except Exception as e:
            return f"ERROR:{e}"

    loop = request.app.loop
    selected = await loop.run_in_executor(None, open_dialog)
    if selected.startswith("ERROR:"):
        return web.json_response({"status": "error", "message": selected[6:]}, status=500)
    return web.json_response({"status": "ok", "path": os.path.normpath(selected) if selected else ""})


def resolve_ffmpeg_bin():
    win_default = r"C:\ffmpeg\bin\ffmpeg.EXE"
    if os.path.exists(win_default):
        return win_default
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError("未检测到 ffmpeg，请先安装 ffmpeg 并将其加入系统 PATH。")


def resolve_ffprobe_bin(ffmpeg_bin):
    ffmpeg_dir = os.path.dirname(ffmpeg_bin)
    if ffmpeg_dir:
        for name in ("ffprobe.EXE", "ffprobe.exe", "ffprobe"):
            candidate = os.path.join(ffmpeg_dir, name)
            if os.path.exists(candidate):
                return candidate
    return shutil.which("ffprobe")


def is_nvenc_available(ffmpeg_bin):
    global _NVENC_AVAILABLE_CACHE
    if _NVENC_AVAILABLE_CACHE is not None:
        return _NVENC_AVAILABLE_CACHE
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        _NVENC_AVAILABLE_CACHE = (res.returncode == 0 and "h264_nvenc" in res.stdout)
    except Exception:
        _NVENC_AVAILABLE_CACHE = False
    return _NVENC_AVAILABLE_CACHE


def choose_audio_codec_args(ffprobe_bin, video_path):
    if not ffprobe_bin:
        return ["-c:a", "aac", "-b:a", "192k"], "aac (未检测到 ffprobe，自动转码兼容 MP4)"
    try:
        res = subprocess.run(
            [
                ffprobe_bin,
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_name",
                "-of", "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        codec = res.stdout.strip().splitlines()[0].strip().lower() if res.stdout.strip() else ""
        if not codec:
            return ["-c:a", "copy"], "none (无音轨)"
        if codec in _MP4_COPY_AUDIO_CODECS:
            return ["-c:a", "copy"], f"copy ({codec})"
        return ["-c:a", "aac", "-b:a", "192k"], f"aac ({codec} -> aac 兼容 MP4)"
    except Exception:
        return ["-c:a", "aac", "-b:a", "192k"], "aac (探测失败，自动转码兼容 MP4)"


def get_face_analyzer():
    global _FACE_APP_CACHE
    if _FACE_APP_CACHE is not None:
        return _FACE_APP_CACHE
    if FaceAnalysis is None:
        raise RuntimeError("未检测到 insightface 库，请先安装 insightface 与 onnxruntime-gpu。")

    possible_roots = [
        os.path.join(folder_paths.models_dir, "insightface"),
        os.path.expanduser("~/.insightface")
    ]
    model_root = possible_roots[1]
    for r in possible_roots:
        if os.path.exists(os.path.join(r, "models", "buffalo_l")):
            model_root = r
            break

    app = FaceAnalysis(
        name="buffalo_l",
        root=model_root,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    _FACE_APP_CACHE = app
    return app


def extract_video_filepath(video_input, fallback_path):
    if video_input is not None:
        for attr in ("_VideoFromFile__file", "_file", "file", "path", "video_path"):
            val = getattr(video_input, attr, None)
            if isinstance(val, str) and os.path.exists(val):
                return val
        if hasattr(video_input, "get_stream_source"):
            try:
                src = video_input.get_stream_source()
                if isinstance(src, str) and os.path.exists(src):
                    return src
            except Exception:
                pass
        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        temp_file = os.path.join(temp_dir, f"fancam_input_{id(video_input)}.mp4")
        if hasattr(video_input, "save_to"):
            video_input.save_to(temp_file)
            if os.path.exists(temp_file):
                return temp_file

    clean_path = fallback_path.strip().strip('"').strip("'")
    if clean_path and os.path.exists(clean_path):
        return clean_path

    raise FileNotFoundError(
        "未找到有效视频！请点击节点上的【📂 浏览选择本地视频】按钮，或连接左侧【加载视频】节点。"
    )


def apply_gimbal_stabilization(cx, cy, crop_w, crop_h, fps, mode, smooth_strength):
    """
    针对手持饭拍的多级防抖稳定算法：
    1. 中值滤波剔除单帧误检毛刺
    2. 虚拟云台死区（Deadzone）过滤手部高频微抖
    3. 双向高斯低通滤波实现电影级丝滑推拉运镜
    """
    if mode == "关闭 (仅基础平滑)":
        sx = gaussian_filter1d(cx, sigma=smooth_strength, mode="nearest")
        sy = gaussian_filter1d(cy, sigma=smooth_strength, mode="nearest")
        return sx, sy

    # 第一步：中值滤波消除瞬间识别跳变（约 0.25 秒窗口）
    win_size = max(3, int(fps * 0.25) | 1)
    cx_clean = median_filter(cx, size=win_size, mode="nearest")
    cy_clean = median_filter(cy, size=win_size, mode="nearest")

    # 根据防抖模式设定虚拟云台死区半径与平滑倍率
    if mode == "强力防抖 (手持剧烈晃动/长焦远拍)":
        deadzone_x = crop_w * 0.06   # 水平 6% 死区，过滤剧烈手抖
        deadzone_y = crop_h * 0.05   # 垂直 5% 死区，彻底稳住上下点头晃动
        sigma = smooth_strength * 1.8
    else:  # "标准防抖 (推荐·日常手持跟拍)"
        deadzone_x = crop_w * 0.035  # 水平 3.5% 死区
        deadzone_y = crop_h * 0.03   # 垂直 3% 死区
        sigma = smooth_strength * 1.2

    # 第二步：虚拟云台死区锁定（人物在死区内微动时镜头绝对静止）
    gimbal_x = np.empty_like(cx_clean)
    gimbal_y = np.empty_like(cy_clean)
    curr_x, curr_y = cx_clean[0], cy_clean[0]
    gimbal_x[0], gimbal_y[0] = curr_x, curr_y

    for i in range(1, len(cx_clean)):
        dx = cx_clean[i] - curr_x
        dy = cy_clean[i] - curr_y

        if abs(dx) > deadzone_x:
            curr_x += (dx - np.sign(dx) * deadzone_x) * 0.35
        if abs(dy) > deadzone_y:
            curr_y += (dy - np.sign(dy) * deadzone_y) * 0.35

        gimbal_x[i] = curr_x
        gimbal_y[i] = curr_y

    # 第三步：双向零相位高斯滤波，消除起停顿挫感
    sx = gaussian_filter1d(gimbal_x, sigma=max(1, sigma), mode="nearest")
    sy = gaussian_filter1d(gimbal_y, sigma=max(1, sigma * 1.15), mode="nearest")
    return sx, sy


def _read_stderr_tail(log_path, max_chars=1200):
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return content[-max_chars:].strip()
    except Exception:
        return ""


class FancamAutoCutLargeVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "目标人脸图像": ("IMAGE",),
                "裁切纵横比": ([
                    "9:16 (抖音/Shorts竖屏)",
                    "3:4 (小红书/写真竖屏)",
                    "4:5 (Instagram竖屏)",
                    "1:1 (正方形)",
                    "16:9 (横屏特写)"
                ], {"default": "9:16 (抖音/Shorts竖屏)"}),
                "防抖稳定模式": ([
                    "标准防抖 (推荐·日常手持跟拍)",
                    "强力防抖 (手持剧烈晃动/长焦远拍)",
                    "关闭 (仅基础平滑)"
                ], {"default": "标准防抖 (推荐·日常手持跟拍)"}),
                "特写放大比例": ("FLOAT", {
                    "default": 0.90,
                    "min": 0.4,
                    "max": 1.0,
                    "step": 0.05,
                    "display": "slider"
                }),
                "头顶留白比例": ("FLOAT", {
                    "default": 0.28,
                    "min": 0.15,
                    "max": 0.50,
                    "step": 0.02,
                    "display": "slider"
                }),
                "运镜平滑度": ("INT", {
                    "default": 25,
                    "min": 1,
                    "max": 120,
                    "step": 1
                }),
                "跳帧检测间隔": ("INT", {
                    "default": 3,
                    "min": 1,
                    "max": 15,
                    "step": 1
                }),
                "人脸相似度阈值": ("FLOAT", {
                    "default": 0.35,
                    "min": 0.15,
                    "max": 0.80,
                    "step": 0.05
                }),
                "开启显卡硬件编码": ("BOOLEAN", {"default": True}),
                "本地视频路径_直读": ("STRING", {
                    "default": "",
                    "multiline": False
                }),
            },
            "optional": {
                "视频": ("VIDEO",),
            }
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("视频", "输出文件路径")
    FUNCTION = "process_video"
    CATEGORY = "FancamCut/视频裁切"

    def parse_aspect_ratio(self, ratio_str):
        code = ratio_str.split(" ")[0]
        w_r, h_r = map(int, code.split(":"))
        return w_r / h_r

    def compute_crop_size(self, src_w, src_h, target_ratio, zoom_scale):
        if src_w / src_h > target_ratio:
            base_h = src_h
            base_w = src_h * target_ratio
        else:
            base_w = src_w
            base_h = src_w / target_ratio

        crop_w = int(base_w * zoom_scale)
        crop_h = int(base_h * zoom_scale)

        crop_w = crop_w - (crop_w % 2)
        crop_h = crop_h - (crop_h % 2)
        return max(64, crop_w), max(64, crop_h)

    def _encode_cropped_video(
        self,
        ffmpeg_bin,
        video_path,
        out_path,
        crop_x1,
        crop_y1,
        crop_w,
        crop_h,
        fps,
        actual_frames,
        v_codec,
        audio_args,
        pbar,
        progress_base,
    ):
        ffmpeg_cmd = [
            ffmpeg_bin,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{crop_w}x{crop_h}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "-",
            "-i", video_path,
            "-map", "0:v:0",
            "-map", "1:a:0?",
            *v_codec,
            "-pix_fmt", "yuv420p",
            *audio_args,
            "-movflags", "+faststart",
            "-shortest",
            out_path
        ]

        stderr_file = tempfile.NamedTemporaryFile(mode="w+", suffix=".log", delete=False)
        stderr_path = stderr_file.name
        proc = None
        cap = None
        broken_pipe = False
        idx = 0

        try:
            proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"无法打开视频文件: {video_path}")

            while idx < actual_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                x1 = int(crop_x1[idx])
                y1 = int(crop_y1[idx])
                cropped = np.ascontiguousarray(frame[y1:y1 + crop_h, x1:x1 + crop_w])
                try:
                    proc.stdin.write(cropped.tobytes())
                except BrokenPipeError:
                    broken_pipe = True
                    break
                idx += 1
                if idx % 10 == 0:
                    pbar.update_absolute(progress_base + idx)
        except BaseException:
            if proc is not None and proc.poll() is None:
                proc.kill()
            raise
        finally:
            if cap is not None:
                cap.release()
            if proc is not None:
                if proc.stdin and not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                proc.wait()
            stderr_file.close()

        stderr_tail = _read_stderr_tail(stderr_path)
        try:
            os.remove(stderr_path)
        except OSError:
            pass

        returncode = proc.returncode if proc is not None else -1
        return returncode, broken_pipe, stderr_tail

    def process_video(
        self,
        目标人脸图像,
        裁切纵横比,
        防抖稳定模式,
        特写放大比例,
        头顶留白比例,
        运镜平滑度,
        跳帧检测间隔,
        人脸相似度阈值,
        开启显卡硬件编码,
        本地视频路径_直读,
        视频=None
    ):
        video_path = extract_video_filepath(视频, 本地视频路径_直读)
        ffmpeg_bin = resolve_ffmpeg_bin()
        ffprobe_bin = resolve_ffprobe_bin(ffmpeg_bin)
        app = get_face_analyzer()

        ref_img_np = (目标人脸图像[0].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        ref_img_bgr = cv2.cvtColor(ref_img_np, cv2.COLOR_RGB2BGR)
        ref_faces = app.get(ref_img_bgr)
        if not ref_faces:
            raise ValueError("在【目标人脸图像】中未检测到清晰人脸，请更换正面清晰照片。")

        ref_face = max(ref_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        target_emb = ref_face.normed_embedding

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")

        try:
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

            target_ratio = self.parse_aspect_ratio(裁切纵横比)
            crop_w, crop_h = self.compute_crop_size(src_w, src_h, target_ratio, 特写放大比例)

            print(f"[FancamCut] 1/2 正在扫描人脸轨迹 | {src_w}x{src_h} -> {crop_w}x{crop_h} | 防抖模式: {防抖稳定模式}")
            pbar = ProgressBar(total_frames * 2)

            raw_cx = np.full(total_frames, np.nan, dtype=np.float64)
            raw_cy = np.full(total_frames, np.nan, dtype=np.float64)

            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx < total_frames and frame_idx % 跳帧检测间隔 == 0:
                    det_scale = 1.0
                    if max(src_w, src_h) > 1280:
                        det_scale = 1280.0 / max(src_w, src_h)
                        det_frame = cv2.resize(frame, (0, 0), fx=det_scale, fy=det_scale)
                    else:
                        det_frame = frame

                    faces = app.get(det_frame)
                    best_sim = -1.0
                    best_face = None
                    for f in faces:
                        sim = float(np.dot(target_emb, f.normed_embedding))
                        if sim > best_sim:
                            best_sim = sim
                            best_face = f

                    if best_face is not None and best_sim >= 人脸相似度阈值:
                        x1, y1, x2, y2 = best_face.bbox / det_scale
                        raw_cx[frame_idx] = (x1 + x2) * 0.5
                        raw_cy[frame_idx] = (y1 + y2) * 0.5

                frame_idx += 1
                if frame_idx % 10 == 0:
                    pbar.update_absolute(frame_idx)
        finally:
            cap.release()

        actual_frames = frame_idx
        if actual_frames == 0:
            raise RuntimeError(f"未能从视频中读取到任何帧: {video_path}")

        raw_cx = raw_cx[:actual_frames]
        raw_cy = raw_cy[:actual_frames]

        valid_mask = ~np.isnan(raw_cx)
        if not np.any(valid_mask):
            print("[FancamCut] 警告：全片未匹配到目标人脸，将按画面正中心裁切。")
            smooth_cx = np.full(actual_frames, src_w * 0.5)
            smooth_cy = np.full(actual_frames, src_h * 0.5)
        else:
            indices = np.arange(actual_frames)
            interp_cx = np.interp(indices, indices[valid_mask], raw_cx[valid_mask])
            interp_cy = np.interp(indices, indices[valid_mask], raw_cy[valid_mask])

            target_center_x = interp_cx
            target_center_y = interp_cy + crop_h * (0.5 - 头顶留白比例)

            smooth_cx, smooth_cy = apply_gimbal_stabilization(
                target_center_x, target_center_y,
                crop_w, crop_h, fps,
                防抖稳定模式, 运镜平滑度
            )

        half_w = crop_w * 0.5
        half_h = crop_h * 0.5
        crop_x1 = np.clip(smooth_cx - half_w, 0, src_w - crop_w).astype(np.int32)
        crop_y1 = np.clip(smooth_cy - half_h, 0, src_h - crop_h).astype(np.int32)

        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        ratio_tag = 裁切纵横比.split(" ")[0].replace(":", "x")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(temp_dir, f"fancam_{base_name}_{ratio_tag}_{timestamp}.mp4")

        nvenc_codec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18"]
        cpu_codec = ["-c:v", "libx264", "-crf", "18", "-preset", "fast"]

        use_nvenc = bool(开启显卡硬件编码) and is_nvenc_available(ffmpeg_bin)
        if 开启显卡硬件编码 and not use_nvenc:
            print("[FancamCut] 当前 FFmpeg 环境不支持 h264_nvenc，已自动回退到 libx264 软编码。")

        audio_args, audio_desc = choose_audio_codec_args(ffprobe_bin, video_path)
        print(
            f"[FancamCut] 2/2 正在流式裁切并合成原声视频 | "
            f"视频编码: {'h264_nvenc' if use_nvenc else 'libx264'} | 音频: {audio_desc}"
        )

        returncode, broken_pipe, stderr_tail = self._encode_cropped_video(
            ffmpeg_bin=ffmpeg_bin,
            video_path=video_path,
            out_path=out_path,
            crop_x1=crop_x1,
            crop_y1=crop_y1,
            crop_w=crop_w,
            crop_h=crop_h,
            fps=fps,
            actual_frames=actual_frames,
            v_codec=nvenc_codec if use_nvenc else cpu_codec,
            audio_args=audio_args,
            pbar=pbar,
            progress_base=total_frames,
        )

        if returncode != 0 and use_nvenc:
            print("[FancamCut] 警告：h264_nvenc 编码失败，正在自动回退到 libx264 重试...")
            returncode, broken_pipe, stderr_tail = self._encode_cropped_video(
                ffmpeg_bin=ffmpeg_bin,
                video_path=video_path,
                out_path=out_path,
                crop_x1=crop_x1,
                crop_y1=crop_y1,
                crop_w=crop_w,
                crop_h=crop_h,
                fps=fps,
                actual_frames=actual_frames,
                v_codec=cpu_codec,
                audio_args=audio_args,
                pbar=pbar,
                progress_base=total_frames,
            )

        pbar.update_absolute(total_frames * 2)

        if returncode != 0:
            if os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass
            pipe_hint = "（写入管道提前断开）" if broken_pipe else ""
            detail = f"\nFFmpeg 日志:\n{stderr_tail}" if stderr_tail else ""
            raise RuntimeError(f"FFmpeg 编码失败{pipe_hint}，返回码: {returncode}{detail}")

        print(f"[FancamCut] 裁切与防抖完成！输出文件: {out_path}")

        if VideoFromFile is not None:
            video_obj = VideoFromFile(out_path)
        else:
            video_obj = out_path

        return (video_obj, out_path)


NODE_CLASS_MAPPINGS = {
    "FancamAutoCutLargeVideo": FancamAutoCutLargeVideo
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FancamAutoCutLargeVideo": "🎬 FancamCut 特定人脸自动跟踪裁切 (支持4G大视频)"
}
