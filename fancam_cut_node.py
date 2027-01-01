import os
import subprocess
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
                pbar.update(10)

        cap.release()
        actual_frames = frame_idx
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
        out_path = os.path.join(temp_dir, f"fancam_{base_name}_{ratio_tag}.mp4")

        ffmpeg_bin = r"C:\ffmpeg\bin\ffmpeg.EXE" if os.path.exists(r"C:\ffmpeg\bin\ffmpeg.EXE") else "ffmpeg"
        v_codec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18"] if 开启显卡硬件编码 else ["-c:v", "libx264", "-crf", "18", "-preset", "fast"]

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
            "-c:a", "copy",
            "-shortest",
            out_path
        ]

        print(f"[FancamCut] 2/2 正在流式裁切并合成原声视频...")
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

        cap = cv2.VideoCapture(video_path)
        idx = 0
        try:
            while idx < actual_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                x1 = crop_x1[idx]
                y1 = crop_y1[idx]
                cropped = frame[y1:y1 + crop_h, x1:x1 + crop_w]
                proc.stdin.write(cropped.tobytes())
                idx += 1
                if idx % 10 == 0:
                    pbar.update(10)
        finally:
            cap.release()
            if proc.stdin:
                proc.stdin.close()
            proc.wait()

        pbar.update_absolute(total_frames * 2)

        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg 编码失败，返回码: {proc.returncode}")

        print(f"[FancamCut] 裁切与防抖完成！")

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
