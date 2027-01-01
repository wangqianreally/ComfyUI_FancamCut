# ComfyUI_FancamCut

[中文](#中文说明) | [English](#english)

---

## 中文说明

面向手持饭拍与 4GB+ 大视频的 ComfyUI 自动人脸跟踪裁切节点（`🎬 FancamCut 特定人脸自动跟踪裁切 (支持4G大视频)`，节点类名 `FancamAutoCutLargeVideo`）。采用两遍流式读取与 FFmpeg 管道直写方案，避免将整段视频载入内存或经由浏览器上传。

### 核心特性
- **4GB+ 大视频直读**：点击节点上的 `📂 浏览选择本地视频 (支持4G+大视频直读)` 按钮调用本地文件窗口，或直接连接上游 `VIDEO` 输入。
- **特定目标人脸锁定**：基于 InsightFace `buffalo_l` 提取参考图人脸特征，按余弦相似度匹配并插值补全漏检帧。
- **三级防抖运镜**：结合约 0.25 秒窗口中值滤波、虚拟云台死区锁定与零相位高斯平滑，抑制手持微抖与单帧跳变。
- **智能编码与音轨兼容**：自动检测 `h264_nvenc`，不支持或失败时回退至 `libx264`；`aac`、`mp3`、`alac`、`ac3`、`eac3` 音轨直接无损 `copy`，其他封装音轨自动转码为 `aac`（`192k`）。

### 环境要求与安装
1. 确保系统已安装 `ffmpeg`（建议同时包含 `ffprobe`）并加入 `PATH`；Windows 下也会优先检测 `C:\ffmpeg\bin\ffmpeg.EXE`。
2. 克隆仓库到 ComfyUI 的 `custom_nodes` 目录：
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com
