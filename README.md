# Meeting Transcript Skill

将中文会议录音自动转成带说话人标签的文字稿。基于 WhisperX + WeSpeaker，支持 GPU 加速、长时间音频、说话人自动聚类。

Claude Code 技能，可直接通过 `/meeting-transcript` 调用。

## 功能

- **中文优化** — 使用 Whisper `large-v3` 模型，中文识别 SOTA
- **长音频支持** — 3.5 小时录音约 10-15 分钟完成转录（RTX 4070 Ti SUPER）
- **说话人分离** — 基于 WeSpeaker 声纹嵌入 + 层次聚类，自动标注说话人
- **多格式输出** — 说话人标记文本、HTML、纯文本、SRT 字幕、JSON
- **无需 HuggingFace Token** — 使用国内镜像 `hf-mirror.com`，无网络障碍

## 快速开始

### 安装依赖

```bash
export HF_ENDPOINT=https://hf-mirror.com
pip install whisperx
pip install git+https://github.com/wenet-e2e/wespeaker.git
```

### 使用

```bash
# 直接转录
whisperx 音频.mp3 --model large-v3 --language zh --compute_type float16 --batch_size 16 --output_dir .

# 转录 + 说话人分离
python3 scripts/transcribe.py 音频.mp3
```

### 输出文件

```
音频_speakers.txt   # 说话人标记文本
音频_speakers.html  # 带颜色标签的 HTML
音频.txt             # 纯转录文本
音频.srt             # SRT 字幕
音频.json            # 完整 JSON（含时间戳）
```

## 说话人标记示例

```
[00:28] SPEAKER_A: 我今天主要讲一下我们团队的工作
[01:23] SPEAKER_B: 能不能先介绍一下背景？
[02:45] SPEAKER_A: 好的，这个要从头说起...
```

## 架构

```
音频文件
    │
    ├── WhisperX (large-v3)
    │   ├── VAD → ASR → 文本 + 时间戳
    │   └── 输出: JSON segments (每段含 start/end/text)
    │
    ├── WeSpeaker (ResNet34)
    │   ├── 按 segment 提取声纹嵌入
    │   └── 层次聚类 → 说话人标签
    │
    └── 合并
        ├── 时间戳匹配 → 说话人分配
        └── 输出: [MM:SS] SPEAKER_X: 文本
```

## 环境要求

- **GPU**: NVIDIA 6GB+ 显存（推荐 16GB）
- **CUDA**: 12.x
- **Python**: 3.10+
- **网络**: 需访问 `hf-mirror.com`（国内镜像）或 `huggingface.co`

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `large-v3` | Whisper 模型大小 |
| `--batch_size` | `16` | 批处理大小（16GB 显存用 16） |
| `--num_clusters` | `3` | 说话人聚类数（2-6） |
| `--no_diarize` | — | 跳过说话人分离 |

## 常见问题

- **SSL/DNS 错误**: 设置 `export HF_ENDPOINT=https://hf-mirror.com`
- **OOM 爆显存**: 减小 `--batch_size` 或换 `large-v3-turbo`
- **NLTK 数据下载失败**: 已通过 ghproxy 代理绕过

## 输出格式

### 说话人标记文本

```
[MM:SS] SPEAKER_A: 文本内容...
[MM:SS] SPEAKER_B: 文本内容...
```

### SRT 字幕

```
1
00:00:04,071 --> 00:00:20,179
文本内容
```

## License

MIT
