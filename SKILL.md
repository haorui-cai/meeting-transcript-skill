---
name: meeting-transcript
description: 将会议录音转文字，支持中文优化、GPU加速、说话人分离。转录完成后输出带说话人标签的文稿、纯文本、SRT字幕和JSON格式。适用于中文会议、访谈、讲座等长音频场景。
---

# 会议录音转文字 (Meeting Transcript)

## Overview

使用 WhisperX (large-v3) + WeSpeaker 将会议录音文件转为带说话人标签的文字稿。支持中文优先识别、GPU 加速推理、说话人自动聚类。

## When to Use This Skill

- 用户有会议录音需要转成文字
- 用户有中文访谈/讲座/课堂录音需要转录
- 用户需要区分不同的说话人

## Prerequisites

- 已安装：`whisperx`, `wespeaker`, `modelscope`（可通过 setup 命令安装）
- 需要 GPU（NVIDIA，6GB+ 显存）以获得合理速度
- 网络需要能访问 `hf-mirror.com`（国内镜像）或 `huggingface.co`

## Setup

首次使用需要安装依赖：

```bash
export HF_ENDPOINT=https://hf-mirror.com
pip install whisperx
pip install git+https://github.com/wenet-e2e/wespeaker.git
```

## Usage

### 基本转录（无说话人分离）

```bash
# 转录音频文件
export HF_ENDPOINT=https://hf-mirror.com
whisperx <音频文件> --model large-v3 --language zh --compute_type float16 --batch_size 16 --output_dir .

# 输出文件:
#   <文件名>.txt  - 纯文本
#   <文件名>.srt  - 字幕
#   <文件名>.json - 完整JSON(含时间戳)
#   <文件名>.tsv  - TSV表格
```

### 转录 + 说话人分离

使用脚本完成两步：WhisperX 转录 → WeSpeaker 嵌入 + 聚类：

```bash
python3 scripts/transcribe.py <音频文件>
```

输出文件：
- `transcript.txt` — 说话人标记文本 → 分组显示各说话人
- `transcript_words.txt` — 带时间戳的纯文本
- `transcript.srt` — SRT 字幕
- `transcript.json` — 完整 JSON

## Architecture

```
音频文件(.mp3/.wav)
    │
    ├── WhisperX (large-v3, zh)
    │   ├── VAD 语音活动检测
    │   ├── ASR 语音识别
    │   └── 输出: 文本 + 时间戳 segments
    │
    ├── WeSpeaker (ResNet34)
    │   ├── 按 WhisperX segment 提取声纹嵌入
    │   └── 层次聚类 (Agglomerative)
    │
    └── 合并脚本
        ├── 每段转录匹配最近说话人
        └── 输出: [MM:SS] SPEAKER_X: 文本
```

## Output Formats

### 说话人标记文本
```
[00:04] SPEAKER_A: 大家好，今天我们来讨论...
[01:23] SPEAKER_B: 我有个问题想请教...
[02:45] SPEAKER_A: 好问题，这个要从头说起...
```

### SRT 字幕
```
1
00:00:04,071 --> 00:00:20,179
大家好，今天我们来讨论...

2
00:00:28,691 --> 00:00:54,312
我有个问题想请教...
```

## Parameters Reference

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | `large-v3` | Whisper 模型大小 (tiny/base/small/medium/large-v3/large-v3-turbo) |
| `--language` | `zh` | 音频语言 (zh/en/ja/fr/de/es/it/pt) |
| `--compute_type` | `float16` | 精度 (float16/float32/int8) |
| `--batch_size` | `16` | 批量大小，16GB 显存推荐 16, 8GB 推荐 8 |
| `--num_clusters` | `3` | 说话人聚类数 (2-6) |

## Performance

- 3小时音频在 RTX 4070 Ti SUPER (16GB) 上约 8-12 分钟完成转录
- 说话人分离额外需要 5-10 分钟（嵌入提取 + 聚类）

## Common Issues

1. **SSL/DNS 错误**: 设置 `export HF_ENDPOINT=https://hf-mirror.com` 使用国内镜像
2. **OOM**: 减小 `--batch_size` 或使用 `large-v3-turbo` 模型
3. **说话人未区分**: 增大 `--num_clusters` 或用 `--diarize` 模式
4. **NLTK punkt_tab 错误**: 手动下载 `python3 -c "import nltk; nltk.download('punkt_tab')"` 或通过 ghproxy 代理
