#!/usr/bin/env python3
"""
Meeting Transcription Script
Usage: python3 transcribe.py <audio_file> [--no_diarize] [--num_clusters 3] [--batch_size 16]

Combines WhisperX transcription + WeSpeaker speaker diarization with clustering.
"""

import os, sys, json, argparse

# --- Parse args ---
parser = argparse.ArgumentParser(description='Transcribe meeting audio with speaker diarization')
parser.add_argument('audio_file', help='Path to audio file (.mp3/.wav/etc)')
parser.add_argument('--no_diarize', action='store_true', help='Skip speaker diarization')
parser.add_argument('--num_clusters', type=int, default=3, help='Number of speaker clusters (default: 3)')
parser.add_argument('--batch_size', type=int, default=16, help='WhisperX batch size (default: 16)')
parser.add_argument('--model', default='large-v3', help='Whisper model size (default: large-v3)')
args = parser.parse_args()

audio_file = os.path.abspath(args.audio_file)
if not os.path.exists(audio_file):
    print(f"Error: File not found: {audio_file}")
    sys.exit(1)

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# --- Step 1: WhisperX Transcription ---
print(f"\n{'='*60}")
print(f"Step 1: WhisperX Transcription")
print(f"  Input: {audio_file}")
print(f"  Model: {args.model}, Batch: {args.batch_size}")
print(f"{'='*60}")

import subprocess
output_dir = os.path.dirname(audio_file) or '.'
base_name = os.path.splitext(os.path.basename(audio_file))[0]

cmd = [
    'whisperx', audio_file,
    '--model', args.model,
    '--language', 'zh',
    '--compute_type', 'float16',
    '--batch_size', str(args.batch_size),
    '--output_dir', output_dir
]

result = subprocess.run(cmd, capture_output=True, text=True)
print(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
if result.returncode != 0:
    print(f"Error in WhisperX:\n{result.stderr[-1000:]}")
    sys.exit(1)

transcript_json = os.path.join(output_dir, f'{base_name}.json')
if not os.path.exists(transcript_json):
    print(f"Error: WhisperX output not found at {transcript_json}")
    sys.exit(1)

print(f"\nWhisperX done: {transcript_json}")

# --- Step 2: Speaker Diarization (optional) ---
if args.no_diarize:
    print("\nSkipping speaker diarization.")
    sys.exit(0)

print(f"\n{'='*60}")
print(f"Step 2: Speaker Diarization (WeSpeaker + Clustering)")
print(f"  Clusters: {args.num_clusters}")
print(f"{'='*60}")

import numpy as np
from pydub import AudioSegment
from sklearn.cluster import AgglomerativeClustering
import wespeaker
import torch
import gc

# Load transcript
with open(transcript_json) as f:
    tx = json.load(f)
segments = tx['segments']

# Load audio
print("Loading audio...")
audio = AudioSegment.from_file(audio_file)

# Load model
print("Loading WeSpeaker model...")
m = wespeaker.load_model('chinese')

# Extract embeddings for each segment
print(f"Extracting speaker embeddings ({len(segments)} segments)...")
embeddings = []

for i, seg in enumerate(segments):
    start_ms = max(0, int(seg['start'] * 1000))
    end_ms = min(int(seg['end'] * 1000), len(audio))
    if end_ms - start_ms < 300:
        embeddings.append(np.zeros(256, dtype=np.float32))
        continue

    chunk = audio[start_ms:end_ms]
    chunk_path = f'/tmp/_tx_seg_{i}.wav'
    chunk.export(chunk_path, format='wav')
    try:
        emb = m.extract_embedding(chunk_path)
        if emb is not None and len(np.array(emb, dtype=np.float32)) > 0:
            embeddings.append(np.array(emb, dtype=np.float32))
        else:
            embeddings.append(np.zeros(256, dtype=np.float32))
    except Exception:
        embeddings.append(np.zeros(256, dtype=np.float32))
    os.remove(chunk_path)

    if (i+1) % 100 == 0:
        print(f"  {i+1}/{len(segments)}")
        gc.collect()

gc.collect()
torch.cuda.empty_cache()

# Cluster
print(f"Clustering into {args.num_clusters} speakers...")
emb_matrix = np.array(embeddings)
n_clusters = min(args.num_clusters, len(emb_matrix))
clustering = AgglomerativeClustering(n_clusters=n_clusters, metric='cosine', linkage='average')
labels = clustering.fit_predict(emb_matrix)

# Map cluster labels
label_map = {i: f'SPEAKER_{chr(65+i)}' for i in range(n_clusters)}
speaker_counts = {}

# Write output
txt_path = os.path.join(output_dir, f'{base_name}_speakers.txt')
html_path = os.path.join(output_dir, f'{base_name}_speakers.html')

palette = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']

lines_txt = []
lines_html = []
speaker_colors = {}

for i, seg in enumerate(segments):
    speaker = label_map[labels[i]]
    speaker_counts[speaker] = speaker_counts.get(speaker, 0) + 1
    if speaker not in speaker_colors:
        speaker_colors[speaker] = palette[len(speaker_colors) % len(palette)]

    start_min = int(seg['start'] // 60)
    start_sec = int(seg['start'] % 60)
    timestamp = f"[{start_min:02d}:{start_sec:02d}]"

    line = f"{timestamp} {speaker}: {seg['text']}"
    lines_txt.append(line)
    lines_html.append(
        f'<p style="border-left:4px solid {speaker_colors[speaker]};padding-left:8px;margin:4px 0;">'
        f'<span style="color:#888;">{timestamp}</span> '
        f'<strong style="color:{speaker_colors[speaker]};">{speaker}:</strong> '
        f'{seg["text"]}</p>'
    )

# Write text
with open(txt_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines_txt))
print(f"Speaker transcript: {txt_path}")

# Write HTML
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(f'''<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  body {{ font-family: sans-serif; max-width: 800px; margin: 20px auto; padding: 0 16px; }}
  .tag {{ display:inline-block; padding:2px 8px; border-radius:3px; margin-right:4px; font-size:12px; color:white; }}
</style>
</head><body><h2>Meeting Transcript</h2>
<div>''')
    for spk, color in speaker_colors.items():
        f.write(f'<span class="tag" style="background:{color};">{spk}</span> ')
    f.write('</div>\n' + '\n'.join(lines_html) + '\n</body></html>\n')
print(f"Speaker HTML: {html_path}")

# Summary
print(f"\n{'='*60}")
print(f"Summary")
print(f"{'='*60}")
sorted_spk = sorted(speaker_counts.items(), key=lambda x: -x[1])
for spk, count in sorted_spk:
    pct = count / len(segments) * 100
    print(f"  {spk}: {count} segments ({pct:.0f}%)")
print(f"Total: {len(segments)} segments, {n_clusters} speakers")
print(f"\nOutput files:")
print(f"  {txt_path}")
print(f"  {html_path}")
print(f"  {transcript_json}")
print(f"  {os.path.join(output_dir, f'{base_name}.srt')}")
print(f"  {os.path.join(output_dir, f'{base_name}.txt')}")
