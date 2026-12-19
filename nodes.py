# -*- coding: utf-8 -*-
"""ComfyUI node: Topaz Starlight 2.6 (calls Topaz neuroserver as external engine).
All input names in Chinese for readability.

2026-09-02 修复:
  1. 保底直存(默认开): 星光引擎的输出直接写进
     output/TopazStarlight/_保底/, 全程不经临时目录、不会被 finally 删除。
     这样既保留了 VideoCombine 的高质量出片路线, 又保证即便最后一步
     "结果转张量" 内存不足, 成品也已经躺在 output 里。
     旧版在 finally 里无条件删除临时 mp4, 跑几小时的结果会直接消失。
  2. 转张量失败时, 非保底模式会把成品转移到
     output/TopazStarlight/_recovered/ 再抛异常。
  3. 预分配 float32 输出张量并分块写入, 不再用 torch.cat 复制整份输出。
  4. 转张量前做内存预检; 不足时停止转换并保留含音轨保底文件。
  5. 新增 TopazStarlightToFile: 长视频专用, 结果不进内存张量, 直接落盘 mp4
     (可选合并音轨)。内存占用与视频长度无关, 2160 帧也不会爆。
"""
import json, os, shutil, subprocess, tempfile, uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from comfy_api.latest import io

from .topaz_pipeline import (write_frames_to_video, run_starlight,
                             read_video_to_frames, _node_ffmpeg, _keep_awake,
                             _build_tuning_env)

try:  # ComfyUI 环境
    import folder_paths
    _OUT_DIR = Path(folder_paths.get_output_directory())
except Exception:  # pragma: no cover - 脱离 ComfyUI 直接调试时
    _OUT_DIR = Path(__file__).resolve().parent.parent.parent / 'output'

MODEL_IDS = {"星光 2.6": "slp-26",   # 1.7.1 官方换代: 星光即 2.6 权重
             "Astra": "astra", "Astra HQ": "astrahq",
             "Astra Fast": "astrafast", "Astra Sharp": "astrasharp"}

# 引擎落盘编码档位。None = 沿用引擎默认 (h264_nvenc constqp qp18, yuv420p 8bit)
# 说明: 星光内部以 16bit EXR 作母版, 默认档在落盘时就压成 h264 8bit ——
# 这是整条链唯一的有损环节。选无损档可保住母版, 再交给 VideoCombine 用 x264 精编,
# 画质优于「h264 qp18 出片后再编一次」。代价是磁盘体积。
ENC_PRESETS = {
    "引擎默认 h264 qp18": (
        None, ".mp4",
        "星光原生输出, 8bit yuv420p。直接当成品, 零二次损失"),
    "无损 FFV1 (mkv)": (
        "-c:v ffv1 -level 3 -coder 1 -context 1 -g 1 -slices 4 -slicecrc 1 "
        "-pix_fmt bgr0", ".mkv",
        "数学无损中间片, bgr0=8bit RGB 逐字节无损(已验证), "
        "保留全部细节供 VideoCombine 精编。约 0.7~1.2 MB/帧, 2160 帧约 1.5~2.5 GB"),
    "高码率 h264 qp10": (
        "-c:v h264_nvenc -profile:v high -pix_fmt yuv420p -g 30 -preset p7 -tune hq "
        "-rc constqp -qp 10 -rc-lookahead 20 -spatial_aq 1 -aq-strength 15 "
        "-b:v 0 -bf 0", ".mp4",
        "接近无损但仍是 8bit, 体积约为默认档 2~3 倍"),
}
ENC_DEFAULT = "引擎默认 h264 qp18"

TUNING_PRESETS = [
    "原生 / 最快 (Recommend)",
    "10-14GB 平衡",
    "8-10GB 省显存",
    "<8GB 极省显存",
    "自动按当前显存",
    "自定义",
]
TUNING_NATIVE = TUNING_PRESETS[0]
TUNING_AUTO = TUNING_PRESETS[4]
TUNING_CUSTOM = TUNING_PRESETS[5]

CUDA_NATIVE = "CUDA 12.8 (原生)"
CUDA_13 = "CUDA 13.0 (实验)"
CUDA_OPTIONS = [CUDA_NATIVE, CUDA_13]
TORCH_NATIVE = "PyTorch 2.7.0+cu128 (原生)"
TORCH_291 = "PyTorch 2.9.1+cu130 (实验)"
TORCH_OPTIONS = [TORCH_NATIVE, TORCH_291]
CUDNN_ENGINE = "引擎当前 (自动)"
CUDNN_912 = "PyTorch 自带 9.12.0.46"
CUDNN_924 = "NVIDIA 9.24.1.1 (实验)"
CUDNN_OPTIONS = [CUDNN_ENGINE, CUDNN_912, CUDNN_924]


def _runtime_config(cuda, torch_version, cudnn):
    if cuda == CUDA_NATIVE:
        if torch_version != TORCH_NATIVE or cudnn != CUDNN_ENGINE:
            raise ValueError('原生 CUDA 只能搭配原生 PyTorch 和引擎当前 cuDNN')
        return {'cuda': 'native', 'torch': '2.7.0+cu128', 'cudnn': 'engine'}
    if cuda != CUDA_13 or torch_version != TORCH_291:
        raise ValueError('CUDA 13 只能搭配 PyTorch 2.9.1+cu130')
    if cudnn == CUDNN_912:
        cudnn_id = '9.12.0.46'
    elif cudnn == CUDNN_924:
        cudnn_id = '9.24.1.1'
    else:
        raise ValueError('CUDA 13 可选 cuDNN 9.12.0.46 或 9.24.1.1')
    return {'cuda': 'cu130', 'torch': '2.9.1+cu130', 'cudnn': cudnn_id}


def _gpu_vram_gib():
    if not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
    except RuntimeError:
        return None
    return props.total_memory / 1024 ** 3


def _preset_tuning(preset):
    if preset == TUNING_NATIVE:
        return {}
    vram = _gpu_vram_gib()
    if preset == TUNING_AUTO:
        if vram is None:
            print('[TopazTuning] 未检测到 CUDA 显存, 自动预设回退原生参数')
            return {}
        nominal_vram = round(vram)
        if nominal_vram >= 14:
            preset = TUNING_PRESETS[0]
        elif nominal_vram >= 10:
            preset = TUNING_PRESETS[1]
        elif nominal_vram >= 8:
            preset = TUNING_PRESETS[2]
        else:
            preset = TUNING_PRESETS[3]
        print(f'[TopazTuning] 检测到 {vram:.2f} GiB 显存, 按 {nominal_vram}GB 档自动选择: {preset}')
    if preset == TUNING_NATIVE:
        return {}
    if preset == TUNING_PRESETS[1]:
        cap = max(2.0, float(vram) - 4.0) if vram is not None else 2.0
        return {'chunk_size': 49, 'overlap': 21, 'vae_conv_max_mem': cap}
    if preset == TUNING_PRESETS[2]:
        return {
            'chunk_size': 33, 'overlap': 21, 'vae_conv_max_mem': 3.0,
            'vae_encode_tiled': True, 'vae_encode_tile_size': 512,
            'vae_encode_tile_overlap': 64,
            'vae_decode_tiled': True, 'vae_decode_tile_size': 384,
            'vae_decode_tile_overlap': 48,
        }
    if preset == TUNING_PRESETS[3]:
        return {
            'chunk_size': 33, 'overlap': 21, 'vae_conv_max_mem': 3.0,
            'vae_encode_tiled': True, 'vae_encode_tile_size': 384,
            'vae_encode_tile_overlap': 48,
            'vae_decode_tiled': True, 'vae_decode_tile_size': 288,
            'vae_decode_tile_overlap': 36,
        }
    raise ValueError(f'未知调优预设: {preset}')


def _custom_tuning(**kwargs):
    params = {
        'chunk_size': kwargs['chunk_size'],
        'overlap': kwargs['overlap'],
        'vae_conv_max_mem': kwargs['vae_conv_max_mem'],
        'vae_encode_tiled': kwargs['vae_encode_tiled'],
        'vae_encode_tile_size': kwargs['vae_encode_tile_size'],
        'vae_encode_tile_overlap': kwargs['vae_encode_tile_overlap'],
        'vae_decode_tiled': kwargs['vae_decode_tiled'],
        'vae_decode_tile_size': kwargs['vae_decode_tile_size'],
        'vae_decode_tile_overlap': kwargs['vae_decode_tile_overlap'],
        'vae_causal_split': kwargs['vae_causal_split'],
        'dit_block_chunk': kwargs['dit_block_chunk'],
        'dit_mlp_chunk': kwargs['dit_mlp_chunk'],
        'dit_win_group': kwargs['dit_win_group'],
        'dit_tiles': [kwargs['dit_tile_rows'], kwargs['dit_tile_cols']],
        'dit_tile_overlap': kwargs['dit_tile_overlap'],
    }
    if (params['dit_tiles'][0] == 0) != (params['dit_tiles'][1] == 0):
        raise ValueError('DiT tile 行列必须同时为 0(auto) 或同时为 1..4')
    return params


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _avail_phys_bytes():
    """可用物理内存(字节); 取不到返回 None."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]

        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.ullAvailPhys)
    except Exception:
        return None


def _frames_to_tensor(out_frames):
    """(B,H,W,3) uint8 -> (B,H,W,3) float32 [0,1], 预分配后分块写入。"""
    n = out_frames.shape[0]
    out = torch.empty((n, *out_frames.shape[1:]), dtype=torch.float32)
    if n == 0:
        return out
    try:
        chunk = max(1, int(os.environ.get('TOPAZ_TENSOR_CHUNK', '64')))
    except ValueError:
        chunk = 64
    for i in range(0, n, chunk):
        part = torch.from_numpy(out_frames[i:i + chunk].astype(np.float32))
        part.div_(255.0)
        out[i:i + chunk].copy_(part)
    return out


def _rescue(out_video, tag):
    """把已完成的输出 mp4 转移到 output/TopazStarlight/_recovered/ 保命。"""
    if not (out_video and os.path.isfile(out_video)):
        return None
    dest_dir = _OUT_DIR / 'TopazStarlight' / '_recovered'
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f'{datetime.now():%Y%m%d_%H%M%S}_{tag}.mp4'
        try:
            shutil.move(out_video, str(dest))
        except OSError:
            shutil.copy(out_video, str(dest))
        print(f'[TopazStarlight] !! 结果已抢救到: {dest}')
        return str(dest)
    except Exception as e:  # 抢救失败也不能掩盖原始异常
        print(f'[TopazStarlight] !! 抢救输出失败: {e}')
        return None


def _cleanup(*paths):
    for f in paths:
        try:
            if f and os.path.isfile(f):
                os.remove(f)
        except OSError:
            pass


def _next_output_path(prefix='TopazStarlight/', name=None, suffix='', ext='.mp4'):
    """按 ComfyUI 习惯返回不冲突的输出路径。

    prefix: output 下的子目录, 如 'TopazStarlight/_保底'
    name  : 文件名主体, 默认取 prefix 最后一段
    suffix: 文件名后缀, 如 '_星光直出'
    """
    prefix = (prefix or '').replace('\\', '/').strip('/')
    name = name or (prefix.split('/')[-1] or 'TopazStarlight')
    d = (_OUT_DIR / prefix) if prefix else _OUT_DIR
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        d = _OUT_DIR
    for i in range(1, 100000):
        p = d / f'{name}_{i:05d}{suffix}{ext}'
        if not p.exists():
            return str(p)
    return str(d / f'{name}_{uuid.uuid4().hex[:6]}{suffix}{ext}')


def _wav_rescue_hint(video_path):
    """音轨失败时的补救命令(视频流 copy, 不重编码)。"""
    return (f'  ffmpeg -y -i "{video_path}" -i "<原片>" '
            f'-map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 320k -shortest out.mp4')


def _audio_source_file(audio):
    """VHS 的 AUDIO 懒加载对象把源文件路径保存在 file 上。"""
    source = getattr(audio, 'file', None)
    if source is None and isinstance(audio, dict):
        source = audio.get('file')
    if not source:
        return None
    source = str(source)
    return source if os.path.isfile(source) else None


def _has_audio_stream(path):
    if not (path and os.path.isfile(path)):
        return False
    _, ffprobe = _node_ffmpeg()
    p = subprocess.run(
        [ffprobe, '-v', 'error', '-select_streams', 'a:0',
         '-show_entries', 'stream=index', '-of', 'csv=p=0', str(path)],
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    return p.returncode == 0 and bool(p.stdout.strip())


_VIDEO_EXTS = {'.mp4', '.mkv', '.mov', '.avi', '.webm', '.m4v', '.ts', '.mts'}
_SOURCE_PATH_ONLY = '— 使用下方视频路径 —'


def _input_video_names():
    try:
        root = Path(folder_paths.get_input_directory())
    except Exception:
        return []
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_file() and p.suffix.lower() in _VIDEO_EXTS)


def _resolve_input_video(name):
    try:
        root = Path(folder_paths.get_input_directory()).resolve()
    except Exception as exc:
        raise RuntimeError('无法取得 ComfyUI input 目录') from exc
    path = (root / str(name)).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f'源视频必须位于 ComfyUI/input: {name}')
    if not path.is_file():
        raise FileNotFoundError(f'源视频不存在: {name}')
    if path.suffix.lower() not in _VIDEO_EXTS:
        raise ValueError(f'不支持的视频扩展名: {path.suffix}')
    return str(path)


def _resolve_source_video(video_file, video_path=''):
    """优先使用用户输入的本地路径；空路径时兼容 input 下拉框。"""
    raw = str(video_path or '').strip().strip('"').strip("'")
    if not raw:
        if str(video_file) == _SOURCE_PATH_ONLY:
            raise ValueError('请先填写「视频路径」')
        return _resolve_input_video(video_file)
    raw = os.path.expandvars(os.path.expanduser(raw))
    path = Path(raw).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'源视频路径不存在: {path}')
    if path.suffix.lower() not in _VIDEO_EXTS:
        raise ValueError(f'不支持的视频扩展名: {path.suffix}')
    return str(path)


def _probe_video_meta(path):
    """读取源视频的尺寸、帧率、总帧数和音频存在性。"""
    _, ffprobe = _node_ffmpeg()
    p = subprocess.run(
        [ffprobe, '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration',
         '-of', 'json', str(path)],
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    if p.returncode != 0:
        raise RuntimeError('源视频无法读取: ' + (p.stderr or '')[:300])
    data = json.loads(p.stdout or '{}')
    streams = data.get('streams') or []
    if not streams:
        raise RuntimeError(f'源视频没有视频流: {path}')
    stream = streams[0]
    rate_text = stream.get('avg_frame_rate') or stream.get('r_frame_rate') or '0/1'
    try:
        num, den = rate_text.split('/', 1)
        fps = float(num) / float(den) if float(den) else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0
    if fps <= 0:
        fps = 25.0
    duration_text = stream.get('duration') or (data.get('format') or {}).get('duration')
    try:
        duration = float(duration_text)
    except (TypeError, ValueError):
        duration = 0.0
    frame_text = str(stream.get('nb_frames', '')).strip()
    frames = int(frame_text) if frame_text.isdigit() else 0
    if frames <= 0 and duration > 0:
        frames = int(round(duration * fps))
    if frames <= 0:
        raise RuntimeError(f'源视频无法确定帧数: {path}')
    return {
        'path': str(path), 'width': int(stream['width']), 'height': int(stream['height']),
        'fps': fps, 'frames': frames, 'duration': duration,
        'has_audio': _has_audio_stream(path),
    }


def _write_wav(audio, path):
    """ComfyUI AUDIO -> wav (PCM16)。失败返回 False, 并打印完整堆栈。

    注意: 2026-09-02 之前用的是 torchaudio.save, 而 torchaudio>=2.9 强制要求
    torchcodec(未安装) -> 抛 TorchCodec is required 被静默吞掉, 导致保底片没声音。
    改用 soundfile(libsndfile), 缺则降级 scipy。
    """
    import traceback
    try:
        w = audio['waveform']
        if hasattr(w, 'detach'):
            w = w.detach()
        w = torch.as_tensor(w).cpu().float()
        if w.dim() == 3:
            w = w[0]                      # [B, C, T] -> [C, T]
        elif w.dim() == 1:
            w = w.unsqueeze(0)            # [T] -> [1, T]
        elif w.dim() != 2:
            raise ValueError(f'waveform 维度 {w.dim()} 不支持 (期望 [B,C,T] 或 [C,T] 或 [T])')
        if w.numel() == 0:
            raise ValueError('音轨为空 (0 采样)')

        data = w.clamp(-1.0, 1.0).numpy().T.copy()   # [T, C], 保证 C 连续
        sr = int(round(float(audio.get('sample_rate', 44100) or 44100)))
        if sr <= 0:
            sr = 44100

        try:
            import soundfile as sf
            sf.write(path, data, sr, subtype='PCM_16')
        except ImportError:
            from scipy.io import wavfile
            wavfile.write(path, sr, (data * 32767.0).astype('<i2'))

        print(f'[TopazStarlight] 音轨: {data.shape[0]/sr:.2f}s {sr}Hz '
              f'x{data.shape[1]}ch -> {path}')
        return True
    except Exception:
        print('[TopazStarlight] ✖✖ 音轨写出失败, 保底文件将【无音轨】! 完整堆栈:')
        print(traceback.format_exc())
        print('[TopazStarlight] 事后补救(视频流不重编码):')
        print(_wav_rescue_hint('<保底文件路径>'))
        return False


def _mux_audio(video_path, wav_path, bitrate_k=320):
    """把音轨并进 mp4(视频流直接 copy, 不重编码)。原地替换。"""
    if not os.path.isfile(wav_path):
        return False
    ffmpeg, _ = _node_ffmpeg()
    tmp_ext = os.path.splitext(str(video_path))[1] or '.mp4'   # 容器跟目标保持一致, 避免 mkv 被写成 mp4
    tmp_out = str(video_path) + '.mux' + tmp_ext
    cmd = [ffmpeg, '-y', '-loglevel', 'error',
           '-i', str(video_path), '-i', wav_path,
           '-map', '0:v:0', '-map', '1:a:0',
           '-c:v', 'copy', '-c:a', 'aac', '-b:a', f'{int(bitrate_k)}k',
           '-shortest', tmp_out]
    p = subprocess.run(cmd, capture_output=True)
    src_size = os.path.getsize(video_path)
    # 产物大小保护: returncode==0 也可能是个几字节的坏文件,
    # 直接 os.replace 会把跑了几小时的成品覆盖掉 —— 必须先校验再替换。
    bad = None
    if p.returncode != 0:
        bad = f'ffmpeg 返回 {p.returncode}: ' + p.stderr.decode(errors='replace')[:300]
    elif not os.path.isfile(tmp_out):
        bad = 'ffmpeg 未产生产物文件'
    elif not _has_audio_stream(tmp_out):
        bad = '产物没有音频流'
    elif os.path.getsize(tmp_out) < src_size * 0.5:
        bad = (f'产物异常偏小 ({os.path.getsize(tmp_out)/1024:.0f} KB vs 原 '
               f'{src_size/1024:.0f} KB), 判定为失败')
    if bad:
        print(f'[TopazStarlight] ✖✖ 音轨合并失败, 原文件保持不变(只是没声音): {bad}')
        print('[TopazStarlight] 事后补救(视频流不重编码):')
        print(_wav_rescue_hint(video_path))
        _cleanup(tmp_out)
        return False
    os.replace(tmp_out, str(video_path))
    return True


def _mux_source_audio(video_path, source_path, duration_s, start_s=0.0, audio_args=('-c:a', 'copy')):
    """复制源音轨流，视频流也不重编码；失败时保留原文件。"""
    if not (os.path.isfile(source_path) and _has_audio_stream(source_path)):
        return False
    ffmpeg, _ = _node_ffmpeg()
    tmp_ext = os.path.splitext(str(video_path))[1] or '.mp4'
    tmp_out = str(video_path) + '.mux' + tmp_ext
    cmd = [ffmpeg, '-y', '-loglevel', 'error', '-i', str(video_path)]
    if float(start_s) > 0:
        cmd += ['-ss', f'{float(start_s):.6f}']
    cmd += ['-i', str(source_path),
            '-map', '0:v:0', '-map', '1:a:0',
            '-c:v', 'copy', *audio_args]
    if float(duration_s) > 0:
        cmd += ['-t', f'{float(duration_s):.6f}']
    if tmp_ext.lower() in ('.mp4', '.mov'):
        cmd += ['-movflags', '+faststart']
    cmd.append(tmp_out)
    p = subprocess.run(cmd, capture_output=True)
    bad = None
    if p.returncode != 0:
        bad = f'ffmpeg 返回 {p.returncode}: ' + p.stderr.decode(errors='replace')[:300]
    elif not os.path.isfile(tmp_out):
        bad = 'ffmpeg 未产生产物文件'
    elif not _has_audio_stream(tmp_out):
        bad = '产物没有音频流'
    if bad:
        print(f'[TopazStarlight] 源音轨复制失败，尝试 AAC 回退: {bad}')
        _cleanup(tmp_out)
        return False
    os.replace(tmp_out, str(video_path))
    return True


def _mux_source_audio_auto(video_path, source_path, duration_s, bitrate_k=320):
    """直出模式优先原样复制源音轨，失败时从源文件回退 AAC。"""
    if not _has_audio_stream(source_path):
        return 'none'
    if _mux_source_audio(video_path, source_path, duration_s, audio_args=('-c:a', 'copy')):
        return 'copy'
    if _mux_source_audio(video_path, source_path, duration_s,
                         audio_args=('-c:a', 'aac', '-b:a', f'{int(bitrate_k)}k')):
        return 'aac'
    return None


def _attach_audio(video_path, audio, duration_s, bitrate_k=320):
    """优先复制 VHS 源音轨；没有源路径时回退到 AUDIO 张量转 AAC。"""
    if audio is None:
        return False, 'no-audio'
    source = _audio_source_file(audio)
    try:
        start_s = max(0.0, float(getattr(audio, 'start_time', 0) or 0))
    except (TypeError, ValueError):
        start_s = 0.0
    if source and _mux_source_audio(video_path, source, duration_s, start_s):
        return True, 'copy'
    wav = os.path.join(tempfile.gettempdir(), f'topaz_aud_{uuid.uuid4().hex[:10]}.wav')
    try:
        if _write_wav(audio, wav) and _mux_audio(video_path, wav, bitrate_k):
            return True, 'aac'
    finally:
        _cleanup(wav)
    return False, 'failed'


# --------------------------------------------------------------------------
# nodes
# --------------------------------------------------------------------------

class TopazStarlightTuning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TopazStarlightTuning",
            display_name="Topaz 星光调优配置",
            category="Topaz",
            description="为 Topaz 星光节点提供推荐预设、子进程级高级参数和隔离 CUDA13 运行时。切换预设会同步高级参数；手动调参或切换运行时会转为自定义。不连到超分节点时不生效。",
            inputs=[
                io.Combo.Input(
                    "preset", options=TUNING_PRESETS, default=TUNING_NATIVE,
                    display_name="预设",
                    tooltip="作用：选择整套显存/速度策略，并把对应值回填到高级参数；在非自定义预设下手动修改任一高级参数会自动切换为自定义。默认：原生 / 最快 (Recommend)。推荐：8GB 显卡先试原生；输出 1080p 以上、长视频或发生 OOM/共享显存换页时，再选 8-10GB 省显存或自动按当前显存。"),
                io.Int.Input(
                    "chunk_size", default=121, min=5, max=241, step=4,
                    display_name="时间块帧数", advanced=True,
                    tooltip="作用（仅“自定义”预设）：每次送入 VAE→DiT→VAE 的连续帧数；值越大跨块上下文越完整，但显存和单段处理时间越高，必须满足 4n+1。默认：121。推荐：121（常规）；49（10-14GB 平衡）；33（8GB 及以下或长视频防 OOM）。"),
                io.Int.Input(
                    "overlap", default=21, min=0, max=240, step=1,
                    display_name="时间重叠帧数", advanced=True,
                    tooltip="作用（仅“自定义”预设）：相邻时间块共享的帧数，用于减轻块间接缝；必须小于时间块帧数。默认：21。推荐：21（可配 121/49/33 时间块）；时间块很小时才考虑降低，以免重复计算过多。"),
                io.Float.Input(
                    "vae_conv_max_mem", default=0.5, min=0.0, max=128.0, step=0.1,
                    display_name="VAE 单层显存上限 GiB", advanced=True,
                    tooltip="作用（仅“自定义”预设）：限制 VAE 单层卷积临时显存；值越小切得越碎、越省显存但可能更慢，0=不限制。默认：0.5 GiB。推荐：8-10GB 用 3.0 GiB；10-14GB 用“显存约减 4 GiB”；发生 OOM 时降到 0.5-2.0 GiB。"),
                io.Boolean.Input(
                    "vae_encode_tiled", default=True,
                    display_name="VAE 编码分块", advanced=True,
                    tooltip="作用（仅“自定义”预设）：编码输入时按空间 tile 处理，降低 VAE 编码峰值显存。默认：开启。推荐：8GB、1080p 以上或长视频开启；显存充足时可关闭以减少调度开销，但需先确认不会 OOM。"),
                io.Int.Input(
                    "vae_encode_tile_size", default=640, min=128, max=8192, step=32,
                    display_name="VAE 编码 tile", advanced=True,
                    tooltip="作用（仅“自定义”预设）：VAE 编码空间 tile 的边长；较小更省显存，但调度和拼接开销更高。默认：640 px。推荐：512 px（8-10GB）、384 px（<8GB）、640 px（10GB 以上）。"),
                io.Int.Input(
                    "vae_encode_tile_overlap", default=80, min=0, max=8192, step=16,
                    display_name="VAE 编码 tile 重叠", advanced=True,
                    tooltip="作用（仅“自定义”预设）：编码 tile 边缘重叠像素，用于减轻拼接痕迹；必须小于对应 tile。默认：80 px。推荐：64 px（tile 512）、48 px（tile 384）、80 px（tile 640）。"),
                io.Boolean.Input(
                    "vae_decode_tiled", default=True,
                    display_name="VAE 解码分块", advanced=True,
                    tooltip="作用（仅“自定义”预设）：解码 latent 时按空间 tile 处理，降低 VAE 解码峰值显存。默认：开启。推荐：8GB、1080p 以上或长视频开启；显存充足时可关闭以减少调度开销，但需先确认不会 OOM。"),
                io.Int.Input(
                    "vae_decode_tile_size", default=480, min=128, max=8192, step=32,
                    display_name="VAE 解码 tile", advanced=True,
                    tooltip="作用（仅“自定义”预设）：VAE 解码空间 tile 的边长；较小更省显存，但调度和拼接开销更高。默认：480 px。推荐：384 px（8-10GB）、288 px（<8GB）、480 px（10GB 以上）。"),
                io.Int.Input(
                    "vae_decode_tile_overlap", default=60, min=0, max=8192, step=16,
                    display_name="VAE 解码 tile 重叠", advanced=True,
                    tooltip="作用（仅“自定义”预设）：解码 tile 边缘重叠像素，用于减轻拼接痕迹；必须小于对应 tile。默认：60 px。推荐：48 px（tile 384）、36 px（tile 288）、60 px（tile 480）。"),
                io.Int.Input(
                    "vae_causal_split", default=4, min=4, max=64, step=4,
                    display_name="VAE 时间切片", advanced=True,
                    tooltip="作用（仅“自定义”预设）：因果 VAE 时间轴单次切片帧组的长度，必须为 4 的倍数；增大可减少分组次数，但会提高峰值显存。默认：4。推荐：4；仅在显存余量充足且实测确有收益时按 4 递增。"),
                io.Int.Input(
                    "dit_block_chunk", default=16384, min=1024, max=65536, step=1024,
                    display_name="DiT block chunk", advanced=True,
                    tooltip="作用（仅“自定义”预设）：DiT block 每次处理的 token 块大小；增大可减少分块次数，但会提高激活显存。默认：16384。推荐：16384；8GB 保持，发生 OOM 时先降到 8192，只有显存余量充足再试 32768。"),
                io.Int.Input(
                    "dit_mlp_chunk", default=16384, min=1024, max=65536, step=1024,
                    display_name="DiT MLP chunk", advanced=True,
                    tooltip="作用（仅“自定义”预设）：DiT MLP 每次处理的 token 块大小；增大可减少分块次数，但会提高激活显存。默认：16384。推荐：16384；8GB 保持，发生 OOM 时先降到 8192，只有显存余量充足再试 32768。"),
                io.Int.Input(
                    "dit_win_group", default=10, min=1, max=40, step=1,
                    display_name="DiT 注意力窗口组", advanced=True,
                    tooltip="作用（仅“自定义”预设）：每次合并处理的注意力窗口数量（不是额外帧数）；增大可减少调度次数，但会提高激活显存。默认：10。推荐：10；8GB 保持，发生 OOM 时逐档降低并重新测试。"),
                io.Int.Input(
                    "dit_tile_rows", default=0, min=0, max=4, step=1,
                    display_name="DiT tile 行数", advanced=True,
                    tooltip="作用（仅“自定义”预设）：手工把 DiT 空间切成 N 行；0=由引擎按分辨率自动决定。默认：0。推荐：0；非 0 时必须与列数同时设为 1-4。当前实测手动 1×1 更慢且峰值显存更高，仅作实验参数。"),
                io.Int.Input(
                    "dit_tile_cols", default=0, min=0, max=4, step=1,
                    display_name="DiT tile 列数", advanced=True,
                    tooltip="作用（仅“自定义”预设）：手工把 DiT 空间切成 N 列；0=由引擎按分辨率自动决定。默认：0。推荐：0；非 0 时必须与行数同时设为 1-4。当前实测手动 1×1 更慢且峰值显存更高，仅作实验参数。"),
                io.Float.Input(
                    "dit_tile_overlap", default=0.1, min=0.0, max=0.5, step=0.05,
                    display_name="DiT tile overlap", advanced=True,
                    tooltip="作用（仅“自定义”预设）：手动 DiT tile 的边缘重叠比例，用于减轻拼接接缝。默认：0.10。推荐：0.10（仅在手动 tile 时有效）；发生 OOM 时可降到 0.05，接缝明显时再小幅增加。"),
                io.Combo.Input(
                    "runtime_cuda", options=CUDA_OPTIONS, default=CUDA_NATIVE,
                    display_name="CUDA 运行时", advanced=True,
                    tooltip="作用：选择 Topaz 子进程使用的 CUDA 大版本；13.0 会加载隔离的 torch 2.9.1+cu130，不修改原引擎。默认：CUDA 12.8 (原生)。推荐：先保持原生；只有需要实验 CUDA13 时选择 CUDA 13.0。当前仅对星光 2.6 做过冒烟测试，Astra 未验证。"),
                io.Combo.Input(
                    "runtime_torch", options=TORCH_OPTIONS, default=TORCH_NATIVE,
                    display_name="PyTorch 运行时", advanced=True,
                    tooltip="作用：选择隔离环境中的 PyTorch wheel；CUDA13 必须搭配 2.9.1+cu130，原生必须搭配 2.7.0+cu128。默认：PyTorch 2.7.0+cu128。推荐：未验证提速前保持原生。"),
                io.Combo.Input(
                    "runtime_cudnn", options=CUDNN_OPTIONS, default=CUDNN_ENGINE,
                    display_name="cuDNN 运行时", advanced=True,
                    tooltip="作用：选择 cuDNN 组件集；9.24.1.1 从独立目录预加载，不覆盖引擎文件。默认：引擎当前 (自动)。推荐：原生保持引擎当前；CUDA13 优先测试 NVIDIA 9.24.1.1，9.12.0.46 仅作 PyTorch 自带对照。"),
            ],
            outputs=[
                io.Custom("TOPAZ_TUNING").Output(display_name="调优配置"),
            ],
        )

    @classmethod
    def execute(cls, preset, chunk_size, overlap, vae_conv_max_mem,
                vae_encode_tiled, vae_encode_tile_size, vae_encode_tile_overlap,
                vae_decode_tiled, vae_decode_tile_size, vae_decode_tile_overlap,
                vae_causal_split, dit_block_chunk, dit_mlp_chunk, dit_win_group,
                dit_tile_rows, dit_tile_cols, dit_tile_overlap,
                runtime_cuda, runtime_torch, runtime_cudnn):
        runtime = _runtime_config(runtime_cuda, runtime_torch, runtime_cudnn)
        if preset == TUNING_CUSTOM:
            params = _custom_tuning(
                chunk_size=chunk_size, overlap=overlap,
                vae_conv_max_mem=vae_conv_max_mem,
                vae_encode_tiled=vae_encode_tiled,
                vae_encode_tile_size=vae_encode_tile_size,
                vae_encode_tile_overlap=vae_encode_tile_overlap,
                vae_decode_tiled=vae_decode_tiled,
                vae_decode_tile_size=vae_decode_tile_size,
                vae_decode_tile_overlap=vae_decode_tile_overlap,
                vae_causal_split=vae_causal_split,
                dit_block_chunk=dit_block_chunk, dit_mlp_chunk=dit_mlp_chunk,
                dit_win_group=dit_win_group, dit_tile_rows=dit_tile_rows,
                dit_tile_cols=dit_tile_cols, dit_tile_overlap=dit_tile_overlap,
            )
        else:
            params = _preset_tuning(preset)
        _build_tuning_env({'params': params, 'runtime': runtime})
        print(f'[TopazTuning] {preset}: {params}')
        if runtime['cuda'] != 'native':
            print('[TopazTuning] 运行时: %s / %s / cuDNN %s' % (
                runtime['cuda'], runtime['torch'], runtime['cudnn']))
        return io.NodeOutput({'preset': preset, 'params': params, 'runtime': runtime})


class TopazStarlight:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
                "模型": (["星光 2.6", "Astra", "Astra HQ", "Astra Fast", "Astra Sharp"],
                         {"default": "星光 2.6",
                          "tooltip": "星光2.6=1.7.1引擎(官方换代后的星光)；Astra系列需≥9帧；Fast需Intel核显"}),
                "显存上限": ("FLOAT", {"default": 14.0, "min": 4.0, "max": 16.0, "step": 0.1,
                                     "tooltip": "传给神经服务器的显存上限。仅支持 resolve_memory_profile 的后端会使用；当前标量变量引擎可能忽略。低显存调优请接「Topaz 星光调优配置」"}),
                "放大倍数": ("FLOAT", {"default": 2.00, "min": 1.00, "max": 4.00, "step": 0.01,
                                       "tooltip": "输出放大倍数：1=不放大只增强；支持两位小数如 1.78/2.67（参考表里的精确倍率）；内部对齐到偶数像素"}),
                "帧率": ("FLOAT", {"default": 24, "min": 1, "max": 120, "step": 0.01,
                                 "tooltip": "和视频实际帧率一致; 支持小数, 如 23.976 / 29.97 / 59.94。"
                                            "可连接 VHS Video Info (Loaded) 的 loaded_fps 自动继承源帧率；"
                                            "未连接时使用这里的值。输出帧率由这里决定(引擎命令行不带 fps, 靠容器继承)"}),
                "增强强度": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.1,
                                       "tooltip": "细节增强力度：0.7柔和 / 1.0默认 / 1.3细节最猛"}),
                "输入质量": ("INT", {"default": 14, "min": 0, "max": 40,
                                     "tooltip": "输入编码质量（NVENC constqp，越小越无损）"}),
            },
            "optional": {
                "保底直存": ("BOOLEAN",
                            {"default": True,
                             "tooltip": "开启后, 星光引擎的输出直接写进 "
                                        "ComfyUI/output/TopazStarlight/_保底/ 并永久保留, "
                                        "不再走临时目录、不再被 finally 删除。"
                                        "后面即使内存不够转张量失败, 成品也已经在 output 里了; "
                                        "成功的话你会同时得到 保底文件 + VideoCombine 成品两个文件"}),
                "音频": ("AUDIO",
                        {"tooltip": "可选。接上后会把源音轨并进「保底文件」；"
                                    "能取得源文件路径时直接复制音轨，否则转 AAC 320k。"
                                    "不影响 VideoCombine 那条线"}),
                "中间编码": (list(ENC_PRESETS),
                            {"default": ENC_DEFAULT,
                             "tooltip": "引擎落盘用的编码。默认=星光原生 h264 qp18(直接当成品, 无二次损失)。"
                                        "想再走 VideoCombine 精编就选「无损 FFV1」, "
                                        "保住 16bit 母版的全部细节, 代价是 1~2GB 磁盘"}),
                "调优配置": ("TOPAZ_TUNING",
                            {"tooltip": "可选。连接「Topaz 星光调优配置」以启用推荐预设、自定义 chunk/tile 或隔离 CUDA13 运行时。不连接保持原生。"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    FUNCTION = "run"
    CATEGORY = "Topaz"

    @staticmethod
    def _mem_report(图像, out_frames, out_video, keep_output):
        """按真实内存模型估算峰值；不安全时返回 False。"""
        avail = _avail_phys_bytes()
        if avail is None:
            return True
        n, oh_, ow_, _ = out_frames.shape
        _, ih, iw, _ = 图像.shape
        in_f32 = ih * iw * 3 * 4                    # ComfyUI 持有的输入 IMAGE
        out_u8 = oh_ * ow_ * 3                      # 读回的输出 uint8
        out_f32 = oh_ * ow_ * 3 * 4                 # 输出 float32 张量
        chunk = 64 * out_f32                        # 分块转换缓冲(固定)
        per_frame = in_f32 + out_u8 + out_f32
        peak = n * per_frame + chunk
        GiB = 1024 ** 3
        safe = avail * 0.85
        if peak <= safe:
            return True
        max_frames = max(0, int((safe - chunk) // per_frame))
        print(f'[TopazStarlight] 内存预警: 转张量阶段峰值需 {peak/GiB:.1f} GiB, '
              f'当前可用仅 {avail/GiB:.1f} GiB (安全线 {safe/GiB:.1f} GiB)')
        print(f'[TopazStarlight] 本分辨率下建议上限 ≈ {max_frames} 帧'
              f'（当前 {n} 帧，超出 {n - max_frames} 帧）')
        if keep_output:
            print(f'[TopazStarlight] 但成品已安全落盘: {out_video}')
            print(f'[TopazStarlight] 后续建议: 用「超分(直出文件)」节点重跑, '
                  f'或让 VideoCombine 分段出片后再用 ffmpeg 拼接')
        else:
            print(f'[TopazStarlight] 建议打开「保底直存」或改用「超分(直出文件)」节点')
        return False

    def run(self, 图像, 模型, 显存上限, 放大倍数, 帧率, 增强强度, 输入质量,
            保底直存=True, 音频=None, 中间编码=ENC_DEFAULT, 调优配置=None):
        b, h, w, c = 图像.shape
        if c != 3:
            raise ValueError(f'TopazStarlight expects RGB images, got {c} channels')

        frames = (图像 * 255.0).clamp(0, 255).cpu().numpy().astype(np.uint8)
        model_id = MODEL_IDS.get(模型, "slp-26")
        enc, ext, enc_note = ENC_PRESETS.get(中间编码, ENC_PRESETS[ENC_DEFAULT])

        tag = uuid.uuid4().hex[:10]
        tmp = tempfile.gettempdir()
        in_video = os.path.join(tmp, f'topaz_in_{tag}.mp4')

        # —— 保底直存: 输出直接落盘到 output/, 全程不经过临时目录 ——
        keep_output = bool(保底直存)
        if keep_output:
            out_video = _next_output_path('TopazStarlight/_保底',
                                          name='TopazStarlight', suffix='_星光直出', ext=ext)
        else:
            out_video = os.path.join(tmp, f'topaz_out_{tag}{ext}')

        rescued = None
        try:
            print(f'[TopazStarlight] {模型} {b}帧 {w}x{h} -> {w*放大倍数}x{h*放大倍数} (x{放大倍数}) 强度{增强强度} fps={帧率}')
            print(f'[TopazStarlight] 中间编码: {中间编码} — {enc_note}')
            if keep_output:
                print(f'[TopazStarlight] 保底直存: {out_video}')
            write_frames_to_video(frames, 帧率, in_video, 输入质量)
            del frames

            with _keep_awake():
                run_starlight(in_video, out_video, 放大倍数, b, w, h, 增强强度, model_id,
                              max_gpu_mem=显存上限, ffmpeg_encoding=enc, fps=帧率,
                              tuning=调优配置)
            if keep_output:
                size_mb = os.path.getsize(out_video) / 1024 / 1024
                print(f'[TopazStarlight] ★ 保底文件已落盘: {out_video} ({size_mb:.1f} MB)')
                if 音频 is not None:
                    audio_ok, audio_mode = _attach_audio(
                        out_video, 音频, b / max(float(帧率), 1e-6), 320)
                    if not audio_ok:
                        raise RuntimeError(
                            f'保底视频已保存但音轨合并失败: {out_video}')
                    if audio_mode == 'copy':
                        print('[TopazStarlight] ★ 保底文件已复制源音轨')
                    else:
                        print('[TopazStarlight] ★ 保底文件已合并音轨 (AAC 320k)')

            out_frames = read_video_to_frames(out_video)
            print(f'[TopazStarlight] 完成: {out_frames.shape[0]}帧 @ {out_frames.shape[2]}x{out_frames.shape[1]}')

            if not self._mem_report(图像, out_frames, out_video, keep_output):
                suffix = '含音轨' if 音频 is not None else ''
                raise RuntimeError(
                    f'内存不足，已停止转 IMAGE；{suffix}保底文件已保存: {out_video}')

            tensor = _frames_to_tensor(out_frames)
            del out_frames
        except Exception:
            # 保底文件本来就在 output 里, 不用抢救; 非保底模式才抢救
            rescued = None if keep_output else _rescue(out_video, tag)
            if keep_output and os.path.isfile(out_video):
                print(f'[TopazStarlight] !! 转张量失败, 但成品已安全保存在: {out_video}')
            raise
        finally:
            _cleanup(in_video)
            if not keep_output and rescued is None:
                _cleanup(out_video)

        return (tensor,)


class TopazStarlightToFile:
    """长视频专用: 结果不进内存张量, 直接落盘 mp4 并可选合并音轨。

    与 TopazStarlight 的区别:
      - 不返回 IMAGE, 返回保存路径(STRING)
      - 峰值内存与视频长度无关(不再需要 帧数×高×宽×3×4 字节的 float32 张量)
      - 自带音轨合并, 可以完全不接 VideoCombine
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
                "模型": (["星光 2.6", "Astra", "Astra HQ", "Astra Fast", "Astra Sharp"],
                         {"default": "星光 2.6",
                          "tooltip": "星光2.6=1.7.1引擎(官方换代后的星光)；Astra系列需≥9帧；Fast需Intel核显"}),
                "显存上限": ("FLOAT", {"default": 7.5, "min": 4.0, "max": 16.0, "step": 0.1,
                                     "tooltip": "传给神经服务器的显存上限。仅支持 resolve_memory_profile 的后端会使用；当前标量变量引擎可能忽略。低显存调优请接「Topaz 星光调优配置」"}),
                "放大倍数": ("FLOAT", {"default": 2.00, "min": 1.00, "max": 4.00, "step": 0.01,
                                       "tooltip": "输出放大倍数：1=不放大只增强；支持两位小数"}),
                "帧率": ("FLOAT", {"default": 30, "min": 1, "max": 120, "step": 0.01,
                                 "tooltip": "和视频实际帧率一致; 支持小数, 如 23.976 / 29.97 / 59.94。"
                                            "可连接 VHS Video Info (Loaded) 的 loaded_fps 自动继承源帧率；"
                                            "未连接时使用手动值。输出帧率由这里决定(引擎命令行不带 fps, 靠容器继承)"}),
                "增强强度": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.1,
                                       "tooltip": "细节增强力度：0.7柔和 / 1.0默认 / 1.3细节最猛"}),
                "输入质量": ("INT", {"default": 14, "min": 0, "max": 40,
                                     "tooltip": "输入编码质量（NVENC constqp，越小越无损）"}),
                "文件名前缀": ("STRING", {"default": "TopazStarlight/",
                                          "tooltip": "保存到 ComfyUI/output/ 下的子目录+前缀, 如 TopazStarlight/"}),
                "音轨码率": ("INT", {"default": 320, "min": 64, "max": 512, "step": 32,
                                    "tooltip": "合并音轨的 AAC 码率(kbps)。没接音频时忽略"}),
            },
            "optional": {
                "音频": ("AUDIO",
                        {"tooltip": "连接后优先直接复制 VHS 源音轨；无源文件路径时转 AAC。"
                                    "直出文件模式下不会把视频读回 IMAGE"}),
                "中间编码": (list(ENC_PRESETS),
                            {"default": ENC_DEFAULT,
                             "tooltip": "引擎落盘用的编码。默认=星光原生 h264 qp18。"
                                        "选「无损 FFV1」可保住 16bit 母版全部细节, "
                                        "之后可拿这个文件再走 VideoCombine 精编, "
                                        "画质高于直接用 h264 qp18 成品。代价是 1~2GB 磁盘"}),
                "调优配置": ("TOPAZ_TUNING",
                            {"tooltip": "可选。连接「Topaz 星光调优配置」以启用推荐预设、自定义 chunk/tile 或隔离 CUDA13 运行时。不连接保持原生。"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("文件路径",)
    FUNCTION = "run"
    CATEGORY = "Topaz"
    OUTPUT_NODE = True

    def run(self, 图像, 模型, 显存上限, 放大倍数, 帧率, 增强强度, 输入质量,
            文件名前缀="TopazStarlight/", 音轨码率=320, 音频=None,
            中间编码=ENC_DEFAULT, 调优配置=None):
        b, h, w, c = 图像.shape
        if c != 3:
            raise ValueError(f'TopazStarlight expects RGB images, got {c} channels')

        frames = (图像 * 255.0).clamp(0, 255).cpu().numpy().astype(np.uint8)
        model_id = MODEL_IDS.get(模型, "slp-26")
        enc, ext, enc_note = ENC_PRESETS.get(中间编码, ENC_PRESETS[ENC_DEFAULT])

        tag = uuid.uuid4().hex[:10]
        tmp = tempfile.gettempdir()
        in_video = os.path.join(tmp, f'topaz_in_{tag}.mp4')
        out_video = os.path.join(tmp, f'topaz_out_{tag}{ext}')
        dest = None
        try:
            print(f'[TopazStarlight直出] {模型} {b}帧 {w}x{h} -> '
                  f'{int(round(w*放大倍数))}x{int(round(h*放大倍数))} (x{放大倍数}) '
                  f'强度{增强强度} fps={帧率} | 直出文件模式(不占大内存)')
            print(f'[TopazStarlight直出] 中间编码: {中间编码} — {enc_note}')
            write_frames_to_video(frames, 帧率, in_video, 输入质量)
            del frames

            with _keep_awake():
                run_starlight(in_video, out_video, 放大倍数, b, w, h, 增强强度, model_id,
                              max_gpu_mem=显存上限, ffmpeg_encoding=enc, fps=帧率,
                              tuning=调优配置)

            dest = _next_output_path(文件名前缀, ext=ext)
            shutil.move(out_video, dest)      # 直接搬走, 不读进内存
            out_video = None
            print(f'[TopazStarlight直出] 视频已保存: {dest}')

            if 音频 is not None:
                audio_ok, audio_mode = _attach_audio(
                    dest, 音频, b / max(float(帧率), 1e-6), 音轨码率)
                if not audio_ok:
                    raise RuntimeError(f'直出视频已保存但音轨合并失败: {dest}')
                if audio_mode == 'copy':
                    print('[TopazStarlight直出] 已复制源音轨')
                else:
                    print(f'[TopazStarlight直出] 音轨已合并 ({音轨码率}kbps AAC)')

            size_mb = os.path.getsize(dest) / 1024 / 1024
            print(f'[TopazStarlight直出] 完成: {dest} ({size_mb:.1f} MB)')
        finally:
            _cleanup(in_video, out_video)

        return (str(dest),)


class TopazStarlightSourceVideo:
    @classmethod
    def INPUT_TYPES(cls):
        videos = [_SOURCE_PATH_ONLY] + _input_video_names()
        return {
            "required": {
                "视频文件": (videos, {"tooltip": "从 ComfyUI/input 选择；若填写「视频路径」，路径优先。"}),
                "模型": (["星光 2.6", "Astra", "Astra HQ", "Astra Fast", "Astra Sharp"],
                         {"default": "星光 2.6",
                          "tooltip": "星光2.6=1.7.1引擎(官方换代后的星光)；Astra系列需≥9帧；Fast需Intel核显"}),
                "显存上限": ("FLOAT", {"default": 7.5, "min": 4.0, "max": 16.0, "step": 0.1,
                                     "tooltip": "传给神经服务器的显存上限。仅支持 resolve_memory_profile 的后端会使用；低显存调优请接调优节点"}),
                "放大倍数": ("FLOAT", {"default": 2.00, "min": 1.00, "max": 4.00, "step": 0.01,
                                       "tooltip": "输出尺寸 = 源视频尺寸 × 倍数；1.0=只增强不放大"}),
                "帧数上限": ("INT", {"default": 1525, "min": 0, "max": 1000000, "step": 1,
                                     "tooltip": "只处理源视频片头前 N 帧；0=处理全部。1525 对应当前源视频约61秒@25fps"}),
                "增强强度": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.1,
                                       "tooltip": "细节增强力度：0.7柔和 / 1.0默认 / 1.3细节最猛"}),
                "文件名前缀": ("STRING", {"default": "TopazStarlight/直出/",
                                          "tooltip": "保存到 ComfyUI/output/ 下的子目录+前缀"}),
                "音轨码率": ("INT", {"default": 320, "min": 64, "max": 512, "step": 32,
                                    "tooltip": "源音轨不能直接复制时的 AAC 回退码率(kbps)"}),
                "中间编码": (["h264 NVENC (手动 QP)"] + list(ENC_PRESETS),
                             {"default": "h264 NVENC (手动 QP)",
                              "tooltip": "h264 NVENC 手动 QP；也可选无损 FFV1。源视频直出不经过 IMAGE 或临时 h264 输入"}),
                "视频QP": ("INT", {"default": 18, "min": 0, "max": 51, "step": 1,
                                    "tooltip": "NVENC constqp 质量值：18=推荐高画质，数字越小码率越高；仅手动 QP 模式生效"}),
            },
            "optional": {
                "视频路径": ("STRING", {"default": "",
                                        "tooltip": "可选本地视频绝对路径，优先级高于「视频文件」下拉框；支持 mp4/mkv/mov/webm/avi/m4v/ts"}),
                "调优配置": ("TOPAZ_TUNING",
                             {"tooltip": "可选。连接「Topaz 星光调优配置」控制 chunk/tile、低显存预设或隔离运行时。不连接保持原生。"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("文件路径",)
    FUNCTION = "run"
    CATEGORY = "Topaz"
    OUTPUT_NODE = True

    def run(self, 视频文件, 模型, 显存上限, 放大倍数, 帧数上限, 增强强度,
            文件名前缀="TopazStarlight/直出/", 音轨码率=320,
            中间编码="h264 NVENC (手动 QP)", 视频QP=18,
            视频路径="", 调优配置=None):
        source = _resolve_source_video(视频文件, 视频路径)
        meta = _probe_video_meta(source)
        frames = meta['frames'] if int(帧数上限) == 0 else min(int(帧数上限), meta['frames'])
        if frames < 1:
            raise ValueError('帧数上限必须大于 0，或设为 0 处理全部帧')
        model_id = MODEL_IDS.get(模型, "slp-26")
        if 中间编码 == "h264 NVENC (手动 QP)":
            qp = max(0, min(51, int(视频QP)))
            enc = (f'-c:v h264_nvenc -profile:v high -pix_fmt yuv420p -g 30 -preset p7 '
                   f'-tune hq -rc constqp -qp {qp} -rc-lookahead 20 -spatial_aq 1 '
                   f'-aq-strength 15 -b:v 0 -bf 0')
            ext = '.mp4'
            enc_note = f'h264 NVENC constqp qp{qp}, 8bit yuv420p'
        else:
            enc, ext, enc_note = ENC_PRESETS.get(中间编码, ENC_PRESETS[ENC_DEFAULT])
        tag = uuid.uuid4().hex[:10]
        tmp = tempfile.gettempdir()
        out_tmp = os.path.join(tmp, f'topaz_source_{tag}{ext}')
        dest = None
        moved = False
        try:
            print(f'[TopazStarlight源视频] {meta["width"]}x{meta["height"]} -> '
                  f'{meta["width"] * 放大倍数:.0f}x{meta["height"] * 放大倍数:.0f} '
                  f'({frames}帧, 源FPS={meta["fps"]:.6g}, 无IMAGE缓存)')
            print(f'[TopazStarlight源视频] 编码: {enc_note}')
            with _keep_awake():
                run_starlight(source, out_tmp, 放大倍数, frames,
                              meta['width'], meta['height'], 增强强度, model_id,
                              max_gpu_mem=显存上限, ffmpeg_encoding=enc,
                              fps=meta['fps'], tuning=调优配置)
            dest = _next_output_path(文件名前缀, ext=ext)
            shutil.move(out_tmp, dest)
            moved = True
            print(f'[TopazStarlight源视频] 视频已保存: {dest}')
            if meta['has_audio']:
                mode = _mux_source_audio_auto(
                    dest, source, frames / max(meta['fps'], 1e-6), 音轨码率)
                if mode == 'none':
                    print('[TopazStarlight源视频] 源视频无音轨，输出保持无声')
                elif mode == 'copy':
                    print('[TopazStarlight源视频] 已复制源音轨')
                elif mode == 'aac':
                    print(f'[TopazStarlight源视频] 音轨已回退 AAC {音轨码率}kbps')
                else:
                    raise RuntimeError(f'源视频已保存但音轨复制/转码失败: {dest}')
            out_meta = _probe_video_meta(dest)
            print(f'[TopazStarlight源视频] 完成: {out_meta["frames"]}帧 @ '
                  f'{out_meta["width"]}x{out_meta["height"]} {out_meta["fps"]:.6g}fps')
        finally:
            if not moved:
                _cleanup(out_tmp)
        return (str(dest),)


NODE_CLASS_MAPPINGS = {
    "TopazStarlightTuning": TopazStarlightTuning,
    "TopazStarlight": TopazStarlight,
    "TopazStarlightToFile": TopazStarlightToFile,
    "TopazStarlightSourceVideo": TopazStarlightSourceVideo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TopazStarlightTuning": "Topaz 星光调优配置",
    "TopazStarlight": "Topaz 星光2.6 超分",
    "TopazStarlightToFile": "Topaz 星光2.6 超分(直出文件)",
    "TopazStarlightSourceVideo": "Topaz 星光2.6 超分(源视频直出)",
}
