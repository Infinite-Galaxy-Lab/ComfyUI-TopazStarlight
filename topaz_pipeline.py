# -*- coding: utf-8 -*-
"""Topaz Starlight pipeline - pure functions (testable outside ComfyUI).

Dual-engine support (2026-08-19):
  - neuroserver/      = 1.6.1 engine  -> 星光 2.5 (slp-25), fallback for Astra trio
  - neuroserver171/   = 1.7.1 engine  -> 星光 2.6 (slp-26), Astra family incl. Fast
Engine is chosen per model_id. Each engine uses its own ffmpeg (1.7.1 needs
its bundled build; 1.6.1 works with bin/ or system ffmpeg).
Astra-family models require >= 9 input frames on BOTH engines (short-clip path
is broken in both; verified 2026-08-19).
"""
import os, subprocess, sys, shutil, threading, tempfile, re, time, ctypes, queue
from pathlib import Path

import numpy as np

# <ComfyUI>/custom_nodes/ComfyUI-TopazStarlight/topaz_pipeline.py
_NODE_DIR  = Path(__file__).resolve().parent
_ENGINE    = Path(__file__).resolve().parent.parent.parent / 'topaz_engine'

_TVMD = _NODE_DIR / 'tvmd'          # 干净授权目录 (随节点分发, 1KB)
_TUNE_HOOK = _NODE_DIR / 'slptune' / 'sitecustomize.py'

_TUNE_ENV_PREFIXES = ('TOPAZ_TUNE_', 'SLPTUNE_', 'TOPAZ_SLP_', 'TOPAZ_RUNTIME_')
_RUNTIME_ROOT = _ENGINE.parent / 'topaz_runtimes'
_CU130_RUNTIME_ID = 'torch-2.9.1-cu130'
_CU130_RUNTIME_DIR = _RUNTIME_ROOT / _CU130_RUNTIME_ID
_CU130_STACK_DIR = _CU130_RUNTIME_DIR / 'stack'
_CU130_MANIFEST = _CU130_RUNTIME_DIR / 'manifest.json'
_CU130_MANIFEST_SHA = _CU130_MANIFEST.with_suffix('.json.sha256')
_CUDNN_924_DIR = _RUNTIME_ROOT / 'cudnn' / '9.24.1.1-cuda13'
_CUDNN_924_MANIFEST = _CUDNN_924_DIR / 'manifest.json'
_CUDNN_924_MANIFEST_SHA = _CUDNN_924_MANIFEST.with_suffix('.json.sha256')

# 模型 -> 引擎目录 / ffmpeg 目录
MODEL_ENGINE = {
    'slp-26':      ('neuroserver171', 'bin171'),   # 星光 (2.5条目=2.6权重) -> 1.7.1 引擎
    'astra':       ('neuroserver171', 'bin171'),   # Astra 家族 -> 1.7.1 引擎
    'astrahq':     ('neuroserver171', 'bin171'),
    'astrasharp':  ('neuroserver171', 'bin171'),
    'astrafast':   ('neuroserver171', 'bin171'),
}
ASTRA_MODELS = ('astra', 'astrahq', 'astrasharp', 'astrafast')
MIN_FRAMES_ASTRA = 9   # Astra 家族最短帧数 (两版引擎均验证: <9 帧走坏路径)

NS_ENC = '-c:v h264_nvenc -profile:v high -pix_fmt yuv420p -g 30 -preset p7 -tune hq -rc constqp -qp 18 -rc-lookahead 20 -spatial_aq 1 -aq-strength 15 -b:v 0 -bf 0'

def _ffmpeg_for(model_id):
    """返回 (ffmpeg.exe, ffprobe.exe) 绝对路径, 按模型选引擎配套 ffmpeg."""
    _, ff_dir = MODEL_ENGINE.get(model_id, ('neuroserver', 'bin'))
    cand = [
        _ENGINE / ff_dir / 'ffmpeg.exe',
        _ENGINE / 'bin' / 'ffmpeg.exe',
        Path(r'D:\APP\ffmpeg\bin\ffmpeg.exe'),
    ]
    for c in cand:
        if c.is_file():
            return str(c), str(c.with_name('ffprobe.exe'))
    w = shutil.which('ffmpeg')
    if w:
        return w, w.replace('ffmpeg.exe', 'ffprobe.exe')
    raise RuntimeError('ffmpeg not found - install ffmpeg or put it on PATH')


# --------------------------------------------------------------------------
# engine detection
# --------------------------------------------------------------------------

def _find_bundled(model_id='slp-26'):
    eng_dir, _ = MODEL_ENGINE.get(model_id, ('neuroserver171', 'bin171'))
    ns = _ENGINE / eng_dir / 'neuroserver.exe'
    if ns.is_file():
        tvmd = _ENGINE / 'tvmd'
        return {
            'name': 'bundled(%s)' % eng_dir,
            'ns': str(ns),
            'model_store': str(_ENGINE / 'models'),
            'tvai_dir': str(tvmd) if (tvmd / 'VR.lic').is_file() else str(_TVMD),
            'lic': str(_TVMD / 'VR.lic') if not (tvmd / 'VR.lic').is_file() else str(tvmd / 'VR.lic'),
        }
    return None


def _find_installed():
    """Detect a user-installed Topaz Video (registry InstallDir + common paths)."""
    candidates = []
    try:
        import winreg
        for hive, sub in ((winreg.HKEY_CURRENT_USER, r'Software\Topaz Labs LLC\Topaz Video'),
                          (winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Topaz Labs LLC\Topaz Video')):
            try:
                with winreg.OpenKey(hive, sub) as k:
                    val, _ = winreg.QueryValueEx(k, 'InstallDir')
                    if val:
                        candidates.append(Path(val))
            except OSError:
                pass
    except Exception:
        pass
    for base in (Path(os.environ.get('ProgramFiles', 'C:\\Program Files')),
                 Path(os.environ.get('ProgramFiles(x86)', 'C:\\Program Files (x86)')),
                 Path('C:/Program Files'), Path('D:/')):
        candidates.append(base / 'Topaz Labs LLC' / 'Topaz Video')

    for cand in candidates:
        ns = cand / 'neuroserver' / 'neuroserver.exe'
        if not ns.is_file():
            continue
        model_store = None
        for m in (cand / 'models' / 'models', cand / 'models',
                  Path('C:/ProgramData/Topaz Labs LLC/Topaz Video/models')):
            if (m / 'slp25').is_dir() or (m / 'slp26').is_dir():
                model_store = str(m)
                break
        if model_store is None:
            continue
        return {
            'name': 'installed@%s' % cand,
            'ns': str(ns),
            'model_store': model_store,
            'tvai_dir': None,
            'lic': None,
        }
    return None


def _resolve_engine(model_id='slp-26'):
    mode = os.environ.get('TOPAZ_ENGINE_MODE', '').lower()
    if mode == 'detected':
        e = _find_installed() or _find_bundled(model_id)
    else:  # bundled first
        e = _find_bundled(model_id) or _find_installed()
    if e is None:
        raise RuntimeError(
            '未找到星光引擎: 请把 topaz_engine 放在 ComfyUI 目录下, '
            '或在本机安装 Topaz Video (节点会自动识别)')
    return e


def _ensure_tvmd():
    if not (_TVMD / 'VR.lic').is_file():
        _TVMD.mkdir(parents=True, exist_ok=True)
        for cand in (_ENGINE / 'tvmd',):
            if (cand / 'VR.lic').is_file():
                shutil.copy(cand / 'VR.lic', _TVMD / 'VR.lic')
                shutil.copy(cand / 'VR.lic', _TVMD / 'Topaz.lic')
                break


def engine_info(model_id='slp-26'):
    e = _resolve_engine(model_id)
    return e['name'], e['ns'], e['model_store']


def _node_ffmpeg():
    """节点自用 ffmpeg (写临时视频/读回输出): 固定用 bin/ 全功能版 (软解h264).
    bin171 是 1.7.1 引擎特供 (禁软解, 带 tvai_up), 不能用于节点读写."""
    cand = [_ENGINE / 'bin' / 'ffmpeg.exe', _ENGINE / 'bin171' / 'ffmpeg.exe',
            Path(r'D:\APP\ffmpeg\bin\ffmpeg.exe')]
    for c in cand:
        if c.is_file():
            return str(c), str(c.with_name('ffprobe.exe'))
    w = shutil.which('ffmpeg')
    if w:
        return w, w.replace('ffmpeg.exe', 'ffprobe.exe')
    raise RuntimeError('ffmpeg not found - install ffmpeg or put it on PATH')


def write_frames_to_video(frames_uint8, fps, path, qp=14):
    """frames_uint8: (B,H,W,3) uint8 RGB -> h264 mp4 (nvenc, high quality)."""
    ffmpeg, _ = _node_ffmpeg()
    b, h, w, c = frames_uint8.shape
    cmd = [ffmpeg, '-y', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
           '-c:v', 'h264_nvenc', '-preset', 'p7', '-tune', 'hq',
           '-rc', 'constqp', '-qp', str(qp), '-pix_fmt', 'yuv420p', path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        chunk = max(1, int(os.environ.get('TOPAZ_INPUT_WRITE_CHUNK', '64')))
    except ValueError:
        chunk = 64
    try:
        for start in range(0, b, chunk):
            block = np.ascontiguousarray(frames_uint8[start:start + chunk])
            p.stdin.write(block.tobytes())
        p.stdin.close()
        err = p.stderr.read()
        p.wait()
    except Exception:
        if p.poll() is None:
            p.kill()
        p.wait()
        raise
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg encode failed: {err.decode(errors="replace")[:300]}')


# --------------------------------------------------------------------------
# 引擎运行期观测: 卡顿取证 + 防睡眠
# --------------------------------------------------------------------------

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001      # 只防睡眠, 不锁屏幕(允许黑屏)
_ES_DISPLAY_REQUIRED = 0x00000002     # 故意不用: 用户明确要求允许黑屏


class _keep_awake:
    """处理期间阻止系统睡眠(允许屏幕照常黑屏)。

    用 Windows SetThreadExecutionState, ES_CONTINUOUS 是线程级属性,
    因此必须保证 __exit__ 在同一线程恢复, 否则该线程会终身阻止睡眠。
    非 Windows 或 API 不可用时静默跳过。
    """

    def __init__(self, log=print):
        self._log = log
        self._ok = False
        self._stop = None
        self._th = None

    def __enter__(self):
        if sys.platform != 'win32':
            return self
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
            self._ok = True
        except Exception as e:
            self._log(f'  [Topaz] 保活不可用(忽略): {e}')
            return self
        # 心跳续期, 防状态被系统/驱动重置
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._beat, daemon=True)
        self._th.start()
        self._log('  [Topaz] 已启动防睡眠(允许黑屏), 处理结束后自动解除')
        return self

    def _beat(self):
        import ctypes
        while not self._stop.wait(60):
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
            except Exception:
                return

    def __exit__(self, *a):
        if self._stop:
            self._stop.set()
        if self._ok:
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
                self._ok = False
            except Exception:
                pass
        return False


def _mem_status():
    """(可用物理内存字节, 内存占用率) ; 失败返回 (None, None)."""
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
        return int(m.ullAvailPhys), int(m.dwMemoryLoad)
    except Exception:
        return None, None


def _disk_free_gib(path):
    """磁盘剩余 GiB; 路径可能还不存在, 向上找最近的可用祖先目录。"""
    try:
        p = os.path.abspath(path)
        while p and not os.path.isdir(p):
            parent = os.path.dirname(p)
            if parent == p:
                break
            p = parent
        return shutil.disk_usage(p or os.path.abspath(os.sep)).free / 1024 ** 3
    except Exception:
        return None


def _stall_snapshot(out_path, elapsed, prev_frame, frame, dt, log):
    """引擎卡顿超过阈值时, 打印内存/磁盘/进程快照, 便于事后定位元凶。"""
    GiB = 1024 ** 3
    avail, load = _mem_status()
    parts = [f'⚠ 卡顿 {dt:.0f}s 无进展 (frame {prev_frame}->{frame})',
             f'已用时 {elapsed/60:.0f} 分']
    if avail is not None:
        parts.append(f'可用内存 {avail/GiB:.1f} GiB (占用 {load}%)')
    for label, path in (('输出盘', out_path), ('temp盘', tempfile.gettempdir())):
        free = _disk_free_gib(path)
        if free is not None:
            parts.append(f'{label}剩余 {free:.1f} GiB')
    log('  [Topaz] ' + ' | '.join(parts))
    try:
        import psutil
        import time as _time
        procs = list(psutil.process_iter(['pid', 'name']))
        for p in procs:                    # 先采一次做基准, 否则 cpu_percent 恒为 0
            try:
                p.cpu_percent()
            except Exception:
                pass
        _time.sleep(0.1)
        ranked = []
        for p in procs:
            try:
                c, n = p.cpu_percent(), (p.info['name'] or '?')
                if c > 0 and n.lower() not in ('system idle process', 'system', 'registry'):
                    ranked.append((c, n))
            except Exception:
                pass
        ranked.sort(reverse=True)
        top = [f'{n}({c:.0f}%)' for c, n in ranked[:3]]
        if top:
            log('  [Topaz] 当前 CPU 占用: ' + ', '.join(top))
    except ImportError:
        pass  # 没装 psutil 就跳过进程列表
    except Exception as e:
        log(f'  [Topaz] 进程快照失败(忽略): {e}')


def _clear_tuning_env(env):
    for key in tuple(env):
        if key.startswith(_TUNE_ENV_PREFIXES):
            env.pop(key, None)


def _safe_log(log, text):
    text = text.replace('\ufffd', '?')
    try:
        log(text)
    except UnicodeEncodeError:
        log(text.encode('ascii', 'backslashreplace').decode('ascii'))


def _sidecar_sha(path):
    with open(path, 'r', encoding='ascii') as handle:
        value = handle.read().split()[0].strip().lower()
    if len(value) != 64 or any(ch not in '0123456789abcdef' for ch in value):
        raise ValueError(f'运行时 SHA256 文件无效: {path}')
    return value


def _runtime_env(runtime):
    if not isinstance(runtime, dict):
        return {}
    cuda = str(runtime.get('cuda', 'native'))
    torch = str(runtime.get('torch', '2.7.0+cu128'))
    cudnn = str(runtime.get('cudnn', 'engine'))
    if cuda == 'native':
        if torch != '2.7.0+cu128' or cudnn != 'engine':
            raise ValueError('原生 CUDA 只能搭配 PyTorch 2.7.0+cu128 和引擎当前 cuDNN')
        return {}
    if cuda != 'cu130':
        raise ValueError(f'未知 CUDA 运行时: {cuda}')
    if torch != '2.9.1+cu130':
        raise ValueError('CUDA 13 隔离运行时只能搭配 PyTorch 2.9.1+cu130')
    if cudnn == '9.12.0.46':
        cudnn_mode = 'bundled'
        cudnn_dir = ''
        cudnn_manifest = ''
        cudnn_manifest_sha = ''
    elif cudnn == '9.24.1.1':
        cudnn_mode = 'external'
        cudnn_dir = str(_CUDNN_924_DIR)
        cudnn_manifest = str(_CUDNN_924_MANIFEST)
        cudnn_manifest_sha = _sidecar_sha(_CUDNN_924_MANIFEST_SHA)
    else:
        raise ValueError(f'CUDA 13 不支持 cuDNN {cudnn}; 可选 9.12.0.46 或 9.24.1.1')

    required = (_CU130_STACK_DIR / 'torch' / '__init__.py', _CU130_MANIFEST,
                _CU130_MANIFEST_SHA)
    missing = [str(path) for path in required if not path.is_file()]
    if cudnn_mode == 'external':
        missing.extend(str(path) for path in (_CUDNN_924_MANIFEST, _CUDNN_924_MANIFEST_SHA,
                                               _CUDNN_924_DIR / 'bin' / 'x64')
                       if not path.exists())
    if missing:
        raise RuntimeError('CUDA 13 隔离运行时文件缺失: ' + '; '.join(missing))

    return {
        'TOPAZ_RUNTIME_ACTIVE': '1',
        'TOPAZ_RUNTIME_ID': _CU130_RUNTIME_ID,
        'TOPAZ_RUNTIME_STACK': str(_CU130_STACK_DIR),
        'TOPAZ_RUNTIME_MANIFEST': str(_CU130_MANIFEST),
        'TOPAZ_RUNTIME_MANIFEST_SHA256': _sidecar_sha(_CU130_MANIFEST_SHA),
        'TOPAZ_RUNTIME_TORCH_VERSION': torch,
        'TOPAZ_RUNTIME_CUDA_VERSION': '13.0',
        'TOPAZ_RUNTIME_CUDNN_VERSION': cudnn,
        'TOPAZ_RUNTIME_CUDNN_MODE': cudnn_mode,
        'TOPAZ_RUNTIME_CUDNN_DIR': cudnn_dir,
        'TOPAZ_RUNTIME_CUDNN_MANIFEST': cudnn_manifest,
        'TOPAZ_RUNTIME_CUDNN_MANIFEST_SHA256': cudnn_manifest_sha,
    }


def _build_tuning_env(tuning):
    params = tuning.get('params') if isinstance(tuning, dict) else None
    runtime = tuning.get('runtime') if isinstance(tuning, dict) else None
    runtime_updates = _runtime_env(runtime)
    if not isinstance(params, dict) or not params:
        return runtime_updates

    chunk = int(params.get('chunk_size', 121))
    overlap = int(params.get('overlap', 21))
    if chunk < 5 or (chunk - 1) % 4:
        raise ValueError(f'调优时间块必须满足 4n+1 且至少 5 帧: {chunk}')
    if overlap < 0 or overlap >= chunk:
        raise ValueError(f'调优时间重叠必须小于时间块: overlap={overlap}, chunk={chunk}')

    out = dict(runtime_updates)
    out.update({
        'TOPAZ_TUNE_ACTIVE': '1',
        'TOPAZ_TUNE_CHUNK_SIZE': str(chunk),
        'TOPAZ_TUNE_OVERLAP': str(overlap),
    })
    if 'vae_conv_max_mem' in params:
        cap = float(params['vae_conv_max_mem'])
        if cap < 0:
            raise ValueError(f'VAE 单层显存上限不能为负数: {cap}')
        out['TOPAZ_TUNE_VAE_CONV_MAX_MEM'] = f'{cap:g}'

    for stage in ('encode', 'decode'):
        tiled_key = f'vae_{stage}_tiled'
        size_key = f'vae_{stage}_tile_size'
        overlap_key = f'vae_{stage}_tile_overlap'
        if tiled_key in params:
            out[f'TOPAZ_TUNE_VAE_{stage.upper()}_TILED'] = '1' if params[tiled_key] else '0'
        if size_key in params:
            size = int(params[size_key])
            if size < 128:
                raise ValueError(f'VAE {stage} tile 不能小于 128: {size}')
            out[f'TOPAZ_TUNE_VAE_{stage.upper()}_TILE_SIZE'] = str(size)
        if overlap_key in params:
            tile_overlap = int(params[overlap_key])
            size = int(params.get(size_key, 640 if stage == 'encode' else 480))
            if tile_overlap < 0 or tile_overlap >= size:
                raise ValueError(f'VAE {stage} tile 重叠必须小于 tile: {tile_overlap} / {size}')
            out[f'TOPAZ_TUNE_VAE_{stage.upper()}_TILE_OVERLAP'] = str(tile_overlap)

    if 'vae_causal_split' in params:
        split = int(params['vae_causal_split'])
        if split < 4 or split % 4:
            raise ValueError(f'VAE causal split 必须是至少为 4 的 4 的倍数: {split}')
        out['TOPAZ_TUNE_VAE_CAUSAL_SPLIT'] = str(split)

    for key, env_key, minimum in (
        ('dit_block_chunk', 'TOPAZ_TUNE_DIT_BLOCK_CHUNK', 1),
        ('dit_mlp_chunk', 'TOPAZ_TUNE_DIT_MLP_CHUNK', 1),
        ('dit_win_group', 'TOPAZ_TUNE_DIT_WIN_GROUP', 1),
    ):
        if key in params:
            value = int(params[key])
            if value < minimum:
                raise ValueError(f'{key} 不能小于 {minimum}: {value}')
            out[env_key] = str(value)

    if 'dit_tiles' in params:
        tiles = params['dit_tiles']
        if not isinstance(tiles, (list, tuple)) or len(tiles) != 2:
            raise ValueError(f'dit_tiles 必须是 (rows, cols): {tiles!r}')
        rows, cols = int(tiles[0]), int(tiles[1])
        if (rows, cols) != (0, 0):
            if not (1 <= rows <= 4 and 1 <= cols <= 4):
                raise ValueError('DiT tile 行列必须同时为 0(auto) 或 1..4')
            out['TOPAZ_TUNE_DIT_TILES'] = f'{rows},{cols}'

    if 'dit_tile_overlap' in params:
        overlap_ratio = float(params['dit_tile_overlap'])
        if not 0 <= overlap_ratio <= 0.5:
            raise ValueError(f'DiT tile overlap 必须在 0..0.5: {overlap_ratio}')
        out['TOPAZ_TUNE_DIT_TILE_OVERLAP'] = f'{overlap_ratio:g}'
    return out


def _apply_tuning_env(env, tuning, log):
    updates = _build_tuning_env(tuning)
    if not updates:
        return False
    if not _TUNE_HOOK.is_file():
        log(f'  [slp-tune] 调优 hook 缺失, 使用原生参数: {_TUNE_HOOK}')
        return False
    current = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = str(_TUNE_HOOK.parent) + (os.pathsep + current if current else '')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env.update(updates)
    runtime_keys = ('TOPAZ_RUNTIME_TORCH_VERSION', 'TOPAZ_RUNTIME_CUDA_VERSION',
                    'TOPAZ_RUNTIME_CUDNN_VERSION')
    if updates.get('TOPAZ_RUNTIME_ACTIVE') == '1':
        runtime_shown = ', '.join(f'{key}={updates[key]}' for key in runtime_keys)
        log(f'  [topaz-runtime] 请求运行时: {runtime_shown}')
    shown = ', '.join(f'{k}={v}' for k, v in updates.items()
                      if k != 'TOPAZ_TUNE_ACTIVE' and not k.startswith('TOPAZ_RUNTIME_'))
    if shown:
        log(f'  [slp-tune] 请求参数: {shown}')
    return True


def _create_kill_job(proc):
    if sys.platform != 'win32':
        return None
    try:
        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ('ReadOperationCount', ctypes.c_ulonglong),
                ('WriteOperationCount', ctypes.c_ulonglong),
                ('OtherOperationCount', ctypes.c_ulonglong),
                ('ReadTransferCount', ctypes.c_ulonglong),
                ('WriteTransferCount', ctypes.c_ulonglong),
                ('OtherTransferCount', ctypes.c_ulonglong),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ('PerProcessUserTimeLimit', ctypes.c_longlong),
                ('PerJobUserTimeLimit', ctypes.c_longlong),
                ('LimitFlags', ctypes.c_ulong),
                ('MinimumWorkingSetSize', ctypes.c_size_t),
                ('MaximumWorkingSetSize', ctypes.c_size_t),
                ('ActiveProcessLimit', ctypes.c_ulong),
                ('Affinity', ctypes.c_size_t),
                ('PriorityClass', ctypes.c_ulong),
                ('SchedulingClass', ctypes.c_ulong),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ('BasicLimitInformation', JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ('IoInfo', IO_COUNTERS),
                ('ProcessMemoryLimit', ctypes.c_size_t),
                ('JobMemoryLimit', ctypes.c_size_t),
                ('PeakProcessMemoryUsed', ctypes.c_size_t),
                ('PeakJobMemoryUsed', ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        kernel32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                     ctypes.c_void_p, ctypes.c_ulong]
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            kernel32.CloseHandle(job)
            return None
        if not kernel32.AssignProcessToJobObject(job, int(proc._handle)):
            kernel32.CloseHandle(job)
            return None
        return job
    except (AttributeError, OSError):
        return None


def _close_job(job):
    if job:
        kernel32 = ctypes.WinDLL('kernel32')
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle(job)


def _terminate_process(proc, job):
    if job:
        kernel32 = ctypes.WinDLL('kernel32')
        kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.TerminateJobObject(job, 1)
    elif sys.platform == 'win32':
        subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_starlight(in_path, out_path, scale, frames, w, h, strength=1.0, model_id='slp-26', log=print,
                  max_gpu_mem=16, ffmpeg_encoding=None, fps=None, tuning=None):
    """Run the Topaz neuroserver on a video file (engine chosen per model_id).

    ffmpeg_encoding: 覆盖引擎最终的落盘编码参数。
        默认 None = 用 NS_ENC (h264_nvenc constqp qp18, yuv420p)。
        传自定义字符串可输出无损中间片 (如 ffv1), 供后续 VideoCombine 二次精编。
    fps: 输出帧率。默认不往命令行加 -r (实测输出会继承输入容器),
        仅当环境变量 TOPAZ_FORCE_OUT_FPS=1 时才追加 '-r {fps}', 保证显式。
    tuning: TopazStarlightTuning 输出的配置。None=原生, 通过 sitecustomize
        只修改当前 neuroserver 子进程。
    """
    if model_id in ASTRA_MODELS and frames < MIN_FRAMES_ASTRA:
        raise RuntimeError(
            f'Astra 系列模型需要至少 {MIN_FRAMES_ASTRA} 帧输入 (当前 {frames} 帧), '
            '两版引擎的短视频路径均存在缺陷。请用更长的视频 (或提高帧率)。')

    eng = _resolve_engine(model_id)
    ffmpeg, ffprobe = _ffmpeg_for(model_id)
    env = os.environ.copy()
    _clear_tuning_env(env)
    # 神经服务器内部也会调 ffmpeg/ffprobe，子进程 PATH 必须能找到 (1.7.1 必须自带版)
    env['PATH'] = str(Path(ffmpeg).parent) + os.pathsep + env.get('PATH', '')
    env['TOPAZ_MODEL_STORE'] = eng['model_store']
    if eng['tvai_dir']:
        env['TVAI_MODEL_DIR'] = eng['tvai_dir']
        env['TOPAZLABS_LICENSE'] = eng['lic']
    else:
        env.pop('TVAI_MODEL_DIR', None)
        env.pop('TOPAZLABS_LICENSE', None)
    _apply_tuning_env(env, tuning, log)
    if model_id == 'slp-26':
        # 1.7.1 GUI 原版参数: 星光带 softness(默认1), Astra 家族不带
        filters = '[{"model": "%s", "enhancement_strength": %s, "softness": 1}]' % (model_id, strength)
    else:
        filters = '[{"model": "%s", "enhancement_strength": %s}]' % (model_id, strength)
    log('  [Topaz] 模型: %s' % model_id)
    # 输出尺寸取整并对齐到偶数（h264/yuv420p 要求偶数宽高）
    ow = int(round(w * scale)); ow += ow % 2
    oh = int(round(h * scale)); oh += oh % 2
    enc = ffmpeg_encoding or NS_ENC
    if fps and os.environ.get('TOPAZ_FORCE_OUT_FPS') == '1':
        # 默认关闭: 实测输出继承输入容器; 只在确认需要时才显式加 -r
        enc = f'{enc} -r {float(fps):.6g}'
        log('  [Topaz] 显式输出帧率: %s' % fps)
    cmd = [eng['ns'], '--once',
           '--input-path', in_path,
           '--output-path', out_path,
           '--start-frame-idx', '0',
           '--end-frame-idx', str(frames),
           '--max-gpu-mem', str(max_gpu_mem),
           '--filters', filters,
           '--output-width', str(ow),
           '--output-height', str(oh),
           '--upscale-factor', str(scale),
           '--ffmpeg-encoding', enc]
    if ffmpeg_encoding:
        log('  [Topaz] 自定义落盘编码: %s' % enc)
    log('  [Topaz] 引擎: %s' % eng['name'])
    log('  [Topaz] 模型目录: %s' % eng['model_store'])
    log('  [Topaz] 开始处理 ...')
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == 'win32' else 0
    proc = subprocess.Popen(cmd, env=env, cwd=str(Path(eng['ns']).parent),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding='utf-8', errors='replace', creationflags=creationflags)
    job = _create_kill_job(proc)
    # —— 卡顿取证: 2026-09-02 出现过 3.9h 无进展, 当时无任何现场信息可查 ——
    stall_th = 120
    try:
        stall_th = max(30, int(os.environ.get('TOPAZ_STALL_WARN_SEC', '120')))
    except ValueError:
        pass
    try:
        no_progress_limit = max(stall_th, int(os.environ.get('TOPAZ_NO_PROGRESS_TIMEOUT_SEC', '1200')))
    except ValueError:
        no_progress_limit = 1200
    t0 = time.time()
    last_activity = last_progress = last_warn = time.time()
    last_frame = None
    lines = queue.Queue()

    def read_output():
        try:
            for output_line in proc.stdout:
                lines.put(output_line)
        finally:
            lines.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    try:
        while True:
            try:
                line = lines.get(timeout=1.0)
            except queue.Empty:
                now = time.time()
                timed_out = now - (last_progress if last_frame is not None else last_activity) > no_progress_limit
                if timed_out:
                    _terminate_process(proc, job)
                    raise RuntimeError(
                        f'neuroserver 无进展超过 {no_progress_limit}s, 已终止 '
                        f'(frame={last_frame})')
                continue
            if line is None:
                break
            line = line.rstrip()
            if not line:
                continue
            now = time.time()
            last_activity = now
            match = re.search(r'"frame":\s*(\d+)', line)
            if match:
                cur = int(match.group(1))
                if last_frame is None or cur != last_frame:
                    last_frame = cur
                    last_progress = now
                    last_warn = now
                elif now - last_progress > stall_th and now - last_warn > stall_th:
                    _stall_snapshot(out_path, now - t0, last_frame, cur, now - last_progress, log)
                    last_warn = now
            elif last_frame is not None and now - last_progress > stall_th and now - last_warn > stall_th:
                _stall_snapshot(out_path, now - t0, last_frame, last_frame, now - last_progress, log)
                last_warn = now
            _safe_log(log, '  [Topaz] ' + line)
        proc.wait()
    except Exception:
        if proc.poll() is None:
            _terminate_process(proc, job)
        raise
    finally:
        _close_job(job)
    if proc.returncode != 0:
        raise RuntimeError(f'neuroserver failed (exit {proc.returncode})')
    if not os.path.isfile(out_path):
        raise RuntimeError('neuroserver produced no output file')


def read_video_to_frames(path):
    """mp4 -> (B,H,W,3) uint8 RGB numpy array."""
    import numpy as np
    ffmpeg, ffprobe = _node_ffmpeg()
    probe = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0',
                            '-show_entries', 'stream=width,height',
                            '-of', 'csv=p=0', path], capture_output=True, text=True)
    w, h = probe.stdout.strip().split(',')
    w, h = int(w), int(h)
    p = subprocess.run([ffmpeg, '-loglevel', 'error', '-i', path,
                        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                       capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg decode failed: {p.stderr.decode(errors="replace")[:300]}')
    raw = np.frombuffer(p.stdout, dtype=np.uint8)
    n = raw.size // (w * h * 3)
    return raw[: n * w * h * 3].reshape(n, h, w, 3)
