# -*- coding: utf-8 -*-
"""Topaz SLP 2.6 child-process tuning and runtime bootstrap; process-local."""
import ctypes
import functools
import glob
import hashlib
import importlib.machinery
import inspect
import json
import math
import os
import re
import sys

_TARGET_MODULE = "models.slp25.m0vm5nn8kicb"
_TARGET_SIZE = 563200
_TARGET_SHA256 = "cd39faaf9b4a847eb8df1ffbc536beca2ef99757a62962829bdc1fb967ab760a"
_VAE_PREFIX = "models.slp25.src.models.video_vae_v3"
_MISSING = object()
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_skip_reported = False
_target_done = False


def _stderr(message):
    try:
        print(message, file=sys.stderr, flush=True)
    except Exception:
        pass


def _skip(reason):
    global _skip_reported
    if _skip_reported:
        return
    _skip_reported = True
    _stderr("[slp-tune] skip " + reason)


def _fail(reason):
    text = " ".join(str(reason).split()) or "unknown error"
    _stderr("[slp-tune] failed " + text + "; native fallback")


_CUDNN_DLL_RE = re.compile(r"cudnn(?:_[a-z0-9_]+)?64_9\.dll", re.IGNORECASE)
_RUNTIME_HANDLES = []


def _runtime_abort(reason):
    text = " ".join(str(reason).split()) or "unknown error"
    _stderr("[topaz-runtime] failed " + text + "; process aborted")
    os._exit(86)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_manifest(path, expected_sha, root):
    manifest = os.path.abspath(path)
    if _sha256_file(manifest) != expected_sha.lower():
        raise RuntimeError("manifest SHA256 mismatch: " + manifest)
    with open(manifest, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("files")
    if not isinstance(records, list):
        raise RuntimeError("manifest has no files inventory: " + manifest)
    root = os.path.abspath(root)
    inventory = {}
    for record in records:
        rel = record.get("path") if isinstance(record, dict) else None
        if not isinstance(rel, str) or not rel or os.path.isabs(rel):
            raise RuntimeError("invalid manifest path")
        full = os.path.abspath(os.path.join(root, rel.replace("/", os.sep)))
        if os.path.commonpath((root, full)) != root:
            raise RuntimeError("manifest path escaped runtime root: " + rel)
        inventory[rel.replace("\\", "/")] = record
    return payload, inventory


def _verify_entries(root, inventory, names):
    for name in names:
        record = inventory.get(name)
        if record is None:
            raise RuntimeError("runtime inventory is missing " + name)
        path = os.path.join(root, name.replace("/", os.sep))
        if not os.path.isfile(path):
            raise RuntimeError("runtime file is missing: " + path)
        if os.path.getsize(path) != int(record.get("size", -1)):
            raise RuntimeError("runtime size mismatch: " + path)
        if _sha256_file(path).lower() != str(record.get("sha256", "")).lower():
            raise RuntimeError("runtime SHA256 mismatch: " + path)


def _loaded_module_path(name):
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    handle = kernel32.GetModuleHandleW(name)
    if not handle:
        return None
    kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    kernel32.GetModuleFileNameW.restype = ctypes.c_uint32
    buffer = ctypes.create_unicode_buffer(32768)
    size = kernel32.GetModuleFileNameW(handle, buffer, len(buffer))
    if not size:
        raise RuntimeError("cannot read loaded module path: " + name)
    return os.path.abspath(buffer.value)


def _inside(path, root):
    return bool(path) and os.path.commonpath((os.path.abspath(path), os.path.abspath(root))) == os.path.abspath(root)


def _preload_cudnn(root, inventory):
    dlls = []
    for rel in inventory:
        name = os.path.basename(rel)
        if _CUDNN_DLL_RE.fullmatch(name):
            dlls.append((name.lower() == "cudnn64_9.dll", rel))
    if not dlls:
        raise RuntimeError("cuDNN inventory has no DLLs")
    dll_dir = os.path.abspath(os.path.join(root, "bin", "x64"))
    _RUNTIME_HANDLES.append(os.add_dll_directory(dll_dir))
    for _, rel in sorted(dlls):
        path = os.path.join(root, rel.replace("/", os.sep))
        _RUNTIME_HANDLES.append(ctypes.WinDLL(path))


def _activate_managed_runtime():
    if os.environ.get("TOPAZ_RUNTIME_ACTIVE") != "1":
        return
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("managed runtime requires Windows CPython 3.12")
    stack = os.path.abspath(os.environ["TOPAZ_RUNTIME_STACK"])
    manifest_path = os.environ["TOPAZ_RUNTIME_MANIFEST"]
    manifest_sha = os.environ["TOPAZ_RUNTIME_MANIFEST_SHA256"]
    torch_expected = os.environ["TOPAZ_RUNTIME_TORCH_VERSION"]
    cuda_expected = os.environ["TOPAZ_RUNTIME_CUDA_VERSION"]
    cudnn_mode = os.environ["TOPAZ_RUNTIME_CUDNN_MODE"]
    cudnn_version = os.environ["TOPAZ_RUNTIME_CUDNN_VERSION"]
    payload, inventory = _load_manifest(manifest_path, manifest_sha, stack)
    if payload.get("runtime_id") != os.environ.get("TOPAZ_RUNTIME_ID"):
        raise RuntimeError("runtime id mismatch")
    if payload.get("torch") != torch_expected or payload.get("cuda") != cuda_expected:
        raise RuntimeError("runtime manifest version mismatch")
    critical = [
        "torch/__init__.py", "torch/version.py", "torch/lib/torch_cuda.dll",
        "torch/lib/cudart64_13.dll", "torch/lib/cublas64_13.dll",
        "torchvision/__init__.py", "xformers/__init__.py", "triton/__init__.py",
    ]
    if cudnn_mode == "bundled":
        critical.extend(name for name in inventory
                        if _CUDNN_DLL_RE.fullmatch(os.path.basename(name)))
    _verify_entries(stack, inventory, critical)

    torch_lib = os.path.join(stack, "torch", "lib")
    _RUNTIME_HANDLES.append(os.add_dll_directory(torch_lib))
    cudnn_root = ""
    if cudnn_mode == "external":
        cudnn_root = os.path.abspath(os.environ["TOPAZ_RUNTIME_CUDNN_DIR"])
        cudnn_payload, cudnn_inventory = _load_manifest(
            os.environ["TOPAZ_RUNTIME_CUDNN_MANIFEST"],
            os.environ["TOPAZ_RUNTIME_CUDNN_MANIFEST_SHA256"], cudnn_root)
        if cudnn_payload.get("version") != cudnn_version:
            raise RuntimeError("cuDNN manifest version mismatch")
        _verify_entries(cudnn_root, cudnn_inventory, list(cudnn_inventory))
        _preload_cudnn(cudnn_root, cudnn_inventory)
    elif cudnn_mode != "bundled":
        raise RuntimeError("unknown cuDNN mode: " + cudnn_mode)

    original_glob = glob.glob

    def filtered_glob(pattern, *args, **kwargs):
        matches = original_glob(pattern, *args, **kwargs)
        if cudnn_mode != "external":
            return matches
        if (os.path.normcase(os.path.abspath(os.path.dirname(pattern))) == os.path.normcase(torch_lib)
                and os.path.basename(pattern).lower() == "*.dll"):
            return [path for path in matches
                    if not _CUDNN_DLL_RE.fullmatch(os.path.basename(path))]
        return matches

    if stack not in sys.path:
        sys.path.insert(0, stack)
    glob.glob = filtered_glob
    try:
        import torch
    finally:
        glob.glob = original_glob
    import torchvision
    import xformers
    import triton

    if str(torch.__version__) != torch_expected or str(torch.version.cuda) != cuda_expected:
        raise RuntimeError("loaded PyTorch/CUDA version mismatch: %s / %s" % (
            torch.__version__, torch.version.cuda))
    for module in (torch, torchvision, xformers, triton):
        if not _inside(getattr(module, "__file__", None), stack):
            raise RuntimeError("module loaded outside runtime stack: " + repr(getattr(module, "__file__", None)))

    expected_cudnn = {"9.12.0.46": 91200, "9.24.1.1": 92401}.get(cudnn_version)
    actual_cudnn = torch.backends.cudnn.version()
    if expected_cudnn is None or int(actual_cudnn) != expected_cudnn:
        raise RuntimeError("cuDNN version mismatch: expected %s, got %s" % (cudnn_version, actual_cudnn))
    expected_dir = cudnn_root if cudnn_mode == "external" else torch_lib
    for dll_name in ("cudnn64_9.dll", "cudart64_13.dll", "torch_cuda.dll"):
        loaded = _loaded_module_path(dll_name)
        if not loaded:
            raise RuntimeError("required DLL was not loaded: " + dll_name)
        if dll_name == "cudnn64_9.dll":
            if os.path.normcase(os.path.dirname(loaded)) != os.path.normcase(
                    os.path.join(expected_dir, "bin", "x64") if cudnn_mode == "external" else expected_dir):
                raise RuntimeError("cuDNN loaded outside selected runtime: " + loaded)
        elif not _inside(loaded, torch_lib):
            raise RuntimeError("CUDA DLL loaded outside runtime: " + loaded)
    _stderr("[topaz-runtime] loaded torch=%s cuda=%s cudnn=%s cudnn_path=%s" % (
        torch.__version__, torch.version.cuda, actual_cudnn, _loaded_module_path("cudnn64_9.dll")))


def _env_int(name):
    raw = os.environ.get(name)
    if raw is None:
        return None
    text = raw.strip()
    if not _INT_RE.fullmatch(text):
        raise ValueError(name + " must be an integer")
    return int(text, 10)


def _env_float(name):
    raw = os.environ.get(name)
    if raw is None:
        return None
    text = raw.strip()
    if not _FLOAT_RE.fullmatch(text):
        raise ValueError(name + " must be a finite number")
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(name + " must be a finite number")
    return value


def _native_int(module, name):
    value = getattr(module, name, None)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(name + " is not an integer")
    return value


def _parse_dit_tiles(raw):
    text = raw.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError("TOPAZ_TUNE_DIT_TILES must be rows,cols")
    values = []
    for part in parts:
        part = part.strip()
        if not _INT_RE.fullmatch(part):
            raise ValueError("TOPAZ_TUNE_DIT_TILES must be rows,cols")
        values.append(int(part, 10))
    rows, cols = values
    if not ((rows == 0 and cols == 0) or (1 <= rows <= 4 and 1 <= cols <= 4)):
        raise ValueError("TOPAZ_TUNE_DIT_TILES must be (0,0) or both values in 1..4")
    return rows, cols


def _collect_settings(module):
    settings = {}

    chunk = _env_int("TOPAZ_TUNE_CHUNK_SIZE")
    overlap = _env_int("TOPAZ_TUNE_OVERLAP")
    if chunk is not None:
        if chunk < 5 or (chunk - 1) % 4 != 0:
            raise ValueError("TOPAZ_TUNE_CHUNK_SIZE must be >=5 and (chunk-1)%4==0")
        settings["PIX_CHUNK_SIZE"] = chunk
    if overlap is not None:
        chunk_base = chunk if chunk is not None else _native_int(module, "PIX_CHUNK_SIZE")
        if not 0 <= overlap < chunk_base:
            raise ValueError("TOPAZ_TUNE_OVERLAP must satisfy 0<=overlap<chunk")
        settings["PIX_OVERLAP"] = overlap

    conv_max_mem = _env_float("TOPAZ_TUNE_VAE_CONV_MAX_MEM")
    if conv_max_mem is not None:
        settings["VAE_CONV_MAX_MEM"] = None if conv_max_mem <= 0 else conv_max_mem

    for env_name, attr_name in (
        ("TOPAZ_TUNE_VAE_ENCODE_TILED", "VAE_ENCODE_TILED"),
        ("TOPAZ_TUNE_VAE_DECODE_TILED", "VAE_DECODE_TILED"),
    ):
        value = _env_int(env_name)
        if value is not None:
            if value not in (0, 1):
                raise ValueError(env_name + " must be 0 or 1")
            settings[attr_name] = bool(value)

    for env_name, attr_name in (
        ("TOPAZ_TUNE_VAE_ENCODE_TILE_SIZE", "VAE_ENCODE_TILE_SIZE"),
        ("TOPAZ_TUNE_VAE_DECODE_TILE_SIZE", "VAE_DECODE_TILE_SIZE"),
    ):
        value = _env_int(env_name)
        if value is not None:
            if value < 128:
                raise ValueError(env_name + " must be >=128")
            settings[attr_name] = value

    for env_name, attr_name, size_attr in (
        ("TOPAZ_TUNE_VAE_ENCODE_TILE_OVERLAP", "VAE_ENCODE_TILE_OVERLAP", "VAE_ENCODE_TILE_SIZE"),
        ("TOPAZ_TUNE_VAE_DECODE_TILE_OVERLAP", "VAE_DECODE_TILE_OVERLAP", "VAE_DECODE_TILE_SIZE"),
    ):
        value = _env_int(env_name)
        if value is not None:
            tile_size = settings.get(size_attr)
            if tile_size is None:
                tile_size = _native_int(module, size_attr)
            if not 0 <= value < tile_size:
                raise ValueError(env_name + " must satisfy 0<=overlap<tile")
            settings[attr_name] = value

    causal_split = _env_int("TOPAZ_TUNE_VAE_CAUSAL_SPLIT")
    if causal_split is not None and (causal_split < 4 or causal_split % 4 != 0):
        raise ValueError("TOPAZ_TUNE_VAE_CAUSAL_SPLIT must be >=4 and divisible by 4")

    for env_name, attr_name in (
        ("TOPAZ_TUNE_DIT_BLOCK_CHUNK", "DIT_BLOCK_CHUNK"),
        ("TOPAZ_TUNE_DIT_MLP_CHUNK", "DIT_MLP_CHUNK"),
        ("TOPAZ_TUNE_DIT_WIN_GROUP", "DIT_WIN_GROUP"),
    ):
        value = _env_int(env_name)
        if value is not None:
            settings[attr_name] = value

    raw_tiles = os.environ.get("TOPAZ_TUNE_DIT_TILES")
    dit_tiles = None if raw_tiles is None else _parse_dit_tiles(raw_tiles)
    dit_tile_overlap = _env_float("TOPAZ_TUNE_DIT_TILE_OVERLAP")
    if dit_tile_overlap is not None and not 0 <= dit_tile_overlap <= 0.5:
        raise ValueError("TOPAZ_TUNE_DIT_TILE_OVERLAP must satisfy 0<=overlap<=0.5")

    return settings, causal_split, dit_tiles, dit_tile_overlap


def _replace(owner, name, value, changes):
    namespace = getattr(owner, "__dict__", {})
    existed = name in namespace
    old = namespace[name] if existed else _MISSING
    setattr(owner, name, value)
    changes.append((owner, name, existed, old))


def _rollback(changes):
    for owner, name, existed, old in reversed(changes):
        try:
            if existed:
                setattr(owner, name, old)
            else:
                delattr(owner, name)
        except Exception:
            pass


def _causal_wrapper(original, split_size):
    @functools.wraps(original)
    def set_causal_slicing(self, *args, **kwargs):
        if args:
            args = (split_size,) + args[1:]
        else:
            kwargs["split_size"] = split_size
        return original(self, *args, **kwargs)

    set_causal_slicing._slp_tune_causal_split = split_size
    return set_causal_slicing


def _patch_causal(module, split_size, changes):
    classes = []
    seen = set()
    for name, loaded in list(sys.modules.items()):
        if name != _VAE_PREFIX and not name.startswith(_VAE_PREFIX + "."):
            continue
        cls = getattr(loaded, "VideoAutoencoderKLWrapper", None)
        if isinstance(cls, type) and id(cls) not in seen:
            seen.add(id(cls))
            classes.append(cls)
    if not classes:
        raise RuntimeError("VideoAutoencoderKLWrapper not found")
    for cls in classes:
        current = getattr(cls, "set_causal_slicing", None)
        if not callable(current):
            raise RuntimeError("set_causal_slicing not found")
        if getattr(current, "_slp_tune_causal_split", None) == split_size:
            continue
        _replace(cls, "set_causal_slicing", _causal_wrapper(current, split_size), changes)


def _dit_positions(signature):
    positions = {}
    index = 0
    for parameter in signature.parameters.values():
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD):
            if parameter.name in ("dit_tiles", "dit_tile_overlap"):
                positions[parameter.name] = index
            index += 1
        elif parameter.kind == parameter.VAR_POSITIONAL:
            break
    for name in ("dit_tiles", "dit_tile_overlap"):
        if name not in signature.parameters:
            raise ValueError("process_video_pix_chunked has no " + name)
    return positions


def _set_call_value(args, kwargs, positions, name, value):
    position = positions.get(name)
    if position is not None and len(args) > position:
        args[position] = value
    else:
        kwargs[name] = value


def _dit_wrapper(original, dit_tiles, dit_tile_overlap, positions):
    @functools.wraps(original)
    def process_video_pix_chunked(*args, **kwargs):
        call_args = list(args)
        if dit_tiles is not None:
            _set_call_value(call_args, kwargs, positions, "dit_tiles", dit_tiles)
        if dit_tile_overlap is not None:
            _set_call_value(call_args, kwargs, positions, "dit_tile_overlap", dit_tile_overlap)
        return original(*call_args, **kwargs)

    process_video_pix_chunked._slp_tune_dit_tiles = dit_tiles
    process_video_pix_chunked._slp_tune_dit_tile_overlap = dit_tile_overlap
    return process_video_pix_chunked


def _patch_dit(module, dit_tiles, dit_tile_overlap, changes):
    current = getattr(module, "process_video_pix_chunked", None)
    if not callable(current):
        raise RuntimeError("process_video_pix_chunked not found")
    if (getattr(current, "_slp_tune_dit_tiles", _MISSING) == dit_tiles and
            getattr(current, "_slp_tune_dit_tile_overlap", _MISSING) == dit_tile_overlap):
        return
    positions = _dit_positions(inspect.signature(current))
    wrapped = _dit_wrapper(current, dit_tiles, dit_tile_overlap, positions)
    _replace(module, "process_video_pix_chunked", wrapped, changes)


def _apply(module):
    settings, causal_split, dit_tiles, dit_tile_overlap = _collect_settings(module)
    changes = []
    try:
        for attr_name, value in settings.items():
            _replace(module, attr_name, value, changes)
        if causal_split is not None:
            _patch_causal(module, causal_split, changes)
        if dit_tiles is not None or dit_tile_overlap is not None:
            _patch_dit(module, dit_tiles, dit_tile_overlap, changes)

        labels = [name + "=" + repr(value) for name, value in settings.items()]
        if causal_split is not None:
            labels.append("VAE_CAUSAL_SPLIT=" + repr(causal_split))
        if dit_tiles is not None:
            labels.append("DIT_TILES=" + repr(dit_tiles))
        if dit_tile_overlap is not None:
            labels.append("DIT_TILE_OVERLAP=" + repr(dit_tile_overlap))
        if not labels:
            labels.append("no tuning settings")
        try:
            print("[slp-tune] applied " + ", ".join(labels), flush=True)
        except Exception:
            pass
    except Exception:
        _rollback(changes)
        raise


def _matches_target(path):
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return False, "cannot stat target: " + str(exc)
    if size != _TARGET_SIZE:
        return False, "target size " + str(size) + " != " + str(_TARGET_SIZE)
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        return False, "cannot hash target: " + str(exc)
    actual = digest.hexdigest()
    if actual.lower() != _TARGET_SHA256:
        return False, "target SHA256 " + actual + " does not match"
    return True, ""


def _install():
    global _target_done
    original_exec = importlib.machinery.ExtensionFileLoader.exec_module
    if getattr(original_exec, "_slp_tune_hook", False):
        return

    def exec_module(loader, module):
        result = original_exec(loader, module)
        global _target_done
        try:
            if _target_done:
                return result
            if os.environ.get("TOPAZ_TUNE_ACTIVE") != "1":
                return result
            module_name = getattr(module, "__name__", None) or getattr(loader, "name", None)
            if module_name != _TARGET_MODULE:
                return result
            _target_done = True
            path = getattr(loader, "path", None)
            if not path:
                _skip("target loader has no file path")
                return result
            matched, reason = _matches_target(path)
            if not matched:
                _skip(reason)
                return result
            _apply(module)
        except Exception as exc:
            _fail(exc)
        return result

    exec_module._slp_tune_hook = True
    importlib.machinery.ExtensionFileLoader.exec_module = exec_module


if os.environ.get("TOPAZ_RUNTIME_ACTIVE") == "1":
    try:
        _activate_managed_runtime()
    except BaseException as exc:
        _runtime_abort(exc)

try:
    _install()
except Exception as exc:
    _fail(exc)
