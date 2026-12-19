# -*- coding: utf-8 -*-
"""Local-only routes for Topaz source-video selection."""
import asyncio
import os
import threading

from aiohttp import web
from server import PromptServer

_DIALOG_LOCK = threading.Lock()
_LAST_DIR = ''


def _initial_dir():
    global _LAST_DIR
    if _LAST_DIR and os.path.isdir(_LAST_DIR):
        return _LAST_DIR
    try:
        import folder_paths
        candidate = folder_paths.get_input_directory()
        if os.path.isdir(candidate):
            return candidate
    except Exception:
        pass
    return os.path.expanduser('~')


def _choose_video_file():
    global _LAST_DIR
    if not _DIALOG_LOCK.acquire(blocking=False):
        return {'error': '文件选择窗口已经打开', 'busy': True}
    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        root.update_idletasks()
        path = filedialog.askopenfilename(
            parent=root,
            title='选择 Topaz V4 源视频',
            initialdir=_initial_dir(),
            filetypes=[
                ('视频文件', '*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.ts *.mts'),
                ('所有文件', '*.*'),
            ],
        )
        if not path:
            return {'path': '', 'cancelled': True}
        path = os.path.normpath(os.path.abspath(path))
        _LAST_DIR = os.path.dirname(path)
        return {'path': path, 'cancelled': False}
    except Exception as exc:
        return {'error': f'无法打开Windows文件选择窗口: {exc}'}
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass
        _DIALOG_LOCK.release()


@PromptServer.instance.routes.get('/topaz/select_video')
async def select_video_info(request):
    return web.json_response({'ok': True, 'method': 'POST', 'local_only': True})


@PromptServer.instance.routes.post('/topaz/select_video')
async def select_video(request):
    remote = str(request.remote or '')
    if remote not in ('127.0.0.1', '::1', '::ffff:127.0.0.1'):
        return web.json_response(
            {'error': '文件选择按钮只允许本机访问ComfyUI时使用'}, status=403)
    result = await asyncio.to_thread(_choose_video_file)
    if result.get('busy'):
        return web.json_response(result, status=409)
    if result.get('error'):
        return web.json_response(result, status=500)
    return web.json_response(result)
