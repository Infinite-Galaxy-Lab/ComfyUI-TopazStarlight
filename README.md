# ComfyUI-TopazStarlight

ComfyUI 自定义节点与工作流，用于调用本机 Topaz Starlight 视频增强引擎。

本项目只包含节点代码、前端扩展和工作流，**不包含** Topaz 引擎、模型权重、授权文件或任何第三方二进制。运行前请自行准备合法取得并可正常使用的引擎环境。

> 仅供学习与技术研究，请遵守所在地法律法规以及相关软件、模型的使用许可。

## 功能

- `TopazStarlight`：IMAGE 输入/输出，适合短片和后续接 VideoCombine
- `TopazStarlightToFile`：IMAGE 输入、文件直出，避免整段结果转为 IMAGE
- `TopazStarlightSourceVideo`：源视频直读，长视频不建立整段 IMAGE 批次
- `TopazStarlightTuning`：预设与自定义 chunk、VAE tile、DiT 参数，支持保存自定义档

## 环境要求

- Windows 10/11
- NVIDIA 显卡，驱动支持 CUDA 12.8
- ComfyUI
- 自行准备的 Topaz Starlight 引擎目录

## 安装

1. 将本目录放入：

```text
ComfyUI/custom_nodes/ComfyUI-TopazStarlight/
```

2. 将自行准备的引擎目录放入：

```text
ComfyUI/topaz_engine/
```

3. 重启 ComfyUI。

节点会优先读取 `ComfyUI/topaz_engine/`，也会尝试识别本机已安装的 Topaz Video。

## 工作流

工作流位于 `workflows/`：

| 文件 | 用途 |
|---|---|
| `Topaz星光26+超分_V2可调版.json` | IMAGE 链路，适合短片或需要后续处理 |
| `Topaz星光26+超分_V3长视频直出_自动音轨帧率.json` | IMAGE 输入、文件直出 |
| `Topaz星光26+超分_V4源视频直出.json` | 长视频推荐，源视频直读 |

将 JSON 文件放入：

```text
ComfyUI/user/default/workflows/
```

## 快速开始

1. 打开 V4 工作流。
2. 选择源视频。
3. 首次测试将 `帧数上限` 设为 `9` 或 `10`。
4. 确认能正常出片、音轨正常、帧率正确。
5. 正式运行时再放开帧数。

## 调优

`TopazStarlightTuning` 提供推荐预设和完整自定义参数。

- 未连接调优节点时，保持引擎原生参数。
- 选择预设会回填高级参数。
- 手动修改任一高级参数会自动切换为「自定义」。
- 自定义档可保存和删除。

大显存机器建议先使用 `TopazStarlightTuning` 的「自动按当前显存」，再按实际片段记录分阶段耗时和峰值显存，逐项调整 chunk 与 VAE tile。

## 目录结构

```text
ComfyUI-TopazStarlight/
├── __init__.py
├── nodes.py
├── server.py
├── topaz_pipeline.py
├── slptune/
│   └── sitecustomize.py
├── web/js/
│   └── topaz_tuning.js
├── workflows/
└── README.md
```

## 说明

- 本项目不修改 `topaz_engine` 内的文件。
- 调优通过子进程级 `sitecustomize.py` 注入，runner 名称、大小或 SHA-256 不匹配时回退原生。
- 不提供引擎、权重或授权文件的下载。
- 不在仓库中存放模型、缓存、备份或输出视频。

## 许可

本仓库原创代码仅供学习和技术研究使用，不提供任何形式的商业授权或再许可。第三方软件、模型及其授权归各自权利人所有，使用前请自行确认许可范围。
