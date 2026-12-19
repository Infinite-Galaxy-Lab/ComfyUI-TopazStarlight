import { api } from "/scripts/api.js";
import { app } from "/scripts/app.js";

const NODE_TYPE = "TopazStarlightTuning";
const SOURCE_NODE_TYPE = "TopazStarlightSourceVideo";
const SOURCE_PATH_ONLY = "— 使用下方视频路径 —";
const PRESET_WIDGET = "preset";
const CUSTOM_PRESET = "自定义";

const PRESETS = Object.freeze({
    NATIVE: "原生 / 最快 (Recommend)",
    BALANCED: "10-14GB 平衡",
    LOW: "8-10GB 省显存",
    MINIMAL: "<8GB 极省显存",
    AUTO: "自动按当前显存",
});

const NATIVE_VALUES = Object.freeze({
    chunk_size: 121,
    overlap: 21,
    vae_conv_max_mem: 0.5,
    vae_encode_tiled: true,
    vae_encode_tile_size: 640,
    vae_encode_tile_overlap: 80,
    vae_decode_tiled: true,
    vae_decode_tile_size: 480,
    vae_decode_tile_overlap: 60,
    vae_causal_split: 4,
    dit_block_chunk: 16384,
    dit_mlp_chunk: 16384,
    dit_win_group: 10,
    dit_tile_rows: 0,
    dit_tile_cols: 0,
    dit_tile_overlap: 0.1,
});

const RUNTIME_DEFAULTS = Object.freeze({
    runtime_cuda: "CUDA 12.8 (原生)",
    runtime_torch: "PyTorch 2.7.0+cu128 (原生)",
    runtime_cudnn: "引擎当前 (自动)",
});
const CUDA_NATIVE = "CUDA 12.8 (原生)";
const CUDA_13 = "CUDA 13.0 (实验)";
const TORCH_NATIVE = "PyTorch 2.7.0+cu128 (原生)";
const TORCH_291 = "PyTorch 2.9.1+cu130 (实验)";
const CUDNN_ENGINE = "引擎当前 (自动)";
const CUDNN_912 = "PyTorch 自带 9.12.0.46";
const CUDNN_924 = "NVIDIA 9.24.1.1 (实验)";
const RUNTIME_WIDGETS = new Set(Object.keys(RUNTIME_DEFAULTS));
const ADVANCED_WIDGETS = new Set(Object.keys(NATIVE_VALUES));
const SAVED_WIDGETS = [...ADVANCED_WIDGETS, ...RUNTIME_WIDGETS];
const SAVED_STORAGE_KEY = "TopazStarlight.customPresets.v1";
const SAVED_SELECTION = "— 选择自定义存档 —";
const SAVED_COMBO_NAME = "自定义存档";
const DEFAULT_SAVED_PRESETS = Object.freeze({
    "自定义1": Object.freeze({
        ...NATIVE_VALUES,
        chunk_size: 49,
        vae_conv_max_mem: 2,
        vae_encode_tile_size: 512,
        vae_encode_tile_overlap: 64,
        vae_decode_tile_size: 384,
        vae_decode_tile_overlap: 48,
    }),
});
let vramGiBPromise = null;
let savedPresetCache = null;

function isTargetNode(node) {
    return node?.comfyClass === NODE_TYPE || node?.type === NODE_TYPE;
}

function getWidget(node, name) {
    return node?.widgets?.find((widget) => widget?.name === name);
}

function setWidgetValue(node, name, value) {
    const widget = getWidget(node, name);
    if (!widget || Object.is(widget.value, value)) return false;
    const oldValue = widget.value;
    widget.value = value;
    widget.callback?.(value);
    // Number widgets may snap the callback value to their UI step; presets need exact schema values.
    if (!Object.is(widget.value, value)) widget.value = value;
    node.onWidgetChanged?.(name, value, oldValue, widget);
    return true;
}

function refreshNode(node) {
    node.graph?.incrementVersion?.();
    node.setDirtyCanvas?.(true, true);
    node.graph?.setDirtyCanvas?.(true, true);
    app.canvas?.setDirty?.(true, true);
}

function cloneSavedValues(values) {
    const out = {};
    for (const name of ADVANCED_WIDGETS) {
        if (Object.hasOwn(values ?? {}, name)) out[name] = values[name];
    }
    for (const [name, fallback] of Object.entries(RUNTIME_DEFAULTS)) {
        out[name] = Object.hasOwn(values ?? {}, name) ? values[name] : fallback;
    }
    return out;
}

function validSavedValues(values) {
    if (!values || typeof values !== "object") return false;
    for (const [name, expected] of Object.entries(NATIVE_VALUES)) {
        const value = values[name];
        if (typeof expected === "boolean" ? typeof value !== "boolean" : !Number.isFinite(value)) {
            return false;
        }
    }
    const runtimeOptions = {
        runtime_cuda: new Set([CUDA_NATIVE, CUDA_13]),
        runtime_torch: new Set([TORCH_NATIVE, TORCH_291]),
        runtime_cudnn: new Set([CUDNN_ENGINE, CUDNN_912, CUDNN_924]),
    };
    for (const [name, options] of Object.entries(runtimeOptions)) {
        if (Object.hasOwn(values, name) && !options.has(values[name])) return false;
    }
    return true;
}

function defaultSavedPresets() {
    return Object.fromEntries(
        Object.entries(DEFAULT_SAVED_PRESETS).map(([name, values]) => [name, cloneSavedValues(values)]),
    );
}

function normalizeSavedPresets(data) {
    if (data?.version !== 1 || !data.presets || typeof data.presets !== "object" || Array.isArray(data.presets)) {
        return null;
    }
    const presets = {};
    for (const [rawName, values] of Object.entries(data.presets)) {
        const name = String(rawName).trim();
        if (name && validSavedValues(values)) presets[name] = cloneSavedValues(values);
    }
    return presets;
}

function writeSavedPresets(presets) {
    savedPresetCache = presets;
    try {
        localStorage.setItem(SAVED_STORAGE_KEY, JSON.stringify({ version: 1, presets }));
        return true;
    } catch (error) {
        console.warn("[TopazTuning] 自定义存档无法写入浏览器存储，仅在本次页面会话中保留", error);
        return false;
    }
}

function readSavedPresets() {
    if (savedPresetCache) return savedPresetCache;
    try {
        const raw = localStorage.getItem(SAVED_STORAGE_KEY);
        if (raw !== null) {
            const presets = normalizeSavedPresets(JSON.parse(raw));
            if (presets) {
                savedPresetCache = presets;
                return presets;
            }
        }
    } catch (error) {
        console.warn("[TopazTuning] 自定义存档数据无效，已恢复内置自定义1", error);
    }
    savedPresetCache = defaultSavedPresets();
    writeSavedPresets(savedPresetCache);
    return savedPresetCache;
}

function savedPresetNames(presets) {
    return Object.keys(presets).sort((a, b) => a.localeCompare(b, "zh-CN", { numeric: true }));
}

function captureCurrentValues(node) {
    const values = {};
    for (const name of SAVED_WIDGETS) {
        const fallback = NATIVE_VALUES[name] ?? RUNTIME_DEFAULTS[name];
        values[name] = getWidget(node, name)?.value ?? fallback;
    }
    return values;
}

function notify(summary, detail = "", severity = "info") {
    try {
        app.extensionManager.toast.add({ severity, summary, detail, life: 3200 });
    } catch (error) {
        console.info(`[TopazTuning] ${summary}${detail ? `: ${detail}` : ""}`);
    }
}

function resizeNode(node) {
    requestAnimationFrame(() => {
        node.widgets_start_y = undefined;
        try {
            const computed = node.computeSize?.();
            const width = Math.max(node.size?.[0] ?? 360, 360);
            const height = Math.max(node.size?.[1] ?? 0, Array.isArray(computed) ? computed[1] : 0);
            if (node.setSize && Number.isFinite(height)) node.setSize([width, height]);
            else if (node.size && Number.isFinite(height)) node.size[1] = height;
        } catch (error) {
            console.warn("[TopazTuning] 调整节点高度失败", error);
        }
        refreshNode(node);
    });
}

function refreshSavedCombo(node, preferred) {
    const combo = node._topazSavedCombo;
    if (!combo) return;
    const values = [SAVED_SELECTION, ...savedPresetNames(readSavedPresets())];
    combo.options.values = values;
    if (preferred !== undefined) combo.value = preferred;
    if (!values.includes(combo.value)) combo.value = SAVED_SELECTION;
    refreshNode(node);
}

function refreshAllSavedCombos(sourceNode, preferred) {
    for (const node of graphNodes()) {
        if (!isTargetNode(node) || !node._topazSavedCombo) continue;
        refreshSavedCombo(node, node === sourceNode ? preferred : undefined);
    }
}

function clearSavedSelection(node) {
    const combo = node._topazSavedCombo;
    if (!combo || combo.value === SAVED_SELECTION) return;
    combo.value = SAVED_SELECTION;
    refreshNode(node);
}

function nextSavedName(presets) {
    let maxIndex = 0;
    for (const name of Object.keys(presets)) {
        const match = /^自定义(\d+)$/.exec(name);
        if (match) maxIndex = Math.max(maxIndex, Number(match[1]));
    }
    return `自定义${maxIndex + 1}`;
}

function saveCurrentValues(node) {
    const presets = { ...readSavedPresets() };
    const name = nextSavedName(presets);
    presets[name] = captureCurrentValues(node);
    const persisted = writeSavedPresets(presets);
    refreshAllSavedCombos(node, name);
    notify(
        `已保存 ${name}`,
        persisted ? "选择“自定义存档”中的名称即可回填这套参数。" : "浏览器存储不可用，本次页面会话内仍可使用。",
        persisted ? "info" : "warn",
    );
}

function deleteSelectedSavedPreset(node) {
    const combo = node._topazSavedCombo;
    const name = String(combo?.value ?? "");
    if (!name || name === SAVED_SELECTION) {
        notify("未选择自定义存档", "请先从“自定义存档”下拉框选择要删除的条目。", "warn");
        return;
    }
    const presets = { ...readSavedPresets() };
    if (!Object.hasOwn(presets, name)) {
        refreshAllSavedCombos();
        notify("存档不存在", `${name} 可能已在其他页面删除。`, "warn");
        return;
    }
    if (!window.confirm(`删除自定义存档“${name}”？
只删除存档，不改变当前节点参数。`)) return;
    delete presets[name];
    const persisted = writeSavedPresets(presets);
    refreshAllSavedCombos(node, SAVED_SELECTION);
    notify(
        `已删除 ${name}`,
        persisted ? "当前节点参数保持不变。" : "浏览器存储不可用，已从本次页面会话中删除。",
        persisted ? "info" : "warn",
    );
}

function applySavedPreset(node, name) {
    const values = readSavedPresets()[name];
    if (!values) {
        refreshAllSavedCombos();
        notify("读取存档失败", `${name} 不存在或数据无效。`, "warn");
        return;
    }
    nextSyncToken(node);
    applyValues(node, values);
    const presetWidget = getWidget(node, PRESET_WIDGET);
    if (presetWidget && presetWidget.value !== CUSTOM_PRESET) {
        node._topazPresetSyncDepth = (node._topazPresetSyncDepth || 0) + 1;
        try {
            setWidgetValue(node, PRESET_WIDGET, CUSTOM_PRESET);
        } finally {
            node._topazPresetSyncDepth -= 1;
        }
    }
    refreshNode(node);
}

function installSavedPresetWidgets(node) {
    if (node._topazSavedWidgetsInstalled) return;
    node._topazSavedWidgetsInstalled = true;
    const names = savedPresetNames(readSavedPresets());
    const combo = node.addWidget(
        "combo",
        SAVED_COMBO_NAME,
        SAVED_SELECTION,
        (name) => {
            if (name && name !== SAVED_SELECTION) applySavedPreset(node, String(name));
        },
        { values: [SAVED_SELECTION, ...names] },
    );
    const saveButton = node.addWidget("button", "保存当前参数", null, () => saveCurrentValues(node));
    const deleteButton = node.addWidget("button", "删除已选存档", null, () => deleteSelectedSavedPreset(node));
    combo.tooltip = "选择本机保存的参数存档；选择后会回填全部高级参数和运行时选择，并切换为自定义。";
    saveButton.tooltip = "把当前高级参数与 CUDA/PyTorch/cuDNN 运行时选择保存为新的自定义存档。";
    deleteButton.tooltip = "删除下拉框中选中的存档，不改变当前节点参数。";
    for (const widget of [combo, saveButton, deleteButton]) {
        widget.serialize = false;
        widget.options.serialize = false;
    }
    node._topazSavedCombo = combo;

    const presetIndex = node.widgets.findIndex((widget) => widget.name === PRESET_WIDGET);
    const controls = [combo, saveButton, deleteButton];
    for (const widget of controls) {
        const index = node.widgets.indexOf(widget);
        if (index >= 0) node.widgets.splice(index, 1);
    }
    node.widgets.splice(Math.max(0, presetIndex + 1), 0, ...controls);
    resizeNode(node);
}

function nextSyncToken(node) {
    const token = (node._topazPresetSyncToken || 0) + 1;
    node._topazPresetSyncToken = token;
    return token;
}

function applyValues(node, values) {
    node._topazPresetSyncDepth = (node._topazPresetSyncDepth || 0) + 1;
    let changed = false;
    try {
        for (const [name, value] of Object.entries(values)) {
            changed = setWidgetValue(node, name, value) || changed;
        }
    } finally {
        node._topazPresetSyncDepth -= 1;
    }
    if (changed) refreshNode(node);
}

function syncRuntimeSelection(node, changedName) {
    clearSavedSelection(node);
    const cuda = String(getWidget(node, "runtime_cuda")?.value ?? RUNTIME_DEFAULTS.runtime_cuda);
    const torch = String(getWidget(node, "runtime_torch")?.value ?? RUNTIME_DEFAULTS.runtime_torch);
    const cudnn = String(getWidget(node, "runtime_cudnn")?.value ?? RUNTIME_DEFAULTS.runtime_cudnn);
    let target;
    if (changedName === "runtime_cuda") {
        target = cuda === CUDA_13
            ? { runtime_torch: TORCH_291, runtime_cudnn: cudnn === CUDNN_ENGINE ? CUDNN_924 : cudnn }
            : { runtime_torch: TORCH_NATIVE, runtime_cudnn: CUDNN_ENGINE };
    } else if (changedName === "runtime_torch") {
        target = torch === TORCH_291
            ? { runtime_cuda: CUDA_13, runtime_cudnn: cudnn === CUDNN_ENGINE ? CUDNN_924 : cudnn }
            : { runtime_cuda: CUDA_NATIVE, runtime_cudnn: CUDNN_ENGINE };
    } else if (changedName === "runtime_cudnn") {
        target = cudnn === CUDNN_ENGINE
            ? { runtime_cuda: CUDA_NATIVE, runtime_torch: TORCH_NATIVE }
            : { runtime_cuda: CUDA_13, runtime_torch: TORCH_291 };
    }
    if (!target) return;
    node._topazPresetSyncDepth = (node._topazPresetSyncDepth || 0) + 1;
    let changed = false;
    try {
        for (const [name, value] of Object.entries(target)) {
            changed = setWidgetValue(node, name, value) || changed;
        }
    } finally {
        node._topazPresetSyncDepth -= 1;
    }
    if (changed) refreshNode(node);
    switchToCustom(node);
}


function switchToCustom(node) {
    const presetWidget = getWidget(node, PRESET_WIDGET);
    if (!presetWidget) return;
    if (presetWidget.value === CUSTOM_PRESET) {
        clearSavedSelection(node);
        return;
    }
    nextSyncToken(node);
    node._topazPresetSyncDepth = (node._topazPresetSyncDepth || 0) + 1;
    try {
        setWidgetValue(node, PRESET_WIDGET, CUSTOM_PRESET);
    } finally {
        node._topazPresetSyncDepth -= 1;
    }
    clearSavedSelection(node);
    refreshNode(node);
}

function pythonRound(value) {
    const lower = Math.floor(value);
    const fraction = value - lower;
    if (fraction === 0.5) return lower % 2 === 0 ? lower : lower + 1;
    return Math.round(value);
}

function autoPresetForVram(vramGiB) {
    if (!Number.isFinite(vramGiB)) return PRESETS.NATIVE;
    const nominal = pythonRound(vramGiB);
    if (nominal >= 14) return PRESETS.NATIVE;
    if (nominal >= 10) return PRESETS.BALANCED;
    if (nominal >= 8) return PRESETS.LOW;
    return PRESETS.MINIMAL;
}

function balancedCap(vramGiB) {
    if (!Number.isFinite(vramGiB)) return 2;
    return Math.max(2, vramGiB - 4);
}

function getVramGiB() {
    if (vramGiBPromise) return vramGiBPromise;
    vramGiBPromise = api.fetchApi("/system_stats", { cache: "no-store" })
        .then(async (response) => {
            if (!response.ok) throw new Error(`system_stats HTTP ${response.status}`);
            const stats = await response.json();
            const devices = stats?.devices;
            const device = devices?.find((item) => item?.type === "cuda") || devices?.[0];
            const bytes = Number(device?.vram_total);
            return Number.isFinite(bytes) && bytes > 0 ? bytes / 1024 ** 3 : null;
        })
        .catch((error) => {
            vramGiBPromise = null;
            console.warn("[TopazTuning] 无法读取显存，自动模式将使用原生值", error);
            return null;
        });
    return vramGiBPromise;
}

async function resolvePreset(preset) {
    if (preset !== PRESETS.AUTO && preset !== PRESETS.BALANCED) {
        return { resolved: preset, vramGiB: null };
    }
    const vramGiB = await getVramGiB();
    return {
        resolved: preset === PRESETS.AUTO ? autoPresetForVram(vramGiB) : preset,
        vramGiB,
    };
}

function valuesForPreset(preset, vramGiB) {
    if (preset === PRESETS.NATIVE) return { ...NATIVE_VALUES };
    if (preset === PRESETS.BALANCED) {
        return {
            ...NATIVE_VALUES,
            chunk_size: 49,
            vae_conv_max_mem: balancedCap(vramGiB),
        };
    }
    if (preset === PRESETS.LOW) {
        return {
            ...NATIVE_VALUES,
            chunk_size: 33,
            vae_conv_max_mem: 3,
            vae_encode_tile_size: 512,
            vae_encode_tile_overlap: 64,
            vae_decode_tile_size: 384,
            vae_decode_tile_overlap: 48,
        };
    }
    if (preset === PRESETS.MINIMAL) {
        return {
            ...NATIVE_VALUES,
            chunk_size: 33,
            vae_conv_max_mem: 3,
            vae_encode_tile_size: 384,
            vae_encode_tile_overlap: 48,
            vae_decode_tile_size: 288,
            vae_decode_tile_overlap: 36,
        };
    }
    return null;
}

async function syncPreset(node) {
    const presetWidget = getWidget(node, PRESET_WIDGET);
    if (!presetWidget) return;
    const preset = String(presetWidget.value);
    if (preset === CUSTOM_PRESET) {
        nextSyncToken(node);
        clearSavedSelection(node);
        return;
    }

    clearSavedSelection(node);
    const token = nextSyncToken(node);
    const { resolved, vramGiB } = await resolvePreset(preset);
    if (node._topazPresetSyncToken !== token) return;
    if (String(getWidget(node, PRESET_WIDGET)?.value) !== preset) return;
    const values = valuesForPreset(resolved, vramGiB);
    if (values) applyValues(node, values);
}

function scheduleReady(node) {
    if (!isTargetNode(node)) return;
    setTimeout(() => {
        installSavedPresetWidgets(node);
        node._topazPresetReady = true;
        void syncPreset(node);
    }, 0);
}

function graphNodes() {
    const graph = app.graph ?? app.canvas?.graph;
    return graph?._nodes ?? graph?.nodes ?? [];
}

app.registerExtension({
    name: "TopazStarlight.TuningPresetSync",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE || nodeType.prototype._topazPresetSyncPatched) return;
        nodeType.prototype._topazPresetSyncPatched = true;
        const originalOnWidgetChanged = nodeType.prototype.onWidgetChanged;
        nodeType.prototype.onWidgetChanged = function (name, value, oldValue, widget) {
            const result = originalOnWidgetChanged?.apply(this, arguments);
            if (!this._topazPresetReady || (this._topazPresetSyncDepth || 0) > 0) return result;
            if (name === PRESET_WIDGET) {
                void syncPreset(this);
            } else if (RUNTIME_WIDGETS.has(name)) {
                syncRuntimeSelection(this, name);
            } else if (ADVANCED_WIDGETS.has(name)) {
                switchToCustom(this);
            }
            return result;
        };
    },
    nodeCreated(node) {
        scheduleReady(node);
    },
    loadedGraphNode(node) {
        scheduleReady(node);
    },
    afterConfigureGraph() {
        for (const node of graphNodes()) scheduleReady(node);
    },
});


function isSourceVideoNode(node) {
    return node?.comfyClass === SOURCE_NODE_TYPE || node?.type === SOURCE_NODE_TYPE;
}

async function chooseSourceVideo(node) {
    if (node._topazSourcePickBusy) return;
    node._topazSourcePickBusy = true;
    try {
        const response = await api.fetchApi("/topaz/select_video", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: "{}",
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
        if (data.cancelled || !data.path) return;
        if (!setWidgetValue(node, "视频路径", data.path)) {
            const pathWidget = getWidget(node, "视频路径");
            if (!pathWidget) throw new Error("节点没有视频路径控件");
            pathWidget.value = data.path;
        }
        const fileWidget = getWidget(node, "视频文件");
        const options = fileWidget?.options?.values ?? fileWidget?.options ?? [];
        if (Array.isArray(options) && options.includes(SOURCE_PATH_ONLY)) {
            setWidgetValue(node, "视频文件", SOURCE_PATH_ONLY);
        }
        refreshNode(node);
        notify("已选择源视频", data.path, "success");
    } catch (error) {
        notify("无法选择源视频", String(error?.message ?? error), "error");
    } finally {
        node._topazSourcePickBusy = false;
    }
}

function installSourceVideoPicker(node) {
    if (!isSourceVideoNode(node) || node._topazSourcePickerInstalled) return;
    const pathWidget = getWidget(node, "视频路径");
    if (!pathWidget) {
        setTimeout(() => installSourceVideoPicker(node), 50);
        return;
    }
    node._topazSourcePickerInstalled = true;
    const button = node.addWidget("button", "浏览本地视频...", null, () => void chooseSourceVideo(node));
    button.tooltip = "打开Windows系统文件选择窗口，并把完整路径填入视频路径。";
    const buttonIndex = node.widgets.indexOf(button);
    const pathIndex = node.widgets.indexOf(pathWidget);
    if (buttonIndex >= 0 && pathIndex >= 0) {
        node.widgets.splice(buttonIndex, 1);
        const updatedPathIndex = node.widgets.indexOf(pathWidget);
        node.widgets.splice(updatedPathIndex + 1, 0, button);
    }
    refreshNode(node);
}

function scheduleSourceVideoPicker(node) {
    if (!isSourceVideoNode(node)) return;
    setTimeout(() => installSourceVideoPicker(node), 0);
}

app.registerExtension({
    name: "TopazStarlight.SourceVideoPicker",
    nodeCreated(node) {
        scheduleSourceVideoPicker(node);
    },
    loadedGraphNode(node) {
        scheduleSourceVideoPicker(node);
    },
    afterConfigureGraph() {
        for (const node of graphNodes()) scheduleSourceVideoPicker(node);
    },
});
