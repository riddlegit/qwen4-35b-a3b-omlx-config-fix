# Qwen4-35B-A3B-MLX-4bit 在 oMLX 0.8.5 上的加载修复（`block_inject_weight`）

[English](#english) | 中文

本仓库只包含一个文件：修改后的 [`config.json`](./config.json)。用它覆盖
[`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
模型目录里原有的 `config.json`，模型就能在 oMLX 0.8.5 上正常加载。
不含任何权重文件。

## 中文

### 问题

`unsloth/Qwen4-35B-A3B-MLX-4bit` 在 oMLX 0.8.5 上加载失败，后续请求都会返回：

```text
Error: {"error":{"message":"Model 'Qwen4-35B-A3B-MLX-4bit' is unavailable after a previous load failure: Expected shape (4, 1024) but received shape (4, 2048) for parameter language_model.model.layers.0.attn_hyper_connection.block_inject_weight.weight. Reload models after fixing the files to retry.","type":"invalid_request_error","param":null,"code":null}}
```

服务器日志（`~/.omlx/logs/server.log`）里对应的首次失败是：

```text
ValueError: Expected shape (4, 1024) but received shape (4, 2048) for parameter
language_model.model.layers.0.attn_hyper_connection.block_inject_weight.weight
```

模型文件本身没有损坏。

### 环境

| 组件 | 版本 |
| --- | --- |
| oMLX | 0.8.5（macOS App，内置 Python 3.11） |
| mlx-vlm | 0.8.1（oMLX 自带） |
| mlx | 0.32.5 |
| mlx-lm | 0.32.3.dev8 |
| transformers | 5.25.1 |
| 模型 | `unsloth/Qwen4-35B-A3B-MLX-4bit`，commit `5bd475d` |

### 原因分析

oMLX 0.8.5 首次加入 Qwen4 支持，加载流程里有一步拆分权重，但拆出来的新模块没有继承量化配置：

1. **路由。** 该模型是 `model_type: qwen4_moe`，oMLX 交给它内置 vendored 的 `qwen4_exp` 实现
   （`omlx/model_settings.py` 中的 `QWEN4_EXP_MODEL_TYPES`）。

2. **checkpoint 布局。** 权重文件里**没有**独立的 `block_inject_weight` 张量。inject 用的 4 行
   被拼在每个 `input_mix_weight_down` 的末尾，实际 shape 是 `[260, 2048]`：

   | 行数 | 含义 |
   | ---: | --- |
   | 256 | `hc_lowrank`（低秩 mix-down） |
   | 4 | `hc_count`（inject 行） |

   其中 `hidden_size = 2048`、`hc_count = 4`、`hc_lowrank = 256`，共 40 层，每层有
   `attn_hyper_connection` 和 `mlp_hyper_connection` 两组。

3. **运行时拆分。** 加载器把 `[260, …]` 沿第 0 维切成
   `input_mix_weight_down = [:256]` 和 `block_inject_weight = [256:]`
   （`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qwen4_exp.py`
   中的 `_from_mlx_lm_layout`）。weight、scales、biases 都切了，这一步是对的。

4. **量化配置没有跟上。** `config.json` 的 `quantization` 里只给
   `…input_mix_weight_down` 声明了 `bits: 8`，没有任何 `…block_inject_weight` 条目。
   `nn.quantize` 按模块路径查逐层配置，查不到就退回全局默认的 **4-bit**
   （`mlx_vlm/utils.py` 的 `_quantization_for_module_path` / `_quantization_for_path`）。

5. **结果。** 模块按 4-bit 建，checkpoint 里那几行却是 8-bit，shape 对不上：

   | | bits | 逻辑 shape | 打包后 shape（uint32） |
   | --- | ---: | --- | --- |
   | checkpoint | 8 | `(4, 8192)` | `(4, 2048)` |
   | 加载器建出的模块 | 4 | `(4, 8192)` | `(4, 1024)` |

   8192 = `hc_count × hidden_size`。1024 和 2048 正好是 8192 个输入在 4-bit 和 8-bit 下的打包宽度。

### 解决方案

给 `config.json` 的 `quantization` 和 `quantization_config` 各补 80 条逐层配置
（40 层 × attn/mlp 两组），值与其来源 `input_mix_weight_down` 完全一致：

```json
"model.layers.N.attn_hyper_connection.block_inject_weight": {"group_size": 64, "bits": 8, "mode": "affine"},
"model.layers.N.mlp_hyper_connection.block_inject_weight":   {"group_size": 64, "bits": 8, "mode": "affine"}
```

`N` 取 0 到 39。键名不带 `language_model.` 前缀，因为 mlx-vlm 查表时会自动去掉这个前缀。

**用法：**

1. 下载本仓库的 `config.json`。
2. 备份并覆盖模型目录里的同名文件：
   ```bash
   cd <模型目录>
   cp config.json config.json.bak
   cp <下载路径>/config.json ./config.json
   ```
3. 重启 oMLX（或在界面里重新加载模型）。失败状态会被缓存，必须重新发现模型才会重试。

**给其他 checkpoint 自动生成条目的脚本**（先备份，再原地修改，只处理
`input_mix_weight_down` 存在而 `block_inject_weight` 缺失的配置）：

```python
# usage: python patch_config.py /path/to/config.json
import json, re, shutil, sys

path = sys.argv[1]
with open(path) as f:
    cfg = json.load(f)
shutil.copy2(path, path + ".bak")

src = re.compile(
    r"^(model\.layers\.\d+\.(?:attn|mlp)_hyper_connection)\.input_mix_weight_down$"
)

def patch(d):
    out = {}
    for key, value in d.items():
        out[key] = value
        m = src.match(key)
        if m and m.group(1) + ".block_inject_weight" not in d:
            out[m.group(1) + ".block_inject_weight"] = dict(value)
    return out

added = 0
for field in ("quantization", "quantization_config"):
    if isinstance(cfg.get(field), dict):
        before = len(cfg[field])
        cfg[field] = patch(cfg[field])
        added += len(cfg[field]) - before
        print(f"{field}: added {len(cfg[field]) - before} entries")

with open(path, "w") as f:
    json.dump(cfg, f, indent=1, separators=(",", ": "), ensure_ascii=False)
```

### 验证

打补丁后重启 oMLX，加载成功并完成了一次文本对话：

```text
17:50:41 - omlx.engine_pool - INFO - Loading model: Qwen4-35B-A3B-MLX-4bit
17:51:08 - omlx.engine.vlm - INFO - VLMBatchedEngine loaded: <model dir>
17:51:08 - omlx.engine_pool - INFO - Loaded model: Qwen4-35B-A3B-MLX-4bit (actual: 21.40GB, local estimate: 21.99GB, full model: 33.25GB, total: 21.99GB)
17:51:14 - omlx.server - INFO - Chat completion: model=Qwen4-35B-A3B-MLX-4bit, 59 tokens in 5.39s (57.5 tok/s), prompt: 23, finish_reason=stop, ...
```

已验证的范围：模型加载、文本对话。**没有验证**：图片输入、Lightning MTP。

加载时还有两条与本问题无关的警告，供参考：

- **PLE 被迫走 SSD。** 日志提示模型常驻 35.7 GB 后，内存上限下没有空间留给 prompt，PLE 改用 mmap，
  解码速度约为常驻加载的 1/2.5。
- **Metal 上限低于 oMLX 的静态上限。** `iogpu.wired_limit_mb` 未设置时生效的是 Apple 默认值，
  日志建议 `sudo sysctl iogpu.wired_limit_mb=60293`。

### 与官方修复的关系

oMLX 官方已有针对性修复，截至 2026-12-04 尚未合并、未发版：

- [jundot/omlx #5925 — fix(qwen4): preserve quantization when splitting injection rows](https://github.com/jundot/omlx/pull/5925)

它改的是加载器：拆分时记录哪些 `block_inject_weight` 是拆出来的，让它们回查来源
`input_mix_weight_down` 的量化配置。不需要改 checkpoint，对所有 mlx-lm 布局的 Qwen4 模型都生效。

| | 本仓库（改 `config.json`） | 官方 PR（改加载器） |
| --- | --- | --- |
| 需要等发版 | 不需要 | 需要 |
| 适用范围 | 只有这一个模型 | 所有 mlx-lm 布局的 Qwen4 checkpoint |
| 配置写法 | 数值是写死的，需与来源条目一致 | 自动继承 |
| 副作用 | 偏离 HF 原始文件 | 无 |

包含 #5925 的版本发布后，恢复原始 `config.json` 即可：

```bash
cp config.json.bak config.json
```

### 来源与许可

`config.json` 改编自
[`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
（commit `5bd475d`，Apache License 2.0）。除新增的 80 × 2 条 `block_inject_weight` 条目外，
其余内容与原文件相同。

---

## English

This repository contains a single file: a patched [`config.json`](./config.json). Use it to
replace the stock `config.json` in a local copy of
[`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit),
and the model loads in oMLX 0.8.5. No weights are included.

### Symptom

Loading the model fails, and later requests return:

```text
Model 'Qwen4-35B-A3B-MLX-4bit' is unavailable after a previous load failure:
Expected shape (4, 1024) but received shape (4, 2048) for parameter
language_model.model.layers.0.attn_hyper_connection.block_inject_weight.weight
```

The checkpoint itself is fine.

### Environment

oMLX 0.8.5 (macOS app, bundled Python 3.11), mlx-vlm 0.8.1, mlx 0.32.5, mlx-lm 0.32.3.dev8,
transformers 5.25.1.

### Root cause

oMLX 0.8.5 is the first release with Qwen4 support. Its loader splits a fused projection but
does not carry the per-layer quantization over to the new module:

1. The checkpoint is `model_type: qwen4_moe`; oMLX serves it with its vendored `qwen4_exp`
   implementation.
2. The checkpoint has **no** standalone `block_inject_weight`. The 4 injection rows are appended
   to each `input_mix_weight_down`, giving a packed shape of `[260, 2048]`
   (256 `hc_lowrank` rows + 4 `hc_count` rows; `hidden_size` is 2048).
3. At load time, `_from_mlx_lm_layout` splits that tensor into
   `input_mix_weight_down = [:256]` and `block_inject_weight = [256:]`. Weights, scales and
   biases are all split, so this step is correct.
4. `config.json` only declares `bits: 8` for `…input_mix_weight_down`. There is no entry for
   `…block_inject_weight`, so `nn.quantize` falls back to the global default of **4 bits**.
5. The module is built at 4 bits while the checkpoint rows are packed at 8 bits:

   | | bits | logical shape | packed shape (uint32) |
   | --- | ---: | --- | --- |
   | checkpoint | 8 | `(4, 8192)` | `(4, 2048)` |
   | module built by the loader | 4 | `(4, 8192)` | `(4, 1024)` |

### Fix

Add one `block_inject_weight` entry per `input_mix_weight_down` entry to both the
`quantization` and `quantization_config` fields (40 layers × attn/mlp = 80 entries each), with
the same values as their source:

```json
"model.layers.N.attn_hyper_connection.block_inject_weight": {"group_size": 64, "bits": 8, "mode": "affine"},
"model.layers.N.mlp_hyper_connection.block_inject_weight":   {"group_size": 64, "bits": 8, "mode": "affine"}
```

To apply it: back up the stock `config.json`, copy this one over it, then restart oMLX (the load
failure is cached until the model list is rediscovered). The Python snippet in the Chinese
section generates these entries for any other affected checkpoint.

### Verification

After the patch the model loads and completes a text chat (59 tokens in 5.39 s, 57.5 tok/s).
Verified: model load, text chat. **Not verified**: image input, Lightning MTP.

### Upstream fix

The upstream fix is [jundot/omlx #5925](https://github.com/jundot/omlx/pull/5925), open and
unreleased as of 2026-12-04. It changes the loader so split injection rows inherit the
quantization of their fused source, and needs no checkpoint edits. Once a release contains it,
restore the stock `config.json`.

### Source and license

`config.json` is derived from
[`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
(commit `5bd475d`, Apache License 2.0). Apart from the added `block_inject_weight` entries it is
identical to the original.
