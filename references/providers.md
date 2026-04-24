# Provider 路由规则与常见坑

## 路由规则

`runner.py` 的 `resolve_provider()` 函数按**模型名前缀**自动选 provider：

```python
def resolve_provider(model: str) -> tuple[str, str, dict]:
    # 1) DeepSeek 官方 API（仅两个模型）
    if model in ("deepseek-v4-pro", "deepseek-v4-flash"):
        return (DEEPSEEK_API_KEY, "https://api.deepseek.com", {})

    # 2) 自部署 custom endpoint
    if model.startswith("custom/"):
        return (CUSTOM_API_KEY, CUSTOM_BASE_URL, {})

    # 3) 其他：走 OpenRouter，根据前缀映射 provider slug
    KNOWN_PROVIDERS = {
        "xiaomi": "xiaomi",
        "qwen": "qwen",
        "moonshotai": "moonshotai",
        "z-ai": "z-ai",
        "minimax": "minimax",
        "stepfun": "stepfun",
        "deepseek": "deepseek",         # 非 V4 的老版本走 OR
        "bytedance-seed": "seed",       # 注意：OR 上叫 "seed"，不是 "bytedance-seed"
    }
    provider_group = model.split("/", 1)[0]
    or_provider = KNOWN_PROVIDERS.get(provider_group)
    extra = {"provider": {"only": [or_provider]}} if or_provider else {}
    return (OPENROUTER_API_KEY, OPENROUTER_BASE_URL, extra)
```

**为什么有些模型不加 provider filter？** 比如 `tencent/hunyuan-a13b-instruct`，OR 上只有 SiliconFlow 在托管它，加 `{provider:{only:["tencent"]}}` 反而 404。所以对未知前缀让 OR 自动路由。

---

## 常见坑

### ① OpenRouter 404：`No allowed providers are available`

**原因**：你的 OR 账号 allowlist 里没开启对应 provider。

**修复**：去 https://openrouter.ai/settings/preferences 把缺失的 provider 勾上。

错误信息里的 `available_providers` 字段告诉你**这个模型具体是由哪些 provider 托管的**，你至少要允许其中一个：

```json
"available_providers": ["deepinfra", "siliconflow", "atlas-cloud", "novita", "together"]
```

### ② 429：`temporarily rate-limited upstream`

**原因**：某家 provider 的上游限流（不是 OR 本身）。

**典型场景**：`z-ai/glm-4.7-flash` 被 Z.AI 端严格限流。

**修复**：
- 换 provider（把这个模型跳过）
- 降 concurrency（从 12 降到 5）
- 过几分钟重试
- 或走该模型的官方 API（绕过 OR）

### ③ `:free` 档模型限流严重

免费档（模型名后缀 `:free`）有每分钟 QPS 限制 + 优先级靠后。

**修复**：concurrency 降到 3，或者测付费档。

### ④ HuggingFace 数据集 gated

GPQA、某些 MMLU 细分子集需要 HF token 才能下载。

**修复**：
- 在 .env 里加 `HF_TOKEN=hf_xxx`
- 去对应数据集页面点"Request access"并同意协议

### ⑤ 并发加载 MMLU 时卡死

`cais/mmlu` 的 57 个 subject 数据集如果多进程并发加载同一 HF cache，可能出现 filelock 死锁。

**修复**：
- 预先在单进程跑一遍 `load_dataset("cais/mmlu", subj, split="test")` 把所有 subject 缓存下来
- 或改 orchestrator 用 asyncio 代替 subprocess（共享同一进程的 cache）

### ⑥ 某些模型最后 1-2 题超时

**症状**：concurrency=12 时，前 48 题都正常，最后 1-2 题单题 >10 分钟没返回。

**原因**：provider 上游"尾延迟"问题（队列优先级降级、特定难题 reasoning 陷入死循环）。

**修复**：
- orchestrator5.py 里有保护：进程 kill 时不会丢已完成的 jsonl
- 可以在 runner.py 里加"每题超时 120s"硬限制：

```python
resp = await asyncio.wait_for(
    client.chat.completions.create(...),
    timeout=120,
)
```

---

## 扩展新 provider

### 示例：加「新智元 DeepX」

假设这家 provider：
- endpoint：`https://api.deepx.ai/v1`
- 模型名：`deepx/x1-pro`

**改 `.env.example`**：

```bash
DEEPX_API_KEY=
DEEPX_BASE_URL=https://api.deepx.ai/v1
```

**改 `runner.py` 的 `resolve_provider()`**：

```python
if model.startswith("deepx/"):
    return (
        os.environ["DEEPX_API_KEY"],
        os.environ.get("DEEPX_BASE_URL"),
        {},
    )
```

就这样。API 格式只要是 OpenAI 兼容，`call_once()` 里的代码不用改。

---

## 主流 provider 价格一览表（2026-04 快照）

| Provider / 模型 | $/M input | $/M output | 备注 |
|-----------------|-----------|------------|------|
| **DeepSeek V4-Flash** | 0.14 | 0.28 | 最便宜的旗舰 |
| **DeepSeek V4-Pro** | 1.74 | 3.48 | |
| xiaomi/mimo-v2.5-pro | 1.00 | 3.00 | |
| xiaomi/mimo-v2.5 | 0.40 | 2.00 | |
| qwen/qwen3-max-thinking | 0.78 | 3.90 | |
| qwen/qwen3.6-plus | 0.33 | 1.95 | |
| qwen/qwen3.5-397b-a17b | 0.39 | 2.34 | |
| moonshotai/kimi-k2.6 | 0.74 | 4.66 | **最贵的 output** |
| moonshotai/kimi-k2.5 | 0.44 | 2.00 | |
| z-ai/glm-5 | 0.60 | 2.08 | |
| z-ai/glm-4.7 | 0.38 | 1.74 | |
| z-ai/glm-5.1 | 1.05 | 3.50 | |
| minimax/minimax-m2.7 | 0.30 | 1.20 | |
| bytedance-seed/seed-1.6 | 0.25 | 2.00 | |
| bytedance-seed/seed-2.0-mini | 0.10 | 0.40 | 极便宜 |
| stepfun/step-3.5-flash | 0.10 | 0.30 | 极便宜 |
| tencent/hy3-preview:free | 0 | 0 | 免费档但有限流 |

OpenRouter 额外收 **~5% 平台费**，reasoning tokens 某些 provider 会单独计费（溢价 ~20%）。估算公式：

```
实际账单 ≈ 按 provider 定价估算 × 1.25
```
