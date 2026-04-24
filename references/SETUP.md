# API Key 配置完整指南

按你用的 provider 不同，配置流程不一样。**推荐 OpenRouter**——一个 key 覆盖 100+ 模型。

---

## OpenRouter（推荐）

### 1. 注册 + 拿 key

1. 去 https://openrouter.ai 注册（支持 Google/GitHub 登录）
2. 充值（最低 $5，可以用 Stripe 或支付宝）
3. 去 [Keys 页面](https://openrouter.ai/settings/keys) 创建新 key（`sk-or-v1-...`）

### 2. **关键：开启 Provider Allowlist**

默认 OpenRouter 会帮你 route 到"最便宜的 provider"，但有些 provider 可能没在你的允许列表里。

去 https://openrouter.ai/settings/preferences，把你想测的厂商勾上：

| 如果你想测 | 需要允许的 provider |
|-----------|-------------------|
| DeepSeek 系列（R1/V3.x） | `deepseek`, `deepinfra`, `siliconflow`, `novita` |
| 阿里 Qwen 系列 | `qwen`, `alibaba` |
| 小米 MiMo | `xiaomi` |
| 月之暗面 Kimi | `moonshotai` |
| 智谱 GLM | `z-ai` |
| 字节 Seed | `seed`（注意不叫 `bytedance-seed`！） |
| MiniMax | `minimax` |
| 阶跃 StepFun | `stepfun` |
| 腾讯 Hunyuan/Hy3 | `siliconflow`（hunyuan 走第三方托管） |

### 3. 填入 .env

```bash
OPENROUTER_API_KEY=sk-or-v1-xxx
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

---

## DeepSeek 官方 API

### 1. 注册 + 拿 key

1. 去 https://platform.deepseek.com 注册
2. 充值（最低 ￥10）
3. 去 API Keys 创建 key（`sk-...`）

### 2. 填入 .env

```bash
DEEPSEEK_API_KEY=sk-xxx
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

**注意**：DeepSeek 官方只支持 `deepseek-v4-pro` 和 `deepseek-v4-flash`（他们自己的最新双档），老版本（R1 / V3）需要走 OpenRouter。

---

## 硅基流动（SiliconFlow）

**适用场景**：补充一些 OpenRouter 覆盖不到的国内开源模型（如 `ByteDance-Seed/Seed-OSS-36B-Instruct`）。

1. 去 https://cloud.siliconflow.cn 注册（支持手机号）
2. 新用户赠 ￥14 体验额度
3. 进 API 密钥页面创建（`sk-...`）

```bash
SILICONFLOW_API_KEY=sk-xxx
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
```

---

## 火山引擎（字节 Doubao）

**适用场景**：评测字节 `Doubao-Seed-2.0-Pro`（闭源，只有火山引擎独家）。

1. 去 https://www.volcengine.com 注册（需要手机+实名）
2. 开通"火山方舟"大模型服务
3. 进 [方舟控制台](https://console.volcengine.com/ark)，"API Key 管理"创建
4. 创建接入点：选模型如 `doubao-seed-2-0-pro-260215`

```bash
VOLCES_API_KEY=xxx
VOLCES_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
```

---

## 自部署 vLLM / Ollama

**适用场景**：评测你自己训练的模型、或开源模型本地部署。

### vLLM

```bash
# 启动 vLLM server
vllm serve meta-llama/Llama-3-8B --port 8000 --served-model-name my-model
```

### Ollama

```bash
ollama serve  # 默认 http://localhost:11434
# 模型名如 llama3:8b
```

### 配置

```bash
CUSTOM_BASE_URL=http://localhost:8000/v1   # vLLM
# 或 http://localhost:11434/v1  # Ollama
CUSTOM_API_KEY=dummy
```

然后评测时：
```bash
python runner.py --model custom/my-model --bench gsm8k --n 50
```

---

## HuggingFace Token（可选）

**用于**：下载 gated 数据集（如 GPQA）。

1. 去 https://huggingface.co/settings/tokens 创建 token
2. 同意对应数据集的访问协议（如 https://huggingface.co/datasets/Idavidrein/gpqa）

```bash
HF_TOKEN=hf_xxx
```

---

## 省钱建议

1. **先跑 Flash/Mini 档**验证：便宜、快、准确率不输旗舰
2. **样本先用 N=20 跑一遍**确认流程没问题，再上 N=50 或 100
3. **关掉你不关心的 bench**：比如不做代码产品就跳过 HumanEval
4. **OpenRouter 上免费档（`:free` 后缀）** 可以零成本跑，但有限流风险

参考成本（本次 19 模型 × 7 bench × 50-100 题）：
- OpenRouter 账单：**$35.47**
- 总 tokens：16 M（其中 12 M 是 reasoning）
