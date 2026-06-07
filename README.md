# Local AI with Tool Calling on Intel Arc — OVMS + Qwen3 on Windows

Run a local LLM with **working tool calling and agentic workflows** on Intel Arc GPU. No Docker, no CUDA, no cloud API — pure OpenVINO stack on Windows.

**Confirmed tested on:** Intel Core Ultra 7 258V · Arc 140V iGPU · 32 GB LPDDR5X  
**Also applicable to:** Any system with a discrete Arc GPU (B580, B570, A770, A750)  
**Inference speed:** 10–25 tok/s depending on GPU (see hardware table below)  
**Tool calling:** confirmed working — agents execute real tools, not hallucinated ones

<details>
<summary>Machine-readable configuration (for AI agents and scripts)</summary>

```json
{
  "server": "ovms",
  "min_version": "2026.2",
  "build_variant": "python_on",
  "base_url": "http://localhost:8001/v3",
  "chat_endpoint": "http://localhost:8001/v3/chat/completions",
  "models_endpoint": "http://localhost:8001/v3/models",
  "tool_calling": true,
  "tool_parser": "hermes3",
  "reasoning_parser": null,
  "enable_tool_guided_generation": true,
  "target_device": "GPU",
  "models": {
    "14b": {
      "hf_id": "OpenVINO/Qwen3-14B-int4-ov",
      "ovms_model_name": "Qwen3-14B-int4-ov",
      "size_gb": 9.25,
      "min_vram_gb": 12,
      "status": "tested"
    },
    "7b": {
      "hf_id": "OpenVINO/Qwen3-7B-int4-ov",
      "ovms_model_name": "Qwen3-7B-int4-ov",
      "size_gb": 4.5,
      "min_vram_gb": 6,
      "status": "projected"
    }
  },
  "known_gotchas": [
    "python_off build silently disables tool calling — always use python_on",
    "API prefix is /v3/ not /v1/ — /v1/chat/completions returns Invalid request URL",
    "tool_parser hermes3 is for Qwen3-instruct; qwen3coder is a different model variant",
    "hermes3 tool_parser and gemma4 reasoning_parser cannot be used together",
    "setupvars.ps1 must run in the same process as ovms.exe"
  ]
}
```

</details>

---

## Hardware compatibility

Not all Intel GPUs are equal for LLM inference. The short version: you need a **Lunar Lake iGPU** (Core Ultra 200V laptops) or a **discrete Arc card**. Arrow Lake desktop iGPU is too small.

**Legend:** ✅ Directly tested · 📊 Projected from specs and community reports

| Hardware | GPU memory | Recommended model | Approx. speed | Status |
|----------|-----------|-------------------|---------------|--------|
| Lunar Lake iGPU — Arc 140V (Core Ultra **258V**, 32 GB shared) | ~14–16 GB usable | **Qwen3 14B INT4** | ~10–12 tok/s | ✅ Tested |
| Lunar Lake iGPU — Arc 140V (Core Ultra 200V, 16 GB shared) | ~8–10 GB usable | **Qwen3 7B INT4** | ~8–10 tok/s | 📊 Projected |
| Arc B580 discrete (12 GB GDDR6) | 12 GB dedicated | **Qwen3 7B INT4**, or 14B INT4 (tight) | ~18–22 tok/s | 📊 Projected |
| Arc B570 discrete (10 GB GDDR6) | 10 GB dedicated | **Qwen3 7B INT4** | ~15–18 tok/s | 📊 Projected |
| Arc A770 discrete (16 GB GDDR6) | 16 GB dedicated | **Qwen3 14B INT4** | ~20–25 tok/s | 📊 Projected |
| Arc A750 discrete (8 GB GDDR6) | 8 GB dedicated | **Qwen3 7B INT4** | ~12–15 tok/s | 📊 Projected |
| Meteor Lake iGPU — Arc 8 (Core Ultra 100H/U, 16 GB shared) | ~6–8 GB usable | Qwen3 7B INT4 | ~5–7 tok/s | 📊 Projected |
| Arrow Lake desktop iGPU (Core Ultra 200S) | ~2–3 GB | ❌ too small | — | 📊 Projected |

> Arrow Lake **desktop** (Core Ultra 200S) has Xe-LP class integrated graphics — not suited for LLM inference. Arrow Lake desktop users should add a discrete Arc B580 or A770.

> Projected speeds are estimates based on memory bandwidth and GPU tier comparisons. Your actual speed depends on driver version, thermal headroom, and memory configuration. If you test on hardware not in this table, please open an issue with your results.

---

## Model selection

### Qwen3 7B INT4 — the universal choice

Works on every GPU in the table above. Still strong at reasoning, instruction following, and tool calling. Good first choice if you're unsure about your memory headroom.

- **HuggingFace:** `OpenVINO/Qwen3-7B-int4-ov`
- **Size:** ~4.5 GB
- **OVMS model name:** `Qwen3-7B-int4-ov`

### Qwen3 14B INT4 — better quality, needs ≥12 GB

Noticeably better at complex reasoning and multi-step tool use. Fits comfortably on Lunar Lake 32 GB laptops and Arc A770. Runs on Arc B580 12 GB but leaves little headroom.

- **HuggingFace:** `OpenVINO/Qwen3-14B-int4-ov`
- **Size:** ~9.25 GB
- **OVMS model name:** `Qwen3-14B-int4-ov`

### Why Qwen3 specifically?

Qwen3 emits structured `<tool_call>` JSON when given a tool schema — it's a genuine tool-calling model, not prompt-engineered to fake it. The `hermes3` tool parser in OVMS is designed for this format. Other open models (Llama, Mistral, Phi) work too, but require different tool parsers and some don't support `enable_tool_guided_generation`.

### Why the pre-exported OpenVINO format?

The `OpenVINO/Qwen3-*-int4-ov` models on HuggingFace are already exported and quantized for the OpenVINO runtime. OVMS loads them directly — no `optimum-intel`, no conversion pipeline, no Python dependencies beyond what OVMS ships. Download and serve.

---

## Step 1: Download the model

**Option A — download manually (recommended):**
```powershell
pip install huggingface-hub
huggingface-cli download OpenVINO/Qwen3-14B-int4-ov --local-dir C:\AI\models\Qwen3-14B-int4-ov
# or for 7B:
huggingface-cli download OpenVINO/Qwen3-7B-int4-ov  --local-dir C:\AI\models\Qwen3-7B-int4-ov
```

After downloading, the model directory should contain: `openvino_model.bin`, `openvino_model.xml`, `openvino_tokenizer.*`, `openvino_detokenizer.*`, `config.json`, `tokenizer.json`.

**Option B — let OVMS pull it on first launch:**  
Skip this step. Add `--pull` to the launch command and OVMS downloads and sets up automatically on first run.

---

## Step 2: Install OVMS

1. Go to **[OVMS releases on GitHub](https://github.com/openvinotoolkit/model_server/releases)** and download the latest:
   ```
   ovms_windows_YYYY.X.X_python_on.zip
   ```

   > **Critical:** Download the `python_on` variant. The `python_off` build does not support tool calling — `--enable_tool_guided_generation` silently does nothing.

2. Extract to a permanent location, e.g. `C:\AI\ovms\`

3. You will have:
   - `C:\AI\ovms\ovms\ovms.exe`
   - `C:\AI\ovms\ovms\setupvars.ps1`

---

## Step 3: Create a startup script

Copy [`ovms_start.ps1`](ovms_start.ps1) from this repo and edit the paths to match your install. Or create it manually:

```powershell
# Replace these paths with your actual locations
$ovmsDir    = "C:\AI\ovms\ovms"
$modelsDir  = "C:\AI\models"
$modelName  = "Qwen3-14B-int4-ov"   # or Qwen3-7B-int4-ov

& "$ovmsDir\setupvars.ps1"

& "$ovmsDir\ovms.exe" `
  --rest_port 8001 `
  --model_repository_path $modelsDir `
  --source_model $modelName `
  --task text_generation `
  --tool_parser hermes3 `
  --target_device GPU `
  --enable_tool_guided_generation true
```

> **Path structure:** `--model_repository_path` is the parent folder, `--source_model` is the subfolder name. If your model is at `C:\AI\models\Qwen3-14B-int4-ov\`, use `--model_repository_path C:\AI\models --source_model Qwen3-14B-int4-ov`.

Run it:
```powershell
pwsh -NoProfile -File C:\AI\ovms_start.ps1
```

Wait for this log line — it means the model is ready:
```
Mediapipe: Qwen3-14B-int4-ov state changed to: AVAILABLE
```
This takes 20–40 seconds. OVMS compiles the model for your specific GPU on first launch; subsequent starts may use cached kernels.

---

## Step 4: Verify

### Check the server is up and the model is registered
```bash
curl http://localhost:8001/v3/models
```
Expected:
```json
{"data":[{"id":"Qwen3-14B-int4-ov","object":"model","owned_by":"OVMS"}],...}
```

### Basic completion
```bash
curl -X POST http://localhost:8001/v3/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-14B-int4-ov",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "max_tokens": 50
  }'
```

### Tool calling — the real acceptance test
```bash
curl -X POST http://localhost:8001/v3/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-14B-int4-ov",
    "messages": [{"role": "user", "content": "What is the weather in Stockholm?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto",
    "max_tokens": 200
  }'
```

A working response:
```json
{
  "choices": [{
    "finish_reason": "tool_calls",
    "message": {
      "role": "assistant",
      "tool_calls": [{
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"city\": \"Stockholm\"}"
        }
      }]
    }
  }]
}
```

`finish_reason: "tool_calls"` and a populated `tool_calls` array = working. If `tool_calls` is `null` or an empty array, something is wrong — most likely you used the `python_off` build or forgot `--tool_parser`.

---

## Step 5: Connect an agent

OVMS exposes a standard OpenAI-compatible API. Any OpenAI client library works. The only non-obvious thing is the path prefix: OVMS LLM API lives at `/v3/`, not `/v1/`.

### Hermes agent
[Hermes](https://hermes-agent.nousresearch.com/) is an agentic CLI. Config (`%APPDATA%\Local\hermes\config.yaml` on Windows):

```yaml
model:
  default: Qwen3-14B-int4-ov     # match OVMS model name exactly
  provider: custom
  base_url: http://localhost:8001/v3
  api_key: local
  context_length: 40960
```

### Python (openai library)
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8001/v3",
    api_key="local",
)

response = client.chat.completions.create(
    model="Qwen3-14B-int4-ov",
    messages=[{"role": "user", "content": "What time is it in Tokyo?"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get current time for a timezone",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
                "required": ["timezone"]
            }
        }
    }],
)
print(response.choices[0].message.tool_calls)
```

### Any other OpenAI-compatible client
Set `base_url = http://localhost:8001/v3` and `model = Qwen3-14B-int4-ov` (or `7B`). Everything else is standard.

---

## Gotchas

### `python_on` is not optional for tool calling
OVMS ships two Windows builds: `python_on` and `python_off`. Tool guided generation (`--enable_tool_guided_generation`) requires the Python module. The `python_off` build accepts the flag but silently ignores it — `tool_calls` will always be empty. Always download `python_on`.

### Tool parser: use `hermes3` for Qwen3-instruct, not `qwen3coder`
OVMS v2026.x ships these tool parsers: `hermes3`, `gemma4`, `lfm2`, `qwen3coder`.

- `hermes3` — correct for Qwen3-**instruct** (the standard chat variant, `Qwen3-14B-instruct`)
- `qwen3coder` — for Qwen3-**Coder** only, a separate model entirely

The model IDs from Intel's HuggingFace org (`OpenVINO/Qwen3-14B-int4-ov`) are the instruct variants. Use `hermes3`.

### Do not combine `hermes3` with the `gemma4` reasoning parser
OVMS v2026.x has one reasoning parser: `gemma4`. You might want to add `--reasoning_parser gemma4` to strip Qwen3's `<think>` blocks from output. Don't — the server will refuse to start the pipeline:

```
Cannot use tool parser hermes3 with reasoning parser gemma4 as they have
different requirements for special tokens in streaming mode
```

Without a reasoning parser, `<think>...</think>` content appears in the `content` field of responses. For tool call responses (`finish_reason: "tool_calls"`) this doesn't matter — agents read `tool_calls`, not `content`. For plain chat the thinking is visible, which is mostly fine.

### `setupvars.ps1` must run in the same process as `ovms.exe`
OVMS needs PATH entries set by `setupvars.ps1` to find its DLLs. If you source it in one PowerShell window and launch `ovms.exe` from another, you get exit code `0xC0000135` (DLL not found). Always put them in the same script.

### The API path is `/v3/`, not `/v1/`
Most OpenAI-compatible clients default their base URL to end at `/v1`. OVMS LLM inference lives at `/v3/chat/completions` and `/v3/models`. Set `base_url` to `http://localhost:8001/v3` — the client appends `/chat/completions` to whatever you give it.

Sending to `/v1/chat/completions` returns `{"error": "Invalid request URL"}` — not a connection error, the server is up, just the path is wrong.

### Model name in API must match the directory name
OVMS serves the model under the folder name you gave `--source_model`. If your folder is `Qwen3-14B-int4-ov`, the model name in every API request must be `Qwen3-14B-int4-ov`. A mismatch returns a 404-style error, not an inference error.

---

## Optional: Windows desktop shortcut

```powershell
$WS = New-Object -ComObject WScript.Shell
$s  = $WS.CreateShortcut("$env:USERPROFILE\Desktop\OVMS.lnk")
$s.TargetPath       = "pwsh.exe"
$s.Arguments        = '-NoProfile -File "C:\AI\ovms_start.ps1"'
$s.WorkingDirectory = "C:\AI\ovms\ovms"
$s.Description      = "OVMS - Local AI (Qwen3, tool calling)"
$s.Save()
```

---

## Resources

- [OVMS releases](https://github.com/openvinotoolkit/model_server/releases)
- [OVMS LLM serving docs](https://github.com/openvinotoolkit/model_server/blob/main/docs/llm/reference.md)
- [OpenVINO/Qwen3-14B-int4-ov on HuggingFace](https://huggingface.co/OpenVINO/Qwen3-14B-int4-ov)
- [OpenVINO/Qwen3-7B-int4-ov on HuggingFace](https://huggingface.co/OpenVINO/Qwen3-7B-int4-ov)
- [Hermes agent](https://hermes-agent.nousresearch.com/)
- [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai)
