# OVMS startup script — Qwen3 with tool calling on Intel Arc GPU
# Edit the three variables below, then run:
#   pwsh -NoProfile -File ovms_start.ps1

$ovmsDir   = "C:\AI\ovms\ovms"          # path to ovms.exe and setupvars.ps1
$modelsDir = "C:\AI\models"              # parent folder containing the model subfolder
$modelName = "Qwen3-14B-int4-ov"        # subfolder name (also becomes the API model name)
                                         # alternatives: Qwen3-7B-int4-ov

& "$ovmsDir\setupvars.ps1"

& "$ovmsDir\ovms.exe" `
  --rest_port 8001 `
  --model_repository_path $modelsDir `
  --source_model $modelName `
  --task text_generation `
  --tool_parser hermes3 `
  --target_device GPU `
  --enable_tool_guided_generation true
