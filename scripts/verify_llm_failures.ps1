# Failure behaviour of /explain (agents profile running). Writes docs/report/verification/llm_failures.md
#   1. Ollama stopped  -> report_status "unavailable", five model results still present, no invented text
#   2. LLM timeout     -> orchestrator restarted with AGENT_HTTP_TIMEOUT_S=5, same expectations
# Both steps restore the previous state (llm-server started again, orchestrator back to its normal timeout).
param([string]$Model = $env:OLLAMA_MODEL)
$ErrorActionPreference = 'Continue'
Set-Location (Join-Path $PSScriptRoot '..')
$wav = 'tests\fixtures\golden_v2\wavs\pascal_murmur_197_1308141235553_D.wav'
$rows = @()

function Invoke-Explain {
  $t = Get-Date
  $raw = curl.exe -s -m 600 -F "file=@$wav;type=audio/wav" -F "user_prompt=What do these results mean?" http://localhost:8080/explain
  $s = [math]::Round(((Get-Date) - $t).TotalSeconds, 1)
  try { $j = $raw | ConvertFrom-Json } catch { $j = $null }
  return @{ body = $j; seconds = $s; raw = $raw }
}

function Test-Case($name, $r) {
  $b = $r.body
  $rep = $b.clinical_reasoning
  $ok = ($b -ne $null) -and ($rep.report_status -eq 'unavailable') -and (-not $rep.llm_used) -and `
        ([string]::IsNullOrEmpty($rep.clinical_summary)) -and (@($rep.recommendations).Count -eq 0) -and `
        (@($b.audio_result.models).Count -eq 5) -and ($b.audio_result.status -eq 'ok') -and (-not $b.simulated)
  return [pscustomobject]@{ case = $name; pass = $ok; report_status = $rep.report_status; reason = $rep.unavailable_reason;
    models = @($b.audio_result.models).Count; seconds = $r.seconds; errors = ($b.errors -join ' | ') }
}

# 1. Ollama stopped
docker compose --profile agents stop llm-server | Out-Null
$rows += Test-Case 'Ollama stopped' (Invoke-Explain)
docker compose --profile agents start llm-server | Out-Null
for ($i = 0; $i -lt 60; $i++) { Start-Sleep 5; if ((docker compose --profile agents ps llm-server --format '{{.Status}}') -match '\(healthy\)') { break } }

# 2. Timeout (5 s is shorter than any 7B answer on CPU)
$env:OLLAMA_MODEL = $Model
$env:AGENT_HTTP_TIMEOUT_S = '5'
docker compose --profile agents up -d --no-deps agent-orchestrator 2>&1 | Out-Null
for ($i = 0; $i -lt 30; $i++) { Start-Sleep 5; if ((docker compose --profile agents ps agent-orchestrator --format '{{.Status}}') -match '\(healthy\)') { break } }
$rows += Test-Case 'LLM timeout (5 s)' (Invoke-Explain)
Remove-Item Env:AGENT_HTTP_TIMEOUT_S
docker compose --profile agents up -d --no-deps agent-orchestrator 2>&1 | Out-Null
for ($i = 0; $i -lt 30; $i++) { Start-Sleep 5; if ((docker compose --profile agents ps agent-orchestrator --format '{{.Status}}') -match '\(healthy\)') { break } }

$md = @("# /explain failure behaviour (model: $Model)", '', '| Case | Pass | report_status | Model results kept | Seconds | Reason | Agent errors |', '|---|---|---|---|---|---|---|')
foreach ($r in $rows) { $md += "| $($r.case) | $(if ($r.pass) {'pass'} else {'**FAIL**'}) | $($r.report_status) | $($r.models) | $($r.seconds) | $($r.reason) | $($r.errors) |" }
$md -join "`n" | Out-File -Encoding utf8 docs\report\verification\llm_failures.md
$rows | Format-Table -AutoSize | Out-String -Width 250
