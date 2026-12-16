<#
.SYNOPSIS
    Khoi chay PersonaForge Sandbox cuc bo (llama-server Vulkan + FastAPI).

.EXAMPLE
    .\start_sandbox.ps1
    .\start_sandbox.ps1 -OpenBrowser
#>

[CmdletBinding()]
param(
    [switch]$OpenBrowser,
    [int]$WebPort = $(if ($env:PERSONA_WEB_PORT) { [int]$env:PERSONA_WEB_PORT } else { 8005 }),
    [int]$LlmPort = $(if ($env:PERSONA_LLM_PORT) { [int]$env:PERSONA_LLM_PORT } else { 8081 }),
    [string]$VulkanDevice = $(if ($env:PERSONA_VULKAN_DEVICE) { $env:PERSONA_VULKAN_DEVICE } else { "Vulkan1" })
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

function Resolve-HealthCareRoot {
    if ($env:PERSONA_HEALTHCARE_ROOT -and (Test-Path $env:PERSONA_HEALTHCARE_ROOT)) {
        return $env:PERSONA_HEALTHCARE_ROOT
    }
    $parent1 = Split-Path -Parent $ProjectRoot
    $parent2 = Split-Path -Parent $parent1
    $candidates = @(
        (Join-Path $parent1 "HealthCare"),
        (Join-Path $parent2 "HealthCare")
    )
    foreach ($cand in $candidates) {
        if (Test-Path $cand) {
            return $cand
        }
    }
    return $candidates[-1]
}

$HealthCareRoot = Resolve-HealthCareRoot
$LocalLlamaExe = Join-Path $ProjectRoot "bin\llama\llama-server.exe"
$LlamaExe = if ($env:PERSONA_LLAMA_BIN) {
    $env:PERSONA_LLAMA_BIN
} elseif (Test-Path $LocalLlamaExe) {
    $LocalLlamaExe
} else {
    Join-Path $HealthCareRoot "bin\llama\llama-server.exe"
}
$LocalBaseModel = Join-Path $ProjectRoot "models\llm\qwen2.5-3b-instruct-q4_k_m.gguf"
$BaseHealthCareModel = if (Test-Path $LocalBaseModel) {
    $LocalBaseModel
} else {
    Join-Path $HealthCareRoot "models\llm\qwen2.5-3b-instruct-q4_k_m.gguf"
}
$LoraAdapterPath = Join-Path $ProjectRoot "models\personaforge-lora-f16.gguf"
$LoraScale = if ($env:PERSONA_LORA_SCALE) { $env:PERSONA_LORA_SCALE } else { "0.20" }
$FineTunedModel = Join-Path $ProjectRoot "models\personaforge-qwen2.5-3b-q4_k_m.gguf"
$UseScaledLora = (-not $env:PERSONA_LLM_MODEL_PATH) -and (Test-Path $LoraAdapterPath) -and (Test-Path $BaseHealthCareModel)

$ModelPath = if ($env:PERSONA_LLM_MODEL_PATH) {
    $env:PERSONA_LLM_MODEL_PATH
} elseif ($UseScaledLora) {
    $BaseHealthCareModel
} elseif (Test-Path $FineTunedModel) {
    $FineTunedModel
} else {
    $BaseHealthCareModel
}
$ModelAlias = if ($env:PERSONA_LLM_MODEL) {
    $env:PERSONA_LLM_MODEL
} elseif ($UseScaledLora) {
    "personaforge-qwen2.5:3b+lora"
} elseif (Test-Path $FineTunedModel) {
    "personaforge-qwen2.5:3b"
} else {
    "qwen2.5:3b"
}
$LogsDir = Join-Path $ProjectRoot "logs"
$LlamaHealthUrl = "http://127.0.0.1:$LlmPort/health"
$WebHealthUrl = "http://127.0.0.1:$WebPort/health"
$PrimaryDomainUrl = "http://persona.localhost:$WebPort"
$FallbackUrl = "http://localhost:$WebPort"

function Test-LlamaHealth {
    param([string]$Url)
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Test-PortInUse {
    param([int]$Port)
    try {
        $conn = Get-NetTCPConnection -LocalAddress "127.0.0.1" -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        return ($null -ne $conn)
    } catch {
        return $false
    }
}

Push-Location $ProjectRoot
$llamaProc = $null
$startedLlama = $false
$browserJob = $null

try {
    Write-Host ""
    Write-Host "PersonaForge - Khoi dong Sandbox Nhan vat AI cuc bo" -ForegroundColor Cyan

    if (Test-LlamaHealth -Url $LlamaHealthUrl) {
        Write-Host "[1/2] Dang dung lai llama-server dang chay tai $LlamaHealthUrl" -ForegroundColor Green
    } else {
        if (-not (Test-Path $LlamaExe)) {
            throw "Khong tim thay $LlamaExe. Hay kiem tra PERSONA_LLAMA_BIN hoac thu muc HealthCare."
        }
        if (-not (Test-Path $ModelPath)) {
            throw "Khong tim thay file mo hinh tai $ModelPath. Hay kiem tra PERSONA_LLM_MODEL_PATH."
        }

        if (-not (Test-Path $LogsDir)) {
            New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
        }
        $stdoutLog = Join-Path $LogsDir "llama-server.out.log"
        $stderrLog = Join-Path $LogsDir "llama-server.err.log"

        $quotedModelPath = "`"$ModelPath`""
        $llamaArgs = @(
            "--model", $quotedModelPath,
            "--alias", $ModelAlias,
            "--device", $VulkanDevice,
            "-ngl", "99",
            "-c", "4096",
            "-fa", "off",
            "--host", "127.0.0.1",
            "--port", "$LlmPort"
        )
        if ($UseScaledLora) {
            # Use relative path because Windows drive letter colon (C:) conflicts with llama.cpp FNAME:SCALE parser
            $quotedLoraSpec = "`"models\personaforge-lora-f16.gguf:${LoraScale}`""
            $llamaArgs += @("--lora-scaled", $quotedLoraSpec)
        }

        Write-Host "[1/2] Dang khoi dong llama-server ($VulkanDevice, port $LlmPort)..." -ForegroundColor Yellow
        $llamaProc = Start-Process `
            -FilePath $LlamaExe `
            -ArgumentList $llamaArgs `
            -WorkingDirectory $ProjectRoot `
            -RedirectStandardOutput $stdoutLog `
            -RedirectStandardError $stderrLog `
            -NoNewWindow `
            -PassThru
        $startedLlama = $true

        $deadline = (Get-Date).AddSeconds(90)
        $ready = $false
        while ((Get-Date) -lt $deadline) {
            if ($llamaProc.HasExited) {
                $errTail = ""
                if (Test-Path $stderrLog) {
                    $errTail = (Get-Content $stderrLog -Tail 20) -join "`n"
                }
                throw "llama-server da dung som (exit code $($llamaProc.ExitCode)).`n$errTail"
            }
            if (Test-LlamaHealth -Url $LlamaHealthUrl) {
                $ready = $true
                break
            }
            Start-Sleep -Milliseconds 500
        }

        if (-not $ready) {
            throw "Qua thoi gian cho llama-server tai $LlamaHealthUrl. Xem log tai $stderrLog"
        }

        Write-Host "[1/2] llama-server san sang (PID $($llamaProc.Id))." -ForegroundColor Green
    }

    if (Test-PortInUse -Port $WebPort) {
        Write-Host "Cong $WebPort dang duoc su dung. Hay tat tien trinh cu hoac chay: .\start_sandbox.ps1 -WebPort 8006" -ForegroundColor Red
        exit 1
    }

    if (-not $env:PERSONA_LLM_URL) {
        $env:PERSONA_LLM_URL = "http://127.0.0.1:$LlmPort/v1"
    }

    Write-Host ""
    Write-Host "Dia chi truy cap:" -ForegroundColor White
    Write-Host "  - $PrimaryDomainUrl" -ForegroundColor Green
    Write-Host "  - $FallbackUrl" -ForegroundColor Cyan
    Write-Host "Nhan Ctrl+C de dung may chu web (va llama-server neu do script nay khoi dong)." -ForegroundColor Gray
    Write-Host ""

    if ($OpenBrowser) {
        $browserJob = Start-Job -ScriptBlock {
            param($HealthUrl, $OpenUrl)
            $deadline = (Get-Date).AddSeconds(45)
            while ((Get-Date) -lt $deadline) {
                try {
                    $r = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
                    if ($r.StatusCode -eq 200) {
                        Start-Process $OpenUrl
                        return
                    }
                } catch {}
                Start-Sleep -Milliseconds 500
            }
            Start-Process $OpenUrl
        } -ArgumentList $WebHealthUrl, $PrimaryDomainUrl
    }

    Write-Host "[2/2] Dang khoi dong web server (port $WebPort)..." -ForegroundColor Yellow
    & python -m uvicorn src.api:app --host 127.0.0.1 --port $WebPort
}
finally {
    Write-Host ""
    Write-Host "Dang dung tien trinh..." -ForegroundColor Yellow
    if ($null -ne $browserJob) {
        Stop-Job -Job $browserJob -ErrorAction SilentlyContinue
        Remove-Job -Job $browserJob -Force -ErrorAction SilentlyContinue
    }
    if ($startedLlama -and $null -ne $llamaProc) {
        try {
            if (-not $llamaProc.HasExited) {
                Stop-Process -Id $llamaProc.Id -Force -ErrorAction SilentlyContinue
                Write-Host "Da dung llama-server (PID $($llamaProc.Id))." -ForegroundColor Green
            }
        } catch {
            Write-Host "Khong the dung llama-server (PID $($llamaProc.Id)): $_" -ForegroundColor Red
        }
    }
    Pop-Location
}
