<#
.SYNOPSIS
    PAWN Engine (Phase 1) — Universal Low-VRAM (8 GB NVIDIA GPU) CUDA + TurboQuant LLM Server Launcher.
.DESCRIPTION
    Model-agnostic llama-server launcher engineered specifically for 8 GB NVIDIA GPUs
    (RTX 4060 / 4070 / 3060 Ti / 3070 / 2060S / 2070 / 5060) on Windows 10/11 + 16-32 GB RAM.

    Automatically routes each profile to the fastest patched backend:
      - build-cuda\bin\llama-server.exe       (Mainline CUDA + low-VRAM fattn.cu patch: 64K-256K q4_0/q8_0, DFlash, MoE)
      - build-turboquant\bin\llama-server.exe (TurboQuant CUDA + low-VRAM fattn.cu patch: 128K-384K turbo3/turbo2)

    Built-in protections & accelerators:
      1. GGML_CUDA_FA_NO_F16_DEQUANT=1: Enables the custom fattn.cu patch, eliminating ~911 MiB of
         F16 K/V dequantization scratch at 256K context (over 4 GiB saved at 1M!).
      2. Default ngram-mod speculative stacking (--spec-type ngram-mod,draft-mtp / draft-dflash / ngram-mod):
         0.0 MiB extra dedicated VRAM; verified 2.42x speedup (71 -> 172 tok/s) on real code edits!
      3. MTP / Draft KV Leak Fix: Explicitly quantizes draft KV (-ctkd / -ctvd) so speculative
         decoding never silently leaks 512-1,024 MiB as uncompressed F16 into Windows WDDM RAM.
      4. Instant GGUF v2/v3 Header Inspector (<10 ms, pure .NET): Auto-detects architecture, layer
         count, KV geometry, MTP head presence, MoE expert count, and multi-shard total size.
      5. Live Auto-WDDM-Guard: Reads real-time free VRAM via nvidia-smi and surgically offloads
         only the exact minimum FFN blocks (-ot blk.(0|1|...).ffn_.*=CPU --load-mode none for
         AVX2/AVX-VNNI weight repacking), keeping 100% of attention & SSM layers on GPU — or
         automatically engages --cpu-moe + dynamic --moe-cache-mib for large Sparse MoE models.
      6. Zero-VRAM Vision (-Vision / -Mmproj): Runs mmproj on CPU (--no-mmproj-offload) for 0 MiB VRAM.

.PARAMETER Profile
    --- Mainline CUDA (Fastest 64K-128K Speed, Prefill & MoE) ---
    agent-64k       : 64K q4_0 + ngram-mod (+ MTP) | 100% GPU, drops old <think> traces
    turbo-64k       : 64K q8_0 + ngram-mod (+ MTP) | Near-lossless KV, 100% GPU
    fast-128k       : 128K q4_0 + ngram-mod (+ MTP) | Best daily driver, 100% GPU
    gpu-200k        : 200K q4_0 + ngram-mod | Max 100%-GPU q4_0 context (MTP off)
    256k-deep       : TRUE 256K q4_0 + ngram-mod | Fastest long-prompt prefill (MTP off)
    ultra-512k      : EXTREME 512K q4_0 RAM-KV (-nkvo) + ngram-mod (+ MTP) | All weights on GPU

    --- TurboQuant CUDA (Fastest TRUE 256K & EXTREME 384K on 8 GB VRAM) ---
    128k-turbo3     : 128K turbo3 + ngram-mod (+ MTP) | Ultra-low VRAM 128K (100% GPU)
    256k-turbo3     : TRUE 256K turbo3 + ngram-mod (+ MTP) | Best 256K speed/accuracy (100% NIAH!)
    256k-turbo3-gpu : TRUE 256K turbo3 + ngram-mod | 100% GPU (0 FFN offload!), MTP off
    256k-turbo2     : TRUE 256K turbo2 + ngram-mod (+ MTP) | Max 256K speed (~60 tok/s!)
    384k-turbo2     : EXTREME 384K (393K) turbo2 + ngram-mod | 100% GPU (MTP off)
    256k-mtp        : Alias for 256k-turbo3

    --- Sparse MoE Hybrid (8 GB VRAM + 16-32 GB System RAM, e.g. Qwen3.6-35B-A3B) ---
    moe-128k        : 128K q8_0 KV + --cpu-moe + dynamic --moe-cache-mib + ngram-mod
    moe-256k        : TRUE 256K q4_0 KV + --cpu-moe + dynamic --moe-cache-mib + ngram-mod

.PARAMETER Model
    Path, filename inside models\, or unique substring of any .gguf model.
    If omitted, automatically picks the first non-mmproj .gguf inside models\.
.PARAMETER DraftModel
    Optional external drafter .gguf (e.g. Qwen3.5-9B-DFlash, EAGLE-3, or small draft model).
.PARAMETER DraftType
    Drafter type when -DraftModel is provided: auto (default), dflash, eagle3, simple, dspark.
.PARAMETER DraftNMax
    Override max neural draft tokens (0 = smart default: 2 for MTP, 7 for DFlash, 5 for EAGLE-3/simple).
.PARAMETER Mmproj
    Optional vision projector .gguf path/name (auto-enables -Vision on CPU for 0 MiB VRAM).
.PARAMETER Vision
    Enables vision projector on CPU (--no-mmproj-offload) for 0 MiB GPU VRAM cost.
.PARAMETER NoNgram
    Disables ngram-mod speculative stacking (enabled by default for free 1.4x-3x code edit speed).
.PARAMETER NgramMax
    Max tokens ngram-mod can draft per step (default: 32; 0.0 MiB extra VRAM).
.PARAMETER AdaptiveMtp
    Uses draft-mtp-adaptive (n=4) on TurboQuant profiles instead of steady draft-mtp (n=2).
.PARAMETER CtxSize
    Optional context length override (0 = use profile default).
.PARAMETER MoeCacheMiB
    Optional GPU MoE expert cache size in MiB (-1 = auto-sized to live free VRAM).
.PARAMETER CpuThreads
    Override CPU thread count (0 = auto: 8 dense GPU, 10 dense FFN-offload, 6 P-cores for MoE).
.PARAMETER NoReasoningPreserve
    Drops old <think> scratchpads from past turns in multi-turn agentic chats.
.PARAMETER Temp
    Sampling temperature (default: 0.6).
.PARAMETER RepeatPenalty
    Repeat penalty (default: 1.00 disabled; set e.g. 1.05 for models prone to looping).
.PARAMETER Alias
    Custom OpenAI API model ID (defaults to <ModelStem>-<Profile>).
.PARAMETER SafetyMarginMiB
    Dedicated VRAM safety cushion kept free to prevent Windows WDDM spillover (default: 275 MiB).
.PARAMETER ForceAllGpu
    Disables Auto-WDDM-Guard dense FFN offloading.
.PARAMETER ExtraArgs
    Optional raw extra arguments appended verbatim to llama-server.exe.
.EXAMPLE
    .\start-llm.ps1 -Profile fast-128k
.EXAMPLE
    .\start-llm.ps1 -Model OmniCoder-9B-Q4_K_M.gguf -Profile fast-128k
.EXAMPLE
    .\start-llm.ps1 -Model Qwen3.5-9B-Heretic.gguf -DraftModel Qwen3.5-9B-DFlash-Q4_K_M.gguf -Profile agent-64k
.EXAMPLE
    .\start-llm.ps1 -Model Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -Profile moe-128k
#>
[CmdletBinding()]
param(
    [ValidateSet(
        "agent-64k", "turbo-64k", "fast-128k", "gpu-200k", "256k-deep", "ultra-512k",
        "128k-turbo3", "256k-turbo3", "256k-turbo3-gpu", "256k-turbo2", "384k-turbo2", "256k-mtp",
        "moe-128k", "moe-256k"
    )]
    [string]$Profile = "fast-128k",

    [string]$Model = "",

    [string]$DraftModel = "",

    [ValidateSet("auto", "dflash", "eagle3", "simple", "dspark")]
    [string]$DraftType = "auto",

    [int]$DraftNMax = 0,

    [string]$Mmproj = "",

    [switch]$Vision,

    [switch]$NoNgram,

    [int]$NgramMax = 32,

    [switch]$AdaptiveMtp,

    [int]$CtxSize = 0,

    [int]$MoeCacheMiB = -1,

    [int]$CpuThreads = 0,

    [switch]$NoReasoningPreserve,

    [double]$Temp = 0.6,

    [double]$RepeatPenalty = -1.0,

    [string]$Alias = "",

    [int]$SafetyMarginMiB = 275,

    [switch]$ForceAllGpu,

    [string]$HostAddr = "127.0.0.1",

    [int]$Port = 8080,

    [string[]]$ExtraArgs = @(),

    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RootDir    = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModelsDir  = Join-Path $RootDir "models"

# Locate backend binaries (supports standard dual-engine layout or flat extract)
function Find-ServerBinary {
    param([string]$PreferredBackend)
    $candidates = if ($PreferredBackend -eq "turboquant") {
        @(
            (Join-Path $RootDir "build-turboquant\bin\llama-server.exe"),
            (Join-Path $RootDir "bin-turboquant\llama-server.exe"),
            (Join-Path $RootDir "llama-server-turboquant.exe")
        )
    } else {
        @(
            (Join-Path $RootDir "build-cuda\bin\llama-server.exe"),
            (Join-Path $RootDir "bin-cuda\llama-server.exe"),
            (Join-Path $RootDir "bin\llama-server.exe"),
            (Join-Path $RootDir "llama-server.exe")
        )
    }
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return (Resolve-Path -LiteralPath $c).Path }
    }
    $hint = if ($PreferredBackend -eq "turboquant") {
        "Extract pawn-engine-turboquant-win-x64-*.zip into $RootDir (or run .\scripts\build.ps1 -Target turboquant)."
    } else {
        "Extract pawn-engine-cuda-win-x64-*.zip into $RootDir (or run .\scripts\build.ps1 -Target cuda)."
    }
    throw "Server binary for '$PreferredBackend' not found.`n$hint"
}

# ------------------------------------------------------------------
# Helper 1: Resolve model / draft / mmproj path flexibly
# ------------------------------------------------------------------
function Resolve-GgufFile {
    param(
        [string]$InputPath,
        [string]$SearchDir,
        [switch]$ExcludeMmproj,
        [string]$Label = "Model"
    )
    if ([string]::IsNullOrWhiteSpace($InputPath)) {
        if (Test-Path -LiteralPath $SearchDir) {
            $candidates = @(Get-ChildItem -LiteralPath $SearchDir -Filter "*.gguf" -File | Where-Object {
                (-not $ExcludeMmproj -or $_.Name -notmatch '(?i)^mmproj') -and
                ($_.Name -notmatch '-000(0[2-9]|[1-9]\d)-of-\d{5}\.gguf$')
            } | Sort-Object Name)
            if ($candidates.Count -gt 0) { return $candidates[0].FullName }
        }
        throw "$Label file not found. Place any .gguf model inside '$SearchDir' or pass -Model <path-to-model.gguf>."
    }

    if (Test-Path -LiteralPath $InputPath) {
        return (Resolve-Path -LiteralPath $InputPath).Path
    }

    $inModels = Join-Path $SearchDir $InputPath
    if (Test-Path -LiteralPath $inModels) {
        return (Resolve-Path -LiteralPath $inModels).Path
    }

    if (-not $InputPath.EndsWith(".gguf", [System.StringComparison]::OrdinalIgnoreCase)) {
        $withExt = Join-Path $SearchDir ($InputPath + ".gguf")
        if (Test-Path -LiteralPath $withExt) {
            return (Resolve-Path -LiteralPath $withExt).Path
        }
    }

    if (Test-Path -LiteralPath $SearchDir) {
        $matches = @(Get-ChildItem -LiteralPath $SearchDir -Filter "*.gguf" -File | Where-Object {
            $_.Name -like "*$InputPath*" -and
            (-not $ExcludeMmproj -or $_.Name -notmatch '(?i)^mmproj') -and
            ($_.Name -notmatch '-000(0[2-9]|[1-9]\d)-of-\d{5}\.gguf$')
        })
        if ($matches.Count -eq 1) { return $matches[0].FullName }
        if ($matches.Count -gt 1) {
            $list = ($matches | ForEach-Object { "  - $($_.Name)" }) -join "`n"
            throw "Multiple $Label files match '$InputPath' in ${SearchDir}:`n$list`nPlease pass a more specific filename."
        }
    }

    throw "$Label file not found: '$InputPath' (checked current path and $SearchDir)."
}

# ------------------------------------------------------------------
# Helper 2: Compute total size in MiB across single or multi-shard GGUF
# ------------------------------------------------------------------
function Get-GgufTotalSizeMiB {
    param([string]$FilePath)
    $item = Get-Item -LiteralPath $FilePath
    if ($item.Name -match '^(.+)-\d{5}-of-(\d{5})\.gguf$') {
        $prefix = $Matches[1]
        $shards = Get-ChildItem -LiteralPath $item.DirectoryName -Filter "$prefix-*-of-*.gguf" -File
        $totalBytes = ($shards | Measure-Object -Property Length -Sum).Sum
        return [math]::Round($totalBytes / 1MB, 1)
    }
    return [math]::Round($item.Length / 1MB, 1)
}

# ------------------------------------------------------------------
# Helper 3: Fast pure-.NET GGUF v2/v3 header reader (<10 ms)
# ------------------------------------------------------------------
function Read-GgufString {
    param([System.IO.BinaryReader]$br)
    $len = $br.ReadUInt64()
    if ($len -eq 0) { return "" }
    if ($len -gt 1048576) { throw "Unreasonable GGUF string length: $len" }
    $bytes = $br.ReadBytes([int]$len)
    return [System.Text.Encoding]::UTF8.GetString($bytes)
}

function Skip-GgufStringArrayFast {
    param([System.IO.BinaryReader]$br, [uint64]$count)
    if (-not ("GgufFastReader" -as [type])) {
        Add-Type -TypeDefinition @"
using System;
using System.IO;
public static class GgufFastReader {
    public static void SkipStringArray(BinaryReader br, ulong count) {
        Stream s = br.BaseStream;
        for (ulong i = 0; i < count; i++) {
            ulong len = br.ReadUInt64();
            if (len > 0) s.Seek((long)len, SeekOrigin.Current);
        }
    }
}
"@
    }
    [GgufFastReader]::SkipStringArray($br, $count)
}

function Skip-GgufValue {
    param([System.IO.BinaryReader]$br, [uint32]$vtype)
    switch ($vtype) {
        0  { [void]$br.ReadByte() }
        1  { [void]$br.ReadSByte() }
        2  { [void]$br.ReadUInt16() }
        3  { [void]$br.ReadInt16() }
        4  { [void]$br.ReadUInt32() }
        5  { [void]$br.ReadInt32() }
        6  { [void]$br.ReadSingle() }
        7  { [void]$br.ReadByte() }
        8  {
            $len = $br.ReadUInt64()
            if ($len -gt 0) { [void]$br.BaseStream.Seek([int64]$len, [System.IO.SeekOrigin]::Current) }
        }
        9  {
            $elemType = $br.ReadUInt32()
            $count    = $br.ReadUInt64()
            $fixedSizes = @{ 0=1; 1=1; 2=2; 3=2; 4=4; 5=4; 6=4; 7=1; 10=8; 11=8; 12=8 }
            if ($fixedSizes.ContainsKey([int]$elemType)) {
                $skipBytes = [int64]$fixedSizes[[int]$elemType] * [int64]$count
                [void]$br.BaseStream.Seek($skipBytes, [System.IO.SeekOrigin]::Current)
            } elseif ($elemType -eq 8 -and $count -gt 64) {
                Skip-GgufStringArrayFast -br $br -count $count
            } else {
                for ([uint64]$j = 0; $j -lt $count; $j++) {
                    Skip-GgufValue -br $br -vtype $elemType
                }
            }
        }
        10 { [void]$br.ReadUInt64() }
        11 { [void]$br.ReadInt64() }
        12 { [void]$br.ReadDouble() }
        default { throw "Unknown GGUF value type: $vtype" }
    }
}

function Read-GgufScalar {
    param([System.IO.BinaryReader]$br, [uint32]$vtype)
    switch ($vtype) {
        0  { return [int64]$br.ReadByte() }
        1  { return [int64]$br.ReadSByte() }
        2  { return [int64]$br.ReadUInt16() }
        3  { return [int64]$br.ReadInt16() }
        4  { return [int64]$br.ReadUInt32() }
        5  { return [int64]$br.ReadInt32() }
        6  { return [double]$br.ReadSingle() }
        7  { return ($br.ReadByte() -ne 0) }
        8  { return (Read-GgufString -br $br) }
        10 { return [int64]$br.ReadUInt64() }
        11 { return [int64]$br.ReadInt64() }
        12 { return [double]$br.ReadDouble() }
        default {
            Skip-GgufValue -br $br -vtype $vtype
            return $null
        }
    }
}

function Read-GgufInfo {
    param([string]$FilePath)
    $info = [ordered]@{
        Parsed           = $false
        Arch             = "unknown"
        Name             = [System.IO.Path]::GetFileNameWithoutExtension($FilePath)
        SizeMiB          = (Get-GgufTotalSizeMiB -FilePath $FilePath)
        BlockCount       = 32
        TargetLayers     = 32
        ContextLength    = 131072
        EmbdLength       = 4096
        HeadCount        = 16
        HeadCountKv      = 4
        KeyLength        = 128
        ValueLength      = 128
        FullAttnInterval = 1
        NextnLayers      = 0
        HasMtp           = $false
        ExpertCount      = 0
        ExpertUsedCount  = 0
        IsMoE            = $false
    }

    $fs = $null
    $br = $null
    try {
        $fs = [System.IO.File]::OpenRead($FilePath)
        $br = New-Object System.IO.BinaryReader($fs)
        $magic = [System.Text.Encoding]::ASCII.GetString($br.ReadBytes(4))
        if ($magic -ne "GGUF") { return [pscustomobject]$info }

        $ver = $br.ReadUInt32()
        if ($ver -lt 2 -or $ver -gt 3) { return [pscustomobject]$info }

        [void]$br.ReadUInt64() # tensor_count
        $kvCount = $br.ReadUInt64()
        $kv = @{}

        for ([uint64]$i = 0; $i -lt $kvCount; $i++) {
            $key = Read-GgufString -br $br
            $vtype = $br.ReadUInt32()
            if ($key.StartsWith("tokenizer.")) {
                if ($kv.ContainsKey("general.architecture") -and $kv.ContainsKey("$($kv['general.architecture']).block_count")) {
                    break
                }
                Skip-GgufValue -br $br -vtype $vtype
            } elseif ($vtype -eq 9) {
                Skip-GgufValue -br $br -vtype $vtype
            } else {
                $kv[$key] = Read-GgufScalar -br $br -vtype $vtype
            }
        }

        $info.Parsed = $true
        if ($kv.ContainsKey("general.architecture")) { $info.Arch = [string]$kv["general.architecture"] }
        if ($kv.ContainsKey("general.name"))         { $info.Name = [string]$kv["general.name"] }

        $a = $info.Arch
        if ($kv.ContainsKey("$a.block_count"))                { $info.BlockCount       = [int]$kv["$a.block_count"] }
        if ($kv.ContainsKey("$a.context_length"))             { $info.ContextLength    = [int]$kv["$a.context_length"] }
        if ($kv.ContainsKey("$a.embedding_length"))           { $info.EmbdLength       = [int]$kv["$a.embedding_length"] }
        if ($kv.ContainsKey("$a.attention.head_count"))       { $info.HeadCount        = [int]$kv["$a.attention.head_count"] }
        if ($kv.ContainsKey("$a.attention.head_count_kv"))    { $info.HeadCountKv      = [int]$kv["$a.attention.head_count_kv"] }
        elseif ($info.HeadCount -gt 0)                        { $info.HeadCountKv      = $info.HeadCount }

        $defaultHeadDim = if ($info.HeadCount -gt 0) { [int]($info.EmbdLength / $info.HeadCount) } else { 128 }
        if ($kv.ContainsKey("$a.attention.key_length"))       { $info.KeyLength        = [int]$kv["$a.attention.key_length"] }
        else                                                  { $info.KeyLength        = $defaultHeadDim }
        if ($kv.ContainsKey("$a.attention.value_length"))     { $info.ValueLength      = [int]$kv["$a.attention.value_length"] }
        else                                                  { $info.ValueLength      = $info.KeyLength }

        if ($kv.ContainsKey("$a.full_attention_interval"))    { $info.FullAttnInterval = [int]$kv["$a.full_attention_interval"] }
        if ($kv.ContainsKey("$a.nextn_predict_layers"))       { $info.NextnLayers      = [int]$kv["$a.nextn_predict_layers"] }
        elseif ($kv.ContainsKey("$a.mtp_layers"))             { $info.NextnLayers      = [int]$kv["$a.mtp_layers"] }
        if ($kv.ContainsKey("$a.expert_count"))               { $info.ExpertCount      = [int]$kv["$a.expert_count"] }
        if ($kv.ContainsKey("$a.expert_used_count"))          { $info.ExpertUsedCount  = [int]$kv["$a.expert_used_count"] }

        $info.HasMtp       = ($info.NextnLayers -gt 0)
        $info.TargetLayers = [math]::Max(1, $info.BlockCount - $info.NextnLayers)
        $info.IsMoE        = ($info.ExpertCount -gt 1)
    } catch {
        $fname = [System.IO.Path]::GetFileName($FilePath)
        $info.HasMtp = ($fname -match '(?i)(^|[-_.])MTP([-_.]|$)')
        $info.IsMoE  = ($fname -match '(?i)(A\d+B|MoE|Mixtral)')
    } finally {
        if ($br) { $br.Dispose() }
        if ($fs) { $fs.Dispose() }
    }
    return [pscustomobject]$info
}

# ------------------------------------------------------------------
# Resolve target model, inspect GGUF metadata, check running server
# ------------------------------------------------------------------
$ModelPath = Resolve-GgufFile -InputPath $Model -SearchDir $ModelsDir -ExcludeMmproj -Label "Model"
$ModelFile = [System.IO.Path]::GetFileName($ModelPath)
$ModelStem = [System.IO.Path]::GetFileNameWithoutExtension($ModelPath)
$Gguf      = Read-GgufInfo -FilePath $ModelPath

$DraftPath    = ""
$DraftSizeMiB = 0.0
if (-not [string]::IsNullOrWhiteSpace($DraftModel)) {
    $DraftPath    = Resolve-GgufFile -InputPath $DraftModel -SearchDir $ModelsDir -ExcludeMmproj -Label "Draft model"
    $DraftSizeMiB = Get-GgufTotalSizeMiB -FilePath $DraftPath
}

$MmprojPath = ""
if (-not [string]::IsNullOrWhiteSpace($Mmproj)) {
    $Vision     = $true
    $MmprojPath = Resolve-GgufFile -InputPath $Mmproj -SearchDir $ModelsDir -Label "Vision projector"
} elseif ($Vision) {
    $modelDir = Split-Path -Parent $ModelPath
    $mmCandidates = @(Get-ChildItem -LiteralPath $modelDir -Filter "mmproj*.gguf" -File -ErrorAction SilentlyContinue)
    if ($mmCandidates.Count -eq 1) {
        $MmprojPath = $mmCandidates[0].FullName
    } elseif ($mmCandidates.Count -gt 1) {
        throw "Multiple mmproj*.gguf files found in $modelDir. Please specify -Mmproj <filename>."
    } else {
        throw "No mmproj*.gguf found in $modelDir. Please specify -Mmproj <path>."
    }
}

$existing = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
if ($existing -and -not $DryRun) {
    Write-Host "[WARNING] Another llama-server.exe is already running (PID: $($existing.Id -join ', ')) and holding VRAM!" -ForegroundColor Red
    Write-Host "          Stop it first (Ctrl+C in its terminal) before launching a new instance." -ForegroundColor Yellow
}

# Custom low-VRAM native quantized FlashAttention path in fattn.cu (saves ~911 MiB @ 256K)
$env:GGML_CUDA_FA_NO_F16_DEQUANT = "1"

# ------------------------------------------------------------------
# Query live free VRAM via nvidia-smi
# ------------------------------------------------------------------
$FreeMiB = 7000
$GpuLine = "nvidia-smi unavailable"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $GpuLine = (nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader).Trim()
    $freeRaw = (nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits).Trim()
    if ($freeRaw -match '^\d+$') { $FreeMiB = [int]$freeRaw }
}
$SafeBudgetMiB = $FreeMiB - $SafetyMarginMiB

# ------------------------------------------------------------------
# Profile presets
# ------------------------------------------------------------------
$Backend         = "cuda"
$ProfileCtx      = 131072
$KvType          = "q4_0"
$ProfileWantsMtp = $true
$MtpType         = "draft-mtp"
$MtpNMax         = 2
$Batch           = 512
$Ubatch          = 128
$RamKv           = $false
$AutoNoRea       = $false
$IsMoeProfile    = $false
$Desc            = ""

switch ($Profile) {
    "agent-64k" {
        $Backend         = "cuda"
        $ProfileCtx      = 65536
        $KvType          = "q4_0"
        $ProfileWantsMtp = $true
        $MtpNMax         = 2
        $AutoNoRea       = $true
        $Desc            = "[CUDA] 64K q4_0 | 100% GPU agentic coding profile"
    }
    "turbo-64k" {
        $Backend         = "cuda"
        $ProfileCtx      = 65536
        $KvType          = "q8_0"
        $ProfileWantsMtp = $true
        $MtpNMax         = 2
        $Desc            = "[CUDA] 64K Near-Lossless q8_0 KV | 100% GPU"
    }
    "fast-128k" {
        $Backend         = "cuda"
        $ProfileCtx      = 131072
        $KvType          = "q4_0"
        $ProfileWantsMtp = $true
        $MtpNMax         = 2
        $Desc            = "[CUDA] 128K q4_0 | Best daily driver (100% GPU on 8 GB)"
    }
    "gpu-200k" {
        $Backend         = "cuda"
        $ProfileCtx      = 204800
        $KvType          = "q4_0"
        $ProfileWantsMtp = $false
        $Desc            = "[CUDA] 200K q4_0 | MTP off | Max 100%-GPU q4_0 context"
    }
    "256k-deep" {
        $Backend         = "cuda"
        $ProfileCtx      = 262144
        $KvType          = "q4_0"
        $ProfileWantsMtp = $false
        $Desc            = "[CUDA] TRUE 256K q4_0 | MTP off | Fastest long-context prefill"
    }
    "ultra-512k" {
        $Backend         = "cuda"
        $ProfileCtx      = 524288
        $KvType          = "q4_0"
        $ProfileWantsMtp = $true
        $MtpNMax         = 2
        $RamKv           = $true
        $Desc            = "[CUDA] EXTREME 512K q4_0 RAM-KV (-nkvo) | All weights on GPU"
    }
    "128k-turbo3" {
        $Backend         = "turboquant"
        $ProfileCtx      = 131072
        $KvType          = "turbo3"
        $ProfileWantsMtp = $true
        $MtpNMax         = 2
        $Desc            = "[TurboQuant] 128K turbo3 | Ultra-low VRAM 128K (100% GPU)"
    }
    { $_ -in @("256k-turbo3", "256k-mtp") } {
        $Backend         = "turboquant"
        $ProfileCtx      = 262144
        $KvType          = "turbo3"
        $ProfileWantsMtp = $true
        $MtpNMax         = 2
        $Desc            = "[TurboQuant] TRUE 256K turbo3 | Best 256K speed/recall balance (100% NIAH)"
    }
    "256k-turbo3-gpu" {
        $Backend         = "turboquant"
        $ProfileCtx      = 262144
        $KvType          = "turbo3"
        $ProfileWantsMtp = $false
        $Desc            = "[TurboQuant] TRUE 256K turbo3 | 100% GPU (0 FFN offload), MTP off"
    }
    "256k-turbo2" {
        $Backend         = "turboquant"
        $ProfileCtx      = 262144
        $KvType          = "turbo2"
        $ProfileWantsMtp = $true
        $MtpNMax         = 2
        $Desc            = "[TurboQuant] TRUE 256K turbo2 | Max 256K decode speed"
    }
    "384k-turbo2" {
        $Backend         = "turboquant"
        $ProfileCtx      = 393216
        $KvType          = "turbo2"
        $ProfileWantsMtp = $false
        $Desc            = "[TurboQuant] EXTREME 384K (393,216) turbo2 | 100% GPU"
    }
    "moe-128k" {
        $Backend         = "cuda"
        $ProfileCtx      = 131072
        $KvType          = "q8_0"
        $ProfileWantsMtp = $false
        $IsMoeProfile    = $true
        $Desc            = "[CUDA MoE] 128K q8_0 KV | --cpu-moe + dynamic GPU expert cache"
    }
    "moe-256k" {
        $Backend         = "cuda"
        $ProfileCtx      = 262144
        $KvType          = "q4_0"
        $ProfileWantsMtp = $false
        $IsMoeProfile    = $true
        $Desc            = "[CUDA MoE] TRUE 256K q4_0 KV | --cpu-moe + dynamic GPU expert cache"
    }
}

$EffectiveCtx = if ($CtxSize -gt 0) { $CtxSize } else { $ProfileCtx }

# Auto-MoE Guard: if user loads a large Sparse MoE (> VRAM budget) with a dense profile, engage --cpu-moe safely
$AutoEngagedMoe = $false
if ($Gguf.IsMoE -and (-not $IsMoeProfile) -and ($Gguf.SizeMiB -gt $SafeBudgetMiB)) {
    $IsMoeProfile    = $true
    $AutoEngagedMoe  = $true
    $ProfileWantsMtp = $false
    if ($Backend -ne "cuda") {
        $Backend = "cuda"
        if ($KvType -like "turbo*") { $KvType = "q4_0" }
    }
    $Desc += " | [Auto-MoE: --cpu-moe engaged]"
}

$Server = Find-ServerBinary -PreferredBackend $Backend

# ------------------------------------------------------------------
# Build Speculative Decoding Stack (ngram-mod + optional DFlash/EAGLE-3/MTP)
# ------------------------------------------------------------------
$SpecTypes         = @()
$UseExternalDraft  = -not [string]::IsNullOrWhiteSpace($DraftPath)
$UseMtp            = $false
$ResolvedDraftType = ""
$NeuralNMax        = 0
$SpecNotice        = ""

if (-not $NoNgram) {
    $SpecTypes += "ngram-mod"
}

if ($UseExternalDraft) {
    if ($DraftType -eq "auto") {
        $dfName = [System.IO.Path]::GetFileName($DraftPath)
        if ($dfName -match '(?i)dflash')     { $ResolvedDraftType = "draft-dflash" }
        elseif ($dfName -match '(?i)eagle')  { $ResolvedDraftType = "draft-eagle3" }
        elseif ($dfName -match '(?i)dspark') { $ResolvedDraftType = "draft-dspark" }
        else                                 { $ResolvedDraftType = "draft-simple" }
    } else {
        $ResolvedDraftType = "draft-$DraftType"
    }
    $SpecTypes += $ResolvedDraftType
    if ($DraftNMax -gt 0) {
        $NeuralNMax = $DraftNMax
    } elseif ($ResolvedDraftType -eq "draft-dflash") {
        $NeuralNMax = 7
    } else {
        $NeuralNMax = 5
    }
} elseif ($ProfileWantsMtp) {
    if ($Gguf.HasMtp) {
        $UseMtp = $true
        if ($AdaptiveMtp -and $Backend -eq "turboquant") {
            $MtpType    = "draft-mtp-adaptive"
            $NeuralNMax = if ($DraftNMax -gt 0) { $DraftNMax } else { 4 }
        } else {
            $MtpType    = "draft-mtp"
            $NeuralNMax = if ($DraftNMax -gt 0) { $DraftNMax } else { $MtpNMax }
        }
        $SpecTypes += $MtpType
    } else {
        $SpecNotice = "Model GGUF has no MTP head -> skipped draft-mtp (saves MTP draft KV VRAM!)"
    }
}

$SpecTypeStr = if ($SpecTypes.Count -gt 0) { $SpecTypes -join "," } else { "none" }

# ------------------------------------------------------------------
# Dynamic KV & VRAM Projection (GGUF-physics calibrated to live RTX 4060 counters)
# ------------------------------------------------------------------
$KvBytesPerElem = switch ($KvType) {
    "f16"    { 2.0 }
    "q8_0"   { 1.0625 }
    "q4_0"   { 0.5625 }
    "turbo3" { 0.39 }
    "turbo2" { 0.27 }
    default  { 0.5625 }
}
$AttnLayers = if ($Gguf.FullAttnInterval -gt 1) {
    [math]::Max(1, [math]::Floor($Gguf.TargetLayers / $Gguf.FullAttnInterval))
} else {
    $Gguf.TargetLayers
}
$KvMiB = if ($RamKv) {
    0.0
} else {
    ([double]$EffectiveCtx * $AttnLayers * $Gguf.HeadCountKv * ($Gguf.KeyLength + $Gguf.ValueLength) * $KvBytesPerElem) / 1048576.0
}
$SingleLayerKvMiB = if ($RamKv) {
    0.0
} else {
    ([double]$EffectiveCtx * 1 * $Gguf.HeadCountKv * ($Gguf.KeyLength + $Gguf.ValueLength) * $KvBytesPerElem) / 1048576.0
}

$OffloadFfnCount   = 0
$FfnBlockMiB       = 93.4
$EffectiveMoeCache = 0
$ProjectedMiB      = 0
$LogicalCores      = [Environment]::ProcessorCount

if ($IsMoeProfile) {
    $NonExpertEstMiB = [math]::Min(2800.0, [math]::Max(1400.0, $Gguf.SizeMiB * 0.14))
    $BaseMoeVramMiB  = [math]::Round($NonExpertEstMiB + $KvMiB + $DraftSizeMiB + 550.0)
    if ($MoeCacheMiB -ge 0) {
        $EffectiveMoeCache = $MoeCacheMiB
    } else {
        $HeadroomForCache = $SafeBudgetMiB - $BaseMoeVramMiB
        if ($HeadroomForCache -ge 512) {
            $EffectiveMoeCache = [math]::Min(2560, [int]([math]::Floor($HeadroomForCache / 128.0) * 128))
        } else {
            $EffectiveMoeCache = 0
        }
    }
    $ProjectedMiB      = $BaseMoeVramMiB + $EffectiveMoeCache
    $FinalProjectedMiB = $ProjectedMiB
    $AutoThreads       = [math]::Min(6, [math]::Max(4, [math]::Floor($LogicalCores / 2)))
} else {
    if ($Gguf.HasMtp) {
        $ModelAndRuntimeMiB = if ($UseMtp) { $Gguf.SizeMiB * 0.968 } else { $Gguf.SizeMiB * 0.90 }
    } else {
        $ModelAndRuntimeMiB = ($Gguf.SizeMiB * 0.98) + 220.0
    }
    $MtpKvExtraMiB = if ($UseMtp) { $SingleLayerKvMiB } else { 0.0 }
    $DraftExtraMiB = if ($UseExternalDraft) { ($DraftSizeMiB * 1.05) + ($SingleLayerKvMiB * 2.0) + 180.0 } else { 0.0 }
    $ProjectedMiB  = [math]::Round($ModelAndRuntimeMiB + $KvMiB + $MtpKvExtraMiB + $DraftExtraMiB)
    $FfnBlockMiB   = [math]::Round([math]::Max(40.0, ($Gguf.SizeMiB * 0.53) / $Gguf.TargetLayers), 1)

    if (-not $ForceAllGpu -and $ProjectedMiB -gt $SafeBudgetMiB) {
        $DeficitMiB      = $ProjectedMiB - $SafeBudgetMiB
        $OffloadFfnCount = [math]::Min($Gguf.TargetLayers, [int][math]::Ceiling($DeficitMiB / $FfnBlockMiB))
    }
    $FinalProjectedMiB = [math]::Round($ProjectedMiB - ($OffloadFfnCount * $FfnBlockMiB))
    $AutoThreads       = if ($OffloadFfnCount -gt 0) {
        [math]::Min(10, [math]::Max(4, [math]::Floor($LogicalCores / 2)))
    } else {
        [math]::Min(8, [math]::Max(4, [math]::Floor($LogicalCores / 2)))
    }
}

$EffectiveThreads = if ($CpuThreads -gt 0) { $CpuThreads } else { $AutoThreads }
$EffectiveRepeatPenalty = if ($RepeatPenalty -ge 0.0) { $RepeatPenalty } else { 1.0 }
$EffectiveAlias = if (-not [string]::IsNullOrWhiteSpace($Alias)) { $Alias } else { "$ModelStem-$Profile" }

# ------------------------------------------------------------------
# Assemble llama-server CLI arguments
# ------------------------------------------------------------------
$ArgsList = @(
    "-m", $ModelPath,
    "--alias", $EffectiveAlias,
    "--host", $HostAddr,
    "--port", "$Port",
    "-ngl", "99",
    "-fit", "off",
    "-fa", "on",
    "-np", "1",
    "-t", "$EffectiveThreads",
    "--prio", "2",
    "--jinja",
    "--metrics",
    "-c", "$EffectiveCtx",
    "-ctk", $KvType,
    "-ctv", $KvType,
    "-b", "$Batch",
    "-ub", "$Ubatch",
    "--temp", ("{0:0.##}" -f $Temp),
    "--top-p", "0.95",
    "--top-k", "20",
    "--min-p", "0.0",
    "--repeat-penalty", ("{0:0.##}" -f $EffectiveRepeatPenalty),
    "--repeat-last-n", "128"
)

if ($RamKv) {
    $ArgsList += @("-nkvo")
}

if ($SpecTypeStr -ne "none") {
    $ArgsList += @("--spec-type", $SpecTypeStr)
    if (-not $NoNgram) {
        $ngramMin = [math]::Min(16, $NgramMax)
        $ArgsList += @(
            "--spec-ngram-mod-n-match", "16",
            "--spec-ngram-mod-n-min", "$ngramMin",
            "--spec-ngram-mod-n-max", "$NgramMax"
        )
    }
    if ($UseExternalDraft) {
        $ArgsList += @(
            "-md", $DraftPath,
            "-ngld", "99",
            "--spec-draft-n-max", "$NeuralNMax",
            "-ctkd", $KvType,
            "-ctvd", $KvType
        )
        if ($Backend -eq "cuda") {
            $ArgsList += @("--spec-draft-n-ubatch", "64")
        }
    } elseif ($UseMtp) {
        $ArgsList += @(
            "--spec-draft-n-max", "$NeuralNMax",
            "-ctkd", $KvType,
            "-ctvd", $KvType
        )
        if ($Backend -eq "cuda") {
            $ArgsList += @("--spec-draft-n-ubatch", "64")
        }
    }
}

if ($IsMoeProfile) {
    $ArgsList += @("--cpu-moe", "--load-mode", "none")
    if ($EffectiveMoeCache -gt 0) {
        $ArgsList += @("--moe-cache-mib", "$EffectiveMoeCache", "--moe-cache-cpu-share", "0.5")
    }
} elseif ($OffloadFfnCount -gt 0) {
    $idxPattern = (0..($OffloadFfnCount - 1)) -join "|"
    $ArgsList += @("--load-mode", "none", "-ot", "blk\.($idxPattern)\.ffn_.*=CPU")
}

if ($NoReasoningPreserve -or $AutoNoRea) {
    $ArgsList += @("--no-reasoning-preserve")
    $Desc += " | --no-reasoning-preserve"
}

if ($Vision) {
    $ArgsList += @("--mmproj", $MmprojPath, "--no-mmproj-offload", "--image-min-tokens", "1024")
    $Desc += " | Vision (CPU, 0 MiB VRAM)"
} else {
    $ArgsList += @("--no-mmproj")
}

if ($ExtraArgs.Count -gt 0) {
    $ArgsList += $ExtraArgs
}

# ------------------------------------------------------------------
# Status Banner
# ------------------------------------------------------------------
$ArchBadge = "$($Gguf.Arch) | $($Gguf.TargetLayers)L"
if ($Gguf.IsMoE)  { $ArchBadge += " | MoE ($($Gguf.ExpertUsedCount)/$($Gguf.ExpertCount) exp)" }
if ($Gguf.HasMtp) { $ArchBadge += " | MTP" }
$ArchBadge += " | $([math]::Round($Gguf.SizeMiB / 1024.0, 2)) GiB"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " PAWN Local Engine | Profile: $Profile ($Backend)" -ForegroundColor Green
Write-Host " Model            : $ModelFile ($ArchBadge)" -ForegroundColor White
Write-Host " Profile Info     : $Desc" -ForegroundColor Yellow
Write-Host " Speculative      : $SpecTypeStr$(if (-not $NoNgram) { " (ngram match=16 min=$([math]::Min(16,$NgramMax)) max=$NgramMax)" })$(if ($UseMtp -or $UseExternalDraft) { " + neural n=$NeuralNMax" })" -ForegroundColor Cyan
if ($UseExternalDraft) {
    Write-Host " Draft Model      : $([System.IO.Path]::GetFileName($DraftPath)) ($([math]::Round($DraftSizeMiB, 0)) MiB, $ResolvedDraftType)" -ForegroundColor Cyan
}
if (-not [string]::IsNullOrWhiteSpace($SpecNotice)) {
    Write-Host " Auto-Spec        : $SpecNotice" -ForegroundColor DarkYellow
}
Write-Host " API Endpoint     : http://$($HostAddr):$($Port)/v1  (model: $EffectiveAlias)" -ForegroundColor Cyan
Write-Host " Live GPU         : $GpuLine" -ForegroundColor Gray
Write-Host " Projected VRAM   : ~$FinalProjectedMiB MiB / $FreeMiB MiB free (WDDM margin: $($FreeMiB - $FinalProjectedMiB) MiB)" -ForegroundColor Gray
if ($IsMoeProfile) {
    $moeNote = if ($AutoEngagedMoe) { " [auto-engaged for large MoE]" } else { "" }
    Write-Host " MoE Hybrid Guard : --cpu-moe + --moe-cache-mib $EffectiveMoeCache (cpu-share 0.5, -t $EffectiveThreads, --load-mode none)$moeNote" -ForegroundColor Magenta
} elseif ($OffloadFfnCount -gt 0) {
    Write-Host " Auto-WDDM-Guard  : Offloading $OffloadFfnCount/$($Gguf.TargetLayers) FFN block(s) w/ SIMD repack (--load-mode none, ~$([math]::Round($OffloadFfnCount * $FfnBlockMiB)) MiB freed)" -ForegroundColor Magenta
} else {
    Write-Host " Auto-WDDM-Guard  : 100% GPU (0 FFN blocks offloaded, full VRAM headroom!)" -ForegroundColor Green
}
Write-Host "==================================================================" -ForegroundColor Cyan

if ($DryRun) {
    Write-Host "DryRun command:" -ForegroundColor Magenta
    Write-Host "`"$Server`" $($ArgsList -join ' ')"
    exit 0
}

& $Server @ArgsList
