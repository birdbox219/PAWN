<#
.SYNOPSIS
    Reproducible 1-command builder for PAWN Engine (Mainline CUDA + TurboQuant CUDA + low-VRAM fattn.cu patch).
.DESCRIPTION
    Clones the verified upstream commits of ggml-org/llama.cpp and/or AtomicBot-ai/atomic-llama-cpp-turboquant,
    applies the opt-in GGML_CUDA_FA_NO_F16_DEQUANT=1 patch (saves ~911 MiB VRAM at 256K), and compiles
    both backends with Ninja + MSVC + CUDA Toolkit.

    Prerequisites on Windows:
      - Visual Studio 2022 (Desktop Development with C++)
      - NVIDIA CUDA Toolkit 12.x or 13.x (nvcc in PATH)
      - CMake, Ninja, and Git in PATH

.PARAMETER Target
    Which backend(s) to build: both (default), cuda, or turboquant.
.PARAMETER CudaArch
    CUDA SM architecture list. Examples:
      - "native"       (default: auto-detect your exact GPU for fastest compile & peak speed)
      - "89-real"      (RTX 4060 / 4070 / 4080 / 4090 Ada Lovelace)
      - "86-real"      (RTX 3050 / 3060 / 3060 Ti / 3070 / 3080 Ampere)
      - "75-real"      (RTX 2060 / 2070 / 2080 / GTX 1660 Turing)
      - "120-real"     (RTX 5060 / 5070 / 5080 / 5090 Blackwell)
      - "75;86;89;120" (Universal multi-GPU portable release build)
.PARAMETER PortableCpu
    Disable -DGGML_NATIVE=ON and build portable AVX2 CPU kernels (recommended for sharing zips across PCs).
.PARAMETER Jobs
    Parallel compiler jobs (default: half of logical cores to avoid OOM during nvcc).
.EXAMPLE
    .\scripts\build.ps1
.EXAMPLE
    .\scripts\build.ps1 -Target both -CudaArch "75;86;89;120" -PortableCpu
#>
[CmdletBinding()]
param(
    [ValidateSet("both", "cuda", "turboquant")]
    [string]$Target = "both",

    [string]$CudaArch = "native",

    [switch]$PortableCpu,

    [int]$Jobs = 0
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$LlamaCommit = "b19f1d9e63797cc5de2755f7f4504e7612712da4"
$TqCommit    = "fa190d7b5080195b05fdf85c15868086afec7f4f"

if ($Jobs -le 0) {
    $Jobs = [math]::Max(4, [math]::Floor([Environment]::ProcessorCount / 2))
}

# Import Visual Studio 2022 x64 MSVC environment if cl.exe is not already in PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "Visual Studio 2022 C++ Build Tools not found. Install 'Desktop development with C++'."
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) { throw "MSVC x64 toolset not found in Visual Studio installation." }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    Write-Host "[Env] Loading MSVC x64 environment from $vcvars..." -ForegroundColor Cyan
    $envLines = cmd /c "`"$vcvars`" >nul && set"
    foreach ($line in $envLines) {
        if ($line -match '^([^=]+)=(.*)$') {
            [System.Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process")
        }
    }
}

foreach ($tool in @("git", "cmake", "ninja", "nvcc")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' not found in PATH."
    }
}

$CpuFlags = if ($PortableCpu) {
    @("-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON", "-DGGML_LLAMAFILE=ON", "-DGGML_CPU_REPACK=ON")
} else {
    @("-DGGML_NATIVE=ON", "-DGGML_LLAMAFILE=ON", "-DGGML_CPU_REPACK=ON")
}

function Build-Backend {
    param(
        [string]$Name,
        [string]$RepoUrl,
        [string]$Branch,
        [string]$Commit,
        [string]$SrcDir,
        [string]$BuildDir,
        [string]$PatchFile,
        [string[]]$ExtraCmakeFlags
    )
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host " Building $Name (CUDA_ARCH=$CudaArch | Jobs=$Jobs)" -ForegroundColor Green
    Write-Host "==================================================================" -ForegroundColor Cyan

    if (-not (Test-Path $SrcDir)) {
        Write-Host "[1/4] Cloning $RepoUrl..." -ForegroundColor Yellow
        $cloneArgs = @("clone", "--depth", "1")
        if ($Branch) { $cloneArgs += @("-b", $Branch) }
        $cloneArgs += @($RepoUrl, $SrcDir)
        & git @cloneArgs
        if ($LASTEXITCODE -ne 0) { throw "git clone failed for $Name" }

        # Try pinning exact verified commit if available on remote
        & git -C $SrcDir fetch --depth 1 origin $Commit 2>$null
        if ($LASTEXITCODE -eq 0) {
            & git -C $SrcDir checkout $Commit
        }
    } else {
        Write-Host "[1/4] Source directory already exists: $SrcDir" -ForegroundColor Gray
    }

    Write-Host "[2/4] Applying low-VRAM patch: $(Split-Path -Leaf $PatchFile)..." -ForegroundColor Yellow
    $alreadyApplied = Select-String -Path (Join-Path $SrcDir "ggml\src\ggml-cuda\fattn.cu") -Pattern "GGML_CUDA_FA_NO_F16_DEQUANT" -Quiet
    if (-not $alreadyApplied) {
        & git -C $SrcDir apply --whitespace=nowarn $PatchFile
        if ($LASTEXITCODE -ne 0) { throw "Failed to apply patch $PatchFile (upstream fattn.cu may have changed; check patches\)." }
    } else {
        Write-Host "      Patch already applied." -ForegroundColor Green
    }

    Write-Host "[3/4] Configuring CMake (Ninja + CUDA)..." -ForegroundColor Yellow
    $cmakeArgs = @(
        "-S", $SrcDir,
        "-B", $BuildDir,
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch",
        "-DGGML_CUDA_FA=ON",
        "-DGGML_CUDA_GRAPHS=ON",
        "-DLLAMA_BUILD_TESTS=OFF"
    ) + $CpuFlags + $ExtraCmakeFlags

    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed for $Name" }

    Write-Host "[4/4] Compiling llama-server + tools ($Jobs parallel jobs)..." -ForegroundColor Yellow
    & cmake --build $BuildDir --target llama-server llama-bench llama-cli llama-fit-params llama-perplexity -j $Jobs
    if ($LASTEXITCODE -ne 0) { throw "Build failed for $Name" }

    Write-Host "[OK] Built $Name -> $(Join-Path $BuildDir 'bin\llama-server.exe')" -ForegroundColor Green
}

if ($Target -in @("both", "cuda")) {
    Build-Backend `
        -Name "Mainline CUDA (build-cuda)" `
        -RepoUrl "https://github.com/ggml-org/llama.cpp.git" `
        -Branch "" `
        -Commit $LlamaCommit `
        -SrcDir (Join-Path $RootDir "llama.cpp") `
        -BuildDir (Join-Path $RootDir "build-cuda") `
        -PatchFile (Join-Path $RootDir "patches\llama-cpp-fa-no-f16-dequant.patch") `
        -ExtraCmakeFlags @(
            "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q5_0-q4_0;q8_0-q4_0;f8_e4m3-q4_0;q8_0-q8_0;f8_e4m3-f8_e4m3;f16-f16"
        )
}

if ($Target -in @("both", "turboquant")) {
    Build-Backend `
        -Name "TurboQuant CUDA (build-turboquant)" `
        -RepoUrl "https://github.com/AtomicBot-ai/atomic-llama-cpp-turboquant.git" `
        -Branch "dev" `
        -Commit $TqCommit `
        -SrcDir (Join-Path $RootDir "turboquant-src") `
        -BuildDir (Join-Path $RootDir "build-turboquant") `
        -PatchFile (Join-Path $RootDir "patches\turboquant-fa-no-f16-dequant.patch") `
        -ExtraCmakeFlags @()
}

Write-Host "`nAll requested builds completed! Launch any model with: .\start-llm.ps1 -Profile fast-128k" -ForegroundColor Green
