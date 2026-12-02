param(
    [int]$Context = 24576,
    [ValidateRange(1024, 65535)][int]$Port = 8154,
    [ValidateRange(0.80, 0.95)][double]$GpuFraction = 0.92,
    [ValidateRange(256, 2048)][int]$BatchTokens = 512,
    [ValidateRange(0, 6144)][int]$KvCacheMiB = 0,
    [ValidateSet('fp8', 'fp8_ds_mla')][string]$KvCacheDtype = 'fp8',
    [ValidatePattern('^[0-9]{8}-[0-9]{6}[-0-9a-z]*$')][string]$LogTag,
    [ValidateRange(0, 2)][int]$Mtp = 2,
    [switch]$DisableFlashInferAutotune,
    [switch]$ImportOnly
)
$ErrorActionPreference = 'Stop'
if (($Context -ne -1) -and ($Context -lt 4096 -or $Context -gt 1048576)) {
    throw 'Provide -1 for automatic sizing, or a context size between 4096 and 1048576.'
}
. (Join-Path $PSScriptRoot 'Enter-MoET-Environment.ps1')
$env:CUDA_LIB_PATH = Join-Path $env:CUDA_PATH 'lib\x64'
$torchLib = Join-Path $MoetRoot 'python-nuget\tools\Lib\site-packages\torch\lib'
$env:Path = "$torchLib;$env:Path"

$vsDev = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat'
if (!(Test-Path -LiteralPath $vsDev)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $vsRoot = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vsRoot) { $vsDev = Join-Path $vsRoot 'Common7\Tools\VsDevCmd.bat' }
    }
}
if (Test-Path -LiteralPath $vsDev) {
    $setOutput = cmd.exe /d /c "call `"$vsDev`" -no_logo -arch=amd64 >nul && set"
    if ($LASTEXITCODE -ne 0) { throw 'Unable to initialize the existing MSVC toolchain' }
    foreach ($line in $setOutput) {
        if ($line -match '^(PATH|INCLUDE|LIB|LIBPATH|VCToolsInstallDir|WindowsSdkDir|WindowsSDKVersion)=(.*)$') {
            [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
        }
    }
    $env:DISTUTILS_USE_SDK = '1'
}

$env:VLLM_MOE_W2 = '1'
$env:VLLM_MOET_MXFP4_STREAM = '1'
$env:VLLM_USE_FLASHINFER_SAMPLER = '0'
$env:VLLM_MOET_CONTEXT_CAP = '262144'
$env:VLLM_MOET_KV_RESERVE_MIB = '2048'
$env:VLLM_MOE_W2_DELTA_GB = '1'
$env:VLLM_MOE_W2_STORE_TAGS = 'delta,fp4'
$env:VLLM_MOE_W2_STORE_DIR = $env:MOET_ENGINE_PACK
$env:VLLM_MOE_W2_PLANES_CACHE = $env:MOET_ENGINE_PLANES
$env:VLLM_MOE_W2_CKPT_ID = $env:MOET_ENGINE_CACHE_ID
$env:MOET_VERIFIED_READ_ONLY = if ($env:MOET_ENGINE_CACHE_BUILD -eq '1') { '0' } else { '1' }
$env:VLLM_WORKER_MULTIPROC_METHOD = 'spawn'
$env:VLLM_HOST_IP = '127.0.0.1'
$env:VLLM_NO_USAGE_STATS = '1'
$env:VLLM_CONFIG_ROOT = Join-Path $MoetRoot 'cache\vllm-config'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = @(
    (Join-Path $MoetRoot 'xgrammar-021')
    (Join-Path $MoetRoot 'tilelang-deps')
    (Join-Path $MoetRoot 'quack-deps')
    (Join-Path $MoetRoot 'cute-deps')
    (Join-Path $MoetRoot 'cute-deps\nvidia_cutlass_dsl\dsl_packages')
) -join ';'
if ($LogTag) {
    $logPrefix = Join-Path $MoetRoot "logs\$LogTag"
    $env:MOET_PYTHON_STDOUT = "$logPrefix.stdout.log"
    $env:MOET_PYTHON_STDERR = "$logPrefix.stderr.log"
    $env:PYTHONPATH = (Join-Path $MoetRoot 'tools\winlog') + ';' + $env:PYTHONPATH
}
$env:TILELANG_CACHE_DIR = Join-Path $MoetRoot 'cache\tilelang'
$env:CUTE_DSL_CACHE_DIR = Join-Path $MoetRoot 'cache\cute-dsl'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $MoetRoot 'cache\torchinductor'
$env:DG_JIT_USE_NVRTC = '1'
$env:DG_JIT_CACHE_DIR = Join-Path $MoetRoot 'cache\deepgemm-nvrtc-win13'
$env:FLASHINFER_CUDA_ARCH_LIST = '12.0f'
$env:FLASHINFER_JIT_VERBOSE = '1'
$env:MAX_JOBS = '2'

if ($ImportOnly) {
    & $MoetPython -B -c 'import torch, deep_gemm, flashinfer, tilelang, xgrammar, cutlass; import vllm.entrypoints.openai.api_server; from quack.compile_utils import make_fake_tensor; print("vLLM/MoET, DeepGEMM, FlashInfer, TileLang, xgrammar and CuTe DSL imports passed")'
    exit $LASTEXITCODE
}

$gpuRow = & nvidia-smi.exe --query-gpu=memory.total,memory.free --format=csv,noheader,nounits
if ($LASTEXITCODE -ne 0) { throw 'Unable to determine dedicated GPU memory' }
$gpuTotal, $gpuFree = ($gpuRow | Select-Object -First 1) -split ',' | ForEach-Object { [int]$_.Trim() }
if ($gpuFree -lt ($gpuTotal * $GpuFraction + 256)) {
    throw "Only $gpuFree MiB dedicated VRAM is free. Fraction $GpuFraction requires $([int]($gpuTotal * $GpuFraction + 256)) MiB."
}
$free = (Get-Item -LiteralPath $MoetRoot).PSDrive.Free
if ($free -lt 35GB) { throw 'Less than 35 GiB free on the SSD' }
$cacheArgs = @()
if ($KvCacheMiB -gt 0) {
    $cacheArgs = @('--kv-cache-memory-bytes', ($KvCacheMiB * 1MB).ToString())
}
$tuneArgs = @()
if ($DisableFlashInferAutotune) {
    $tuneArgs = @('--no-enable-flashinfer-autotune')
}
Push-Location $MoetRoot
try {
    & $MoetPython -B -m engine_entry `
        --model $MoetModel --served-model-name $env:MOET_ENGINE_ID `
        --tokenizer-mode deepseek_v4 --load-format safetensors `
        --kv-cache-dtype $KvCacheDtype --block-size 256 --max-model-len $Context `
        --gpu-memory-utilization ($GpuFraction.ToString([Globalization.CultureInfo]::InvariantCulture)) `
        --max-num-batched-tokens $BatchTokens --max-num-seqs 1 --no-enable-prefix-caching `
        --no-scheduler-reserve-full-isl --moet-mtp $Mtp `
        --reasoning-parser deepseek_v4 --host 127.0.0.1 --port $Port @cacheArgs @tuneArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
