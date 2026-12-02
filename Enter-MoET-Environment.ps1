# Load this script in a process dedicated to the isolated MoET runtime.
$MoetRoot = $PSScriptRoot
$MoetPython = Join-Path $MoetRoot 'python-nuget\tools\python.exe'
$MoetModel = $env:MOET_ENGINE_MODEL
$MoetSource = Join-Path $MoetRoot 'sources\vLLM-Moet-f5c8453c6bc46c538ac6b6b1d0616d64c9a4af6a'
$env:CUDA_PATH = Join-Path $MoetRoot 'cuda-13.2.1'
$env:CUDA_HOME = $env:CUDA_PATH
$env:Path = (Join-Path $env:CUDA_PATH 'bin') + ';' + (Join-Path $MoetRoot 'python-nuget\tools\Scripts') + ';' + $env:Path
$env:TEMP = Join-Path $MoetRoot 'cache'
New-Item -Path $env:TEMP -ItemType Directory -Force | Out-Null
$env:TMP = $env:TEMP
$env:VLLM_CACHE_ROOT = Join-Path $MoetRoot 'cache\vllm'
$env:FLASHINFER_CACHE_DIR = Join-Path $MoetRoot 'cache\flashinfer'
$env:FLASHINFER_WORKSPACE_BASE = $env:FLASHINFER_CACHE_DIR
$env:TRITON_CACHE_DIR = Join-Path $MoetRoot 'cache\triton'
$env:TORCH_EXTENSIONS_DIR = Join-Path $MoetRoot 'cache\torch-extensions'
$env:CUDA_CACHE_PATH = Join-Path $MoetRoot 'cache\cuda'
$env:HF_HOME = Join-Path $MoetRoot 'cache\hf'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:VLLM_MOE_W2_CUBIT_DIR = Join-Path $MoetSource 'kernels\cubins-sm120-s1'
$env:VLLM_MOE_W2_KS = '4096,2048'
