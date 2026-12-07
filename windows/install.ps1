# 声音克隆傻瓜包 · Windows 安装（只需要做一次）
# 需要：Windows 10/11 + NVIDIA 显卡（显存 8 GB 以上）+ 较新的显卡驱动。
# 做四件事：装 uv（Python 管理工具）→ 建独立的 Python 环境 → 按显卡装 CUDA 版 PyTorch 和其余依赖 → 下载模型（约 6 GB）。
# 全部装在这个文件夹的 .venv 里，不动你电脑上别的 Python。
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
$Kit = Split-Path -Parent $PSScriptRoot
Set-Location $Kit
$Py = Join-Path $Kit ".venv\Scripts\python.exe"
function Pause-Here { if (-not $env:KIT_NOPAUSE) { Read-Host "按回车关闭" | Out-Null } }
function Fail($msg) { Write-Host ""; Write-Host $msg -ForegroundColor Red; Pause-Here; exit 1 }
$t0 = Get-Date

Write-Host ""; Write-Host "=== 声音克隆傻瓜包 · 安装（Windows）===" ; Write-Host ""
$smi = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>$null) | Select-Object -First 1
if (-not $smi) { Fail "没有找到 NVIDIA 显卡（或者显卡驱动没装）。这个工具在 Windows 上需要 NVIDIA 显卡，显存 8 GB 以上。" }
$gpu, $vram, $drv = ($smi -split ",") | ForEach-Object { $_.Trim() }
Write-Host "显卡：$gpu，显存 $([math]::Round([double]$vram / 1024)) GB，驱动 $drv"
if ([double]$vram -lt 7500) { Fail "显存不到 8 GB，1.7B 的克隆模型放不下。" }

$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host "[1/4] 安装 uv …"
  try { Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression } catch {}
  $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
  if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Fail "uv 安装失败：检查网络后重新双击。" }
} else { Write-Host "[1/4] uv 已经装好了" }

Write-Host "[2/4] 建 Python 3.12 环境 …"
if (-not (Test-Path $Py)) {
  uv venv --python 3.12 .venv
  if ($LASTEXITCODE -ne 0) {
    $env:UV_PYTHON_INSTALL_MIRROR = "https://registry.npmmirror.com/-/binary/python-build-standalone"
    uv venv --python 3.12 .venv
    if ($LASTEXITCODE -ne 0) { Fail "Python 环境建不起来：检查网络后重新双击。" }
  }
}

# RTX 50 系列（Blackwell）要 CUDA 12.8 版的 PyTorch；其他显卡用 12.6 版，对老一点的驱动更友好
$cu = if ($gpu -match "RTX 50|RTX PRO|B100|B200") { "cu128" } else { "cu126" }
Write-Host "[3/4] 装 PyTorch（$cu，约 3 GB）和其余依赖 …"
uv pip install --python $Py torch torchaudio --index-url "https://download.pytorch.org/whl/$cu"
if ($LASTEXITCODE -ne 0) {
  Write-Host "PyTorch 官方源连不上，换阿里云镜像 …"
  uv pip install --python $Py torch torchaudio --find-links "https://mirrors.aliyun.com/pytorch-wheels/$cu/"
  if ($LASTEXITCODE -ne 0) { Fail "PyTorch 装不上：检查网络后重新双击。" }
}
uv pip install --python $Py -r "程序\requirements_windows.txt"
if ($LASTEXITCODE -ne 0) {
  uv pip install --python $Py -r "程序\requirements_windows.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
  if ($LASTEXITCODE -ne 0) { Fail "依赖装不上：检查网络后重新双击。" }
}
& $Py -c "import torch,sys; ok=torch.cuda.is_available(); print('PyTorch', torch.__version__, '· CUDA', torch.version.cuda, '· 显卡可用' if ok else '· 显卡不可用'); sys.exit(0 if ok else 1)"
if ($LASTEXITCODE -ne 0) { Fail "PyTorch 用不了显卡：先把 NVIDIA 驱动更新到最新，再重新双击。" }

Write-Host "[4/4] 下载模型（约 6 GB，只下载一次；连不上 huggingface.co 会自动换国内镜像）…"
& $Py "程序\server.py" --download
if ($LASTEXITCODE -ne 0) { Fail "模型没下完：重新双击会接着下。" }

$min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
Write-Host ""; Write-Host "安装完成（用了 $min 分钟）。以后每次用，双击「2_打开_Windows.bat」就行。" -ForegroundColor Green
Pause-Here
