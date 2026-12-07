# 声音克隆傻瓜包 · Windows 安装（只需要做一次）
# 需要：Windows 10/11 + NVIDIA 显卡（显存 8 GB 以上）+ 较新的显卡驱动。
# 做四件事：装 uv（Python 管理工具）→ 建独立的 Python 环境、按显卡装 CUDA 版 PyTorch 和其余依赖 → 下载千问语音模型 → 下载 Whisper 听写模型（共约 6 GB）。
# 全部装在这个文件夹的 .venv 和 模型 里，不动你电脑上别的 Python。安装时会自动打开一个进度页。
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
$Kit = Split-Path -Parent $PSScriptRoot
Set-Location $Kit
$Py = Join-Path $Kit ".venv\Scripts\python.exe"
function Pause-Here { if (-not $env:KIT_NOPAUSE) { Read-Host "按回车关闭" | Out-Null } }
$t0 = Get-Date
$T0s = [DateTimeOffset]::Now.ToUnixTimeSeconds()
# 写进度（前两步由这里写，下载模型那两步由 程序\core.py 写）：程序\安装进度.json 给 AI 助手读，安装进度.js 给进度页读
function Progress($step, $pct, $detail, $done = $false, $err = $null, $finished = $false) {
  $o = [ordered]@{ step = $step; steps = @("装 uv（Python 管理工具）", "建 Python 环境、装 PyTorch 和依赖", "下载千问语音模型", "下载 Whisper 听写模型");
    detail = $detail; pct = $pct; eta_s = $null; done = $done; error = $err; finished = $finished;
    started = $T0s; updated = [DateTimeOffset]::Now.ToUnixTimeSeconds() }
  $j = $o | ConvertTo-Json -Compress
  $enc = New-Object Text.UTF8Encoding $false
  [IO.File]::WriteAllText((Join-Path $Kit "程序\安装进度.json"), $j, $enc)
  [IO.File]::WriteAllText((Join-Path $Kit "程序\安装进度.js"), "window.P = $j;", $enc)
}
# 装 PyTorch 那几分钟没有别的输出：后台每 3 秒量一次 uv 缓存长了多少，写成「已下载 x GB」
function Start-SizeWatch($dir, $label, $p0, $p1, $expect) {
  Start-Job -ArgumentList $Kit, $dir, $label, $p0, $p1, $expect, $T0s -ScriptBlock {
    param($Kit, $dir, $label, $p0, $p1, $expect, $T0s)
    function Size($d) { $n = 0; try { foreach ($f in [IO.Directory]::EnumerateFiles($d, "*", [IO.SearchOption]::AllDirectories)) { try { $n += ([IO.FileInfo]$f).Length } catch {} } } catch {}; $n }
    $enc = New-Object Text.UTF8Encoding $false; $base = Size $dir; $best = 0
    while ($true) {
      Start-Sleep -Seconds 3
      $best = [math]::Max($best, (Size $dir) - $base); $gb = [math]::Round($best / 1GB, 1)
      $pct = $p0 + [math]::Floor(($p1 - $p0) * [math]::Min(1, $best / $expect))
      $o = [ordered]@{ step = 2; steps = @("装 uv（Python 管理工具）", "建 Python 环境、装 PyTorch 和依赖", "下载千问语音模型", "下载 Whisper 听写模型");
        detail = "$label：已下载 $gb GB"; pct = $pct; eta_s = $null; done = $false; error = $null; finished = $false;
        started = $T0s; updated = [DateTimeOffset]::Now.ToUnixTimeSeconds() }
      $j = $o | ConvertTo-Json -Compress
      [IO.File]::WriteAllText((Join-Path $Kit "程序\安装进度.json"), $j, $enc)
      [IO.File]::WriteAllText((Join-Path $Kit "程序\安装进度.js"), "window.P = $j;", $enc)
    }
  }
}
function Stop-SizeWatch($job) { if ($job) { Stop-Job $job -ErrorAction SilentlyContinue; Remove-Job $job -Force -ErrorAction SilentlyContinue } }
function Fail($msg, $step = 1) { Get-Job | Remove-Job -Force -ErrorAction SilentlyContinue; Progress $step 0 "没装完" $false $msg; Write-Host ""; Write-Host $msg -ForegroundColor Red; Pause-Here; exit 1 }
Remove-Item (Join-Path $Kit "程序\安装进度.*") -Include *.json,*.js -ErrorAction SilentlyContinue
Progress 1 0 "正在检查这台电脑"
Start-Process (Join-Path $Kit "程序\安装进度.html") -ErrorAction SilentlyContinue

Write-Host ""; Write-Host "=== 声音克隆傻瓜包 · 安装（Windows）===" ; Write-Host ""
$smi = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>$null) | Select-Object -First 1
if (-not $smi) { Fail "没有找到 NVIDIA 显卡（或者显卡驱动没装）。这个工具在 Windows 上需要 NVIDIA 显卡，显存 8 GB 以上。" }
$gpu, $vram, $drv = ($smi -split ",") | ForEach-Object { $_.Trim() }
Write-Host "显卡：$gpu，显存 $([math]::Round([double]$vram / 1024)) GB，驱动 $drv"
if ([double]$vram -lt 7500) { Fail "显存不到 8 GB，1.7B 的克隆模型放不下。" }

$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Write-Host "[1/4] 安装 uv …"; Progress 1 1 "正在安装 uv"
  try { Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression } catch {}
  $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
  if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Fail "uv 安装失败：检查网络后重新双击。" }
} else { Write-Host "[1/4] uv 已经装好了" }
Progress 1 3 "uv 装好了" $true

Write-Host "[2/4] 建 Python 3.12 环境 …"; Progress 2 4 "正在建 Python 3.12 环境"
if (-not (Test-Path $Py)) {
  uv venv --python 3.12 .venv
  if ($LASTEXITCODE -ne 0) {
    $env:UV_PYTHON_INSTALL_MIRROR = "https://registry.npmmirror.com/-/binary/python-build-standalone"
    uv venv --python 3.12 .venv
    if ($LASTEXITCODE -ne 0) { Fail "Python 环境建不起来：检查网络后重新双击。" 2 }
  }
}

# RTX 50 系列（Blackwell）要 CUDA 12.8 版的 PyTorch；其他显卡用 12.6 版，对老一点的驱动更友好
$cu = if ($gpu -match "RTX 50|RTX PRO|B100|B200") { "cu128" } else { "cu126" }
Write-Host "[2/4] 装 PyTorch（$cu，约 3 GB）和其余依赖 …"; Progress 2 6 "正在装 PyTorch（$cu，约 3 GB）和其余依赖，要几分钟"
$UvCache = (uv cache dir).Trim()
$watch = Start-SizeWatch $UvCache "正在下载 PyTorch（$cu）和其余依赖，下载约 3 GB、解压后更大" 6 19 4.5GB
uv pip install --python $Py torch torchaudio --index-url "https://download.pytorch.org/whl/$cu"
if ($LASTEXITCODE -ne 0) {
  Write-Host "PyTorch 官方源连不上，换阿里云镜像 …"
  uv pip install --python $Py torch torchaudio --find-links "https://mirrors.aliyun.com/pytorch-wheels/$cu/"
  if ($LASTEXITCODE -ne 0) { Fail "PyTorch 装不上：检查网络后重新双击。" 2 }
}
uv pip install --python $Py -r "程序\requirements_windows.txt"
if ($LASTEXITCODE -ne 0) {
  uv pip install --python $Py -r "程序\requirements_windows.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
  if ($LASTEXITCODE -ne 0) { Fail "依赖装不上：检查网络后重新双击。" 2 }
}
Stop-SizeWatch $watch
& $Py -c "import torch,sys; ok=torch.cuda.is_available(); print('PyTorch', torch.__version__, '· CUDA', torch.version.cuda, '· 显卡可用' if ok else '· 显卡不可用'); sys.exit(0 if ok else 1)"
if ($LASTEXITCODE -ne 0) { Fail "PyTorch 用不了显卡：先把 NVIDIA 驱动更新到最新，再重新双击。" 2 }
Progress 2 20 "PyTorch 和依赖装好了，显卡可用" $true

Write-Host "[3/4] 下载模型（约 6 GB，只下载一次；连不上 huggingface.co 会自动换国内镜像）…"
& $Py "程序\server.py" --download
if ($LASTEXITCODE -ne 0) { Fail "模型没下完：重新双击会接着下。" 3 }

$min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
Progress 4 100 "安装完成，用了 $min 分钟" $true $null $true
Write-Host ""; Write-Host "安装完成（用了 $min 分钟）。" -ForegroundColor Green
if (-not $env:KIT_NOPAUSE) {
  Write-Host "正在打开录音网页 …（用完直接关掉这个窗口）"
  & $Py "程序\server.py"
} else { Write-Host "以后每次用，双击「2_打开_Windows.bat」就行。" }
