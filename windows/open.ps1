# 声音克隆傻瓜包 · Windows 打开网页。用完关掉这个窗口就行。
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
$Kit = Split-Path -Parent $PSScriptRoot
Set-Location $Kit
$Py = Join-Path $Kit ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Write-Host "还没安装：先双击「1_安装_Windows.bat」。" -ForegroundColor Red; Read-Host "按回车关闭" | Out-Null; exit 1 }
& $Py "程序\server.py" @args
