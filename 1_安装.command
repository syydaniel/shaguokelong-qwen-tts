#!/bin/zsh
# 声音克隆傻瓜包 · 安装（只需要做一次）
# 做四件事：装 uv（Python 管理工具）→ 建一个独立的 Python 环境、装依赖 → 下载千问语音模型 → 下载 Whisper 听写模型（两个模型共约 6 GB）
# 全部装在这个文件夹的 .venv 和 模型 里，不动你电脑上别的 Python。安装时会自动打开一个进度页。
cd "$(dirname "$0")"
pause(){ [ -t 0 ] && read -k1 "?按任意键关闭"; return 0; }   # 双击打开时停一下让你看结果；AI 助手在后台跑时不停
T0=$(date +%s)
# 写进度（前两步由这里写，下载模型那两步由 程序/core.py 写）：程序/安装进度.json 给 AI 助手读，安装进度.js 给进度页读
progress(){   # progress 步骤号 百分比 "说明" [done] [error文字] [finished]
  local j="{\"step\":$1,\"steps\":[\"装 uv（Python 管理工具）\",\"建 Python 环境、装依赖\",\"下载千问语音模型\",\"下载 Whisper 听写模型\"],\"detail\":\"$3\",\"pct\":$2,\"eta_s\":null,\"done\":${4:-false},\"error\":${5:-null},\"finished\":${6:-false},\"started\":$T0,\"updated\":$(date +%s)}"
  print -r -- "$j" > 程序/安装进度.json
  print -r -- "window.P = $j;" > 程序/安装进度.js
}
fail(){ progress ${2:-1} 0 "没装完" false "\"$1\""; echo "$1"; pause; exit 1; }
echo ""
echo "=== 声音克隆傻瓜包 · 安装 ==="
echo ""
rm -f 程序/安装进度.json 程序/安装进度.js
progress 1 0 "正在检查这台电脑"
open 程序/安装进度.html 2>/dev/null
if [ "$(uname -m)" != "arm64" ]; then
  fail "这台 Mac 不是 Apple 芯片（M1 及以后），模型跑不起来。"
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] 安装 uv …"; progress 1 1 "正在安装 uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh || fail "uv 安装失败：检查网络后重新安装。"
  export PATH="$HOME/.local/bin:$PATH"
else
  echo "[1/4] uv 已经装好了"
fi
progress 1 3 "uv 装好了" true
echo "[2/4] 建 Python 环境、装依赖（第一次几分钟）…"
progress 2 5 "正在建 Python 3.12 环境"
if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.12 .venv || UV_PYTHON_INSTALL_MIRROR="https://registry.npmmirror.com/-/binary/python-build-standalone" uv venv --python 3.12 .venv \
    || fail "Python 环境建不起来：检查网络后重新安装。" 2
fi
progress 2 9 "正在装依赖（mlx-audio、Whisper 等，第一次几分钟）"
uv pip install --python .venv/bin/python -r 程序/requirements.txt \
  || uv pip install --python .venv/bin/python -r 程序/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple \
  || fail "依赖装不上：检查网络后重新安装。" 2
progress 2 20 "依赖装好了" true
echo "[3/4] 下载模型（约 6 GB，只下载一次；连不上 huggingface.co 会自动换国内镜像）…"
.venv/bin/python 程序/server.py --download || fail "模型没下完：重新安装会接着下。" 3
MIN=$(awk "BEGIN{printf \"%.1f\", ($(date +%s) - $T0) / 60}")
progress 4 100 "安装完成，用了 $MIN 分钟" true null true
echo ""
echo "安装完成（用了 $MIN 分钟）。"
if [ -t 0 ]; then
  echo "正在打开录音网页 …（用完直接关掉这个窗口）"
  exec .venv/bin/python 程序/server.py
fi
echo "以后每次用，双击「2_打开.command」就行。"
