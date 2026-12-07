#!/bin/zsh
# 声音克隆傻瓜包 · 安装（只需要做一次）
# 做三件事：装 uv（Python 管理工具）→ 建一个独立的 Python 环境、装依赖 → 下载模型（约 6 GB）
# 全部装在这个文件夹的 .venv 里，不动你电脑上别的 Python。
cd "$(dirname "$0")"
pause(){ [ -t 0 ] && read -k1 "?按任意键关闭"; return 0; }   # 双击打开时停一下让你看结果；AI 助手在后台跑时不停
echo ""
echo "=== 声音克隆傻瓜包 · 安装 ==="
echo ""
if [ "$(uname -m)" != "arm64" ]; then
  echo "这台 Mac 不是 Apple 芯片（M1 及以后），模型跑不起来。"; pause; exit 1
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/3] 安装 uv …"
  curl -LsSf https://astral.sh/uv/install.sh | sh || { echo "uv 安装失败：检查网络后重新双击。"; pause; exit 1; }
  export PATH="$HOME/.local/bin:$PATH"
else
  echo "[1/3] uv 已经装好了"
fi
echo "[2/3] 建 Python 环境、装依赖（第一次几分钟）…"
if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.12 .venv || UV_PYTHON_INSTALL_MIRROR="https://registry.npmmirror.com/-/binary/python-build-standalone" uv venv --python 3.12 .venv \
    || { echo "Python 环境建不起来：检查网络后重新双击。"; pause; exit 1; }
fi
uv pip install --python .venv/bin/python -r 程序/requirements.txt \
  || uv pip install --python .venv/bin/python -r 程序/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple \
  || { echo "依赖装不上：检查网络后重新双击。"; pause; exit 1; }
echo "[3/3] 下载模型（约 6 GB，只下载一次；连不上 huggingface.co 会自动换国内镜像）…"
.venv/bin/python 程序/server.py --download || { echo "模型没下完：重新双击会接着下。"; pause; exit 1; }
echo ""
echo "安装完成。以后每次用，双击「2_打开.command」就行。"
pause
