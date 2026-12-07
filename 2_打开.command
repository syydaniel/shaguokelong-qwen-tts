#!/bin/zsh
# 声音克隆傻瓜包 · 打开网页。用完直接关掉这个窗口。
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "还没安装：先双击「1_安装.command」。"; read -k1 "?按任意键关闭"; exit 1
fi
.venv/bin/python 程序/server.py
