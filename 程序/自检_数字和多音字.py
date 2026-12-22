"""数字读法和多音字的小自检：改了 core.py 里的规则或者 多音字_内置.txt 以后跑一下。

  python3 程序/自检_数字和多音字.py

不用装依赖，不加载模型，也不碰你自己的 多音字.txt。全对退出码是 0，有错是 1。"""
import sys, tempfile
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent))
for m in ("numpy", "soundfile"):      # core.py 开头要导入，这里的规则用不到
    try:
        __import__(m)
    except ImportError:
        sys.modules[m] = MagicMock()
import core  # noqa: E402

CASES = [
    # 「长」：跟后面走的不换，真念 zhǎng 的照换
    ("国家长期投入", "国家长期投入"), ("大家长期使用", "大家长期使用"), ("学生长期熬夜", "学生长期熬夜"), ("国家长江航道", "国家长江航道"),
    ("学生长时间看屏幕", "学生长时间看屏幕"), ("大家长途开车", "大家常途开车"),
    ("家长来了", "家涨来了"), ("孩子长大了", "孩子涨大了"), ("等他长大时", "等他涨大时"), ("利润增长时", "利润增涨时"),
    ("收入增长很快", "收入增涨很快"), ("董事长讲话", "董事涨讲话"),
    ("派出所所长", "派出所所长"), ("研究所的所长", "研究所的所长"), ("各有所长", "各有所常"),
    # 「二」：原稿自己写的不动，数字 2 才换成「两」
    ("二次元", "二次元"), ("二次函数", "二次函数"), ("二本院校", "二本院校"), ("二元对立", "二元对立"),
    ("星期二本来要去", "星期二本来要去"), ("周二天气不错", "周二天气不错"),
    ("2个", "两个"), ("2次", "两次"), ("第2次", "第二次"), ("12个", "十二个"), ("2000元", "两千元"), ("3.5倍", "三点五倍"),
    ("128条", "一百二十八条"), ("2024年", "二零二四年"), ("30%", "百分之三十"), ("19:30", "十九点三十"),
    # 和字母连着的不动
    ("1.7B", "1.7B"), ("1.5GB", "1.5GB"), ("4K", "4K"), ("Qwen3", "Qwen3"),
]
# 用户在自己的语料库里写了「原词 = 原词」，内置规则就要让开
MINE = [("家长 = 家长", "家长来了", "家长来了"), ("队长 = 对涨", "队长来了，校长也来了", "对涨来了，校涨也来了")]

bad = 0
with tempfile.TemporaryDirectory() as t:
    core.POLY_FILE = Path(t) / "多音字.txt"
    for rule, text, want in [("", a, b) for a, b in CASES] + MINE:
        core.POLY_FILE.write_text(rule + "\n", "utf-8")
        got = core.say_text(text)
        if got != want:
            bad += 1; print(f"错：{text} → {got}，应该是 {want}" + (f"（语料库里写了 {rule}）" if rule else ""))
print(f"{len(CASES) + len(MINE)} 条，错 {bad} 条")
sys.exit(1 if bad else 0)
