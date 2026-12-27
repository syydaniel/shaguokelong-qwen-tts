"""声音克隆傻瓜包的核心逻辑。网页（server.py）和命令行（cli.py）都调用这里。

整条流程：
  1 下载模型：克隆用 Qwen3-TTS 1.7B Base，听写用 Whisper large-v3-turbo，都在本机 Apple 芯片上跑（MLX）
  2 录音：环境底噪 + 严肃稿 5 条 × 3 遍 + 口语稿 5 条 × 3 遍 + 自由发挥 5 段；也可以导入已有录音
  3 第一轮盲选：严肃、口语、自由各挑最好的一条当参考音，配上三档语速（每分钟 300、330、360 字）和去低频去高频处理，
    一共 12 条，打乱顺序，选出喜欢的 1 到 2 条。变速是先给参考录音变速、再克隆，不拉伸克隆出来的成品
  4 第二轮：以选中的为基准，按你的感觉（太快、太慢、更暖、更亮，或者自己写一句）生成 5 条再选；不满意可以一直来。
    选定的那条就是以后所有配音的基准
  5 生成配音：每句念 3 遍，Whisper 听写打分，排除念错、切音、高低频异常、气口不对的，挑最好的一遍；
    数字按规则转成汉字，多音字按规则替换，你纠正过的词自动记进语料库
  6 音色后期：暖声、纪录片、深夜电台等预设，套到整条
所有文件都在这个文件夹里，不上传。
"""
import difflib, json, os, random, re, shutil, subprocess, sys, tempfile, threading, time, traceback
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REC, REF, OUT = ROOT / "我的录音", ROOT / "我的参考音", ROOT / "输出"
SCRIPTS_FILE = HERE / "录音文案.json"
CONFIG_FILE = REF / "配置.json"
POLY_FILE = ROOT / "多音字.txt"               # 用户自己的纠正（不进仓库）
POLY_BUILTIN_FILE = HERE / "多音字_内置.txt"   # 跟着傻瓜包发布的语料库
# 模型下载到这个文件夹自己的「模型」里，不碰电脑上别的工具用的模型缓存；删掉整个文件夹就是卸载干净
os.environ.setdefault("HF_HOME", str(ROOT / "模型"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # 用普通 HTTP 下载：文件边下边写，进度页能看到下了多少（xet 下完才落盘）；国内镜像也只支持这种
sys.path.insert(0, str(HERE))
from 音色预设 import PRESETS, FINAL, WARMTH  # noqa: E402

# 两套引擎：Apple 芯片 Mac 用 MLX；Windows（和 Linux）用 NVIDIA 显卡 + PyTorch（faster-qwen3-tts 加速版千问 + Whisper）
BACKEND = "mlx" if sys.platform == "darwin" else "cuda"
if BACKEND == "mlx":
    TTS_REPO = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
    ASR_REPO = "mlx-community/whisper-large-v3-turbo"
else:
    TTS_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    ASR_REPO = "openai/whisper-large-v3-turbo"
ASR_FILES = None if BACKEND == "mlx" else ["*.json", "*.txt", "model.safetensors"]   # Whisper 只下需要的文件
GROUPS = {"P": "严肃稿", "S": "口语稿", "F": "自由发挥", "U": "导入的录音"}
REPEATS = 3                       # 严肃稿、口语稿每条念几遍
PLAIN, CLEAN, WARM = "00_原样", "09_净化", "01_磁性加强"
GPU = threading.Lock()            # 同一时间只让一个模型用显卡
LOCK = threading.Lock()


# ───────────────────────── 小工具 ─────────────────────────
def jload(p, default):
    try:
        return json.loads(Path(p).read_text("utf-8"))
    except Exception:
        return default


def jsave(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp"); tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), "utf-8"); tmp.replace(p)


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


FF = ffmpeg_exe()


def ff(src, dst, af="anull", sr=None, ch=None, extra=()):
    cmd = [FF, "-v", "error", "-y", "-i", str(src), "-af", af]
    if sr: cmd += ["-ar", str(sr)]
    if ch: cmd += ["-ac", str(ch)]
    cmd += [*extra, str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError("ffmpeg 出错：" + r.stderr.strip()[-300:])


def read_mono(p):
    a, sr = sf.read(str(p), dtype="float32", always_2d=True)
    return a.mean(1), sr


def frames_db(a, sr, win=.01):
    hop = max(1, int(win * sr)); n = max(1, len(a) // hop)
    return 20 * np.log10(np.sqrt(np.mean(a[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9), hop


# ───────────────────────── 数字读法 ─────────────────────────
CN = "零一二三四五六七八九"


def int_cn(n):
    """128 → 一百二十八，10 → 十，10005 → 一万零五。"""
    if n == 0:
        return "零"
    def four(x):
        out, zero = "", False
        for unit, v in (("千", 1000), ("百", 100), ("十", 10), ("", 1)):
            d = x // v % 10
            if d:
                out += ("零" if zero else "") + CN[d] + unit; zero = False
            elif out:
                zero = True
        return out
    parts, units, k = [], ["", "万", "亿", "万亿"], 0
    while n:
        parts.append((n % 10000, units[k])); n //= 10000; k += 1
    out = ""
    for i, (x, u) in enumerate(reversed(parts)):
        if x:
            s = four(x)
            if out and x < 1000:
                s = "零" + s
            out += s + u
    out = re.sub("零+", "零", out).rstrip("零")
    out = re.sub(r"(?<![一二三四五六七八九十])二(?=[千万亿])", "两", out)      # 2000 念「两千」
    return out[1:] if out.startswith("一十") else out


def num_cn(s):
    if "." in s:
        a, b = s.split(".", 1)
        return int_cn(int(a or 0)) + "点" + "".join(CN[int(c)] for c in b)
    return int_cn(int(s))


def digits_cn(s):
    return "".join(CN[int(c)] for c in s)


MEASURE = "个只本条次位种天件台张块元岁倍份句段遍家口人辆部集期"


def read_numbers(s):
    """数字读法规则（只改要念的字，字幕不变）：
    年份逐位念：2024年 → 二零二四年（不念成两千零二十四年）
    百分比：30% → 百分之三十；时间：19:30 → 十九点三十
    0 开头或 7 位以上的长数字（电话、编号）逐位念
    普通数字按数值念：128 → 一百二十八，3.5 → 三点五；2个 → 两个（原稿自己写的「二」不动：二次元、星期二）
    和英文字母连着的（Qwen3、4K、1.7B）不动，模型自己会念。"""
    s = re.sub(r"(?<![\dA-Za-z.])(\d{4})(?=\s*年)", lambda m: digits_cn(m[1]), s)
    s = re.sub(r"(?<![\dA-Za-z.])(\d+(?:\.\d+)?)\s*[%％]", lambda m: "百分之" + num_cn(m[1]), s)
    s = re.sub(r"(?<![\d:])(\d{1,2})[:：](\d{2})(?![\d:])",
               lambda m: int_cn(int(m[1])) + "点" + ("" if m[2] == "00" else ("零" + CN[int(m[2][1])] if m[2][0] == "0" else int_cn(int(m[2])))), s)
    s = re.sub(r"(?<![\dA-Za-z.])(0\d+|\d{7,})(?![\dA-Za-z.])", lambda m: digits_cn(m[1]), s)
    s = re.sub(rf"(?<![\dA-Za-z.一二三四五六七八九十百千万亿零点第])2(?=[{MEASURE}])", "两", s)
    s = re.sub(r"(?<![\dA-Za-z.])\d+(?:\.\d+)?(?![\dA-Za-z]|\.\d)", lambda m: num_cn(m[0]), s)
    return s


def norm(s):
    """比对文字用：数字按同一套规则转汉字，去掉标点和空格。"""
    s = read_numbers(s or "")
    return re.sub(r"[^\w]", "", s).lower().replace("〇", "零").replace("两", "二")


def count_chars(s):
    return len(norm(s))


def similarity(want, heard):
    return round(difflib.SequenceMatcher(None, norm(want), norm(heard), autojunk=False).ratio(), 3)


# ───────────────────────── 多音字：内置规则 + 语料库 ─────────────────────────
# 内置规则：只管最常见、上下文能判断清楚的几种。用读音唯一的同音字替换，只影响念法，字幕不变。
BUILTIN_POLY = [
    (r"(?<=[一二两三四五六七八九十几])行行", "航航", "一行行"),
    (r"(?<=[一二两三四五六七八九十几每这那哪多上下前后某])行(?=[代码字文命数行，。、；：！？\s]|$)", "航", "量词「行」念 háng：一行代码、这一行"),
    (r"增长|成长|生长|长大|校长|队长|班长|部长|董事长|家长", None, "「长」念 zhǎng"),
]
ZHANG = {"增长": "增涨", "成长": "成涨", "生长": "生涨", "长大": "涨大", "校长": "校涨", "队长": "队涨", "班长": "班涨",
         "部长": "部涨", "董事长": "董事涨", "家长": "家涨"}
ZHANG_RE = "长大|(?:" + "|".join(ZHANG) + ")(?!时[间段]|[期途度短远久江])"     # 国家长期、学生长时间：「长」是跟后面走的，不换

POLY_DEFAULT = """# 多音字语料库：模型容易读错的词，换成读音唯一的同音字再念。字幕还是用原来的字。
# 一行一条，格式：原词 = 换成的写法。# 开头的行不生效。
# 你在网页上「纠正念法」时，纠正会自动记到最下面，下次遇到同样的词直接用。
# 内置规则（不用写）：量词「行」念 háng（一行代码、这一行）；增长、成长、长大、校长这类「长」念 zhǎng；数字读法；
# 还有「程序/多音字_内置.txt」里的 666 条（结构助词「地」念 de，比如 慢慢地、认真地；常用多音字，比如 空调、主角）。
# 这里写的优先于内置的：同一个词写了不同的写法，用这里的；写「原词 = 原词」就是关掉内置的那一条。
# 例子（去掉前面的 # 就生效）：
# 数十句 = 树十句
# 重新 = 虫新

# —— 自动记下的纠正 ——
"""


def read_poly(path):
    """读一个语料库文件：{原词: 换成的写法}。# 开头的行不生效；「原词 = 原词」也照样读进来（用来关掉内置的那一条）。"""
    rules = {}
    if path.exists():
        for ln in path.read_text("utf-8").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and re.search(r"[=＝]", ln):
                a, b = [x.strip() for x in re.split(r"[=＝]", ln, maxsplit=1)]
                if a and b:
                    rules[a] = b
    return rules


def user_poly_rules():
    """用户自己的语料库（根目录的 多音字.txt），没有就建一个。"""
    if not POLY_FILE.exists():
        POLY_FILE.write_text(POLY_DEFAULT, "utf-8")
    return read_poly(POLY_FILE)


def poly_rules():
    """内置语料库 + 用户的语料库，同一个词以用户的为准；长词先替换。"""
    rules = {**read_poly(POLY_BUILTIN_FILE), **user_poly_rules()}
    return sorted(((a, b) for a, b in rules.items() if a != b), key=lambda r: -len(r[0]))


def zhang(s):
    """「长」念 zhǎng 的词换成「涨」。你在语料库里写过的词不碰：写「原词 = 原词」就能关掉这一条。"""
    mine = [m.span() for w in user_poly_rules().values() if "长" in w for m in re.finditer(re.escape(w), s)]
    return re.sub(ZHANG_RE, lambda m: m[0] if any(a < m.end() <= b for a, b in mine) else ZHANG[m[0]], s)


def say_text(text, rules=None):
    """原稿 → 要念的字：先用你的语料库，再用内置多音字规则，最后统一数字读法。"""
    s = text
    for a, b in rules if rules is not None else poly_rules():
        s = s.replace(a, b)
    s = zhang(s)
    for pat, rep, _ in BUILTIN_POLY[:2]:
        s = re.sub(pat, rep, s)
    s = read_numbers(s)
    return s.replace(",", "，").replace("  ", " ")


def learn_correction(orig, fixed, source=None):
    """你把某句的念法改了：和自动念法比，找出你改动的词，记进语料库（至少带上前后各一个字，免得单字替换误伤别的词）。
    数字读法、内置多音字这些自动转换不记；改动的词在原稿里找不到的（比如改了数字的念法），只对这一句生效，不记。"""
    learned = []
    sm = difflib.SequenceMatcher(None, orig, fixed, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            continue
        a, b = orig[i1:i2], fixed[j1:j2]
        while len(a) < 2 and (i1 > 0 or i2 < len(orig)):
            if i1 > 0 and re.match(r"\w", orig[i1 - 1]):
                i1 -= 1; j1 -= 1
            elif i2 < len(orig) and re.match(r"\w", orig[i2]):
                i2 += 1; j2 += 1
            else:
                break
            a, b = orig[i1:i2], fixed[j1:j2]
        if a and b and a != b and not re.search(r"[，。！？,.!?\s]", a) and (source is None or a in source):
            learned.append((a, b))
    if learned:
        have = user_poly_rules()      # 只看用户自己的：和内置的写法不一样时，记下来就能盖过内置的
        new = [f"{a} = {b}" for a, b in learned if have.get(a) != b]
        if new:
            txt = POLY_FILE.read_text("utf-8") if POLY_FILE.exists() else POLY_DEFAULT
            POLY_FILE.write_text(txt.rstrip("\n") + "\n" + "\n".join(new) + "\n", "utf-8")
    return learned


# ───────────────────────── 后台任务：同一时间只跑一个 ─────────────────────────
JOB = dict(kind=None, busy=False, pct=0, msg="", error=None, result=None, t=0)


TASK_FILE = ROOT / "任务进度.json"     # 生成配音时的进度，AI 助手可以随时读它告诉用户


def report(pct, msg):
    JOB.update(pct=round(pct), msg=msg)
    print(msg, flush=True)


def task_progress(kind, done, total, t0, est_s, msg="", finished=False):
    """写任务进度，并在命令行里打一行进度条：做到第几句、用了多久、大约还要多久。"""
    used = time.time() - t0
    left = 0 if finished else (used / done * (total - done) if done else est_s)
    pct = 100 if finished else round(100 * done / max(1, total))
    JOB["pct"] = pct
    d = dict(kind=kind, done=done, total=total, pct=pct, used_s=round(used), left_s=round(left or 0), msg=msg,
             finished=finished, updated=time.strftime("%H:%M:%S"))
    try:
        jsave(TASK_FILE, d)
    except OSError:
        pass
    bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
    mm = lambda x: f"{x / 60:.1f} 分钟" if x >= 60 else f"{x:.0f} 秒"  # noqa: E731
    print(f"[{bar}] {pct:3d}%  {done}/{total} 句  已用 {mm(used)}" + ("" if finished else f" · 大约还要 {mm(left or 0)}") + (f"  {msg}" if msg else ""), flush=True)


def start_job(kind, fn, *args):
    with LOCK:
        if JOB["busy"]:
            return False
        JOB.update(kind=kind, busy=True, pct=0, msg="准备中…", error=None, result=None, t=time.time())

    def run():
        try:
            JOB["result"] = fn(*args); JOB.update(pct=100, msg="完成")
        except Exception as e:
            traceback.print_exc(); JOB["error"] = str(e)[:400]
        finally:
            JOB["busy"] = False
    threading.Thread(target=run, daemon=True).start()
    return True


# ───────────────────────── 第 1 步：模型 ─────────────────────────
def hub_cache():
    try:
        from huggingface_hub import constants
        return Path(constants.HF_HUB_CACHE)
    except Exception:
        return Path(os.environ["HF_HOME"]) / "hub"


def model_dir(repo):
    """模型已经完整下载就返回本地文件夹，否则返回 None。"""
    d = hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots"
    if not d.exists():
        return None
    for s in sorted(d.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        weights = [f for f in s.rglob("*") if f.suffix in (".safetensors", ".npz") and f.exists()]
        if (s / "config.json").exists() and weights and max(f.stat().st_size for f in weights) > 50e6:
            return s
    return None


def hf_endpoint():
    """能连上 huggingface.co 就用它，连不上就用国内镜像 hf-mirror.com。"""
    if os.environ.get("HF_ENDPOINT"):
        return os.environ["HF_ENDPOINT"]
    import urllib.request
    try:
        urllib.request.urlopen("https://huggingface.co/api/models/" + TTS_REPO, timeout=6)
        return "https://huggingface.co"
    except Exception:
        return "https://hf-mirror.com"


def dir_size(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) if Path(p).exists() else 0


# ───────────────────────── 安装进度（给进度页和 AI 助手看）─────────────────────────
# 安装脚本前两步（装 uv、装依赖）自己写这两个文件，第三、四步（下载两个模型）由这里写。
# 进度页「程序/安装进度.html」每两秒读一次 安装进度.js；AI 助手读 安装进度.json。
PROGRESS_JSON, PROGRESS_JS = HERE / "安装进度.json", HERE / "安装进度.js"
STEPS = ["装 uv（Python 管理工具）", "建 Python 环境、装依赖", "下载千问语音模型", "下载 Whisper 听写模型"]
STEP_SPAN = [(0, 3), (3, 20), (20, 80), (80, 100)]     # 每一步在总进度里占多少


def install_progress(step, detail="", frac=None, eta=None, done=False, error=None):
    old = jload(PROGRESS_JSON, {})
    lo, hi = STEP_SPAN[step - 1]
    d = dict(step=step, steps=STEPS, detail=detail, pct=round(hi if done else lo + (hi - lo) * (frac or 0)),
             eta_s=None if eta is None else int(eta), done=done, error=error,
             started=old.get("started") or time.time(), updated=time.time())
    try:
        jsave(PROGRESS_JSON, d)
        PROGRESS_JS.write_text("window.P = " + json.dumps(d, ensure_ascii=False) + ";", "utf-8")
    except OSError:
        pass


def repo_bytes(repo, ep):
    """这个模型一共要下多少字节（查不到就用估计值）。"""
    import fnmatch
    try:
        from huggingface_hub import HfApi
        info = HfApi(endpoint=ep).model_info(repo, files_metadata=True)
        pats = ASR_FILES if repo == ASR_REPO else None
        n = sum(f.size or 0 for f in info.siblings if not pats or any(fnmatch.fnmatch(f.rfilename, q) for q in pats))
        if n > 1e8:
            return n
    except Exception:
        pass
    return 4.3e9 if repo == TTS_REPO else 1.6e9


def download_models():
    from huggingface_hub import snapshot_download
    ep = hf_endpoint()
    report(1, f"从 {ep} 下载模型（一共约 6 GB，只下载一次）")
    for i, repo in enumerate([TTS_REPO, ASR_REPO]):
        step, short = 3 + i, repo.split("/")[-1]
        if model_dir(repo):
            report(50 * (i + 1), f"{repo} 已经下好了"); install_progress(step, f"{short} 已经下好了", done=True); continue
        home = hub_cache().parent                     # 量整个模型文件夹（新版下载会先写到 xet 暂存区，再落到 hub）
        total, base, t0 = repo_bytes(repo, ep), dir_size(home), time.time()
        stop = threading.Event()

        def watch():
            while not stop.wait(3):
                got = min(total, max(0, dir_size(home) - base)); frac = min(.99, got / total)
                rate = got / max(1, time.time() - t0)
                eta = (total - got) / rate if rate > 1e5 else None
                msg = f"正在下载 {short}：{got / 1e9:.2f} / {total / 1e9:.1f} GB"
                report(50 * i + 5, msg); install_progress(step, msg, frac, eta)
        install_progress(step, f"开始下载 {short}（约 {total / 1e9:.1f} GB）")
        threading.Thread(target=watch, daemon=True).start()
        try:
            for attempt in range(3):
                try:
                    snapshot_download(repo_id=repo, endpoint=ep, allow_patterns=ASR_FILES if repo == ASR_REPO else None); break
                except Exception as e:
                    if attempt == 2:
                        install_progress(step, "下载失败", error=f"下载 {short} 失败：网络不好时重新安装会接着下。")
                        raise RuntimeError(f"下载 {repo} 失败：{e}。网络不好时多试几次，已下载的部分会接着下。")
                    report(50 * i + 5, f"下载中断，第 {attempt + 2} 次重试…")
        finally:
            stop.set()
        report(50 * (i + 1), f"{repo} 下载完成"); install_progress(step, f"{short} 下载完成", done=True)
    return {"ok": True}


_tts = None


def tts_model():
    global _tts
    if _tts is None:
        d = model_dir(TTS_REPO)
        if not d:
            raise RuntimeError("还没有下载克隆模型，先在第 1 步点「下载模型」")
        report(JOB["pct"], "第一次用，正在把克隆模型读进内存（约 20 秒）…")
        if BACKEND == "mlx":
            from mlx_audio.tts.utils import load_model
            _tts = load_model(str(d))
        else:
            from faster_qwen3_tts import FasterQwen3TTS
            try:
                _tts = FasterQwen3TTS.from_pretrained(str(d))
            except Exception:       # 本地文件夹读不了，就按模型名加载（会用缓存，缺什么补什么）
                os.environ.setdefault("HF_ENDPOINT", hf_endpoint())
                _tts = FasterQwen3TTS.from_pretrained(TTS_REPO)
    return _tts


def to_np(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def trim(a, sr):
    idx = np.where(np.abs(a) > 0.01)[0]
    return a[max(0, idx[0] - int(0.03 * sr)): idx[-1] + int(0.25 * sr)] if len(idx) else a


SPEED_FILE = ROOT / "本机测速.json"


def log_speed(kind, audio_s, wall_s):
    """每念一遍、每听写一次，都记下「多长的声音、花了几秒」，用来估算这台电脑配一段音要多久。"""
    if audio_s <= 0:
        return
    d = jload(SPEED_FILE, {})
    d[kind] = (d.get(kind, []) + [[round(audio_s, 2), round(wall_s, 2)]])[-60:]
    jsave(SPEED_FILE, d)


def synth(text, ref_wav, ref_text):
    """用参考音的声音念 text。"""
    with GPU:
        m = tts_model(); t0 = time.time()
        if BACKEND == "mlx":
            try:
                res = list(m.generate(text=text, ref_audio=str(ref_wav), ref_text=ref_text, lang_code="chinese"))
            except TypeError:   # 老版本 mlx-audio 的参数名
                res = list(m.generate(text=text, ref_audio=str(ref_wav), ref_text=ref_text, language="Chinese"))
            sr = res[0].sample_rate
            a = np.concatenate([np.array(r.audio, dtype=np.float32) for r in res])
        else:
            wavs, sr = m.generate_voice_clone(text=text, language="Chinese", ref_audio=str(ref_wav), ref_text=ref_text)
            a = to_np(wavs[0]); sr = int(sr)
        wall = time.time() - t0
    log_speed("tts", len(a) / sr, wall)
    return trim(a, sr), sr


def transcribe(path, prompt="以下是普通话的句子，夹杂少量英文单词。", segments=False):
    d = model_dir(ASR_REPO)
    if not d:
        raise RuntimeError("还没有下载听写模型，先在第 1 步点「下载模型」")
    with GPU:
        t0 = time.time()
        if BACKEND == "mlx":
            import mlx_whisper
            r = mlx_whisper.transcribe(str(path), path_or_hf_repo=str(d), language="zh",
                                       initial_prompt=prompt, condition_on_previous_text=False)
        else:
            r = _hf_transcribe(path, d, prompt, segments)
        log_speed("asr", sf.info(str(path)).duration, time.time() - t0)
    return r if segments else r["text"].strip()


_asr = None


def _hf_transcribe(path, d, prompt, segments):
    """Windows：用 transformers 跑 Whisper。返回和 mlx_whisper 一样的格式（text、segments）。
    要分段时间（自由发挥找参考片段）：不加提示词、不切块，按 Whisper 自己的分段；只要文字：加提示词（偏向简体、普通话）。"""
    global _asr
    import torch
    if _asr is None:
        from transformers import pipeline
        _asr = pipeline("automatic-speech-recognition", model=str(d), torch_dtype=torch.float16, device="cuda:0")
    tmp = Path(tempfile.mkstemp(suffix=".wav")[1]); ff(path, tmp, "anull", sr=16000, ch=1)
    a, _ = sf.read(str(tmp), dtype="float32"); tmp.unlink()
    dur = len(a) / 16000; audio = {"raw": a, "sampling_rate": 16000}
    kw = dict(language="zh", task="transcribe")
    if segments:
        out = _asr(audio, return_timestamps=True, generate_kwargs=kw)
    else:
        extra = dict(chunk_length_s=30) if dur > 30 else {}
        try:
            out = _asr(audio, generate_kwargs=dict(kw, prompt_ids=torch.tensor(_asr.tokenizer.get_prompt_ids(prompt)).to("cuda:0")), **extra)
        except Exception:       # 有的版本不支持提示词，去掉再来
            out = _asr(audio, generate_kwargs=kw, **extra)
    text = out["text"].strip()
    if text.startswith(prompt):
        text = text[len(prompt):].strip()
    segs = [dict(start=c["timestamp"][0] or 0.0, end=c["timestamp"][1] or dur, text=c["text"]) for c in out.get("chunks", [])]
    return dict(text=text, segments=segs)


def env_status():
    info = system_info(); mem = info.get("ram_gb", 0)
    free = shutil.disk_usage(ROOT).free / 2**30
    tts, asr = model_dir(TTS_REPO), model_dir(ASR_REPO)
    chip = info["gpu"] if BACKEND == "cuda" else info.get("cpu") or info["machine"]
    return [
        dict(name="芯片 / 显卡", ok=info["backend"] is not None, value=chip, tip=info["verdict"]),
        dict(name="内存", ok=mem >= 15, warn=8 <= mem < 15, value=f"{mem:.0f} GB", tip="16 GB 以上比较顺；8 GB 也能跑，但会慢"),
        dict(name="剩余空间", ok=free >= 8, value=f"{free:.0f} GB", tip="模型约 6 GB，至少留 8 GB"),
        dict(name="ffmpeg", ok=bool(FF), value="已就绪" if FF else "没找到", tip="重新双击「1_安装」"),
        dict(name="克隆模型 Qwen3-TTS 1.7B", ok=bool(tts), value="已下载" if tts else "未下载", tip="点「下载模型」"),
        dict(name="听写模型 Whisper", ok=bool(asr), value="已下载" if asr else "未下载", tip="点「下载模型」"),
    ]


# ───────────────────────── 电脑配置和速度估算 ─────────────────────────
def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15).stdout.strip()
    except Exception:
        return ""


_sysinfo = None


def system_info():
    """读这台电脑的系统、芯片、内存、显卡。只在本机读，不上传。"""
    global _sysinfo
    if _sysinfo is None:
        _sysinfo = _read_system()
    return _sysinfo


def _read_system():
    import platform
    sysname = platform.system(); info = dict(system=sysname, machine=platform.machine())
    if sysname == "Darwin":
        info.update(os="macOS " + platform.mac_ver()[0], cpu=_run(["sysctl", "-n", "machdep.cpu.brand_string"]),
                    ram_gb=round(int(_run(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30))
        gpu = re.search(r"Total Number of Cores:\s*(\d+)", _run(["system_profiler", "SPDisplaysDataType"]))
        info["gpu"] = f"{info['cpu']} 内置显卡 {gpu[1]} 核" if gpu else info["cpu"] + " 内置显卡"
    else:
        cpu = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]) if sysname == "Windows" else ""
        info.update(os=f"{sysname} {platform.release()} ({platform.version()})", cpu=cpu or platform.processor())
        if sysname == "Windows":
            import ctypes

            class M(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong)] + \
                           [(f"x{i}", ctypes.c_ulonglong) for i in range(6)]
            m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            info["ram_gb"] = round(m.total / 2**30)
        else:
            mt = re.search(r"MemTotal:\s*(\d+)", Path("/proc/meminfo").read_text()) if Path("/proc/meminfo").exists() else None
            info["ram_gb"] = round(int(mt[1]) / 2**20) if mt else 0
        smi = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
        if smi:
            name, vram, drv = [x.strip() for x in smi.splitlines()[0].split(",")]
            info.update(gpu=name, vram_gb=round(int(float(vram)) / 1024), nvidia_driver=drv)
        else:
            info["gpu"] = "没有找到 NVIDIA 显卡"
    info["backend"], info["verdict"] = backend_verdict(info)
    return info


def backend_verdict(info):
    """能不能跑、用哪套引擎。"""
    if info["system"] == "Darwin":
        if info["machine"] != "arm64":
            return None, "Intel 芯片的 Mac 跑不了（需要 M1 及以后的 Apple 芯片）"
        if info.get("ram_gb", 0) < 16:
            return "mlx", "能跑，但内存不到 16 GB，会比较慢"
        return "mlx", "能跑（Apple 芯片，用 MLX）"
    if info.get("vram_gb"):
        if info["vram_gb"] < 8:
            return None, f"显存只有 {info['vram_gb']} GB，1.7B 模型放不下（至少 8 GB）"
        return "cuda", "能跑（NVIDIA 显卡，用 CUDA）"
    return None, "没有 NVIDIA 显卡：只用 CPU 太慢（一句要好几分钟），不建议"


# 没有本机实测时用的参考速度：每秒声音要算几秒（念一遍、听写一遍）。
# mac 那行是作者 M3 Max 上的实测；NVIDIA 那几行来自 faster-qwen3-tts 公布的数据（开 CUDA graph），只是估算。
REF_SPEED = [
    dict(match=r"M[3-9] (Max|Ultra)", tts=None, asr=None, src="作者 M3 Max 实测"),
    dict(match=r"M\d (Pro)", tts=None, asr=None, src="按 M3 Max 实测 ×1.6 估算"),
    dict(match=r"M\d", tts=None, asr=None, src="按 M3 Max 实测 ×2.5 估算"),
    dict(match=r"4090|5090|5080", tts=.24, asr=.03, src="faster-qwen3-tts 公布的 RTX 4090 数据估算"),
    dict(match=r"40[6-8]0|50[67]0|30[89]0", tts=.55, asr=.05, src="faster-qwen3-tts 公布的 RTX 4060 数据估算"),
    dict(match=r".", tts=1.0, asr=.1, src="没有可参考的数据，粗略估算"),
]
REF_MAC = dict(tts=.40, asr=.06)       # 作者 M3 Max（40 核显卡、128 GB）12-07 实测：每秒声音念 0.40 秒、听写 0.06 秒


def measured_speed():
    d = jload(SPEED_FILE, {})
    out = {}
    for k in ("tts", "asr"):
        xs = d.get(k, [])[-30:]
        if len(xs) >= 3:
            out[k] = round(sum(w for _, w in xs) / sum(a for a, _ in xs), 3)
    return out


def speed_factors(info=None):
    """每秒声音：念一遍要几秒、听写一遍要几秒。优先用这台电脑的实测，没有就查参考表。"""
    m = measured_speed()
    if "tts" in m and "asr" in m:
        return m["tts"], m["asr"], f"这台电脑实测（最近 {min(30, len(jload(SPEED_FILE, {}).get('tts', [])))} 次）"
    info = info or system_info(); key = info.get("gpu", "") if info["system"] != "Darwin" else info.get("cpu", "")
    for r in REF_SPEED:
        if re.search(r["match"], key):
            tts, asr = r["tts"], r["asr"]
            if tts is None:      # Mac：按 M3 Max 实测缩放
                k = 1.0 if "Max" in r["match"] else 1.6 if "Pro" in r["match"] else 2.5
                tts, asr = REF_MAC["tts"] * k, REF_MAC["asr"] * k
            return tts, asr, r["src"]


def benchmark(n=5):
    """测速：用你的参考音念几句试听句、各听写一遍，记下这台电脑每秒声音要算多久。需要先有一条录音。"""
    c = config(); name = c["ref"] or (auto_refs(1) or [None])[0]
    if not name:
        raise RuntimeError("先录一两条音（或导入一段录音）再测速")
    t0 = time.time(); tts_model(); load = time.time() - t0
    rows = []
    for i in range(n):
        line = pool_line(i)
        a, sr = synth(say_text(line), *ref_files(name))
        tmp = Path(tempfile.mkstemp(suffix=".wav")[1]); sf.write(tmp, a, sr)
        d = jload(SPEED_FILE, {})
        tts_w = d["tts"][-1][1]; t1 = time.time(); transcribe(tmp); asr_w = time.time() - t1; tmp.unlink()
        rows.append(dict(chars=count_chars(line), audio=round(len(a) / sr, 2), tts=round(tts_w, 2), asr=round(asr_w, 2)))
        report(100 * (i + 1) / n, f"测速 {i + 1}/{n}：{rows[-1]['audio']} 秒的声音，念 {rows[-1]['tts']} 秒，听写 {rows[-1]['asr']} 秒")
    A = sum(r["audio"] for r in rows)
    return dict(system=system_info(), load_s=round(load, 1), rows=rows,
                tts_per_audio_s=round(sum(r["tts"] for r in rows) / A, 3), asr_per_audio_s=round(sum(r["asr"] for r in rows) / A, 3),
                estimate_1min=estimate(minutes=1))


def estimate(chars=None, minutes=None, cpm=None, takes=None, info=None):
    """估算配一段音要多久：字数（或成品分钟数）→ 每句念几遍 × (念 + 听写)。每句默认念 3 遍，提前达标会停在 2 遍，平均按 2.6 遍算。"""
    c = config(); cpm = cpm or c["cpm"]; takes = takes or c["takes_per_line"]
    audio = minutes * 60 if minutes else chars / cpm * 60
    tts, asr, src = speed_factors(info)
    avg_takes = min(takes, 2 + .6 * (takes > 2))
    secs = audio * avg_takes * (tts + asr)
    return dict(audio_min=round(audio / 60, 2), est_min=round(secs / 60, 1), tts=round(tts, 3), asr=round(asr, 3),
                per_min=round(60 * avg_takes * (tts + asr) / 60, 1), source=src)


# ───────────────────────── 第 2 步：录音 ─────────────────────────
# 编号：N1 = 底噪；P3_2 = 严肃稿第 3 条第 2 遍；S1_1 = 口语稿；F2 = 自由发挥第 2 题；U1 = 导入的录音
NAME_RE = r"N1|[PS](?:[1-9]|10)_[1-3]|F(?:[1-9]|10)"
TAKES_FILE = REC / "takes.json"
takes = {}
_asr_queue, _asr_event = [], threading.Event()


def scripts():
    return jload(SCRIPTS_FILE, {})


def save_scripts(new):
    old = scripts()
    for g in ("严肃稿", "口语稿", "自由发挥"):
        items = [str(x).strip() for x in new.get(g, {}).get("items", []) if str(x).strip()]
        if not 1 <= len(items) <= 10:
            raise RuntimeError(f"{g} 要有 1 到 10 条")
        old[g]["items"] = items
    jsave(SCRIPTS_FILE, old)
    return old


def item_text(name):
    """录音编号 → 当时念的稿子（P、S）或问题（F）。"""
    g = GROUPS.get(name[0]); m = re.match(r"^[PSF](\d+)", name)
    items = scripts().get(g, {}).get("items", []) if g else []
    k = int(m[1]) - 1 if m else -1
    return items[k] if 0 <= k < len(items) else None


def load_takes():
    takes.clear(); takes.update(jload(TAKES_FILE, {}))
    for t in takes.values():
        if (t.get("asr") or {}).get("status") == "pending":
            t["asr"] = {"status": "unknown"}


def analyze(path, kind):
    y, sr = read_mono(path)
    db, _ = frames_db(y, sr, .05)
    peak = float(20 * np.log10(np.abs(y).max() + 1e-6))
    floor = float(np.percentile(db, 10)); speech = float(np.percentile(db, 90))
    w = []
    if kind == "N":
        if speech > -45:
            w.append("房间偏吵：关掉风扇、空调，关上门窗再录")
        return dict(duration=round(len(y) / sr, 2), peak_db=round(peak, 1), floor_db=round(float(np.median(db)), 1), warnings=w)
    if peak > -0.5:
        w.append("有爆音，离麦克风远一点再录")
    elif peak < -26:
        w.append("声音偏小，靠近一点再录")
    if floor > -42 or speech - floor < 22:
        w.append("底噪偏大，关掉风扇和空调，或换个安静的地方")
    if len(y) / sr < (25 if kind == "F" else 5):
        w.append("这条偏短，可以再多说一点")
    return dict(duration=round(len(y) / sr, 2), peak_db=round(peak, 1), floor_db=round(floor, 1), warnings=w)


def save_take(name, body, filename=""):
    REC.mkdir(parents=True, exist_ok=True); (REC / "_旧").mkdir(exist_ok=True)
    imported = name.startswith("U")
    tmp = REC / f".{name}.incoming{Path(filename).suffix.lower() or '.wav'}"
    tmp.write_bytes(body)
    target = REC / f"{name}.wav"
    try:
        if imported:      # 任意格式（m4a、mp3、wav…）都先转成 48 kHz 单声道 wav
            conv = REC / f".{name}.conv.wav"; ff(tmp, conv, "anull", sr=48000, ch=1); tmp.unlink(); tmp = conv
        stats = analyze(tmp, name[0])
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"读不了这段音频：{e}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if target.exists():
        shutil.move(target, REC / "_旧" / f"{name}_{stamp}.wav")
    tmp.replace(target)
    for f in (REF / "候选" / f"{name}.wav", REF / "候选" / f"{name}.txt"):   # 重录以后，旧的参考音候选作废
        f.unlink(missing_ok=True)
    with LOCK:
        takes[name] = dict(stats, stamp=stamp, kind=name[0], text=None if name[0] in "FN" or imported else item_text(name),
                           question=item_text(name) if name[0] == "F" else None, filename=filename,
                           asr=dict(status="pending") if name[0] != "N" else dict(status="none"))
        jsave(TAKES_FILE, takes)
        res = dict(takes[name])
    if name[0] != "N":
        _asr_queue.append((name, stamp)); _asr_event.set()
    return res


def best_window(segs, lo=7.0, hi=14.0, aim=10.0):
    """自由发挥的录音很长：在 Whisper 分好的句子里找一段连着的、7 到 14 秒、最接近 10 秒的，当参考音候选。"""
    best = None
    for i in range(len(segs)):
        for j in range(i, len(segs)):
            dur = segs[j]["end"] - segs[i]["start"]
            if dur > hi:
                break
            if dur >= lo and (best is None or abs(dur - aim) < abs(best[2] - aim)):
                best = (i, j, dur)
    return best


def cut_free(name, res):
    segs = [s for s in res.get("segments", []) if s["text"].strip()]
    w = best_window(segs)
    if not w:
        return None
    i, j, _ = w
    a, sr = read_mono(REC / f"{name}.wav")
    s, e = max(0, int((segs[i]["start"] - .1) * sr)), min(len(a), int((segs[j]["end"] + .25) * sr))
    d = REC / "片段"; d.mkdir(exist_ok=True)
    sf.write(d / f"{name}.wav", a[s:e], sr, subtype="PCM_24")
    return "".join(x["text"].strip() for x in segs[i: j + 1])


def asr_worker():
    """录完一条，后台用 Whisper 听一遍：照稿念的对一对有没有念错；自由发挥的找出一段能当参考音的。"""
    while True:
        _asr_event.wait(); _asr_event.clear()
        while _asr_queue:
            name, stamp = _asr_queue.pop(0)
            extra = {}
            try:
                if name[0] == "F":
                    res = transcribe(REC / f"{name}.wav", "以下是普通话的口语。", segments=True)
                    seg_text = cut_free(name, res)
                    asr = dict(status="done", text=res["text"].strip(), ratio=None, diffs=[])
                    extra = dict(text=seg_text, segment=bool(seg_text))
                else:
                    heard = transcribe(REC / f"{name}.wav", "以下是普通话的句子。")
                    want = takes.get(name, {}).get("text")
                    if want:
                        a, b = norm(want), norm(heard)
                        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
                        diffs = [dict(want=a[i1:i2], heard=b[j1:j2]) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
                        asr = dict(status="done", text=heard, ratio=round(sm.ratio(), 3), diffs=diffs)
                    else:     # 导入的录音没有稿子：用听写结果当稿子（选参考音时可以改）
                        asr = dict(status="done", text=heard, ratio=None, diffs=[]); extra = dict(text=heard)
            except Exception as e:
                asr = dict(status="error", error=str(e)[:200])
            with LOCK:
                if name in takes and takes[name].get("stamp") == stamp:
                    takes[name].update(extra, asr=asr); jsave(TAKES_FILE, takes)


def start_asr_worker():
    load_takes()
    threading.Thread(target=asr_worker, daemon=True).start()


# ───────────────────────── 配置（盲选的结果，之后一直沿用） ─────────────────────────
# 语速一律按「每分钟多少字」算（不算句间停顿）。作者原声约 319 字/分，正片多在 330–340，慢一点的教程 300–315。
ROUND1_CPM = [300, 330, 360]      # 第一轮的三档
STEP_CPM = 10                     # 第二轮「太快 / 太慢」每一步挪多少字

DEFAULT_CONFIG = dict(ref=None, ref2=None, cpm=330, timbre=WARM, base=[], takes_per_line=3, dereverb=True,
                      pauses=dict(sentence=.5, paragraph=1.0, longest=.45, keep=.30, roomtone=False), history=[])


def config():
    c = json.loads(json.dumps(DEFAULT_CONFIG)); saved = jload(CONFIG_FILE, {})
    c.update({k: v for k, v in saved.items() if k != "pauses"}); c["pauses"].update(saved.get("pauses", {}))
    return c


def save_config(c, note=None):
    if note:
        c.setdefault("history", []).append(dict(time=time.strftime("%Y-%m-%d %H:%M"), note=note))
    jsave(CONFIG_FILE, c)
    return c


def update_settings(new):
    """网页或命令行改停顿、每句念几遍、默认音色、目标语速（字/分）。"""
    c = config()
    for k in ("sentence", "paragraph", "longest", "keep"):
        if k in new.get("pauses", {}):
            c["pauses"][k] = max(0.0, min(3.0, float(new["pauses"][k])))
    if "roomtone" in new.get("pauses", {}):
        c["pauses"]["roomtone"] = bool(new["pauses"]["roomtone"])
    if "takes_per_line" in new:
        c["takes_per_line"] = max(1, min(8, int(new["takes_per_line"])))
    if new.get("timbre") in PRESETS:
        c["timbre"] = new["timbre"]
    note = None
    if "dereverb" in new and bool(new["dereverb"]) != bool(c.get("dereverb", True)):
        c["dereverb"] = bool(new["dereverb"])
        note = "参考音去混响：" + ("开" if c["dereverb"] else "关") + "（参考音会重新处理）"
    if new.get("cpm"):
        c["cpm"] = max(240, min(420, int(new["cpm"]))); note = (note + "；" if note else "") + f"语速手动改成 {c['cpm']} 字/分"
    return save_config(c, note)


def timbre_label(k):
    return {WARM: "磁性加强", CLEAN: "净化", PLAIN: "原声"}.get(k, PRESETS[k]["label"])


# ───────────────────────── 参考音 ─────────────────────────
def ref_text(name):
    """参考文本：照稿念、而且和稿子对得上，就用稿子；对不上（念错、改了词），就用听写出来的字。"""
    t = takes.get(name, {}); asr = t.get("asr") or {}
    if t.get("manual") or asr.get("ratio") is None or asr["ratio"] >= .9:
        return t.get("text") or asr.get("text") or ""
    return asr.get("text") or t.get("text") or ""


def source_wav(name):
    return REC / "片段" / f"{name}.wav" if name[0] == "F" else REC / f"{name}.wav"


def candidates():
    """能当参考音的录音，按质量排序：听写和稿子对得上、没有爆音和底噪问题、长度合适。"""
    out = []
    for name, t in takes.items():
        if name[0] == "N" or not source_wav(name).exists() or not t.get("text"):
            continue
        ratio = (t.get("asr") or {}).get("ratio")
        score = (ratio if ratio is not None else .93) - .08 * len(t.get("warnings", []))
        dur = t["duration"] if name[0] != "F" else 10
        if not 5 <= dur <= 21:
            score -= .5
        out.append(dict(name=name, score=round(score, 3), ratio=ratio, duration=t["duration"], warnings=t.get("warnings", []),
                        text=ref_text(name), group=GROUPS[name[0]]))
    return sorted(out, key=lambda x: -x["score"])


def auto_refs(n=3):
    """第一轮用哪几条当参考音：严肃稿、口语稿、自由发挥（和导入的）各取最好的一条，不够再补最好的。"""
    cs = [c for c in candidates() if c["score"] > .5]
    out = []
    for g in "PSFU":
        hit = next((c["name"] for c in cs if c["name"][0] == g), None)
        if hit and len(out) < n:
            out.append(hit)
    for c in cs:
        if len(out) >= n:
            break
        if c["name"] not in out:
            out.append(c["name"])
    return out


def dereverb(a, sr, taps=14, delay=3, iterations=4):
    """去混响（WPE，加权预测误差）：用前面几帧预测“房间回声”那一部分，再从当前帧里减掉，字尾拖着的回声就短了。
    只去回声，不压底噪，不改音色。参数和作者 11-03 第一次克隆时盲听选中的版本一样（48 kHz 下窗长 1024、步长 256）。"""
    from scipy.signal import stft, istft
    size = 1 << int(round(np.log2(sr * 1024 / 48000))); shift = size // 4
    _, _, Y = stft(a, sr, window="hann", nperseg=size, noverlap=size - shift)
    Y = Y.astype(np.complex64)                                  # (频点 F, 帧 T)
    F, T = Y.shape
    X = np.zeros((F, T, taps), np.complex64)                    # 第 k 列 = 往前数 delay+k 帧
    for k in range(taps):
        s = delay + k
        if s < T:
            X[:, s:, k] = Y[:, :T - s]
    Z = Y
    for _ in range(iterations):
        lam = np.abs(Z) ** 2
        lam = np.maximum(lam, 1e-6 * lam.mean() + 1e-12)        # 安静的帧别除以零
        Xw = X / lam[..., None]
        R = np.einsum("ftk,ftj->fkj", Xw, X.conj())
        P = np.einsum("ftk,ft->fk", Xw, Y.conj())
        R += (1e-6 * np.trace(R, axis1=1, axis2=2).real / taps)[:, None, None] * np.eye(taps, dtype=np.complex64)
        G = np.linalg.solve(R, P[..., None])[..., 0]
        Z = Y - np.einsum("fk,ftk->ft", G.conj(), X)
    _, z = istft(Z, sr, window="hann", nperseg=size, noverlap=size - shift)
    z = np.real(z[:len(a)]).astype(np.float32)
    return np.pad(z, (0, len(a) - len(z)))


PREP_FILE = REF / "候选" / "处理.json"       # 每条参考音做过哪些处理；处理方式变了就重做


def prep_done(name):
    return jload(PREP_FILE, {}).get(name) == dict(dereverb=bool(config().get("dereverb", True)))


def prep_ref(name):
    """录音 → 参考音：切掉头尾静音，去混响（默认开），去掉 70 Hz 以下的低频，音量拉到统一水平，存成 24 kHz 单声道。"""
    dst = REF / "候选" / f"{name}.wav"
    a, sr = read_mono(source_wav(name))
    db, hop = frames_db(a, sr)
    on = np.where(db > max(db.max() - 40, -55))[0]
    if len(on):
        a = a[max(0, on[0] * hop - int(.12 * sr)): min(len(a), (on[-1] + 1) * hop + int(.25 * sr))]
    if len(a) / sr > 21:
        raise RuntimeError(f"{name} 有 {len(a) / sr:.0f} 秒，参考音最好 6 到 15 秒。先剪短再导入。")
    dr = bool(config().get("dereverb", True))
    if dr:
        a = dereverb(a, sr)
    db2, hop2 = frames_db(a, sr)
    speech = np.concatenate([a[i * hop2:(i + 1) * hop2] for i in np.where(db2 > db2.max() - 30)[0]])
    a = a * min(10 ** (-20 / 20) / (np.sqrt(np.mean(speech ** 2)) + 1e-9), 10 ** (-1 / 20) / (np.abs(a).max() + 1e-9))
    tmp = Path(tempfile.mkstemp(suffix=".wav")[1]); sf.write(tmp, a, sr, subtype="PCM_24")
    dst.parent.mkdir(parents=True, exist_ok=True)
    ff(tmp, dst, "highpass=f=70", sr=24000, ch=1); tmp.unlink()
    (REF / "候选" / f"{name}.txt").write_text(ref_text(name), "utf-8")
    done = jload(PREP_FILE, {}); done[name] = dict(dereverb=dr); jsave(PREP_FILE, done)
    return dst


def ref_files(name):
    wav, txt = REF / "候选" / f"{name}.wav", REF / "候选" / f"{name}.txt"
    if not wav.exists() or not txt.exists() or not prep_done(name):
        prep_ref(name)
    return wav, txt.read_text("utf-8").strip()


def set_ref_text(name, text):
    """参考文本必须和参考音一字不差。听写或稿子不对时，在网页上改。"""
    if name not in takes or not text.strip():
        raise RuntimeError("找不到这条录音，或者文字是空的")
    with LOCK:
        takes[name].update(text=text.strip(), manual=True); jsave(TAKES_FILE, takes)
    (REF / "候选").mkdir(parents=True, exist_ok=True)
    (REF / "候选" / f"{name}.txt").write_text(text.strip(), "utf-8")
    return {"ok": True}


_ref_cpm = {}


def ref_cpm(name):
    """参考音本身每分钟多少字（压掉长停顿以后算）。"""
    wav, txt = ref_files(name)
    key = (name, wav.stat().st_mtime, txt)
    if key not in _ref_cpm:
        a, sr = read_mono(wav)
        _ref_cpm[key] = round(count_chars(txt) / (len(tighten(trim(a, sr), sr)) / sr) * 60)
    return _ref_cpm[key]


CAL_FILE = REF / "候选" / "语速校准.json"


def ref_gain(name):
    """模型跟着参考音说话，但不是一比一：有的参考音克隆出来会比原声快不少。这里记着每条参考音实测的倍数，自动校准。"""
    wav, _ = ref_files(name)
    x = jload(CAL_FILE, {}).get(name)
    return x["g"] if x and x.get("mtime") == wav.stat().st_mtime else 1.0


def learn_gain(name, tempo, measured):
    wav, _ = ref_files(name)
    g_new = measured / (ref_cpm(name) * tempo)
    cal = jload(CAL_FILE, {}); x = cal.get(name)
    g = g_new if not x or x.get("mtime") != wav.stat().st_mtime else .5 * x["g"] + .5 * g_new
    cal[name] = dict(mtime=wav.stat().st_mtime, g=round(g, 4), n=(x or {}).get("n", 0) + 1)
    jsave(CAL_FILE, cal)


def tempo_for(name, cpm):
    """想要每分钟 cpm 个字，参考音该加快（或放慢）多少倍（已按这条参考音的实测结果校准）。"""
    return round(max(.75, min(1.3, cpm / (ref_cpm(name) * ref_gain(name)))), 3)


def speed_ref(name, speed):
    """参考音按倍数变速（atempo，音高不变）。想让配音快一点，就给模型一条快一点的参考音；成品不拉伸，拉伸会出电音。"""
    wav, _ = ref_files(name)
    if abs(speed - 1) < 1e-6:
        return wav
    f = REF / "变速" / f"{name}_x{speed:.3f}.wav"
    if not f.exists() or f.stat().st_mtime < wav.stat().st_mtime:
        f.parent.mkdir(parents=True, exist_ok=True)
        ff(wav, f, f"atempo={speed}", sr=24000, ch=1)
    return f


def pool_line(i=0, custom=""):
    pool = scripts().get("试听句", []) or ["这句话不是我念的，是我的电脑学着我的声音念出来的。你能听出来吗？"]
    return custom.strip() or pool[i % len(pool)]


def dry_clip(text, name, cpm, tries=3):
    """克隆一条干声：参考音变速 → 克隆 → 压停顿 → 量语速。差了 5% 以上，按实测校准参考音的变速，再念一遍（最多 tries 遍）。
    返回临时文件、实测语速（字/分）和实际用的变速倍数。"""
    _, txt = ref_files(name); say = say_text(text); best = None
    for _ in range(tries):
        tempo = tempo_for(name, cpm)
        a, sr = synth(say, speed_ref(name, tempo), txt)
        tk = smooth_ends(tighten(a, sr), sr)
        rate = round(count_chars(say) / (len(tk) / sr) * 60)
        learn_gain(name, tempo, rate)
        if best is None or abs(rate - cpm) < abs(best[2] - cpm):
            best = (tk, sr, rate, tempo)
        if abs(rate - cpm) <= .05 * cpm:
            break
    tk, sr, rate, tempo = best
    dry = Path(tempfile.mkstemp(suffix=".wav")[1]); sf.write(dry, tk, sr)
    return dry, rate, tempo


def describe(x):
    return f"参考音 {x['ref']}（{GROUPS[x['ref'][0]]}）· 目标 {x['cpm']} 字/分 · {timbre_label(x['timbre'])}"


# ───────────────────────── 第 3 步：第一轮 12 条 ─────────────────────────
# 每条参考音配 4 种：慢档 + 去低频去高频、中档不处理、中档 + 去低频去高频、快档 + 去低频去高频
ROUND1_VARIANTS = [(ROUND1_CPM[0], CLEAN), (ROUND1_CPM[1], PLAIN), (ROUND1_CPM[1], CLEAN), (ROUND1_CPM[2], CLEAN)]


def job_round1(names=None, text=""):
    names = [n for n in (names or auto_refs()) if n in takes][:3]
    if not names:
        raise RuntimeError("还没有能用的录音。先录几条，等听写核对完再来")
    line = pool_line(0, text); d = REF / "第一轮"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    combos = [(r, s, t) for r in names for s, t in ROUND1_VARIANTS]
    nums = list(range(1, len(combos) + 1)); random.shuffle(nums)
    jobs = sorted({(r, s) for r, s, _ in combos}, key=lambda x: (names.index(x[0]), x[1]))
    items = []
    for k, (r, s) in enumerate(jobs):
        report(100 * k / len(jobs), f"第一轮：参考音 {r}（{GROUPS[r[0]]}）、目标 {s} 字/分（{k + 1}/{len(jobs)}）")
        dry, rate, tempo = dry_clip(line, r, s)
        for t in [t for rr, ss, t in combos if rr == r and ss == s]:
            num = nums[combos.index((r, s, t))]
            f = d / f"{num:02d}.wav"; render_timbre(dry, f, t)
            items.append(dict(label=str(num), file=rel(f), ref=r, cpm=s, tempo=tempo, timbre=t, rate=rate))
        dry.unlink()
    items.sort(key=lambda x: int(x["label"]))
    jsave(d / "答案.json", dict(line=line, items=items))
    return dict(line=line, n=len(items))


def pick_round1(labels):
    """你选出喜欢的 1 到 2 条 → 揭晓 → 作为第二轮的基准。"""
    ans = jload(REF / "第一轮" / "答案.json", None)
    if not ans:
        raise RuntimeError("还没做第一轮")
    by = {x["label"]: x for x in ans["items"]}
    chosen = [by[l] for l in dict.fromkeys(labels) if l in by][:2]      # 先点的那条当主参考音
    if not chosen:
        raise RuntimeError("至少选一条")
    c = config(); first = chosen[0]
    c.update(ref=first["ref"], ref2=next((x["ref"] for x in chosen[1:] if x["ref"] != first["ref"]), None),
             cpm=first["cpm"], timbre=first["timbre"],
             base=[{k: x[k] for k in ("ref", "cpm", "timbre", "rate")} for x in chosen])
    save_config(c, "第一轮选中：" + "；".join(describe(x) for x in chosen))
    ans["chosen"] = [x["label"] for x in chosen]; jsave(REF / "第一轮" / "答案.json", ans)
    return dict(items=ans["items"], chosen=ans["chosen"], config=c)


# ───────────────────────── 第 4 步：第二轮（按感觉微调，可以一直来） ─────────────────────────
FEEL = {
    "slower": r"太快|慢一点|慢点|放慢|稳一点|沉稳",
    "faster": r"太慢|快一点|快点|加快|拖|轻快",
    "warmer": r"暖|厚|磁性|低沉|温柔|沉",
    "brighter": r"亮|清楚|清晰|冷|干净|薄|年轻",
}


def parse_feel(chips, text):
    s = " ".join(chips or []) + " " + (text or "")
    f = {k: bool(re.search(p, s)) for k, p in FEEL.items()}
    if f["slower"] and f["faster"]:
        f["slower"] = f["faster"] = False
    if f["warmer"] and f["brighter"]:
        f["warmer"] = f["brighter"] = False
    return f


def plan_variants(base, feel):
    """以基准为中心，按你的感觉排 5 条：1 条原样当对照，其余沿着你说的方向走一小步、两小步，再试一下第二条参考音。"""
    b = base[0]; r2 = next((x["ref"] for x in base[1:] if x["ref"] != b["ref"]), None)
    d = -1 if feel["slower"] else 1 if feel["faster"] else 0
    w = 1 if feel["warmer"] else -1 if feel["brighter"] else 0
    wi = WARMTH.index(b["timbre"]) if b["timbre"] in WARMTH else 1
    tim = lambda k: WARMTH[max(0, min(len(WARMTH) - 1, wi + k))]  # noqa: E731
    sp = lambda k: int(max(240, min(420, b["cpm"] + k * STEP_CPM)))  # noqa: E731
    plan = [(b["ref"], b["cpm"], b["timbre"])]                                    # 对照：原来那条
    if d or w:
        plan += [(b["ref"], sp(d), tim(w)), (b["ref"], sp(2 * d), tim(w)), (b["ref"], sp(d), tim(2 * w))]
    else:      # 没说方向：快慢、冷暖各试一步
        plan += [(b["ref"], sp(-1), b["timbre"]), (b["ref"], sp(1), b["timbre"]), (b["ref"], b["cpm"], tim(1 if wi < len(WARMTH) - 1 else -1))]
    plan.append((r2, sp(d), tim(w)) if r2 else (b["ref"], b["cpm"], tim(-1 if w >= 0 else 1)))
    out = []
    for p in plan:     # 去重：撞车的话，语速再挪半步
        q = p
        while q in out:
            q = (q[0], q[1] + STEP_CPM // 2, q[2])
        out.append(q)
    return out[:5]


def job_round2(chips=None, text="", line=""):
    c = config()
    if not c["base"]:
        if not c["ref"]:
            raise RuntimeError("先做第一轮，选出喜欢的 1 到 2 条")
        c["base"] = [dict(ref=c["ref"], cpm=c["cpm"], timbre=c["timbre"])]
    feel = parse_feel(chips, text)
    plan = plan_variants(c["base"], feel)
    rounds = jload(REF / "第二轮" / "历史.json", [])
    say = pool_line(len(rounds) + 1, line)
    d = REF / "第二轮" / f"第{len(rounds) + 1}次"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    order = plan[:]; random.shuffle(order); items, cache = [], {}
    for i, (r, s, t) in enumerate(order):
        report(100 * i / len(order), f"第二轮：{GROUPS[r[0]]}参考音、{s} 字/分、{timbre_label(t)}（{i + 1}/{len(order)}）")
        if (r, s) not in cache:
            cache[(r, s)] = dry_clip(say, r, s)
        dry, rate, tempo = cache[(r, s)]
        f = d / f"{'甲乙丙丁戊'[i]}.wav"; render_timbre(dry, f, t)
        items.append(dict(label="甲乙丙丁戊"[i], file=rel(f), ref=r, cpm=s, tempo=tempo, timbre=t, rate=rate, control=(r, s, t) == plan[0]))
    for dry, _, _ in cache.values():
        dry.unlink()
    ans = dict(line=say, feel=feel, chips=chips or [], text=text, items=items, dir=rel(d))
    rounds.append(ans); jsave(REF / "第二轮" / "历史.json", rounds)
    return dict(line=say, n=len(items))


def pick_round2(label):
    """选定一条：它就是以后所有配音的基准（参考音、语速、音色都记下来）。"""
    rounds = jload(REF / "第二轮" / "历史.json", [])
    if not rounds:
        raise RuntimeError("还没做第二轮")
    ans = rounds[-1]; x = next((i for i in ans["items"] if i["label"] == label), None)
    if not x:
        raise RuntimeError("没有这一条")
    c = config(); old_ref = c["ref"]
    c.update(ref=x["ref"], cpm=x["cpm"], timbre=x["timbre"],
                           base=[{k: x[k] for k in ("ref", "cpm", "timbre", "rate")}] + [b for b in c["base"] if b["ref"] != x["ref"]][:1])
    if c["ref2"] == x["ref"]:          # 选中的是备选参考音：两条互换，原来的主参考音变成备选
        c["ref2"] = old_ref if old_ref != x["ref"] else None
    save_config(c, "第二轮选定：" + describe(x) + ("（就是原来那条）" if x.get("control") else ""))
    ans["chosen"] = label; jsave(REF / "第二轮" / "历史.json", rounds)
    return dict(items=ans["items"], chosen=label, config=c)


def discard_round2():
    """丢掉第二轮最新一批未选中的试听，不影响当前基准。"""
    hist = REF / "第二轮" / "历史.json"
    rounds = jload(hist, [])
    if not rounds or rounds[-1].get("chosen"):
        return round_state()
    ans = rounds.pop()
    d = (ROOT / ans["dir"]).resolve() if ans.get("dir") else None
    if d and (REF / "第二轮").resolve() in d.parents:
        shutil.rmtree(d, ignore_errors=True)
    if rounds:
        jsave(hist, rounds)
    else:
        hist.unlink(missing_ok=True)
    return round_state()


def round_state():
    """给网页：第一轮没选之前不发答案；第二轮最后一次没选之前也不发。"""
    r1 = jload(REF / "第一轮" / "答案.json", None)
    if r1 and not r1.get("chosen"):
        r1 = dict(line=r1["line"], items=[dict(label=x["label"], file=x["file"]) for x in r1["items"]])
    hist = jload(REF / "第二轮" / "历史.json", [])
    last = hist[-1] if hist else None
    if last and not last.get("chosen"):
        last = dict(line=last["line"], feel=last["feel"], chips=last["chips"], text=last["text"],
                    items=[dict(label=x["label"], file=x["file"]) for x in last["items"]])
    return dict(r1=r1, r2=last, r2_count=len(hist))


# ───────────────────────── 挑选规则 ─────────────────────────
CUT_DB = -45


def end_level(a, sr, ms=20):
    """最后 20 毫秒的电平。自然收尾的句子已经降到 -50 dB 以下；还很响，说明模型念到一半停了（切音）。"""
    nz = np.where(np.abs(a) > 1e-4)[0]
    if not len(nz):
        return -120.0
    e = nz[-1] + 1; n = int(sr * ms / 1000)
    return round(float(20 * np.log10(np.sqrt(np.mean(a[max(0, e - n):e] ** 2)) + 1e-9)), 1)


def smooth_ends(a, sr, fin=.004, fout=.03, fcut=.09):
    """头尾各淡一下，去掉咔嗒声；句尾被截断的那遍淡得长一点。"""
    a = a.copy(); nz = np.where(np.abs(a) > 1e-4)[0]
    if not len(nz):
        return a
    e = nz[-1] + 1; n = min(int((fcut if end_level(a, sr) > CUT_DB else fout) * sr), e)
    a[e - n:e] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n))).astype(a.dtype)
    m = min(int(fin * sr), len(a)); a[:m] *= np.linspace(0, 1, m).astype(a.dtype)
    return a


def silences(a, sr, min_len=.12, below=40):
    """句子里面的停顿（比最响的地方低 below dB、长于 0.12 秒），返回每段的长度（秒）。"""
    hop = sr // 100
    if len(a) < hop * 3:
        return []
    fr = np.sqrt((a[: len(a) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-9
    q = 20 * np.log10(fr) < np.percentile(20 * np.log10(fr), 90) - below
    out, i = [], 0
    while i < len(q):
        if q[i]:
            j = i
            while j < len(q) and q[j]:
                j += 1
            if i > 0 and j < len(q) and (j - i) * hop >= min_len * sr:
                out.append(round((j - i) * hop / sr, 2))
            i = j
        else:
            i += 1
    return out


def tighten(a, sr, keep=0.30, longest=0.45):
    """气口：句子里长于 longest 秒的停顿压到 keep 秒。只动静音，字本身不拉伸。"""
    a = a.copy(); hop = sr // 100
    if len(a) < hop * 3:
        return a
    fr = np.sqrt((a[: len(a) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-9
    db = 20 * np.log10(fr); q = db < np.percentile(db, 90) - 40
    out, last, i = [], 0, 0
    while i < len(q):
        if q[i]:
            j = i
            while j < len(q) and q[j]:
                j += 1
            if (j - i) * hop > longest * sr and i > 0 and j < len(q):
                mid = (i + j) // 2 * hop; half = int(keep * sr / 2); fade = int(0.015 * sr)
                seg = a[last: mid - half].copy(); seg[-fade:] *= np.linspace(1, 0, fade)
                out.append(seg); last = mid + half
                a[last: last + fade] *= np.linspace(0, 1, fade)
            i = j
        else:
            i += 1
    out.append(a[last:])
    return np.concatenate(out)


def breath_flag(text, raw, sr):
    """气口检查：拿逗号、顿号的个数和模型真正停下来的次数比。
    逗号不少、句子又长，却一次都没停 → 「一口气没停」；停顿比标点多出好几处 → 「停顿太碎」（词组中间断开）。"""
    commas = len(re.findall(r"[，、；：,;]|：|(?<!\d):(?!\d)", text)); n = len(silences(raw, sr, below=30)); chars = count_chars(text)
    if commas >= 2 and chars >= 20 and n == 0:
        return "一口气没停"
    if n >= commas + 3:
        return "停顿太碎"
    return ""


BANDS = dict(low=(60, 160), core=(300, 3000), high=(5000, 9500))


def band_profile(a, sr):
    """高低频筛查用：低频（60–160 Hz）和高频（5–9.5 kHz）的能量，各自相对中频（300–3000 Hz）差几分贝。"""
    from scipy.signal import welch
    f, p = welch(a, sr, nperseg=2048)
    e = {k: p[(f >= lo) & (f < hi)].mean() + 1e-15 for k, (lo, hi) in BANDS.items()}
    return dict(low=round(float(10 * np.log10(e["low"] / e["core"])), 1), high=round(float(10 * np.log10(e["high"] / e["core"])), 1))


_ref_prof = {}


def spec_flag(prof, ref_name):
    """和参考音比：低频多出 6 dB 以上算「低频偏重」（发嗡），高频多出 6 dB 算「高频偏刺」（呲、电流声），少 8 dB 算偏薄、偏暗。"""
    if ref_name not in _ref_prof:
        a, sr = read_mono(ref_files(ref_name)[0]); _ref_prof[ref_name] = band_profile(a, sr)
    r = _ref_prof[ref_name]; dl, dh = prof["low"] - r["low"], prof["high"] - r["high"]
    flags = []
    if dl > 6: flags.append("低频偏重")
    if dl < -8: flags.append("低频偏薄")
    if dh > 6: flags.append("高频偏刺")
    if dh < -8: flags.append("高频偏暗")
    return "、".join(flags)


def is_cut(x):
    return x.get("end", -120) > CUT_DB


def pick(tk, rate):
    """机器打分挑一遍：听写最准的那几遍里（和最高分差 0.015 以内，不低于 0.9），
    依次排除句尾切音的、高低频异常的、气口不对的，最后挑语速最接近目标的。"""
    top = max(x["acc"] for x in tk)
    pool = [x for x in tk if x["acc"] >= min(top, max(.9, top - .015))]
    if all(is_cut(x) for x in pool):
        pool = [x for x in tk if not is_cut(x) and x["acc"] >= .9] or pool
    key = lambda x: (is_cut(x), bool(x.get("spec")), bool(x.get("breath")), abs(x["cpm"] - rate) if rate else -x["acc"])  # noqa: E731
    return tk.index(min(pool, key=key))


# ───────────────────────── 第 5 步：生成配音 ─────────────────────────
def safe_name(s):
    s = re.sub(r'[\\/:*?"<>|\s]+', "_", (s or "").strip())[:40].strip("._")
    return s or time.strftime("配音_%m%d_%H%M")


# ───────────────────────── 我的音色：把选好的一整套存起来，下次直接加载 ─────────────────────────
VOICES = ROOT / "我的音色"
VOICE_KEYS = ("ref", "ref2", "cpm", "timbre", "takes_per_line", "pauses", "dereverb", "base")


def list_voices():
    out = []
    for d in sorted(VOICES.glob("*/音色.json")):
        v = jload(d, {}); c = v.get("config", {})
        out.append(dict(name=d.parent.name, saved=v.get("saved"), ref=c.get("ref"), cpm=c.get("cpm"),
                        timbre=timbre_label(c["timbre"]) if c.get("timbre") in PRESETS else c.get("timbre"),
                        current=v.get("config", {}).get("ref") == config().get("ref") and v.get("name") == config().get("voice")))
    return out


def save_voice(name):
    """存成「我的音色/名字/」：配置（参考音、语速、音色、停顿、去混响）+ 处理好的参考音和它的文字、语速校准。"""
    c = config()
    if not c.get("ref"):
        raise RuntimeError("还没定下参考音：先做完第一轮（最好也做第二轮）再保存")
    name = safe_name(name)
    d = VOICES / name; d.mkdir(parents=True, exist_ok=True)
    refs = [r for r in {c["ref"], c.get("ref2"), *[b.get("ref") for b in c.get("base", [])]} if r]
    cal, prep = jload(CAL_FILE, {}), jload(PREP_FILE, {})
    for r in refs:
        wav, _ = ref_files(r)
        shutil.copy2(wav, d / f"{r}.wav"); shutil.copy2(wav.with_suffix(".txt"), d / f"{r}.txt")
    jsave(d / "音色.json", dict(name=name, saved=time.strftime("%Y-%m-%d %H:%M"), refs=refs,
                               config={k: c.get(k) for k in VOICE_KEYS},
                               cal={r: cal[r] for r in refs if r in cal}, prep={r: prep[r] for r in refs if r in prep}))
    c["voice"] = name; save_config(c, f"保存为音色「{name}」")
    return dict(ok=True, name=name, path=rel(d))


def load_voice(name):
    """把存好的音色变成当前用的：参考音拷回「我的参考音/候选」，配置换成当时的。"""
    d = VOICES / safe_name(name); v = jload(d / "音色.json", None)
    if not v:
        raise RuntimeError(f"没有叫「{name}」的音色。现有的：" + ("、".join(x["name"] for x in list_voices()) or "（还没有）"))
    (REF / "候选").mkdir(parents=True, exist_ok=True)
    cal, prep = jload(CAL_FILE, {}), jload(PREP_FILE, {})
    for r in v["refs"]:
        dst = REF / "候选" / f"{r}.wav"
        shutil.copy2(d / f"{r}.wav", dst); shutil.copy2(d / f"{r}.txt", dst.with_suffix(".txt"))
        mt = dst.stat().st_mtime
        if r in v.get("cal", {}):
            cal[r] = dict(v["cal"][r], mtime=mt)
        prep[r] = v.get("prep", {}).get(r, dict(dereverb=bool(v["config"].get("dereverb", True))))
    jsave(CAL_FILE, cal); jsave(PREP_FILE, prep)
    c = config(); c.update({k: val for k, val in v["config"].items() if val is not None}); c["voice"] = v["name"]
    save_config(c, f"加载音色「{v['name']}」")
    return dict(ok=True, name=v["name"], config={k: c.get(k) for k in VOICE_KEYS if k != "base"})


def split_text(text, pauses):
    """按段落和句号、问号、感叹号分句；太短的并到下一句，太长的在逗号处再切。"""
    lines = []
    for p in [p.strip() for p in re.split(r"\n\s*\n", text.replace("\r", "")) if p.strip()]:
        sents = [x.strip() for x in re.findall(r"[^。！？!?；;\n]+[。！？!?；;…」”』]*", p) if x.strip()]
        merged = []
        for s in sents:
            if merged and count_chars(merged[-1]) < 6:
                merged[-1] += s
            else:
                merged.append(s)
        for s in merged:
            while count_chars(s) > 60:
                cut = [m.end() for m in re.finditer(r"[，,、：:]", s) if 15 <= count_chars(s[: m.end()]) <= 45]
                if not cut:
                    break
                k = cut[len(cut) // 2]; lines.append(dict(text=s[:k].strip(), pause=pauses["sentence"] * .8)); s = s[k:].strip()
            if s:
                lines.append(dict(text=s, pause=pauses["sentence"]))
        if lines:
            lines[-1]["pause"] = pauses["paragraph"]
    for i, L in enumerate(lines):
        L.update(id=f"L{i + 1:03d}", takes=[], pick=None, forced=False)
    if lines:
        lines[-1]["pause"] = 0
    return lines


def project_dir(name):
    d = (OUT / safe_name(name)).resolve()
    if d.parent != OUT.resolve():
        raise RuntimeError("项目名不合法")
    return d


def line_say(L, rules):
    return L.get("say_manual") or say_text(L["text"], rules)


def gen_line(d, L, n, c, label, rules):
    """一句念 n 遍（已经有一遍听写 ≥ 0.97 而且各项检查都过了，念够 2 遍就提前停），机器挑一遍。"""
    tdir = d / "_每一遍"; tdir.mkdir(parents=True, exist_ok=True)
    L["say"] = line_say(L, rules)
    tempo = tempo_for(c["ref"], c["cpm"])          # 每句开头按最新的校准算一次；念完继续校准
    ref_wav, ref_txt = speed_ref(c["ref"], tempo), ref_files(c["ref"])[1]
    start = len(L["takes"]); P = c["pauses"]
    for t in range(start, start + n):
        if t - start >= 2 and any(x["acc"] >= .97 and not is_cut(x) and not x.get("spec") and not x.get("breath") for x in L["takes"]):
            break
        report(JOB["pct"], f"{label} 第 {t + 1} 遍：{L['text'][:24]}")
        a, sr = synth(L["say"], ref_wav, ref_txt)
        raw = tdir / f"{L['id']}_{t}.wav"; sf.write(raw, a, sr)
        heard = transcribe(raw)
        tk = tighten(a, sr, P["keep"], P["longest"])
        tight = tdir / f"{L['id']}_{t}_压停顿.wav"; sf.write(tight, tk, sr)
        prof = band_profile(tk, sr)
        acc = max(similarity(L["say"], heard), similarity(L["text"], heard))   # 换了同音字时，听写可能写回原字
        L["takes"].append(dict(file=rel(tight), acc=acc, heard=heard, dur=round(len(tk) / sr, 2),
                               cpm=round(count_chars(L["say"]) / (len(tk) / sr) * 60), end=end_level(tk, sr),
                               band=prof, spec=spec_flag(prof, c["ref"]), breath=breath_flag(L["say"], a, sr), tempo=tempo))
        if count_chars(L["say"]) >= 12:
            learn_gain(c["ref"], tempo, L["takes"][-1]["cpm"])
    if not L["forced"] or L["pick"] is None or L["pick"] >= len(L["takes"]):
        L["pick"] = pick(L["takes"], c["cpm"]); L["forced"] = False


def room_tone(n, sr):
    """用录下来的环境底噪填停顿，比纯数字静音自然；没录底噪就用静音。"""
    f = REC / "N1.wav"
    if not f.exists() or n <= 0:
        return np.zeros(max(0, n), np.float32)
    a, r = read_mono(f)
    if r != sr:
        idx = np.arange(0, len(a), r / sr).astype(int); a = a[idx[idx < len(a)]]
    a = a[int(.3 * sr): -int(.3 * sr)] if len(a) > sr else a
    out = np.tile(a, int(np.ceil(n / max(1, len(a)))) + 1)[:n].copy(); k = min(int(.02 * sr), n // 2)
    if k:
        out[:k] *= np.linspace(0, 1, k); out[-k:] *= np.linspace(1, 0, k)
    return out.astype(np.float32)


def stamp(x):
    ms = int(round(x * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def assemble(d, data):
    """把每句选中的那一遍按顺序拼成一条音轨，同时写逐句文件和字幕（字幕用原稿的字）。"""
    parts, srt, t, sr = [], [], 0.0, 24000
    (d / "逐句").mkdir(exist_ok=True)
    fill = data.get("pauses", {}).get("roomtone")
    for L in data["lines"]:
        if L["pick"] is None:
            continue
        a, sr = read_mono(ROOT / L["takes"][L["pick"]]["file"])
        a = smooth_ends(a, sr); sf.write(d / "逐句" / f"{L['id']}.wav", a, sr)
        L["start"], L["stop"] = round(t, 3), round(t + len(a) / sr, 3)
        sub = re.sub(r"[，。！？；、,.!?;…]+$", "", L["text"])
        srt.append(f"{len(srt) + 1}\n{stamp(L['start'])} --> {stamp(L['stop'])}\n{sub}\n")
        gap = int(L["pause"] * sr)
        parts += [a, room_tone(gap, sr) if fill else np.zeros(gap, np.float32)]
        t = L["stop"] + L["pause"]
    if parts:
        sf.write(d / "干声_整条.wav", np.concatenate(parts), sr, subtype="PCM_24")
        (d / "字幕.srt").write_text("\n".join(srt), "utf-8")
    data["duration"] = round(t, 2); data["version"] = data.get("version", 0) + 1
    jsave(d / "项目.json", data)


def summary(data):
    L = [x for x in data["lines"] if x["pick"] is not None]
    ch = lambda x: x["takes"][x["pick"]]  # noqa: E731
    return dict(name=data["name"], lines=len(L), duration=data.get("duration"), cpm=average_cpm(data), target_cpm=data.get("cpm"),
                low=[x["id"] for x in L if ch(x)["acc"] < .9], cut=[x["id"] for x in L if is_cut(ch(x))],
                spec=[x["id"] for x in L if ch(x).get("spec")], breath=[x["id"] for x in L if ch(x).get("breath")])


def need_ref():
    c = config()
    if not c["ref"] or c["ref"] not in takes:
        raise RuntimeError("还没定下参考音，先做第一轮盲选")
    return c


def job_generate(name, text, n=None):
    c = need_ref(); n = n or c["takes_per_line"]
    d = project_dir(name); d.mkdir(parents=True, exist_ok=True)
    lines = split_text(text, c["pauses"])
    if not lines:
        raise RuntimeError("稿子是空的")
    if (d / "项目.json").exists():
        old = d / f"项目_{time.strftime('%Y%m%d_%H%M%S')}.json"; shutil.copy2(d / "项目.json", old)
        print(f"注意：「{d.name}」已经配过一次，这次从头再配，声音文件会换成新的。之前挑的是哪一遍、改过哪些念法，存在 {rel(old)}；"
              "想两份都留着，就换个项目名。", flush=True)
    data = dict(name=d.name, created=time.strftime("%Y-%m-%d %H:%M"), ref=c["ref"], cpm=c["cpm"], tempo=tempo_for(c["ref"], c["cpm"]),
                timbre=c["timbre"], pauses=c["pauses"], takes_per_line=n, lines=lines)
    (d / "稿子.txt").write_text(text, "utf-8"); jsave(d / "项目.json", data)
    rules = poly_rules(); t0 = time.time()
    est_s = estimate(chars=sum(count_chars(L["text"]) for L in lines), takes=n)["est_min"] * 60 + (20 if _tts is None else 0)   # 第一次还要加载模型
    task_progress("generate", 0, len(lines), t0, est_s, f"开始生成「{d.name}」，大约要 {est_s / 60:.1f} 分钟")
    for i, L in enumerate(lines):
        gen_line(d, L, n, c, f"第 {i + 1}/{len(lines)} 句", rules)
        jsave(d / "项目.json", data)
        task_progress("generate", i + 1, len(lines), t0, est_s)
    assemble(d, data)
    out = summary(data)
    task_progress("generate", len(lines), len(lines), t0, est_s, "整条拼好了", finished=True)
    return out


def load_project(name):
    d = project_dir(name); data = jload(d / "项目.json", None)
    if not data:
        raise RuntimeError("找不到这个项目")
    return d, data


def job_redo(name, line_ids, say="", n=2):
    """重念几句。给了 say（这句应该怎么念，比如把读错的词换成同音字）：只改念法、字幕不变，改动的词记进语料库。"""
    c = need_ref(); d, data = load_project(name)
    learned = []
    for k, lid in enumerate(line_ids):
        L = next(x for x in data["lines"] if x["id"] == lid)
        if say and len(line_ids) == 1:
            learned = learn_correction(L.get("say") or say_text(L["text"]), say.strip(), L["text"])
            L["say_manual"] = say.strip()
        rules = poly_rules()
        if line_say(L, rules) != L.get("say"):
            L.update(takes=[], pick=None)       # 念法变了，之前念的几遍作废
        L["forced"] = False
        JOB["pct"] = 100 * k / len(line_ids)
        gen_line(d, L, n, c, f"重念 {lid}", rules)
        jsave(d / "项目.json", data)
    assemble(d, data)
    return dict(summary(data), learned=learned)


def average_cpm(data):
    """整条配音实际每分钟多少字（只算念字的时间，不算句间停顿）。"""
    L = [x["takes"][x["pick"]] for x in data["lines"] if x["pick"] is not None]
    secs = sum(t["dur"] for t in L)
    return round(sum(count_chars(x["say"]) for x in data["lines"] if x["pick"] is not None) / secs * 60) if secs else None


def poly_affected(name):
    """按现在的语料库和规则，哪些句子要念的字变了。"""
    _, data = load_project(name); rules = poly_rules()
    return [L["id"] for L in data["lines"] if L.get("say") is not None and line_say(L, rules) != L["say"]]


def set_pick(name, line_id, idx):
    d, data = load_project(name)
    L = next(x for x in data["lines"] if x["id"] == line_id)
    if not 0 <= idx < len(L["takes"]):
        raise RuntimeError("没有这一遍")
    L.update(pick=idx, forced=True); assemble(d, data)
    return data


def relayout(name):
    """只改了停顿设置：不重念，按新设置重新拼。"""
    c = config(); d, data = load_project(name); P = c["pauses"]; data["pauses"] = P
    ends, k = set(), 0
    for p in [x for x in re.split(r"\n\s*\n", (d / "稿子.txt").read_text("utf-8")) if x.strip()]:
        k += len(split_text(p, P)); ends.add(k - 1)
    for i, L in enumerate(data["lines"]):
        L["pause"] = P["paragraph"] if i in ends else P["sentence"]
    if data["lines"]:
        data["lines"][-1]["pause"] = 0
    assemble(d, data)
    return summary(data)


def projects():
    if not OUT.exists():
        return []
    out = []
    for d in sorted(OUT.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        data = jload(d / "项目.json", None)
        if data:
            out.append(dict(name=d.name, created=data.get("created"), duration=data.get("duration"), lines=len(data["lines"])))
    return out


# ───────────────────────── 第 6 步：音色后期 ─────────────────────────
SR_OUT = 48000


def ir(rt60, predelay=.02, damp=6000, er=True, width=1.0, seed=1):
    """人工混响：几下早期反射 + 指数衰减、越往后越暗的噪声尾巴，左右声道不同。"""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed); n = int(SR_OUT * (predelay + rt60 * 1.1)); t = np.arange(n) / SR_OUT
    chans = []
    for c in range(2):
        x = rng.standard_normal(n) * np.exp(-6.9 * t / rt60); x[: int(predelay * SR_OUT)] = 0
        early = sosfilt(butter(2, damp, fs=SR_OUT, output="sos"), x); late = sosfilt(butter(2, damp * .35, fs=SR_OUT, output="sos"), x)
        mix = np.clip(t / max(rt60 * .5, .05), 0, 1); x = early * (1 - mix) + late * mix
        if er:
            for dd, g in [(.007, .5), (.013, .35), (.019, .28), (.029, .2)]:
                k = int((predelay * .5 + dd * (1 + .07 * c)) * SR_OUT); x[k] += g * (1 if c else -1) * .8
        chans.append(x)
    L, R = chans; M, S = (L + R) / 2, (L - R) / 2 * width
    h = np.stack([M + S, M - S], 1)
    return h / np.sqrt((h ** 2).sum(0).mean())


def reverb(i, o, h, wet):
    from scipy.signal import fftconvolve
    a, _ = read_mono(i); a = a.astype(np.float64)
    w = np.stack([fftconvolve(a, h[:, c])[: len(a) + len(h)] for c in range(2)], 1)
    dry = np.pad(a, (0, len(w) - len(a)))[:, None].repeat(2, 1)
    w *= np.sqrt((dry ** 2).mean() / ((w ** 2).mean() + 1e-12)) * wet
    y = dry + w; sf.write(o, (y / np.abs(y).max() * .7).astype("float32"), SR_OUT)


def noise_bed(i, o, db):
    from scipy.signal import butter, sosfilt
    a, _ = sf.read(str(i), dtype="float64"); rng = np.random.default_rng(7)
    n = sosfilt(butter(2, [300, 5000], "bandpass", fs=SR_OUT, output="sos"), rng.standard_normal(a.shape[0]))
    if a.ndim > 1:
        n = n[:, None].repeat(a.shape[1], 1)
    n *= np.sqrt((a ** 2).mean()) / np.sqrt((n ** 2).mean()) * 10 ** (db / 20)
    sf.write(o, (a + n).astype("float32"), SR_OUT)


def render_timbre(src, dst, key, seconds=None):
    """音色处理：ffmpeg 均衡/压缩 → 人工混响（可选）→ 底噪（可选）→ 限幅和响度统一。所有版本都是立体声 48 kHz。"""
    v = PRESETS[key]; tmp = Path(tempfile.mkdtemp())
    try:
        a = tmp / "1.wav"; ff(src, a, v["af"], sr=SR_OUT, extra=(["-t", str(seconds)] if seconds else []))
        if v.get("rev"):
            b = tmp / "2.wav"; reverb(a, b, ir(**v["rev"]), v["wet"]); a = b
        if v.get("noise"):
            b = tmp / "3.wav"; noise_bed(a, b, v["noise"]); a = b
        ff(a, dst, FINAL, sr=SR_OUT, ch=2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def job_timbre_preview(name):
    d, _ = load_project(name); src = d / "干声_整条.wav"
    if not src.exists():
        raise RuntimeError("这个项目还没有整条干声，先生成配音")
    out = []
    for i, k in enumerate(PRESETS):
        report(100 * i / len(PRESETS), f"做试听：{PRESETS[k]['label']}")
        f = d / "_音色试听" / f"{k}.wav"; f.parent.mkdir(exist_ok=True)
        render_timbre(src, f, k, seconds=25)
        out.append(dict(key=k, file=rel(f)))
    return dict(items=out)


# 降噪：录音环境吵（风扇、电流声、空调）时，克隆出来的声音会把底噪也学进去。
# 先切掉 70 Hz 以下的嗡嗡声，再用 FFT 降噪跟踪底噪、压下去 12 dB 左右。只去噪，不改音色和音高。
DENOISE = "highpass=f=70,afftdn=nr=12:nf=-42:tn=1"


def job_timbre_apply(name, key=None):
    """出两版成品：成品_<音色>.wav（套音色）和 成品_<音色>_降噪.wav（先降噪再套同一个音色），哪版好用就用哪版。"""
    d, data = load_project(name); key = key or config()["timbre"]; src = d / "干声_整条.wav"
    report(10, f"把「{PRESETS[key]['label']}」套到整条配音上")
    f = d / f"成品_{key}.wav"; render_timbre(src, f, key)
    report(55, "再做一版降噪的")
    clean = d / "干声_降噪.wav"; ff(src, clean, DENOISE)
    f2 = d / f"成品_{key}_降噪.wav"; render_timbre(clean, f2, key)
    data.setdefault("finals", {})[key] = data.get("version", 0); jsave(d / "项目.json", data)
    return dict(file=rel(f), denoised=rel(f2))
