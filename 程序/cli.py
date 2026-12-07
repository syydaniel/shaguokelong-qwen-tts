#!/usr/bin/env python3
"""声音克隆傻瓜包的命令行入口，给大模型（Claude Code、Codex 等）调用。录音和盲选要人来做，在网页里完成；
配置存好以后，生成配音、重念、套音色都可以用这里的命令。

  python 程序/cli.py status                                  看环境、录音、配置、已存的音色和已有项目
  python 程序/cli.py progress                                安装进度（下载到哪了、还要多久）和正在生成的配音进度
  python 程序/cli.py sysinfo                                 这台电脑的系统、芯片、内存、显卡，能不能跑
  python 程序/cli.py estimate [--file 稿子.txt | --minutes 3]  估算配这段音要多久（默认按 1 分钟成品算）
  python 程序/cli.py bench                                   测速：念 5 句、听写 5 次，记下这台电脑的真实速度
  python 程序/cli.py download                                下载模型
  python 程序/cli.py voices                                  列出存好的音色
  python 程序/cli.py save-voice --name 讲课的我               把现在选好的一整套存成音色
  python 程序/cli.py load-voice --name 讲课的我               换成这个音色
  python 程序/cli.py generate --name 第一期 --file 稿子.txt [--voice 讲课的我]
                                                            按存好的配置（或指定的音色）生成整条配音，边做边打进度条
  python 程序/cli.py report --name 第一期                     每句的听写准确率、切音、高低频问题
  python 程序/cli.py redo --name 第一期 --line L003 [--say 这句应该怎么念] [--takes 2]
                                                            （--say 只改念法，字幕不变；改动的词自动记进多音字语料库）
  python 程序/cli.py redo --name 第一期 --poly                按多音字替换表，重念有关的句子
  python 程序/cli.py pick --name 第一期 --line L003 --take 2  换成第几遍（从 0 数）
  python 程序/cli.py relayout --name 第一期                   只按新的停顿设置重拼，不重念
  python 程序/cli.py timbre --name 第一期 [--preset 01_磁性加强]
  python 程序/cli.py set --cpm 320 --sentence 0.5 --paragraph 1.0 --takes 3 [--roomtone on] [--dereverb off]
                                                            （--cpm 是目标语速，每分钟多少字；会先把参考音变速再克隆）
输出都在「输出/项目名/」：干声_整条.wav、成品_音色.wav、字幕.srt、逐句/。
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ap = argparse.ArgumentParser(description="声音克隆傻瓜包命令行")
ap.add_argument("cmd", choices=["status", "sysinfo", "estimate", "bench", "download", "generate", "report", "redo", "pick", "relayout", "timbre", "set",
                                "progress", "voices", "save-voice", "load-voice"])
ap.add_argument("--name"); ap.add_argument("--file"); ap.add_argument("--text"); ap.add_argument("--line")
ap.add_argument("--say"); ap.add_argument("--take", type=int); ap.add_argument("--takes", type=int); ap.add_argument("--preset"); ap.add_argument("--poly", action="store_true")
ap.add_argument("--cpm", type=int); ap.add_argument("--minutes", type=float); ap.add_argument("--sentence", type=float); ap.add_argument("--paragraph", type=float); ap.add_argument("--roomtone", choices=["on", "off"])
ap.add_argument("--voice"); ap.add_argument("--dereverb", choices=["on", "off"])
a = ap.parse_args()
core.load_takes()
out = lambda x: print(json.dumps(x, ensure_ascii=False, indent=1))  # noqa: E731


def need(*keys):
    miss = [k for k in keys if not getattr(a, k)]
    if miss:
        sys.exit("缺少参数：" + "、".join("--" + k for k in miss))


if a.cmd == "status":
    c = core.config()
    out(dict(env=[f"{e['name']}：{e['value']}{'' if e['ok'] else '（' + e['tip'] + '）'}" for e in core.env_status()],
             recordings=sorted(core.takes), config={k: c.get(k) for k in ("voice", "ref", "ref2", "cpm", "timbre", "takes_per_line", "pauses", "dereverb")},
             voices=core.list_voices(),
             history=c.get("history", [])[-5:],
             ready=bool(c["ref"]) and all(e["ok"] for e in core.env_status()[3:]),
             projects=core.projects(), poly_rules=core.user_poly_rules(), builtin_poly_count=len(core.read_poly(core.POLY_BUILTIN_FILE))))
    if not c["ref"]:
        print("\n还没定下参考音：请用户双击「2_打开.command」，在网页里录音，做完第一轮（12 条）和第二轮盲选。")
elif a.cmd == "sysinfo":
    out(core.system_info())
elif a.cmd == "estimate":
    text = Path(a.file).read_text("utf-8") if a.file else a.text
    out(core.estimate(chars=core.count_chars(text)) if text else core.estimate(minutes=a.minutes or 1))
elif a.cmd == "bench":
    out(core.benchmark())
elif a.cmd == "download":
    core.download_models()
elif a.cmd == "progress":
    out(dict(install=core.jload(core.PROGRESS_JSON, None), task=core.jload(core.TASK_FILE, None)))
elif a.cmd == "voices":
    out(core.list_voices())
elif a.cmd == "save-voice":
    need("name"); out(core.save_voice(a.name))
elif a.cmd == "load-voice":
    need("name"); out(core.load_voice(a.name))
elif a.cmd == "generate":
    need("name")
    text = Path(a.file).read_text("utf-8") if a.file else a.text
    if not text:
        sys.exit("用 --file 给稿子文件，或用 --text 直接给文字")
    if a.voice:
        print("换成音色：", core.load_voice(a.voice)["name"])
    out(core.job_generate(a.name, text, a.takes))
elif a.cmd == "report":
    need("name"); _, data = core.load_project(a.name)
    for L in data["lines"]:
        if L["pick"] is None:
            print(L["id"], "还没念"); continue
        t = L["takes"][L["pick"]]
        flags = [f for f, ok in (("听写对不上", t["acc"] < .9), ("句尾切音", core.is_cut(t)), (t.get("spec") or "", bool(t.get("spec"))),
                                 (t.get("breath") or "", bool(t.get("breath")))) if ok]
        if L.get("say") and L["say"] != L["text"]:
            flags.append("念作：" + L["say"])
        print(f"{L['id']}  第{L['pick']}遍/{len(L['takes'])}  准确率 {t['acc']:.2f}  {t['cpm']:.0f} 字/分  {'、'.join(flags) or '正常'}  {L['text']}")
        if t["acc"] < .95:
            print(f"        听到的是：{t['heard']}")
    out(core.summary(data))
elif a.cmd == "redo":
    need("name")
    ids = core.poly_affected(a.name) if a.poly else [a.line]
    if not ids or ids == [None]:
        sys.exit("用 --line 指定句子，或用 --poly 按多音字表重念")
    out(core.job_redo(a.name, ids, a.say or "", a.takes or 2))
elif a.cmd == "pick":
    need("name", "line"); core.set_pick(a.name, a.line, a.take or 0); print("已换好，整条干声和字幕已经重拼")
elif a.cmd == "relayout":
    need("name"); out(core.relayout(a.name))
elif a.cmd == "timbre":
    need("name"); out(core.job_timbre_apply(a.name, a.preset))
elif a.cmd == "set":
    p = {k: v for k, v in (("sentence", a.sentence), ("paragraph", a.paragraph)) if v is not None}
    if a.roomtone:
        p["roomtone"] = a.roomtone == "on"
    new = dict(pauses=p)
    if a.takes:
        new["takes_per_line"] = a.takes
    if a.preset:
        new["timbre"] = a.preset
    if a.cpm:
        new["cpm"] = a.cpm
    if a.dereverb:
        new["dereverb"] = a.dereverb == "on"
    out(core.update_settings(new))
