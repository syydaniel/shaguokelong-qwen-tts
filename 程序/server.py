#!/usr/bin/env python3
"""声音克隆傻瓜包的网页。只在本机 127.0.0.1 上打开，录音和生成的声音都留在这个文件夹里。
用法：python server.py              打开网页
      python server.py --no-browser 只启动，不自动打开浏览器
"""
import json, os, re, socket, subprocess, sys, threading, traceback, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
from core import ROOT, REF, JOB, takes  # noqa: E402

PORT0, PORT = 8765, None
MAX_BODY = 300 * 1024 * 1024
BUSY = {"error": "正在忙别的任务，等它做完再点"}


def state():
    with core.LOCK:
        tk = json.loads(json.dumps(takes))
    return dict(env=core.env_status(), scripts=core.scripts(), takes=tk, candidates=core.candidates(),
                auto=core.auto_refs(), config=core.config(), projects=core.projects(),
                presets={k: dict(v, short=core.timbre_label(k)) for k, v in core.PRESETS.items()},
                job=JOB, poly=core.POLY_FILE.read_text("utf-8") if core.POLY_FILE.exists() else core.POLY_DEFAULT,
                builtin_poly=[x[2] for x in core.BUILTIN_POLY] + [f"程序/多音字_内置.txt 里的 {len(core.read_poly(core.POLY_BUILTIN_FILE))} 条（结构助词「地」念 de、空调、主角这类；你在下面写的优先，写「原词 = 原词」可以关掉某一条）"], rounds=core.round_state(), repeats=core.REPEATS,
                system=core.system_info(), estimate=core.estimate(minutes=1), voices=core.list_voices())


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def send_file(self, path, ctype):
        body = Path(path).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def host_ok(self):
        return self.headers.get("Host", "") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def body(self, limit=2_000_000):
        size = int(self.headers.get("Content-Length", 0))
        if not 0 <= size <= limit:
            raise RuntimeError("内容太大")
        return self.rfile.read(size)

    def do_GET(self):
        if not self.host_ok():
            return self.send_json({"error": "bad host"}, 403)
        u = urlparse(self.path); q = parse_qs(u.query)
        try:
            if u.path == "/":
                return self.send_file(core.HERE / "page.html", "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self.send_json(state())
            if u.path == "/api/job":
                return self.send_json(JOB)
            if u.path == "/api/project":
                d, data = core.load_project(q.get("name", [""])[0])
                data["finals_files"] = {k: core.rel(d / f"成品_{k}.wav") for k in data.get("finals", {}) if (d / f"成品_{k}.wav").exists()}
                data["finals_denoised"] = {k: core.rel(d / f"成品_{k}_降噪.wav") for k in data.get("finals", {}) if (d / f"成品_{k}_降噪.wav").exists()}
                data["has_dry"] = (d / "干声_整条.wav").exists()
                data["poly_affected"] = core.poly_affected(d.name)
                data["previews"] = [k for k in core.PRESETS if (d / "_音色试听" / f"{k}.wav").exists()]
                return self.send_json(data)
            if u.path == "/audio":
                p = (ROOT / q.get("p", [""])[0]).resolve()
                if ROOT in p.parents and p.suffix == ".wav" and ".venv" not in p.parts and p.exists():
                    return self.send_file(p, "audio/wav")
                return self.send_json({"error": "not found"}, 404)
        except Exception as e:
            return self.send_json({"error": str(e)}, 400)
        self.send_json({"error": "not found"}, 404)

    def do_PUT(self):
        # 自定义请求头会触发浏览器的跨域预检，这里从不放行，所以别的网站没法往这里写东西
        if not self.host_ok() or self.headers.get("X-Kit") != "1":
            return self.send_json({"error": "forbidden"}, 403)
        try:
            m = re.match(rf"^/api/take/({core.NAME_RE})$", self.path)
            if m:
                return self.send_json(core.save_take(m[1], self.body(MAX_BODY)))
            if self.path == "/api/import":
                fn = Path(unquote(self.headers.get("X-Filename", "录音.wav"))).name
                n = 1
                while f"U{n}" in takes:
                    n += 1
                return self.send_json(dict(name=f"U{n}", **core.save_take(f"U{n}", self.body(MAX_BODY), fn)))
        except Exception as e:
            return self.send_json({"error": str(e)}, 400)
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if not self.host_ok() or self.headers.get("X-Kit") != "1":
            return self.send_json({"error": "forbidden"}, 403)
        try:
            j = json.loads(self.body() or b"{}"); p = self.path
            job = lambda kind, fn, *a: self.send_json({"ok": True} if core.start_job(kind, fn, *a) else BUSY)  # noqa: E731
            if p == "/api/download":
                return job("download", core.download_models)
            if p == "/api/scripts":
                return self.send_json(core.save_scripts(j))
            if p == "/api/ref_text":
                return self.send_json(core.set_ref_text(j["name"], j["text"]))
            if p == "/api/round1":
                return job("round1", core.job_round1, [x for x in j.get("names", []) if x in takes] or None, j.get("text", ""))
            if p == "/api/pick1":
                return self.send_json(core.pick_round1(j["labels"]))
            if p == "/api/round2":
                return job("round2", core.job_round2, j.get("chips", []), j.get("text", ""), j.get("line", ""))
            if p == "/api/pick2":
                return self.send_json(core.pick_round2(j["label"]))
            if p == "/api/discard2":
                if core.JOB["busy"]:
                    return self.send_json(BUSY)
                return self.send_json(core.discard_round2())
            if p == "/api/voice_save":
                return self.send_json(core.save_voice(j.get("name", "")))
            if p == "/api/voice_load":
                if core.JOB["busy"]:
                    return self.send_json(BUSY)
                return self.send_json(core.load_voice(j.get("name", "")))
            if p == "/api/settings":
                return self.send_json(core.update_settings(j))
            if p == "/api/poly":
                core.POLY_FILE.write_text(str(j.get("text", ""))[:20000], "utf-8")
                return self.send_json({"ok": True, "rules": core.poly_rules()})
            if p == "/api/generate":
                if not (j.get("text") or "").strip():
                    return self.send_json({"error": "先把稿子贴进来"}, 400)
                name = core.safe_name(j.get("name"))
                ok = core.start_job("generate", core.job_generate, name, j["text"], int(j.get("takes") or 0) or None)
                return self.send_json({"ok": True, "name": name} if ok else BUSY)
            if p == "/api/redo":
                ids = j.get("lines") or ([j["line"]] if j.get("line") else core.poly_affected(j["name"]))
                if not ids:
                    return self.send_json({"error": "没有要重念的句子"}, 400)
                return job("redo", core.job_redo, j["name"], ids, j.get("say", ""), max(1, min(6, int(j.get("takes", 2)))))
            if p == "/api/pick":
                return self.send_json(core.set_pick(j["name"], j["line"], int(j["take"])))
            if p == "/api/relayout":
                return self.send_json(core.relayout(j["name"]))
            if p == "/api/timbre_preview":
                return job("timbre", core.job_timbre_preview, j["name"])
            if p == "/api/timbre_apply":
                if j.get("key") not in core.PRESETS:
                    return self.send_json({"error": "没有这个音色"}, 400)
                return job("timbre", core.job_timbre_apply, j["name"], j["key"])
            if p == "/api/reveal":
                t = (ROOT / j.get("path", "")).resolve()
                t = t if (t == ROOT or ROOT in t.parents) and t.exists() else ROOT
                if sys.platform == "darwin":
                    subprocess.run(["open", "-R", str(t)] if t.is_file() else ["open", str(t)])
                elif sys.platform == "win32":
                    subprocess.run(["explorer", "/select,", str(t)]) if t.is_file() else os.startfile(str(t))
                return self.send_json({"ok": True})
        except Exception as e:
            traceback.print_exc()
            return self.send_json({"error": str(e)}, 400)
        self.send_json({"error": "not found"}, 404)


def free_port(start):
    for p in range(start, start + 30):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p)); return p
            except OSError:
                continue
    raise RuntimeError("找不到空闲端口")


if __name__ == "__main__":
    for d in (core.REC, core.REF, core.OUT):
        d.mkdir(parents=True, exist_ok=True)
    if "--download" in sys.argv:          # 安装时只下载模型
        core.download_models(); sys.exit(0)
    core.poly_rules()
    core.start_asr_worker()
    PORT = free_port(PORT0)
    url = f"http://127.0.0.1:{PORT}"
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"\n声音克隆傻瓜包已经打开：{url}\n用完直接关掉这个窗口就行。\n", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(.8, lambda: webbrowser.open(url)).start()
    srv.serve_forever()
