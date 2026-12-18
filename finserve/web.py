import argparse
import json
import logging
import mimetypes
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .backend import Rules
from .engine import turn
from .store import Conflict, Store

ASSETS = Path(__file__).parent / "static"


def model_args(p):
    p.add_argument("--base", help="基础模型目录或模型仓库 ID")
    p.add_argument("--adapter", help="本组适配器目录")
    p.add_argument("--revision", help="模型仓库提交号")
    p.add_argument("--four-bit", action="store_true")
    p.add_argument("--device")
    p.add_argument("--history-turns", type=int, help="动作模型可看见的历史轮数")
    p.add_argument(
        "--gen-mode",
        choices=("off", "advisory", "strategy"),
        help="咨询回复生成模式（默认 off 或读取 FINSERVE_GEN_MODE）",
    )


def make_model(a):
    if not a.base:
        if a.adapter or a.four_bit or a.revision:
            raise ValueError("请同时指定 --base")
        return Rules()
    from .neural import Neural

    return Neural(
        a.base,
        a.adapter,
        a.revision,
        a.four_bit,
        a.device,
        history_turns=a.history_turns,
        gen_mode=getattr(a, "gen_mode", None),
    )


def make_handler(store, model):
    class Handler(BaseHTTPRequestHandler):
        def send_payload(
            self, status, body, kind="application/json; charset=utf-8", cookie=None
        ):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if cookie:
                self.send_header(
                    "Set-Cookie",
                    f"fin_session={cookie}; Path=/; HttpOnly; SameSite=Strict",
                )
            self.end_headers()
            self.wfile.write(body)

        def sid(self):
            cookies = SimpleCookie()
            cookies.load(self.headers.get("Cookie", ""))
            return cookies["fin_session"].value if "fin_session" in cookies else None

        def state(self, sid):
            return {**store.view(sid), "model": model.name}

        def do_GET(self):
            path = self.path.partition("?")[0]
            assets = {"/": "index.html", "/ui.css": "ui.css", "/ui.js": "ui.js"}
            if path in assets:
                asset = ASSETS / assets[path]
                self.send_payload(
                    200,
                    asset.read_bytes(),
                    (mimetypes.guess_type(asset.name)[0] or "application/octet-stream")
                    + "; charset=utf-8",
                )
            elif path == "/api/state":
                sid = self.sid()
                if sid:
                    try:
                        self.send_payload(200, self.state(sid))
                        return
                    except KeyError:
                        pass
                sid = store.new()
                self.send_payload(200, self.state(sid), cookie=sid)
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                if self.path == "/api/new":
                    sid = store.new()
                    self.send_payload(200, self.state(sid), cookie=sid)
                    return
                if self.path != "/api/chat":
                    self.send_error(404)
                    return
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("消息须使用 JSON")
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 16000:
                    raise ValueError("消息长度无效")
                data = json.loads(self.rfile.read(length))
                if (
                    not isinstance(data, dict)
                    or not isinstance(data.get("text"), str)
                    or not isinstance(data.get("requestId"), str)
                    or type(data.get("revision")) is not int
                ):
                    raise ValueError("消息字段无效")
                sid = self.sid()
                if not sid:
                    raise KeyError("请重新打开会话")
                result = turn(
                    store, model, sid, data["text"], data["requestId"], data["revision"]
                )
                self.send_payload(200, {"turn": result, "state": self.state(sid)})
            except (ValueError, KeyError, Conflict) as ex:
                self.send_payload(
                    409 if isinstance(ex, Conflict) else 400, {"error": str(ex)}
                )
            except Exception:
                logging.exception("处理会话失败")
                self.send_payload(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "本轮处理失败，请重试。"},
                )

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="runs/service.sqlite3")
    p.add_argument("--port", type=int, default=8781)
    p.add_argument("--host", default="127.0.0.1")
    model_args(p)
    a = p.parse_args()
    model = make_model(a)
    server = ThreadingHTTPServer((a.host, a.port), make_handler(Store(a.db), model))
    print(f"http://{a.host}:{server.server_port}  model={model.name}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
