import argparse
import hashlib
import json
import logging
import mimetypes
import os
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .backend import Rules
from .engine import turn
from .store import Conflict, Store

ASSETS = Path(__file__).parent / "static"


def _file_sha256(path):
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    p.add_argument("--bert-ckpt", help="V8 独立 BERT 策略分类器权重路径（或读取 FINSERVE_V8_BERT_CKPT）")
    p.add_argument(
        "--fuse-mode",
        choices=("off", "cache_only", "full12", "top3"),
        help="V8 策略融合模式（默认读取 FINSERVE_V8_FUSE_MODE）",
    )
    p.add_argument(
        "--bert-hist-mode",
        choices=("cust_only", "drop50", "full"),
        help="BERT 上下文模式（默认 cust_only）",
    )
    p.add_argument("--t-llm", type=float, help="LLM 策略温度（默认 1.0）")
    p.add_argument("--t-bert", type=float, help="BERT 策略温度（默认 0.5）")
    p.add_argument("--fuse-alpha", type=float, help="BERT 融合权重 alpha（默认 0.80）")


def _apply_fusion_args(a):
    if getattr(a, "bert_ckpt", None):
        os.environ["FINSERVE_V8_BERT_CKPT"] = str(a.bert_ckpt)
    if getattr(a, "fuse_mode", None):
        os.environ["FINSERVE_V8_FUSE_MODE"] = "" if a.fuse_mode == "off" else a.fuse_mode
    if getattr(a, "bert_hist_mode", None):
        os.environ["FINSERVE_V8_BERT_HIST_MODE"] = a.bert_hist_mode
    if getattr(a, "t_llm", None) is not None:
        os.environ["FINSERVE_V8_T_LLM"] = str(a.t_llm)
    if getattr(a, "t_bert", None) is not None:
        os.environ["FINSERVE_V8_T_BERT"] = str(a.t_bert)
    if getattr(a, "fuse_alpha", None) is not None:
        os.environ["FINSERVE_V8_FUSE_ALPHA"] = str(a.fuse_alpha)


def runtime_status(model):
    cfg = getattr(model, "metadata", None) or getattr(model, "config", None) or {}
    adapter_sha = cfg.get("adapter_sha256")
    gen_mode = getattr(model, "gen_mode", None) or cfg.get("gen_mode") or os.environ.get("FINSERVE_GEN_MODE", "off")
    fuse_mode = os.environ.get("FINSERVE_V8_FUSE_MODE", "").strip().lower() or "off"
    bert_ckpt = os.environ.get("FINSERVE_V8_BERT_CKPT", "").strip() or None
    bert_hist_mode = os.environ.get("FINSERVE_V8_BERT_HIST_MODE", "cust_only").strip().lower()
    t_llm = float(os.environ.get("FINSERVE_V8_T_LLM", "1.0"))
    t_bert = float(os.environ.get("FINSERVE_V8_T_BERT", "1.0"))
    fuse_alpha = float(os.environ.get("FINSERVE_V8_FUSE_ALPHA", "0.5"))
    bert_sha = None
    bert_loaded = False
    degraded = False
    degraded_reason = ""

    if model.name == "rules":
        badge = "规则联调模式"
    else:
        if bert_ckpt:
            bert_sha = _file_sha256(bert_ckpt)
        if fuse_mode != "off":
            if not bert_ckpt or not bert_sha:
                degraded = True
                degraded_reason = "未加载 BERT 分类器（已降级为单模型生成）"
            else:
                try:
                    from .generation import _get_v8_bert
                    bert_loaded = _get_v8_bert() is not None
                except Exception as exc:
                    degraded = True
                    degraded_reason = f"BERT 加载异常（已降级）: {type(exc).__name__}"
        elif gen_mode == "strategy":
            degraded = True
            degraded_reason = "未启用 BERT 融合（降级为单模型策略模式）"

        parts = [model.name]
        if fuse_mode != "off":
            parts.append(f"fuse:{fuse_mode}")
        if bert_sha and bert_loaded:
            parts.append(f"bert:{bert_sha[:12]}")
            parts.append(f"α={fuse_alpha:.2f}")
        if degraded:
            parts.append(f"[降级: {degraded_reason}]")
        badge = " · ".join(parts)

    return {
        "model": model.name,
        "adapter_sha256": adapter_sha,
        "gen_mode": gen_mode,
        "fuse_mode": fuse_mode,
        "bert_ckpt": bert_ckpt,
        "bert_sha256": bert_sha,
        "bert_loaded": bert_loaded,
        "bert_hist_mode": bert_hist_mode,
        "t_llm": t_llm,
        "t_bert": t_bert,
        "fuse_alpha": fuse_alpha,
        "tx_mode": os.environ.get("FINSERVE_TX_MODE", "rules"),
        "v7_p0": os.environ.get("FINSERVE_V7_P0", "0"),
        "degraded": degraded,
        "degraded_reason": degraded_reason,
        "badge": badge,
    }


def make_model(a):
    _apply_fusion_args(a)
    if not a.base:
        if a.adapter or a.four_bit or a.revision:
            raise ValueError("请同时指定 --base")
        return Rules()
    from .neural import Neural

    model = Neural(
        a.base,
        a.adapter,
        a.revision,
        a.four_bit,
        a.device,
        history_turns=a.history_turns,
        gen_mode=getattr(a, "gen_mode", None),
    )
    # Eagerly warm BERT classifier if configured so startup reflects real load state
    if os.environ.get("FINSERVE_V8_FUSE_MODE", "").strip() and os.environ.get("FINSERVE_V8_BERT_CKPT", "").strip():
        try:
            from .generation import _get_v8_bert
            _get_v8_bert()
        except Exception:
            logging.exception("V8 BERT 分类器预加载失败，将以降级模式运行")
    return model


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
            return {**store.view(sid), "model": model.name, "runtime": runtime_status(model)}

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
            elif path == "/api/health":
                self.send_payload(200, {"ok": True, "runtime": runtime_status(model)})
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
    rt = runtime_status(model)
    server = ThreadingHTTPServer((a.host, a.port), make_handler(Store(a.db), model))
    print(f"http://{a.host}:{server.server_port}  runtime={rt['badge']}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
