"""Training dashboard + story generator (local web page).

Start:
    .venv/bin/python app.py

Open: http://127.0.0.1:8765

Design notes:
* Reads train.log only, so it never interferes with the training process.
* Generation runs on CPU (torch.device("cpu")) and does not compete with the
  MPS GPU the training is using.
* Before each generation the mtime of checkpoints/best.pt is checked; if it
  changed, the model is reloaded, so a new best checkpoint takes effect
  automatically while training is still running.
"""

from __future__ import annotations

import json
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT, generate

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "train.log"
CKPT_DIR = ROOT / "checkpoints"
CKPT = CKPT_DIR / "best.pt"
TOK_PATH = ROOT / "data" / "bpe8k.json"
STORIES = ROOT / "stories.jsonl"   # one JSON record per generated story
PORT = 8765
BOS_ID = 0

_lock = threading.Lock()
_cache: dict = {}


# ----------------------------------------------------------------------------
# log parsing
# ----------------------------------------------------------------------------
LINE_RE = re.compile(
    r"^step\s+(\d+) \| train ([\d.]+) \| lr ([\d.eE+\-]+) \| ([\d.]+)k tok/s \|\s+([\d.]+) min",
    re.M,
)
VAL_RE = re.compile(r"--- step (\d+) \| val ([\d.]+) \(ppl ([\d.]+)\) ---")
SAMPLE_RE = re.compile(r"^\s*sample: (.+)$", re.M)
PLAN_RE = re.compile(r"planned ([\d,]+) steps")


def training_alive() -> bool:
    """Log updated within the last 3 minutes => training is still running."""
    if not LOG.exists():
        return False
    return (time.time() - LOG.stat().st_mtime) < 180


def parse_log() -> dict:
    out: dict = {
        "running": training_alive(),
        "step": 0, "total_steps": 0, "train_loss": None, "lr": None,
        "tok_per_s": None, "minutes": 0.0, "val_loss": None,
        "val_history": [], "samples": [], "finished": False,
        "ckpt_time": None, "ckpt_exists": CKPT.exists(),
    }
    if not LOG.exists():
        return out

    text = LOG.read_text(encoding="utf-8", errors="replace")
    out["finished"] = "training finished" in text

    m = PLAN_RE.search(text)
    if m:
        out["total_steps"] = int(m.group(1).replace(",", ""))

    lines = LINE_RE.findall(text)
    if lines:
        step, loss, lr, tok, mins = lines[-1]
        out.update(step=int(step), train_loss=float(loss), lr=lr,
                   tok_per_s=float(tok), minutes=float(mins))

    vals = VAL_RE.findall(text)
    out["val_history"] = [
        {"step": int(s), "val": float(v), "ppl": float(p)} for s, v, p in vals
    ]
    if out["val_history"]:
        out["val_loss"] = out["val_history"][-1]["val"]

    if out["finished"]:
        out["running"] = False
    out["samples"] = SAMPLE_RE.findall(text)[-6:]
    if CKPT.exists():
        out["ckpt_time"] = time.strftime("%H:%M:%S", time.localtime(CKPT.stat().st_mtime))
    return out


# ----------------------------------------------------------------------------
# CPU inference
# ----------------------------------------------------------------------------
def _load_model() -> tuple[GPT, Tokenizer, dict]:
    mtime = CKPT.stat().st_mtime
    if _cache.get("mtime") == mtime and "model" in _cache:
        return _cache["model"], _cache["tok"], _cache["meta"]

    tok = Tokenizer.from_file(str(TOK_PATH))
    for attempt in range(3):
        try:
            ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.5)  # the training process may be mid-write; retry shortly

    model = GPT(**ckpt["config"]).to("cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()

    _cache.update(
        model=model, tok=tok, mtime=mtime,
        meta={"step": ckpt.get("step"), "val_loss": ckpt.get("val_loss")},
    )
    return model, tok, _cache["meta"]


def write_story(temperature: float, top_k: int, max_tokens: int) -> dict:
    with _lock:
        model, tok, meta = _load_model()
        idx = torch.full((1, 1), BOS_ID, dtype=torch.long)
        t0 = time.perf_counter()
        out = generate(
            model, idx, max_tokens,
            temperature=temperature, top_k=top_k,
            device_type="cpu",
        )
        dt = time.perf_counter() - t0
        ids = out[0, 1:].tolist()
        reached_eos = bool(ids and ids[-1] == 1)
        text = tok.decode(ids, skip_special_tokens=True).strip()

        # persist: append one line per generation, so a refresh/reboot loses nothing
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "temperature": temperature,
            "top_k": top_k,
            "max_tokens": max_tokens,
            "tokens": len(ids),
            "finished": reached_eos,
            "ckpt_step": meta.get("step"),
            "ckpt_val": meta.get("val_loss"),
            "text": text,
        }
        with open(STORIES, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "text": text,
        "tokens": len(ids),
        "seconds": round(dt, 2),
        "finished": reached_eos,
        "ckpt_step": meta.get("step"),
        "ckpt_val": meta.get("val_loss"),
    }


def read_history(limit: int = 30) -> list[dict]:
    """Most recent `limit` generation records, newest first."""
    if not STORIES.exists():
        return []
    lines = STORIES.read_text(encoding="utf-8").splitlines()
    out = []
    for ln in reversed(lines[-limit:]):
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


# ----------------------------------------------------------------------------
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>tiny-decoder · training dashboard</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
         background:#0f1115; color:#e6e8ee; }
  .wrap { max-width:1080px; margin:0 auto; padding:28px 22px 60px; }
  h1 { font-size:19px; margin:0 0 4px; font-weight:600; letter-spacing:.3px; }
  .sub { color:#8b93a7; font-size:13px; margin-bottom:22px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:18px; }
  @media (max-width:820px){ .grid{ grid-template-columns:1fr; } }
  .card { background:#171a21; border:1px solid #242a36; border-radius:12px; padding:18px; }
  .card h2 { font-size:13px; color:#8b93a7; font-weight:600; margin:0 0 14px;
             text-transform:uppercase; letter-spacing:.8px; }
  .row { display:flex; justify-content:space-between; padding:5px 0;
         border-bottom:1px solid #1e232c; font-size:14px; }
  .row:last-child { border-bottom:none; }
  .k { color:#8b93a7; } .v { font-variant-numeric:tabular-nums; font-weight:500; }
  .big { font-size:30px; font-weight:600; font-variant-numeric:tabular-nums; }
  .bar { height:6px; background:#242a36; border-radius:3px; overflow:hidden; margin:10px 0 6px; }
  .bar > i { display:block; height:100%; background:linear-gradient(90deg,#3f7cff,#67d1b4); width:0; }
  .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:7px;
         background:#4ade80; box-shadow:0 0 8px #4ade80; }
  .dot.off { background:#6b7280; box-shadow:none; }
  button { background:#3f7cff; color:#fff; border:0; border-radius:9px; padding:11px 26px;
           font-size:15px; font-weight:600; cursor:pointer; }
  button:disabled { background:#2b3140; color:#6b7280; cursor:default; }
  button:hover:not(:disabled) { background:#4f88ff; }
  input[type=range]{ width:100%; }
  .ctl { display:flex; gap:16px; align-items:center; margin-bottom:14px; font-size:13px; color:#8b93a7; }
  .ctl label { flex:1; display:flex; flex-direction:column; gap:6px; }
  .ctl b { color:#e6e8ee; font-variant-numeric:tabular-nums; }
  #story { margin-top:16px; background:#0f1115; border:1px solid #242a36; border-radius:9px;
           padding:14px; min-height:120px; white-space:pre-wrap; font-size:14px; line-height:1.75; }
  .samples { font-size:13px; color:#a9b1c3; background:#0f1115; border:1px solid #242a36;
             border-radius:9px; padding:12px; margin-top:8px; white-space:pre-wrap; }
  .samples + .samples { margin-top:8px; }
  .tag { font-size:11px; color:#6b7280; margin-bottom:4px; letter-spacing:.5px; }
  .msg { color:#f0b429; font-size:13px; margin-top:10px; }
</style></head>
<body><div class="wrap">
  <h1>tiny-decoder · training dashboard</h1>
  <div class="sub"><span id="dot" class="dot"></span><span id="state">connecting…</span></div>

  <div class="grid">
    <div class="card">
      <h2>Training progress</h2>
      <div class="big" id="step">—</div>
      <div class="bar"><i id="bar"></i></div>
      <div class="sub" id="pct" style="margin:0 0 12px"></div>
      <div class="row"><span class="k">train loss</span><span class="v" id="train">—</span></div>
      <div class="row"><span class="k">val loss</span><span class="v" id="val">—</span></div>
      <div class="row"><span class="k">perplexity</span><span class="v" id="ppl">—</span></div>
      <div class="row"><span class="k">throughput</span><span class="v" id="tok">—</span></div>
      <div class="row"><span class="k">elapsed</span><span class="v" id="mins">—</span></div>
      <div class="row"><span class="k">checkpoint</span><span class="v" id="ckpt">—</span></div>
    </div>

    <div class="card">
      <h2>Write a story</h2>
      <div class="ctl">
        <label>temperature <b id="tv">0.8</b>
          <input type="range" id="temp" min="0.4" max="1.2" step="0.05" value="0.8"></label>
        <label>length <b id="lv">240</b>
          <input type="range" id="len" min="60" max="400" step="20" value="240"></label>
      </div>
      <button id="go">Generate</button>
      <div class="msg" id="msg"></div>
      <div id="story"></div>
    </div>
  </div>

  <div class="card" style="margin-top:18px">
    <h2>Generation history (persisted, survives restarts)</h2>
    <div id="history"></div>
  </div>

  <div class="card" style="margin-top:18px">
    <h2>Samples during training (every 500 steps, fixed seed)</h2>
    <div id="samples"></div>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
let busy = false;

async function refresh() {
  try {
    const d = await (await fetch('/status')).json();
    $('dot').className = 'dot' + (d.running ? '' : ' off');
    $('state').textContent = d.finished ? 'training finished'
                            : (d.running ? 'training running' : 'training process not running');
    $('step').textContent = d.step.toLocaleString() + (d.total_steps ? ' / ' + d.total_steps.toLocaleString() : '');
    const pct = d.total_steps ? Math.min(100, 100 * d.step / d.total_steps) : 0;
    $('bar').style.width = pct.toFixed(1) + '%';
    $('pct').textContent = pct.toFixed(1) + '%';
    $('train').textContent = d.train_loss === null ? '—' : d.train_loss.toFixed(3);
    $('val').textContent = d.val_loss === null ? '—' : d.val_loss.toFixed(3);
    $('ppl').textContent = d.val_loss === null ? '—' : Math.exp(d.val_loss).toFixed(1);
    $('tok').textContent = d.tok_per_s === null ? '—' : d.tok_per_s.toFixed(1) + 'k tok/s';
    $('mins').textContent = d.minutes ? d.minutes.toFixed(1) + ' min' : '—';
    $('ckpt').textContent = d.ckpt_exists ? 'best.pt @ ' + (d.ckpt_time || '?') : 'not written yet';

    const box = $('samples');
    if (d.samples.length !== box.children.length) {
      box.innerHTML = d.samples.map((s, i) =>
        `<div class="samples"><div class="tag">sample ${i+1}</div>${s.replace(/</g,'&lt;')}</div>`).join('');
    }
  } catch (e) { $('state').textContent = 'dashboard server not reachable'; }
}
function esc(t) { return String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;'); }

async function loadHistory() {
  try {
    const d = await (await fetch('/history?limit=20')).json();
    $('history').innerHTML = d.items.length ? d.items.map(it =>
      `<div class="samples"><div class="tag">${esc(it.time)} · temp ${it.temperature} · `
      + `step ${it.ckpt_step ?? '?'} · ${it.tokens} tokens</div>${esc(it.text)}</div>`
    ).join('') : '<div class="samples">No history yet — press “Generate” above.</div>';
  } catch (e) {}
}

setInterval(refresh, 2000); refresh(); loadHistory();

$('temp').oninput = e => $('tv').textContent = (+e.target.value).toFixed(2);
$('len').oninput  = e => $('lv').textContent = e.target.value;

$('go').onclick = async () => {
  if (busy) return;
  busy = true; $('go').disabled = true;
  $('msg').textContent = 'generating on CPU (training is unaffected)…';
  $('story').textContent = '';
  try {
    const r = await fetch('/generate', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ temperature: +$('temp').value, top_k: 50, max_tokens: +$('len').value })
    });
    const d = await r.json();
    if (!r.ok) { $('msg').textContent = d.error || 'generation failed'; }
    else {
      $('story').textContent = d.text;
      loadHistory();
      $('msg').textContent = `${d.tokens} tokens · ${d.seconds}s · `
        + (d.finished ? 'reached end of story' : 'hit the length limit')
        + ` · model step ${d.ckpt_step ?? '?'} / val ${(d.ckpt_val ?? 0).toFixed(3)}`;
    }
  } catch (e) { $('msg').textContent = 'request failed: ' + e; }
  busy = false; $('go').disabled = false;
};
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence access logging
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/status":
            self._send(200, json.dumps(parse_log()).encode(), "application/json")
        elif self.path.startswith("/history"):
            limit = 30
            if "limit=" in self.path:
                try:
                    limit = max(1, min(200, int(self.path.split("limit=")[1].split("&")[0])))
                except ValueError:
                    pass
            self._send(200, json.dumps({"items": read_history(limit)},
                                       ensure_ascii=False).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/generate":
            self._send(404, b"not found", "text/plain")
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            if not CKPT.exists():
                self._send(409,
                           json.dumps({"error": "no best.pt yet — wait for the first checkpoint"}).encode(),
                           "application/json")
                return
            res = write_story(
                temperature=float(req.get("temperature", 0.8)),
                top_k=int(req.get("top_k", 50)),
                max_tokens=min(int(req.get("max_tokens", 240)), 600),
            )
            self._send(200, json.dumps(res, ensure_ascii=False).encode(), "application/json")
        except Exception as e:  # e.g. the training process is mid-write on the checkpoint
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(),
                       "application/json")


def main() -> None:
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"port {PORT} already in use — the dashboard is probably running already.")
        webbrowser.open(f"http://127.0.0.1:{PORT}")
        return

    print(f"dashboard running: http://127.0.0.1:{PORT}")
    print("press Ctrl+C to stop it (training keeps running)")
    threading.Timer(0.8, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\ndashboard stopped.")


if __name__ == "__main__":
    main()
