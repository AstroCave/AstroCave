"""The Sign for release page: a small page on this computer only (127.0.0.1), opened in the browser by
``acave-processing sign-page``. Pick the finished TIFF and its XISF master, give the title (and RA/Dec/DATE-OBS by hand
when the master lacks them), press Dry run, read the serial it would give and every check, then Sign for release.

Only this computer can open it, and only with the code in the address it opens (a new one each time), so another
web page in the browser cannot press its buttons. One run at a time. The signing is the engine's (signing.py).
"""
from __future__ import annotations

import html
import json
import secrets
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import signstage
from .signing import Signer, SignRequest, SignSettings

PICK_TYPES = {"tiff": ("tif", "tiff"), "xisf": ("xisf",), "signed": ("tif", "tiff")}


def choose_file(kind: str, runner=subprocess.run) -> str:
    """macOS's own file chooser (the browser never tells a page a file's real path). "" when cancelled or not macOS."""
    if sys.platform != "darwin" or kind not in PICK_TYPES:
        return ""
    types = ", ".join(f'"{t}"' for t in PICK_TYPES[kind])
    prompt = {"tiff": "The finished TIFF to sign", "xisf": "Its XISF master",
              "signed": "A signed release (…_signed.tif)"}[kind]
    script = f'POSIX path of (choose file with prompt "{prompt}" of type {{{types}}})'
    try:
        r = runner(["osascript", "-e", script], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


class SignApp:
    """The page's work, apart from HTTP (what the tests drive)."""

    def __init__(self, signer: Signer, settings: SignSettings, token: str | None = None, chooser=choose_file,
                 stage_root=None, rig_factory=None) -> None:
        self.signer, self.settings, self.chooser = signer, settings, chooser
        self.stage_root, self.rig_factory = stage_root, rig_factory   # tests: a folder and a fake rig
        self.token = token or secrets.token_urlsafe(24)
        self.busy = threading.Lock()

    def handle(self, path: str, body: dict) -> tuple[int, dict]:
        if path == "/api/settings":
            s = self.settings
            return 200, {"catalog": s.catalog, "key": s.key, "pubkey": s.pubkey, "engine": s.engine,
                         "out_dir": s.out_dir or "(RELEASE_ASO next to the picture)", "problems": s.problems()}
        if path == "/api/choose":
            return 200, {"path": self.chooser(str(body.get("kind") or ""))}
        # pictures approved on the rig's Gallery, staged by the service (signstage.py), prefilled
        if path == "/api/pending":
            return 200, {"pending": signstage.pending(self.stage_root)}
        if path == "/api/pending/dismiss":
            pid = str(body.get("pending_id") or "")
            try:
                signstage.report(pid, False, message="dismissed on the Sign for release page",
                                 root=self.stage_root, rig_factory=self.rig_factory)
            except Exception as exc:  # noqa: BLE001
                return 200, {"ok": False, "message": f"Could not tell the rig: {exc}"}
            return 200, {"ok": True, "message": "Dismissed: the Gallery shows it as not signed."}
        if path == "/api/progress":     # read while a run goes (not behind the one-run lock)
            return 200, self.signer.progress_now()
        if path not in ("/api/preview", "/api/sign", "/api/check"):
            return 404, {"message": "no such action"}
        if not self.busy.acquire(blocking=False):
            return 409, {"ok": False, "message": "A signing run is already going: wait for it to finish."}
        try:
            if path == "/api/check":
                return 200, self.signer.check(str(body.get("signed") or "").strip()).to_dict()
            req = SignRequest.from_dict(body)
            if path == "/api/preview":
                return 200, self.signer.preview(req).to_dict()
            out = self.signer.sign(req, str(body.get("preview_id") or "")).to_dict()
            pid = str(body.get("pending_id") or "")
            if pid and out.get("ok") and signstage.is_resign(pid, self.stage_root):   # a re-sign
                signstage.mark_resigned(pid, out.get("full_serial") or "", self.stage_root)
                tif = (out.get("outputs") or {}).get("tif") or ""
                try:
                    signstage.send_signed(pid, tif, root=self.stage_root, rig_factory=self.rig_factory)
                    out["rig"] = "re-signed; the new signed copy is on the rig and replaces the published one"
                except Exception as exc:  # noqa: BLE001
                    out["rig"] = f"re-signed here; the signed copy goes to the rig later with sign-push ({exc})"
            elif pid and out.get("ok"):   # signed: the serial back to the rig's Gallery (a failure is only shown here)
                try:
                    files = [str(v) for v in (out.get("outputs") or {}).values()
                             if not str(v).endswith(("_overlay.png", "_log.json"))]
                    signstage.report(pid, True, out.get("full_serial") or "", files, out.get("message") or "",
                                     root=self.stage_root, rig_factory=self.rig_factory)
                    out["rig"] = "the Gallery now shows this picture as signed"
                except Exception as exc:  # noqa: BLE001 - the release is made; only the Gallery badge waits
                    out["rig"] = f"signed, but the rig was not told: {exc}"
                else:   # the signed copy (signature line, star marks) is what the rig keeps and publishes
                    tif = (out.get("outputs") or {}).get("tif") or ""
                    try:
                        signstage.send_signed(pid, tif, root=self.stage_root, rig_factory=self.rig_factory)
                        out["rig"] += "; the signed copy is on the rig (RELEASE_ASO) and is the one published"
                    except Exception as exc:  # noqa: BLE001
                        out["rig"] += f"; the signed copy did not reach the rig ({exc}): send it again with sign-push"
            return 200, out
        finally:
            self.busy.release()


def make_handler(app: SignApp, port_ref: list):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):          # quiet: the paths typed are the user's business
            pass

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in (f"127.0.0.1:{port_ref[0]}", f"localhost:{port_ref[0]}")

        def _send(self, code: int, data: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            if not self._host_ok() or u.path != "/" or parse_qs(u.query).get("t", [""])[0] != app.token:
                return self._send(403, b"Open the address that acave-processing sign-page printed.", "text/plain")
            self._send(200, page(app.token).encode(), "text/html; charset=utf-8")

        def do_POST(self):  # noqa: N802
            if not self._host_ok() or not secrets.compare_digest(self.headers.get("X-Sign-Token", ""), app.token):
                return self._send(403, b'{"message": "not allowed"}', "application/json")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(n, 1 << 20)) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._send(400, b'{"message": "bad request"}', "application/json")
            code, out = app.handle(urlparse(self.path).path, body)
            self._send(code, json.dumps(out).encode(), "application/json")
    return H


def serve(app: SignApp, port: int = 0, open_browser: bool = True) -> None:
    port_ref = [port]
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app, port_ref))
    port_ref[0] = srv.server_address[1]
    url = f"http://127.0.0.1:{port_ref[0]}/?t={app.token}"
    print(f"Sign for release: {url}\n(this computer only; Ctrl-C here closes it. A signing key with a passphrase "
          f"asks for it in this window.)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def page(token: str) -> str:
    return PAGE.replace("@TOKEN@", html.escape(json.dumps(token), quote=False))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign for release</title>
<style>
.pbar{height:14px;border-radius:7px;background:rgba(127,127,127,.25);overflow:hidden;margin-top:12px}
#pfill{height:100%;width:0;background:linear-gradient(90deg,#4fb3e8,#7fd17f);transition:width .6s ease}
#pfill.bad{background:#d55}
#pending button.on{outline:2px solid #4fb3e8;font-weight:600}
:root{--bg:#f6f6f4;--fg:#1d1d1b;--muted:#666;--card:#fff;--line:#ddd;--ok:#1d7a3a;--bad:#b3261e;--accent:#2457a6}
@media (prefers-color-scheme: dark){:root{--bg:#141414;--fg:#eee;--muted:#aaa;--card:#1e1e1e;--line:#333;--ok:#5ccf7c;--bad:#ff7b72;--accent:#7aa7ff}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,system-ui,sans-serif;margin:0;padding:16px}
main{max-width:860px;margin:auto}h1{font-size:22px;margin:4px 0 2px}p.sub{color:var(--muted);margin:0 0 14px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:12px 0}
label{display:block;font-weight:600;margin:10px 0 4px}.row{display:flex;gap:8px;flex-wrap:wrap}
.row input{flex:1;min-width:180px}input{font:inherit;padding:7px 9px;border:1px solid var(--line);border-radius:7px;
background:var(--bg);color:var(--fg);box-sizing:border-box;width:100%}.row input{width:auto}
button{font:inherit;padding:7px 14px;border-radius:7px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent)}button:disabled{opacity:.45;cursor:default}
.hint{color:var(--muted);font-size:13px}.msg{font-weight:600;margin:4px 0 10px}.msg.ok{color:var(--ok)}.msg.bad{color:var(--bad)}
ul.checks{list-style:none;padding:0;margin:0}ul.checks li{padding:4px 0;border-top:1px solid var(--line)}
.pass{color:var(--ok);font-weight:700}.fail{color:var(--bad);font-weight:700}.serial{font:600 20px ui-monospace,Menlo,monospace}
code,.mono{font-family:ui-monospace,Menlo,monospace;font-size:13px;word-break:break-all}details{margin-top:8px}
pre{white-space:pre-wrap;font-size:12px;max-height:260px;overflow:auto}.hide{display:none}
</style></head><body><main>
<h1>Sign for release</h1>
<p class="sub">A finished TIFF becomes a signed artwork release with the observatory's signing engine. A dry run always comes
first and writes nothing; signing for real is offered only after it passes.</p>

<section id="settings"><div class="hint">Loading the settings …</div></section>

<section id="pending" class="hide"></section>

<section>
<label for="image">Finished TIFF</label>
<div class="row"><input id="image" placeholder="/path/to/picture.tif"><button data-pick="tiff" data-for="image">Choose…</button></div>
<label for="xisf">Its XISF master <span class="hint">(read only: for the sky position and date)</span></label>
<div class="row"><input id="xisf" placeholder="/path/to/master.xisf (optional if it sits next to the TIFF with the same name)">
<button data-pick="xisf" data-for="xisf">Choose…</button></div>
<label for="title">Title</label><input id="title" placeholder="e.g. NGC 2264 Cone and Christmas Tree">
<p class="hint">A title never names a place: one that does is refused.</p>
<div class="row" style="margin-top:8px"><label>Title goes <select id="title_pos"><option value="lower_left" selected>bottom left</option><option value="lower_right">bottom right</option><option value="upper_left">top left</option><option value="upper_right">top right</option></select></label>
<label>Signature line goes <select id="artist_pos"><option value="lower_left">bottom left</option><option value="lower_right" selected>bottom right</option><option value="upper_left">top left</option><option value="upper_right">top right</option></select></label></div>
<p class="hint">Pick the same corner for both and they stack there (the title is the first line). Your last choice is kept.</p>
<details id="manual"><summary>Sky position and date by hand <span class="hint">(only when the master does not have them)</span></summary>
<div class="row" style="margin-top:8px"><input id="ra" placeholder="RA: degrees, or HH MM SS"><input id="dec" placeholder="Dec: degrees, or +DD MM SS"></div>
<label for="date_obs">DATE-OBS <span class="hint">(start of the observation, ISO 8601 in UTC, e.g. 2026-11-20T03:12:00)</span></label>
<input id="date_obs" placeholder="2026-11-20T03:12:00"></details>
<div class="row" style="margin-top:14px"><button id="preview" class="primary">Dry run</button>
<button id="sign" disabled>Sign for release</button></div>
<div id="prog" class="hide" aria-live="polite"><div class="pbar"><div id="pfill"></div></div>
<div class="hint" id="ptext"></div></div>
</section>

<section id="result" class="hide"></section>

<section><label for="signed">Check a finished release</label>
<div class="row"><input id="signed" placeholder="/path/to/RELEASE_ASO/picture_signed.tif"><button data-pick="signed" data-for="signed">Choose…</button>
<button id="check">Check</button></div><div id="checked"></div></section>
</main>
<script>
const TOKEN = @TOKEN@;
const $ = id => document.getElementById(id);
const FIELDS = ["image", "xisf", "title", "ra", "dec", "date_obs", "title_pos", "artist_pos"];
let preview = null;
function esc(s){return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));}
async function api(path, body){
  const r = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json","X-Sign-Token":TOKEN}, body:JSON.stringify(body||{})});
  return r.json();
}
function form(){const o={}; FIELDS.forEach(f => o[f] = $(f).value.trim()); return o;}
function checks(list){
  if(!list || !list.length) return "";
  return '<ul class="checks">' + list.map(c => `<li><span class="${c.passed?"pass":"fail"}">${c.passed?"✓ PASS":"✗ FAIL"}</span> ${esc(c.check)}`
    + (c.detail ? ` <span class="hint">${esc(c.detail)}</span>` : "") + "</li>").join("") + "</ul>";
}
function outputs(o){
  const keys = Object.keys(o||{}); if(!keys.length) return "";
  const priv = k => ["star_log","star_overlay","bits_overlay"].includes(k);
  return "<label>Files</label><ul class='checks'>" + keys.map(k => `<li>${esc(k)}${priv(k)?' <span class="hint">(private: do not share)</span>':""}<br><span class="mono">${esc(o[k])}</span></li>`).join("") + "</ul>";
}
function show(r, which){
  const box = $("result"); box.classList.remove("hide");
  let h = `<div class="hint">${which} · ${esc(r.when)}</div><p class="msg ${r.ok?"ok":"bad"}">${esc(r.message)}</p>`;
  if(r.full_serial) h += `<div class="hint">${r.dry_run?"Serial it would give":"Catalog serial"}</div><div class="serial">${esc(r.full_serial)}</div>`;
  h += checks(r.checks);
  if(!r.dry_run) h += outputs(r.outputs);
  if(r.log && r.log.length) h += `<details><summary>The engine's own lines</summary><pre>${esc(r.log.join("\n"))}</pre></details>`;
  box.innerHTML = h;
  if(r.missing && r.missing.length) $("manual").open = true;
}
async function loadSettings(){
  const s = await api("/api/settings");
  let h = `<div class="hint">Catalog: <span class="mono">${esc(s.catalog || "not chosen")}</span> · Signing key: <span class="mono">${esc(s.key || "none (no Ed25519 signature)")}</span> · Output: <span class="mono">${esc(s.out_dir)}</span></div>`;
  if(s.problems.length) h += `<p class="msg bad">${s.problems.map(esc).join("<br>")}</p>`;
  $("settings").innerHTML = h;
  $("preview").disabled = s.problems.length > 0;
}
FIELDS.forEach(f => $(f).addEventListener("input", () => { preview = null; $("sign").disabled = true; }));
// the signing can go in any corner, or several lines stacked in one corner: the corners are kept for next time.
// There is no place tickbox: a title never names a place (refused if it does)
["title_pos", "artist_pos"].forEach(k => {
  try { const v = localStorage.getItem("sign-" + k); if(v && [...$(k).options].some(o => o.value === v)) $(k).value = v; } catch(e) {}
  $(k).addEventListener("change", () => { try { localStorage.setItem("sign-" + k, $(k).value); } catch(e) {}
    preview = null; $("sign").disabled = true; if($("title").value.trim() && $("image").value.trim()) $("preview").onclick(); });
});
document.querySelectorAll("[data-pick]").forEach(b => b.onclick = async () => {
  const r = await api("/api/choose", {kind: b.dataset.pick});
  if(r.path){ $(b.dataset.for).value = r.path; $(b.dataset.for).dispatchEvent(new Event("input")); }
});
// one dry run at a time, and the last one always matches what is on screen. A change made while one
// runs (another picture, the title, a corner) waits for it, then runs again; an older result never turns Sign on.
// a progress bar of signing: the engine's own steps, polled while a run goes
let progT = null;
function progStart(){
  $("prog").classList.remove("hide"); clearInterval(progT);
  $("pfill").style.width = "2%"; $("pfill").classList.remove("bad"); $("ptext").textContent = "Starting …";
  let seen = false;                                     // the last run's end is not this one's
  const tick = async () => {
    let p; try { p = await api("/api/progress"); } catch(e) { return; }
    if(!p || p.pct === undefined) return;
    if(p.running) seen = true; else if(!seen) return;
    $("pfill").style.width = p.pct + "%"; $("pfill").classList.toggle("bad", /Failed|Stopped/.test(p.step || ""));
    const what = p.dry_run ? "Dry run" : "Signing";
    $("ptext").textContent = `${what}: ${p.step} · ${p.pct}% · ${Math.floor((p.elapsed_s||0)/60)}:${String((p.elapsed_s||0)%60).padStart(2,"0")}`;
  };
  tick(); progT = setInterval(tick, 700);
}
async function progStop(){ clearInterval(progT); progT = null;
  try { const p = await api("/api/progress"); if(p && p.pct !== undefined){ $("pfill").style.width = p.pct + "%";
    $("pfill").classList.toggle("bad", p.ok === false);
    $("ptext").textContent = `${p.dry_run ? "Dry run" : "Signing"}: ${p.ok === false ? "stopped (see the message)" : "finished"} in ${Math.floor((p.elapsed_s||0)/60)}:${String((p.elapsed_s||0)%60).padStart(2,"0")}`; } } catch(e) {} }
let dryBusy = false, dryAgain = false;
$("preview").onclick = async () => {
  const sb = $("sign"); sb.disabled = true; preview = null;
  if(sb.dataset.armed){ delete sb.dataset.armed; clearTimeout(sb._t); sb.textContent = sb.dataset.label; }
  if(dryBusy){ dryAgain = true; return; }
  dryBusy = true;
  show({ok:true, message:"Dry run going: the engine is reading and checking the picture (a large TIFF takes a minute) …", when:""}, "Dry run");
  try {
    for(;;){
      dryAgain = false;
      const sent = form(), key = JSON.stringify(sent);
      progStart();
      let r = await api("/api/preview", sent);
      for(let n = 0; r && r.ok === false && /already going/.test(r.message || "") && n < 60; n++){   // another run on this computer
        await new Promise(res => setTimeout(res, 3000)); r = await api("/api/preview", sent);
      }
      await progStop();
      if(dryAgain || JSON.stringify(form()) !== key) continue;   // changed meanwhile: check what is on screen now
      show(r, "Dry run");
      if(r.ok && r.preview_id){ preview = {id:r.preview_id, form:sent, serial:r.full_serial}; $("sign").disabled = false; }
      break;
    }
  } finally { clearInterval(progT); dryBusy = false; }
};
$("sign").onclick = async () => {
  if(!preview) return;
  // some embedded browsers drop confirm() boxes, so the confirmation is on the page: the first press arms the
  // button, the second signs
  const b = $("sign");
  if(!b.dataset.armed){
    b.dataset.armed = "1"; b.dataset.label = b.textContent;
    b.textContent = `Confirm: sign "${preview.form.title}" as ${preview.serial}`;
    b.classList.add("primary"); clearTimeout(b._t);
    b._t = setTimeout(() => { delete b.dataset.armed; b.textContent = b.dataset.label; }, 15000);
    return;
  }
  delete b.dataset.armed; clearTimeout(b._t); b.textContent = b.dataset.label;
  $("sign").disabled = true; $("preview").disabled = true;
  show({ok:true, message:"Signing …", when:""}, "Sign for release");
  progStart();
  try { const r = await api("/api/sign", {...preview.form, preview_id: preview.id, pending_id: pendingId}); await progStop(); show(r, "Sign for release");
        if(r.rig) $("result").insertAdjacentHTML("beforeend", `<p class="hint">${esc(r.rig)}</p>`);
        if(r.ok){ pendingId = ""; autoPick = false; loadPending(); }   // the "Signed" message stays; the next one waits
        if(r.ok && r.outputs && r.outputs.tif) $("signed").value = r.outputs.tif; }
  finally { clearInterval(progT); preview = null; $("preview").disabled = false; }
};
$("check").onclick = async () => {
  $("checked").innerHTML = '<p class="hint">Checking …</p>';
  const r = await api("/api/check", {signed: $("signed").value.trim()});
  $("checked").innerHTML = `<p class="msg ${r.ok?"ok":"bad"}">${esc(r.message)}</p>` + checks(r.checks);
};
let pendingId = "";
const typedTitle = {};   // a title typed by hand, kept for that picture only
document.addEventListener("input", ev => { if(ev.target && ev.target.id === "title" && pendingId) typedTitle[pendingId] = ev.target.value; });
let autoPick = true;
async function loadPending(){
  const r = await api("/api/pending"); const list = r.pending || [];
  const box = $("pending"); box.classList.toggle("hide", !list.length);
  box.innerHTML = "<label>Approved on the Gallery</label><p class='hint'>Choose one: its picture, master, position and date are filled in from what processing recorded. The title is filled in and the dry run runs by itself: check it, then press Sign.</p>"
    + list.map(e => `<div class="row" style="margin:6px 0"><button data-pid="${esc(e.id)}">${esc(e.object || "")}: ${esc(e.path.split("/").pop())}</button>`
      + `<button data-dismiss="${esc(e.id)}" title="Not this one: the Gallery shows it as not signed">Dismiss</button>`
      + `<span class="hint">${e.date_obs ? "first frame " + esc(e.date_obs) + " UTC" : "no date recorded: type it below"}${e.inherited ? " · provenance borrowed from the newest stack in the folder" : ""}</span></div>`).join("");
  box.querySelectorAll("[data-pid]").forEach(b => b.onclick = () => {
    const e = list.find(x => x.id === b.dataset.pid); pendingId = e.id;
    ["image","xisf","ra","dec","date_obs"].forEach(k => { $(k).value = e[k] || ""; });
    // automatic: the title filled in, the dry run run at once; only Sign is left
    // each picture brings its own title
    $("title").value = typedTitle[e.id] !== undefined ? typedTitle[e.id] : (e.title || e.object || "");
    box.querySelectorAll("[data-pid]").forEach(x => x.classList.toggle("on", x.dataset.pid === e.id));
    $("result").innerHTML = "";
    preview = null; $("sign").disabled = true;
    if($("title").value.trim() && $("image").value.trim()) $("preview").onclick(); else $("title").focus();
  });
  // the first waiting picture is picked by itself when the page opens (nothing to choose when there is one)
  // the first picture is picked by itself only when the page opens, never right after a signing (else the next
  // picture's message right after a signing reads as if the signed one failed)
  box.querySelectorAll("[data-pid]").forEach(x => x.classList.toggle("on", x.dataset.pid === pendingId));
  if(list.length && !pendingId && autoPick){ const first = box.querySelector("[data-pid]"); if(first) first.onclick(); }
  else if(list.length && !pendingId) box.insertAdjacentHTML("beforeend", "<p class='hint'>Pick the next picture when you are ready.</p>");
  box.querySelectorAll("[data-dismiss]").forEach(b => b.onclick = async () => {
    if(!b.dataset.armed){ b.dataset.armed = "1"; b.textContent = "Confirm dismiss (nothing is signed)"; return; }
    const r = await api("/api/pending/dismiss", {pending_id: b.dataset.dismiss}); $("result").innerHTML = `<p class="msg">${esc(r.message)}</p>`; if(pendingId === b.dataset.dismiss) pendingId = ""; loadPending();
  });
}
loadSettings(); loadPending(); setInterval(loadPending, 30000);
</script></body></html>
"""
