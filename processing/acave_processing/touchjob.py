"""A Gallery touch-up with the AI tools.

The touch-up offers Star reduction, Remove stars, Denoise, Sharpen and HDR. Here they are PixInsight processes on
this computer: the deconvolution tool (sharpen), the noise reduction tool (denoise), the star removal tool (star
reduction: the stars put back fainter over the starless picture; remove stars: the starless picture), and
HDRMultiscaleTransform (HDR: the bright core brought back, blended in part as in the v8 finish). Then the rest of the
recipe (crop, angle, turns, flips, brightness, contrast, saturation, curves) is the rig's own code (acave_api.touchup,
shipped with this companion), so the picture is the one the page showed. The new 16-bit TIF and its .touch.json go
back to the rig beside the original, which is never changed.
"""
from __future__ import annotations

import json
import shutil
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

SCRIPT = r"""
// AstroCave touch-up: the AI tools (written by touchjob.py for one job)
var J = %(job)s;
function writeText(p, s) { var f = new File; f.createForWriting(p); f.outText(s); f.close(); }
function status(step, extra) { var o = { step: step }; if (extra) for (var k in extra) o[k] = extra[k];
   writeText(J.status, JSON.stringify(o)); console.writeln("<b>AstroCave touch-up:</b> " + step); }
function pm(view, expr, newId) {
   var P = new PixelMath; P.expression = expr; P.useSingleExpression = true; P.rescale = false; P.truncate = true;
   if (newId) { P.createNewImage = true; P.newImageId = newId; P.showNewImage = false;
                P.newImageColorSpace = PixelMath.prototype.SameAsTarget; }
   P.executeOn(view); return newId ? ImageWindow.windowById(newId) : null; }
try {
   var w = ImageWindow.open(J.input)[0]; w.mainView.id = "src"; var v = w.mainView;
   if (J.sharpen > 0) {
      status("sharpen (BlurXTerminator " + J.sharpen + ")");
      var bxt = new BlurXTerminator; bxt.correct_only = false; bxt.auto_nonstellar_psf = true;
      bxt.sharpen_stars = 0.5 * J.sharpen / 100; bxt.adjust_star_halos = 0; bxt.sharpen_nonstellar = 0.9 * J.sharpen / 100;
      if (!bxt.executeOn(v)) throw new Error("BlurXTerminator failed (licence? see PixInsight's console)");
   }
   if (J.denoise > 0) {
      status("denoise (NoiseXTerminator " + J.denoise + ")");
      var nxt = new NoiseXTerminator; nxt.enable_color_separation = true; nxt.denoise = 0.9 * J.denoise / 100;
      nxt.denoise_intensity = 0.9 * J.denoise / 100; nxt.denoise_color = Math.min(0.95, J.denoise / 100); nxt.detail = 0.15;
      nxt.iterations = 1;
      if (!nxt.executeOn(v)) throw new Error("NoiseXTerminator failed");
   }
   if (J.remove_stars || J.star_reduction > 0) {
      status(J.remove_stars ? "remove stars (StarXTerminator)" : "star reduction (StarXTerminator " + J.star_reduction + ")");
      var orig = pm(v, "$T", "orig");
      var sxt = new StarXTerminator; sxt.output_stars = false; sxt.unscreen = false; sxt.remove_stars = true;
      if (!sxt.executeOn(v)) throw new Error("StarXTerminator failed");
      if (!J.remove_stars) {   // the stars alone (unscreened), put back at k over the starless picture
         var k = (1 - 0.9 * J.star_reduction / 100).toFixed(4);
         pm(v, "max(0, min(1, 1 - (1 - orig)/max(1e-6, 1 - $T)))", "stars");
         pm(v, "1 - (1 - $T)*(1 - " + k + "*stars)");
         ImageWindow.windowById("stars").forceClose();
      }
      orig.forceClose();
   }
   if (J.hdr) {
      status("HDR (HDRMultiscaleTransform, 6 layers, blended 0.6)");
      pm(v, "$T", "prehdr");
      var hdr = new HDRMultiscaleTransform; hdr.numberOfLayers = 6; hdr.numberOfIterations = 1;
      hdr.toLightness = true; hdr.preserveHue = true; hdr.lightnessMask = true; hdr.executeOn(v);
      pm(v, "0.6*$T + 0.4*prehdr");
      ImageWindow.windowById("prehdr").forceClose();
   }
   w.setSampleFormat(16, false);
   w.saveAs(J.output, false, false, false, false);
   w.forceClose();
   status("done");
} catch (e) { status("failed", { error: String(e) }); }
"""


def _import_rig():
    for p in (HERE, HERE.parent / "phase4"):
        if (p / "acave_api" / "touchup.py").exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from acave_api import touchup  # noqa: PLC0415
    return touchup


def available() -> bool:
    try:
        _import_rig()
        return True
    except Exception:  # noqa: BLE001 - an older acave_api beside the companion
        return False


def run(job: dict, rig, work: Path, report, pi_program: str) -> str:
    """Fetch the picture, run the AI tools in PixInsight, then the rest of the recipe; send both files back."""
    from . import pixinsight  # noqa: PLC0415
    touchup = _import_rig()
    params = dict(job.get("params") or {})
    recipe = touchup.clean_recipe(params.get("recipe"))
    out_name = str(params.get("out_name") or "")
    if not out_name.endswith(".tif"):
        raise RuntimeError("the job does not name its new picture")
    src_rel = job["files"][0]
    d = Path(work) / f"touch-{job['id']}"
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        report("fetching the picture from the rig", 0.02)
        src = d / ("source" + Path(src_rel).suffix.lower())
        rig.get_file(src_rel, src)
        ai_out, status = d / "ai.tif", d / "status.json"
        spec = {"input": str(src), "output": str(ai_out), "status": str(status),
                "sharpen": recipe["sharpen"], "denoise": recipe["denoise"], "star_reduction": recipe["star_reduction"],
                "remove_stars": recipe["remove_stars"], "hdr": recipe["hdr"]}
        script = d / "touchup.js"
        script.write_text(SCRIPT % {"job": json.dumps(spec)})
        report("PixInsight: " + touchup.describe({**touchup.default_recipe(), **{k: recipe[k] for k in touchup.AI_KEYS}}), 0.1)
        pixinsight.run(pi_program, script, timeout=3600)
        st = json.loads(status.read_text()) if status.exists() else {}
        if st.get("step") != "done" or not ai_out.is_file():
            raise RuntimeError(f"PixInsight: {st.get('error') or st.get('step') or 'the script did not run'}")
        report("crop, angle and colour", 0.8)
        rest = dict(recipe, **{k: (False if isinstance(recipe[k], bool) else 0) for k in touchup.AI_KEYS})
        out = d / out_name
        info = touchup.apply(ai_out, out, rest)
        rec = dict(params.get("record") or {}, made_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   where=f"processing computer {socket.gethostname()}", width=info["width"], height=info["height"],
                   seconds=round(time.time() - t0, 1),
                   ai_tools="PixInsight: BlurXTerminator (sharpen), NoiseXTerminator (denoise), "
                            "StarXTerminator (stars), HDRMultiscaleTransform (HDR)")
        report("sending the new picture to the rig", 0.9)
        rig.put_result(job["id"], out_name, job.get("token", ""), out.read_bytes())
        side = out_name[:-4] + touchup.SIDECAR
        rig.put_result(job["id"], side, job.get("token", ""), json.dumps(rec, indent=1).encode())
        return json.dumps({"files": [out_name, side], "seconds": rec["seconds"]})
    finally:
        shutil.rmtree(d, ignore_errors=True)
