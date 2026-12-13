// AstroCave → PixInsight: from an integrated, linear colour stack to a finished picture, unattended.
// Reads <job.json>: {work, name, ra_deg, dec_deg, focal_mm, pixel_um}. Every stage is saved in <work>/process/:
//   1_crop  2_abe  3_spcc (plate-solved, colour-calibrated: the science-grade linear master)  4_nr (deconvolved /
//   noise-reduced)  5_stretched  6_final (.xisf, .tif 16-bit, .jpg)
// The deconvolution and noise reduction tools are used when PixInsight has them registered; otherwise the
// built-in MultiscaleLinearTransform noise reduction stands in. Status in <work>/status.json.
#include <pjsr/DataType.jsh>
#include <pjsr/UndoFlag.jsh>
// the solver as a library, set up exactly as PixInsight's own BatchFrameAcquisition script does
#include <pjsr/FrameStyle.jsh>
#include <pjsr/Sizer.jsh>
#include <pjsr/TextAlign.jsh>
#include <pjsr/StdIcon.jsh>
#include <pjsr/StdButton.jsh>
#define USE_SOLVER_LIBRARY true
#define SETTINGS_MODULE "ASTROCAVE"
#define STAR_CSV_FILE   File.systemTempDirectory + "/astrocave-stars.csv"
#define TITLE "AstroCave processing"
#include "@PI_ROOT@/src/scripts/AdP/WCSmetadata.jsh"
#include "@PI_ROOT@/src/scripts/AdP/AstronomicalCatalogs.jsh"
#include "@PI_ROOT@/src/scripts/AdP/CommonUIControls.js"
#include "@PI_ROOT@/src/scripts/AdP/ImageSolver.js"
#include "@PI_ROOT@/src/scripts/AdP/SearchCoordinatesDialog.js"

var job = JSON.parse(File.readTextFile("@SCRIPTS@/job.json"));
var W = job.work, OUT = W + "/process", NAME = job.name;
function writeText(p, s) { var f = new File; f.createForWriting(p); f.outText(s); f.close(); }
var log = [];
function status(step, extra) {
   var o = { step: step, utc: (new Date()).toISOString(), log: log };
   if (extra) for (var k in extra) o[k] = extra[k];
   writeText(W + "/status.json", JSON.stringify(o));
   console.writeln("<b>AstroCave:</b> " + step);
}
function save(w, stage, also) {
   var p = OUT + "/" + NAME + "_" + stage;
   w.saveAs(p + ".xisf", false, false, false, false);
   (also || []).forEach(function (ext) { w.saveAs(p + ext, false, false, false, false); });
   log.push(stage + " saved");
}
function has(processName) { try { return typeof eval(processName) === "function"; } catch (e) { return false; } }


// finish2: the OSC workflow taught in common PixInsight tutorial series (against a noisy, grainy
// background): from the colour-calibrated linear master (3_color), sharpen and denoise linear
// (colour noise separately), take the stars out (the star removal tool), stretch the starless galaxy on its own to a darker
// background, denoise again lightly, add contrast and colour only where the galaxy is (a luminance mask), stretch the
// stars gently on their own, then screen them back in. Writes 7_v2 beside 6_final; nothing earlier is changed.
var STEPS = [];
console.beginLog();
function dumpConsole() { try { writeText(W + '/finish2-console.txt', console.endLog().toString()); } catch (e) {} }
function step(s) { STEPS.push(s); log.push(s); status(s); }
function stats(view) { var i = view.image; return { med: i.median(), mad: i.MAD() * 1.4826 }; }
// the darkest patch of sky (SH2-229): on a field filled with faint nebula the whole-image median is not
// sky, and neutralizing against it takes red out of the true sky (teal); a hand-made SPCC used a small dark patch
function darkestPatch(img, n) {
   var cols = 16, rows = 12, bw = Math.floor(img.width / cols), bh = Math.floor(img.height / rows), best = null;
   for (var r = 1; r < rows - 1; ++r) for (var c = 1; c < cols - 1; ++c) {   // not the outermost ring (edges, vignetting)
      var rect = new Rect(c * bw, r * bh, c * bw + bw, r * bh + bh), m = 0;
      for (var ch = 0; ch < img.numberOfChannels; ++ch) { img.selectedChannel = ch; img.selectedRect = rect; m += img.median(); }
      if (best === null || m < best.m) best = { m: m, rect: rect };
   }
   img.resetSelections();
   var cx = (best.rect.x0 + best.rect.x1) / 2, cy = (best.rect.y0 + best.rect.y1) / 2, h = (n || 64) / 2;
   return new Rect(Math.round(cx - h), Math.round(cy - h), Math.round(cx + h), Math.round(cy + h));
}
function htTo(view, target) {
   var s = stats(view), c0 = Math.max(0, s.med - 2.8 * s.mad);
   var HT = new HistogramTransformation;
   HT.H = [[0, 0.5, 1, 0, 1], [0, 0.5, 1, 0, 1], [0, 0.5, 1, 0, 1], [c0, Math.mtf(target, s.med - c0), 1, 0, 1], [0, 0.5, 1, 0, 1]];
   HT.executeOn(view);
}
function pm(view, expr, newId, gray) {
   var P = new PixelMath;
   P.expression = expr; P.useSingleExpression = true; P.rescale = false; P.truncate = true;
   if (newId) { P.createNewImage = true; P.newImageId = newId; P.showNewImage = false;
                P.newImageColorSpace = gray ? PixelMath.prototype.Gray : PixelMath.prototype.SameAsTarget; }
   P.executeOn(view);
   return newId ? ImageWindow.windowById(newId) : null;
}
try {
   var LIN = OUT + "/" + NAME + "_nebula_linear.xisf";   // sharpened and denoised: kept, so a rerun starts here
   var resume = File.exists(LIN);
   var w = ImageWindow.open(resume ? LIN : OUT + "/" + NAME + "_3_color.xisf")[0];
   var v = w.mainView; v.id = "galaxy";
   if (!resume) {
   // the deconvolution gate (blurx_gate.py) may say no (too few sharp stars to learn from): then only
   // deconvolution is skipped; noise reduction, star removal and the rest of this finish run as usual
   if (job.use_bxt === false) step("deconvolution skipped (the deconvolution gate: " + (job.bxt_why || "no") + ")");
   else {
   step("deconvolution (BlurXTerminator: stars 0.25, detail 0.40)");
   var bxt = new BlurXTerminator;
   bxt.correct_only = false; bxt.sharpen_stars = 0.25; bxt.adjust_star_halos = 0.0;
   bxt.auto_nonstellar_psf = true; bxt.sharpen_nonstellar = 0.40;
   if (!bxt.executeOn(v)) throw new Error('bxt failed (licence? see PixInsight console)');
   }
   step("linear noise reduction (NoiseXTerminator: brightness 0.80, colour 0.95)");
   var nxt = new NoiseXTerminator;
   nxt.enable_color_separation = true; nxt.denoise_intensity = 0.90; nxt.denoise_color = 0.95;
   nxt.denoise = 0.90; nxt.detail = 0.15; nxt.iterations = 2;   // nebula: a little more (grain 3.0 vs 2.05 for a reference)
   if (!nxt.executeOn(v)) throw new Error('nxt failed (licence? see PixInsight console)');
   w.saveAs(LIN, false, false, false, false);
   }

   // v3 (after v2's lost stars and burnt core): stretch the whole image first, as the tutorials do, then
   // take the stars out of the stretched image and keep them by unscreening, so they go back exactly as stretched
   // the house colour: SPCC in PixInsight 1.9.6 with the local Gaia DR3/SP data balances greener
   // than the SPCC of a reference release (run on its own calibrated image it asks for R 0.857, B 0.931); measured
   // on the stars of SH2-229 against that reference: red x1.128, blue x0.922; skies then set equal again
   step("house colour: red x1.128, blue x0.922, skies equal");
   var hc = new PixelMath; hc.useSingleExpression = false; hc.rescale = false; hc.truncate = true;
   hc.expression = "$T * 1.128"; hc.expression1 = "$T"; hc.expression2 = "$T * 0.922";
   if (!hc.executeOn(v)) throw new Error("house colour failed");
   var bimg = v.image, bm = [], sky = darkestPatch(bimg, 64);   // the true sky, not the nebula-filled median
   for (var bc = 0; bc < 3; ++bc) { bimg.selectedChannel = bc; bimg.selectedRect = sky; bm.push(bimg.median()); }
   bimg.resetSelections();
   var lo = Math.min(bm[0], bm[1], bm[2]);
   var eq = new PixelMath; eq.useSingleExpression = false; eq.rescale = false; eq.truncate = true;
   eq.expression = "$T - " + (bm[0] - lo).toFixed(7); eq.expression1 = "$T - " + (bm[1] - lo).toFixed(7);
   eq.expression2 = "$T - " + (bm[2] - lo).toFixed(7);
   if (!eq.executeOn(v)) throw new Error("sky balance failed");
   step("stretch the whole image (arcsinh 30, then background 12 then 20 %: nebula preset)");
   var img = v.image;
   var asx = new ArcsinhStretch; asx.stretch = 30; asx.protectHighlights = true;
   asx.blackPoint = Math.max(0, img.median() - 2.8 * img.MAD() * 1.4826);
   asx.executeOn(v);
   htTo(v, 0.12); htTo(v, 0.20);   // nebula preset: the faint glow kept, two gentle steps (galaxy: 0.08)
   pm(v, "$T", "full");
   step("star removal on the stretched image (StarXTerminator)");
   var sxt = new StarXTerminator; sxt.output_stars = false; sxt.unscreen = false; sxt.remove_stars = true;
   if (!sxt.executeOn(v)) throw new Error("sxt failed (licence? see PixInsight console)");
   var sw = pm(ImageWindow.windowById("full").mainView, "max(0, min(1, 1 - (1 - $T)/max(1e-6, 1 - galaxy)))", "stars");
   log.push("stars layer max " + sw.mainView.image.maximum().toFixed(3));
   w.saveAs(OUT + "/" + NAME + "_nebula_starless_raw.jpg", false, false, false, false);

   step("noise reduction on the starless nebula (NoiseXTerminator 0.80)");
   var nxt2 = new NoiseXTerminator;
   nxt2.enable_color_separation = true; nxt2.denoise_intensity = 0.80; nxt2.denoise_color = 0.90;
   nxt2.denoise = 0.80; nxt2.detail = 0.20; nxt2.iterations = 1;
   if (!nxt2.executeOn(v)) throw new Error("nxt2 failed");

   step("colour and local contrast inside a soft galaxy mask; background held dark");
   var bg = stats(v).med;
   var mw = pm(v, "mtf(0.35, max(0, min(1, (($T[0]+$T[1]+$T[2])/3 - " + (bg * 1.02).toFixed(5) + ") / " +
                  (0.45 - bg).toFixed(5) + ")))", "gmask", true);
   var cv = new Convolution; cv.mode = Convolution.prototype.Parametric; cv.sigma = 12; cv.shape = 2; cv.aspectRatio = 1;
   cv.executeOn(mw.mainView);
   w.mask = mw; w.maskVisible = false; w.maskInverted = false; w.maskEnabled = true;
   var lhe = new LocalHistogramEqualization; lhe.radius = 128; lhe.slopeLimit = 1.3; lhe.amount = 0.30;
   lhe.executeOn(v);
   // STANDARD finish (v6, chosen as the standard): v3 with the v5 colour steps: the colour built up in three small steps inside the
   // mask, as in v5, then a light noise pass so the colour does not lift grain
   for (var k = 0; k < 3; ++k) {
      var cs = new CurvesTransformation; cs.S = [[0, 0], [0.5, 0.62], [1, 1]];
      cs.St = CurvesTransformation.prototype.AkimaSubsplines; cs.executeOn(v);
   }
   w.removeMask();
   var n3 = new NoiseXTerminator; n3.enable_color_separation = true; n3.denoise_intensity = 0.30; n3.denoise_color = 0.80;
   n3.denoise = 0.40; n3.detail = 0.15; n3.iterations = 1;
   if (!n3.executeOn(v)) throw new Error("NoiseXTerminator after colour failed");
   var cdark = new CurvesTransformation;
   cdark.K = [[0, 0], [1, 1]];   // nebula preset: no darkening curve
   cdark.Kt = CurvesTransformation.prototype.AkimaSubsplines; cdark.executeOn(v);
   var scnr = new SCNR; scnr.amount = 0.70; scnr.protectionMethod = SCNR.prototype.AverageNeutral;
   scnr.colorToRemove = SCNR.prototype.Green; scnr.executeOn(v);
   w.saveAs(OUT + "/" + NAME + "_nebula_starless.jpg", false, false, false, false);

   step("stars: a little colour, slightly smaller, then back in (screen)");
   var sv = sw.mainView;
   var css = new CurvesTransformation; css.S = [[0, 0], [0.5, 0.68], [1, 1]];   // v6: the star colour of v5
   css.St = CurvesTransformation.prototype.AkimaSubsplines; css.executeOn(sv);
   pm(v, "~((~$T)*(~(0.9*" + sv.id + ")))");
   w.saveAs(OUT + "/" + NAME + "_nebula.xisf", false, false, false, false);
   w.setSampleFormat(16, false);
   w.saveAs(OUT + "/" + NAME + "_nebula.tif", false, false, false, false);
   w.saveAs(OUT + "/" + NAME + "_nebula.jpg", false, false, false, false);
   ImageWindow.windows.forEach(function (x) { x.forceClose(); });
   dumpConsole();
   status("done", { result: OUT + "/" + NAME + "_nebula" });
} catch (e) {
   log.push("error: " + e);
   dumpConsole();
   status("failed", { error: e.toString() });
   ImageWindow.windows.forEach(function (x) { x.forceClose(); });
}
