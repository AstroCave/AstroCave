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
// v8: the v6 standard with
// every choice a job setting (job.finish), so each can be tested on the same master and the winners kept. With no
// settings it is the v6 standard. New: stars stretched and shrunk on their own layer (star_gamma, star_scale), the
// noise passes adjustable (nxt1/2/3), an HDR pass for bright cores (hdr_layers), luminance sharpening inside the
// object mask (usm), and the sky's black point by a target level instead of a fixed curve (sky_target).
var O = job.finish || {};
function opt(k, d) { return O[k] === undefined ? d : O[k]; }
// Adopted as the galaxy finish. The defaults are the v8 recipe (quality lab): deconvolution stars 0.35 halos -0.15,
// HDR 7 layers at 60 % in the object, stars gamma 1.25 x 0.85.
var TAG = opt("tag", "v8");
try {
   var LIN = OUT + "/" + NAME + "_" + TAG + "_linear.xisf";
   var w = ImageWindow.open(OUT + "/" + NAME + "_3_color.xisf")[0];
   var v = w.mainView; v.id = "galaxy";
   // the deconvolution gate (blurx_gate.py) may say no (too few sharp stars to learn from): then only
   // deconvolution is skipped; noise reduction, star removal and the rest of this finish run as usual
   if (job.use_bxt === false) step("deconvolution skipped (the deconvolution gate: " + (job.bxt_why || "no") + ")");
   else {
   step("deconvolution (BlurXTerminator: stars " + opt("bxt_stars", 0.35) + ", halos " + opt("bxt_halos", -0.15) + ", detail " + opt("bxt_detail", 0.40) + ")");
   var bxt = new BlurXTerminator;
   bxt.correct_only = false; bxt.sharpen_stars = opt("bxt_stars", 0.35); bxt.adjust_star_halos = opt("bxt_halos", -0.15);
   bxt.auto_nonstellar_psf = true; bxt.sharpen_nonstellar = opt("bxt_detail", 0.40);
   if (!bxt.executeOn(v)) throw new Error("bxt failed (licence? see PixInsight console)");
   }
   if (opt("nxt1", 0.80) > 0) {
      step("linear noise reduction (NoiseXTerminator " + opt("nxt1", 0.80) + ", detail " + opt("nxt_detail", 0.15) + ")");
      var nxt = new NoiseXTerminator;
      nxt.enable_color_separation = true; nxt.denoise_intensity = opt("nxt1", 0.80); nxt.denoise_color = 0.95;
      nxt.denoise = opt("nxt1", 0.80); nxt.detail = opt("nxt_detail", 0.15); nxt.iterations = 2;
      if (!nxt.executeOn(v)) throw new Error("nxt failed");
   }
   w.saveAs(LIN, false, false, false, false);

   step("stretch (arcsinh " + opt("arcsinh", 30) + ", background " + opt("bg_target", 0.08) + ")");
   var img = v.image;
   var asx = new ArcsinhStretch; asx.stretch = opt("arcsinh", 30); asx.protectHighlights = true;
   asx.blackPoint = Math.max(0, img.median() - 2.8 * img.MAD() * 1.4826);
   asx.executeOn(v);
   htTo(v, opt("bg_target", 0.08));
   pm(v, "$T", "full");
   step("star removal (StarXTerminator)");
   var sxt = new StarXTerminator; sxt.output_stars = false; sxt.unscreen = false; sxt.remove_stars = true;
   if (!sxt.executeOn(v)) throw new Error("sxt failed");
   var sw = pm(ImageWindow.windowById("full").mainView, "max(0, min(1, 1 - (1 - $T)/max(1e-6, 1 - galaxy)))", "stars");

   if (opt("nxt2", 0.45) > 0) {
      step("noise reduction on the starless image (NoiseXTerminator " + opt("nxt2", 0.45) + ")");
      var nxt2 = new NoiseXTerminator;
      nxt2.enable_color_separation = true; nxt2.denoise_intensity = opt("nxt2", 0.45) * 0.9; nxt2.denoise_color = 0.85;
      nxt2.denoise = opt("nxt2", 0.45); nxt2.detail = opt("nxt_detail2", 0.20); nxt2.iterations = 1;
      if (!nxt2.executeOn(v)) throw new Error("nxt2 failed");
   }
   var bg = stats(v).med;
   var mw = pm(v, "mtf(0.35, max(0, min(1, (($T[0]+$T[1]+$T[2])/3 - " + (bg * 1.2).toFixed(5) + ") / " +
                  (0.45 - bg).toFixed(5) + ")))", "gmask", true);
   var cv = new Convolution; cv.mode = Convolution.prototype.Parametric; cv.sigma = 12; cv.shape = 2; cv.aspectRatio = 1;
   cv.executeOn(mw.mainView);
   w.mask = mw; w.maskVisible = false; w.maskInverted = false; w.maskEnabled = true;
   if (opt("hdr_layers", 7) > 0) {
      step("bright core: HDRMultiscaleTransform (" + opt("hdr_layers", 7) + " layers) inside the object mask");
      var hdrAmt = opt("hdr_amount", 0.6);
      if (hdrAmt < 1) pm(v, "$T", "prehdr");
      var hdr = new HDRMultiscaleTransform; hdr.numberOfLayers = opt("hdr_layers", 7); hdr.numberOfIterations = 1;
      hdr.toLightness = true; hdr.preserveHue = true; hdr.lightnessMask = true; hdr.executeOn(v);
      // quality lab (M 33): full strength brought the arms and dust back but looked harsh: blended in part
      if (hdrAmt < 1) pm(v, hdrAmt + "*$T + " + (1 - hdrAmt).toFixed(3) + "*prehdr");
   }
   step("local contrast (LHE " + opt("lhe", 0.20) + ") and colour (" + opt("sat_steps", 3) + " steps) inside the mask");
   if (opt("lhe", 0.20) > 0) {
      var lhe = new LocalHistogramEqualization; lhe.radius = 128; lhe.slopeLimit = 1.3; lhe.amount = opt("lhe", 0.20);
      lhe.executeOn(v);
   }
   for (var k = 0; k < opt("sat_steps", 3); ++k) {
      var cs = new CurvesTransformation; cs.S = [[0, 0], [0.5, 0.62], [1, 1]];
      cs.St = CurvesTransformation.prototype.AkimaSubsplines; cs.executeOn(v);
   }
   if (opt("usm", 0) > 0) {
      step("sharpening (UnsharpMask " + opt("usm", 0) + ", luminance, inside the mask)");
      var us = new UnsharpMask; us.sigma = opt("usm_sigma", 1.5); us.amount = opt("usm", 0); us.useLuminance = true;
      us.deringing = true; us.deringingDark = 0.1; us.executeOn(v);
   }
   w.removeMask();
   if (opt("sky_chroma", 0) > 0) {
      // quality lab (NGC 7331): the blotches seen in the sky are colour, at large scales (night-to-night
      // differences, frames without flats), made visible by the stretch. Only the sky's chrominance is smoothed at those
      // scales: brightness, faint dust and the object (protected by the inverted object mask) keep every detail.
      var nL = opt("sky_chroma", 0), keep = opt("sky_chroma_keep", 2);
      step("sky colour mottle: chrominance layers " + (keep + 1) + "-" + nL + " removed outside the object");
      var mlt = new MultiscaleLinearTransform, L = [];
      for (var li = 0; li < nL; ++li) L.push([li < keep, true, 0.000, false, 3.000, 1.00, 1]);
      L.push([true, true, 0.000, false, 3.000, 1.00, 1]);   // the residual: the sky's overall colour stays
      mlt.layers = L; mlt.transform = MultiscaleLinearTransform.prototype.StarletTransform;
      mlt.toLuminance = false; mlt.toChrominance = true; mlt.linear = false;
      w.mask = mw; w.maskInverted = true; w.maskEnabled = true;
      mlt.executeOn(v);
      w.removeMask();
   }
   if (opt("nxt3", 0.40) > 0) {
      var n3 = new NoiseXTerminator; n3.enable_color_separation = true; n3.denoise_intensity = opt("nxt3", 0.40) * 0.75;
      n3.denoise_color = 0.80; n3.denoise = opt("nxt3", 0.40); n3.detail = 0.15; n3.iterations = 1;
      if (!n3.executeOn(v)) throw new Error("NoiseXTerminator after colour failed");
   }
   if (opt("sky_target", 0) > 0) {   // the sky put at a level (dark, never clipped): a smooth curve through it
      var s0 = stats(v).med, t = opt("sky_target", 0);
      step("sky black point: " + s0.toFixed(3) + " to " + t);
      var cd = new CurvesTransformation; cd.K = [[0, 0], [s0, t], [Math.min(0.9, s0 * 3), Math.min(0.9, s0 * 3)], [1, 1]];
      cd.Kt = CurvesTransformation.prototype.AkimaSubsplines; cd.executeOn(v);
   } else {
      var cdark = new CurvesTransformation;
      cdark.K = [[0, 0], [0.08, 0.065], [0.22, 0.22], [1, 1]];
      cdark.Kt = CurvesTransformation.prototype.AkimaSubsplines; cdark.executeOn(v);
   }
   var scnr = new SCNR; scnr.amount = 0.70; scnr.protectionMethod = SCNR.prototype.AverageNeutral;
   scnr.colorToRemove = SCNR.prototype.Green; scnr.executeOn(v);

   // the finished starless galaxy kept for later touch-ups (XISF float + 16-bit TIF)
   w.saveAs(OUT + "/" + NAME + "_" + TAG + "_starless.xisf", false, false, false, false);
   var slw = new ImageWindow(v.image.width, v.image.height, v.image.numberOfChannels, 16, false, v.image.isColor,
                             "starless16");
   slw.mainView.beginProcess(UndoFlag_NoSwapFile); slw.mainView.image.assign(v.image); slw.mainView.endProcess();
   slw.saveAs(OUT + "/" + NAME + "_" + TAG + "_starless.tif", false, false, false, false);
   slw.forceClose();
   step("stars: colour, gamma " + opt("star_gamma", 1.25) + ", scale " + opt("star_scale", 0.85) + ", screened back in");
   var sv = sw.mainView;
   var css = new CurvesTransformation; css.S = [[0, 0], [0.5, 0.68], [1, 1]];
   css.St = CurvesTransformation.prototype.AkimaSubsplines; css.executeOn(sv);
   if (opt("star_gamma", 1.25) != 1) pm(sv, "$T^" + opt("star_gamma", 1.25));   // >1: faint wings drop, stars look smaller
   pm(v, "~((~$T)*(~(" + opt("star_scale", 0.85) + "*" + sv.id + ")))");
   w.saveAs(OUT + "/" + NAME + "_" + TAG + ".xisf", false, false, false, false);
   w.setSampleFormat(16, false);
   w.saveAs(OUT + "/" + NAME + "_" + TAG + ".tif", false, false, false, false);
   w.saveAs(OUT + "/" + NAME + "_" + TAG + ".jpg", false, false, false, false);
   ImageWindow.windows.forEach(function (x) { x.forceClose(); });
   dumpConsole();
   status("done", { result: OUT + "/" + NAME + "_" + TAG });
} catch (e) {
   log.push("error: " + e);
   dumpConsole();
   status("failed", { error: e.toString() });
   ImageWindow.windows.forEach(function (x) { x.forceClose(); });
}
