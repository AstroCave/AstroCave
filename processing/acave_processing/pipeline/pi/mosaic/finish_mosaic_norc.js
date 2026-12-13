// AstroCave → PixInsight: the MOSAIC finish (finish_mosaic.js's v6 steps) WITHOUT the AI tools, for a computer that does
// not have the deconvolution, noise reduction and star removal tools: the same steps, with PixInsight's own
// MultiscaleLinearTransform for noise, no deconvolution, and the stars left in (the galaxy mask still keeps the
// colour and contrast to the galaxy). The v6 finish itself (finish_standard.js) is unchanged.
// From an integrated, linear colour stack to a finished picture, unattended.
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
// noise reduction with PixInsight's own MultiscaleLinearTransform: the first wavelet layers, gently
function mltNoise(view, amounts, linear) {
   try {
      var M = new MultiscaleLinearTransform;
      var L = [];
      for (var i = 0; i < amounts.length; ++i)   // [enabled, biasEnabled, bias, noiseReduction, threshold, amount, iterations]
         L.push([true, true, 0.000, amounts[i] > 0, 3.0 - i * 0.6, amounts[i], 2]);
      L.push([true, true, 0.000, false, 1.0, 1.00, 1]);   // the residual layer, untouched
      M.layers = L; M.transform = MultiscaleLinearTransform.prototype.StarletTransform;
      M.linearMask = !!linear; M.linearMaskAmpFactor = 100;
      if (!M.executeOn(view)) { log.push("MultiscaleLinearTransform noise reduction did not run: left as it is"); return false; }
      return true;
   } catch (e) { log.push("MultiscaleLinearTransform: " + e + ": left as it is"); return false; }
}


// finish2: the OSC workflow taught in common PixInsight tutorial series (against a noisy, grainy
// background): from the colour-calibrated linear master (3_color), sharpen and denoise linear
// (colour noise separately), take the stars out (the star removal tool), stretch the starless galaxy on its own to a darker
// background, denoise again lightly, add contrast and colour only where the galaxy is (a luminance mask), stretch the
// stars gently on their own, then screen them back in. Writes 7_v2 beside 6_final; nothing earlier is changed.
var STEPS = [];
console.beginLog();
function dumpConsole() { try { writeText(W + '/finish-mosaic-norc-console.txt', console.endLog().toString()); } catch (e) {} }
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
try {
   var LIN = OUT + "/" + NAME + "_mosaic_linear.xisf";   // sharpened and denoised: kept, so a rerun starts here
   var resume = File.exists(LIN);
   var w = ImageWindow.open(resume ? LIN : OUT + "/" + NAME + "_3_color.xisf")[0];
   var v = w.mainView; v.id = "galaxy";
   if (!resume) {
   log.push("no AI tools here: no deconvolution (BlurXTerminator)");
   step("linear noise reduction (MultiscaleLinearTransform, in place of NoiseXTerminator)");
   mltNoise(v, [0.60, 0.50, 0.40, 0.25], true);
   w.saveAs(LIN, false, false, false, false);
   }

   // v3 (after v2's lost stars and burnt core): stretch the whole image first, as the tutorials do, then
   // take the stars out of the stretched image and keep them by unscreening, so they go back exactly as stretched
   step("stretch the whole image (arcsinh 30, then background 8 %)");
   var img = v.image;
   var asx = new ArcsinhStretch; asx.stretch = 30; asx.protectHighlights = true;
   asx.blackPoint = Math.max(0, img.median() - 2.8 * img.MAD() * 1.4826);
   asx.executeOn(v);
   htTo(v, 0.08);
   pm(v, "$T", "full");
   log.push("no AI tools here: the stars stay in (no StarXTerminator); the galaxy mask keeps the colour work to the galaxy");
   step("noise reduction after the stretch (MultiscaleLinearTransform, in place of NoiseXTerminator)");
   mltNoise(v, [0.40, 0.30, 0.20], false);

   step("colour and local contrast inside a soft galaxy mask; background held dark");
   var bg = stats(v).med;
   var mw = pm(v, "mtf(0.35, max(0, min(1, (($T[0]+$T[1]+$T[2])/3 - " + (bg * 1.2).toFixed(5) + ") / " +
                  (0.45 - bg).toFixed(5) + ")))", "gmask", true);
   var cv = new Convolution; cv.mode = Convolution.prototype.Parametric; cv.sigma = 12; cv.shape = 2; cv.aspectRatio = 1;
   cv.executeOn(mw.mainView);
   w.mask = mw; w.maskVisible = false; w.maskInverted = false; w.maskEnabled = true;
   var lhe = new LocalHistogramEqualization; lhe.radius = 128; lhe.slopeLimit = 1.3; lhe.amount = 0.20;
   lhe.executeOn(v);
   // STANDARD finish (v6, chosen as the standard): v3 with the v5 colour steps: the colour built up in three small steps inside the
   // mask, as in v5, then a light noise pass so the colour does not lift grain
   for (var k = 0; k < 3; ++k) {
      var cs = new CurvesTransformation; cs.S = [[0, 0], [0.5, 0.62], [1, 1]];
      cs.St = CurvesTransformation.prototype.AkimaSubsplines; cs.executeOn(v);
   }
   w.removeMask();
   mltNoise(v, [0.30, 0.20], false);   // a light pass so the colour does not lift grain (the noise reduction tool in v6)
   var cdark = new CurvesTransformation;
   cdark.K = [[0, 0], [0.08, 0.065], [0.22, 0.22], [1, 1]];
   cdark.Kt = CurvesTransformation.prototype.AkimaSubsplines; cdark.executeOn(v);
   var scnr = new SCNR; scnr.amount = 0.70; scnr.protectionMethod = SCNR.prototype.AverageNeutral;
   scnr.colorToRemove = SCNR.prototype.Green; scnr.executeOn(v);
   // the stars were never taken out (no star removal tool): nothing to screen back in
   w.saveAs(OUT + "/" + NAME + "_mosaic.xisf", false, false, false, false);
   w.setSampleFormat(16, false);
   w.saveAs(OUT + "/" + NAME + "_mosaic.tif", false, false, false, false);
   w.saveAs(OUT + "/" + NAME + "_mosaic.jpg", false, false, false, false);
   ImageWindow.windows.forEach(function (x) { x.forceClose(); });
   dumpConsole();
   status("done", { result: OUT + "/" + NAME + "_mosaic" });
} catch (e) {
   log.push("error: " + e);
   dumpConsole();
   status("failed", { error: e.toString() });
   ImageWindow.windows.forEach(function (x) { x.forceClose(); });
}
