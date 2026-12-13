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
// v7 (chosen for the Orion mosaic, where stars on one side flared out, the sky was grainy and the background too
// light for space): the star removal tool's own star layer (unscreen) instead of
// the hand formula, which left dark orange spots on saturated star cores; star halos reduced; the bright core compressed
// (HDRMultiscaleTransform) before local contrast, with the brightest part kept out of the contrast mask; a dark sky (~3 %).
function ids() { return ImageWindow.windows.map(function (x) { return x.mainView.id; }); }
try {
   var LIN = OUT + "/" + NAME + "_mosaic_linear_v7.xisf";   // sharpened and denoised: kept, so a rerun starts here
   var resume = File.exists(LIN);
   var w = ImageWindow.open(resume ? LIN : OUT + "/" + NAME + "_3_color.xisf")[0];
   var v = w.mainView; v.id = "neb";
   if (!resume) {
   step("deconvolution (BlurXTerminator: stars 0.20, halos -0.15, detail 0.50)");
   var bxt = new BlurXTerminator;
   bxt.correct_only = false; bxt.sharpen_stars = 0.20; bxt.adjust_star_halos = -0.15;
   bxt.auto_nonstellar_psf = true; bxt.sharpen_nonstellar = 0.50;
   if (!bxt.executeOn(v)) throw new Error('bxt failed (licence? see PixInsight console)');
   step("linear noise reduction (NoiseXTerminator 0.85, colour 0.95)");
   var nxt = new NoiseXTerminator;
   nxt.enable_color_separation = true; nxt.denoise_intensity = 0.85; nxt.denoise_color = 0.95;
   nxt.denoise = 0.85; nxt.detail = 0.15; nxt.iterations = 2;
   if (!nxt.executeOn(v)) throw new Error('nxt failed (licence? see PixInsight console)');
   w.saveAs(LIN, false, false, false, false);
   }

   step("stretch (arcsinh 30, background 6 %)");
   var img = v.image;
   var asx = new ArcsinhStretch; asx.stretch = 30; asx.protectHighlights = true;
   asx.blackPoint = Math.max(0, img.median() - 2.8 * img.MAD() * 1.4826);
   asx.executeOn(v);
   htTo(v, 0.06);

   step("star removal with StarXTerminator's own star layer (unscreen)");
   var before = ids();
   var sxt = new StarXTerminator; sxt.output_stars = true; sxt.unscreen = true; sxt.remove_stars = true;
   if (!sxt.executeOn(v)) throw new Error("sxt failed (licence? see PixInsight console)");
   var sid = ids().filter(function (x) { return before.indexOf(x) < 0; })[0];
   if (!sid) throw new Error("no star layer from StarXTerminator");
   var sv = ImageWindow.windowById(sid).mainView;
   log.push("star layer " + sid + " max " + sv.image.maximum().toFixed(3));
   w.saveAs(OUT + "/" + NAME + "_mosaic_starless_raw.jpg", false, false, false, false);

   step("starless: noise (NoiseXTerminator 0.45), bright core compressed (HDRMultiscaleTransform)");
   var nxt2 = new NoiseXTerminator;
   nxt2.enable_color_separation = true; nxt2.denoise_intensity = 0.45; nxt2.denoise_color = 0.85;
   nxt2.denoise = 0.50; nxt2.detail = 0.20; nxt2.iterations = 1;
   if (!nxt2.executeOn(v)) throw new Error("nxt2 failed");
   var hdr = new HDRMultiscaleTransform;
   hdr.numberOfLayers = 7; hdr.numberOfIterations = 1; hdr.toLightness = true; hdr.preserveHue = true;
   hdr.luminanceMask = true;
   hdr.executeOn(v);

   step("colour and local contrast inside a soft nebula mask (highlights protected)");
   var bg = stats(v).med;
   var M = "(($T[0]+$T[1]+$T[2])/3)";
   var mw = pm(v, "mtf(0.35, max(0, min(1, (" + M + " - " + (bg * 1.2).toFixed(5) + ") / " + (0.45 - bg).toFixed(5) +
                  "))) * (1 - max(0, min(1, (" + M + " - 0.75) / 0.2)))", "nmask", true);
   var cv = new Convolution; cv.mode = Convolution.prototype.Parametric; cv.sigma = 12; cv.shape = 2; cv.aspectRatio = 1;
   cv.executeOn(mw.mainView);
   w.mask = mw; w.maskVisible = false; w.maskInverted = false; w.maskEnabled = true;
   var lhe = new LocalHistogramEqualization; lhe.radius = 128; lhe.slopeLimit = 1.3; lhe.amount = 0.25;
   lhe.executeOn(v);
   for (var k = 0; k < 2; ++k) {
      var cs = new CurvesTransformation; cs.S = [[0, 0], [0.5, 0.62], [1, 1]];
      cs.St = CurvesTransformation.prototype.AkimaSubsplines; cs.executeOn(v);
   }
   w.removeMask();
   var n3 = new NoiseXTerminator; n3.enable_color_separation = true; n3.denoise_intensity = 0.30; n3.denoise_color = 0.80;
   n3.denoise = 0.40; n3.detail = 0.15; n3.iterations = 1;
   if (!n3.executeOn(v)) throw new Error("NoiseXTerminator after colour failed");
   step("a dark, neutral sky (~3 %)");
   var bg2 = stats(v).med;
   var cdark = new CurvesTransformation;
   cdark.K = [[0, 0], [bg2, Math.min(bg2, 0.032)], [Math.max(0.25, bg2 * 4), Math.max(0.25, bg2 * 4) * 0.97], [1, 1]];
   cdark.Kt = CurvesTransformation.prototype.AkimaSubsplines; cdark.executeOn(v);
   var scnr = new SCNR; scnr.amount = 0.70; scnr.protectionMethod = SCNR.prototype.AverageNeutral;
   scnr.colorToRemove = SCNR.prototype.Green; scnr.executeOn(v);
   log.push("sky before " + bg2.toFixed(3) + ", after " + stats(v).med.toFixed(3));
   w.saveAs(OUT + "/" + NAME + "_mosaic_starless.jpg", false, false, false, false);

   step("stars: gentle colour, back in (screen 0.85)");
   var css = new CurvesTransformation; css.S = [[0, 0], [0.5, 0.58], [1, 1]];
   css.St = CurvesTransformation.prototype.AkimaSubsplines; css.executeOn(sv);
   pm(v, "~((~$T)*(~(0.85*" + sv.id + ")))");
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
