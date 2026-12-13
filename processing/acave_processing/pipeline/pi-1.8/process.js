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

// PixInsight 1.8: its plate solver knows Gaia DR3 but not DR3/SP as a local catalogue, although its Gaia
// process reads the DR3/SP files (the solver says "No database files have been selected", "this.catalog is null").
// Register a DR3/SP entry on 1.8's own Gaia XPSD base, as 1.9 has it built in.
if (typeof Gaia != "undefined" && Gaia.prototype.DataRelease_3_SP !== undefined && typeof GaiaXPSDCatalogBase != "undefined") {
   var AcaveGaiaDR3SPCatalog = function () {
      this.description = "Gaia DR3/SP - Local XPSD Server (registered by AstroCave for PixInsight 1.8)";
      this.__base__ = GaiaXPSDCatalogBase;
      this.__base__("GaiaDR3SP_XPSD", "Gaia DR3/SP (XPSD)", Gaia.prototype.DataRelease_3_SP, 2457389.0 /* 2016.0 */);
      this.GetConstructor = function () { return "new AcaveGaiaDR3SPCatalog()"; };
   };
   AcaveGaiaDR3SPCatalog.prototype = new GaiaXPSDCatalogBase;
   __catalogRegister__.Register(new AcaveGaiaDR3SPCatalog);
}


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

// ---- PixInsight 1.8 gradient: ABE with the object kept out of its samples ----
var ABE_BLOCK = 16, ABE_OBJECT_SIGMA = 3, ABE_GROW = 2, ABE_MAX_BLANKED = 0.6;
function abeProcess() {
   var abe = new AutomaticBackgroundExtractor;
   abe.polyDegree = 4; abe.boxSize = 5; abe.boxSeparation = 5;
   abe.targetCorrection = AutomaticBackgroundExtractor.prototype.Subtract;
   abe.normalize = true;
   return abe;
}
function abeMedian(a) { var b = a.slice().sort(function (x, y) { return x - y; }); return b[b.length >> 1]; }
function abeDet3(m) { return m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]); }
function abeSolve3(S, R) {
   var d = abeDet3(S), out = [];
   for (var k = 0; k < 3; k++) out.push(abeDet3(S.map(function (row, i) { return row.map(function (x, j) { return j == k ? R[i] : x; }); })) / d);
   return out;
}
// Blank (set to 0) every 16 px block standing above a robust sky plane by more than 3 sigma, grown by 2 blocks:
// the object with its faint glow, and the bright stars. Returns the fraction blanked.
function abeBlankObject(img) {
   var B = ABE_BLOCK, nx = Math.floor(img.width / B), ny = Math.floor(img.height / B), lum = [], buf = new Float32Array(B * B);
   for (var by = 0; by < ny; by++) for (var bx = 0; bx < nx; bx++) {
      var r = new Rect(bx * B, by * B, bx * B + B, by * B + B), s = 0;
      for (var c = 0; c < img.numberOfChannels; c++) { img.getSamples(buf, r, c); s += abeMedian(Array.prototype.slice.call(buf)); }
      lum.push(s);
   }
   function fx(i) { return (i % nx) / nx - 0.5; } function fy(i) { return Math.floor(i / nx) / ny - 0.5; }
   var keep = lum.map(function () { return true; }), p = [abeMedian(lum), 0, 0], sig = 0;
   for (var it = 0; it < 4; it++) {
      var S = [[0,0,0],[0,0,0],[0,0,0]], R = [0,0,0];
      for (var i = 0; i < lum.length; i++) if (keep[i]) {
         var f = [1, fx(i), fy(i)];
         for (var a = 0; a < 3; a++) { R[a] += f[a] * lum[i]; for (var b = 0; b < 3; b++) S[a][b] += f[a] * f[b]; }
      }
      p = abeSolve3(S, R);
      var res = lum.map(function (l, i) { return l - (p[0] + p[1] * fx(i) + p[2] * fy(i)); });
      sig = abeMedian(res.map(Math.abs)) * 1.4826;
      keep = res.map(function (x) { return Math.abs(x) < 3 * sig; });
   }
   var mask = lum.map(function (l, i) { return l - (p[0] + p[1] * fx(i) + p[2] * fy(i)) > ABE_OBJECT_SIGMA * sig; });
   for (var g = 0; g < ABE_GROW; g++) {
      var m2 = mask.slice();
      for (var i = 0; i < mask.length; i++) if (!mask[i]) {
         var bx = i % nx;
         if ((bx > 0 && mask[i - 1]) || (bx < nx - 1 && mask[i + 1]) || (i >= nx && mask[i - nx]) || (i + nx < mask.length && mask[i + nx])) m2[i] = true;
      }
      mask = m2;
   }
   var n = 0;
   for (var i = 0; i < mask.length; i++) if (mask[i]) {
      n++; var bx = i % nx, by = Math.floor(i / nx);
      img.selectedRect = new Rect(bx * B, by * B, bx * B + B, by * B + B); img.fill(0);
   }
   img.resetSelections();
   return n / mask.length;
}
// The background model from a blanked copy, subtracted from the view (as ABE's normalized Subtract). false: not done.
function abeMasked(view) {
   var img = view.image;
   var cw = new ImageWindow(img.width, img.height, img.numberOfChannels, 32, true, img.isColor, "acave_sky");
   var frac = 1;
   try {
      cw.mainView.beginProcess(UndoFlag_NoSwapFile);
      cw.mainView.image.assign(img);
      frac = abeBlankObject(cw.mainView.image);
      cw.mainView.endProcess();
      log.push("background samples: " + Math.round(100 * frac) + "% of the frame kept out (object, glow, bright stars)");
      if (frac > ABE_MAX_BLANKED) return false;
      var before = ImageWindow.windows.map(function (x) { return x.mainView.id; });
      var abe = abeProcess(); abe.discardModel = false; abe.replaceTarget = true;
      if (!abe.executeOn(cw.mainView)) return false;
      var model = null;
      ImageWindow.windows.forEach(function (x) { if (before.indexOf(x.mainView.id) < 0) model = x; });
      if (model == null) return false;
      var pm = new PixelMath;
      pm.expression = "$T - " + model.mainView.id + " + med(" + model.mainView.id + ")";
      pm.useSingleExpression = true; pm.createNewImage = false; pm.rescale = false; pm.truncate = true;
      var ok = pm.executeOn(view);
      model.forceClose();
      return ok;
   } finally {
      cw.forceClose();
   }
}

function save(w, stage, also) {
   var p = OUT + "/" + NAME + "_" + stage;
   w.saveAs(p + ".xisf", false, false, false, false);
   (also || []).forEach(function (ext) { w.saveAs(p + ext, false, false, false, false); });
   log.push(stage + " saved");
}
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
function has(processName) { try { return typeof eval(processName) === "function"; } catch (e) { return false; } }

console.beginLog();
try {
   if (!File.directoryExists(OUT)) File.createDirectory(OUT, true);
   // the Gaia DR3/SP catalogue registered every run: PixInsight can forget it after a module update
   if (job.gaia_dir) {
      var files = [], ff = new FileFind;
      if (ff.begin(job.gaia_dir + "/gdr3sp-*.xpsd")) do { files.push([job.gaia_dir + "/" + ff.name]); } while (ff.next());
      ff.end(); files.sort();
      // (not named gc: the solver library calls the global gc(), the garbage collector)
      var gaiaCfg = new Gaia;
      gaiaCfg.command = "configure"; gaiaCfg.dataRelease = Gaia.prototype.DataRelease_3_SP; gaiaCfg.databaseFilePaths = files;
      gaiaCfg.executeGlobal();
      var gaiaInfo = new Gaia; gaiaInfo.command = "get-info"; gaiaInfo.dataRelease = Gaia.prototype.DataRelease_3_SP;
      gaiaInfo.executeGlobal();
      log.push("Gaia DR3/SP: " + gaiaInfo.databaseFilePaths.length + " files registered");
   }
   var w = ImageWindow.open(W + "/result/" + NAME + ".xisf")[0];
   var v = w.mainView;

   // 1. the stacking edges: frames shifted by dithering and the flip leave thin uneven borders
   status("crop the edges");
   // a master that is already plate-solved (WBPP): the crop would stop to ask about losing the solution, and an
   // unattended run answers No; the solution is dropped here and made again below (SH2-229 control test)
   if (w.hasAstrometricSolution) { w.clearAstrometricSolution(); log.push("earlier plate solution dropped before the crop"); }
   var crop = new DynamicCrop;
   crop.centerX = 0.5; crop.centerY = 0.5; crop.width = 0.97; crop.height = 0.96;
   crop.executeOn(v);
   save(w, "1_crop");

   // 2. the light-pollution / Moon gradient and the smooth part of vignetting
   // PixInsight 1.8: no GradientCorrection there (a 1.9 process); AutomaticBackgroundExtractor instead,
   // subtracting a smooth model; never stop the whole run for it
   status("gradient correction (AutomaticBackgroundExtractor, PixInsight 1.8)");
   var gdone = false;
   // (M 33): ABE took the galaxy's faint outer glow for sky and left a dark ring around it
   // (2.8 x the sky noise; 1.9's GradientCorrection 0.2). The model is now fitted on a copy with the object and the
   // bright stars blanked out (ABE skips black pixels) and subtracted from the picture: ring 0.2, and a flatter sky.
   // Plain ABE as before when the object fills too much of the frame to leave sky (a nebula) or anything fails.
   try {
      var mdone = abeMasked(v);
      if (mdone) { gdone = true; log.push("gradient corrected (object kept out of the background model)"); }
   } catch (me) { log.push("masked background model: " + me + ": plain ABE"); }
   if (!gdone) {
      try {
         var abe = abeProcess();
         abe.discardModel = true; abe.replaceTarget = true;
         gdone = abe.executeOn(v);
      } catch (ge) { gdone = false; log.push("AutomaticBackgroundExtractor: " + ge); }
      log.push(gdone ? "gradient corrected" : "gradient left as it is (no clean sky to sample)");
   }
   save(w, "2_abe");

   // 3. astrometry against Gaia, then spectrophotometric colour calibration through this sensor's own filters
   status("plate solve (Gaia)");
   var solved = false;
   try {
      var solver = new ImageSolver();
      solver.Init(w, false);
      solver.solverCfg.showStars = false; solver.solverCfg.showDistortion = false; solver.solverCfg.generateErrorImg = false;
      // the local Gaia DR3/SP database (the processing computer may not reach VizieR; the online fallback can fail)
      solver.solverCfg.catalogMode = CatalogMode.prototype.LocalXPSDServer;
      solver.solverCfg.catalog = "GaiaDR3SP_XPSD";
      solver.metadata.ra = job.ra_deg; solver.metadata.dec = job.dec_deg;
      solver.metadata.xpixsz = job.pixel_um; solver.metadata.focal = job.focal_mm;
      solver.metadata.resolution = job.pixel_um / job.focal_mm * 0.18 / Math.PI;
      solver.metadata.useFocal = true;
      console.beginLog();
      solved = solver.SolveImage(w);
      var clog = console.endLog().toString();
      if (!solved) writeText(W + "/solve-console.txt", clog);
   } catch (e) { log.push("plate solve: " + e); }
   log.push(solved ? "plate solved" : "plate solve FAILED: colour falls back to background neutralization only");

   if (solved) {
      status("colour calibration (SPCC, Gaia DR3/SP, Sony UVIRcut filters, average spiral galaxy)");
      var spcc = new SpectrophotometricColorCalibration;
      // the curves as DATA, not only names (by name alone a script keeps the default curves, and the sensor
      // stayed the flat Ideal QE curve, which gave SH2-229 a cyan cast); copied from a hand-made SPCC process icon:
      // Sony R/G/B UV-IR cut filters, the IMX411/455/461/533/571 sensor curve, Average Spiral Galaxy
      var cur = JSON.parse(File.readTextFile("@SCRIPTS@/spcc_user_all.json"));
      var skip = { backgroundUseROI: 1, backgroundROIX0: 1, backgroundROIY0: 1, backgroundROIX1: 1, backgroundROIY1: 1,
                   generateGraphs: 1, generateStarMaps: 1, generateTextFiles: 1, outputDirectory: 1,
                   backgroundReferenceViewId: 1, psfType: 1 };   // image-specific or report-only settings left out
      for (var ck in cur) if (!skip[ck]) { try { spcc[ck] = cur[ck]; } catch (pe) { log.push("SPCC setting " + ck + ": " + pe); } }
      spcc.catalogId = "GaiaDR3SP";
      spcc.neutralizeBackground = true;   // (off made SH2-229 olive: the light pollution colour stays)
      spcc.generateGraphs = false;
      var roi = null;
      if (job.preset === "nebula") {   // galaxies keep the approved v6 standard (whole-image background)
         roi = darkestPatch(v.image, 64);
         spcc.backgroundUseROI = true;
         spcc.backgroundROIX0 = roi.x0; spcc.backgroundROIY0 = roi.y0; spcc.backgroundROIX1 = roi.x1; spcc.backgroundROIY1 = roi.y1;
      }
      console.beginLog();
      var spccOk = spcc.executeOn(v);
      try { var sl = console.endLog(); if (sl) writeText(W + "/spcc-console.txt", sl.toString()); } catch (x) {}
      if (!spccOk) log.push("SPCC failed: see spcc-console.txt");
      else if (roi) log.push("SPCC background reference: the darkest sky patch " + roi.x0 + "," + roi.y0 + " to " + roi.x1 + "," + roi.y1);
   } else {
      status("background neutralization");
      var bn = new BackgroundNeutralization;
      bn.executeOn(v);
   }
   save(w, "3_color", [".fits"]);

   // 4. sharpening and noise reduction, linear
   if (has("BlurXTerminator")) {
      status("deconvolution (BlurXTerminator)");
      var bxt = new BlurXTerminator;
      // parameters as the process names them (toSource()): stars tightened a little, detail sharpened
      bxt.correct_only = false; bxt.sharpen_stars = 0.30; bxt.adjust_star_halos = 0.0;
      bxt.auto_nonstellar_psf = true; bxt.sharpen_nonstellar = 0.60;
      bxt.executeOn(v); log.push("BlurXTerminator applied");
   } else log.push("BlurXTerminator not registered in PixInsight: skipped");
   if (has("NoiseXTerminator")) {
      status("noise reduction (NoiseXTerminator)");
      var nxt = new NoiseXTerminator;
      nxt.denoise = 0.75; nxt.detail = 0.15; nxt.iterations = 2;
      nxt.executeOn(v); log.push("NoiseXTerminator applied");
   } else {
      status("noise reduction (MultiscaleLinearTransform)");
      var mlt = new MultiscaleLinearTransform;
      // the finest four scales: noise reduction weakest where detail lives (thresholds in sigma, amounts 0-1)
      mlt.layers = [
         [true, true, 0.000, true, 3.000, 0.60, 3],
         [true, true, 0.000, true, 2.000, 0.50, 2],
         [true, true, 0.000, true, 1.000, 0.40, 2],
         [true, true, 0.000, true, 0.500, 0.25, 1],
         [true, true, 0.000, false, 3.000, 1.00, 1]];
      mlt.transform = MultiscaleLinearTransform.prototype.StarletTransform;
      mlt.linearMask = true; mlt.linearMaskAmpFactor = 100; mlt.linearMaskInverted = true;
      mlt.executeOn(v); log.push("MultiscaleLinearTransform noise reduction applied");
   }
   save(w, "4_nr");

   // 5. the stretch: arcsinh first (keeps the stars' colour), then the background set to about 12 %
   status("stretch");
   var img = v.image;
   var asx = new ArcsinhStretch;
   asx.stretch = 40; asx.blackPoint = Math.max(0, img.median() - 2.8 * img.MAD() * 1.4826); asx.protectHighlights = true;
   asx.executeOn(v);
   img = v.image;
   var med = img.median(), mad = img.MAD() * 1.4826, c0 = Math.max(0, med - 2.8 * mad);
   var HT = new HistogramTransformation;
   var h = [c0, Math.mtf(0.12, med - c0), 1, 0, 1];
   HT.H = [[0, 0.5, 1, 0, 1], [0, 0.5, 1, 0, 1], [0, 0.5, 1, 0, 1], h, [0, 0.5, 1, 0, 1]];   // linked: colour kept
   HT.executeOn(v);
   save(w, "5_stretched");

   // 6. finishing: the arms' contrast, gentle saturation, green cast
   status("finishing");
   var lhe = new LocalHistogramEqualization;
   lhe.radius = 96; lhe.slopeLimit = 1.6; lhe.amount = 0.30;
   lhe.executeOn(v);
   var curves = new CurvesTransformation;
   curves.S = [[0, 0], [0.5, 0.62], [1, 1]];   // saturation up a little, never pushed at the ends
   curves.St = CurvesTransformation.prototype.AkimaSubsplines;
   curves.executeOn(v);
   var scnr = new SCNR;
   scnr.amount = 0.75; scnr.protectionMethod = SCNR.prototype.AverageNeutral; scnr.colorToRemove = SCNR.prototype.Green;
   scnr.executeOn(v);
   save(w, "6_final");
   w.setSampleFormat(16, false);   // a 16-bit TIFF and a JPEG to share; the 32-bit XISF stays the master
   w.saveAs(OUT + "/" + NAME + "_6_final.tif", false, false, false, false);
   w.saveAs(OUT + "/" + NAME + "_6_final.jpg", false, false, false, false);
   w.forceClose();
   try { var cl = console.endLog(); if (cl) writeText(W + "/process-console.txt", cl.toString()); } catch (x) {}
   status("done", { result: OUT + "/" + NAME + "_6_final" });
} catch (e) {
   log.push("error: " + e);
   try { var cl2 = console.endLog(); if (cl2) writeText(W + "/process-console.txt", cl2.toString()); } catch (x) {}
   status("failed", { error: e.toString() });
   var ws = ImageWindow.windows; for (var i = 0; i < ws.length; ++i) ws[i].forceClose();
}
