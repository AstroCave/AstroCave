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
   // the area every frame covers, when nights were framed or turned differently (common_area.py)
   if (job.crop_rect) { crop.centerX = job.crop_rect.cx; crop.centerY = job.crop_rect.cy;
                        crop.width = job.crop_rect.w; crop.height = job.crop_rect.h;
                        log.push("cropped to the area every frame covers: " + Math.round(job.crop_rect.w * 100) + " % x " +
                                 Math.round(job.crop_rect.h * 100) + " %"); }
   crop.executeOn(v);
   save(w, "1_crop");

   // 2. the light-pollution / Moon gradient and the smooth part of vignetting
   // GradientCorrection: what common tutorials and hand-made process icons use; ABE settings broke in 1.9.6
   status("gradient correction (GradientCorrection, automatic convergence, protection on)");
   // a frame filled by nebula (SH2-229) leaves too little sky for it: then without protection (default rounds),
   // and if even that cannot sample the sky the image goes on without (never stop the whole run for it)
   var gdone = false, tries = [[true, true], [false, false]], gxUsed = false;
   // some gradients survive GradientCorrection: job.gradient "graxpert" runs
   // a local GraXpert (AI background model, offline) on 1_crop instead; any failure falls back to
   // GradientCorrection below, so a missing GraXpert never stops a picture
   if (job.gradient === "graxpert" && job.graxpert && File.exists(job.graxpert)) {
      status("gradient correction (GraXpert AI background extraction)");
      var gxOut = NAME + "_2_gx", gxPath = OUT + "/" + gxOut + ".xisf";
      if (File.exists(gxPath)) File.remove(gxPath);
      var gxCorr = job.graxpert_correction || "Subtraction";
      var gxSmooth = job.graxpert_smoothing === undefined ? 0.1 : job.graxpert_smoothing;
      var P = new ExternalProcess;
      P.start(job.graxpert, ["-cli", "-cmd", "background-extraction", OUT + "/" + NAME + "_1_crop.xisf", "-output", gxOut,
                             "-ai_version", job.graxpert_model || "1.0.1", "-correction", gxCorr, "-smoothing", String(gxSmooth)]);
      P.waitForFinished(1800000);
      if (P.exitCode === 0 && File.exists(gxPath)) {
         var gw = ImageWindow.open(gxPath)[0];
         w.forceClose(); w = gw; v = w.mainView; gdone = true; gxUsed = true;
         log.push("gradient corrected by GraXpert (" + gxCorr + ", smoothing " + gxSmooth + ")");
      } else log.push("GraXpert did not finish (exit " + P.exitCode + "): GradientCorrection instead");
   }
   for (var gi = 0; gi < tries.length && !gdone; ++gi) {
      var gcor = new GradientCorrection; gcor.automaticConvergence = tries[gi][0]; gcor.protection = tries[gi][1];
      try { gdone = gcor.executeOn(v); } catch (ge) { gdone = false; log.push("GradientCorrection: " + ge); }
      if (!gdone) log.push("GradientCorrection " + (gi ? "without protection" : "with protection") + ": could not sample the sky");
   }
   if (!gxUsed) log.push(gdone ? "gradient corrected" : "gradient left as it is (no clean sky to sample)");
   save(w, "2_abe");

   // 3. astrometry against Gaia, then spectrophotometric colour calibration through this sensor's own filters
   status("plate solve (Gaia)");
   var solved = false;
   // a solve can hang (M 81: 32 min, twice): a time budget for the solve tries, and
   // job.no_solve (pi_stack.py sets it when a run had to be stopped) skips the solve: colour by background
   // neutralization instead, the picture still finished.
   var solveT0 = (new Date()).getTime(), SOLVE_BUDGET_MS = 10 * 60 * 1000;
   if (job.no_solve) log.push("plate solve skipped (" + (job.no_solve_why || "asked") + ")");
   if (!job.no_solve) try {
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
   var solvedFirst = solved;
   // (NGC 2343, NGC 6683, Markarian's Chain): the frames' centre was ~0.4 deg from the header position and
   // the solve found 150-300 candidate matches but no fit. A wider search (seeded as a shorter focal length) solves it;
   // the solution's own scale is then checked against the real one (the seed scale is used for nothing else).
   var seedRes = job.pixel_um / job.focal_mm * 0.18 / Math.PI * 3600;   // arcsec/px
   // then, if the header position itself is far off (NGC 6683, Markarian's Chain: >1 deg), a grid of centres around it
   // (Markarian's Chain, galactic pole): the automatic catalog depth gave ~70 stars and the image's
   // brightest "stars" were galaxy cores, so RANSAC never matched. A deeper catalog (limit magnitude 14, then 15) at the
   // true scale solved it at once. 4th element = catalog limit magnitude (0 = automatic).
   var solveTries = [[0, 0, 1.0, 14], [0, 0, 1.0, 15], [0, 0, 0.6], [0, 0, 0.45], [0, 0, 0.3]];
   for (var gy = -1.5; gy <= 1.51; gy += 0.75) for (var gx = -1.5; gx <= 1.51; gx += 0.75)
      if (gx != 0 || gy != 0) solveTries.push([gx, gy, 0.6]);
   for (var ti = 0; !solved && !job.no_solve && ti < solveTries.length; ++ti) {
      if ((new Date()).getTime() - solveT0 > SOLVE_BUDGET_MS) {
         log.push("plate solve: stopped after " + Math.round(((new Date()).getTime() - solveT0) / 60000) + " min (" + ti + " of " + solveTries.length + " tries)");
         break;
      }
      var sf = solveTries[ti][2];
      var tRa = job.ra_deg + solveTries[ti][0] / Math.max(0.2, Math.cos(job.dec_deg * Math.PI / 180)), tDec = job.dec_deg + solveTries[ti][1];
      try {
         var solver2 = new ImageSolver();
         solver2.Init(w, false);
         solver2.solverCfg.showStars = false; solver2.solverCfg.showDistortion = false; solver2.solverCfg.generateErrorImg = false;
         solver2.solverCfg.catalogMode = CatalogMode.prototype.LocalXPSDServer;
         solver2.solverCfg.catalog = "GaiaDR3SP_XPSD";
         if (solveTries[ti][3]) { solver2.solverCfg.autoMagnitude = false; solver2.solverCfg.magnitude = solveTries[ti][3]; }
         solver2.metadata.ra = tRa; solver2.metadata.dec = tDec;
         solver2.metadata.xpixsz = job.pixel_um; solver2.metadata.focal = job.focal_mm * sf;
         solver2.metadata.resolution = job.pixel_um / (job.focal_mm * sf) * 0.18 / Math.PI;
         solver2.metadata.useFocal = true;
         console.beginLog();
         var ok2 = solver2.SolveImage(w);
         var clog2 = console.endLog().toString();
         if (ok2) {
            var md = new ImageMetadata(); md.ExtractMetadata(w);
            var gotRes = md.resolution * 3600;
            if (Math.abs(gotRes / seedRes - 1) < 0.05) {
               solved = true;
               log.push("plate solved with a wider search (centre " + md.ra.toFixed(3) + ", " + md.dec.toFixed(3) +
                        "; header " + job.ra_deg.toFixed(3) + ", " + job.dec_deg.toFixed(3) + "; " + gotRes.toFixed(3) + "\"/px)");
            } else log.push("wider search gave " + gotRes.toFixed(3) + "\"/px, not " + seedRes.toFixed(3) + ": rejected");
         } else if (ti < 3) writeText(W + "/solve-console-wide" + Math.round(sf * 100) + ".txt", clog2);
      } catch (e2) { log.push("plate solve (wider): " + e2); }
   }
   if (solvedFirst || !solved)
      log.push(solved ? "plate solved" : job.no_solve ? "colour by background neutralization only (no plate solve)" : "plate solve FAILED: colour falls back to background neutralization only");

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
      // through a tri-band / light-pollution / UV-IR filter each channel sees only
      // the filter's passbands: pi_stack.py hands over the sensor's R/G/B curves times that filter's curve
      if (job.spcc_curves && job.spcc_curves.filter) {
         var fc = job.spcc_curves, nfc = 0;
         for (var fk in fc) if (fk !== "filter") { try { spcc[fk] = fc[fk]; nfc++; } catch (fe) { log.push("SPCC filter curve " + fk + ": " + fe); } }
         log.push("SPCC through the " + fc.filter + " filter's own curves (" + nfc + " settings)");
         status("colour calibration (SPCC, Gaia DR3/SP, sensor R/G/B x " + fc.filter + ")");
      }
      spcc.catalogId = "GaiaDR3SP";
      spcc.neutralizeBackground = true;   // (off made SH2-229 olive: the light pollution colour stays)
      spcc.generateGraphs = false;
      var roi = null;
      if (job.preset === "nebula") {   // galaxies keep the approved v6 standard (whole-image background)
         roi = darkestPatch(v.image, 64);
         spcc.backgroundUseROI = true;
         spcc.backgroundROIX0 = roi.x0; spcc.backgroundROIY0 = roi.y0; spcc.backgroundROIX1 = roi.x1; spcc.backgroundROIY1 = roi.y1;
      }
      // (Markarian's Chain): SPCC "succeeded" on 90 stars to magnitude 12 with a fit scatter of 0.95/0.81
      // (good fits are ~0.02-0.1): galaxies came out orange and green. Keep the pre-SPCC image, read the fit scatter,
      // and when it is poor try fainter stars from the same starting image; the best fit wins.
      var preSpcc = new Image(v.image);
      function spccSigma(txt) {
         var m, re = /sigma = ([0-9.]+)/g, worst = -1;
         while ((m = re.exec(txt)) !== null) worst = Math.max(worst, parseFloat(m[1]));
         return worst;
      }
      function restorePre() { v.beginProcess(UndoFlag_NoSwapFile); v.image.assign(preSpcc); v.endProcess(); }
      console.beginLog();
      var spccOk = spcc.executeOn(v), spccTxt = "";
      try { var sl = console.endLog(); if (sl) { spccTxt = sl.toString(); writeText(W + "/spcc-console.txt", spccTxt); } } catch (x) {}
      var bestSig = spccOk ? spccSigma(spccTxt) : -1, bestLm = 0, bestImg = spccOk ? new Image(v.image) : null;
      // (M 31 deep, 13.7 h of 300 s frames): every catalog star to magnitude 12 was saturated, so SPCC had
      // 0 samples and the picture stayed green. Retry on fainter stars, which stay below saturation.
      for (var lm = 14; (!spccOk || bestSig < 0 || bestSig > 0.25) && lm <= 16; lm += 1) {
         restorePre();
         spcc.limitMagnitude = lm; spcc.autoLimitMagnitude = false;
         console.beginLog();
         var okL = false, txtL = "";
         try { okL = spcc.executeOn(v); } catch (se) { okL = false; }
         try { var sl2 = console.endLog(); if (sl2) { txtL = sl2.toString(); writeText(W + "/spcc-console-mag" + lm + ".txt", txtL); } } catch (x) {}
         if (okL) {
            var sg = spccSigma(txtL);
            if (!spccOk || bestSig < 0 || (sg >= 0 && sg < bestSig)) { bestSig = sg; bestLm = lm; bestImg = new Image(v.image); }
            spccOk = true;
         }
      }
      if (bestImg) { v.beginProcess(UndoFlag_NoSwapFile); v.image.assign(bestImg); v.endProcess(); }
      if (spccOk && bestLm) log.push("SPCC calibrated on stars to magnitude " + bestLm + " (fit scatter " + bestSig.toFixed(3) + ")");
      else if (spccOk) log.push("SPCC fit scatter " + bestSig.toFixed(3));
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
