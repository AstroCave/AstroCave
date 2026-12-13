// AstroCave → PixInsight: calibrate, debayer, register and integrate one night of one target, unattended.
// Needs a licensed PixInsight on the processing computer. Run by pi_stack.py:
//   PixInsight -n --automation-mode -r=stack.js --force-exit
// It reads <job.json> next to it: {work, lights:[...], darks:[...], bias:[...], cfa:"RGGB", name}
// and writes <work>/result/<name>.xisf, .fits and a stretched .jpg, and <work>/status.json at each step.
#include <pjsr/DataType.jsh>
#include <pjsr/StdDialogCode.jsh>

var HOME = File.homeDirectory;
var JOB_FILE = "@SCRIPTS@/job.json";

function readText(p) { return File.readTextFile(p); }
function writeText(p, s) { var f = new File; f.createForWriting(p); f.outText(s); f.close(); }
var job = JSON.parse(readText(JOB_FILE));
var W = job.work;
function status(step, extra) {
   var o = { step: step, utc: (new Date()).toISOString() };
   if (extra) for (var k in extra) o[k] = extra[k];
   writeText(W + "/status.json", JSON.stringify(o));
   console.writeln("<b>AstroCave:</b> " + step);
}
function mkdir(p) { if (!File.directoryExists(p)) File.createDirectory(p, true); }
function find(dir, pattern) {
   var out = [], ff = new FileFind;
   if (ff.begin(dir + "/" + pattern)) do { if (!ff.isDirectory) out.push(dir + "/" + ff.name); } while (ff.next());
   ff.end(); out.sort(); return out;
}
function closeAll() { var ws = ImageWindow.windows; for (var i = 0; i < ws.length; ++i) ws[i].forceClose(); }

// a master from frames, by ImageIntegration (rejection, no normalization: calibration frames)
function master(frames, kind, out) {
   var II = new ImageIntegration;
   II.images = frames.map(function (p) { return [true, p, "", ""]; });
   II.combination = ImageIntegration.prototype.Average;
   II.normalization = ImageIntegration.prototype.NoNormalization;
   II.rejectionNormalization = ImageIntegration.prototype.NoRejectionNormalization;
   II.weightMode = ImageIntegration.prototype.DontCare;
   II.rejection = frames.length >= 15 ? ImageIntegration.prototype.WinsorizedSigmaClip : ImageIntegration.prototype.SigmaClip;
   II.generateRejectionMaps = false;
   II.evaluateSNR = false;
   II.closePreviousImages = true;
   II.executeGlobal();
   var w = ImageWindow.windowById("integration");
   if (w.isNull) throw new Error("no master " + kind);
   w.saveAs(out, false, false, false, false);
   w.forceClose();
   return out;
}

// a master flat (flats normalized by their level), so the stacks use the flats
function masterFlat(frames, out) {
   var II = new ImageIntegration;
   II.images = frames.map(function (p) { return [true, p, "", ""]; });
   II.combination = ImageIntegration.prototype.Average;
   II.normalization = ImageIntegration.prototype.Multiplicative;
   II.rejectionNormalization = ImageIntegration.prototype.EqualizeFluxes;
   II.weightMode = ImageIntegration.prototype.DontCare;
   II.rejection = frames.length >= 15 ? ImageIntegration.prototype.WinsorizedSigmaClip : ImageIntegration.prototype.PercentileClip;
   II.generateRejectionMaps = false; II.evaluateSNR = false; II.closePreviousImages = true;
   II.executeGlobal();
   var w = ImageWindow.windowById("integration");
   if (w.isNull) throw new Error("no master flat");
   w.saveAs(out, false, false, false, false);
   w.forceClose();
   return out;
}
// how even a calibrated frame is: corners against the centre (vignetting; a sky gradient cancels across the four
// corners), and the spread of a 6x6 grid of medians (dust, uneven light)
function evenness(path) {
   var w = ImageWindow.open(path)[0];
   var img = w.mainView.image, W0 = img.width, H0 = img.height;
   function med(x0, y0, x1, y1) { img.selectedRect = new Rect(Math.round(x0), Math.round(y0), Math.round(x1), Math.round(y1)); return img.median(); }
   var bw = W0 / 10, bh = H0 / 10, mx = W0 / 20, my = H0 / 20;
   var c = med(W0 / 2 - bw / 2, H0 / 2 - bh / 2, W0 / 2 + bw / 2, H0 / 2 + bh / 2);
   var k = (med(mx, my, mx + bw, my + bh) + med(W0 - mx - bw, my, W0 - mx, my + bh) +
            med(mx, H0 - my - bh, mx + bw, H0 - my) + med(W0 - mx - bw, H0 - my - bh, W0 - mx, H0 - my)) / 4;
   var g = [];
   for (var i = 0; i < 6; ++i) for (var j = 0; j < 6; ++j) g.push(med(W0 * i / 6, H0 * j / 6, W0 * (i + 1) / 6, H0 * (j + 1) / 6));
   g.sort(function (a, b) { return a - b; });
   var gm = g[18] || 1e-9;
   img.resetSelections(); w.forceClose();
   return { corner: Math.abs(k / (c || 1e-9) - 1), spread: (g[g.length - 2] - g[1]) / gm };
}
function calibrateLights(frames, dir, MB, MD, MF) {
   mkdir(dir);
   var IC = new ImageCalibration;
   IC.targetFrames = frames.map(function (p) { return [true, p]; });
   IC.masterBiasEnabled = true; IC.masterBiasPath = MB;
   IC.masterDarkEnabled = !!MD; if (MD) { IC.masterDarkPath = MD; IC.calibrateDark = false; IC.optimizeDarks = !!job.optimize_darks; }   // on for darks of another temperature
   IC.masterFlatEnabled = !!MF; if (MF) { IC.masterFlatPath = MF; IC.calibrateFlat = false; }
   IC.enableCFA = true; IC.cfaPattern = ImageCalibration.prototype.Auto;
   IC.outputDirectory = dir; IC.outputExtension = ".xisf"; IC.outputPostfix = "_c";
   IC.outputPedestal = 0; IC.overwriteExistingFiles = true;
   IC.outputSampleFormat = ImageCalibration.prototype.f32;
   IC.executeGlobal();
   return find(dir, "*_c.xisf");
}

// the multi-session combine: job.combine = debayered frames from several groups
// (each calibrated with its own bias/darks/flats by an earlier run with job.stop_after = "debayer"): no calibration
// here, straight to alignment, LocalNormalization (job.local_normalization) and one integration of them all.
function calibrateAndDebayer() {
   status("master bias", { frames: job.bias.length });
   var MB = master(job.bias, "bias", W + "/cal/MasterBias.xisf");

   var MD = null, IC;
   if ((job.darks || []).length >= 3) {   // darks may be left out (brighter than the lights)
   status("darks calibrated with the master bias", { frames: job.darks.length });
   IC = new ImageCalibration;
   IC.targetFrames = job.darks.map(function (p) { return [true, p]; });
   IC.masterBiasEnabled = true; IC.masterBiasPath = MB;
   IC.masterDarkEnabled = false; IC.masterFlatEnabled = false;
   IC.enableCFA = true; IC.cfaPattern = ImageCalibration.prototype.Auto;
   IC.outputDirectory = W + "/darks_c"; IC.outputExtension = ".xisf"; IC.outputPostfix = "_c";
   IC.evaluateNoise = false; IC.evaluateSignal = false;   // noise/PSF-signal estimates of the darks are never used
                                                          // (master() integrates them with equal weights) and took 15 min a target
   IC.outputPedestal = 0; IC.overwriteExistingFiles = true;
   IC.outputSampleFormat = ImageCalibration.prototype.f32;
   IC.executeGlobal();
   status("master dark");
   MD = master(find(W + "/darks_c", "*_c.xisf"), "dark", W + "/cal/MasterDark.xisf");
   }

   // the flats, kept only if they make the lights more even (a flat taken at another camera angle,
   // or without its flat-darks, can make things worse: then the stack goes without it, and says so)
   var MF = null, flatNote = "no flats";
   if ((job.flats || []).length >= 5) {
      mkdir(W + "/flats_c");
      IC = new ImageCalibration;
      IC.targetFrames = job.flats.map(function (p) { return [true, p]; });
      if ((job.flatdarks || []).length >= 3) {
         status("master flat-dark", { frames: job.flatdarks.length });
         var MFD = master(job.flatdarks, "flat-dark", W + "/cal/MasterFlatDark.xisf");
         IC.masterBiasEnabled = false; IC.masterDarkEnabled = true; IC.masterDarkPath = MFD;
         IC.calibrateDark = false; IC.optimizeDarks = false;
      } else {
         IC.masterBiasEnabled = true; IC.masterBiasPath = MB; IC.masterDarkEnabled = false;
      }
      IC.masterFlatEnabled = false;
      IC.enableCFA = true; IC.cfaPattern = ImageCalibration.prototype.Auto;
      IC.outputDirectory = W + "/flats_c"; IC.outputExtension = ".xisf"; IC.outputPostfix = "_c";
      IC.outputPedestal = 0; IC.overwriteExistingFiles = true;
      IC.outputSampleFormat = ImageCalibration.prototype.f32;
      status("flats calibrated", { frames: job.flats.length });
      IC.executeGlobal();
      status("master flat");
      var MFtry = masterFlat(find(W + "/flats_c", "*_c.xisf"), W + "/cal/MasterFlat.xisf");
      var sample = job.lights.slice(0, Math.min(3, job.lights.length));
      status("flat test: is the frame more even with it?", { frames: sample.length });
      var withF = calibrateLights(sample, W + "/flattest/with", MB, MD, MFtry).map(evenness);
      var without = calibrateLights(sample, W + "/flattest/without", MB, MD, null).map(evenness);
      function avg(a, k) { var s = 0; for (var i = 0; i < a.length; ++i) s += a[i][k]; return s / a.length; }
      var cw = avg(withF, "corner"), cn = avg(without, "corner"), sw = avg(withF, "spread"), sn = avg(without, "spread");
      // (NGC 281 test: corners 12.5% -> 10.2% with the flat, spread 5.1% -> 5.6%, and the finished
      // picture more even with it): a nebula filling the frame moves the grid spread, so a clear corner gain wins
      // unless the spread gets much worse
      var keep = (cn - cw >= 0.01 && sw <= sn * 1.25) || (cw <= cn + 0.002 && sw <= sn * 1.10);
      if (job.flat_mode === "on") keep = true;   // asked for: used, the test's numbers still written down
      flatNote = (keep ? (job.flat_mode === "on" ? "flat used (asked for)" : "flat used") : "flat LEFT OUT (it made the frames less even)") +
         ": corners off the centre " + (cn * 100).toFixed(1) + "% without, " + (cw * 100).toFixed(1) + "% with; " +
         "large-scale spread " + (sn * 100).toFixed(1) + "% without, " + (sw * 100).toFixed(1) + "% with";
      status(flatNote);
      if (keep) MF = MFtry;
   }
   writeText(W + "/flat.json", JSON.stringify({ note: flatNote, used: !!MF }));

   status("lights calibrated (bias" + (MD ? ", dark" : "") + (MF ? ", flat" : "") + ")", { frames: job.lights.length });
   calibrateLights(job.lights, W + "/cal", MB, MD, MF);
   var calibrated = find(W + "/cal", "Light*_c.xisf");

   status("debayer", { frames: calibrated.length });
   var DB = new Debayer;
   DB.cfaPattern = Debayer.prototype[job.cfa || "RGGB"];
   DB.debayerMethod = Debayer.prototype.VNG;
   DB.targetItems = calibrated.map(function (p) { return [true, p]; });
   DB.outputDirectory = W + "/deb"; DB.outputExtension = ".xisf"; DB.outputPostfix = "_d";
   DB.overwriteExistingFiles = true;
   DB.executeGlobal();
   return find(W + "/deb", "*_d.xisf");
}

try {
   mkdir(W + "/cal"); mkdir(W + "/darks_c"); mkdir(W + "/deb"); mkdir(W + "/reg"); mkdir(W + "/result");
   var debayered = job.combine && job.combine.length ? job.combine : calibrateAndDebayer();
   // (M 31 transient stack: a straight line through nu And's glow): frames from a night with the camera
   // turned 56 deg put the star at the frame's darkened edge (no flats); that edge landed in the stack as a line. With
   // job.edge_crop the outer margin of every frame is trimmed first, so a frame's edge adds noise, never a step.
   if (job.edge_crop > 0 && job.stop_after !== "debayer") {
      status("trimming " + job.edge_crop + " px from every frame's edges", { frames: debayered.length });
      mkdir(W + "/edge");
      debayered = debayered.map(function (p0) {
         var ew = ImageWindow.open(p0)[0], m = job.edge_crop;
         var C = new Crop; C.mode = Crop.prototype.AbsolutePixels;
         C.leftMargin = -m; C.topMargin = -m; C.rightMargin = -m; C.bottomMargin = -m;
         C.executeOn(ew.mainView);
         var out = W + "/edge/" + File.extractName(p0) + ".xisf";
         ew.saveAs(out, false, false, false, false); ew.forceClose();
         return out;
      });
   }
   if (job.stop_after === "debayer") {
      closeAll();
      status("done", { stage: "debayer", frames: debayered.length });
   } else {
   // (NGC 1023 / M 31: two nights turned 56 deg; flats per angle did not remove the lines): each night's
   // own sky glow lands differently in the stack. With job.frame_gradient every calibrated frame's sky is flattened
   // (GradientCorrection, its bright-object protection on, as process.js does for the master) before alignment, so
   // where one night's frames stop the sky does not change
   if (job.frame_gradient && job.stop_after !== "debayer") {
      mkdir(W + "/grad");
      var nf = 0;
      debayered = debayered.map(function (p0) {
         status("flattening each frame's sky (" + (++nf) + "/" + debayered.length + ")", { frames: debayered.length });
         var gw = ImageWindow.open(p0)[0], done = false;
         [[true, true], [false, false]].forEach(function (t) {
            if (done) return;
            try { var g = new GradientCorrection; g.automaticConvergence = t[0]; g.protection = t[1];
                  done = !!g.executeOn(gw.mainView); } catch (ge) { done = false; }
         });
         var out = W + "/grad/" + File.extractName(p0) + ".xisf";
         gw.saveAs(out, false, false, false, false); gw.forceClose();
         return out;
      });
   }
   status("star alignment", { frames: debayered.length });
   var SA = new StarAlignment;
   // the best-graded frame (pi_stack.py), else the middle one
   var refImg = debayered[Math.floor(debayered.length / 2)];
   if (job.reference) for (var ri = 0; ri < debayered.length; ++ri)
      if (File.extractName(debayered[ri]).indexOf(job.reference) === 0) { refImg = debayered[ri]; break; }
   SA.referenceImage = refImg; SA.referenceIsFile = true;
   SA.targets = debayered.map(function (p) { return [true, true, p]; });
   SA.outputDirectory = W + "/reg"; SA.outputExtension = ".xisf"; SA.outputPostfix = "_r";
   SA.overwriteExistingFiles = true;
   SA.mode = StarAlignment.prototype.RegisterMatch;
   SA.distortionCorrection = true;
   SA.executeGlobal();
   var registered = find(W + "/reg", "*_r.xisf");

   // the rejection by how many frames there are: percentile for a few (sigma
   // statistics need numbers), Winsorized in the middle, linear fit for many (copes with a sky that drifts: Moon, dawn)
   var nreg = registered.length;
   // linear fit from 15 frames, so no artificial flecks, only real data: Winsorized
   // 4.0/2.5 left single-pixel dark holes in a ring round a bright star in 20 frames (NGC 1023, 12 Per: 222 holes);
   // linear fit 4.0/3.0 on the same frames left none and kept every real faint star, at the same noise
   var rej = nreg < 8 ? ["PercentileClip", "percentile clipping"] : nreg < 15 ? ["WinsorizedSigmaClip", "Winsorized sigma clipping"]
             : ["LinearFit", "linear fit clipping"];
   // (NGC 1023: single-pixel dark holes in a ring round 12 Per): the rejection and its limits can be
   // set by the job (job.rejection, job.sigma_low, job.sigma_high); without them, as before
   if (job.rejection) rej = [job.rejection, job.rejection];
   status("integration (" + rej[1] + ")", { frames: nreg });
   // frames from many nights (a different sky glow, Moon and gradient each night) matched to one
   // reference frame region by region before they are combined, so the gradients do not mix into blotches
   var lnData = {};
   if (job.local_normalization && nreg >= 3) {
      status("local normalization (each frame's background matched to the reference)", { frames: nreg });
      mkdir(W + "/ln");
      var refReg = registered[0];
      for (var rr = 0; rr < registered.length; ++rr)
         if (job.reference && File.extractName(registered[rr]).indexOf(job.reference) === 0) { refReg = registered[rr]; break; }
      var LN = new LocalNormalization;
      LN.referencePathOrViewId = refReg; LN.referenceIsView = false;
      // a larger scale matches only broad sky differences between nights (the lines where one night's
      // frames stop), and reacts less to a single saturated star (the blotches round 12 Per at the default scale)
      if (job.ln_scale) LN.scale = job.ln_scale;
      LN.targetItems = registered.map(function (p) { return [true, p]; });
      LN.generateNormalizedImages = LocalNormalization.prototype.GenerateNormalizedImages_Never;
      LN.generateNormalizationData = true;
      LN.outputDirectory = W + "/ln"; LN.overwriteExistingFiles = true;
      try { LN.executeGlobal(); } catch (le) { status("local normalization failed: " + le + " (integrating without)"); }
      find(W + "/ln", "*.xnml").forEach(function (x) { lnData[File.extractName(x).replace(/_n$/, "")] = x; });
   }
   var useLN = registered.length > 0 && registered.every(function (p) { return !!lnData[File.extractName(p)]; });
   if (job.local_normalization && !useLN) status("local normalization data incomplete: integrating with the usual normalization");
   var II = new ImageIntegration;
   II.images = registered.map(function (p) { return [true, p, "", useLN ? lnData[File.extractName(p)] : ""]; });
   II.combination = ImageIntegration.prototype.Average;
   II.normalization = useLN ? ImageIntegration.prototype.LocalNormalization : ImageIntegration.prototype.AdditiveWithScaling;
   II.rejectionNormalization = useLN ? ImageIntegration.prototype.LocalRejectionNormalization : ImageIntegration.prototype.Scale;
   II.weightMode = ImageIntegration.prototype.PSFSignalWeight;
   II.rejection = ImageIntegration.prototype[rej[0]];
   II.sigmaLow = job.sigma_low || 4.0; II.sigmaHigh = job.sigma_high || 2.5;   // satellites and aircraft are high outliers
   II.linearFitLow = job.sigma_low || 4.0; II.linearFitHigh = job.sigma_high || 3.0;   // the limits tested on real frames
   II.largeScaleClipHigh = true;           // whole trails, not just their brightest pixels
   II.generateRejectionMaps = true;
   II.closePreviousImages = true;
   II.executeGlobal();
   var w = ImageWindow.windowById("integration");
   // (NGC 7635, 43 frames from several nights and modes): PSF signal weighting gave one frame almost
   // all the weight and excluded the other 42 (weights under 0.005), so nothing was integrated. Then PSF SNR weights,
   // and last equal weights; the weighting used is logged.
   var fallbacks = [["PSFSNR", "PSF SNR weights"], ["DontCare", "equal weights"]];
   for (var fi = 0; w.isNull && fi < fallbacks.length; ++fi) {
      status("integration with PSF signal weights failed: " + fallbacks[fi][1] + " instead", { frames: nreg });
      II.weightMode = ImageIntegration.prototype[fallbacks[fi][0]];
      II.minWeight = 0;
      II.executeGlobal();
      w = ImageWindow.windowById("integration");
   }
   if (w.isNull) throw new Error("integration produced no image");
   var base = W + "/result/" + job.name;
   w.saveAs(base + ".xisf", false, false, false, false);
   w.saveAs(base + ".fits", false, false, false, false);

   // a preview: each channel stretched from its own background (an automatic screen stretch, made permanent)
   status("preview");
   var img = w.mainView.image, H = [];
   for (var c = 0; c < img.numberOfChannels; ++c) {
      img.selectedChannel = c;
      var med = img.median(), mad = img.MAD() * 1.4826;
      var c0 = Math.max(0, med - 2.8 * mad);
      var m = Math.mtf(0.25, med - c0);   // the background ends up at 25 %
      H.push([c0, m, 1, 0, 1]);
   }
   img.resetSelections();
   var HT = new HistogramTransformation;
   HT.H = [H[0], H[1], H[2], [0, 0.5, 1, 0, 1], [0, 0.5, 1, 0, 1]];
   HT.executeOn(w.mainView);
   w.saveAs(base + ".jpg", false, false, false, false);
   closeAll();
   status("done", { result: base, frames: registered.length, local_normalization: useLN });
   }
} catch (e) {
   status("failed", { error: e.toString() });
   closeAll();
}
