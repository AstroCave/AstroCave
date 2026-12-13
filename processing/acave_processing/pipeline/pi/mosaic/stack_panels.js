// Each panel of a mosaic stacked on its own: CosmeticCorrection (auto, sigma 3, on the CFA), debayer (VNG), star
// alignment, integration (Winsorized). A panel with matching darks and bias (P.darks, P.bias, picked by
// the companion service, calib_match.py) is calibrated first (master bias, darks less bias, master dark, lights); masters
// are shared by panels with the same darks. Without them (the IC 1805 test had no 300 s darks) as before.
#include "common.jsh"
var mMasters = {};
function mMaster(frames, kind, out) {
   var II = new ImageIntegration;
   II.images = frames.map(function (p) { return [true, p, "", ""]; });
   II.combination = ImageIntegration.prototype.Average;
   II.normalization = ImageIntegration.prototype.NoNormalization;
   II.rejectionNormalization = ImageIntegration.prototype.NoRejectionNormalization;
   II.weightMode = ImageIntegration.prototype.DontCare;
   II.rejection = frames.length >= 8 ? ImageIntegration.prototype.WinsorizedSigmaClip : ImageIntegration.prototype.PercentileClip;
   II.generateRejectionMaps = false; II.evaluateSNR = false; II.closePreviousImages = true;
   mMust(II.executeGlobal(), "ImageIntegration (master " + kind + ")");
   var w = ImageWindow.windowById("integration");
   if (w.isNull) throw new Error("no master " + kind);
   w.saveAs(out, false, false, false, false); w.forceClose();
   return out;
}
function mCalibrate(P, D) {
   // the panel's lights calibrated with a master bias and dark: the calibrated file list, or the raw lights
   if (!P.darks || P.darks.length < 3 || !P.bias || P.bias.length < 3) {
      mLog.push(P.name + ": no matching darks and bias: not dark-calibrated"); return P.lights;
   }
   var key = P.bias.join("|") + "#" + P.darks.join("|"), m = mMasters[key];
   if (!m) {
      var C = MJ.work + "/calib/masters_" + Object.keys(mMasters).length; mDir(C); mDir(C + "/darks_c");
      mStatus(P.name + ": master bias", { frames: P.bias.length });
      var MB = mMaster(P.bias, "bias", C + "/MasterBias.xisf");
      mStatus(P.name + ": master dark", { frames: P.darks.length });
      var IC = new ImageCalibration;
      IC.targetFrames = P.darks.map(function (p) { return [true, p]; });
      IC.masterBiasEnabled = true; IC.masterBiasPath = MB; IC.masterDarkEnabled = false; IC.masterFlatEnabled = false;
      IC.enableCFA = true; IC.cfaPattern = ImageCalibration.prototype.Auto;
      IC.outputDirectory = C + "/darks_c"; IC.outputExtension = ".xisf"; IC.outputPostfix = "_c";
      IC.outputPedestal = 0; IC.overwriteExistingFiles = true; IC.outputSampleFormat = ImageCalibration.prototype.f32;
      mMust(IC.executeGlobal(), "ImageCalibration (darks)");
      m = mMasters[key] = { bias: MB, dark: mMaster(mFind(C + "/darks_c", "*_c.xisf"), "dark", C + "/MasterDark.xisf") };
   }
   mDir(D + "/cal");
   mStatus(P.name + ": lights calibrated", { frames: P.lights.length });
   var IL = new ImageCalibration;
   IL.targetFrames = P.lights.map(function (p) { return [true, p]; });
   IL.masterBiasEnabled = true; IL.masterBiasPath = m.bias;
   IL.masterDarkEnabled = true; IL.masterDarkPath = m.dark; IL.calibrateDark = false; IL.optimizeDarks = false;
   IL.masterFlatEnabled = false; IL.enableCFA = true; IL.cfaPattern = ImageCalibration.prototype.Auto;
   IL.outputDirectory = D + "/cal"; IL.outputExtension = ".xisf"; IL.outputPostfix = "_c";
   IL.outputPedestal = 0; IL.overwriteExistingFiles = true; IL.outputSampleFormat = ImageCalibration.prototype.f32;
   mMust(IL.executeGlobal(), "ImageCalibration (lights)");
   var cal = mFind(D + "/cal", "*_c.xisf");
   if (cal.length < P.lights.length * 0.9) throw new Error(P.name + ": only " + cal.length + " of " + P.lights.length + " lights calibrated");
   mLog.push(P.name + ": dark-calibrated (" + P.darks.length + " darks, " + P.bias.length + " bias)");
   return cal;
}
console.beginLog();
try {
   for (var pi = 0; pi < MJ.panels.length; ++pi) {
      var P = MJ.panels[pi], D = MJ.work + "/" + P.name;
      var out = D + "/master.xisf";
      if (File.exists(out)) { mLog.push(P.name + ": stacked earlier"); continue; }
      mDir(D + "/cc"); mDir(D + "/deb"); mDir(D + "/reg");
      var lights = mCalibrate(P, D);
      mStatus(P.name + ": cosmetic correction", { frames: lights.length });
      var CC = new CosmeticCorrection;
      CC.targetFrames = lights.map(function (p) { return [true, p]; });
      CC.cfa = true; CC.useAutoDetect = true; CC.hotAutoCheck = true; CC.hotAutoValue = 3.0;
      CC.coldAutoCheck = true; CC.coldAutoValue = 3.0; CC.amount = 1.0;
      CC.outputDir = D + "/cc"; CC.outputExtension = ".xisf"; CC.postfix = "_cc"; CC.overwrite = true;
      mMust(CC.executeGlobal(), "CosmeticCorrection");
      var cc = mFind(D + "/cc", "*_cc.xisf");
      mStatus(P.name + ": debayer", { frames: cc.length });
      var DB = new Debayer; DB.cfaPattern = Debayer.prototype.RGGB; DB.debayerMethod = Debayer.prototype.VNG;
      DB.targetItems = cc.map(function (p) { return [true, p]; });
      DB.outputDirectory = D + "/deb"; DB.outputExtension = ".xisf"; DB.outputPostfix = "_d"; DB.overwriteExistingFiles = true;
      mMust(DB.executeGlobal(), "Debayer");
      var deb = mFind(D + "/deb", "*_d.xisf");
      mStatus(P.name + ": star alignment", { frames: deb.length });
      var SA = new StarAlignment; SA.referenceImage = deb[Math.floor(deb.length / 2)]; SA.referenceIsFile = true;
      SA.targets = deb.map(function (p) { return [true, true, p]; });
      SA.outputDirectory = D + "/reg"; SA.outputExtension = ".xisf"; SA.outputPostfix = "_r"; SA.overwriteExistingFiles = true;
      SA.mode = StarAlignment.prototype.RegisterMatch; SA.distortionCorrection = true; SA.generateDrizzleData = false;
      mMust(SA.executeGlobal(), "StarAlignment");
      var reg = mFind(D + "/reg", "*_r.xisf");
      mStatus(P.name + ": integration", { frames: reg.length });
      var II = new ImageIntegration;
      II.images = reg.map(function (p) { return [true, p, "", ""]; });
      II.combination = ImageIntegration.prototype.Average;
      II.normalization = ImageIntegration.prototype.AdditiveWithScaling;
      II.rejectionNormalization = ImageIntegration.prototype.Scale;
      II.weightMode = ImageIntegration.prototype.PSFSignalWeight;
      II.rejection = reg.length >= 8 ? ImageIntegration.prototype.WinsorizedSigmaClip : ImageIntegration.prototype.PercentileClip   /* sigma clipping is the weakest for a few frames */;
      II.sigmaLow = 4.0; II.sigmaHigh = 2.5; II.largeScaleClipHigh = true;
      II.generateRejectionMaps = false; II.closePreviousImages = true;
      mMust(II.executeGlobal(), "ImageIntegration");
      var w = ImageWindow.windowById("integration");
      if (w.isNull) throw new Error(P.name + ": no integration");
      w.saveAs(out, false, false, false, false);
      mCloseAll();
      mLog.push(P.name + ": " + reg.length + " frames stacked");
   }
   mStatus("panels stacked");
} catch (e) { mLog.push("error: " + e); mStatus("failed", { error: e.toString() }); mCloseAll(); }
try { var cl = console.endLog(); if (cl) mWrite(MJ.work + "/stack_panels-console.txt", cl.toString()); } catch (x) {}
