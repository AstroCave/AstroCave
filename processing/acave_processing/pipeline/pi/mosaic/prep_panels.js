#include <pjsr/DataType.jsh>
#include <pjsr/UndoFlag.jsh>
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
#include "common.jsh"
// Each stacked panel: the stacking edges cropped, the gradient corrected (with the fallback for a nebula-filled
// frame), then plate solved against the local Gaia DR3/SP, so MosaicByCoordinates can place it.
console.beginLog();
try {
   if (MJ.gaia_dir) {
      var files = [], ff = new FileFind;
      if (ff.begin(MJ.gaia_dir + "/gdr3sp-*.xpsd")) do { files.push([MJ.gaia_dir + "/" + ff.name]); } while (ff.next());
      ff.end(); files.sort();
      var gaiaCfg = new Gaia; gaiaCfg.command = "configure"; gaiaCfg.dataRelease = Gaia.prototype.DataRelease_3_SP;
      gaiaCfg.databaseFilePaths = files; gaiaCfg.executeGlobal();
   }
   for (var pi = 0; pi < MJ.panels.length; ++pi) {
      var P = MJ.panels[pi], D = MJ.work + "/" + P.name, out = D + "/" + P.name + "_solved.xisf";
      if (File.exists(out)) { mLog.push(P.name + ": prepared earlier"); continue; }
      mStatus(P.name + ": crop, gradient, plate solve");
      var w = ImageWindow.open(D + "/master.xisf")[0], v = w.mainView;
      if (w.hasAstrometricSolution) w.clearAstrometricSolution();
      var crop = new DynamicCrop; crop.centerX = 0.5; crop.centerY = 0.5; crop.width = 0.97; crop.height = 0.96;
      mMust(crop.executeOn(v), "crop");
      var gdone = false, tries = [[true, true], [false, false]];
      for (var gi = 0; gi < tries.length && !gdone; ++gi) {
         var gcor = new GradientCorrection; gcor.automaticConvergence = tries[gi][0]; gcor.protection = tries[gi][1];
         try { gdone = gcor.executeOn(v); } catch (ge) { gdone = false; }
      }
      mLog.push(P.name + (gdone ? ": gradient corrected" : ": gradient left as it is"));
      var solver = new ImageSolver();
      solver.Init(w, false);
      solver.solverCfg.showStars = false; solver.solverCfg.showDistortion = false; solver.solverCfg.generateErrorImg = false;
      solver.solverCfg.catalogMode = CatalogMode.prototype.LocalXPSDServer;
      solver.solverCfg.catalog = "GaiaDR3SP_XPSD";
      solver.metadata.ra = P.ra_deg; solver.metadata.dec = P.dec_deg;
      solver.metadata.xpixsz = MJ.pixel_um; solver.metadata.focal = MJ.focal_mm;
      solver.metadata.resolution = MJ.pixel_um / MJ.focal_mm * 0.18 / Math.PI;
      solver.metadata.useFocal = true;
      if (!solver.SolveImage(w)) throw new Error(P.name + ": plate solve failed");
      w.saveAs(out, false, false, false, false);
      w.forceClose();
      mLog.push(P.name + ": solved");
   }
   mStatus("panels prepared");
} catch (e) { mLog.push("error: " + e); mStatus("failed", { error: e.toString() }); mCloseAll(); }
try { var cl = console.endLog(); if (cl) mWrite(MJ.work + "/prep_panels-console.txt", cl.toString()); } catch (x) {}
