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
      // PixInsight 1.8: AutomaticBackgroundExtractor where 1.9 has GradientCorrection
      var gdone = false;
      try {
         var abe = new AutomaticBackgroundExtractor;
         abe.polyDegree = 4; abe.boxSize = 5; abe.boxSeparation = 5;
         abe.targetCorrection = AutomaticBackgroundExtractor.prototype.Subtract;
         abe.normalize = true; abe.discardModel = true; abe.replaceTarget = true;
         gdone = abe.executeOn(v);
      } catch (ge) { gdone = false; }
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
