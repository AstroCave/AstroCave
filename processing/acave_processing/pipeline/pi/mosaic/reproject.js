#engine v8
#define TITLE "MosaicByCoordinates"
#define SETTINGS_MODULE "AstroCaveMosaic"
#include <pjsr/astrometry/AstrometricMetadata.js>
#include <pjsr/astrometry/ImageReprojection.js>
#include <pjsr/astrometry/ProjectionConfigurationDialog.js>
#include <pjsr/astrometry/SearchCoordinatesDialog.js>
#include <pjsr/controls/ViewSelectionDialog.js>
#include <pjsr/utility/ScriptErrors.js>
#include <pjsr/utility/PersistentObject.js>
#include "@PI_ROOT@/src/scripts/MosaicByCoordinates/MosaicByCoordinatesEngine.js"
#include "common.jsh"
// The solved panels reprojected onto one sky grid by PixInsight own MosaicByCoordinates engine, unattended:
// centre, scale (the finest panel), size and projection worked out by the engine itself.
console.beginLog();
try {
   mDir(MJ.work + "/reprojected");
   var files = MJ.panels.map(function (P) { return MJ.work + "/" + P.name + "/" + P.name + "_solved.xisf"; });
   mStatus("reprojecting " + files.length + " panels");
   var w0 = ImageWindow.open(files[0])[0];
   var engine = new MosaicByCoordinatesEngine;
   engine.interactive = false;
   engine.Init(w0);
   engine.files = files;
   engine.centerCoordsAuto = true; engine.resolutionAuto = true; engine.rotationAuto = true;
   engine.projectionAuto = true; engine.dimensionsAuto = true;
   engine.outputDir = MJ.work + "/reprojected"; engine.overwrite = true; engine.errorPolicy = ErrorPolicy.Abort;
   engine.Execute();
   mCloseAll();
   var outs = mFind(MJ.work + "/reprojected", "*_ra.xisf");
   mLog.push(outs.length + " reprojected: " + engine.width + " x " + engine.height + " px at " + (engine.resolution * 3600).toFixed(3) + " arcsec/px");
   mStatus("reprojected", { files: outs, width: engine.width, height: engine.height });
} catch (e) { mLog.push("error: " + e); mStatus("failed", { error: e.toString() }); mCloseAll(); }
try { var cl = console.endLog(); if (cl) mWrite(MJ.work + "/reproject-console.txt", cl.toString()); } catch (x) {}
