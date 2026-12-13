// PixInsight 1.8: no "#engine v8" here: 1.8 silently refuses to run a script that has it (1.9 needs it).
// PixInsight 1.8.x only: 1.8 has no MosaicByCoordinates engine file, only the whole script with its
// dialog. The companion builds mbc_engine_18.js at setup from this computer's own copy of that script (its last line,
// which opens the dialog, left out; its includes pointed at PixInsight's folder), and this runs the same engine
// unattended as the 1.9 reproject.js does: centre, scale, size and projection worked out by the engine itself.
#include "mbc_engine_18.js"
#include "common.jsh"
console.beginLog();
try {
   mDir(MJ.work + "/reprojected");
   var files = MJ.panels.map(function (P) { return MJ.work + "/" + P.name + "/" + P.name + "_solved.xisf"; });
   mStatus("reprojecting " + files.length + " panels (PixInsight 1.8)");
   var w0 = ImageWindow.open(files[0])[0];
   var engine = new MosaicByCoordinatesEngine;
   engine.Init(w0);
   engine.files = files;
   engine.centerCoordsAuto = true; engine.resolutionAuto = true; engine.rotationAuto = true;
   engine.projectionAuto = true; engine.dimensionsAuto = true;
   engine.suffix = "_ra";
   engine.outputDir = MJ.work + "/reprojected"; engine.overwrite = true;
   engine.errorPolicy = ErrorPolicy.prototype.Abort;
   engine.Execute();
   mCloseAll();
   var outs = mFind(MJ.work + "/reprojected", "*_ra.xisf");
   mLog.push(outs.length + " reprojected: " + engine.width + " x " + engine.height + " px at " + (engine.resolution * 3600).toFixed(3) + " arcsec/px");
   mStatus("reprojected", { files: outs, width: engine.width, height: engine.height });
} catch (e) { mLog.push("error: " + e); mStatus("failed", { error: e.toString() }); mCloseAll(); }
try { var cl = console.endLog(); if (cl) mWrite(MJ.work + "/reproject-console.txt", cl.toString()); } catch (x) {}
