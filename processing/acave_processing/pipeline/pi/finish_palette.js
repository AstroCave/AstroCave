// AstroCave → PixInsight: a Hubble-like palette from a colour camera through a dual- or tri-band filter (on NGC 281
// through a tri-band filter the plain finish came out too red, with the dark regions washed out by the bright core).
// From the linear, gradient-corrected colour stack (2_abe, before colour calibration: a broadband calibration has
// no meaning for two emission lines):
//   1. linear: deconvolution and noise reduction, as the nebula finish;
//   2. the lines apart: H-alpha = the red pixels, OIII = the mean of green and blue (Hb also lands in blue);
//   3. each line stretched on its own to the same sky level (the weaker OIII gets its share, not drowned in red);
//   4. the stars taken out of both lines (the star removal tool);
//   5. the palette: "dynamic" (Foraxx-style: red = Ha, blue = OIII, green = Ha where both lines are strong, OIII where
//      OIII leads: gold and teal, the Hubble look without SII) and "hoo" (red = Ha, green = blue = OIII);
//   6. the bright core compressed (HDRMultiscaleTransform) and local contrast inside the nebula, so the dark lanes and
//      pillars stand out; background kept dark;
//   7. the stars back from the colour stack, smaller and quieter, screened in.
// Reads <job.json>: {work, name, input, palettes: ["dynamic","hoo"]}. Writes <work>/process/<name>_<palette>.(xisf|tif|jpg).
#include <pjsr/DataType.jsh>
#include <pjsr/UndoFlag.jsh>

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
function step(s) { log.push(s); status(s); }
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
   if (!P.executeOn(view)) throw new Error("PixelMath failed: " + expr.substring(0, 60));
   return newId ? ImageWindow.windowById(newId) : null;
}
function pmRGB(view, r, g, b, newId) {
   var P = new PixelMath;
   P.useSingleExpression = false; P.expression = r; P.expression1 = g; P.expression2 = b;
   P.rescale = false; P.truncate = true;
   P.createNewImage = true; P.newImageId = newId; P.showNewImage = false; P.newImageColorSpace = PixelMath.prototype.RGB;
   if (!P.executeOn(view)) throw new Error("PixelMath RGB failed");
   return ImageWindow.windowById(newId);
}
function stretch(view, target) {   // arcsinh for the colour of bright parts, then the sky to `target`
   var img = view.image;
   var asx = new ArcsinhStretch; asx.stretch = 20; asx.protectHighlights = true;
   asx.blackPoint = Math.max(0, img.median() - 2.8 * img.MAD() * 1.4826);
   asx.executeOn(view);
   htTo(view, target * 0.6); htTo(view, target);
}
function starless(view) {
   var sxt = new StarXTerminator; sxt.output_stars = false; sxt.unscreen = false; sxt.remove_stars = true;
   if (!sxt.executeOn(view)) throw new Error("StarXTerminator failed (licence?)");
}
function save(w, suffix) {
   var p = OUT + "/" + NAME + "_" + suffix;
   w.saveAs(p + ".xisf", false, false, false, false);
   var c = pm(w.mainView, "$T", "save16");   // a 16-bit copy for the TIF and JPG; the xisf stays 32-bit
   c.setSampleFormat(16, false);
   c.saveAs(p + ".tif", false, false, false, false);
   c.saveAs(p + ".jpg", false, false, false, false);
   c.forceClose();
   log.push(suffix + " saved");
}

console.beginLog();
try {
   if (!File.directoryExists(OUT)) File.createDirectory(OUT, true);
   var w = ImageWindow.open(job.input)[0];
   var v = w.mainView; v.id = "lin";
   step("linear: deconvolution (BlurXTerminator: stars 0.25, detail 0.40) and noise reduction (NoiseXTerminator 0.85)");
   // the deconvolution gate (blurx_gate.py) may say no (too few sharp stars to learn from): then only
   // deconvolution is skipped; noise reduction, star removal and the rest of this finish run as usual
   if (job.use_bxt === false) step("deconvolution skipped (the deconvolution gate: " + (job.bxt_why || "no") + ")");
   else {
   var bxt = new BlurXTerminator;
   bxt.correct_only = false; bxt.sharpen_stars = 0.25; bxt.adjust_star_halos = 0.0;
   bxt.auto_nonstellar_psf = true; bxt.sharpen_nonstellar = 0.40;
   if (!bxt.executeOn(v)) throw new Error("BlurXTerminator failed (licence?)");
   }
   var nxt = new NoiseXTerminator;
   nxt.enable_color_separation = true; nxt.denoise_intensity = 0.85; nxt.denoise_color = 0.95;
   nxt.denoise = 0.85; nxt.detail = 0.15; nxt.iterations = 2;
   if (!nxt.executeOn(v)) throw new Error("NoiseXTerminator failed");

   step("the lines apart: H-alpha (red pixels), OIII (green and blue)");
   var ha = pm(v, "$T[0]", "Ha", true).mainView;
   var o3 = pm(v, "($T[1] + $T[2]) / 2", "OIII", true).mainView;
   var rgb = pm(v, "$T", "RGBstars").mainView;   // for the stars

   step("each line stretched on its own (sky 0.10)");
   stretch(ha, 0.10); stretch(o3, 0.10);
   var o3n = new NoiseXTerminator; o3n.denoise = 0.70; o3n.detail = 0.15; o3n.iterations = 1;   // OIII is the weak line
   o3n.executeOn(o3);
   log.push("Ha sky " + stats(ha).med.toFixed(3) + ", OIII sky " + stats(o3).med.toFixed(3));

   step("stars out of both lines (StarXTerminator)");
   starless(ha); starless(o3);

   step("stars from the colour stack: stretched gently, kept by unscreening");
   stretch(rgb, 0.12);
   var full = pm(rgb, "$T", "RGBfull").mainView;
   starless(rgb);
   var stars = pm(full, "max(0, min(1, 1 - (1 - $T)/max(1e-6, 1 - RGBstars)))", "stars").mainView;
   var cs = new CurvesTransformation; cs.S = [[0, 0], [0.5, 0.60], [1, 1]];   // a little colour
   cs.St = CurvesTransformation.prototype.AkimaSubsplines; cs.executeOn(stars);

   var palettes = job.palettes || ["dynamic", "hoo"];
   for (var pi = 0; pi < palettes.length; ++pi) {
      var pal = palettes[pi];
      step("palette: " + pal);
      // "dynamic_o3": the same with OIII given more weight (1.35x): the teal centre the Hubble Pacman shows, from a
      // weak OIII (dual-band through moonlight)
      var O = pal === "dynamic_o3" ? "min(1, 1.35*OIII)" : "OIII";
      var mx = "((" + O + "*Ha)^~(" + O + "*Ha))";
      var pw = pal === "hoo" ? pmRGB(ha, "Ha", "OIII", "OIII", "pal_" + pal)
                             : pmRGB(ha, "Ha", mx + "*Ha + ~" + mx + "*" + O, O, "pal_" + pal);
      var p = pw.mainView;

      step(pal + ": the bright core compressed (HDRMultiscaleTransform) and local contrast in the nebula");
      var hdr = new HDRMultiscaleTransform;
      hdr.numberOfLayers = 6; hdr.numberOfIterations = 1; hdr.toLightness = true; hdr.preserveHue = false;
      hdr.luminanceMask = true;
      hdr.executeOn(p);
      var bg = stats(p).med;
      var mw = pm(p, "mtf(0.35, max(0, min(1, (($T[0]+$T[1]+$T[2])/3 - " + (bg * 1.05).toFixed(5) + ") / " +
                     Math.max(0.05, 0.45 - bg).toFixed(5) + ")))", "nmask_" + pal, true);
      var cv = new Convolution; cv.mode = Convolution.prototype.Parametric; cv.sigma = 10; cv.shape = 2; cv.aspectRatio = 1;
      cv.executeOn(mw.mainView);
      pw.mask = mw; pw.maskVisible = false; pw.maskInverted = false; pw.maskEnabled = true;
      var lhe = new LocalHistogramEqualization; lhe.radius = 96; lhe.slopeLimit = 1.6; lhe.amount = 0.35;
      lhe.executeOn(p);
      for (var k = 0; k < 2; ++k) {
         var sat = new CurvesTransformation; sat.S = [[0, 0], [0.5, 0.64], [1, 1]];
         sat.St = CurvesTransformation.prototype.AkimaSubsplines; sat.executeOn(p);
      }
      pw.removeMask();
      // the background dark again (the HDR and the contrast lift it a little), the darkest 0.5 % kept black
      var dk = new CurvesTransformation; dk.K = [[0, 0], [bg * 1.1, bg * 0.75], [1, 1]];
      dk.Kt = CurvesTransformation.prototype.AkimaSubsplines; dk.executeOn(p);
      var nf = new NoiseXTerminator; nf.denoise = 0.35; nf.detail = 0.15; nf.iterations = 1; nf.executeOn(p);
      if (pal !== "hoo") {   // the Hubble look: a little green taken out (gold, not olive)
         var sc = new SCNR; sc.amount = 0.40; sc.protectionMethod = SCNR.prototype.AverageNeutral;
         sc.colorToRemove = SCNR.prototype.Green; sc.executeOn(p);
      }
      if (pal === "dynamic_o3") {   // the violet-blue core turned towards teal
         var hc = new CurvesTransformation;   // hue in, hue out (0 red, 1/3 green, 2/3 blue): violet-blue to cyan-blue
         hc.H = [[0, 0], [0.45, 0.45], [0.66, 0.56], [0.76, 0.62], [0.88, 0.88], [1, 1]];
         hc.Ht = CurvesTransformation.prototype.AkimaSubsplines;
         hc.executeOn(p);
      }
      save(pw, pal + "_starless");
      step(pal + ": stars back in, smaller (0.8)");
      pm(p, "~((~$T)*(~(0.8*stars)))");
      save(pw, pal);
   }
   ImageWindow.windows.forEach(function (x) { x.forceClose(); });
   try { writeText(W + "/palette-console.txt", console.endLog().toString()); } catch (e) {}
   status("done", { result: OUT + "/" + NAME });
} catch (e) {
   log.push("error: " + e);
   try { writeText(W + "/palette-console.txt", console.endLog().toString()); } catch (x) {}
   status("failed", { error: e.toString() });
   ImageWindow.windows.forEach(function (x) { x.forceClose(); });
}
