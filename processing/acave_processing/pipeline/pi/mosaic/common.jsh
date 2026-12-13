// AstroCave mosaics: shared by the panel and mosaic scripts. Each reads mosaic/job.json.
var MJ = JSON.parse(File.readTextFile("@SCRIPTS@/mosaic/job.json"));
function mWrite(p, s) { var f = new File; f.createForWriting(p); f.outText(s); f.close(); }
var mLog = [];
function mStatus(step, extra) {
   var o = { step: step, utc: (new Date()).toISOString(), log: mLog }; if (extra) for (var k in extra) o[k] = extra[k];
   mWrite(MJ.work + "/status.json", JSON.stringify(o)); console.writeln("<b>AstroCave mosaic:</b> " + step);
}
function mFind(dir, pat) { var out = [], ff = new FileFind; if (ff.begin(dir + "/" + pat)) do { out.push(dir + "/" + ff.name); } while (ff.next()); ff.end(); out.sort(); return out; }
function mDir(d) { if (!File.directoryExists(d)) File.createDirectory(d, true); }
function mCloseAll() { ImageWindow.windows.forEach(function (x) { x.forceClose(); }); }
function mMust(ok, what) { if (!ok) throw new Error(what + " failed"); }
