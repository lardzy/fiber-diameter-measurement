// DsxDirectHost x64, .NET Framework 4.8. No vendor reference is loaded on startup.
// One worker owns the instruments. The pipe reader also accepts out-of-band stop.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using Map = System.Collections.Generic.Dictionary<string,object>;

namespace DsxDirect
{
    internal static class Program
    {
        static readonly BlockingCollection<Map> queue = new BlockingCollection<Map>(1);
        static readonly object outputLock = new object();
        static readonly object interruptLock = new object();
        static readonly string generation = Guid.NewGuid().ToString("N");
        static readonly string ctrl = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                                                   @"OLYMPUS\DSX-BSW\DSX-BSW-CTRL");
        static readonly string[,] identities = {
            {"MALPCI64.dll", "5d40a5b845f7cee59cc7a1d629dc98ff7022b5912ca0820370865764d9f7efad"},
            {"OlycLogging.dll", "203134d25b6a4b7bd1eaf4ba8ee8c735bb227185d923e333354326901fe3ed59"},
            {"OlymApiDpDefinition64.dll", "b878d9a9e9dc3687d11914f50d860e9dab84c750e17afb00057b99f87ea73584"},
            {"DSX-BSW-CTRL.exe", "99927e1185bcb7fee71d3ed6a497637600e7b9dfe459825e1429746c853aa7aa"},
            {"OlydPort.dll", "5f1c56f28a6f5c6a0ca5a0dc1918133bc4404b13fd5aa186fa909ed9e9ce804b"},
            {"OlydDeviceControl.dll", "b3b8ef0270606b2af3605b527e8d3b8e968085860424e77a3572cc152365141a"},
            {"OlydCamera.dll", "19a1e1b01cafda823c8daafe11f3b461705157213798f116fd90dc25119a0955"},
            {"CamDriver64.dll", "2a5469f216345909be66d8bfe59a9a3ab03f05ba962d075440980336729566d1"},
            {"CamBoard64.dll", "2414397002f029be53ecd8c5dba88c7c04446b51df450cb15d7490d88f1763d0"}
        };
        static Mutex lease;
        static volatile bool owns, connected, stopped, fault, closing, exit;
        static volatile MotionDevice motion;
        static volatile CameraDevice camera;
        static string mode;
        static string pendingShot;
        static decimal[] atTarget;
        static long arrived;
        static BinaryWriter output;
        static int active;
        const string LeaseName = @"Global\FDM.DSX1000.Direct.Device.1";

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        static extern bool SetDllDirectory(string path);

        static string Inspect()
        {
            if (!Environment.Is64BitProcess) throw new InvalidOperationException("需要 64 位设备进程");
            foreach (string name in new [] {"DSX-BSW-APP","DSX-BSW-CTRL"})
            {
                Process[] list = Process.GetProcessesByName(name);
                foreach (Process p in list) p.Dispose();
                if (list.Length != 0) throw new InvalidOperationException("请先正常退出 " + name + "，等设备释放后再试");
            }
            if (!Directory.Exists(ctrl)) throw new DirectoryNotFoundException("未找到原厂安装目录 " + ctrl);
            using (SHA256 sha = SHA256.Create())
            {
                for (int i = 0; i < identities.GetLength(0); i++)
                {
                    using (Stream f = File.OpenRead(Path.Combine(ctrl, identities[i,0])))
                    {
                        string hash = BitConverter.ToString(sha.ComputeHash(f)).Replace("-","").ToLowerInvariant();
                        if (hash != identities[i,1])
                            throw new InvalidDataException("安装版本与实机分析副本不符：" + identities[i,0] + " " + hash);
                    }
                }
            }
            MotionVendor.Inspect(ctrl);
            return "离线检查通过，设备库与相机身份匹配。" + CameraDevice.Inspect(ctrl);
        }

        // Diagnostics only. During initialization the provider path and
        // settings are resolved again and checked against the live station DB.
        static Map InspectStationFiles()
        {
            var details = new List<string>();
            var report = new Map { {"steps", details}, {"available", false} };
            try
            {
                string data = Environment.GetEnvironmentVariable("PUBLIC");
                if (String.IsNullOrEmpty(data)) data = @"C:\Users\Public";
                if (!Path.IsPathRooted(data) || data.StartsWith(@"\\", StringComparison.Ordinal))
                    throw new InvalidDataException("本机 PUBLIC 路径无效");
                string root = Path.Combine(data, @"OLYMPUS\DSX-BSW\DSX-BSW-CTRL");
                uint near = MechanicalConfiguration.ReadSettings(root, details.Add);
                report["near_nm"] = near;
                report["near_um"] = near / 1000m;
                report["profile"] = MechanicalObservation.StationUser;
                report["available"] = true;
            }
            catch (InvalidDataException ex) { details.Add(ex.Message); }
            catch (Exception ex) { details.Add(ex.GetType().Name); }
            return report;
        }

        // Also run when the user's XML is unavailable. One report should
        // explain both failures without opening the control port or camera.
        static Map InspectDatabase()
        {
            var steps = new List<string>();
            var report = new Map { {"available",false}, {"steps",steps} };
            try
            {
                report["port"] = MechanicalConfiguration.ReadPort(ctrl);
                report["port"] = MechanicalConfiguration.ReadDatabase(ctrl,null,steps.Add,report);
                report["available"] = true;
            }
            catch (InvalidDataException ex) { steps.Add(ex.Message); }
            catch (Exception ex) { steps.Add(MechanicalConfiguration.Diagnostic(ex)); }
            return report;
        }

        static void Acquire()
        {
            if (lease != null) throw new InvalidOperationException("当前进程已有设备会话");
            lease = new Mutex(false, LeaseName);
            try
            {
                try { owns = lease.WaitOne(0); }
                catch (AbandonedMutexException)
                {
                    owns = true;
                    throw new InvalidOperationException("上次设备进程异常退出，需现场确认设备状态");
                }
                if (!owns) throw new InvalidOperationException("已有独立采集程序占用设备");
            }
            catch { Release(); throw; }
        }

        static void Release()
        {
            if (owns) lease.ReleaseMutex();
            owns = false;
            if (lease != null) lease.Dispose();
            lease = null;
        }

        static string Describe(Exception ex)
        {
            List<string> details = new List<string>();
            for (Exception e = ex; e != null && details.Count < 6; e = e.InnerException)
            {
                Win32Exception win = e as Win32Exception;
                FileNotFoundException file = e as FileNotFoundException;
                string info = e.GetType().Name + " 0x" + e.HResult.ToString("X8");
                if (win != null) info += " Win32=" + win.NativeErrorCode;
                if (file != null) info += " " + file.FileName;
                details.Add(info + " " + e.Message.Substring(0,Math.Min(600,e.Message.Length)));
            }
            return String.Join(" / ",details);
        }

        static string ErrorText(string operation, Exception ex)
        {
            return operation + "：" + Describe(ex);
        }

        static Map Result(Map request, bool ok, string message)
        {
            return new Map {
                {"protocol",1}, {"id",request["id"]}, {"operation",request["operation"]},
                {"ok",ok}, {"generation",generation}, {"message",message},
                {"uncertain",fault}, {"owns",owns}, {"mode",mode}, {"ticks",Stopwatch.GetTimestamp()},
                {"frequency",Stopwatch.Frequency}
            };
        }

        static void Reply(Map data, byte[] pixels)
        {
            byte[] json = Encoding.UTF8.GetBytes(new JavaScriptSerializer().Serialize(data));
            lock(outputLock)
            {
                output.Write(json.Length);
                output.Write(pixels == null ? 0 : pixels.Length);
                output.Write(json);
                if (pixels != null) output.Write(pixels);
                output.Flush();
            }
        }

        static void Trace(Map request, string step)
        {
            Map data = Result(request,true,step);
            data["trace"] = true;
            if (motion != null) data["motion"] = motion.Status;
            if (camera != null) data["camera"] = camera.Status;
            Reply(data,null);
        }

        static void NotCancelled()
        {
            if (exit || stopped || fault) throw new InvalidOperationException("已中止或设备状态未知，请核对并释放");
        }

        static void Interrupt()
        {
            stopped = true;
            lock(interruptLock)
            {
                if (!owns || closing) return;
                List<string> errors = new List<string>();
                if (motion != null)
                    try { motion.Stop(); } catch(Exception e) { errors.Add(ErrorText("运动停止",e)); }
                if (camera != null)
                    try { camera.Stop(); } catch(Exception e) { errors.Add(ErrorText("相机停止",e)); }
                if (errors.Count > 0) { fault = true; throw new InvalidOperationException(String.Join(" / ",errors)); }
            }
        }

        static void StopReply(Map req)
        {
            try
            {
                Interrupt();
                bool confirmed = owns && connected && !fault && !closing && motion != null &&
                    motion.CanVerifyStop && Interlocked.CompareExchange(ref active, 0, 0) == 0;
                Map r = Result(req,true,confirmed ? "已确认停止，请释放设备" : "已阻止后续操作，尚未确认机械停稳，请现场核对");
                r["stop_confirmed"] = confirmed;
                Reply(r,null);
            }
            catch(Exception e) { Reply(Result(req,false,ErrorText("中止",e)),null); }
        }

        static void Close()
        {
            lock(interruptLock)
            {
                closing = true;
                connected = false;
                // Do not return to home and do not equate closing handles with stopping.
                List<string> errors = new List<string>();
                if (motion != null)
                    try { motion.ClosePort(); } catch(Exception e) { errors.Add(ErrorText("端口释放",e)); }
                if (camera != null)
                    try { camera.Close(); } catch(Exception e) { errors.Add(ErrorText("相机释放",e)); }
                if (motion != null)
                    try { motion.Close(); } catch(Exception e) { errors.Add(ErrorText("控制器释放",e)); }
                if (errors.Count > 0)
                {
                    fault = true;
                    throw new InvalidOperationException("释放未确认：" + String.Join(" / ",errors));
                }
                Release();
            }
        }

        static decimal Number(Map r, string k)
        {
            return decimal.Parse((string)r[k], NumberStyles.AllowLeadingSign | NumberStyles.AllowDecimalPoint,
                                 CultureInfo.InvariantCulture);
        }

        static Map Execute(Map req, out byte[] pixels)
        {
            pixels = null;
            string op = (string)req["operation"];
            if (op == "hello") return Result(req,true,"DSX1000 独立设备进程 · x64");
            if (op == "preflight")
            {
                Acquire();
                try
                {
                    Map result = Result(req,true,Inspect());
                    result["owns"] = false;
                    Map present = new Map();
                    foreach (string file in new [] {"CSharpLogging64.dll", "LoggingLibrary64.dll", "MALPCI64.dll",
                            "DP1394API64.dll", "IBM.Data.DB2.dll", "msvcp120.dll", "msvcr120.dll",
                            "OlyIPCommon64.dll", "OlyVega64.dll", "OlyAlnath64.dll", "OlyHamal64.dll",
                            "OlyDeneb64.dll", "OlyAltair64.dll", "OlyNaos64.dll", "OlySpica64.dll",
                            "OlyMirfak64.dll", "OlyAtlas64.dll"})
                        present[file] = File.Exists(Path.Combine(ctrl,file));
                    foreach (string file in new [] {"vcomp120.dll","vcruntime140.dll","avifil32.dll"})
                        present["system/" + file] = File.Exists(Path.Combine(Environment.SystemDirectory,file));
                    foreach (string file in new [] {"DsxConfig32.exe","DsxConfig32.exe.config","DsxConfig64.exe","DsxConfig64.exe.config"})
                        present["helper/" + file] = File.Exists(Path.Combine(AppDomain.CurrentDomain.BaseDirectory,file));
                    result["support_files"] = present;
                    var station = InspectStationFiles();
                    var db = InspectDatabase();
                    result["station_settings"] = station;
                    result["station_db"] = db;
                    result["message"] = "控制器和相机文件核对通过。用户观察配置" +
                        ((bool)station["available"] ? "通过" : "未通过") +
                        "，DSXMSDB 只读检查" + ((bool)db["available"] ? "通过" : "未通过");
                    return result;
                }
                finally { Release(); }
            }
            if (op == "close")
            {
                if (closing) throw new InvalidOperationException("释放结果未知，不重复操作");
                // Final read only. Never move, reconnect or obstruct a release on an unavailable coordinate.
                decimal[] lastPosition = null;
                if (connected && !fault && !stopped && motion != null && motion.CanMove)
                {
                    try { lastPosition = motion.Position(); }
                    catch (Exception e) { Trace(req,ErrorText("释放前最后坐标未确认",e)); }
                }
                Trace(req,"正在依次释放端口、相机和控制器");
                Close();
                Map done = Result(req,true,"控制资源已释放，未执行自动归位");
                done["released"] = true;
                done["last_position"] = lastPosition;
                done["resources"] = new Map { {"port", motion == null ? "unused" : "closed"},
                    {"camera", camera == null ? "unused" : "closed"}, {"control", "released"} };
                return done;
            }
            NotCancelled();
            // A single-use position receipt is invalidated by any intervening
            // command, including an ordinary preview request.
            string preceding = pendingShot;
            pendingShot = null;
            if (op == "initialize")
            {
                mode = (string)req["mode"];
                if (closing || connected || motion != null || camera != null ||
                    (mode != "cold" && mode != "takeover") || !true.Equals(req["confirmed"]))
                    throw new InvalidOperationException("未选择启动方式或未确认初始化");
                Acquire();
                try { Inspect(); } catch { Release(); throw; }
                if (!SetDllDirectory(ctrl)) throw new InvalidOperationException("无法设置原厂依赖目录");
                NotCancelled();
                Trace(req,"正在创建控制器并核对串行端口、错误码和机型");
                Action<string> trace = delegate(string step) { Trace(req,step); };
                motion = new MotionDevice(ctrl,trace);
                NotCancelled();
                motion.Initialize(mode);
                NotCancelled();
                Trace(req,"正在初始化 CM74");
                camera = new CameraDevice(ctrl);
                NotCancelled();
                camera.Initialize(trace);
                motion.CheckConnection();
                NotCancelled();
                decimal[] pos = null;
                if (mode == "takeover")
                {
                    Trace(req,"正在核实接管后的硬件坐标");
                    pos = motion.Position();
                }
                NotCancelled();
                connected = true;
                Map result = Result(req,true,motion.Status + " / " + camera.Status);
                result["position"] = pos;
                result["can_initialize_motion"] = motion.CanInitializeMotion;
                result["position_pending"] = pos == null;
                result["optics_supported"] = true;
                result["can_move"] = motion.CanMove && motion.CanVerifyStop;
                result["can_capture"] = camera.CanCapture;
                result["can_light"] = motion.CanLight;
                result["can_expose"] = camera.CanExpose;
                result["freshness_verified"] = camera.CanVerifyFreshness;
                result["stop_supported"] = motion.CanVerifyStop;
                return result;
            }
            if (!connected || !owns) throw new InvalidOperationException("设备未连接");
            motion.CheckConnection();
            Map data = Result(req,true,"");
            switch(op)
            {
                case "mechanics":
                    if (!motion.CanInitializeMotion || !true.Equals(req["confirmed"]) ||
                        !mode.Equals(req["mode"]) || !generation.Equals(req["session"]))
                        throw new InvalidOperationException("需要本次会话的机械初始化确认");
                    int profileNear = (int)req["near_nm"];
                    int dbPort = (int)req["db_port"];
                    if (profileNear <= 0 || profileNear > MechanicalConfiguration.ZMax ||
                        profileNear % 10 != 0 || dbPort < 1 || dbPort > 65535)
                        throw new InvalidOperationException("预检信息无效，请重新检查");
                    decimal[] display = mode == "takeover" ? new [] {
                        Number(req,"from_x"), Number(req,"from_y"), Number(req,"from_z") } : null;
                    motion.ConfirmProfile((uint)profileNear, dbPort, display, true.Equals(req["parking_confirmed"]));
                    Trace(req, "检查机械配置与初始化条件");
                    data["position"] = motion.InitializeMechanics(delegate(string step) {
                        Trace(req,step); NotCancelled();
                    });
                    NotCancelled();
                    data["bounds"] = motion.Bounds;
                    data["can_move"] = motion.CanMove;
                    data["stop_supported"] = motion.CanVerifyStop;
                    data["message"] = motion.Status;
                    break;
                case "optics":
                case "optical":
                case "park_optics":
                    if (!generation.Equals(req["session"]) || !motion.CanMove || !motion.CanVerifyStop)
                        throw new InvalidOperationException("本次机械与光学会话未就绪");
                    if (op == "optics") data["optics"] = motion.Optics();
                    else if (op == "optical")
                        data["optics"] = motion.Optical((string)req["field"], (int)req["value"],
                            (int)req["seat_type"], (int)req["seat_id"], (int)req["slot"], (string)req["lens"]);
                    else
                    {
                        if (!true.Equals(req["confirmed"])) throw new InvalidOperationException("未确认退出");
                        data["parking"] = motion.ParkOptics(delegate(string step) { Trace(req, step); NotCancelled(); });
                    }
                    NotCancelled();
                    break;
                case "position":
                    if (mode == "cold" && !motion.CanMove)
                        throw new InvalidOperationException("冷启动应先完成机械初始化");
                    data["position"] = motion.Position();
                    break;
                case "move":
                    if (!motion.CanMove || !motion.CanVerifyStop)
                        throw new InvalidOperationException("机械初始化、限位或停止尚未核实");
                    bool trial = req.ContainsKey("trial") && true.Equals(req["trial"]);
                    if (trial && !camera.CanVerifyFreshness)
                        throw new InvalidOperationException("手动曝光试拍尚未通过");
                    if (!generation.Equals(req["session"])) throw new InvalidOperationException("运动会话已更换");
                    if (req.ContainsKey("holder_change") && true.Equals(req["holder_change"]))
                    {
                        if (trial) throw new InvalidOperationException("采集中不能更换镜座");
                        motion.VerifySeatAbsent();
                        NotCancelled();
                    }
                    atTarget = motion.Move(Number(req,"x"), Number(req,"y"), Number(req,"z"),
                        new [] { Number(req,"from_x"), Number(req,"from_y"), Number(req,"from_z") });
                    NotCancelled();
                    data["position"] = atTarget;
                    arrived = Stopwatch.GetTimestamp();
                    data["arrival_ticks"] = arrived;
                    if (trial)
                    {
                        pendingShot = (string)req["id"];
                        data["shot_for_move"] = pendingShot;
                    }
                    break;
                case "light":
                    if (!motion.CanLight) throw new InvalidOperationException("照明控制未就绪");
                    int percent = (int)req["percent"];
                    if (percent < 0 || percent > 100) throw new ArgumentOutOfRangeException("percent");
                    motion.Light(percent);
                    data["message"] = motion.Status;
                    break;
                case "exposure":
                    if (!camera.CanExpose) throw new InvalidOperationException("曝光控制未就绪");
                    camera.Exposure((double)Number(req,"milliseconds"));
                    NotCancelled();
                    int testWidth, testHeight;
                    string testFormat, testId;
                    camera.Capture(out testWidth,out testHeight,out testFormat,out testId);
                    NotCancelled();
                    data["receipt"] = camera.LastReceipt;
                    data["freshness_verified"] = camera.CanVerifyFreshness;
                    data["message"] = camera.Status + (camera.CanVerifyFreshness ? " · 试拍通过" : " · 试拍未满足逐层采集条件");
                    break;
                case "frame":
                    if (!camera.CanCapture) throw new InvalidOperationException("无可用的相机帧");
                    int width, height;
                    string format, id;
                    if (req.ContainsKey("after_move"))
                    {
                        if (preceding == null || !preceding.Equals(req["after_move"]) ||
                            !generation.Equals(req["session"]) || !motion.CanMove || !camera.CanVerifyFreshness)
                            throw new InvalidOperationException("运动和曝光请求不匹配或试拍未通过");
                        motion.VerifyAt(atTarget);
                        NotCancelled();
                        data["before_ticks"] = Stopwatch.GetTimestamp();
                        pixels = camera.CaptureScan(out width,out height,out format,out id);
                        NotCancelled();
                        motion.VerifyAt(atTarget);
                        data["after_ticks"] = Stopwatch.GetTimestamp();
                        data["position"] = atTarget;
                        data["after_move"] = preceding;
                        data["arrival_ticks"] = arrived;
                    }
                    else pixels = camera.Capture(out width,out height,out format,out id);
                    NotCancelled();
                    if (pixels == null || width <= 0 || height <= 0 || pixels.Length != checked(width*height*3))
                        throw new InvalidDataException("相机像素尺寸错误");
                    data["width"] = width; data["height"] = height; data["format"] = format;
                    data["frame_id"] = id; data["message"] = camera.Status;
                    data["receipt"] = camera.LastReceipt;
                    data["freshness_verified"] = camera.CanVerifyFreshness;
                    break;
                default: throw new InvalidOperationException("不支持的命令");
            }
            motion.CheckConnection();
            NotCancelled();
            data["finished_ticks"] = Stopwatch.GetTimestamp();
            return data;
        }

        static void Work()
        {
            try
            {
                foreach(Map req in queue.GetConsumingEnumerable())
                {
                    Interlocked.Exchange(ref active,1);
                    Map response;
                    byte[] pixels = null;
                    try { response = Execute(req,out pixels); }
                    catch(Exception ex)
                    {
                        if (owns) fault = true;
                        response = Result(req,false,ErrorText((string)req["operation"],ex));
                        if (motion != null) response["motion"] = motion.Status;
                        if (camera != null) response["camera"] = camera.Status;
                        if (camera != null && (string)req["operation"] == "frame")
                            response["last_receipt"] = camera.LastReceipt;
                        pixels = null;
                    }
                    finally { Interlocked.Exchange(ref active,0); }
                    if (!exit) Reply(response,pixels);
                }
            }
            catch(IOException) { exit = true; }
            finally
            {
                if (owns && !closing)
                {
                    try { Interrupt(); } catch { fault = true; }
                    try { Close(); } catch { fault = true; }
                }
            }
        }

        static int Main(string[] args)
        {
            if (args.Length != 1 || args[0] != "--stdio") return 2;
            CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
            output = new BinaryWriter(Console.OpenStandardOutput());
            Console.SetOut(TextWriter.Null);
            Thread worker = new Thread(Work);
            worker.SetApartmentState(ApartmentState.STA);
            worker.Start();
            try
            {
                using (StreamReader reader = new StreamReader(Console.OpenStandardInput(), Encoding.UTF8))
                {
                    string line;
                    while (!exit && (line = reader.ReadLine()) != null)
                    {
                        if (line.Length > 8192) break;
                        Map req = new JavaScriptSerializer().Deserialize<Map>(line);
                        if (!1.Equals(req["protocol"]) || !(req["id"] is string)) break;
                        if ((string)req["operation"] == "stop") StopReply(req);
                        else if (!queue.TryAdd(req)) Reply(Result(req,false,"设备正在处理其他请求"),null);
                    }
                }
            }
            catch(Exception) { fault = true; }
            finally
            {
                exit = true;
                if (owns && !closing) try { Interrupt(); } catch { fault = true; }
                queue.CompleteAdding();
                worker.Join();
            }
            return owns ? 3 : 0;
        }
    }
}
