// .NET Framework 4.8 / x64. No hardware access until Initialize is explicitly called.
using System;
using System.Collections.Generic;
using System.Threading;

namespace DsxDirect
{
    // The link is single use. Supplied by the controller adapter, never by IPC
    // flags or by a saved scan plan. A serial port open is not axis readiness.
    internal interface IMotionLink
    {
        string Open(string mode, Action<string> fault);
        void InitializeMechanics(string mode, Action<string> trace);
        bool InitializationUncertain { get; }
        void StopInitialization();
        decimal[] ReadPosition();
        void SetCoaxial(uint value);
        MotionTravel VerifiedTravel { get; }
        Action BeginXY(uint slot, int xNm, int yNm);
        Action BeginZ(uint slot, uint zNm);
        void RequestStop(bool z);
        void ClosePort();
        void CloseController();
    }

    // Mechanical state belongs only to the current controller connection.
    internal abstract class MotionTravel
    {
        internal abstract decimal[] Bounds { get; }
        internal abstract uint XYSlot { get; }
        internal abstract uint ZSlot { get; }
        internal abstract void VerifyRange(decimal x, decimal y, decimal z);
        internal abstract void VerifySettled();
    }

    internal sealed partial class MotionDevice
    {
        private readonly IMotionLink link;
        private readonly object work = new object();
        private readonly object dispatch = new object();
        private volatile bool cancelled, connected, closing;
        private bool started, lightOn, lightPending, closed, stopSent;
        private int inFlight; // dispatch lock: 0 = none, 1 = XY, 2 = Z, 3 = startup
        private string startupMode;
        private bool triedMechanics;
        private string fault, releaseError;
        private volatile string detail = "未连接", illumination = "";
        private volatile MotionTravel travel;

        internal MotionDevice(string ctrlDir, Action<string> trace = null) { link = new MotionVendor(ctrlDir, Check, trace); }
        internal MotionDevice(IMotionLink link) { this.link = link; }

        internal void ConfirmProfile(uint nearNm, int port, decimal[] displayed, bool parking)
        {
            var vendor = link as MotionVendor;
            if (vendor == null) return; // non-vendor implementations are test fixtures only
            vendor.ExpectedNearLimit = nearNm;
            vendor.ExpectedPort = port;
            vendor.ExpectedTakeoverPosition = displayed;
            vendor.ParkingConfirmed = parking;
        }

        internal bool CanLight { get { return connected && !closing && !cancelled && Volatile.Read(ref fault) == null; } }
        internal bool CanMove { get { return CanLight && travel != null; } }
        internal bool CanInitializeMotion { get { return CanLight && travel == null && !triedMechanics; } }
        internal decimal[] Bounds { get { return CanMove ? travel.Bounds : null; } }
        internal bool CanVerifyStop { get { return CanMove; } }
        internal string Status
        {
            get
            {
                string error = Volatile.Read(ref fault);
                return detail + illumination + (error == null ? "" : "，状态未知：" + error)
                    + (cancelled && !closing ? "，已取消，请释放本次连接" : "");
            }
        }

        private void Fault(string reason)
        {
            Interlocked.CompareExchange(ref fault, reason ?? "设备异常", null);
        }

        private void Check()
        {
            string reason = Volatile.Read(ref fault);
            if (reason != null) throw new InvalidOperationException("本次设备状态未知，禁止重试：" + reason);
            if (cancelled) throw new OperationCanceledException("操作已中止，请释放本次连接");
            if (closing) throw new InvalidOperationException("正在释放设备");
        }

        private void Ready()
        {
            Check();
            if (!connected) throw new InvalidOperationException("设备尚未连接");
        }

        // Always check before/after camera calls too: the vendor can report
        // a controller fault asynchronously while there is no motion request.
        internal void CheckConnection() { Ready(); }

        internal void Initialize(string mode)
        {
            if (mode != "cold" && mode != "takeover") throw new ArgumentException("启动方式无效");
            lock (work)
            {
                Check();
                if (started) throw new InvalidOperationException("本进程已尝试初始化，不重复打开端口");
                started = true;
                startupMode = mode;
                detail = (mode == "cold" ? "冷启动" : "接管启动") + "，正在核对控制器和设备型号";
                try
                {
                    string identity = link.Open(mode, Fault);
                    Check();
                    travel = link.VerifiedTravel;
                    detail = identity + (travel == null
                        ? "，通信已建立，等待机械初始化"
                        : "，机械状态已核验");
                    connected = true;
                }
                catch (Exception e) { Fault(e.GetBaseException().Message); throw; }
            }
        }

        internal decimal[] InitializeMechanics(Action<string> trace)
        {
            lock (work)
            {
                Ready();
                if (!CanInitializeMotion) throw new InvalidOperationException("本次连接不能重复机械初始化");
                triedMechanics = true;
                lock (dispatch) { Check(); inFlight = 3; }
                try
                {
                    link.InitializeMechanics(startupMode, trace);
                    lock (dispatch) { inFlight = 0; }
                    Check();
                    MotionTravel limits = link.VerifiedTravel;
                    if (limits == null || limits.Bounds == null || limits.Bounds.Length != 6)
                        throw new InvalidOperationException("未能取得有效机械行程");
                    for (int axis = 0; axis < 6; axis += 2)
                        if (limits.Bounds[axis] >= limits.Bounds[axis + 1])
                            throw new InvalidOperationException("机械行程上下界不合法");
                    limits.VerifySettled();
                    decimal[] pos = Read();
                    limits.VerifyRange(XYFromReport(pos[0]),XYFromReport(pos[1]),pos[2]);
                    CheckPosition(pos);
                    Check();
                    travel = limits;
                    detail = "机械初始化已应答，坐标已回读 · 现场试采";
                    return pos;
                }
                catch (Exception ex)
                {
                    Fault(ex.GetBaseException().Message);
                    // Configuration rejection before dispatch is different
                    // from losing contact while the compound operation runs.
                    lock (dispatch) { if (!link.InitializationUncertain) inFlight = 0; }
                    throw;
                }
            }
        }

        private void CheckPosition(decimal[] expected)
        {
            decimal[] pos = Read();
            if (pos[0] != expected[0] || pos[1] != expected[1] || pos[2] != expected[2])
                throw new InvalidOperationException("设备读数变化，禁止继续拍摄");
        }

        internal void VerifyAt(decimal[] expected)
        {
            lock (work)
            {
                Ready();
                if (!CanMove) throw new InvalidOperationException("未确认机械状态");
                try { travel.VerifySettled(); CheckPosition(expected); Check(); }
                catch (Exception ex) { Fault(ex.GetBaseException().Message); throw; }
            }
        }

        private decimal[] Read()
        {
            Ready();
            try
            {
                decimal[] measured = link.ReadPosition();
                Check();
                if (measured == null || measured.Length != 3 || measured[2] < 0m)
                    throw new InvalidOperationException("硬件位置报告不完整或 Z 非法");
                return measured;
            }
            catch (Exception e) { Fault(e.GetBaseException().Message); throw; }
        }

        // Returns *hardware* micrometres, never the signed Z displayed by the APP.
        internal decimal[] Position() { lock (work) return Read(); }

        internal void Light(int percent)
        {
            if (percent < 0 || percent > 100) throw new ArgumentOutOfRangeException("percent");
            lock (work)
            {
                Ready();
                try
                {
                    // HomocentricLight.AsyncSetBrightness, token 06000058. Percentage
                    // is a fraction of the device command range, not measured irradiance.
                    lightPending = true;
                    link.SetCoaxial((uint)((percent * 42352 + 50) / 100));
                    lightPending = false;
                    lightOn = percent > 0;
                    illumination = "，同轴光指令 " + percent + "% 已应答，退出时关灯";
                }
                catch (Exception e) { Fault("同轴光应答未确认：" + e.GetBaseException().Message); throw; }
                Check();
            }
        }

        // Raw XY hard coordinates. The public vendor call takes integer nm and
        // reports integer nm, although spacing is 312.5 nm. Never round to a
        // *different pulse* to make a requested scan fit.
        internal static int XYCommand(decimal um)
        {
            decimal nm = um * 1000m;
            decimal pulse = Math.Round(nm / 312.5m, MidpointRounding.AwayFromZero);
            decimal actual = pulse * 312.5m;
            int encoded = checked((int)Math.Round(actual, MidpointRounding.AwayFromZero));
            if (nm != actual)
                throw new ArgumentOutOfRangeException("um", "XY 不在控制器脉冲网格上");
            return encoded;
        }

        internal static decimal XYFromReport(decimal reportedUm)
        {
            decimal pulse = Math.Round(reportedUm / 0.3125m, MidpointRounding.AwayFromZero);
            decimal physical = pulse * 0.3125m;
            if (XYCommand(physical) != reportedUm * 1000m)
                throw new InvalidOperationException("XY 位置读回与脉冲表示不一致");
            return physical;
        }

        internal static uint ZCommand(decimal um)
        {
            decimal nm = um * 1000m;
            if (nm < 0m || nm > Int32.MaxValue || nm % 10m != 0)
                throw new ArgumentOutOfRangeException("um", "Z 必须为有效的硬件绝对位置，步距为 0.01 µm 的整数倍");
            return (uint)nm;
        }

        internal decimal[] Move(decimal x, decimal y, decimal z, decimal[] expected = null)
        {
            lock (work)
            {
                Ready();
                MotionTravel limits = travel;
                if (limits == null)
                    throw new InvalidOperationException("机械初始化、行程或停稳验证缺失，禁止运动");
                uint zn = ZCommand(z);
                decimal[] origin = Read();
                if (expected != null && (expected.Length != 3 || expected[0] != origin[0] ||
                        expected[1] != origin[1] || expected[2] != origin[2]))
                    throw new InvalidOperationException("移动前实际位置已变化，已取消定位，请重新核对");
                decimal oldX = XYFromReport(origin[0]), oldY = XYFromReport(origin[1]);
                // A stationary axis may echo its last integer-nm readout. A
                // new destination must be an exact physical pulse coordinate.
                if (x == origin[0]) x = oldX;
                if (y == origin[1]) y = oldY;
                int xn = XYCommand(x), yn = XYCommand(y);
                limits.VerifyRange(oldX, oldY, origin[2]);
                limits.VerifyRange(x, y, z);
                bool xy = oldX != x || oldY != y;
                bool focus = ZCommand(origin[2]) != zn;
                if (xy && focus)
                    throw new InvalidOperationException("请分别规划 XY 移动和 Z 调焦，不能推断跨轴移动的顺序");
                try
                {
                    limits.VerifySettled();
                    if (xy || focus)
                    {
                        Action wait;
                        lock (dispatch)
                        {
                            Check();
                            inFlight = focus ? 2 : 1;
                            wait = focus ? link.BeginZ(limits.ZSlot, zn) : link.BeginXY(limits.XYSlot, xn, yn);
                        }
                        // Never hold dispatch across the blocking vendor receive.
                        wait();
                        lock (dispatch) { inFlight = 0; }
                        Check();
                        limits.VerifySettled();
                    }
                    decimal[] end = Read();
                    if (end[0] * 1000m != xn || end[1] * 1000m != yn || end[2] * 1000m != zn)
                        throw new InvalidOperationException("到位复查与目标不符，禁止曝光");
                    CheckPosition(end);
                    Check();
                    return end;
                }
                catch (Exception e)
                {
                    Fault(e.GetBaseException().Message);
                    Stop();
                    throw;
                }
            }
        }

        // Called by a second thread. The stop response itself cannot certify
        // that the motor has stopped or that the earlier move has completed.
        internal void Stop()
        {
            cancelled = true;
            lock (dispatch)
            {
                if (inFlight == 0 || stopSent || closing) return;
                stopSent = true;
                try
                {
                    if (inFlight == 3) link.StopInitialization();
                    else link.RequestStop(inFlight == 2);
                }
                catch (Exception e) { Fault("停止请求失败：" + e.GetBaseException().Message); throw; }
            }
        }

        internal void ClosePort()
        {
            lock (work)
            lock (dispatch)
            {
                if (closing)
                {
                    if (releaseError != null) throw new InvalidOperationException(releaseError);
                    return;
                }
                closing = true;
                if (!started) return;
                var warnings = new List<string>();
                if (inFlight != 0) warnings.Add("运动终态未知");
                if (lightPending) warnings.Add("同轴光最后一次指令结果未知，请现场核实");
                else if (lightOn)
                {
                    // The LED notification echoes a cached value. It cannot
                    // supply the original intensity. Follow normal shutdown
                    // only if we changed this lamp and communication is clean.
                    if (Volatile.Read(ref fault) != null) warnings.Add("同轴光状态未知，请现场核实");
                    else try { link.SetCoaxial(0); lightOn = false; illumination = "，同轴光关闭指令已应答"; }
                    catch (Exception e) { warnings.Add("同轴光关闭失败：" + e.GetBaseException().Message); }
                }
                try { link.ClosePort(); }
                catch (Exception e) { warnings.Add("端口关闭失败：" + e.GetBaseException().Message); }
                connected = false;
                if (warnings.Count != 0)
                {
                    releaseError = String.Join("，", warnings);
                    Fault(releaseError);
                    throw new InvalidOperationException(releaseError);
                }
                detail = "端口已结束，等待控制器退出";
            }
        }

        internal void Close()
        {
            lock (work)
            {
                if (!closed)
                {
                    closed = true;
                    try { ClosePort(); }
                    catch (Exception e) { releaseError = e.Message; }
                    if (started)
                    {
                        try { link.CloseController(); }
                        catch (Exception e)
                        {
                            releaseError = (releaseError == null ? "" : releaseError + "，") +
                                "控制器退出失败：" + e.GetBaseException().Message;
                        }
                    }
                    detail = releaseError == null ? "控制器退出完成" : "控制器释放未确认";
                }
                if (releaseError != null) throw new InvalidOperationException(releaseError);
            }
        }
    }
}
