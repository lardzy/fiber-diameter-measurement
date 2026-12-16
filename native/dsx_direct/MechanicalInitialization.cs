// DSX10-TF / DSX10-SZH / DSX10-MTS only. Never called from inspection, port
// open, photography, or reconnection. Both modes need a fresh explicit INIT.
using System;
using System.Collections;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Threading;

namespace DsxDirect
{
    internal sealed partial class MotionVendor
    {
        private int initializationStarted, startupCancelled, compositeActive;
        public bool InitializationUncertain { get { return Volatile.Read(ref compositeActive) != 0; } }
        internal bool ParkingConfirmed { get; set; }
        internal decimal[] ExpectedTakeoverPosition { get; set; } // displayed hardware µm
        internal int ExpectedPort { get; set; }
        internal uint ExpectedNearLimit { get; set; } // preflight, nm

        public void StopInitialization()
        {
            Interlocked.Exchange(ref startupCancelled, 1);
            // InitializeUnits operates on more than the XY and Z axes. Neither
            // DecelerationStop nor StopZ is a documented abort for this request.
            if (Volatile.Read(ref compositeActive) != 0)
                throw new InvalidOperationException("原厂多机构初始化仍在执行或终态未知。已取消后续步骤，无法通过软件确认各机构停止");
        }

        private void CheckStartup()
        {
            Guard();
            if (Volatile.Read(ref startupCancelled) != 0)
                throw new OperationCanceledException("已取消机械初始化后续操作");
        }

        private void CheckTilt()
        {
            Guard();
            int angle = (int)Call(tilt, "GetTiltAngle", 3000);
            Guard();
            if (angle != 0)
                throw new InvalidOperationException("机架不在直立位置，禁止继续运动。原厂倾角读数 " + angle);
        }

        // Despite their names, the fields are UInt32 on Z and Int32 on XY.
        private static readonly string[] SpeedFields = {
            "_I32InitialSpeed", "_I32MaxSpeed", "_I32AcceralationSpeed"
        };

        internal static object Speed(Type type, int initial, int maximum, int acceleration)
        {
            object speed = Activator.CreateInstance(type);
            int[] values = { initial, maximum, acceleration };
            for (int i = 0; i < SpeedFields.Length; ++i)
            {
                var field = type.GetField(SpeedFields[i]);
                if (field == null || (field.FieldType != typeof(int) && field.FieldType != typeof(uint)))
                    throw new MissingFieldException(type.FullName, SpeedFields[i]);
                field.SetValue(speed, Convert.ChangeType(values[i], field.FieldType, CultureInfo.InvariantCulture));
            }
            return speed;
        }

        internal static string DescribeSpeed(object speed)
        {
            return String.Join(" / ", Array.ConvertAll(SpeedFields, name =>
                Convert.ToString(speed.GetType().GetField(name).GetValue(speed), CultureInfo.InvariantCulture)));
        }

        private void ConfigureSpeed(bool z, Action<string> step)
        {
            object axis = z ? focus : stage;
            uint slot = z ? MechanicalConfiguration.ZSlot : MechanicalConfiguration.XYSlot;
            Type speedType = axis.GetType().Assembly.GetType(Root +
                (z ? "Microscope.ZSpeed" : "Stage.XYSpeed"), true);
            object expected = z
                ? Speed(speedType, MechanicalConfiguration.ZInitial, MechanicalConfiguration.ZSpeed,
                    MechanicalConfiguration.ZAcceleration)
                : Speed(speedType, MechanicalConfiguration.XYInitial, MechanicalConfiguration.XYSpeed,
                    MechanicalConfiguration.XYAcceleration);
            CheckStartup();
            if (z) Call(axis, "SetZSpeed", slot, expected);
            else WriteStageSetting(StageSetting.FollowSpeed);
            CheckStartup();
            string label = (z ? "Z" : "XY") + " 速度档 " + slot;
            step(label + " 已应答，正在回读初速、最大速度和加速度，期望 " + DescribeSpeed(expected));
            CheckStartup();
            object actual = Call(axis, z ? "GetZSpeed" : "GetSpeed", slot, 5000);
            CheckStartup();
            if (actual == null || actual.GetType() != speedType)
                throw new InvalidOperationException(label + " 回读缺失或类型不符");
            string values = DescribeSpeed(actual);
            if (!expected.Equals(actual))
                throw new InvalidOperationException(label + " 回读不符，实际 " + values + "，期望 " + DescribeSpeed(expected));
            step(label + " 回读一致 " + values);
        }

        private void ApplyXYLimits(Action<string> step)
        {
            var stageAssembly = stage.GetType().Assembly;
            Type type = stageAssembly.GetType(Root + "Stage.StageHardwareInformation", true);
            object info = Activator.CreateInstance(type);
            Call(info, "set_XRangeMin", MechanicalConfiguration.XYMin);
            Call(info, "set_XRangeMax", MechanicalConfiguration.XYMax);
            Call(info, "set_YRangeMin", MechanicalConfiguration.XYMin);
            Call(info, "set_YRangeMax", MechanicalConfiguration.XYMax);
            CheckStartup();
            Call(stage, "SetStageHardInformation", info);
            if ((int)Get(info, "StageXMaxSize") != MechanicalConfiguration.XYMax - MechanicalConfiguration.XYMin ||
                (int)Get(info, "StageYMaxSize") != MechanicalConfiguration.XYMax - MechanicalConfiguration.XYMin)
                throw new InvalidOperationException("XY 行程换算不符");
            step("载物台行程换算通过，正在设置 X 行程");
            WriteStageSetting(StageSetting.XRange);
            step("X 行程已应答，正在设置 Y 行程");
            WriteStageSetting(StageSetting.YRange);
            step("Y 行程已应答");
        }

        private enum StageSetting { XRange, YRange, FollowSpeed }

        private void WriteStageSetting(StageSetting setting)
        {
            // SsuStage.SetLimitXY -> SetLimitX/Y (06000063/7e/7f), SetSpeed (5c).
            // The original synchronous wrappers hide two controller errors.
            // Retain the original request handles until the positive replies
            // have actually been checked, using the exact same factory, pulse
            // conversion, parameter order, device queue and timeout.
            string name;
            int[] values;
            switch (setting)
            {
                case StageSetting.XRange:
                case StageSetting.YRange:
                    name = setting == StageSetting.XRange ? "XRANGE" : "YRANGE";
                    int low = (int)Call(stage, "ChangeAbsoluteNanoPosToPulse", MechanicalConfiguration.XYMin);
                    int high = (int)Call(stage, "ChangeAbsoluteNanoPosToPulse", MechanicalConfiguration.XYMax);
                    if (low * 312.5m != MechanicalConfiguration.XYMin || high * 312.5m != MechanicalConfiguration.XYMax)
                        throw new InvalidOperationException("XY 行程脉冲换算不符");
                    values = new[] { low, high };
                    break;
                case StageSetting.FollowSpeed:
                    name = "XYSPD";
                    // The selected profile is exactly representable in pulses.
                    values = new[] { (int)MechanicalConfiguration.XYSlot,
                        (int)(MechanicalConfiguration.XYInitial / 312.5),
                        (int)(MechanicalConfiguration.XYSpeed / 312.5),
                        (int)(MechanicalConfiguration.XYAcceleration / 312.5) };
                    break;
                default: throw new ArgumentOutOfRangeException("setting");
            }
            Type factoryType = stage.GetType().Assembly.GetType(Root + "Stage.StageCommandFactory", true);
            object factory = Get(factoryType, "Instance");
            Type hardware = Load("OlydDevice").GetType(Root + "Device.AHardwareWithPort", true);
            Type command = Load("OlydPort").GetType(Root + "Port.Command.ASendCommand", true);
            MethodInfo send = hardware.GetMethod("AsyncSendCommand",
                BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.ExactBinding,
                null, new[] { command, typeof(int) }, null);
            if (send == null) throw new MissingMethodException(hardware.FullName, "AsyncSendCommand");
            object request = Call(factory, "CreateRequestCommand", name);
            IList args = (IList)Get(request, "SendParameter");
            if (args.Count != 0) throw new InvalidOperationException("原厂载物台命令参数初值不符");
            foreach (int value in values) args.Add(value.ToString(CultureInfo.InvariantCulture));
            CheckStartup();
            object handle = send.Invoke(stage, new object[] { request, 5000 });
            WaitChecked(stage, handle, name);
            CheckStartup();
        }

        private decimal[] ReadStartupPosition()
        {
            CheckStartup();
            decimal[] pos = ReadPosition();
            CheckStartup();
            return pos;
        }

        private static bool SamePoint(decimal[] a, decimal[] b)
        {
            return a != null && b != null && a.Length == 3 && b.Length == 3 &&
                a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
        }

        private static decimal[] ReadStablePosition(Func<decimal[]> read)
        {
            decimal[] first = read();
            if (first == null || first.Length != 3)
                throw new InvalidDataException("初始化期间缺少完整 XYZ 读数");
            decimal[] snapshot = (decimal[])first.Clone();
            if (!SamePoint(snapshot, read()))
                throw new InvalidOperationException("初始化期间两次 XYZ 读数不一致，请现场核实机构状态");
            VerifyCoordinates(snapshot[0], snapshot[1], snapshot[2], MechanicalConfiguration.ZMax);
            return snapshot;
        }

        // The OEM exit task (OlybMicroscopeDomain 0600013b) can park at
        // 55,500,000 nm. This is neither a target nor a new travel limit.
        // Accept only that complete, reviewed XYZ tuple for entry into INIT.
        internal static bool VerifyBeforeInit(string mode, uint expectedNear, uint near,
            decimal[] displayed, bool confirmed, Func<decimal[]> read)
        {
            if (near == 0 || near > MechanicalConfiguration.ZMax || near % 10 != 0 || near != expectedNear)
                throw new InvalidDataException("Z 近端限位与本次预检结果不符，请重新核实观察配置");
            if (mode == "cold")
            {
                if (confirmed || displayed != null)
                    throw new InvalidOperationException("冷启动不能使用接管时的坐标或停放位确认");
                return false; // No reliance on a pre-reference position.
            }
            if (mode != "takeover" || displayed == null || displayed.Length != 3)
                throw new InvalidOperationException("缺少本次接管时确认的 XYZ 坐标");
            decimal[] pos = ReadStablePosition(read);
            if (!SamePoint(displayed, pos))
                throw new InvalidOperationException("接管时的 XYZ 与确认坐标不一致，已取消机械初始化");
            bool parked = pos[0] == 0m && pos[1] == 0m && pos[2] == 55500m;
            if (confirmed && !parked)
                throw new InvalidOperationException("停放位确认只适用于原厂退出位置 (0, 0, 55500) µm");
            if (pos[2] <= near / 1000m) return false;
            if (!parked || !confirmed)
                throw new InvalidOperationException(parked
                    ? "接管位置超出观察限位，需要单独确认原厂退出停放位和全程净空"
                    : "接管位置超出观察限位且与已核实的原厂退出停放位不符，未执行初始化");
            return true;
        }

        // OlybMicroscopeDomain 06000141 rejects enabling a near limit below
        // the current raw position. Never request a corrective move here.
        internal static decimal[] VerifyBeforeLimit(uint near, Func<decimal[]> read)
        {
            decimal[] pos = ReadStablePosition(read);
            if (pos[2] > near / 1000m)
                throw new InvalidOperationException(String.Format(CultureInfo.InvariantCulture,
                    "初始化后 Z 为 {0} µm，超出观察限位 {1} µm，未写入限位，未自动移动至限位内",
                    pos[2], near / 1000m));
            return pos;
        }

        public void InitializeMechanics(string mode, Action<string> progress)
        {
            if (mode != connectedMode || (mode != "cold" && mode != "takeover") || controller == null)
                throw new InvalidOperationException("机械初始化与已连接的控制器会话不符");
            if (Interlocked.Exchange(ref initializationStarted, 1) != 0)
                throw new InvalidOperationException("本次连接已尝试机械初始化，不重复执行");
            uint expectedNear = ExpectedNearLimit;
            bool confirmed = ParkingConfirmed;
            decimal[] displayed = ExpectedTakeoverPosition == null ? null : (decimal[])ExpectedTakeoverPosition.Clone();
            ExpectedNearLimit = 0;
            ParkingConfirmed = false;
            ExpectedTakeoverPosition = null;
            Action<string> step = progress ?? trace;
            CheckStartup();
            step("核对 DSXMSDB 当前机型和原厂 PUBLIC 下的 XY 速度、Z 近端限位");
            Type api = Load("OlymApiWin32CSharp").GetType(
                "Olympus.LI.Triumph.Infrastructure.ApiWin32CSharp.ApiWin32External", true);
            string data = (string)Call(api, "GetUserPublicPath");
            if (String.IsNullOrEmpty(data) || !Path.IsPathRooted(data) || data.StartsWith(@"\\", StringComparison.Ordinal))
                throw new InvalidDataException("原厂公共设备数据路径无效");
            string root = Path.Combine(data, @"OLYMPUS\DSX-BSW\DSX-BSW-CTRL");
            MechanicalConfiguration config = MechanicalConfiguration.Read(
                directory, root, consoleDetected, ExpectedPort, step, opticalTables);
            step("核对初始化前的控制器状态");
            CheckStartup();
            CheckError();
            step("读取机架倾角，非直立或无有效应答时不启动机构");
            CheckStartup();
            CheckTilt();
            step("初始化前机架倾角回读为 0");
            if (mode == "takeover") step("复读两次 XYZ，核对接管时确认的坐标和本次 Z 限位");
            if (VerifyBeforeInit(mode, expectedNear, config.NearLimit, displayed, confirmed, ReadStartupPosition))
                step("已单独确认原厂退出停放位 (0, 0, 55500) µm，仅用于本次初始化，原观察限位保持不变");
            CheckStartup();
            // SC40, TSK_MIC_MICROSCOPE_INITIALIZE_HW, OlybMicroscopeDomain
            // 06000114/129. HeadID=1 excludes DIC and IMG_AS (3,4).
            // FrameID=0 and verified non-manual StageID=2 include XY (6).
            step("正在执行原厂多机构初始化，机构可能移动。本步骤无法通过软件确认中断");
            Interlocked.Exchange(ref compositeActive, 1);
            try { CheckStartup(); }
            catch { Interlocked.Exchange(ref compositeActive, 0); throw; }
            Call(controller, "InitializeUnits", "1,2,5,6,7");
            Interlocked.Exchange(ref compositeActive, 0);
            step("原厂多机构初始化已返回，正在复查控制器状态和倾角");
            CheckStartup();
            CheckError();
            CheckTilt();
            step("控制器状态正常，机架倾角回读为 0，设置并核对 Z 速度档 3");
            ConfigureSpeed(true, step);
            step("应用观察限位前再次核对机架和初始化后的 XYZ");
            CheckStartup();
            CheckError();
            CheckTilt();
            decimal[] pos = VerifyBeforeLimit(config.NearLimit, ReadStartupPosition);
            step(String.Format(CultureInfo.InvariantCulture,
                "初始化后 XYZ 两次读数一致 ({0}, {1}, {2}) µm，正在应用观察限位 {3} µm",
                pos[0], pos[1], pos[2], config.NearLimit / 1000m));
            CheckStartup();
            Call(focus, "SetNearLimitPoint", config.NearLimit);
            step("Z 近端限位设置已返回，正在核对控制器状态");
            CheckStartup();
            CheckError();
            step("设置 X、Y 行程并分别核验控制器应答");
            ApplyXYLimits(step);
            step("设置并核对 XY 速度档 7");
            ConfigureSpeed(false, step);
            CheckStartup();
            CheckError();
            CheckTilt();
            CheckStartup();
            travel = new MechanicalTravel(this, config.NearLimit);
            step("XY 和 Z 速度已读回，行程设置已应答，正在复查坐标");
        }

        private static void VerifyCoordinates(decimal x, decimal y, decimal z, uint nearLimit)
        {
            if (x < MechanicalConfiguration.XYMin / 1000m || x > MechanicalConfiguration.XYMax / 1000m ||
                y < MechanicalConfiguration.XYMin / 1000m || y > MechanicalConfiguration.XYMax / 1000m)
                throw new ArgumentOutOfRangeException("XY", "位置超出本机 XY 行程");
            if (z < 0m || z > nearLimit / 1000m)
                throw new ArgumentOutOfRangeException("Z", "位置超出当前 Z 限位，未放宽设备配置");
        }

        private sealed class MechanicalTravel : MotionTravel
        {
            private readonly MotionVendor owner;
            private readonly uint near;
            internal MechanicalTravel(MotionVendor vendor, uint limit) { owner = vendor; near = limit; }
            internal override uint XYSlot { get { return MechanicalConfiguration.XYSlot; } }
            internal override uint ZSlot { get { return MechanicalConfiguration.ZSlot; } }
            internal override decimal[] Bounds
            {
                get
                {
                    return new[] { MechanicalConfiguration.XYMin / 1000m, MechanicalConfiguration.XYMax / 1000m,
                        MechanicalConfiguration.XYMin / 1000m, MechanicalConfiguration.XYMax / 1000m, 0m, near / 1000m };
                }
            }

            internal override void VerifyRange(decimal x, decimal y, decimal z)
            {
                VerifyCoordinates(x, y, z, near);
            }

            internal override void VerifySettled()
            {
                // MotionDevice also checks the exact move reply and performs
                // fresh coordinate queries. No single read proves stationarity.
                if (!Object.ReferenceEquals(owner.travel, this))
                    throw new InvalidOperationException("机械状态不属于当前连接");
                owner.CheckStartup();
                owner.CheckError();
                owner.CheckTilt();
            }
        }
    }
}
