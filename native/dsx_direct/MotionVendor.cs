// Managed interface for the specific installation surveyed on 2026-10-27.
// Resolve only the documented methods in the retained member records, and
// never send ad hoc strings to a serial port. See docs/dsx_direct_motion.md.
using System;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;
using System.Threading;

namespace DsxDirect
{
    internal sealed partial class MotionVendor : IMotionLink
    {
        private const string Root = "Olympus.LI.Triumph.Device.";
        private readonly string directory;
        private object controller, stage, focus, coaxial;
        private bool initAttempted, portAttempted;
        private string callbackFailure;
        private readonly Action checkCancellation;
        private readonly Action<string> trace;

        private volatile MotionTravel travel;
        private string connectedMode;
        private object tilt;
        private bool consoleDetected;
        public MotionTravel VerifiedTravel { get { return travel; } }

        internal MotionVendor(string ctrlDir, Action checkCancellation = null, Action<string> trace = null)
        {
            directory = Path.GetFullPath(ctrlDir);
            this.checkCancellation = checkCancellation;
            this.trace = trace ?? delegate(string step) { };
        }

        // Match the studied CLR bindings. Hash all before opening the first
        // assembly, in particular before evaluating any vendor static getter.
        private static readonly string[,] Libraries = {
            { "OlydPort", "5f1c56f28a6f5c6a0ca5a0dc1918133bc4404b13fd5aa186fa909ed9e9ce804b" },
            { "OlydDeviceControl", "b3b8ef0270606b2af3605b527e8d3b8e968085860424e77a3572cc152365141a" },
            { "OlydDevice", "5e1da5ce793f71258b95fd06f3960e1376841403acfe5e7b6f6753fde8a7183d" },
            { "OlydDeviceException", "df5fff554b22940e58bd0ff5a7564531743c0ee7335ad4991eb6384d41f0af10" },
            { "OlydStage", "2b81ecb535e5e9f8b96b2dfdf7e871a2a9310ffbf3d59e36fdb8300130ff6194" },
            { "OlydMicroscope", "f3d42e588a5ea19570db681ec1886b05da8e7a69d858ff04d6698d58a654d810" },
            { "OlydCamera", "19a1e1b01cafda823c8daafe11f3b461705157213798f116fd90dc25119a0955" },
            { "OlydConsole", "b585b8d8fe58c0dfc28bf62527d3d74076d2a25ee116ba5b75d6accdf4cd3737" },
            { "OlymApiWin32CSharp", "d5c7894e54d12cf8df2d4796bc079fa2fb7f174a10ad0e06861504da3d36d69d" }
        };

        internal static void Inspect(string ctrlDir)
        {
            using (var hash = SHA256.Create())
            {
                for (int i = 0; i < Libraries.GetLength(0); ++i)
                {
                    string path = Path.Combine(ctrlDir, Libraries[i, 0] + ".dll");
                    using (var file = File.OpenRead(path))
                    {
                        string actual = BitConverter.ToString(hash.ComputeHash(file)).Replace("-", "");
                        if (!String.Equals(actual, Libraries[i, 1], StringComparison.OrdinalIgnoreCase))
                            throw new InvalidDataException("设备库与已分析的版本不一致：" + Path.GetFileName(path));
                    }
                }
            }
        }

        private Assembly Load(string name)
        {
            string path = Path.Combine(directory, name + ".dll");
            var a = Assembly.LoadFrom(path);
            if (!String.Equals(a.Location, path, StringComparison.OrdinalIgnoreCase))
                throw new FileLoadException("设备库加载路径不符", path);
            return a;
        }

        // Exact parameter types matter: MoveAbsolutely, for instance, has both
        // a five and a seven argument overload and two coordinate systems.
        private static object Call(object target, string name, params object[] args)
        {
            var expected = Array.ConvertAll(args, x => x.GetType());
            return Invoke(target, name, expected, args);
        }

        private static object Invoke(object target, string name, Type[] types, object[] args)
        {
            var owner = target as Type;
            var flags = BindingFlags.Public | BindingFlags.ExactBinding |
                (owner != null ? BindingFlags.Static : BindingFlags.Instance);
            Type type = owner ?? target.GetType();
            var member = type.GetMethod(name, flags, null, types, null);
            if (member == null) throw new MissingMethodException(type.FullName, name);
            return member.Invoke(owner != null ? null : target, args);
        }

        private static object Get(object owner, string name)
        {
            object result = Call(owner, "get_" + name);
            if (result == null) throw new InvalidOperationException("设备库返回空属性：" + name);
            return result;
        }

        private void Guard()
        {
            if (checkCancellation != null) checkCancellation();
            string error = Volatile.Read(ref callbackFailure);
            if (error != null) throw new InvalidOperationException(error);
        }

        private void Listen(object source, string eventName, Action<string> fault)
        {
            // Controller holds delegates until ExitInstance. Do not invoke any
            // hardware method or acquire the work lock from a vendor callback.
            var evt = source.GetType().GetEvent(eventName);
            if (evt == null) throw new MissingMemberException(source.GetType().FullName, eventName);
            Action<object, object> handler = delegate(object sender, object args) {
                Interlocked.CompareExchange(ref callbackFailure, eventName, null);
                fault(eventName);
            };
            evt.AddEventHandler(source, Delegate.CreateDelegate(evt.EventHandlerType, handler.Target, handler.Method));
        }

        private string ReadControllerStatus()
        {
            Guard();
            string code = (string)Call(controller, "GetErrorCode");
            Guard();
            return code;
        }

        internal static void RequireClearStatus(string code)
        {
            if (code != "E00000000")
                throw new InvalidOperationException("控制器报告错误或返回未知状态：" +
                    (String.IsNullOrWhiteSpace(code) ? "无有效状态码" : code));
        }

        private void CheckError()
        {
            RequireClearStatus(ReadControllerStatus());
        }

        // ApplicationService.GetErrorCodeTask (06000017) distinguishes
        // nonfatal status at startup. Only handle the single stop code also
        // identified by the station log. Do not retry any command or clear
        // a fault. Every subsequent check, including before INIT, is strict.
        internal static void CheckOpeningStatus(Func<string> read, Action<string> progress)
        {
            string code = read();
            if (code != "E01160133")
            {
                RequireClearStatus(code);
                return;
            }
            progress("首次连接读到 E01160133（Z 移动被指令停止），将只读复查两次，尚未发出机械初始化指令");
            for (int i = 1; i <= 2; ++i)
            {
                string fresh = read();
                if (fresh != "E00000000")
                    throw new InvalidOperationException("E01160133 后第 " + i + " 次复查未通过（" +
                        (String.IsNullOrWhiteSpace(fresh) ? "无有效状态码" : fresh) +
                        "），已停止连接，请现场核实设备状态");
                progress("控制器状态复查 " + i + "/2 正常 E00000000");
            }
        }

        internal static bool InspectAccessories(string console, string bled, Action<string> progress)
        {
            // ApplicationService.SystemConfigurationCheckTask (06000027):
            // compare CNSL, but TF uses BackLightAvailable from the DB.
            bool present = !String.IsNullOrWhiteSpace(console);
            if (present && console != "DSX10-CSL" && console != "DSX2-CNSL")
                throw new InvalidDataException("未识别的控制台型号 CNSL，请核实设备配置");
            string light = bled == "BLED" ? "已上报" :
                (String.IsNullOrWhiteSpace(bled) ? "未上报" : "未知");
            progress("设备识别 CNSL=" + (present ? console : "无") + "，BLED=" + light +
                "。TF 机架的背光配置取自 DSXMSDB");
            return present;
        }

        public string Open(string mode, Action<string> fault)
        {
            if (Environment.OSVersion.Platform != PlatformID.Win32NT || !Environment.Is64BitProcess)
                throw new PlatformNotSupportedException("需要 Windows 64 位设备进程");
            Inspect(directory);
            Guard();

            // ApplicationService.InitializePortTask 0600001a, InitDevice
            // 06000019. Let the vendor choose the configured/default serial
            // endpoint. Never scan alternative ports or create PortConfig.xml.
            Type configType = Load("OlydPort").GetType(Root + "Port.PortConfig", true);
            Assembly control = Load("OlydDeviceControl");
            Type paramType = control.GetType(Root + "DeviceControl.DeviceControllerParam", true);
            Type controllerType = control.GetType(Root + "DeviceControl.DeviceController", true);
            trace("读取原厂串行端口配置");
            Guard();
            object config = Call(configType, "ReadPortConfigFile");
            if (config == null || config.GetType() != configType || Convert.ToInt32(Get(config, "PortType")) != 1)
                throw new InvalidDataException("设备端口与已验证的串行配置不符");
            string port = (string)Get(config, "PortName");
            if (String.IsNullOrWhiteSpace(port)) throw new InvalidDataException("原厂端口名称为空");
            trace(String.Format("原厂端口 {0}，波特率 {1}，数据位 {2}，校验 {3}，停止位 {4}",
                port,Get(config,"BaudRate"),Get(config,"DataBits"),Get(config,"Parity"),Get(config,"StopBits")));
            object parameters = Activator.CreateInstance(paramType, new object[] { config, config });
            Guard();
            trace("创建设备控制器 CreateDeviceController");
            Guard();
            Call(controllerType, "CreateDeviceController", parameters);
            controller = Get(controllerType, "Instance");
            Listen(controller, "SystemExceptionCatched", fault);
            Listen(controller, "DeviceExceptionCatched", fault);
            Listen(controller, "AbnormalErrorOccurred", fault);

            trace("初始化控制器 InitInstance");
            Guard();
            initAttempted = true;
            Call(controller, "InitInstance");
            trace("初始化端口 PortInitInstance");
            Guard();
            portAttempted = true;
            Call(controller, "PortInitInstance");
            Guard();

            trace("查询控制器错误码 GetErrorCode");
            Guard();
            CheckOpeningStatus(ReadControllerStatus, trace);
            trace("查询已连接组件 DetectUnits");
            Guard();
            object units = Call(controller, "DetectUnits");
            string id = (string)Get(units, "SYSID"), frame = (string)Get(units, "Frame");
            string head = (string)Get(units, "Head"), xy = (string)Get(units, "XY");
            string identity = String.Join(" / ", port, id, frame, xy, head);
            if (id != "D2" || frame != "DSX10-TF" || xy != "DSX10-MTS" || head != "DSX10-SZH")
                throw new InvalidOperationException("连接设备与实机样本不符：" + identity);

            stage = Get(controller, "Stage");
            object microscope = Get(controller, "Microscope");
            focus = Get(microscope, "ZDrive");
            tilt = Get(microscope, "Tilt");
            consoleDetected = InspectAccessories((string)Call(units, "get_CNSL"),
                (string)Call(units, "get_BLED"), trace);
            coaxial = Get(Get(microscope, "LED"), "HomocentricLight");
            Listen(stage, "StageAbnormalEventHandler", fault);
            Guard();

            // Cold and takeover both require a fresh identity. DetectUnits
            // never proves INIT, homing or the applied near/far limits.
            connectedMode = mode;
            return (mode == "cold" ? "冷启动 " : "接管启动 ") + identity;
        }

        public decimal[] ReadPosition()
        {
            // GetCoodinates is spelled exactly this way in OlydStage.dll.
            Type byRef = typeof(double).MakeByRefType();
            object[] xy = { 0.0, 0.0 };
            Guard();
            Invoke(stage, "GetCoodinates", new[] { byRef, byRef }, xy);
            Guard();
            uint zn = (uint)Call(focus, "GetZPosition", 1500);
            Guard();
            decimal x = (decimal)(double)xy[0], y = (decimal)(double)xy[1];
            if (x != Decimal.Truncate(x) || y != Decimal.Truncate(y) || zn > Int32.MaxValue)
                throw new InvalidDataException("设备坐标报告不在可核验的纳米范围内");
            decimal[] result = { x / 1000m, y / 1000m, zn / 1000m };
            MotionDevice.XYFromReport(result[0]);
            MotionDevice.XYFromReport(result[1]);
            MotionDevice.ZCommand(result[2]);
            return result;
        }

        public void SetCoaxial(uint value)
        {
            if (value > 42352) throw new ArgumentOutOfRangeException("value");
            WaitChecked(coaxial, Call(coaxial, "AsyncSetBrightness", value), "EIL");
        }

        public Action BeginXY(uint slot, int xNm, int yNm)
        {
            if (travel == null || slot != travel.XYSlot)
                throw new InvalidOperationException("当前连接尚未核验 XY 运动档位");
            // AsyncMoveAbsolutely expects soft coordinates. The raw targets are
            // usable here only when the vendor's exact transform is identity.
            Type byRef = typeof(int).MakeByRefType();
            object[] args = { (double)xNm, (double)yNm, 0, 0, 0 };
            Invoke(stage, "ConvertAbsoluteCoordinatesFromSoftToHard",
                new[] { typeof(double), typeof(double), byRef, byRef, typeof(int) }, args);
            if ((int)args[2] != xNm || (int)args[3] != yNm)
                throw new InvalidOperationException("台面坐标存在额外变换，拒绝移动");
            Guard();
            object handle = Call(stage, "AsyncMoveAbsolutely", slot, (double)xNm, (double)yNm, 0);
            return delegate { WaitForMove(stage, handle, false); Guard(); };
        }

        public Action BeginZ(uint slot, uint zNm)
        {
            if (travel == null || slot != travel.ZSlot)
                throw new InvalidOperationException("当前连接尚未核验 Z 运动档位");
            Guard();
            object handle = Call(focus, "AsyncMoveAbsolutely", slot, zNm, 30000);
            return delegate { WaitForMove(focus, handle, true); Guard(); };
        }

        public void RequestStop(bool z)
        {
            if (z) Call(focus, "StopZ");
            else Call(stage, "DecelerationStop");
        }

        public void ClosePort()
        {
            travel = null;
            connectedMode = null;
            if (portAttempted) Call(controller, "PortExitInstance");
        }

        public void CloseController()
        {
            if (initAttempted) Call(controller, "ExitInstance");
        }
    }
}
