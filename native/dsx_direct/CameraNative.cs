// ABI for the CTRL CM74 driver only. See docs/dsx_direct_camera.md.
// All functions use Winapi and 32-bit integer flags (not CLR bool).
using System;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace DsxDirect
{
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    internal delegate void CameraCallback(IntPtr camera, int eventId, IntPtr wParam,
                                          IntPtr lParam, int errorId, IntPtr user);

    // Fields with a native getter, as reported by this version of CamDriver.
    // Color and ColorSpace are numeric mode codes. Neither identifies byte order.
    internal struct CameraSettings
    {
        internal int ExposureMode, ExposureUs, Iso, Color, ColorSpace, Orientation;

        internal bool Matches(CameraSettings other)
        {
            return ExposureMode == other.ExposureMode && ExposureUs == other.ExposureUs &&
                   Iso == other.Iso && Color == other.Color && ColorSpace == other.ColorSpace &&
                   Orientation == other.Orientation;
        }
    }

    internal struct SiaInfo
    {
        internal int Orientation, ColorSpace, Numerator, Denominator;
    }

    internal interface ICameraPort
    {
        IntPtr Create();
        void Register(IntPtr camera, CameraCallback callback, IntPtr user);
        void VerifyCallback(IntPtr camera, CameraCallback callback, IntPtr user);
        void Initialize(IntPtr camera);
        CameraSettings VerifyMode(IntPtr camera);
        void Capture(IntPtr camera, IntPtr pixels);
        SiaInfo CheckFrame(IntPtr camera);
        double SetExposure(IntPtr camera, double milliseconds);
        void Delete(IntPtr camera);
        // Observe the callback thread, then wait from the command thread only.
        void ObserveThread(int eventId);
        void Complete(int eventId);
    }

    internal sealed class CameraNative : ICameraPort
    {
        private const string Driver = "CamDriver64.dll";
        private readonly string directory;
        private IntPtr module;
        private IntPtr initThread;
        private IntPtr receiverWindow;
        private uint receiverThreadId;

        public CameraNative(string ctrlDir) { directory = ctrlDir; }

        private static void VerifyFile(string directory, string name, string expected)
        {
            string path = Path.Combine(directory, name);
            using (var file = File.OpenRead(path))
            using (var hash = SHA256.Create())
            {
                string actual = BitConverter.ToString(hash.ComputeHash(file)).Replace("-", "");
                if (!String.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Unsupported DSX CTRL component " + name + " SHA256=" + actual);
            }
        }

        // Disk only. In particular, never enumerate cameras in the offline check.
        internal static string Inspect(string directory)
        {
            if (String.IsNullOrWhiteSpace(directory) || !Path.IsPathRooted(directory))
                throw new ArgumentException("An absolute DSX-BSW-CTRL directory is required.");
            VerifyFile(directory, Driver, "2a5469f216345909be66d8bfe59a9a3ab03f05ba962d075440980336729566d1");
            VerifyFile(directory, "CamBoard64.dll", "2414397002f029be53ecd8c5dba88c7c04446b51df450cb15d7490d88f1763d0");
            VerifyFile(directory, "OlydCamera.dll", "19a1e1b01cafda823c8daafe11f3b461705157213798f116fd90dc25119a0955");
            return "CM74 CTRL CamDriver64 9.3.1.58, CamBoard64 and OlydCamera SHA256 matched (disk only)";
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr LoadLibraryEx(string path, IntPtr file, uint flags);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern uint GetModuleFileName(IntPtr module, StringBuilder buffer, int size);
        [DllImport("kernel32.dll", ExactSpelling = true, SetLastError = true)]
        private static extern IntPtr GetProcAddress(IntPtr module, [MarshalAs(UnmanagedType.LPStr)] string name);

        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int Enumerate(int sync, IntPtr names, int count, int bytesPerName);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate IntPtr Open([MarshalAs(UnmanagedType.LPStr)] StringBuilder id, int sync);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int CallbackRegistration(IntPtr camera, IntPtr callback, IntPtr user);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int CallbackReadback(IntPtr camera, out IntPtr callback, out IntPtr user);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int Call(IntPtr camera, int sync);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int WithPointer(IntPtr camera, int sync, IntPtr argument);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int WithValue(IntPtr camera, int sync, int value);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int ReadValue(IntPtr camera, int sync, out int value);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int CaptureSize(IntPtr camera, int sync, out int width, out int height);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int GetOrientation(IntPtr camera, int sync, out int orientation, out int reserved);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int CaptureMode(IntPtr camera, int sync, ref IntPtr width, ref IntPtr height, ref IntPtr shift);
        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate int WithRational(IntPtr camera, int sync, ref Rational seconds);

        [StructLayout(LayoutKind.Sequential)]
        private struct Rational { internal uint Numerator, Denominator; }

        private T Export<T>(string name) where T : class
        {
            IntPtr address = GetProcAddress(module, name);
            if (address == IntPtr.Zero) throw new EntryPointNotFoundException(Driver + ": " + name);
            return (T)(object)Marshal.GetDelegateForFunctionPointer(address, typeof(T));
        }

        private static void Check(int result, string operation)
        {
            if (result != 1) throw new InvalidOperationException(operation + " returned " + result);
        }

        private void Load()
        {
            if (IntPtr.Size != 8 || Environment.OSVersion.Platform != PlatformID.Win32NT)
                throw new PlatformNotSupportedException("CM74 requires Windows x64.");
            Inspect(directory);
            string path = Path.GetFullPath(Path.Combine(directory, Driver));
            // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS.
            // Keep this driver mapped for the lifetime of the dedicated device process.
            module = LoadLibraryEx(path, IntPtr.Zero, 0x1100);
            if (module == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error(), "Load " + path);
            var actual = new StringBuilder(32768);
            if (GetModuleFileName(module, actual, actual.Capacity) == 0 ||
                !String.Equals(path, actual.ToString(), StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("Unexpected CM74 module path " + actual);
        }

        internal static string SelectCamera(byte[] names)
        {
            if (names == null || names.Length != 330) throw new InvalidDataException("CM74 enumeration layout");
            string selected = null;
            for (int offset = 0; offset < names.Length; offset += 33)
            {
                int end = Array.IndexOf<byte>(names, 0, offset, 33);
                if (end == offset) continue;
                if (end < 0) throw new InvalidDataException("Unterminated camera identifier.");
                string id = Encoding.ASCII.GetString(names, offset, end - offset);
                if (id.Length != 6 || !id.StartsWith("CM74:", StringComparison.Ordinal) ||
                    id[5] < '1' || id[5] > '5' || selected != null)
                    throw new InvalidDataException("Expected one CM74:1..CM74:5; found " + id);
                selected = id;
            }
            if (selected == null) throw new InvalidOperationException("No CM74 enumerated.");
            return selected;
        }

        public IntPtr Create()
        {
            Load();
            // Native API consumes char** (ten slots), not a flat char[330].
            byte[] names = new byte[10 * 33];
            IntPtr[] slots = new IntPtr[10];
            GCHandle storage = GCHandle.Alloc(names, GCHandleType.Pinned);
            try
            {
                for (int i = 0; i < slots.Length; ++i)
                    slots[i] = IntPtr.Add(storage.AddrOfPinnedObject(), i * 33);
                GCHandle addresses = GCHandle.Alloc(slots, GCHandleType.Pinned);
                try
                {
                    Check(Export<Enumerate>("CAM_EnumCameraEx")(1, addresses.AddrOfPinnedObject(), 10, 33),
                          "CAM_EnumCameraEx");
                }
                finally { addresses.Free(); }
            }
            finally { storage.Free(); }
            return Export<Open>("CAM_CreateCameraEx")(new StringBuilder(SelectCamera(names), 33), 1);
        }

        public void Register(IntPtr camera, CameraCallback callback, IntPtr user)
        {
            Check(Export<CallbackRegistration>("CAM_RegisterCallbackEx")(
                camera, Marshal.GetFunctionPointerForDelegate(callback), user), "CAM_RegisterCallbackEx");
        }

        public void VerifyCallback(IntPtr camera, CameraCallback callback, IntPtr user)
        {
            IntPtr actualCallback, actualUser;
            Check(Export<CallbackReadback>("CAM_GetRegisteredCallbackEx")(camera, out actualCallback, out actualUser),
                  "CAM_GetRegisteredCallbackEx");
            if (actualCallback != Marshal.GetFunctionPointerForDelegate(callback) || actualUser != user)
                throw new InvalidDataException("CM74 callback registration changed.");
        }

        public void Initialize(IntPtr camera)
        {
            Check(Export<WithPointer>("CAM_InitCameraEx")(camera, 0, new IntPtr(1)), "CAM_InitCameraEx");
        }

        private int Read(IntPtr camera, string name)
        {
            int value;
            Check(Export<ReadValue>(name)(camera, 1, out value), name);
            return value;
        }

        private int ReadHdr(IntPtr camera)
        {
            // CM74 slot 0x880 -> 0x18011ad40 -> 0x18011e3e0 writes through
            // offset 0x5c. Read only the first i32 (0 = disabled). Never follow
            // or free embedded pointers owned by the HDR processor.
            IntPtr info = Marshal.AllocHGlobal(0x60);
            try
            {
                Marshal.WriteInt32(info, -1);
                Check(Export<WithPointer>("CAM_IP_GetHdrMode")(camera, 1, info), "CAM_IP_GetHdrMode");
                return Marshal.ReadInt32(info);
            }
            finally { Marshal.FreeHGlobal(info); }
        }

        public CameraSettings VerifyMode(IntPtr camera)
        {
            // Do not change the sensor mode. Only admit the known ordinary full frame,
            // 8-bit/channel, no pixel shift, no binning, no accumulation path.
            IntPtr width = IntPtr.Zero, height = IntPtr.Zero, shift = IntPtr.Zero;
            Check(Export<CaptureMode>("CAM_SIA_GetImageSizeAndMode")(camera, 1, ref width, ref height, ref shift),
                  "CAM_SIA_GetImageSizeAndMode");
            int w, h;
            Check(Export<CaptureSize>("CAM_SIA_GetCaptureImageSizeEx")(camera, 1, out w, out h),
                  "CAM_SIA_GetCaptureImageSizeEx");
            int bytes = Read(camera, "CAM_SIA_GetBytesAChannelEx");
            int bin = Read(camera, "CAM_SIA_GetBinningModeEx");
            int accumulate = Read(camera, "CAM_SIA_GetAccumulateModeEx");
            int color = Read(camera, "CAM_IP_GetColorEx");
            int ccd = Read(camera, "CAM_SIA_GetCCDImageTypeEx");
            int hdr = ReadHdr(camera);
            if (width.ToInt64() != CameraDevice.Width || height.ToInt64() != CameraDevice.Height ||
                w != CameraDevice.Width || h != CameraDevice.Height || shift != IntPtr.Zero ||
                bytes != 1 || bin != 0 || accumulate != 0 || color != 0 || ccd != 0 || hdr != 0)
                throw new InvalidDataException(String.Format(
                    "Unsupported CM74 mode {0}x{1}, output {2}x{3}, shift={4}, bytes={5}, bin={6}, accumulate={7}, color={8}, ccd={9}, HDR={10}",
                    width, height, w, h, shift, bytes, bin, accumulate, color, ccd, hdr));
            int orientation, reserved;
            Check(Export<GetOrientation>("CAM_IP_GetOrientationEx")(camera, 1, out orientation, out reserved),
                  "CAM_IP_GetOrientationEx");
            int mode = Read(camera, "CAM_EXP_GetModeEx");
            return new CameraSettings {
                ExposureMode = mode, ExposureUs = mode == 0 ? ManualUs(camera) : 0,
                Iso = Read(camera, "CAM_EXP_GetIsoEx"),
                Color = color, ColorSpace = Read(camera, "CAM_IP_GetColorSpace"), Orientation = orientation
            };
        }

        public void Capture(IntPtr camera, IntPtr pixels)
        {
            Check(Export<WithPointer>("CAM_SIA_CaptureEx")(camera, 0, pixels), "CAM_SIA_CaptureEx");
        }

        public SiaInfo CheckFrame(IntPtr camera)
        {
            // Native 48-byte copy. Never dereference the driver's raw-header pointer at +40.
            IntPtr info = Marshal.AllocHGlobal(48);
            try
            {
                Check(Export<WithPointer>("CAM_SIA_GetImageInformation")(camera, 1, info), "CAM_SIA_GetImageInformation");
                if (Marshal.ReadInt32(info, 0) != CameraDevice.Width || Marshal.ReadInt32(info, 4) != CameraDevice.Height ||
                    Marshal.ReadInt32(info, 8) != 0 || Marshal.ReadInt32(info, 20) != 1)
                    throw new InvalidDataException("Unexpected CM74 SIA image descriptor.");
                return new SiaInfo {
                    Orientation = Marshal.ReadInt32(info, 16), ColorSpace = Marshal.ReadInt32(info, 32),
                    Numerator = Marshal.ReadInt32(info, 24), Denominator = Marshal.ReadInt32(info, 28)
                };
            }
            finally { Marshal.FreeHGlobal(info); }
        }

        public double SetExposure(IntPtr camera, double milliseconds)
        {
            // OlybCameraDomain._AutoExposureOff (0x0600002e) sets mode 0 before setting shutter.
            if (Read(camera, "CAM_EXP_GetModeEx") != 0)
                Check(Export<WithValue>("CAM_EXP_SetModeEx")(camera, 1, 0), "CAM_EXP_SetModeEx");
            if (Read(camera, "CAM_EXP_GetModeEx") != 0)
                throw new InvalidDataException("Manual exposure mode not confirmed.");
            var t = new Rational { Numerator = CameraDevice.ExposureUs(milliseconds), Denominator = 1000000 };
            Check(Export<WithRational>("CAM_EXP_SetManualShutterSpeedEx")(camera, 1, ref t),
                  "CAM_EXP_SetManualShutterSpeedEx");
            return ManualUs(camera) / 1000.0;
        }

        private int ManualUs(IntPtr camera)
        {
            // 0x180118f90 issues GetCameraParam(EXP_T2) to the communication
            // object. The auto shutter getter would instead read a Live cache.
            var actual = new Rational();
            Check(Export<WithRational>("CAM_EXP_GetManualShutterSpeedEx")(camera, 1, ref actual),
                  "CAM_EXP_GetManualShutterSpeedEx");
            if (actual.Denominator != 1000000 || actual.Numerator < 39 || actual.Numerator > 60000000)
                throw new InvalidDataException("Invalid manual shutter readback.");
            return (int)actual.Numerator;
        }

        public void Delete(IntPtr camera)
        {
            Check(Export<Call>("CAM_DeleteCameraEx")(camera, 1), "CAM_DeleteCameraEx");
        }

        [DllImport("kernel32.dll")] private static extern uint GetCurrentThreadId();
        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr OpenThread(uint access, bool inherit, uint threadId);
        [DllImport("kernel32.dll")] private static extern uint WaitForSingleObject(IntPtr handle, uint timeout);
        [DllImport("kernel32.dll")] private static extern bool CloseHandle(IntPtr handle);
        [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr CreateWindowEx(uint exStyle, string cls, string name, uint style,
            int x, int y, int w, int h, IntPtr parent, IntPtr menu, IntPtr instance, IntPtr param);
        [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr hwnd, IntPtr pid);
        [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr SendMessageTimeout(IntPtr hwnd, uint msg, IntPtr wp, IntPtr lp,
            uint flags, uint timeout, out UIntPtr result);

        public void ObserveThread(int eventId)
        {
            uint current = GetCurrentThreadId();
            if (eventId == 0)
            {
                // event0 precedes the native monitor setup and _endthreadex. Hold
                // our own SYNCHRONIZE handle while the callback is still executing.
                initThread = OpenThread(0x00100000, false, current);
                if (initThread == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error(), "CM74 init thread");
                return;
            }
            // The pinned CTRL receiver calls event3, leaves its lock and returns to
            // GetMessage. Own a message-only system window on that same thread. No
            // window procedure or private driver pointers are installed or changed.
            if (receiverWindow == IntPtr.Zero)
            {
                receiverWindow = CreateWindowEx(0, "STATIC", "", 0, 0, 0, 0, 0,
                                                new IntPtr(-3), IntPtr.Zero, IntPtr.Zero, IntPtr.Zero);
                if (receiverWindow == IntPtr.Zero)
                    throw new Win32Exception(Marshal.GetLastWin32Error(), "CM74 completion window");
                receiverThreadId = current;
            }
            if (receiverThreadId != current) throw new InvalidOperationException("CM74 callback thread changed.");
        }

        public void Complete(int eventId)
        {
            if (eventId == 0)
            {
                if (initThread == IntPtr.Zero) throw new InvalidOperationException("Missing CM74 init worker.");
                try
                {
                    if (WaitForSingleObject(initThread, 5000) != 0)
                        throw new TimeoutException("CM74 init worker has not exited.");
                }
                finally { CloseHandle(initThread); initThread = IntPtr.Zero; }
                return;
            }
            UIntPtr result;
            // WM_NULL via SMTO_BLOCK | SMTO_ABORTIFHUNG | SMTO_ERRORONEXIT.
            // A sent message is processed by GetMessage even with no DispatchMessage.
            if (receiverWindow == IntPtr.Zero || receiverThreadId == GetCurrentThreadId() ||
                GetWindowThreadProcessId(receiverWindow, IntPtr.Zero) != receiverThreadId ||
                SendMessageTimeout(receiverWindow, 0, IntPtr.Zero, IntPtr.Zero, 0x23, 2500, out result) == IntPtr.Zero)
                throw new TimeoutException("CM74 capture callback did not return to the receiver loop.");
        }
    }
}
