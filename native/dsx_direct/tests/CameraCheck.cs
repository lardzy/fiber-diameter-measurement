// csc /nologo /platform:x64 /out:CameraCheck.exe Camera*.cs tests/CameraCheck.cs
// No device access, no vendor DLL. Exercises the actual cross-thread fence on Windows.
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace DsxDirect
{
    internal static class CameraCheck
    {
        private static int passed;
        private static void Require(bool result, string name)
        {
            if (!result) throw new Exception("FAILED " + name);
            ++passed;
        }

        private static void Reject<T>(Action action, string name) where T : Exception
        {
            try { action(); }
            catch (T) { ++passed; return; }
            throw new Exception("DID NOT REJECT " + name);
        }

        internal sealed class Fake : ICameraPort
        {
            internal CameraCallback Callback;
            internal IntPtr User;
            internal readonly IntPtr Id = new IntPtr(42);
            internal readonly ManualResetEvent InFrame = new ManualResetEvent(false);
            internal int Count, Deleted, Error, InitError;
            internal bool WrongMode, NoPixels, Overrun, NoFrame, NoFence, FailDelete;
            internal bool WrongToken, WrongReadback, Duplicate, ShortExposure, OldCallback, Drift, WrongOrientation;
            internal int ManualUs, SiaOffset, Iso = 100;
            internal byte[] TestImage;
            private IntPtr lastToken;
            private int observed = -1;
            public IntPtr Create() { return Id; }
            public void Register(IntPtr camera, CameraCallback callback, IntPtr user)
            {
                lastToken = User;
                User = user;
                Callback = callback;
            }
            public void VerifyCallback(IntPtr camera, CameraCallback callback, IntPtr user)
            {
                if (callback != Callback || user != User || user == lastToken || WrongReadback)
                    throw new InvalidDataException("callback readback");
            }
            internal void Reply(int evt, int error)
            {
                Callback(Id, evt, IntPtr.Zero, IntPtr.Zero, error, User);
            }
            public void Initialize(IntPtr camera) { Reply(0, InitError); }
            public CameraSettings VerifyMode(IntPtr camera)
            {
                if (WrongMode) throw new InvalidDataException("unsupported mode");
                return new CameraSettings {
                    ExposureMode = ManualUs == 0 ? 1 : 0, ExposureUs = ManualUs,
                    Color = 0, ColorSpace = 1, Orientation = 2, Iso = Iso
                };
            }
            public void Capture(IntPtr camera, IntPtr pixels)
            {
                ++Count;
                if (!NoPixels)
                {
                    var data = TestImage ?? new byte[CameraDevice.FrameBytes];
                    if (TestImage == null) data[0] = Duplicate ? (byte)1 : (byte)Count;
                    Marshal.Copy(data, 0, pixels, data.Length);
                    if (Overrun) Marshal.WriteInt64(pixels, data.Length, 0);
                }
                InFrame.Set();
                if (ManualUs > 0 && !ShortExposure) Thread.Sleep(25 + ManualUs / 1000);
                if (WrongToken) Callback(Id, 3, IntPtr.Zero, IntPtr.Zero, 0, lastToken);
                else if (!NoFrame) Reply(3, Error);
                if (OldCallback) Reply(3, 0);
            }
            public SiaInfo CheckFrame(IntPtr camera)
            {
                Require(observed == -1, "fence before frame metadata");
                var info = new SiaInfo { Numerator = ManualUs + SiaOffset, Denominator = 1000000,
                                         ColorSpace = 1, Orientation = WrongOrientation ? 1 : 2 };
                if (Drift) ++ManualUs;
                return info;
            }
            public double SetExposure(IntPtr camera, double ms)
            {
                ManualUs = (int)CameraDevice.ExposureUs(ms);
                return ManualUs / 1000.0;
            }
            public void Delete(IntPtr camera)
            {
                ++Deleted;
                if (FailDelete) throw new InvalidOperationException("delete rejected");
            }
            public void ObserveThread(int id) { observed = id; }
            public void Complete(int id)
            {
                Require(observed == id, "matching thread event " + id);
                if (NoFence) throw new TimeoutException("receiver not drained");
                observed = -1;
            }
        }

        private static CameraDevice Start(Fake f, int timeout)
        {
            var device = new CameraDevice(f, timeout, timeout);
            device.Initialize();
            return device;
        }

        private static byte[] Shoot(CameraDevice device)
        {
            int w, h; string fmt, id;
            byte[] data = device.Capture(out w, out h, out fmt, out id);
            Require(w == 1920 && h == 1200 && data.Length == 6912000 && fmt == "BGR24"
                && id.StartsWith("host-"), "frame layout, provenance");
            return data;
        }

        private static void Scan(CameraDevice device)
        {
            int w, h; string fmt, id;
            var pixels = device.CaptureScan(out w, out h, out fmt, out id);
            var r = device.LastReceipt;
            Require(pixels.Length == CameraDevice.FrameBytes && (string)r["frame_id"] == id &&
                    (bool)r["scan"] && (bool)r["freshness_verified"] && (bool)r["callback_verified"] &&
                    (int)r["request_seq"] > 1 && (int)r["callback_event"] == 3 && (int)r["callback_error"] == 0,
                    "strict request receipt");
            Require((long)r["request_ticks"] <= (long)r["callback_ticks"] &&
                    (long)r["callback_ticks"] <= (long)r["fence_ticks"] &&
                    (long)r["fence_ticks"] <= (long)r["copy_ticks"], "monotonic receipt");
            Require((int)r["exposure_us"] == 8660 && (int)r["exposure_after_us"] == 8660 &&
                    (int)r["sia_exposure_us"] == 8660 && (int)r["orientation"] == 2 &&
                    (int)r["iso"] == 100 && (int)r["color_space"] == 1 &&
                    !(bool)r["channel_order_verified"] && !(bool)r["sensor_timestamp_verified"], "readback");
        }

        private static void CheckBrightness(CameraDevice camera, int p99, double mean, double dark, double clipped)
        {
            var r = camera.LastReceipt;
            Require((int)r["gray_p99"] == p99, "brightness percentile");
            Require(Math.Abs((double)r["gray_mean"] - mean) < 1e-8, "brightness mean");
            Require((double)r["dark_fraction"] == dark, "fraction at or below 5");
            Require((double)r["clipped_fraction"] == clipped, "fraction at or above 250");
        }

        private static void BrightnessTests()
        {
            var image = new byte[CameraDevice.FrameBytes];
            var camera = Start(new Fake { TestImage = image }, 1000);
            Shoot(camera);
            CheckBrightness(camera, 0, 0, 1, 0);
            for (int i = 0; i < image.Length; ++i) image[i] = 255;
            Shoot(camera);
            CheckBrightness(camera, 255, 255, 0, 1);

            // A bright corner covering exactly 1% must not set the 99th percentile.
            for (int y = 0; y < CameraDevice.Height; ++y)
            for (int x = 0; x < CameraDevice.Width; ++x)
            {
                int offset = (y * CameraDevice.Width + x) * 3;
                byte gray = (byte)(x < 192 && y < 120 ? 255 : 100);
                image[offset] = image[offset + 1] = image[offset + 2] = gray;
            }
            Shoot(camera);
            CheckBrightness(camera, 100, 101.55, 0, 0.01);

            var levels = new byte[] { 5, 6, 249, 250 };
            for (int i = 0; i < image.Length; ++i)
                image[i] = levels[(i / 3 % CameraDevice.Width) / (CameraDevice.Width / 4)];
            Shoot(camera);
            CheckBrightness(camera, 250, 127.5, 0.25, 0.25);
            foreach (byte red in new byte[] { 0, 255 })
            {
                for (int i = 0; i < image.Length; i += 3)
                {
                    image[i] = red;
                    image[i + 1] = 1;
                    image[i + 2] = (byte)(255 - red);
                }
                var frame = Shoot(camera);
                CheckBrightness(camera, 85, 256.0 / 3, 0, 0);
                int sample = (4 * CameraDevice.Width + 4) * 3;
                Require(frame[sample] == red && frame[sample + 1] == 1 && frame[sample + 2] == 255 - red,
                        "brightness sampling preserves raw channels");
            }
            camera.Close();
        }

        private static void ReceiptTests()
        {
            var f = new Fake();
            var d = Start(f, 1000);
            Shoot(d);
            Require(!d.CanVerifyFreshness && !(bool)d.LastReceipt["freshness_verified"], "auto only preview");
            Reject<InvalidOperationException>(delegate { Scan(d); }, "no verified test shot");
            d.Exposure(8.66);
            Require(d.LastReceipt == null && !d.CanVerifyFreshness, "invalidated by exposure");
            Shoot(d);
            var first = d.LastReceipt;
            Require(d.CanVerifyFreshness && !(bool)first["scan"], "manual test shot");
            Scan(d);
            CheckBrightness(d, 0, 0, 1, 0);
            var next = d.LastReceipt;
            Require(!first["callback_token"].Equals(next["callback_token"]) &&
                    !first["request_id"].Equals(next["request_id"]) &&
                    !first["pixel_sha256"].Equals(next["pixel_sha256"]), "new callback, request and pixels");
            next["scan"] = false;
            Require((bool)d.LastReceipt["scan"], "receipt snapshot");
            d.Exposure(8.66);
            Reject<InvalidOperationException>(delegate { Scan(d); }, "must test again");
            d.Close();

            foreach (string why in new[] { "repeat", "exposure", "drift", "orientation", "iso", "readback" })
            {
                f = new Fake();
                d = Start(f, 1000);
                d.Exposure(8.66);
                Shoot(d);
                if (why == "repeat") f.Duplicate = true;
                if (why == "exposure") f.SiaOffset = -1;
                if (why == "drift") f.Drift = true;
                if (why == "orientation") f.WrongOrientation = true;
                if (why == "iso") f.Iso = 200;
                if (why == "readback") f.WrongReadback = true;
                Reject<InvalidDataException>(delegate { Scan(d); }, why);
                Require(!d.CanVerifyFreshness && (d.LastReceipt == null ||
                        !(bool)d.LastReceipt["freshness_verified"]), "no stale receipt " + why);
                if (why == "iso" || why == "readback") Require(f.Count == 1, "rejected prior to dispatch");
                d.Close();
            }

            f = new Fake { ShortExposure = true };
            d = Start(f, 1000);
            d.Exposure(60000);
            Shoot(d);
            Require(!d.CanVerifyFreshness && ((string)d.LastReceipt["reason"]).Contains("time"), "early callback");
            d.Close();

            foreach (var bad in new[] {new Fake {WrongToken = true}, new Fake {OldCallback = true}})
            {
                d = Start(bad, 1000);
                Reject<InvalidOperationException>(delegate { Shoot(d); }, "wrong or duplicate callback");
                Require(!d.CanVerifyFreshness && !d.CanCapture && d.LastReceipt == null, "bad callback quarantined");
            }
        }

        private static void StateTests()
        {
            var names = new byte[330];
            Reject<InvalidOperationException>(delegate { CameraNative.SelectCamera(names); }, "no camera");
            Encoding.ASCII.GetBytes("CM74:3").CopyTo(names, 0);
            Require(CameraNative.SelectCamera(names) == "CM74:3", "enum name");
            Encoding.ASCII.GetBytes("CM74:1").CopyTo(names, 33);
            Reject<InvalidDataException>(delegate { CameraNative.SelectCamera(names); }, "multiple cameras");
            Require(CameraDevice.ExposureUs(8.66) == 8660, "manual shutter");
            Reject<ArgumentOutOfRangeException>(delegate { CameraDevice.ExposureUs(Double.NaN); }, "NaN shutter");
            Reject<ArgumentOutOfRangeException>(delegate { CameraDevice.ExposureUs(0.038); }, "short shutter");
            Reject<ArgumentOutOfRangeException>(delegate { CameraDevice.ExposureUs(60000.1); }, "long shutter");

            var f = new Fake();
            var device = Start(f, 1000);
            Require(device.CanCapture && device.CanExpose && !device.CanVerifyFreshness, "candidate only");
            device.Exposure(8.66);
            Require(device.ExposureMs == 8.66, "shutter readback");
            byte[] a = Shoot(device), b = Shoot(device);
            Require(a[0] == 1 && b[0] == 2, "snapshot copy ownership");
            device.Stop();
            Reject<OperationCanceledException>(delegate { Shoot(device); }, "stopped capture");
            device.Close();
            device.Close();
            Require(f.Deleted == 1 && !device.CanCapture, "idempotent release");

            f = new Fake { InitError = 5 };
            device = new CameraDevice(f, 1000, 1000);
            Reject<InvalidOperationException>(device.Initialize, "event0 error5");
            Require(!device.CanCapture && device.Status.Contains("error=5"), "failed init status");
            device.Close();

            f = new Fake();
            device = Start(f, 1000);
            f.WrongMode = true;
            Reject<InvalidDataException>(delegate { Shoot(device); }, "unsupported mode");
            Require(f.Count == 0, "mode before capture");
            device.Close();

            f = new Fake { Error = 0x65 };
            device = Start(f, 1000);
            Reject<InvalidOperationException>(delegate { Shoot(device); }, "event3 error101");
            Require(!device.CanCapture && device.Status.Contains("error=101"), "failed frame status");
            device.Close();

            foreach (var broken in new[] { new Fake { NoPixels = true }, new Fake { Overrun = true } })
            {
                device = Start(broken, 1000);
                Reject<InvalidDataException>(delegate { Shoot(device); }, "marker mismatch");
                device.Close();
            }

            f = new Fake { NoFrame = true };
            device = Start(f, 100);
            Reject<TimeoutException>(delegate { Shoot(device); }, "timeout");
            f.Reply(3, 0);
            Reject<InvalidOperationException>(device.Close, "late success cannot release");
            Require(f.Deleted == 0 && !device.CanCapture, "quarantined callback");

            f = new Fake();
            device = Start(f, 1000);
            f.NoFence = true;
            Reject<TimeoutException>(delegate { Shoot(device); }, "missing receiver fence");
            Reject<InvalidOperationException>(device.Close, "release without fence");

            f = new Fake { FailDelete = true };
            device = Start(f, 1000);
            Reject<InvalidOperationException>(device.Close, "delete failure");
            Reject<InvalidOperationException>(device.Close, "no retry on ambiguous release");
            Require(f.Deleted == 1, "no duplicate delete");
        }

        [DllImport("user32.dll", EntryPoint = "GetMessageW")]
        private static extern int GetMessage(IntPtr msg, IntPtr hwnd, uint lo, uint hi);
        [DllImport("user32.dll", EntryPoint = "PostThreadMessageW")]
        private static extern bool PostThreadMessage(uint id, uint msg, IntPtr wp, IntPtr lp);
        [DllImport("kernel32.dll")] private static extern uint GetCurrentThreadId();

        private static void WindowsFences()
        {
            var port = new CameraNative(null);
            var entered = new ManualResetEvent(false);
            int exitedBody = 0;
            var worker = new Thread(new ThreadStart(delegate
            {
                port.ObserveThread(0);
                entered.Set();
                Thread.Sleep(30);
                Interlocked.Increment(ref exitedBody);
            }));
            worker.IsBackground = true;
            worker.Start();
            Require(entered.WaitOne(3000), "init thread started");
            port.Complete(0);
            Require(exitedBody == 1, "init completion waited for thread exit");

            entered.Reset();
            uint id = 0;
            worker = new Thread(new ThreadStart(delegate
            {
                IntPtr msg = Marshal.AllocHGlobal(64);
                try
                {
                    id = GetCurrentThreadId();
                    port.ObserveThread(3);
                    entered.Set();
                    Thread.Sleep(30);
                    Interlocked.Increment(ref exitedBody);
                    while (GetMessage(msg, IntPtr.Zero, 0, 0) > 0) { }
                }
                finally { Marshal.FreeHGlobal(msg); }
            }));
            worker.IsBackground = true;
            worker.Start();
            Require(entered.WaitOne(3000), "receiver thread started");
            port.Complete(3);
            Require(exitedBody == 2, "receiver loop resumed");
            Require(PostThreadMessage(id, 0x12, IntPtr.Zero, IntPtr.Zero) && worker.Join(3000), "receiver shutdown");
        }

        public static void Main()
        {
            StateTests();
            ReceiptTests();
            BrightnessTests();
            bool windows = Environment.OSVersion.Platform == PlatformID.Win32NT;
            if (windows) WindowsFences();
            Console.WriteLine("CM74 checks={0} windows_fences={1} vendor_loaded=false", passed, windows);
        }
    }
}
