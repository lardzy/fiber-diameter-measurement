// Single-owner, single-shot CM74 session. No driver Live mode and no second
// capture while the current callback or receiver loop is still outstanding.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Threading;

namespace DsxDirect
{
    internal sealed class CameraDevice
    {
        internal const int Width = 1920, Height = 1200;
        internal const int FrameBytes = Width * Height * 3;
        // Original ImageManager snap allocation. Only the full-frame, unshifted
        // 8-bit path is admitted, never a resolution inferred from a saved DSX.
        private const int Capacity = 5760 * 3600 * 3;
        private const int Guard = 64;
        private readonly object commands = new object();
        private readonly object events = new object();
        private readonly ManualResetEvent signal = new ManualResetEvent(false);
        private readonly ICameraPort driver;
        private readonly CameraCallback callback;
        private readonly string generation = Guid.NewGuid().ToString("N");
        private readonly HashSet<string> seen = new HashSet<string>(StringComparer.Ordinal);
        // User data is opaque. Keep a separate strong GC root for the callback.
        private readonly long tokenBase = ((long)(BitConverter.ToUInt16(Guid.NewGuid().ToByteArray(), 0) & 0x7fff)) << 32;
        private readonly int initTimeout, captureTimeout;
        private string colorOrder = "BGR24";
        private int expected = -1, eventError, number;
        private IntPtr camera, context;
        private GCHandle self, pixels;
        private byte[] buffer;
        private volatile bool initialized, closed, stopped, used;
        private volatile string fault;
        private volatile string state = "Offline";
        private bool pending, callbackUnsafe;
        private double exposure;
        private long requestTicks, callbackTicks, fenceTicks;
        private volatile bool evidenceReady;
        private CameraSettings verifiedSettings;
        private volatile Dictionary<string, object> lastReceipt;

        internal static string Inspect(string ctrlDir) { return CameraNative.Inspect(ctrlDir); }
        internal CameraDevice(string ctrlDir) : this(new CameraNative(ctrlDir), 45000, 15000) { }

        // Test seam, not a runtime driver selector.
        internal CameraDevice(ICameraPort port, int initMs, int frameMs)
        {
            driver = port;
            callback = OnCamera;
            initTimeout = initMs;
            captureTimeout = frameMs;
        }

        internal bool CanCapture { get { return initialized && !stopped && !closed && fault == null; } }
        // A successful test shot admits the next strict shot. Every strict
        // shot must independently pass the same checks after dispatch.
        internal bool CanVerifyFreshness { get { return CanCapture && evidenceReady; } }
        internal Dictionary<string, object> LastReceipt
        {
            get
            {
                var receipt = lastReceipt;
                return receipt == null ? null : new Dictionary<string, object>(receipt);
            }
        }
        internal bool CanExpose { get { return CanCapture; } }
        internal double ExposureMs { get { return Interlocked.CompareExchange(ref exposure, 0, 0); } }
        internal string Status
        {
            get
            {
                double ms = ExposureMs;
                string detail = state;
                if (ms > 0) detail += " / exposure readback " + ms.ToString("0.######", CultureInfo.InvariantCulture) + " ms";
                return fault == null ? detail : detail + " / " + fault;
            }
        }
        internal string ColorOrder
        {
            get { return colorOrder; }
            set
            {
                lock (commands)
                {
                    if (used) throw new InvalidOperationException("Color order is fixed for this session.");
                    if (value != "BGR24" && value != "RGB24") throw new ArgumentException("BGR24 or RGB24 required.");
                    colorOrder = value;
                }
            }
        }

        internal static uint ExposureUs(double milliseconds)
        {
            if (Double.IsNaN(milliseconds) || milliseconds < 0.039 || milliseconds > 60000.0)
                throw new ArgumentOutOfRangeException("milliseconds", "Manual shutter range: 0.039..60000 ms.");
            return checked((uint)Math.Round(milliseconds * 1000.0, MidpointRounding.AwayFromZero));
        }

        private void Fail(string reason)
        {
            lock (events) { if (fault == null) fault = reason; }
            initialized = false;
        }

        private void CheckFault()
        {
            if (fault != null) throw new InvalidOperationException(fault);
        }

        private void CheckRunning()
        {
            CheckFault();
            if (stopped) throw new OperationCanceledException("CM74 stopped. Close this session before reopening.");
            if (!initialized || closed) throw new InvalidOperationException("CM74 has not initialized.");
        }

        private void OnCamera(IntPtr sender, int id, IntPtr wParam, IntPtr lParam, int error, IntPtr user)
        {
            long entered = Stopwatch.GetTimestamp();
            try
            {
                lock (events)
                {
                    if (sender != camera || user != context || id != expected || entered < requestTicks ||
                        (id != 0 && id != 3) || wParam != IntPtr.Zero || lParam != IntPtr.Zero)
                    {
                        callbackUnsafe = true;
                        Fail("Out-of-sequence CM74 callback event=" + id + ", expected=" + expected + ", error=" + error);
                    }
                    else
                    {
                        expected = -1;
                        callbackTicks = entered;
                        eventError = error;
                        driver.ObserveThread(id);
                    }
                    signal.Set();
                }
            }
            catch (Exception ex)
            {
                // Never allow a managed exception through a native callback.
                lock (events)
                {
                    callbackUnsafe = true;
                    Fail("CM74 callback: " + ex.Message);
                    if (!closed) signal.Set();
                }
            }
        }

        private void Request(int id, int timeout, Action dispatch)
        {
            lock (events)
            {
                CheckFault();
                if (stopped) throw new OperationCanceledException("CM74 stopped before dispatch.");
                signal.Reset();
                expected = id;
                pending = true;
                callbackTicks = fenceTicks = 0;
                requestTicks = Stopwatch.GetTimestamp();
            }
            dispatch();
            if (!signal.WaitOne(timeout))
                throw new TimeoutException("CM74 event " + id + " timeout; release and image ownership unconfirmed.");
            lock (events) { CheckFault(); }
            driver.Complete(id);
            lock (events)
            {
                CheckFault();
                fenceTicks = Stopwatch.GetTimestamp();
                pending = false;
                if (eventError != 0)
                    throw new InvalidOperationException("CM74 event=" + id + ", error=" + eventError);
            }
        }

        internal void Initialize() { Initialize(null); }

        internal void Initialize(Action<string> trace)
        {
            lock (commands)
            {
                if (used || closed || stopped) throw new InvalidOperationException("CM74 session cannot be reused.");
                used = true;
                state = "CM74 create";
                try
                {
                    buffer = new byte[Capacity + Guard * 2];
                    pixels = GCHandle.Alloc(buffer, GCHandleType.Pinned);
                    if (trace != null) trace(state);
                    if (stopped) throw new OperationCanceledException("CM74 stopped before create.");
                    camera = driver.Create();
                    if (camera == IntPtr.Zero) throw new InvalidOperationException("CAM_CreateCameraEx returned null.");
                    self = GCHandle.Alloc(this);
                    context = new IntPtr(tokenBase + 1);
                    state = "CM74 register";
                    if (trace != null) trace(state);
                    driver.Register(camera, callback, context);
                    driver.VerifyCallback(camera, callback, context);
                    state = "CM74 initialize";
                    if (trace != null) trace(state);
                    Request(0, initTimeout, delegate { driver.Initialize(camera); });
                    state = "CM74 verify mode";
                    if (trace != null) trace(state);
                    driver.VerifyMode(camera);
                    CheckFault();
                    if (stopped) throw new OperationCanceledException("CM74 stopped during initialization.");
                    initialized = true;
                    state = "CM74 SIA 1920x1200 / " + ColorOrder + " assumed / manual test shot required";
                }
                catch (Exception ex)
                {
                    Fail(ex.Message);
                    if (camera == IntPtr.Zero) ReleaseStorage();
                    throw;
                }
            }
        }

        internal void Exposure(double milliseconds)
        {
            ExposureUs(milliseconds);
            lock (commands)
            {
                CheckRunning();
                evidenceReady = false;
                lastReceipt = null;
                try
                {
                    double actual = driver.SetExposure(camera, milliseconds);
                    ExposureUs(actual);
                    Interlocked.Exchange(ref exposure, actual);
                    state = "CM74 SIA / manual test shot required";
                    CheckRunning();
                }
                catch (Exception ex) { Fail(ex.Message); throw; }
            }
        }

        // The native ABI takes a bare app pointer. Check capacity BEFORE dispatch.
        // A fresh per-request marker catches unchanged buffers, contiguous incomplete
        // writes and overruns. It cannot establish which exposure produced the pixels.
        private void PrepareBuffer(byte[] marker)
        {
            int count = checked(FrameBytes + 2 * Guard);
            if (buffer.Length < count || !pixels.IsAllocated) throw new InvalidDataException("CM74 buffer unavailable.");
            Buffer.BlockCopy(marker, 0, buffer, 0, marker.Length);
            for (int offset = marker.Length; offset < count; offset *= 2)
                Buffer.BlockCopy(buffer, 0, buffer, offset, Math.Min(offset, count - offset));
        }

        private byte[] CopyPixels(byte[] marker)
        {
            for (int i = 0; i < Guard; ++i)
                if (buffer[i] != marker[i % marker.Length] ||
                    buffer[Guard + FrameBytes + i] != marker[i % marker.Length])
                    throw new InvalidDataException("CM74 frame guard overwritten.");
            for (int offset = Guard; offset < FrameBytes + Guard; offset += Guard)
            {
                if (buffer[offset] != marker[0]) continue;
                int i = 1;
                while (i < Guard && buffer[offset + i] == marker[i % marker.Length]) ++i;
                if (i == Guard) throw new InvalidDataException("Incomplete CM74 frame write at " + (offset - Guard));
            }
            byte[] owned = new byte[FrameBytes];
            Buffer.BlockCopy(buffer, Guard, owned, 0, FrameBytes);
            return owned;
        }

        // One sample at the centre of each 8x8 cell (36,000 at 1920x1200).
        // Equal channel weights keep diagnostics independent of RGB/BGR order.
        // These describe the copied pixels only, never exposure or freshness.
        private static void AddBrightness(byte[] image, Dictionary<string, object> receipt)
        {
            const int step = 8;
            int[] histogram = new int[256];
            int samples = 0, sum = 0, dark = 0, clipped = 0;
            for (int y = step / 2; y < Height; y += step)
            {
                int offset = (y * Width + step / 2) * 3;
                for (int x = step / 2; x < Width; x += step, offset += step * 3)
                {
                    int channels = image[offset] + image[offset + 1] + image[offset + 2];
                    int gray = (channels + 1) / 3;
                    ++histogram[gray];
                    ++samples;
                    sum += channels;
                    if (gray <= 5) ++dark;
                    if (gray >= 250) ++clipped;
                }
            }
            int rank = (99 * samples + 99) / 100;
            int p99 = 0;
            while (rank > histogram[p99]) rank -= histogram[p99++];
            receipt["gray_p99"] = p99;
            receipt["gray_mean"] = sum / (3.0 * samples);
            receipt["dark_fraction"] = dark / (double)samples;
            receipt["clipped_fraction"] = clipped / (double)samples;
        }

        internal byte[] Capture(out int width, out int height, out string pixelFormat, out string frameId)
        {
            return Shoot(false, out width, out height, out pixelFormat, out frameId);
        }

        internal byte[] CaptureScan(out int width, out int height, out string pixelFormat, out string frameId)
        {
            return Shoot(true, out width, out height, out pixelFormat, out frameId);
        }

        // The receiver reads user data at notification time. Rotation alone
        // cannot prove origin. Also require drained previous work, a hardware
        // exposure readback and a newly overwritten output buffer.
        private byte[] Shoot(bool scan, out int width, out int height, out string pixelFormat, out string frameId)
        {
            lock (commands)
            {
                CheckRunning();
                lastReceipt = null;
                if (scan && !CanVerifyFreshness)
                    throw new InvalidOperationException("CM74 scan requires a verified manual test shot.");
                evidenceReady = false;
                try
                {
                    CameraSettings before = driver.VerifyMode(camera);
                    if (scan && !before.Matches(verifiedSettings))
                        throw new InvalidDataException("CM74 acquisition settings changed since the verified shot.");
                    int sequence = checked(++number);
                    lock (events) { CheckRunning(); context = new IntPtr(tokenBase + sequence + 1); }
                    driver.Register(camera, callback, context);
                    driver.VerifyCallback(camera, callback, context);
                    byte[] marker = Guid.NewGuid().ToByteArray();
                    PrepareBuffer(marker);
                    IntPtr output = IntPtr.Add(pixels.AddrOfPinnedObject(), Guard);
                    Request(3, captureTimeout + before.ExposureUs / 1000, delegate { driver.Capture(camera, output); });
                    CheckRunning();
                    driver.VerifyCallback(camera, callback, context);
                    SiaInfo info = driver.CheckFrame(camera);
                    byte[] owned = CopyPixels(marker);
                    long copied = Stopwatch.GetTimestamp();
                    CameraSettings after = driver.VerifyMode(camera);
                    string digest;
                    using (var hash = new SHA256CryptoServiceProvider())
                        digest = BitConverter.ToString(hash.ComputeHash(owned)).Replace("-", "").ToLowerInvariant();
                    bool distinct = seen.Add(digest);
                    CheckRunning();
                    width = Width;
                    height = Height;
                    pixelFormat = colorOrder;
                    frameId = "host-" + generation + "-" + sequence.ToString(CultureInfo.InvariantCulture);
                    string reason = Rejection(before, after, info, copied, distinct);
                    bool valid = reason.Length == 0;
                    var receipt = new Dictionary<string, object> {
                        { "source", "CM74-SIA" }, { "frame_id", frameId }, { "camera_session", generation },
                        { "request_id", frameId }, { "request_seq", sequence }, { "scan", scan },
                        { "callback_token", context.ToInt64().ToString("x16", CultureInfo.InvariantCulture) },
                        { "callback_event", 3 }, { "callback_error", eventError }, { "callback_verified", true },
                        { "frequency", Stopwatch.Frequency }, { "request_ticks", requestTicks },
                        { "callback_ticks", callbackTicks }, { "fence_ticks", fenceTicks }, { "copy_ticks", copied },
                        { "exposure_mode", before.ExposureMode }, { "exposure_us", before.ExposureUs },
                        { "exposure_after_us", after.ExposureUs }, { "sia_exposure_us", info.Numerator },
                        { "sia_denominator", info.Denominator }, { "iso", before.Iso }, { "color", before.Color },
                        { "color_space", before.ColorSpace }, { "orientation", before.Orientation },
                        { "sia_color_space", info.ColorSpace }, { "sia_orientation", info.Orientation },
                        { "width", width }, { "height", height }, { "pixel_format", pixelFormat },
                        { "pixel_sha256", digest }, { "distinct_pixels", distinct }, { "channel_order_verified", false },
                        { "sensor_timestamp_verified", false }, { "sensor_frame_number_verified", false },
                        { "freshness_basis", "serialized-sia-exp-t2-cplx1-v1" },
                        { "freshness_verified", valid }, { "reason", reason }
                    };
                    AddBrightness(owned, receipt);
                    lock (events)
                    {
                        CheckRunning();
                        lastReceipt = receipt;
                        if (scan && !valid) throw new InvalidDataException("Rejected CM74 scan shot: " + reason);
                        if (valid) verifiedSettings = after;
                        evidenceReady = valid;
                        state = "CM74 SIA / " + pixelFormat + " assumed / " + (valid ? "single exposure verified" : reason);
                    }
                    return owned;
                }
                catch (Exception ex) { Fail(ex.Message); throw; }
            }
        }

        private string Rejection(CameraSettings before, CameraSettings after, SiaInfo info, long copied, bool distinct)
        {
            if (!distinct) return "Duplicate pixel buffer in this session";
            if (before.Orientation < 0 || before.Orientation > 3 || before.Orientation != info.Orientation ||
                before.ColorSpace != info.ColorSpace || !before.Matches(after))
                return "Camera settings do not match the SIA descriptor or post-shot readback";
            if (before.ExposureMode != 0 || ExposureMs <= 0)
                return "Set manual exposure and verify a test shot before scanning";
            if (before.ExposureUs != ExposureUs(ExposureMs) || info.Denominator != 1000000 ||
                info.Numerator != before.ExposureUs)
                return "EXP_T2 and SIA exposure do not agree";
            if (requestTicks > callbackTicks || callbackTicks > fenceTicks || fenceTicks > copied ||
                (callbackTicks - requestTicks) * 1000000m < before.ExposureUs * (decimal)Stopwatch.Frequency)
                return "Callback time inconsistent with a complete exposure";
            return "";
        }

        // The driver's synchronous StopSIA has an unbounded native wait and can
        // race a just-completed event. Stop new dispatches and drain one in-flight
        // snapshot. A timeout is not a successful stop. Movement has its own stop.
        internal void Stop()
        {
            stopped = true;
            if (!Monitor.TryEnter(commands, 3500))
                throw new TimeoutException("CM74 in-flight call has not completed. Stop unconfirmed.");
            try
            {
                if (closed) return;
                lock (events)
                {
                    if (pending || callbackUnsafe) throw new InvalidOperationException("CM74 stop unconfirmed: " + Status);
                }
                state = "CM74 capture stopped";
            }
            finally { Monitor.Exit(commands); }
        }

        private void ReleaseStorage()
        {
            if (self.IsAllocated) self.Free();
            if (pixels.IsAllocated) pixels.Free();
            buffer = null;
        }

        internal void Close()
        {
            Stop();
            lock (commands)
            {
                if (closed) return;
                if (camera != IntPtr.Zero)
                {
                    // No irreversible cleanup on timeout or callback ambiguity.
                    // The self root retains the delegate AND destination buffer.
                    lock (events)
                    {
                        if (pending || callbackUnsafe)
                            throw new InvalidOperationException("CM74 release unsafe: " + Status);
                        pending = true;
                    }
                    try { driver.Delete(camera); }
                    catch (Exception ex) { Fail(ex.Message); throw; }
                    lock (events)
                    {
                        if (callbackUnsafe) throw new InvalidOperationException("CM74 callback during release.");
                        pending = false;
                        camera = IntPtr.Zero;
                    }
                }
                initialized = false;
                closed = true;
                ReleaseStorage();
                signal.Close();
                state = "CM74 released";
            }
        }
    }
}
