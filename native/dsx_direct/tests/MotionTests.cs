// Compile with Motion*.cs only. No installed vendor files or devices required.
using System;
using System.Collections.Generic;
using System.Data;
using System.IO;
using System.Threading;
using System.Xml;

namespace DsxDirect
{
    internal static class MotionTests
    {
        private static int checks;
        private static void Assert(bool ok, string reason)
        {
            ++checks;
            if (!ok) throw new Exception(reason);
        }

        private static void Throws<T>(Action operation) where T : Exception
        {
            ++checks;
            try { operation(); }
            catch (T) { return; }
            throw new Exception("Expected " + typeof(T).Name);
        }

        private sealed class Travel : MotionTravel
        {
            internal override decimal[] Bounds { get { return new decimal[]{ -100,100,-100,100,0,500 }; } }
            internal override uint XYSlot { get { return 7; } }
            internal override uint ZSlot { get { return 3; } }
            internal override void VerifyRange(decimal x, decimal y, decimal z)
            {
                if (Math.Abs(x) > 100 || Math.Abs(y) > 100 || z < 0 || z > 500)
                    throw new ArgumentOutOfRangeException("fixture travel");
            }
            internal override void VerifySettled() {}
        }

        internal class Link : IMotionLink
        {
            public readonly List<string> events = new List<string>();
            public readonly List<uint> lights = new List<uint>();
            public readonly ManualResetEvent entered = new ManualResetEvent(false);
            public readonly ManualResetEvent stopped = new ManualResetEvent(false);
            public bool timeout, busy, mismatch, failClose, failOpen, failLight;
            public int opened, reads, moves, stops;
            public decimal[] point = { 0m, 0m, 20m };
            public Action<string> error;
            public MotionTravel VerifiedTravel { get; set; }
            public bool InitializationUncertain { get; set; }
            public void InitializeMechanics(string mode, Action<string> trace)
            {
                trace("test " + mode);
                entered.Set();
                if (busy && !stopped.WaitOne(2000)) throw new TimeoutException("Stop did not interrupt startup");
                VerifiedTravel = new Travel();
            }
            public void StopInitialization() { events.Add("abort startup"); stopped.Set(); }
            public string Open(string mode, Action<string> fault)
            {
                opened++;
                error = fault;
                if (failOpen) throw new InvalidOperationException("fixture init failure");
                return mode;
            }
            public decimal[] ReadPosition()
            {
                ++reads;
                if (timeout) throw new TimeoutException();
                return (decimal[])point.Clone();
            }
            public void SetCoaxial(uint value)
            {
                if (failLight) throw new TimeoutException();
                lights.Add(value);
            }
            public Action BeginXY(uint slot, int x, int y)
            {
                Assert(slot == 7, "XY slot");
                return Begin(x, y, 20000);
            }
            public Action BeginZ(uint slot, uint z)
            {
                Assert(slot == 3, "Z slot");
                return Begin(0, 0, z);
            }
            private Action Begin(int x, int y, uint z)
            {
                ++moves;
                return delegate {
                    entered.Set();
                    if (busy)
                    {
                        if (!stopped.WaitOne(2000)) throw new TimeoutException("Stop did not bypass receive");
                    }
                    else if (!mismatch) point = new[] { x / 1000m, y / 1000m, z / 1000m };
                };
            }
            public void RequestStop(bool z) { ++stops; events.Add(z ? "stopZ" : "stopXY"); stopped.Set(); }
            public void ClosePort()
            {
                events.Add("port");
                if (failClose) throw new TimeoutException();
            }
            public void CloseController() { events.Add("controller"); }
        }

        private sealed class Raw
        {
            public int Timeout { get; set; }
            public bool IsTimeout { get; set; }
            public string Name { get; set; }
            public List<string> ReceiveParameter { get; set; }
        }

        private sealed class Token
        {
            internal Raw Command { get; set; }
            public int Closed;
            public void Close() { ++Closed; }
        }

        private sealed class Device
        {
            public void WaitForAsyncCommandResponse(Token item) { }
        }

        private static void CheckTerminal()
        {
            var link = new Device();
            var raw = new Raw { Timeout=4500000, Name="XYG", ReceiveParameter=new List<string>{"+"} };
            var handle = new Token {Command=raw};
            MotionVendor.WaitChecked(link,handle,"XYG");
            Assert(handle.Closed == 1 && raw.Timeout == 30000, "cap and dispose");
            raw.ReceiveParameter = new List<string> {"!", "E01100033"};
            Throws<InvalidOperationException>(() => MotionVendor.WaitChecked(link,handle,"XYG"));
            raw.ReceiveParameter = new List<string> {"!"};
            Throws<InvalidOperationException>(() => MotionVendor.WaitChecked(link,handle,"XYG"));
            raw.ReceiveParameter = new List<string> {"+"};
            Throws<InvalidOperationException>(() => MotionVendor.WaitChecked(link,handle,"FG"));
            raw.IsTimeout = true;
            Throws<InvalidOperationException>(() => MotionVendor.WaitChecked(link,handle,"XYG"));
            Assert(handle.Closed == 5, "close error handles");
            raw.IsTimeout = false;
            raw.Name = "EIL";
            MotionVendor.WaitChecked(link,handle,"EIL");
            raw.ReceiveParameter = new List<string> {"!", "E01100033"};
            Throws<InvalidOperationException>(() => MotionVendor.WaitChecked(link,handle,"EIL"));
            Assert(handle.Closed == 7, "check light acknowledgement and dispose");
        }

        private static void Commission(string mode)
        {
            var link = new Link();
            var device = new MotionDevice(link);
            device.Initialize(mode);
            Assert(device.CanInitializeMotion && !device.CanMove && link.reads==0, "no premature motion");
            var pos = device.InitializeMechanics(delegate(string t){ Assert(t=="test "+mode,"preserve mode"); });
            Assert(!device.CanInitializeMotion && device.CanMove && device.Bounds.Length==6,"travel ready");
            Throws<InvalidOperationException>(() => device.InitializeMechanics(null));
            device.VerifyAt(pos);
            link.point[0]=5;
            Throws<InvalidOperationException>(() => device.VerifyAt(pos));
            Assert(!device.CanMove, "external motion disables scan");
            device.Close();
        }

        private struct SignedSpeeds
        {
#pragma warning disable 0649
            public int _I32InitialSpeed, _I32MaxSpeed, _I32AcceralationSpeed;
        }
        private struct UnsignedSpeeds
        {
            public uint _I32InitialSpeed, _I32MaxSpeed, _I32AcceralationSpeed;
#pragma warning restore 0649
        }

        private static void OpeningStatus()
        {
            const string clean = "E00000000", stopped = "E01160133";
            var log = new List<string>();
            var codes = new Queue<string>(new [] { clean, stopped, clean, clean });
            MotionVendor.CheckOpeningStatus(codes.Dequeue, log.Add);
            Assert(codes.Count == 3 && log.Count == 0, "clean connection needs one read");
            MotionVendor.CheckOpeningStatus(codes.Dequeue, log.Add);
            Assert(codes.Count == 0 && log.Count == 3 && log[0].Contains(stopped), "require two fresh clean reads");
            Throws<InvalidOperationException>(()=>MotionVendor.RequireClearStatus(stopped));
            foreach (string bad in new [] { null, "", "E01161133", "E01160134", stopped + "," + clean,
                                            clean + "," + stopped, "E01160133 ", "E0000000" })
            {
                codes = new Queue<string>(new [] { bad, clean, clean });
                Throws<InvalidOperationException>(()=>MotionVendor.CheckOpeningStatus(codes.Dequeue, log.Add));
                Assert(codes.Count == 2, "unknown or combined error must never trigger a retry");
            }
            foreach (string problem in new [] { null, stopped, "E01161133" })
            foreach (int index in new [] { 1, 2 })
            {
                codes = new Queue<string>(index == 1 ? new [] { stopped, problem, clean } :
                                                      new [] { stopped, clean, problem, clean });
                Throws<InvalidOperationException>(()=>MotionVendor.CheckOpeningStatus(codes.Dequeue, log.Add));
                Assert(codes.Count == 1, "do not poll past a failed confirmation");
            }
            int calls = 0;
            Throws<OperationCanceledException>(()=>MotionVendor.CheckOpeningStatus(delegate {
                if (++calls == 1) return stopped;
                throw new OperationCanceledException();
            },log.Add));
            Assert(calls == 2, "no more checks after cancellation");
        }

        private static void Configuration()
        {
            var xy = (SignedSpeeds)MotionVendor.Speed(typeof(SignedSpeeds),0,20000000,100000000);
            var z = (UnsignedSpeeds)MotionVendor.Speed(typeof(UnsignedSpeeds),500000,5000000,75000000);
            Assert(xy._I32MaxSpeed==20000000 && z._I32AcceralationSpeed==75000000u,"signed and unsigned speeds");
            Assert(MotionVendor.DescribeSpeed(xy)=="0 / 20000000 / 100000000", "XY speed log");
            Assert(MotionVendor.DescribeSpeed(z)=="500000 / 5000000 / 75000000", "Z speed log");
            var table = new DataTable();
            for (int i=0; i<13; ++i) table.Columns.Add("C"+i,typeof(int));
            object[] tf = {0,1,2,1,0,101000000,-50000000,50000000,-50000000,50000000,500000,5000000,75000000};
            using (var r = table.CreateDataReader())
                Throws<InvalidDataException>(()=>MechanicalConfiguration.VerifyHardware(r,true,delegate {}));
            table.Rows.Add(tf);
            using (var r = table.CreateDataReader()) MechanicalConfiguration.VerifyHardware(r,true,delegate {});
            using (var r = table.CreateDataReader())
                Throws<InvalidDataException>(()=>MechanicalConfiguration.VerifyHardware(r,false,delegate {}));
            table.Rows.Add(tf);
            using (var r = table.CreateDataReader())
                Throws<InvalidDataException>(()=>MechanicalConfiguration.VerifyHardware(r,true,delegate {}));
            table.Rows.RemoveAt(1);
            for (int i = 0; i < tf.Length; ++i)
            {
                if (i == 4) continue; // Both valid booleans covered by DatabaseTests
                table.Rows[0][i] = (int)tf[i] + 1;
                using (var r = table.CreateDataReader())
                    Throws<InvalidDataException>(()=>MechanicalConfiguration.VerifyHardware(r,true,delegate {}));
                table.Rows[0][i] = tf[i];
            }
            var xml = new XmlDocument();
            string speed = "<ArrayOfStageSpeedMaster><StageSpeedMaster><SpeedType>Follow</SpeedType>" +
                "<InitializeSpeed>0</InitializeSpeed><Speed>20000000</Speed><AccelerationSpeed>100000000</AccelerationSpeed>" +
                "</StageSpeedMaster></ArrayOfStageSpeedMaster>";
            xml.LoadXml(speed);
            MechanicalConfiguration.VerifyXYSpeed(xml);
            xml.LoadXml(speed.Replace("20000000","30000000"));
            Throws<InvalidDataException>(()=>MechanicalConfiguration.VerifyXYSpeed(xml));
            string sample = "<ObservationReappearance><SystemInformation><Document><ProductName>DSX10-BSW-CTRL</ProductName>" +
                "<FileType>UserObservation</FileType></Document></SystemInformation>" +
                "<ObservationSettingData><Z><ZLowerLimit><Check_OnOff>true</Check_OnOff><OnOff>true</OnOff>" +
                "<Check_ZLowerLimitPosition>true</Check_ZLowerLimitPosition><ZLowerLimitPosition>81234560</ZLowerLimitPosition>" +
                "</ZLowerLimit></Z></ObservationSettingData></ObservationReappearance>";
            xml.LoadXml(sample);
            Assert(MechanicalConfiguration.ReadLimit(xml)==81234560u,"respect actual Z override");
            xml.LoadXml(sample.Replace("<OnOff>true","<OnOff>false"));
            Assert(MechanicalConfiguration.ReadLimit(xml)==101000000u,"explicit near switch off");
            xml.LoadXml(sample.Replace("81234560","81234563"));
            Throws<InvalidDataException>(()=>MechanicalConfiguration.ReadLimit(xml));
            xml.LoadXml(sample.Replace("<Check_OnOff>true</Check_OnOff>",""));
            Throws<InvalidDataException>(()=>MechanicalConfiguration.ReadLimit(xml));
        }

        private static void InterruptStartup()
        {
            var link = new Link {busy=true};
            var device = new MotionDevice(link);
            device.Initialize("cold");
            Exception failure = null;
            var worker = new Thread(() => {
                try { device.InitializeMechanics(delegate(string t){}); }
                catch(Exception e) { failure = e; }
            });
            worker.Start();
            Assert(link.entered.WaitOne(2000),"startup never entered");
            device.Stop();
            Assert(worker.Join(2500) && failure is OperationCanceledException,"interrupted startup");
            Assert(!device.CanMove && link.events[0] == "abort startup", "startup stop not observed");
            device.Close();
        }

        private static void ObserveOnly()
        {
            var link = new Link();
            var device = new MotionDevice(link);
            Assert(link.opened == 0 && !device.CanMove && !device.CanLight, "must start offline");
            Throws<ArgumentException>(() => device.Initialize("bad"));
            Throws<InvalidOperationException>(() => device.Position());
            device.Initialize("takeover");
            Throws<InvalidOperationException>(() => device.Initialize("cold"));
            Assert(!device.CanMove && !device.CanVerifyStop && device.CanLight, "unreferenced");
            Assert(device.Position()[2] == 20m, "position read");
            Throws<InvalidOperationException>(() => device.Move(0m, 0m, 30m));
            Assert(link.moves == 0, "unverified move");
            Throws<ArgumentOutOfRangeException>(() => device.Light(-1));
            Throws<ArgumentOutOfRangeException>(() => device.Light(101));
            device.Light(50);
            device.Light(100);
            device.Stop();
            Throws<OperationCanceledException>(() => device.Position());
            device.ClosePort();
            device.Close();
            device.Close();
            Assert(link.lights.Count == 3 && link.lights[0] == 21176 && link.lights[1] == 42352 &&
                link.lights[2] == 0, "light sequence");
            Assert(link.stops == 0, "no spontaneous mechanical commands");
            Assert(String.Join("/", link.events) == "port/controller", "release order");
        }

        private static void UnknownState()
        {
            var link = new Link { timeout = true };
            var device = new MotionDevice(link);
            device.Initialize("cold");
            Throws<TimeoutException>(() => device.Position());
            Throws<InvalidOperationException>(() => device.Position());
            Assert(link.reads == 1 && !device.CanLight, "no retry after lost response");
            device.Close();
            Assert(link.lights.Count == 0, "untouched lamp");

            link = new Link { failOpen = true };
            device = new MotionDevice(link);
            Throws<InvalidOperationException>(() => device.Initialize("cold"));
            Throws<InvalidOperationException>(() => device.Initialize("cold"));
            device.Close();
            Assert(link.opened == 1 && link.events.Count == 2, "unwind once after init failure");

            link = new Link { failClose = true };
            device = new MotionDevice(link);
            device.Initialize("cold");
            Throws<InvalidOperationException>(() => device.Close());
            Throws<InvalidOperationException>(() => device.Close());
            Assert(link.events.Count == 2, "partial close not retried");

            link = new Link { failLight = true };
            device = new MotionDevice(link);
            device.Initialize("cold");
            Throws<TimeoutException>(() => device.Light(50));
            Assert(!device.CanLight, "unknown lamp error");
            Throws<InvalidOperationException>(() => device.Close());

            link = new Link();
            device = new MotionDevice(link);
            device.Initialize("cold");
            link.error("test callback");
            Throws<InvalidOperationException>(() => device.CheckConnection());
            Throws<InvalidOperationException>(() => device.Light(50));
            device.Close();
        }

        private static void MoveAndRead()
        {
            Assert(MotionDevice.XYCommand(0.3125m) == 313 && MotionDevice.XYCommand(-0.3125m) == -313,
                "half-away rounding");
            Assert(MotionDevice.XYFromReport(0.313m) == 0.3125m, "infer pulse from reported nm");
            Throws<ArgumentOutOfRangeException>(() => MotionDevice.XYCommand(0.313m));
            Throws<InvalidOperationException>(() => MotionDevice.XYFromReport(0.312m));
            Throws<ArgumentOutOfRangeException>(() => MotionDevice.XYCommand(0.312m));
            Throws<ArgumentOutOfRangeException>(() => MotionDevice.ZCommand(-1m));
            Throws<ArgumentOutOfRangeException>(() => MotionDevice.ZCommand(21.725m));
            Assert(MotionDevice.ZCommand(21.72m) == 21720, "Z exact nm");

            var link = new Link { VerifiedTravel = new Travel() };
            var device = new MotionDevice(link);
            device.Initialize("cold");
            Throws<ArgumentOutOfRangeException>(() => device.Move(0m, 0m, 600m));
            Throws<InvalidOperationException>(() => device.Move(5m, 0m, 21.72m));
            Throws<InvalidOperationException>(() => device.Move(0, 0, 21.72m, new [] { 0m, 0m, 21m }));
            Throws<InvalidOperationException>(() => device.Move(5, 0, 20, new [] { 1m, 0m, 20m }));
            Assert(link.moves == 0, "no unverified compound motion");
            device.Move(0.3125m, -0.3125m, 20m);
            Assert(device.Position()[0] == 0.313m && device.Position()[1] == -0.313m, "XY readback");
            device.Move(0, 0, 20);
            device.Move(0, 0, 21.72m);
            Assert(device.Position()[2] == 21.72m, "Z readback");
            link.mismatch = true;
            Throws<InvalidOperationException>(() => device.Move(0m, 0m, 20m));
            Assert(!device.CanMove, "target mismatch latches failure");
            device.Close();
        }

        private static void Interrupt(bool focus)
        {
            var link = new Link { busy = true, VerifiedTravel = new Travel() };
            var device = new MotionDevice(link);
            device.Initialize("cold");
            Exception failure = null;
            var worker = new Thread(() => {
                try { device.Move(focus ? 0 : 5, 0, focus ? 21.72m : 20m); }
                catch (Exception e) { failure = e; }
            });
            worker.Start();
            Assert(link.entered.WaitOne(2000), "move not entered");
            device.Stop();
            device.Stop();
            Assert(worker.Join(2500) && failure is OperationCanceledException, "independent interrupt");
            Assert(link.events.Count == 1 && link.events[0] == (focus ? "stopZ" : "stopXY"), "stop axis");
            Assert(!device.CanMove && !device.CanVerifyStop, "cancelled sequence cannot be reused");
            device.Close();
        }

        private sealed class OpticalFixture : Link, IOpticalLink
        {
            private readonly OpticalTables tables = new OpticalTables();
            public OpticalTables Tables { get { return tables; } }
            public string seat = "1";
            public string[] seatSignal;
            public int raw = 1, zoom = 960, analyzer, zoomReads;
            public bool rejectZoom, ignoreAngle, failAperture, failSeat, insert;
            public int ReadRevolver(out string id)
            {
                id=seat;
                if (failSeat) throw new TimeoutException();
                if (insert) seat="1";
                return raw;
            }
            public string[] ReadSeatSignal()
            {
                if (seatSignal!=null) return seatSignal;
                string id;
                int position=ReadRevolver(out id);
                return new[]{id,position.ToString(System.Globalization.CultureInfo.InvariantCulture)};
            }
            public int ReadZoomPulse()
            {
                ++zoomReads;
                if (rejectZoom) throw new TimeoutException();
                return zoom;
            }
            public int ReadAnalyzerPulse() { return analyzer; }
            public void SetZoomPulse(int pulse) { events.Add("ZM "+pulse); zoom=pulse; }
            public void SetAnalyzer(int angle)
            {
                events.Add("AN "+angle);
                if (!ignoreAngle)
                    analyzer=angle<0 ? 0 : 5600+Math.Sign(angle-90)*(int)Math.Ceiling(Math.Abs(angle-90)/0.05126);
            }
            public void RetractIlluminationAS()
            {
                events.Add("AS");
                if (failAperture) throw new TimeoutException();
            }
        }

        private static void CheckOptics()
        {
            var simulated=new OpticalFixture { VerifiedTravel = new Travel() };
            var t=simulated.Tables;
            List<string> rows=DatabaseTests.OpticalRows();
            t.Load(rows.ToArray(),delegate {});
            int[] types={0,3,2,1,3,2};
            int[] slots={0,1,1,1,2,2};
            for (int i=0;i<types.Length;++i)
            {
                var state=MotionDevice.ResolveOptics(t,"1",i);
                Assert((int)state["seat_type"]==types[i] && (int)state["slot"]==slots[i],"revolver conversion");
            }
            foreach (string invalid in new[] {null,"X","0","9","1.0","1 ","-1"})
                Assert((int)MotionDevice.ResolveOptics(t,invalid,1)["slot"]==0,"no stale position");
            Assert(t.Pulse(10)==960 && t.Pulse(100)==42851 && t.Index(1000)==0,"verified SZH pulse curve");
            Throws<InvalidOperationException>(()=>t.Pulse(101));
            Throws<InvalidDataException>(()=>MotionDevice.DecodeAnalyzer(1));
            var d=new MotionDevice(simulated);
            d.Initialize("cold");
            var first=d.Optics();
            Assert((string)first["lens"]=="MPLFLN10XBDP" && (bool)first["registered"] &&
                (bool)first["supports_po"] && (decimal)first["zoom"]==1m && (string)first["mode"]=="BF",
                "active database registration");
            Assert(simulated.events.Count==0,"read is nonmutating");
            Throws<InvalidOperationException>(()=>d.VerifySeatAbsent());
            simulated.raw=0;
            Throws<InvalidOperationException>(()=>d.VerifySeatAbsent());
            simulated.seat="X";
            simulated.failSeat=true;
            var unavailable=d.Optics();
            Assert(!(bool)unavailable["seat_read_ok"] && !(bool)unavailable["seat_absent_signal"] &&
                unavailable["seat_raw"]==null,"communication failure is not an absent holder");
            Throws<TimeoutException>(()=>d.VerifySeatAbsent());
            simulated.failSeat=false;
            Assert((bool)d.Optics()["seat_absent_signal"],"no seat token and zero together");
            foreach (var invalid in new[]{new[]{"X"},new[]{"X","?"},new[]{"X","X"},new[]{"X","1"},
                new[]{"X",""},new[]{"X","0","0"},new[]{"1","0"},new[]{"x","0"}})
            {
                simulated.seatSignal=invalid;
                Throws<InvalidOperationException>(()=>d.VerifySeatAbsent());
            }
            simulated.seatSignal=null;
            d.VerifySeatAbsent();
            simulated.insert=true;
            Throws<InvalidOperationException>(()=>d.VerifySeatAbsent());
            simulated.insert=false;
            simulated.raw=1;
            simulated.seat="2";
            simulated.insert=true;
            Throws<InvalidOperationException>(()=>d.Optical("zoom",20,3,2,1,"MPLFLN1.25X"));
            simulated.insert=false;
            Throws<InvalidOperationException>(()=>d.Optical("mode",1,3,1,2,"LMPLFLN50XBD"));
            Throws<InvalidOperationException>(()=>d.Optical("mode",1,3,1,1,"MPLFLN1.25X"));
            Throws<InvalidOperationException>(()=>d.Optical("mode",1,3,1,1,"Unknown"));
            Throws<ArgumentOutOfRangeException>(()=>d.Optical("angle",-1,3,1,1,"MPLFLN10XBDP"));
            Throws<InvalidOperationException>(()=>d.Optical("angle",90,3,1,1,"MPLFLN10XBDP"));
            Assert(simulated.events.Count==0,"invalid commands not sent");
            var mag=d.Optical("zoom",20,3,1,1,"MPLFLN10XBDP");
            Assert((int)mag["zoom_pulse"]==11918 && (decimal)mag["zoom"]==2m,"zoom in tenths");
            var po=d.Optical("mode",1,3,1,1,"MPLFLN10XBDP");
            Assert((string)po["mode"]=="PO" && (int)po["angle"]==0,"entered polarize");
            for (int angle=0; angle<=180; ++angle)
                Assert((int)d.Optical("angle",angle,3,1,1,"MPLFLN10XBDP")["angle"]==angle,"analyzer inverse");
            simulated.raw=4;
            Assert((string)d.Optics()["lens"]=="LMPLFLN50XBD" && (string)d.Optics()["mode"]=="PO","compatible switch");
            simulated.seat="2";
            Assert(!(bool)d.Optics()["registered"],"unregistered manual lens");
            Assert((string)d.Optical("mode",1,3,2,2,"MPLFLN10XBDP")["mode"]=="PO","verified local override");
            simulated.raw=1;
            Throws<InvalidOperationException>(()=>d.Optical("mode",1,3,2,1,"MPLFLN10XBDP"));
            Assert((string)d.Optical("mode",0,3,2,1,"MPLFLN1.25X")["mode"]=="BF" && simulated.analyzer==5600,
                "crossed BF for special lens");
            simulated.seat="1";
            Assert((int)d.Optical("mode",0,3,1,1,"MPLFLN10XBDP")["angle"]==-1 && simulated.analyzer==0,
                "ordinary BF retracts analyzer");
            simulated.events.Clear();
            var parked=d.ParkOptics(delegate {});
            Assert(String.Join("/",simulated.events)=="AS/AN -1/ZM 960" && (string)parked["imaging_as"]=="skipped_szh",
                "SZH parking sequence");
            simulated.events.Clear();
            d.ClosePort();
            d.Close();
            Assert(String.Join("/",simulated.events)=="port/controller","release does not park again");
            simulated=new OpticalFixture { VerifiedTravel=new Travel(),rejectZoom=true };
            d=new MotionDevice(simulated);
            d.Initialize("cold");
            Assert((string)d.Optics()["zoom_source"]=="unknown" && (int)d.Optics()["zoom_index"]==0 &&
                simulated.zoomReads==1 && d.CanMove,"optional readback does not stall preview");
            simulated.failAperture=true;
            Throws<TimeoutException>(()=>d.ParkOptics(delegate {}));
            Assert(!d.CanMove && String.Join("/",simulated.events)=="AS","no additional movement after fault");
            simulated=new OpticalFixture { VerifiedTravel=new Travel(),ignoreAngle=true };
            simulated.Tables.Load(rows.ToArray(),delegate {});
            d=new MotionDevice(simulated);
            d.Initialize("cold");
            Throws<InvalidOperationException>(()=>d.Optical("mode",1,3,1,1,"MPLFLN10XBDP"));
            Assert(!d.CanMove,"unmatched optical reply latches fault");
        }

        public static int Main()
        {
            Assert(new MotionVendor("offline").VerifiedTravel == null, "real profile not released");
            ObserveOnly();
            Commission("cold");
            Commission("takeover");
            InterruptStartup();
            CheckTerminal();
            OpeningStatus();
            Configuration();
            ObservationTests.Run();
            ParkingTests.Run();
            DatabaseTests.Run();
            CheckOptics();
            UnknownState();
            MoveAndRead();
            Interrupt(false);
            Interrupt(true);
            Console.WriteLine("Motion fixture PASS: " + checks + " checks. No real device.");
            return 0;
        }
    }
}
