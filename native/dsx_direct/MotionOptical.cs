// DSX10-TF / SZH, using the exact, hash-checked DSX-BSW 1.2.4 APIs.
// The sensor identifies a holder + position, never the objective model.
// No optical action from a vendor callback, an ordinary read, or ClosePort().
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using Map = System.Collections.Generic.Dictionary<string,object>;

namespace DsxDirect
{
    internal interface IOpticalLink
    {
        OpticalTables Tables { get; }
        int ReadRevolver(out string seat);
        string[] ReadSeatSignal();
        int ReadZoomPulse();
        int ReadAnalyzerPulse();
        void SetZoomPulse(int pulse);
        void SetAnalyzer(int angle);
        void RetractIlluminationAS();
    }

    internal sealed partial class MotionVendor : IOpticalLink
    {
        private readonly OpticalTables opticalTables = new OpticalTables();
        public OpticalTables Tables { get { return opticalTables; } }

        public int ReadRevolver(out string seat)
        {
            // OlydDeviceControl 06000027 returns OB? parameters [seat,position].
            Guard();
            Type pos=Get(controller,"Microscope").GetType().Assembly.GetType(
                Root+"Microscope.emRevolverPosition",true);
            object[] args={Enum.ToObject(pos,0),""};
            Invoke(controller,"GetRevolverPosition",
                new[]{pos.MakeByRefType(),typeof(string).MakeByRefType()},args);
            Guard();
            seat=(string)args[1];
            return Convert.ToInt32(args[0],CultureInfo.InvariantCulture);
        }

        // Only used when the user requests a holder change. GetRevolverPosition
        // coerces a non-numeric second token to zero. Verify the actual pair
        // through the same OEM QueryCommand before any compensating travel.
        public string[] ReadSeatSignal()
        {
            Guard();
            var factory=Load("OlydDeviceControl").GetType(Root+"DeviceControl.DeviceControllerCommandFactory",true);
            return ReadOpticalQuery(controller,factory,"OB?");
        }

        private string[] ReadOpticalQuery(object hw,Type factory,string name)
        {
            Guard();
            object query=Call(Get(factory,"Instance"),"CreateQueryCommand",name);
            Type owner=Load("OlydDevice").GetType(Root+"Device.AHardwareWithPort",true);
            Type command=Load("OlydPort").GetType(Root+"Port.Command.QueryCommand",true);
            var send=owner.GetMethod("SendQuery",BindingFlags.Instance|BindingFlags.NonPublic|BindingFlags.ExactBinding,
                null,new[]{command,typeof(int)},null);
            if (send==null || send.ReturnType!=typeof(string[]) || query.GetType()!=command ||
                !name.Equals(Get(query,"Name"))) throw new MissingMethodException("光学查询绑定不符");
            Guard();
            var reply=(string[])send.Invoke(hw,new object[]{query,1500});
            Guard();
            return reply;
        }

        // OlydMicroscope 06000066 registers ZM? and ANPO? as QueryCommands.
        // Do not use GetAnAngle: 06000009 passes the *request* key ANPO to
        // CreateQueryCommand and its return also aliases OUT with crossed 90°.
        // Zoomed notifications echo the request, not an independent reading.
        private int QueryOpticalPulse(bool zoom)
        {
            Guard();
            object hw=Get(Get(controller,"Microscope"),zoom ? "Zoom" : "AnPo");
            Type factory=hw.GetType().Assembly.GetType(Root+"Microscope.MicroscopeCommandFactory",true);
            string name=zoom ? "ZM?" : "ANPO?";
            var reply=ReadOpticalQuery(hw,factory,name);
            int value;
            if (reply==null || reply.Length!=1 || !Int32.TryParse(reply[0], NumberStyles.None,
                    CultureInfo.InvariantCulture,out value))
                throw new InvalidDataException(name+" 未返回单个位置读数");
            return value;
        }

        public int ReadZoomPulse() { return QueryOpticalPulse(true); }
        public int ReadAnalyzerPulse() { return QueryOpticalPulse(false); }

        public void SetZoomPulse(int pulse)
        {
            if (pulse!=960 && opticalTables.Index(pulse)==0)
                throw new InvalidOperationException("该目标不在已核实的变倍表中");
            object zoom=Get(Get(controller,"Microscope"),"Zoom");
            Guard();
            WaitChecked(zoom,Call(zoom,"AsyncSetPulse",(double)pulse,10000),"ZM");
            Guard();
        }

        public void SetAnalyzer(int angle)
        {
            if (angle< -1 || angle>180) throw new ArgumentOutOfRangeException("angle");
            object an=Get(Get(controller,"Microscope"),"AnPo");
            Guard();
            WaitChecked(an,Call(an,"SetAnAngle",angle,10000),"ANPO");
            Guard();
        }

        public void RetractIlluminationAS()
        {
            object aperture=Get(Get(controller,"Microscope"),"IlluminationAS");
            Type drive=aperture.GetType().Assembly.GetType(Root+"Microscope.emDriveType",true);
            object position=Enum.Parse(drive,"OUT");
            if (Convert.ToInt32(position)!=1) throw new InvalidDataException("照明光阑位置定义不符");
            Guard();
            WaitChecked(aperture,Call(aperture,"AsyncEASLRMove",position,10000),"EASLR");
            Guard();
        }
    }

    internal sealed partial class MotionDevice
    {
        // OlybMemoryDatabase 06000c5e and 0600106d. 1/4=UIS, 2/5=XLOB,
        // 3=single SXLOB. "X", zero or an intermediate value do not select
        // the most recently observed lens. Slot numbers use the DB convention.
        internal static Map ResolveOptics(OpticalTables tables, string id, int revolver)
        {
            int seat;
            int type=revolver==1 || revolver==4 ? 3 : revolver==2 || revolver==5 ? 2 : revolver==3 ? 1 : 0;
            int slot=revolver>=4 ? 2 : 1;
            if (!Int32.TryParse(id,NumberStyles.None,CultureInfo.InvariantCulture,out seat) ||
                !OpticalTables.ValidSeat(type,seat,slot))
                seat=type=slot=0;
            Map row=tables.Find(type,seat,slot);
            var result=new Map {
                {"seat_type",type},{"seat_id",seat},{"slot",slot},{"revolver",revolver},
                {"seat_raw",id},{"seat_read_ok",id!=null},{"seat_absent_signal",id=="X" && revolver==0},
                {"lens",row==null ? "" : (string)row["lens"]},
                {"registered",row!=null && !String.IsNullOrEmpty((string)row["lens"])},
                {"supports_po",row!=null && (bool)row["supports_po"]},
                {"mode","unknown"},{"angle",-1},{"zoom",0m},{"zoom_index",0},{"zoom_source","unknown"}
            };
            tables.Describe(result);
            return result;
        }

        // Inverse of OlydMicroscope 06000008. Round after conversion from
        // the raw pulse coordinate. The SDK rounds outward on each write.
        internal static int DecodeAnalyzer(int pulse)
        {
            if (pulse==0) return -1;
            if (pulse<3844 || pulse>7356) throw new InvalidDataException("检偏镜位置超出已知角度范围");
            return 90+(int)Math.Round((pulse-5600)*0.05126);
        }

        private static bool MatchesSeat(Map state,int seatType,int seatId,int slot)
        {
            return (int)state["seat_type"]==seatType && (int)state["seat_id"]==seatId &&
                (int)state["slot"]==slot && OpticalTables.ValidSeat(seatType,seatId,slot);
        }

        private string zoomReadError, analyzerReadError;
        private Map ReadOptics(IOpticalLink device)
        {
            string id=null;
            int position=0;
            var notes=new List<string>();
            var tables=device==null ? new OpticalTables() : device.Tables;
            if (device==null || !CanMove) notes.Add("等待机械初始化或设备不提供光学回读");
            else
            {
                try { position=device.ReadRevolver(out id); }
                catch (Exception e)
                {
                    id=null;
                    notes.Add("镜位回读未确认 "+e.GetBaseException().Message);
                }
                Check();
            }
            Map result=ResolveOptics(tables,id,position);
            if (device!=null && CanMove)
            {
                if ((int)result["slot"]==0) notes.Add("请等待镜位到位或核实镜座编号");
                else if (!(bool)result["registered"]) notes.Add("当前镜位无有效原厂登记，请核对实物");
                // A station lacking an optional query should not stall every
                // preview frame. A new connection starts fresh.
                if (zoomReadError==null)
                {
                    try
                    {
                        int pulse=device.ReadZoomPulse();
                        result["zoom_pulse"]=pulse;
                        int index=tables.Index(pulse);
                        if (index!=0)
                        {
                            result["zoom_index"]=index;
                            result["zoom"]=index/10m;
                            result["zoom_source"]="query";
                        }
                        else notes.Add("变倍位置不在已核实的变倍表内");
                    }
                    catch (Exception e) { zoomReadError="变倍回读未确认 "+e.GetBaseException().Message; }
                }
                Check();
                if (zoomReadError!=null) notes.Add(zoomReadError);
                if (analyzerReadError==null)
                {
                    try
                    {
                        int pulse=device.ReadAnalyzerPulse();
                        result["analyzer_pulse"]=pulse;
                        int angle=DecodeAnalyzer(pulse);
                        result["angle"]=angle;
                        var row=tables.Find((int)result["seat_type"],(int)result["seat_id"],(int)result["slot"]);
                        // BF can require the crossed analyzer on a low-power
                        // lens. On that lens the same angle is not proof of PO.
                        result["mode"]=angle<0 || (angle==90 && row!=null && (bool)row["cross_nicol"]) ? "BF" : "PO";
                    }
                    catch (Exception e) { analyzerReadError="检偏镜回读未确认 "+e.GetBaseException().Message; }
                }
                Check();
                if (analyzerReadError!=null) notes.Add(analyzerReadError);
            }
            result["reason"]=String.Join("，",notes);
            return result;
        }

        internal Map Optics()
        {
            lock (work)
            {
                Ready();
                return ReadOptics(link as IOpticalLink);
            }
        }

        // Require both the no-seat token and no engaged slot. Zero alone
        // includes invalid numeric responses and an intermediate slider.
        // This checks the controller signal, never the operator's clearance.
        internal void VerifySeatAbsent()
        {
            lock (work)
            {
                Ready();
                var device=link as IOpticalLink;
                if (device==null || !CanMove) throw new InvalidOperationException("镜座状态不可核验");
                for (int i=0;i<2;++i)
                {
                    if (i!=0) travel.VerifySettled();
                    Check();
                    var reply=device.ReadSeatSignal();
                    Check();
                    if (reply==null || reply.Length!=2 || reply[0]!="X" || reply[1]!="0")
                        throw new InvalidOperationException("镜座已装入、未到位或回读不符，取消焦差补偿");
                }
            }
        }

        internal Map Optical(string field,int value,int seatType,int seatId,int slot,string lens)
        {
            lock (work)
            {
                Ready();
                var device=link as IOpticalLink;
                if (device==null || !CanMove) throw new InvalidOperationException("光学机构尚未初始化");
                var model=device.Tables.FindModel(seatType,lens);
                if (model==null || !OpticalTables.ValidSeat(seatType,seatId,slot))
                    throw new InvalidOperationException("未核实镜位或镜头类型，不能切换光学机构");
                if (field!="zoom" && field!="mode" && field!="angle")
                    throw new ArgumentException("光学操作无效");
                if ((field=="mode" && value!=0 && value!=1) ||
                    (field=="angle" && (value<0 || value>180)))
                    throw new ArgumentOutOfRangeException("value");
                var registry=device.Tables.Find(seatType,seatId,slot);
                bool po=field=="angle" || (field=="mode" && value==1);
                if (po && (!(bool)model["supports_po"] || registry==null ||
                    ((int)registry["lens_id"]>=0 && !(bool)registry["supports_po"])))
                    throw new InvalidOperationException("该镜位或当前物镜未确认支持偏光");
                int target=field=="zoom" ? device.Tables.Pulse(value) :
                    field=="angle" ? value : po ? 0 : (bool)model["cross_nicol"] ? 90 : -1;
                var before=ReadOptics(device);
                if (!MatchesSeat(before,seatType,seatId,slot))
                    throw new InvalidOperationException("镜位已变化，请重新核对");
                if (field=="angle" && (string)before["mode"]!="PO")
                    throw new InvalidOperationException("请先进入偏光模式");
                if (field=="zoom" ? zoomReadError!=null : analyzerReadError!=null)
                    throw new InvalidOperationException("当前位置回读未确认，不能切换光学机构");
                travel.VerifySettled();
                Check();
                string id;
                int position=device.ReadRevolver(out id);
                Check();
                if (position!=(int)before["revolver"] || id!=(string)before["seat_raw"])
                    throw new InvalidOperationException("光学调整前镜位已变化，请重新核对");
                try
                {
                    if (field=="zoom") device.SetZoomPulse(target);
                    else device.SetAnalyzer(target);
                    Check();
                    var after=ReadOptics(device);
                    if (!MatchesSeat(after,seatType,seatId,slot))
                        throw new InvalidOperationException("光学调整中镜位改变");
                    if (field=="zoom" ? (int)after["zoom_index"]!=value :
                        analyzerReadError!=null || (int)after["angle"]!=target)
                        throw new InvalidOperationException("光学位置与目标不符，请检查机构");
                    travel.VerifySettled();
                    Check();
                    return after;
                }
                catch (Exception e) { Fault("光学调整回读未确认："+e.GetBaseException().Message); throw; }
            }
        }

        // These are controller acknowledgements, not claims of independent
        // readback. Never invoked as part of cleanup/disconnect/stop.
        internal Map ParkOptics(Action<string> step)
        {
            lock (work)
            {
                Ready();
                var device=link as IOpticalLink;
                if (device==null || !CanMove) throw new InvalidOperationException("未核实光学机构，不能复位");
                var result=new Map();
                try
                {
                    travel.VerifySettled();
                    Action<string,string,Action> run=delegate(string key,string action,Action fn) {
                        step(action+" · 开始");
                        Check();
                        fn();
                        Check();
                        result[key]="ack";
                        step(action+" · 已应答");
                    };
                    run("illumination_as","照明光阑退出",device.RetractIlluminationAS);
                    // Head ID 1 has no verified IMG_AS or DIC. The archived
                    // application actually receives E013F0130 for its EAS call.
                    result["imaging_as"]="skipped_szh";
                    result["dic"]="skipped_szh";
                    step("SZH 未核实成像光阑与 DIC，跳过这两项复位");
                    run("analyzer","检偏镜退出",delegate { device.SetAnalyzer(-1); });
                    run("zoom","变倍机构停放",delegate { device.SetZoomPulse(960); });
                    travel.VerifySettled();
                    Check();
                    return result;
                }
                catch (Exception e) { Fault("光学复位未确认："+e.GetBaseException().Message); throw; }
            }
        }
    }
}
