// Test binary only. No vendor library, real controller, fallback or driver
// selector. Exercise the production dispatch, packet framing and camera receipt.
using System;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Web.Script.Serialization;
using Map = System.Collections.Generic.Dictionary<string,object>;

namespace DsxDirect
{
    internal static class EndToEnd
    {
        private const BindingFlags Flags = BindingFlags.NonPublic | BindingFlags.Static;
        private static void Set(string name, object value)
        {
            typeof(Program).GetField(name,Flags).SetValue(null,value);
        }
        private static object Invoke(string name, params object[] args)
        {
            return typeof(Program).GetMethod(name,Flags).Invoke(null,args);
        }

        public static int Main(string[] args)
        {
            if (args.Length != 1 || args[0] != "--stdio") return 2;
            Set("output",new BinaryWriter(Console.OpenStandardOutput()));
            string line;
            var parser = new JavaScriptSerializer();
            while ((line=Console.ReadLine()) != null)
            {
                Map req=parser.Deserialize<Map>(line);
                string op=(string)req["operation"];
                object[] packet={req,null};
                Map reply;
                if (op=="preflight" || op=="initialize")
                {
                    reply=(Map)Invoke("Result",req,true,"SYNTHETIC TEST ONLY");
                    if (op=="preflight")
                    {
                        reply["station_settings"] = new Map { {"available",true}, {"near_nm",500000}, {"profile","DSX1000"} };
                        reply["station_db"] = new Map { {"available",true}, {"port",51007} };
                    }
                    if (op=="initialize")
                    {
                        var motion=new MotionDevice(new MotionTests.Link());
                        var camera=new CameraDevice(new CameraCheck.Fake(),3000,3000);
                        string mode=(string)req["mode"];
                        motion.Initialize(mode);
                        camera.Initialize();
                        Set("mode",mode);
                        Set("lease",new Mutex(true));
                        Set("owns",true);
                        Set("connected",true);
                        Set("motion",motion);
                        Set("camera",camera);
                        reply["position_pending"]=true;
                        reply["can_initialize_motion"]=true;
                        reply["can_capture"]=true;
                        reply["can_expose"]=true;
                    }
                }
                else reply=(Map)Invoke("Execute",packet);
                Invoke("Reply",reply,packet[1]);
            }
            return 0;
        }
    }
}
