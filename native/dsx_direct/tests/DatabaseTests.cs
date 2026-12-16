// No microscope or database access. The adapter reproduces only the three
// public signatures and supplies a synthetic set of 13 typed columns.
using System;
using System.Collections.Generic;
using System.Data;
using System.Data.Odbc;
using System.IO;
using System.Reflection;
using Config = DsxDirect.MechanicalConfiguration;

namespace DsxDirect
{
    internal static class DatabaseTests
    {
        private static int checks;
        private static void Check(bool ok)
        {
            if (!ok) throw new Exception("Database fixture failed: " + checks);
            ++checks;
        }
        private static void Invalid(Action test)
        {
            try { test(); }
            catch (InvalidDataException) { ++checks; return; }
            throw new Exception("Invalid input accepted");
        }

        private sealed class Adapter
        {
            public bool open, closed, refuse, wrongStage;
            public object backlight = 0, console = 1;
            public void Initialize() { open = true; }
            public DataTable ExecuteQuery(string sql, string key)
            {
                Check(key == "USEHARDWARE" && sql.StartsWith("SELECT ") && sql.EndsWith(" FOR READ ONLY")
                    && sql.Contains("FROM DSXMS.USEHARDWARE U ") && !sql.Contains(";") && open && !closed);
                if (refuse) throw new Exception("No query");
                var table = new DataTable();
                for (int i=0; i<13; ++i) table.Columns.Add("C"+i,typeof(int));
                table.Rows.Add(0,1,wrongStage ? 1 : 2,console,backlight,101000000,-50000000,50000000,-50000000,50000000,500000,5000000,75000000);
                return table;
            }
            public void DisConnect() { closed = true; }
        }

        private static DataTable ReadOpticalTable(string sql,string key)
        {
            Check(sql.StartsWith("SELECT ") && sql.EndsWith(" FOR READ ONLY") &&
                sql.Contains("FROM DSXMS."+key) && !sql.Contains(";"));
            var table=new DataTable(key);
            switch(key)
            {
                case "LENSMASTER":
                    for(int i=0;i<7;++i) table.Columns.Add("C"+i,typeof(object));
                    table.Rows.Add(6,3,"MPLFLN10XBDP",10.0,45,0,1);
                    table.Rows.Add(11,3,"LMPLFLN50XBD",50.0,45,0,1);
                    table.Rows.Add(12,3,"MPLFLN1.25X",1.25,45,1,0);
                    break;
                case "LENSSEAT_MATCHING":
                    for(int i=0;i<4;++i) table.Columns.Add("C"+i,typeof(int));
                    table.Rows.Add(3,1,1,6);
                    table.Rows.Add(3,1,2,11);
                    table.Rows.Add(3,2,1,12);
                    table.Rows.Add(3,2,2,DBNull.Value);
                    break;
                case "ZOOMINDEXCONVERTMASTER":
                    table.Columns.Add("INDEX",typeof(int));
                    table.Columns.Add("PULSE",typeof(int));
                    int index=10;
                    foreach(int pulse in new[] {
                        0,1592,3100,4508,5788,6968,8078,9102,10083,11022,11918,12785,13639,14449,15246,16028,
                        16796,17536,18275,18986,19683,20380,21048,21703,22343,22968,23566,24177,24746,25301,
                        25856,26382,26894,27392,27875,28344,28800,29226,29653,30080,30478,30876,31260,31630,
                        31985,32341,32682,33024,33351,33664,33976,34275,34574,34872,35157,35427,35712,35982,
                        36238,36494,36750,36992,37248,37489,37717,37944,38186,38400,38627,38855,39068,39281,
                        39480,39694,39893,40092,40291,40490,40675,40874,41059,41244,41443,41614,41799,41984,
                        42154,42325,42510,42680,42851 })
                        table.Rows.Add(index++,pulse);
                    break;
                default: throw new Exception("Unexpected table");
            }
            return table;
        }

        internal static List<string> OpticalRows()
        {
            var lines=new List<string>();
            OpticalTables.Collect(ReadOpticalTable,line=>lines.Add("DSX-STEP "+line));
            return lines;
        }

        internal static void Run()
        {
            var t=new OpticalTables();
            var rows=OpticalRows();
            t.Load(rows.ToArray(),delegate {});
            Check(t.Index(960)==10 && t.Find(3,1,2)!=null);
            rows[rows.Count-1]=OpticalTables.OutputPrefix+"Z|100|42850";
            t.Load(rows.ToArray(),delegate {});
            Check(t.Index(960)==0 && t.Find(3,1,2)!=null);
            rows.Add(OpticalTables.OutputPrefix+"R|3|1|1|12");
            t.Load(rows.ToArray(),delegate {});
            Check(t.Find(3,1,2)==null && t.FindModel(3,"MPLFLN10XBDP")==null);
            string root = Path.Combine(Path.GetTempPath(), "dsx-check-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(root);
            try
            {
                string path = Path.Combine(root,Config.ControllerConfig);
                Invalid(()=>Config.ReadPort(root));
                string xml = "<configuration><appSettings><add key='DB2_PORT_NUMBER' value='50001'/></appSettings></configuration>";
                File.WriteAllText(path,xml);
                Check(Config.ReadPort(root)==50001);
                File.WriteAllText(path,xml.Replace("50001","51007"));
                Check(Config.ReadPort(root)==51007);
                File.WriteAllText(path,xml.Replace("DB2_PORT_NUMBER","OTHER"));
                Invalid(()=>Config.ReadPort(root));
                File.WriteAllText(path,"<configuration>");
                Invalid(()=>Config.ReadPort(root));
            }
            finally { Directory.Delete(root,true); }
            foreach (string v in new [] {"0", "-1", "65536", "50001;X", "", " 1", null})
                Invalid(()=>Config.ParsePort(v));
            var address = new OdbcConnectionStringBuilder(Config.OdbcAddress("IBM DB2 ODBC DRIVER",51007));
            Check((string)address["Port"]=="51007" && (string)address["Hostname"]=="localhost" &&
                (string)address["Protocol"]=="TCPIP" && !address.ContainsKey("Pwd") && !address.ContainsKey("Uid"));
            Check(!Config.Diagnostic(new Exception("untrusted-sequence SQL30081N SQLSTATE=08001")).Contains("untrusted"));
            var a = new Adapter();
            Config.QueryAdapter(a,null,delegate { Check(a.open); },delegate {});
            Check(a.closed);
            a = new Adapter();
            Invalid(()=>Config.QueryAdapter(a,false,delegate {},delegate {}));
            Check(a.closed);
            a = new Adapter { wrongStage=true };
            Invalid(()=>Config.QueryAdapter(a,null,delegate {},delegate {}));
            Check(a.closed);
            a = new Adapter { refuse=true };
            try { Config.QueryAdapter(a,true,delegate {},delegate {}); throw new Exception("failed to reject query"); }
            catch (TargetInvocationException) { Check(a.closed); }

            // A BLED token can be absent even when the TF configuration has
            // backlight enabled. Neither direction changes the stored value.
            foreach (string token in new string[] { null, "", "BLED" })
            foreach (int configured in new [] { 0, 1 })
            {
                var log = new List<string>();
                bool present = MotionVendor.InspectAccessories("DSX10-CSL", token, log.Add);
                a = new Adapter { backlight=configured };
                Config.QueryAdapter(a,present,delegate {},log.Add);
                Check(a.closed && present && log.Count==2);
                Check(log[0].Contains(token == "BLED" ? "BLED=已上报" : "BLED=未上报"));
                Check(log[1].Contains("CONSOLE_ISVALID=1，BACKLIGHT_ISVALID=" + configured));
            }
            Check(!MotionVendor.InspectAccessories(null, null, delegate {}));
            Check(MotionVendor.InspectAccessories("DSX2-CNSL", null, delegate {}));
            Invalid(()=>MotionVendor.InspectAccessories("DSX10-CSL-unknown", null, delegate {}));
            foreach (object invalid in new object[] { -1, 2, DBNull.Value })
            foreach (bool? detected in new bool?[] { null, true })
            {
                a = new Adapter { backlight=invalid };
                Invalid(()=>Config.QueryAdapter(a,detected,delegate {},delegate {}));
                Check(a.closed);
                a = new Adapter { console=invalid };
                Invalid(()=>Config.QueryAdapter(a,detected,delegate {},delegate {}));
                Check(a.closed);
            }
            Console.WriteLine("Database fixture PASS: " + checks + " checks. No DB connection.");
        }
    }
}
