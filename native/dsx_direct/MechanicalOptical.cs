// Read-only optical projection for the DB2 helpers and the hardware host.
// No serial calls or CLR device assembly dependencies in this file.
using System;
using System.Collections.Generic;
using System.Data;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Map = System.Collections.Generic.Dictionary<string,object>;

namespace DsxDirect
{
    internal sealed class OpticalTables
    {
        // See DSXMSDB_Create.ddl 380-394, 523-526, 1206-1210, 1237-1239.
        // PO (3) is distinct from PolarizedBrightField (5).
        internal const string CatalogQuery =
            "SELECT L.OBJECTIVELENS_ID,L.LENSSEAT_TYPE_ID,L.OBJECTIVELENS_NAME," +
            "L.OBJECTIVELENS_MAGNIFICATION,L.PARFOCAL_DISTANCE,L.ANPO_CROSSNICOL," +
            "P.OBSERVATION_METHOD_ISVALID FROM DSXMS.LENSMASTER L " +
            "LEFT JOIN DSXMS.LENSMICROSCOPYACCESSCONTROL P ON P.OBJECTIVELENS_ID=L.OBJECTIVELENS_ID " +
            "AND P.OBSERVATION_METHOD_ID=3 WHERE L.LENSSEAT_TYPE_ID IN (1,2,3) FOR READ ONLY";
        internal const string RegistryQuery =
            "SELECT LENSSEAT_TYPE_ID,LENSSEAT_ID,REVOLVER_NO,OBJECTIVELENS_ID " +
            "FROM DSXMS.LENSSEAT_MATCHING FOR READ ONLY";
        internal const string ZoomQuery =
            "SELECT ZOOM_INDEX,ZOOM_PULSE FROM DSXMS.ZOOMINDEXCONVERTMASTER ORDER BY ZOOM_INDEX FOR READ ONLY";

        private readonly Dictionary<int,Map> lenses = new Dictionary<int,Map>();
        private readonly List<Map> registry = new List<Map>();
        private int[] pulses;
        private const string Marker = "@OPT1|";
        internal const string OutputPrefix = "DSX-STEP " + Marker;
        private static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;

        // Only fixed data columns go through the worker pipe, never unrestricted
        // SQL, a password, a provider exception message or a profile document.
        internal static void Collect(Func<string,string,DataTable> read, Action<string> trace)
        {
            CollectTable(read,trace,"LENSMASTER",CatalogQuery,"L",7,128);
            CollectTable(read,trace,"LENSSEAT_MATCHING",RegistryQuery,"R",4,40);
            CollectTable(read,trace,"ZOOMINDEXCONVERTMASTER",ZoomQuery,"Z",2,91);
        }

        private static void CollectTable(Func<string,string,DataTable> read, Action<string> trace,
                                          string key, string sql, string code, int width, int maxRows)
        {
            try
            {
                using (DataTable data = read(sql,key))
                {
                    if (data == null || data.Columns.Count != width || data.Rows.Count > maxRows)
                        throw new InvalidDataException();
                    var lines = new List<string>();
                    foreach (DataRow row in data.Rows)
                    {
                        string[] cells = new string[width];
                        for (int i=0; i<width; ++i)
                        {
                            string cell = Convert.ToString(row[i],Invariant).Trim();
                            if (cell.Length > 64 || !Regex.IsMatch(cell,@"\A[0-9A-Za-z_.+ -]*\z"))
                                throw new InvalidDataException();
                            cells[i] = cell;
                        }
                        lines.Add(Marker + code + "|" + String.Join("|",cells));
                    }
                    foreach (string line in lines) trace(line);
                }
            }
            catch (Exception e)
            {
                // A missing table must not invalidate the independent, verified
                // mechanical profile. The corresponding capability stays off.
                trace(key+" 未读到有效配置，"+MechanicalConfiguration.Diagnostic(e));
            }
        }

        private static int Integer(string value, int min, int max)
        {
            int n;
            if (!Int32.TryParse(value,NumberStyles.AllowLeadingSign,Invariant,out n) || n<min || n>max)
                throw new InvalidDataException("光学表整数字段无效");
            return n;
        }

        private void ReadLens(string[] f)
        {
            if (f.Length!=7 || !Regex.IsMatch(f[2],@"\A[A-Za-z0-9][A-Za-z0-9_.+ -]{0,63}\z"))
                throw new InvalidDataException("物镜名称无效");
            int id=Integer(f[0],0,65535), seat=Integer(f[1],1,3);
            decimal mag;
            if (!Decimal.TryParse(f[3],NumberStyles.Float,Invariant,out mag) || mag<=0 || mag>1000)
                throw new InvalidDataException("物镜倍率无效");
            lenses.Add(id,new Map {
                {"lens_id",id},{"seat_type",seat},{"lens",f[2]},{"magnification",mag},
                {"parfocal_mm",Integer(f[4],0,500)},{"cross_nicol",Integer(f[5],0,1)==1},
                {"supports_po",f[6]!="" && Integer(f[6],0,1)==1}
            });
        }

        internal static bool ValidSeat(int type, int id, int slot)
        {
            return type>=1 && type<=3 && id>=1 && id<=8 && (slot==1 || (slot==2 && type!=1));
        }

        private void ReadSeat(string[] f)
        {
            if (f.Length!=4) throw new InvalidDataException();
            int type=Integer(f[0],1,3), seat=Integer(f[1],1,8), slot=Integer(f[2],1,2);
            if (!ValidSeat(type,seat,slot) || Find(type,seat,slot)!=null)
                throw new InvalidDataException("镜位重复或超出范围");
            int id=f[3]=="" ? -1 : Integer(f[3],-1,65535);
            Map lens;
            if (!(lenses.TryGetValue(id,out lens) && (int)lens["seat_type"]==type))
            {
                lens=new Map { {"seat_type",type},{"lens_id",id},{"lens",""},
                    {"magnification",0},{"parfocal_mm",0},{"supports_po",false},{"cross_nicol",false} };
            }
            var registration=new Map(lens);
            registration.Add("seat_id",seat);
            registration.Add("slot",slot);
            registry.Add(registration);
        }

        private static IEnumerable<string[]> Rows(string[] lines,string code)
        {
            string start=OutputPrefix+code+"|";
            foreach (string s in lines)
                if (s.StartsWith(start,StringComparison.Ordinal))
                    yield return s.Substring(start.Length).Split('|');
        }

        internal void Load(string[] lines,Action<string> trace)
        {
            registry.Clear();
            lenses.Clear();
            pulses=null;
            try
            {
                foreach (var row in Rows(lines,"L")) ReadLens(row);
                if (lenses.Count==0) throw new InvalidDataException();
                foreach (var row in Rows(lines,"R")) ReadSeat(row);
                if (registry.Count==0) throw new InvalidDataException();
                trace("只读载入 "+lenses.Count+" 种物镜，"+registry.Count+" 个镜位");
            }
            catch (Exception e)
            {
                registry.Clear();
                lenses.Clear();
                trace("无法核实物镜登记，请核对光学配置 · "+e.GetType().Name);
            }
            try
            {
                // The live station table must match the audited SZH curve
                // exactly before we can use a pulse as an optical zoom target.
                int[] values=new int[91];
                int i=0;
                var canonical=new StringBuilder();
                foreach (var row in Rows(lines,"Z"))
                {
                    if (row.Length!=2 || Integer(row[0],10,100)!=10+i)
                        throw new InvalidDataException();
                    int pulse=Integer(row[1],0,42851);
                    canonical.Append((10+i).ToString(Invariant)).Append(',').Append(pulse.ToString(Invariant)).Append('\n');
                    values[i++]=Math.Max(960,pulse);
                }
                using (var hash=SHA256.Create())
                {
                    string digest=BitConverter.ToString(hash.ComputeHash(Encoding.ASCII.GetBytes(canonical.ToString())))
                        .Replace("-","").ToLowerInvariant();
                    if (i!=values.Length || digest!="0fa6ff685de6e763564a3e278dfae1e4dcf72e0c5fed422f78620b8e27615c0e")
                        throw new InvalidDataException();
                }
                pulses=values;
                trace("已核实 SZH 实机变倍表 1.0–10.0×");
            }
            catch (Exception e) { trace("变倍表未核实，禁用变倍写入 · "+e.GetType().Name); }
        }

        internal void Describe(Map result)
        {
            result["registry"]=registry.ToArray();
            result["catalog"]=new List<Map>(lenses.Values).ToArray();
            result["zoom_table_verified"]=pulses!=null;
        }

        internal Map Find(int type, int seat, int slot)
        {
            return registry.Find(x=>(int)x["seat_type"]==type && (int)x["seat_id"]==seat && (int)x["slot"]==slot);
        }

        internal Map FindModel(int type,string name)
        {
            Map found=null;
            foreach (var lens in lenses.Values)
                if ((int)lens["seat_type"]==type && String.Equals((string)lens["lens"],name,StringComparison.Ordinal))
                {
                    if (found!=null) return null;
                    found=lens;
                }
            return found;
        }

        internal int Pulse(int index)
        {
            if (pulses==null || index<10 || index>100)
                throw new InvalidOperationException("变倍表未经核实或变倍超出范围");
            return pulses[index-10];
        }

        internal int Index(int pulse)
        {
            if (pulses==null) return 0;
            int i=Array.IndexOf(pulses,pulse);
            return i<0 ? 0 : i+10;
        }
    }
}
