// Local DSXMSDB only. The installed Olympus adapter owns the DB login.
// No credentials are extracted, supplied by IPC or copied into the report.
using Microsoft.Win32;
using System;
using System.Configuration;
using System.Data;
using System.Data.Odbc;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.NetworkInformation;
using System.Reflection;
using System.ServiceProcess;
using System.Text;
using System.Text.RegularExpressions;
using Map = System.Collections.Generic.Dictionary<string,object>;

namespace DsxDirect
{
    internal sealed partial class MechanicalConfiguration
    {
        internal const string ControllerConfig = "DSX-BSW-CTRL.exe.config";
        internal const string AdapterName = "Olympus.LI.Triumph.Workflow.MemoryDatabase.DSXMSDBDataAdapter";
        internal const int Verified = 0, Unavailable = 10, Rejected = 11;

        internal static int ParsePort(string raw)
        {
            int port;
            if (!Int32.TryParse(raw, NumberStyles.None, CultureInfo.InvariantCulture, out port) ||
                    port < 1 || port > 65535)
                throw new InvalidDataException("原厂 DB2_PORT_NUMBER 缺失或无效，未使用推测端口");
            return port;
        }

        internal static int ReadPort(string directory)
        {
            string path = Path.Combine(directory, ControllerConfig);
            if (!Exists(path, false)) throw new InvalidDataException("未找到 " + ControllerConfig);
            try
            {
                var map = new ExeConfigurationFileMap { ExeConfigFilename = path };
                var app = ConfigurationManager.OpenMappedExeConfiguration(map, ConfigurationUserLevel.None);
                var setting = app.AppSettings.Settings["DB2_PORT_NUMBER"];
                return ParsePort(setting == null ? null : setting.Value);
            }
            catch (ConfigurationErrorsException)
            { throw new InvalidDataException("原厂 exe.config 的 appSettings 无法解析"); }
        }

        // Compiled consumers use the same identity checks before a probe and
        // before a real connection. IBM may be redirected to a different GAC
        // build by the installed binding policy. Do not force-load the x86 DLL.
        internal static void VerifyAdapter(string directory)
        {
            VerifyFile(directory, "OlycSdkCore.dll", "5903e108d1e65494b2bcd5959d9634cad1fba3b1359e0ba559653f5ee387d8e1");
            VerifyFile(directory, "OlybMemoryDatabase.dll", "1a61f387ddc242b91f85716ebe3586f205020ec678276e9355b628f14b29208b");
        }

        internal static void VerifyPackagedProvider(string directory)
        {
            VerifyFile(directory, "IBM.Data.DB2.dll", "e1eca11886db80a6958d4e08660c41f0f01dcbeb6ea9d3436175e0742f0216ed");
        }

        // Only report known classifications. IBM or application exceptions
        // can include connection strings, account names or machine paths.
        internal static string Diagnostic(Exception error)
        {
            Exception reason = error.GetBaseException();
            string info = reason.GetType().Name + " 0x" + reason.HResult.ToString("X8");
            var odbc = reason as OdbcException;
            if (odbc != null && odbc.Errors.Count > 0)
            {
                var problem = odbc.Errors[0];
                info += " code=" + problem.NativeError;
                if (Regex.IsMatch(problem.SQLState ?? "", "^[0-9A-Z]{5}$")) info += " SQLSTATE=" + problem.SQLState;
            }
            string msg = reason.Message ?? "";
            foreach (string pattern in new [] { @"\bSQL[0-9]{4,5}N\b", @"\bSQLSTATE[ =:]+[0-9A-Z]{5}\b",
                         @"\b(?:10060|10061|10054|10065|11001|SelectForConnectTimeout|connect|recv|send)\b" })
            {
                Match hit = Regex.Match(msg, pattern, RegexOptions.CultureInvariant);
                if (hit.Success) info += " " + hit.Value;
            }
            return info;
        }

        // SystemConfigurationDao.LoadFromDB 06000ddf uses USEHARDWARE
        // as the DataAccess key. The query is constant and FOR READ ONLY.
        internal static void QueryAdapter(object adapter, bool? console, Action connected, Action<string> trace,
            bool readOptics=false)
        {
            Type type = adapter.GetType();
            MethodInfo open = type.GetMethod("Initialize", Type.EmptyTypes);
            MethodInfo read = type.GetMethod("ExecuteQuery", new [] { typeof(string), typeof(string) });
            MethodInfo close = type.GetMethod("DisConnect", Type.EmptyTypes);
            if (open == null || read == null || read.ReturnType != typeof(DataTable) || close == null)
                throw new MissingMethodException("DSXMSDBDataAdapter");
            open.Invoke(adapter, null);
            try
            {
                connected();
                using (var table = (DataTable)read.Invoke(adapter, new object[] { Query, "USEHARDWARE" }))
                {
                    if (table == null) throw new InvalidDataException("原厂接口未返回机械配置");
                    using (var reader = table.CreateDataReader()) VerifyHardware(reader, console, trace);
                }
                if (readOptics)
                    OpticalTables.Collect((sql,key)=>(DataTable)read.Invoke(adapter,new object[]{sql,key}),trace);
            }
            finally { close.Invoke(adapter, null); }
        }

        internal static string DriverName()
        {
            const string root = @"SOFTWARE\ODBC\ODBCINST.INI";
            using (var drivers = Registry.LocalMachine.OpenSubKey(root + @"\ODBC Drivers"))
            {
                if (drivers == null) return null;
                string fallback = null;
                int count = 0;
                foreach (string name in drivers.GetValueNames())
                {
                    if (!Regex.IsMatch(name, @"^IBM DB2 ODBC DRIVER(?: - [A-Z0-9_]+)?$", RegexOptions.IgnoreCase)) continue;
                    using (var key = Registry.LocalMachine.OpenSubKey(root + @"\" + name))
                    {
                        string path = key == null ? "" : key.GetValue("Driver") as string ?? "";
                        if (path.IndexOf(@"\SQLLIB_DSX\", StringComparison.OrdinalIgnoreCase) >= 0 ||
                            name.EndsWith(" - DB2DSX", StringComparison.OrdinalIgnoreCase)) return name;
                    }
                    fallback = name;
                    ++count;
                }
                return count == 1 ? fallback : null;
            }
        }

        internal static string OdbcAddress(string driver, int port)
        {
            var spec = new OdbcConnectionStringBuilder { Driver = driver };
            spec["Database"] = "DSXMSDB";
            spec["Hostname"] = "localhost";
            spec["Port"] = port.ToString(CultureInfo.InvariantCulture);
            spec["Protocol"] = "TCPIP";
            spec["ConnectTimeout"] = "5";
            return spec.ConnectionString;
        }

        // Only used if the CLR cannot load the installed provider. Never
        // substitute a second source after a rejected login or a failed query.
        internal static int Odbc(int port, bool? console, Action<string> trace)
        {
            bool connected = false;
            try
            {
                string driver = DriverName();
                if (driver == null) { trace("未找到可识别的本站 IBM ODBC 驱动"); return Unavailable; }
                trace(driver + " · 使用当前 Windows 身份和原厂指定端口");
                using (var db = new OdbcConnection(OdbcAddress(driver,port)))
                {
                    db.Open();
                    connected = true;
                    using (var cmd = db.CreateCommand())
                    {
                        cmd.CommandTimeout = 5;
                        cmd.CommandText = Query;
                        using (var row = cmd.ExecuteReader()) VerifyHardware(row,console,trace);
                        OpticalTables.Collect(delegate(string sql,string key) {
                            cmd.CommandText=sql;
                            var table=new DataTable(key);
                            using (var row=cmd.ExecuteReader()) table.Load(row);
                            return table;
                        },trace);
                    }
                }
                return Verified;
            }
            catch (InvalidDataException ex) { trace(ex.Message); return Rejected; }
            catch (Exception ex)
            {
                string diagnostic = Diagnostic(ex);
                trace((connected ? "查询" : "连接") + "失败 " + diagnostic);
                return Rejected;
            }
        }

        private static int RunProbe(string binary, string mode, string consoleFlag, int port, Action<string> trace,
            OpticalTables optical)
        {
            string path = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, binary);
            if (!File.Exists(path)) { trace("缺少 " + binary); return Unavailable; }
            string tag = binary == "DsxConfig64.exe" ? "x64" : "x86";
            string key = mode + " " + consoleFlag + " " + port.ToString(CultureInfo.InvariantCulture);
            var start = new ProcessStartInfo {
                FileName = path, Arguments = key, CreateNoWindow = true, UseShellExecute = false,
                RedirectStandardOutput = true, StandardOutputEncoding = Encoding.UTF8
            };
            using (Process proc = Process.Start(start))
            {
                // Only the read-only worker can be terminated here. It has
                // no device objects and never owns a serial port or a camera.
                var output = proc.StandardOutput.ReadToEndAsync();
                if (!proc.WaitForExit(20000))
                {
                    try { proc.Kill(); proc.WaitForExit(2000); } catch (InvalidOperationException) { }
                    throw new InvalidDataException(tag + " 配置助手超时，未执行机械初始化");
                }
                if (!output.Wait(2000)) throw new InvalidDataException(tag + " 配置助手响应未完成");
                string[] lines = output.Result.Trim().Split(new [] { '\r','\n' },StringSplitOptions.RemoveEmptyEntries);
                string lastStep = null;
                foreach (string line in lines)
                    if (line.StartsWith("DSX-STEP ", StringComparison.Ordinal) &&
                        !line.StartsWith(OpticalTables.OutputPrefix,StringComparison.Ordinal))
                    {
                        lastStep = tag + " " + line.Substring(9, Math.Min(line.Length - 9, 256));
                        trace(lastStep);
                    }
                if (lines.Length == 0 || lines[lines.Length-1] != "DSX-CHECK/4 " + key + " " + proc.ExitCode)
                    throw new InvalidDataException(tag + " 配置助手版本不符或异常退出 " + proc.ExitCode);
                if (proc.ExitCode == Rejected && lastStep != null)
                    throw new InvalidDataException("DSXMSDB 核验未通过，" + lastStep);
                if (proc.ExitCode==Verified) optical.Load(lines,trace);
                return proc.ExitCode;
            }
        }

        internal static int ReadDatabase(string directory, bool? console, Action<string> trace,
            Map report=null, OpticalTables optical=null)
        {
            int port = ReadPort(directory);
            trace("原厂配置 DSXMSDB · localhost:" + port);
            try
            {
                using (var service = new ServiceController("DB2DSX"))
                    trace("DB2DSX 服务 " + service.Status);
            }
            catch (InvalidOperationException) { trace("未能读取 DB2DSX 服务状态"); }
            catch (System.ComponentModel.Win32Exception) { trace("系统未返回 DB2DSX 服务状态"); }
            try
            {
                bool listening = false;
                foreach (var endpoint in IPGlobalProperties.GetIPGlobalProperties().GetActiveTcpListeners())
                    if (endpoint.Port == port && (IPAddress.IsLoopback(endpoint.Address) ||
                        endpoint.Address.Equals(IPAddress.Any) || endpoint.Address.Equals(IPAddress.IPv6Any)))
                        listening = true;
                trace(listening ? "系统报告该本机端口正在监听" : "系统未报告该本机端口在监听");
            }
            catch (NetworkInformationException) { trace("无法读取本机监听状态"); }
            VerifyAdapter(directory);
            string flag = console.HasValue ? (console.Value ? "1" : "0") : "x";
            optical=optical ?? new OpticalTables();
            int status = RunProbe("DsxConfig64.exe","--vendor",flag,port,trace,optical);
            if (status == Unavailable) status = RunProbe("DsxConfig32.exe","--vendor",flag,port,trace,optical);
            if (status == Unavailable) status = RunProbe("DsxConfig64.exe","--odbc",flag,port,trace,optical);
            if (status == Unavailable) status = RunProbe("DsxConfig32.exe","--odbc",flag,port,trace,optical);
            if (status != Verified)
                throw new InvalidDataException("未核实 DSXMSDB 机械配置，请查看运行记录");
            if (report!=null) optical.Describe(report);
            trace(!console.HasValue ? "只读查询通过，待核实实际机型与控制台" :
                  "TF / SZH / MTS 和控制台匹配，背光配置、行程和速度已核验");
            return port;
        }
    }
}
