// Same source builds both bitnesses. No device object, serial port, supplied
// SQL, account, path or arbitrary address is accepted by this executable.
using System;
using System.Collections.Generic;
using System.Configuration;
using System.IO;
using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Text;
using Config = DsxDirect.MechanicalConfiguration;

namespace DsxDirect
{
    public sealed class StationWorker : MarshalByRefObject
    {
        internal static int RunInDomain(string directory, int port, string consoleFlag, Action<string> trace)
        {
            // Load normal dependencies and publisher policy with the same
            // appSettings as the installed controller, without starting it.
            var setup = new AppDomainSetup {
                ApplicationBase = directory,
                ConfigurationFile = Path.Combine(directory, Config.ControllerConfig)
            };
            var domain = AppDomain.CreateDomain("DSXMSDB", null, setup);
            try
            {
                var worker = (StationWorker)domain.CreateInstanceFromAndUnwrap(
                    typeof(StationWorker).Assembly.Location, typeof(StationWorker).FullName);
                string[] events;
                int status = worker.Read(port, consoleFlag, out events);
                foreach (string line in events) trace(line);
                return status;
            }
            finally { AppDomain.Unload(domain); }
        }

        public int Read(int port, string consoleFlag, out string[] steps)
        {
            var events = new List<string>();
            string stage = "读取原厂端口";
            bool started = false;
            try
            {
                string directory = AppDomain.CurrentDomain.BaseDirectory;
                if (Config.ParsePort(ConfigurationManager.AppSettings["DB2_PORT_NUMBER"]) != port)
                    throw new InvalidDataException("原厂运行配置与预期端口不一致");
                stage = "核验数据库组件";
                Config.VerifyAdapter(directory);
                stage = "加载原厂数据库程序集";
                Assembly sdk = Assembly.LoadFrom(Path.Combine(directory, "OlycSdkCore.dll"));
                Assembly library = Assembly.LoadFrom(Path.Combine(directory, "OlybMemoryDatabase.dll"));
                if (!String.Equals(Path.Combine(directory,"OlycSdkCore.dll"),sdk.Location,StringComparison.OrdinalIgnoreCase) ||
                    !String.Equals(Path.Combine(directory,"OlybMemoryDatabase.dll"),library.Location,StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("原厂数据库适配器实际绑定位置不符");
                stage = "解析 IBM.Data.DB2 驱动";
                AssemblyName requested = Array.Find(sdk.GetReferencedAssemblies(),
                    delegate(AssemblyName a) { return a.Name == "IBM.Data.DB2"; });
                if (requested == null) throw new InvalidDataException("原厂 SDK 未引用 IBM.Data.DB2");
                Assembly provider = Assembly.Load(requested);
                events.Add("IBM.Data.DB2 引用 " + requested.Version + "，实际 " +
                    provider.GetName().Version + (provider.GlobalAssemblyCache ? " (GAC)" : " (本地)"));
                if (!provider.GlobalAssemblyCache)
                {
                    stage = "核对本地 IBM.Data.DB2 文件";
                    if (!String.Equals(Path.Combine(directory, "IBM.Data.DB2.dll"), provider.Location,
                            StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("本地 DB2 组件实际绑定目录不符");
                    Config.VerifyPackagedProvider(directory);
                }
                stage = "创建 DSXMSDBDataAdapter";
                var adapter = Activator.CreateInstance(library.GetType(Config.AdapterName,true));
                stage = "原厂数据库连接";
                started = true;
                // The vendor adapter may replace a typed IBM error with a
                // generic workflow exception. Keep its type and SQL codes only.
                Exception providerFault = null;
                EventHandler<FirstChanceExceptionEventArgs> observe = delegate(object sender, FirstChanceExceptionEventArgs e) {
                    if (providerFault == null && e.Exception.GetType().Assembly == provider)
                        providerFault = e.Exception;
                };
                var domain = AppDomain.CurrentDomain;
                domain.FirstChanceException += observe;
                try
                {
                    Config.QueryAdapter(adapter, Flag(consoleFlag), delegate {
                        stage = "只读查询或关闭";
                        events.Add("已建立原厂 DSXMSDB 连接");
                    }, events.Add, true);
                }
                catch
                {
                    if (providerFault != null) events.Add("IBM 提供程序 " + Config.Diagnostic(providerFault));
                    throw;
                }
                finally { domain.FirstChanceException -= observe; }
                events.Add("机械配置查询和数据库释放成功");
                return Config.Verified;
            }
            catch (InvalidDataException ex) { events.Add(stage + " · " + ex.Message); return Config.Rejected; }
            catch (Exception ex)
            {
                events.Add(stage + " · " + Config.Diagnostic(ex));
                return started ? Config.Rejected : Config.Unavailable;
            }
            finally { steps = events.ToArray(); }
        }

        private static bool? Flag(string value)
        {
            if (value == "x") return null;
            if (value == "0" || value == "1") return value == "1";
            throw new InvalidDataException("无效的控制台状态");
        }

        private static int Main(string[] args)
        {
            Console.OutputEncoding = new UTF8Encoding(false);
            if (!Environment.Is64BitOperatingSystem) return 2;
            if (args.Length == 1 && args[0] == "--check-architecture")
            {
                Console.WriteLine(Environment.Is64BitProcess ? "DSX-CONFIG64/4" : "DSX-CONFIG32/4");
                return 0;
            }
            if (args.Length != 3 || (args[0] != "--vendor" && args[0] != "--odbc") ||
                Array.IndexOf(new [] {"x","0","1"}, args[1]) < 0) return 2;
            string pf = Environment.GetEnvironmentVariable("ProgramW6432");
            if (String.IsNullOrEmpty(pf) || !Path.IsPathRooted(pf) || pf.StartsWith(@"\\")) return 3;
            string directory = Path.Combine(pf, @"OLYMPUS\DSX-BSW\DSX-BSW-CTRL");
            var output = Console.Out;
            Console.SetOut(TextWriter.Null);
            Action<string> trace = delegate(string s) { output.WriteLine("DSX-STEP " + s); };
            int result = Config.Rejected;
            try
            {
                int port = Config.ParsePort(args[2]);
                if (port != Config.ReadPort(directory)) throw new InvalidDataException("DB2 配置发生变化");
                result = args[0] == "--vendor" ? RunInDomain(directory, port, args[1], trace) :
                    Config.Odbc(port, Flag(args[1]), trace);
            }
            catch (InvalidDataException ex) { trace(ex.Message); }
            catch (Exception ex) { trace("独立数据库进程 " + Config.Diagnostic(ex)); }
            output.WriteLine("DSX-CHECK/4 " + String.Join(" ",args) + " " + result);
            return result;
        }
    }
}
