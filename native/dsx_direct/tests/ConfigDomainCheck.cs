// Standalone .NET Framework test. Only configuration files are created.
// An empty application directory prevents vendor assembly or database access.
using System;
using System.Collections.Generic;
using System.IO;
using Config = DsxDirect.MechanicalConfiguration;

namespace DsxDirect
{
    internal static class ConfigDomainCheck
    {
        private static int checks;

        private static void Check(bool condition)
        {
            if (!condition) throw new InvalidOperationException();
            ++checks;
        }

        private static void WriteConfig(string directory, string port)
        {
            Directory.CreateDirectory(directory);
            File.WriteAllText(Path.Combine(directory, Config.ControllerConfig),
                "<configuration><appSettings><clear/>" +
                "<add key='DB2_PORT_NUMBER' value='" + port + "'/>" +
                "</appSettings></configuration>");
        }

        private static void Probe(string directory, int expectedPort, bool matches)
        {
            var lines = new List<string>();
            int status = StationWorker.RunInDomain(directory, expectedPort, "x", lines.Add);
            Check(status == (matches ? Config.Unavailable : Config.Rejected));
            Check(lines.Count == 1);
            if (matches)
                Check(lines[0].StartsWith("核验数据库组件 · FileNotFoundException ", StringComparison.Ordinal));
            else
                Check(lines[0] == "读取原厂端口 · 原厂运行配置与预期端口不一致");
        }

        public static int Main()
        {
            try
            {
                string root = Path.Combine(Path.GetTempPath(), "dsx-domain-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(root);
                try
                {
                    string first = Path.Combine(root, "station A");
                    string second = Path.Combine(root, "station B");
                    WriteConfig(first, "51007");
                    WriteConfig(second, "51234");
                    int firstPort = Config.ReadPort(first);
                    int secondPort = Config.ReadPort(second);
                    Check(firstPort == 51007);
                    Check(secondPort == 51234);
                    Probe(first, firstPort, true);
                    Probe(second, firstPort, false);
                    Probe(second, secondPort, true);

                    // A change between the parent's read and the worker's
                    // verification must reject the stale value before loading.
                    WriteConfig(first, "51321");
                    Probe(first, firstPort, false);
                    Check(Config.ReadPort(first) == 51321);
                    Probe(first, 51321, true);
                }
                finally { Directory.Delete(root, true); }
                Console.WriteLine("ConfigDomainCheck PASS checks=" + checks);
                return 0;
            }
            catch (Exception)
            {
                Console.WriteLine("ConfigDomainCheck FAIL checks=" + checks);
                return 1;
            }
        }
    }
}
