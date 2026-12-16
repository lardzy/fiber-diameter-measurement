// Read-only projection of DSXMSDB and the PUBLIC settings, never the installer
// CSV snapshots. See docs/dsx_direct_mechanical.md for the original paths.
using System;
using System.Data;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Xml;

namespace DsxDirect
{
    internal sealed partial class MechanicalConfiguration
    {
        // Only the tested TF/SZH/MTS variant is admitted. Numeric fields are
        // in vendor nanometres. Ranges must agree with the actual DB row.
        internal const int XYMin = -50000000, XYMax = 50000000, ZMax = 101000000;
        internal const uint XYSlot = 7, ZSlot = 3;
        internal const int XYInitial = 0, XYSpeed = 20000000, XYAcceleration = 100000000;
        internal const int ZInitial = 500000, ZSpeed = 5000000, ZAcceleration = 75000000;
        internal uint NearLimit { get; private set; }

        private const string Query =
            "SELECT V.FRAME_ID,V.HEAD_ID,V.STAGE_ID,V.CONSOLE_ISVALID,V.BACKLIGHT_ISVALID," +
            "F.MOVE_RANGE,S.X_RANGE_MIN,S.X_RANGE_MAX,S.Y_RANGE_MIN,S.Y_RANGE_MAX," +
            "Z.INITIAL_SPEED,Z.MAX_SPEED,Z.ACCELERATION_SPEED " +
            "FROM DSXMS.USEHARDWARE U " +
            "JOIN DSXMS.SYSTEMVARIATION V ON V.SYSTEMVARIATION_ID=U.SYSTEMVARIATION_ID " +
            "JOIN DSXMS.FRAMEMASTER F ON F.FRAME_ID=V.FRAME_ID " +
            "JOIN DSXMS.STAGEMASTER S ON S.STAGE_ID=V.STAGE_ID " +
            "JOIN DSXMS.ZMOVESPEEDMASTER Z ON Z.Z_MOVE_SPEED_TYPE=3 FOR READ ONLY";

        private static void VerifyFile(string directory, string name, string expected)
        {
            using (var digest = SHA256.Create())
            using (var file = File.OpenRead(Path.Combine(directory, name)))
            {
                string actual = BitConverter.ToString(digest.ComputeHash(file)).Replace("-", "");
                if (!String.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException(name + " 与机械流程分析记录版本不符");
            }
        }

        internal static void VerifyHardware(IDataReader row, bool? console, Action<string> trace)
        {
            if (!row.Read() || row.FieldCount != 13)
                throw new InvalidDataException("DSXMSDB 未返回有效的 USEHARDWARE 机械配置");
            // 06000027 stores DB BackLightAvailable in local 6. For TF it
            // passes that same value to GetSystemVariationMaster. DetectUnits
            // does not supply the other side of a backlight comparison.
            int?[] expected = { 0, 1, 2, console.HasValue ? (int?)Convert.ToInt32(console.Value) : null, null, ZMax,
                XYMin, XYMax, XYMin, XYMax, ZInitial, ZSpeed, ZAcceleration };
            for (int i = 0; i < expected.Length; ++i)
            {
                if (row.IsDBNull(i))
                    throw new InvalidDataException("DSXMSDB 机械配置 " + row.GetName(i) + " 为空");
                int value = row.GetInt32(i);
                if (expected[i].HasValue ? value != expected[i].Value : value != 0 && value != 1)
                    throw new InvalidDataException("DSXMSDB 机械配置 " + row.GetName(i) + "=" + value +
                        "，要求 " + (expected[i].HasValue ? expected[i].Value.ToString(CultureInfo.InvariantCulture) : "0 或 1"));
            }
            int storedConsole = row.GetInt32(3), storedBacklight = row.GetInt32(4);
            if (row.Read()) throw new InvalidDataException("DSXMSDB 有多条机械配置，无法确定当前机型");
            trace("DSXMSDB 当前配置 CONSOLE_ISVALID=" + storedConsole + "，BACKLIGHT_ISVALID=" + storedBacklight +
                "（TF 使用库内背光配置）");
        }

        // Reject unreadable and redirected settings instead of silently using
        // defaults. A truly missing file follows the vendor's first-run branch.
        internal static bool Exists(string path, bool folder)
        {
            FileAttributes flags;
            try { flags = File.GetAttributes(path); }
            catch (FileNotFoundException) { return false; }
            catch (DirectoryNotFoundException) { return false; }
            catch (IOException) { throw new InvalidDataException("原厂机械设置目录或文件无法访问"); }
            catch (UnauthorizedAccessException) { throw new InvalidDataException("无权读取原厂机械设置"); }
            if ((flags & FileAttributes.ReparsePoint) != 0 || ((flags & FileAttributes.Directory) != 0) != folder)
                throw new InvalidDataException("原厂机械设置路径类型不符");
            return true;
        }

        internal static XmlDocument LoadXml(string file, string label)
        {
            var settings = new XmlReaderSettings {
                DtdProcessing = DtdProcessing.Prohibit, XmlResolver = null,
                MaxCharactersInDocument = 4 * 1024 * 1024
            };
            try
            {
                var xml = new XmlDocument { XmlResolver = null };
                using (var stream = File.OpenRead(file))
                using (var reader = XmlReader.Create(stream, settings)) xml.Load(reader);
                return xml;
            }
            catch (Exception ex)
            {
                throw new InvalidDataException("无法读取原厂 " + label + "（" + ex.GetBaseException().GetType().Name + "）");
            }
        }

        private static string Field(XmlNode node, string path)
        {
            var hits = node.SelectNodes(path);
            if (hits.Count != 1) throw new InvalidDataException("原厂机械设置字段缺失或重复：" + path);
            return hits[0].InnerText.Trim();
        }

        private static int Integer(XmlNode node, string path)
        {
            int value;
            if (!Int32.TryParse(Field(node, path), NumberStyles.None, CultureInfo.InvariantCulture, out value))
                throw new InvalidDataException("原厂机械设置数值无效：" + path);
            return value;
        }

        internal static void VerifyXYSpeed(XmlDocument xml)
        {
            XmlNodeList entries = xml.SelectNodes("/ArrayOfStageSpeedMaster/StageSpeedMaster[SpeedType='Follow' or Id='7']");
            if (entries.Count != 1) throw new InvalidDataException("StageSetting.xml 缺少唯一的 XY Follow 速度档");
            var row = entries[0];
            if ((row["Id"] != null && Integer(row, "Id") != XYSlot) ||
                (row["SpeedType"] != null && Field(row, "SpeedType") != "Follow") ||
                Integer(row, "InitializeSpeed") != XYInitial || Integer(row, "Speed") != XYSpeed ||
                Integer(row, "AccelerationSpeed") != XYAcceleration)
                throw new InvalidDataException("StageSetting.xml 档 7 超出已核验配置，未覆盖本机设置");
        }

        internal static uint ReadLimit(XmlDocument xml)
        {
            const string doc = "/ObservationReappearance/SystemInformation/Document/";
            const string root = "/ObservationReappearance/ObservationSettingData/Z/ZLowerLimit/";
            if (Field(xml, doc + "ProductName") != "DSX10-BSW-CTRL" || Field(xml, doc + "FileType") != "UserObservation")
                throw new InvalidDataException("原厂观察设置产品或记录类型不符");
            if (Field(xml, root + "Check_OnOff") != "true")
                throw new InvalidDataException("Z 近端限位开关未标为有效");
            string enabled = Field(xml, root + "OnOff");
            if (enabled == "false") return ZMax;
            if (enabled != "true" || Field(xml, root + "Check_ZLowerLimitPosition") != "true")
                throw new InvalidDataException("Z 近端限位设置不可用");
            int limit = Integer(xml, root + "ZLowerLimitPosition");
            if (limit <= 0 || limit > ZMax || limit % 10 != 0)
                throw new InvalidDataException("Z 近端限位不在原厂行程或硬件网格内");
            return (uint)limit;
        }

        internal static uint ReadSettings(string root, Action<string> trace)
        {
            if (!Exists(root, true)) throw new InvalidDataException("缺少原厂 PUBLIC 下的 DSX-BSW-CTRL 设备数据目录");
            string system = Path.Combine(root, "System");
            string speed = Path.Combine(system, "StageSetting.xml");
            if (Exists(system, true) && Exists(speed, false))
            {
                VerifyXYSpeed(LoadXml(speed, "StageSetting.xml"));
                trace("XY 档 7 来源为本机 System\\StageSetting.xml");
            }
            else trace("无 StageSetting.xml，使用原厂 StageSpeedMasterDao 的 Follow 档 7 默认值");

            return MechanicalObservation.Read(root, MechanicalObservation.StationUser, trace);
        }

        internal static MechanicalConfiguration Read(string directory, string root, bool console, int expectedPort,
            Action<string> trace, OpticalTables optical=null)
        {
            VerifyFile(directory, "OlybMemoryDatabase.dll", "1a61f387ddc242b91f85716ebe3586f205020ec678276e9355b628f14b29208b");
            VerifyFile(directory, "OlybScenarioDefinition.dll", "3adada8987b382a8fd4397690fc39cccc7ab06128db86fceccfc400d315cfd98");
            VerifyFile(directory, "OlybApplicationDomain.dll", "3cc9c9fce7439430d426b0dc1dc28e3ca6d3545e3c1976683f260541629394ba");
            VerifyFile(directory, "OlybMicroscopeDomain.dll", "7f443e9916c0f1a5230a0093f73a68dddd546ee369e72779619a9b7042df2f9e");
            VerifyFile(directory, "OlybStageDomain.dll", "2c8091cb74dd3b20ff14363d8810b739c0d972008ec6fc7b7560d659c150e0ff");
            if (ReadPort(directory) != expectedPort || ReadDatabase(directory, console, trace, null, optical) != expectedPort)
                throw new InvalidDataException("DB2 端口与预检不一致，请重新检查");
            return new MechanicalConfiguration { NearLimit = ReadSettings(root, trace) };
        }
    }
}
