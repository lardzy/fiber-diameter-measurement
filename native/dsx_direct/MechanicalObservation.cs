using System;
using System.Globalization;
using System.IO;
using System.Xml;

namespace DsxDirect
{
    // OlybMemoryDatabase 06000c17/18 resolve the operator's observation
    // folder. This station has a confirmed OEM profile, independent of the
    // Windows account. Never infer a user from folder order or timestamps.
    internal static class MechanicalObservation
    {
        internal const string StationUser = "DSX1000";
        private const string FileName = "ObservationReappearance.dsxuc";

        private static string Find(string parent, string name, bool folder)
        {
            string match = null;
            foreach (string entry in Directory.EnumerateFileSystemEntries(parent))
            {
                if (!String.Equals(Path.GetFileName(entry), name, StringComparison.OrdinalIgnoreCase)) continue;
                if (match != null)
                    throw new InvalidDataException("观察配置存在多个同名候选，无法确认来源");
                match = entry;
            }
            if (match != null && !MechanicalConfiguration.Exists(match, folder))
                throw new InvalidDataException("观察配置在检查时发生变化，请重新核对");
            return match;
        }

        private static uint ReadFile(string path, string source, Action<string> trace)
        {
            XmlDocument document = MechanicalConfiguration.LoadXml(path, FileName);
            uint limit = MechanicalConfiguration.ReadLimit(document);
            // Explicitly off and explicitly set to the frame maximum are
            // different observations, even though they give the same bound.
            string state = document.SelectSingleNode(
                "/ObservationReappearance/ObservationSettingData/Z/ZLowerLimit/OnOff").InnerText.Trim();
            trace(source + (state == "true" ? "开关已启用，Z 近端 " : "开关明确关闭，按机架行程 ") +
                (limit / 1000m).ToString(CultureInfo.InvariantCulture) + " µm");
            return limit;
        }

        internal static uint Read(string root, string user, Action<string> trace)
        {
            if (!String.Equals(user, StationUser, StringComparison.Ordinal))
                throw new InvalidDataException("未确认本站原厂用户，无法选择观察配置");
            try
            {
                if (!MechanicalConfiguration.Exists(root, true))
                    throw new InvalidDataException("缺少原厂设备数据目录");
                string users = Find(root, "UserSetting", true);
                if (users == null) throw new InvalidDataException("缺少原厂 UserSetting 观察设置目录");

                string shared = Find(users, FileName, false);
                if (shared == null) trace("共享观察设置缺失");
                else ReadFile(shared, "共享观察设置（仅诊断）", trace);

                string folder = Find(users, StationUser, true);
                string profile = folder == null ? null : Find(folder, FileName, false);
                // 060011c4 selects an existing user file. A missing user file
                // sets a first-run flag and 06000d9a changes the default Z.
                // The shared XML alone cannot establish the user's bound.
                if (profile == null)
                    throw new InvalidDataException("缺少本站用户专属观察设置，不能用共享值代替。请通过原厂软件核对并保存观察设置");
                return ReadFile(profile, "已选本站用户专属观察设置，", trace);
            }
            catch (UnauthorizedAccessException) { throw new InvalidDataException("无权核对原厂观察设置"); }
            catch (System.Security.SecurityException) { throw new InvalidDataException("访问原厂观察设置受限"); }
            catch (IOException) { throw new InvalidDataException("原厂观察设置目录访问失败"); }
        }
    }
}
