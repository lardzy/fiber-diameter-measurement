using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;

namespace DsxDirect
{
    internal static class ObservationTests
    {
        private const string FileName = "ObservationReappearance.dsxuc";

        private static string Settings(uint limit, bool enabled)
        {
            return "<ObservationReappearance><SystemInformation><Document>" +
                "<ProductName>DSX10-BSW-CTRL</ProductName><FileType>UserObservation</FileType>" +
                "</Document></SystemInformation><ObservationSettingData><Z><ZLowerLimit>" +
                "<Check_OnOff>true</Check_OnOff><OnOff>" + (enabled ? "true" : "false") + "</OnOff>" +
                "<Check_ZLowerLimitPosition>true</Check_ZLowerLimitPosition><ZLowerLimitPosition>" +
                limit.ToString(CultureInfo.InvariantCulture) + "</ZLowerLimitPosition>" +
                "</ZLowerLimit></Z></ObservationSettingData></ObservationReappearance>";
        }

        private static void Require(bool value, string message)
        {
            if (!value) throw new Exception(message);
        }

        private static string Reject(string root, string user)
        {
            var log = new List<string>();
            try { MechanicalObservation.Read(root, user, log.Add); }
            catch (InvalidDataException ex)
            {
                log.Add(ex.Message);
                return String.Join(" ", log);
            }
            throw new Exception("Expected observation rejection");
        }

        internal static void Run()
        {
            const string user = "DSX1000";
            string root = Path.Combine(Path.GetTempPath(), "dsx-observation-" + Guid.NewGuid().ToString("N"));
            string users = Path.Combine(root, "UserSetting");
            string profile = Path.Combine(users, user);
            string selected = Path.Combine(profile, FileName);
            string shared = Path.Combine(users, FileName);
            string other = Path.Combine(users, "UnrelatedProfile");
            Directory.CreateDirectory(root);
            try
            {
                Reject(root, user);
                Directory.CreateDirectory(other);
                File.WriteAllText(Path.Combine(other, FileName), Settings(1000000, true));
                File.WriteAllText(shared, Settings(25000000, true));
                Require(Reject(root, user).Contains("25000 µm"), "shared should remain diagnostic only");
                Directory.CreateDirectory(profile);
                Reject(root, user);
                Require(!File.Exists(selected), "must not create first-run settings");

                var log = new List<string>();
                File.WriteAllText(selected, Settings(81000010, true));
                Require(MechanicalObservation.Read(root, user, log.Add) == 81000010,
                    "use the known user override even with a stricter shared template");
                string text = String.Join(" ", log);
                Require(text.Contains("25000 µm") && text.Contains("81000.01 µm") &&
                    text.Contains("专属") && text.Contains("共享"), "report both observations");
                Require(!text.Contains(root) && !text.Contains("UnrelatedProfile") && !text.Contains(user),
                    "do not report arbitrary names or paths");
                Reject(root, null);
                Reject(root, "");
                Reject(root, "UnrelatedProfile");
                Require(!Reject(root, "..\\UnrelatedProfile").Contains("UnrelatedProfile"),
                    "unsupported identity is neither logged nor used as a path");

                File.WriteAllText(selected, Settings(20000000, true));
                Require(MechanicalObservation.Read(root, user, log.Add) == 20000000,
                    "re-read changes and preserve the user's lower limit");
                log.Clear();
                File.WriteAllText(selected, Settings(25000000, false));
                Require(MechanicalObservation.Read(root, user, log.Add) == 101000000 &&
                    String.Join(" ", log).Contains("明确关闭"), "explicit off uses the station frame");
                File.WriteAllText(selected, Settings(25000000, true).Replace("UserObservation", "Other"));
                Reject(root, user);
                File.WriteAllText(selected, Settings(25000000, true).Replace("<OnOff>", "<OnOff>false</OnOff><OnOff>"));
                Reject(root, user);
                File.WriteAllText(selected, "<!DOCTYPE x><x/>");
                Require(!Reject(root, user).Contains(root), "XML errors must not leak paths");
                File.Delete(selected);
                Directory.CreateDirectory(selected);
                Reject(root, user);
            }
            finally { Directory.Delete(root, true); }
        }
    }
}
