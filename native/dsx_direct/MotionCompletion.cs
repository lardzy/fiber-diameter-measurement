// DSX-BSW 1.2.4. The public stage wait swallows two errors. Read the
// associated handle before disposing it and require the raw positive result.
using System;
using System.Collections;
using System.Reflection;

namespace DsxDirect
{
    internal sealed partial class MotionVendor
    {
        private static object CommandFrom(object handle)
        {
            if (handle == null) throw new InvalidOperationException("原厂未返回异步手柄");
            var property = handle.GetType().GetProperty("Command",
                BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance);
            if (property == null) throw new MissingMemberException("CommandHandle.Command");
            var cmd = property.GetValue(handle,null);
            if (cmd == null) throw new InvalidOperationException("控制器应答对象缺失");
            return cmd;
        }

        internal static void WaitChecked(object hardware, object handle, string expectedName)
        {
            if (handle == null) throw new InvalidOperationException("未返回设备指令句柄");
            try
            {
                var cmd = CommandFrom(handle);
                string name = (string)Get(cmd,"Name");
                if (String.IsNullOrEmpty(name) || (expectedName != null && name != expectedName))
                    throw new InvalidOperationException("设备返回的指令身份不符：" + name);
                // Async XY requests otherwise default to 4,500,000 ms. This
                // only shortens the wait on this handle, not firmware limits.
                if ((name == "XYG" || name == "FG") && (int)Get(cmd,"Timeout") > 30000)
                    Call(cmd,"set_Timeout",30000);
                Call(hardware, "WaitForAsyncCommandResponse", handle);
                if (!Object.ReferenceEquals(cmd,CommandFrom(handle)) || (bool)Get(cmd,"IsTimeout"))
                    throw new InvalidOperationException(name + " 超时或请求对象已变化");
                var reply = Get(cmd,"ReceiveParameter") as IList;
                if (reply == null || reply.Count != 1 || !"+".Equals(reply[0]))
                    throw new InvalidOperationException(name + " 未获成功应答" +
                        (reply != null && reply.Count > 1 ? " " + Convert.ToString(reply[1]) : ""));
            }
            finally { Call(handle,"Close"); }
        }

        private static void WaitForMove(object hardware, object handle, bool z)
        {
            WaitChecked(hardware,handle,z ? "FG" : "XYG");
        }
    }
}
