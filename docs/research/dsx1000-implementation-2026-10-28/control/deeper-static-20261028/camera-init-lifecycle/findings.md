# CM74 相机初始化、错误回调与退出生命期

2026-10-29。范围限定为 CTRL 版本的托管声明、CM74 原生初始化和退出路径。只读 PE/CLI 与 Ghidra 静态分析；没有加载执行原厂 DLL、连接设备、打开原厂数据库或改动 FDM/collector/r5。

**结论：真实入口、参数宽度和事件错误已闭合；原厂托管初始化包装不能直接成为独立桥接的 ready/清理判据。** event0 同时用于初始化成功和失败，失败携带 error5；托管回调忽略 error 并先唤醒等待器。10 秒超时调用的 Delete 在仍处于 native state2 时会被拒绝，而包装层丢弃该返回值。即使 Delete 被接受，也没有在已读路径中找到等待初始化线程完全退出的屏障。以下是静态路径与尚未验证的交错，不是现场事故复现。

## 文件身份与证据

文件根目录 `/Volumes/LARD/2.中转/OLYMPUS/OLYMPUS/DSX-BSW`。

| 文件 | SHA-256 | 本轮用途 |
| --- | --- | --- |
| `DSX-BSW-CTRL/OlydCamera.dll` | `19a1e1b01cafda823c8daafe11f3b461705157213798f116fd90dc25119a0955` | 完整 CLI 成员、P/Invoke、选定 CIL |
| `DSX-BSW-CTRL/OlymApiDpDefinition64.dll` | `b878d9a9e9dc3687d11914f50d860e9dab84c750e17afb00057b99f87ea73584` | 枚举底层类型与 Constant 表 |
| `DSX-BSW-CTRL/CamDriver64.dll` | `2a5469f216345909be66d8bfe59a9a3ab03f05ba962d075440980336729566d1` | 唯一 native target，x64，ImageBase `0x180000000` |
| `Tools/Maintenance/CamDriver64.dll` | `107ce55cddee33611670bf4a788d3b07f6a2e6e89a490c8f191692cff0c6fd2c` | 仅沿用上一轮身份对照；本轮地址/行为不适用于此文件 |

OlydCamera MVID `2997dfbc-7f87-4767-acae-7de43985991c`，目标框架 `.NETFramework,Version=v4.6.2`。方法 token 仅对上述哈希版本有效。完整托管 Evidence `ev_2c9159fe7c34bdca0a59a738bd17cde905307bd773f6508e0ba745b20db8d682`；P/Invoke `ev_0f1f7a2b33802ee2152b6c124bd2858278a18bb61e4de8409aa4f5a36f6bb9a5`；正确枚举程序集 `ev_c5dd1148f394a45e37ac6aa2372ccc15297ebdd4e40d82195a5706d865cd7155`。

## 外部调用的精确边界

下表将枚举显示成其实际底层 `int32`，`IntPtr` 在该 x64 进程中为 64 位。它是从原始声明和 native 分派得出的 ABI 记录，不是可直接运行的桥接代码。

| 原厂托管方法/token | 返回值 | 按声明顺序的参数 | native 分派 |
| --- | --- | --- | --- |
| `CAM_CreateCameraEx` / `0x060001e8` | IntPtr | `[LPStr] StringBuilder pszCameraId`, int32 bSynchronized | `0x1800ac0f0` 设置第三参数 0，尾跳 factory `0x1800a96c0` |
| `CAM_DeleteCameraEx` / `0x060001e9` | int32 | IntPtr pCameraObject, int32 bSynchronized | `0x1800ac1a0` → vtable `+0x10` → CM74 `0x180116ed0` |
| `CAM_InitCameraEx` / `0x060001ed` | int32 | IntPtr pCameraObject, int32 bSynchronized, IntPtr pParam | `0x1800b5860` → vtable `+0x28` → `0x18011efe0` |
| `CAM_RegisterCallbackEx` / `0x060001ef` | int32 | IntPtr pCameraObject, IntPtr pFunction, IntPtr pUser | `0x1800b83c0` → vtable `+0x38` |

以上 `ImplMap.mapping_flags=0x0100`，scope 为 `CamDriver64.dll`，calling convention 为 **Winapi**，CharSet 未指定，SetLastError=false。不能把它们写成 C# 默认 `bool` 或按 DLL 名猜 Cdecl。Create 的真实 import name 是 **CAM_CreateCameraEx**；上轮 Ex2 与它通向同一 factory，但这次补证了实际托管调用的 Ex 分支。Ghidra 把若干尾跳导出显示为 `void`，不能用这一推断覆盖 CLI 返回类型和寄存器尾跳事实。

Create 首参 LPStr 不是由 CharSet 推测：Param row641/token `0x08000281` 有 HasFieldMarshal，FieldMarshal parent coded1283 指向该参数，blob index4613 的有效载荷为 `14`（LPStr）。`typeref-param-projection.json` 保留原始行偏移、参数名、类型解析和 blob；`project_evidence.py` 从匹配哈希的原文件重算。嵌套类型 ResolutionScope tag3 是 TypeRef，追到 `ApiDpEnum` 的 AssemblyRef4 `OlymApiDpDefinition64`；不是把 coded integer 当 token 或程序集索引。

回调 `_dgtDpCameraCallBack.Invoke 0x060001dd` 为：

```text
void callback(IntPtr pCameraObject, int32 emId,
              IntPtr wParam, IntPtr lParam, int32 emError, IntPtr pUser)
```

四类相关枚举的 `value__` 均为 i4。原程序集的完整 attribute inventory 未见 `UnmanagedFunctionPointerAttribute`；本报告不凭不存在的显式特性再指定另一套回调约定。native x64 实际调用保存第五参数 error，第六参数 user。Constant 表独立解码确认：`kCAM_INITCAMERAEX=0`、`kCAM_NO_ERROR=0`、`kCAM_API_CALLED_IN_INVALID_STATE=4`、`kCAM_API_LIB_INITIALIZE_ERROR=5`、`kCAM_WRONG_SYNCHRONIZED_MODE=7`、`kCAM_TRUE=1`。

Create 自身也不是被动盘点：factory 选中 CM74 后的 `InitializeCamera 0x180120ff0` 创建 communicator 并打开/查询设备。不能为了“仅看能不能创建”把它加入默认观察页。

导出证据：Create `ev_df4d0f7f61f6be1160fd37a9c03effdf8cf61d6c59d402b1218ad5871c2dad59`，Init `ev_ae00cef029c27b8d8b3f7a300be3d44bc0d8f4a372083a6d13a138f31216373a`，Delete `ev_4f471e87de77c4c9e4f767ee65fa5fb0e91f32da3adedd12f8ffbced9fcc63df`，Register `ev_1839d071476283d7449711d90f9db566b662485c66c94fa0fafc000b1cca37d8`；创建期 communicator `ev_c665fc55bd328a1aec25cdd35f40818068257cfd356c578155b8c381e8062aaf`。

## 初始化：接受、事件、返回和 ready 是四个时点

1. 原厂先创建图像缓冲和相机对象、保存 callback 委托到字段并注册，再调用 Init。上轮已证 `SupInitializeCamera` 传 `sync=0,pParam=(IntPtr)1`，不是未知大结构。见 [输入与缓冲报告](../camera-host-inputs/findings.md)。
2. `InitCamera 0x18011efe0` 仅允许 state1/3，拒绝 sync1，要求 callback 非空；置 state2，创建内部缓冲/事件。旧接收线程存在时发送 WM_QUIT 并无限等待退出。旧初始化线程 handle `camera+0x200` 存在时只 CloseHandle，没有同段 Wait。
3. 启动接收线程（handle `camera+0x208`）、启动 `InitializeCameraParamThread 0x1801212d0`（handle `camera+0x200`）；**返回1表示线程已启动**。
4. initworker 调用 CM74 vtable `+0x8f0` → `InitCameraParam 0x180002d10`。此函数读取设备状态、按 DP74/DefaultEepromOn 选择 `0x1008` 或 `0x1014` 并以 10000 ms 等待该命令，随后要求硬件状态2并写配置、读取 EEPROM、传输 shading 数据等。它含多个设备操作，不能推导“整体最多10秒”。
5. 返回1 → `ProcInitCallback(camera,0)`；返回非1 → `ProcInitCallback(camera,5)`。后者持 `camera+0x148` 锁，仅在 state2 下处理：清 LastError 为0、error group 为1000；成功置 state3或8，失败置 state1；**然后**调用 `callback(camera,0,0,0,error,user)`，回调返回后才释放该锁。
6. 成功 initworker 在 callback 返回后才重新建立 MonitorErrorTimeInterval timer，然后记录 End、结束线程。因此 event0 到达、event0 回调返回和初始化线程退出并非同一时点。
7. 托管 `_OnInitializedCallbackProcess 0x060001cf` 先 `GetSyncEvent(emId).Set()`，再设置 DPController/Camera/AE 状态，**没有读取 emError**。`_DplibCamInitCamera 0x06000158` 的 WaitOne 只依据是否被唤醒返回1；错误事件也可以唤醒它。该路径清过 LastError，事后查询错误不能恢复被丢弃的 event0 error5。

证据：原 Init 主函数 `ev_55c9fb1c91e99e0fdfbd641120016e2ce232e36cdbd925717cc383c2f0e827ca` 复用 [上轮完整函数](../camera-native/functions/0x18011efe0.txt)；worker `ev_d97530959db87ec2ecbb9fbdadf9d7ebf417bd98a51e84d915bca05d2d2572c6`；CM74 参数 `ev_6d55938b6cebe63354f3b38eb38226807c6b28e5e0847cfe91a344fc64bac047`；callback `ev_04d960615f266d868e6bc844bc6950c0736d9b0c5a7a3bd5dc45183f65b4195b`。CM74 vtable 和 worker 槽的源字节也已与原 PE 再核对。

## 超时与 Delete：被拒绝后仍可能到达回调

托管 `_DplibCamInitCamera` 在 `WaitOne(10000,false)` 返回 false 后调用 `DplibCamDeleteCamera`，紧接 `pop` 丢弃结果，再返回0。后者调用 native Delete(sync=1)；失败时保留 `_pCameraObject`，只有成功才清指针和 enabled 标志。

native Delete 的 CheckFuncEnable(functionID0) 状态表允许 **1、3、10**，不允许 **2** 或8；Init(functionID3) 允许1、3。函数表地址 `0x18025cb10`，每行48字节，包含 functionID 和11个状态项；原表、独立 PE 字节比对和投影见 `decoded-state-rows.json` / `projection-check.json`。这里的数值是 native 状态，不是托管 UI 状态。

因此存在一条完全可见的条件链：**10秒到时仍是 state2 → Delete 拒绝并设置 error4 → 包装层忽略拒绝 → 对象、初始化线程和注册回调仍未被该调用释放 → 晚到 event0 仍可能进入。** 这不意味着每次超时都会如此；如果超时竞争期间状态已变化，会走其他分支。不能一律把超时显示为“相机已停止/已断开”。

Delete 被允许时的顺序为：kill monitor timer → 向接收线程发 WM_QUIT 并无限 Wait/Close → 可选操作 → 查询/停止硬件 → communicator Finalize/析构 → close内部事件 → 删除内部处理对象和缓冲 → state1 → 返回1。外层 Delete 只有收到1才调用 scalar deleting destructor 并释放相机对象；中途设备操作失败可能返回0，不能统一称为全清理成功。

**已有实质等待，不可描述为“只发命令”：** communicator `CCommunicationMALPCI::Finalize 0x1801318c0` SetEvent 后分别等待自己的 `+0xb0/+0xb8` 线程，并关闭驱动与模块。caller 汇编 `0x180117050` 把 `camera+8` 传入 RCX；这些 offset 属于 communicator，不能误认为相机 `+0x200` 初始化线程。已读 Delete/基类析构内未见等待该初始化线程或取得 callback lock `camera+0x148` 的统一屏障。

静态交错未排除：成功 event0 之前 native state 已变3；托管等待线程又在 callback 尚未返回时被 Set 唤醒，此时 Delete 可能被允许。callback 仍持锁且 initworker 后续仍使用 camera 写监控 timer。**不能据此直接宣称现场发生了 use-after-free；可以据此拒绝将 event0/idle/Delete返回单独当作所有初始化活动都结束的证明。**

Delete `ev_0991bafdcdc07ac433f876c1e17cf299e000c9ff2897b5481bee9711a2fac8c4`；状态表 `ev_0b4ac5559e726144aee81bdeb501075d5ffb12181663abf50e008001d5cfcc56`；communicator Finalize `ev_a3e35b6d596e5953262207f4ea0202c72e0f7deeedaddd62cc6165947f1e3163`；基类析构 `ev_4f95f155df28c2b18fb3db784221df34f4303e374b476b87b322034231be41f8`。

## 委托、缓冲和桥接设计约束

- `InitInstance 0x060001c5` 把 `_CallbackCamera` 委托保存在 `_dgtCallbackCamera` 字段。仅拿到 function pointer 后让宿主/委托被回收，不等同于原厂的所有权方式。
- `DPController.Dispose(bool) 0x060001cc` 只在 Monitor 锁内设置 `_bDisposed=true`。公开 Dispose 和 Finalize 调用它；该方法没有 native Delete、回调注销或线程等待。不能把 `using`/GC Finalize 视为驱动清理屏障。
- 成功 Delete 的 `0x180123100` 删除内部处理对象，`0x180123080` 释放内部 pool/raw buffers，`0x1801138a0` 关闭内部事件。它们不是上游 ImageManager 的所有 app buffer；没有证明“native Delete 负责释放全部托管/应用图像”。
- 相机对象、注册委托、user context、外部 app buffer 必须有明确宿主持有者，跨在途调用和晚到 callback 保持有效。初始化超时或 Delete失败时，不能清空这些所有权记录后自动重建/重试。暂时隔离为 unknown，停止新任务，记录原返回码与之后的回调。
- event0 必须保存 error、entry/exit、宿主请求身份和线程信息。只接受 error0 作为成功候选；还需完成已定义的配置/状态核对，不能把托管“WaitOne=true”映射成 ready。
- 不在原生 callback 内执行 Delete、下一次运动或下一次拍照。callback 持原生锁，Delete 包含无限等待，且本轮没有闭合递归调用安全性。由独立串行控制线程在回调返回后处理后续步骤；回调返回仍不自动证明 initworker 退出。
- 若要实现初始化取消/可靠重建，还缺少受支持的退出/排空机制或经过实机证明的宿主顺序。增加固定延时不能填补此证据缺口。隔离进程便于观测未知状态，但强杀/自动重启是否恢复硬件不是本轮已证结论。

内部处理/缓冲证据：`ev_8f57fec7e4c18473293327f8138e90bdca15d1f97b3416305ada40192bf61005`、`ev_f6cb2a8534a227c3c66d2aee56db9a1de4fdcff03d29556640be61b66391107f`、`ev_915e4a4b5684dbeeb19fa8fab6cc89f4d6958f7b97bb8b4bbd6a1e00ffd48f6e`。应用图像尺寸/分配合同仍以 [上一轮输入报告](../camera-host-inputs/findings.md) 为准，单帧复制/取消合同见 [相机原生报告](../camera-native/findings.md)。

## 收束与复核

本轮核对并单独保留16份 native function dossier，并保留托管完整成员、边界、类型和选定 CIL。`function-index.json` 逐项列 evidence ID；`functions/` 为同份原始 Evidence 的可读投影。`camera-init-evidence.json.gz` 含74 records，含继承证据；`camera-init-snapshot.json.gz` 含51 primitive entries、67个与 native target 相关的 records、0 workflow entries。7个托管记录保留在 bundle 中，不属于 native snapshot；两者 record ID 的包含关系已复核。不是74项独立新发现，也没有可执行原厂二进制打包。

`project_evidence.py` 只读原文件与证据，已复核3个文件哈希、15个选定方法 IL 哈希、3段 native 表/槽字节，并重建 ABI/枚举常量/状态行；结果见 `projection-check.json`。这些检查证明静态投影一致，不能替代 Win10 1909 或设备测试。首轮误选另一程序集查枚举返回 unmatched 的 Evidence 留作探索记录，正确类型来自上述 OlymApiDpDefinition64，不据空结果推断类型不存在。

首次关闭 Ghidra 时工具报告 macOS process ownership token `sysctl_errno_22`、cleanup未确认；snapshot 已写入。只读 `ps` 核对该 PID 不存在后重试 close，最终 `binary_session` 为 `open:false, cleanup_pending:false`，见 `session-lifecycle.json` 与 `session-cleanup-retry.json`。没有强杀或重开目标。

未证边界：MALPCI/内核驱动内部行为、设备上初始化实际耗时、初始化期间通信错误的可恢复性、原厂上游是否另有调度屏障、callback/worker退出的现场时序、动态版本加载选择及设备独占方式。下一步仍需把本报告的输入核对和 callback 错误记录加入受控验证设计；不能据本轮静态证据直接启用自动扫描。
