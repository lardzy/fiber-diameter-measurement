# DSX1000 直连控制器与运动边界（r1 历史记录）

> 当前实现和现场验证进展见 [r5 验证记录](dsx_direct_r5.md)。下文保留旧版设计与测试背景。

当前 r2 版本的能力与实机验证范围见[机械初始化](dsx_direct_mechanical.md)和[试采验证记录](dsx_direct_r2.md)。下文保留 r1 实现时的判断。

本版适配 2026-10-27 记录的 Windows x64 安装。两种启动入口都能尝试建立新的控制器通信、识别组件、查询硬件位置和设置同轴光。**尚未在设备上运行，暂未启用实机回零、XY 移动、Z 调焦和扫描。** 设备通信成功后仍需分别判断机械、相机和曝光状态。

## 接入与退出

1. 离线检查核对原厂控制目录下九个托管库的 SHA-256。构造对象不打开端口。操作者发起初始化后，宿主检查独占条件，再调用原厂 `PortConfig.ReadPortConfigFile`。只接受串行配置，不枚举其他端口，不写入配置文件。原厂函数在文件缺失时可能返回内置默认配置。
2. 使用同一份配置创建 `DeviceControllerParam`，调用 `CreateDeviceController`，订阅异常事件，再依次调用 `InitInstance` 和 `PortInitInstance`。仅接受无错误应答 `E00000000` 和已记录的 `D2 / DSX10-TF / DSX10-MTS / DSX10-SZH` 组合。冷启动和接管均会重新识别设备，均不继承上次进程的机械就绪标志。
3. `SsuStage.GetCoodinates` 和 `ZDrive.GetZPosition` 分别直接查询 XY 和 Z。硬件上报单位为纳米，向工作台返回微米。XY 的一个脉冲为 0.3125 µm，返回值按整数纳米取整，恰好半纳米时向远离零的方向舍入。Z 为非负硬件绝对值，步距 0.01 µm。原厂界面可能显示负 Z，不能把显示坐标直接送给硬件。两个查询有时间差，读数不能证明轴已停稳。
4. 只有显式操作同轴光时才调用 `HomocentricLight.AsyncSetBrightness`。百分比对应原厂指令范围 0 至 42352，等待原厂异步句柄应答。原厂通知沿用暂存值，无法据此确认原亮度或实测照度。未操作时不动灯。本会话主动调亮且通信无异常时，正常退出发出关灯指令。最后指令结果未知或关闭失败时明确提示现场核实。
5. 释放顺序为控制器端口、相机、控制器实例。部分启动失败也按已尝试的阶段做清理。同一对象不可重复初始化。超时、控制器异常回调或无效读数会阻止原连接继续采集。原厂按命令名匹配的等待队列允许迟到应答被下一次同名请求取走，因此不得在原连接自动重试。

## 机械初始化缺少的条件

| 原厂流程或方法 | 实际依赖 |
|---|---|
| `InitializeMicroscopeHardwareTask` | 根据 `SystemVariationMaster.HeadID`、`FrameID` 和 `SystemConfiguration.SelectedManualStage` 选择需要初始化的单元。识别到型号无法单独确定初始化分支。 |
| `InitializeStageTask`、`SetStageSoftwareLimitTask`、`SetStageSpeedParamTask` | 原厂分开处理回调、台面限位和速度。限位来自所选 `StageID` 对应的 `StageMaster`。 |
| `InitializeZNearLimitTask` | 根据 `EnableNearLimit` 选择 `ZDriveInfo.NearLimitPoint` 或 `FrameMaster.MoveRange`。已找到写入限位的调用，缺少当前生效上下限的独立核验。 |
| 机械到位与停止 | 需要当前连接下可验证的归位及坐标关系、有效速度档、限位、运动终态和停稳依据。控制器无错误、异步请求返回、上层 IDLE 或重复读数相等均无法单独证明这些条件。 |

[原厂接口适配](../native/dsx_direct/MotionVendor.cs) 已绑定 XY/Z 绝对运动和分别停止的调用。实机适配器没有可验证的行程对象，`CanMove`、`CanVerifyStop` 均为假。界面参数、扫描计划和离线模板都不能打开运动权限。此时停止仅取消会话后续操作，不会向设备发送猜测的停止指令，也不能报告机械已停。

[调度层](../native/dsx_direct/MotionDevice.cs) 在测试替身提供完整行程对象时检查起止位置、脉冲网格、坐标变换和停稳状态，分开执行 XY 与 Z，等待原厂请求后逐轴复查。等待期间允许另一线程针对在途轴请求停止。停止后本连接不再接收新的动作。

## 显式导出的本地诊断

实机模式导出时，[模板提取器](../src/fdm/dsx/direct_inputs.py) 只读取已知安装目录 `Tools/MicroscopeDBTool` 中指定名称、路径和 SHA-256 的出厂模板，每个源文件上限 64 KiB，总读取预算 320 KiB。不连接 DB2，不运行原厂工具，不导出账号、授权、通信配置、业务记录或整份 SQL 文件。目录缺失、版本不符或内容不全时，`motion/manifest.json` 说明可用范围。

- `motion/templates/` 包含匹配的机架、镜头、台面、机型组合、Z 移动及速度出厂表，`motion/columns.json` 仅记录对应字段名。
- `motion/initialization.json` 仅包含应用 4 的场景 3、19、20、21、22、23、40 及其引用的工作流、任务、目标方法、同步关系和常量。
- 实际设备配置可能由运行中的 DB2 决定。报告中的 `complete` 仅表示模板提取完成，`live_limits_verified` 始终为假。

## 核对依据与测试

- [端口、场景选择与退出顺序](research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028/startup-restored/findings.md) 和 [原厂初始化入口](research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028/startup-restored/OlyuDomainController.Initialize.selected.cil.txt)。
- [位置查询、迟到应答与停止语义](research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028/position/findings.md)。同目录的 `z-workflow-evidence.json.gz` 方法 0x06000114、0x0600013f 和 `xy-workflow-evidence.json.gz` 方法 0x06000036、0x06000038、0x0600005e 记录机械工作流。照明范围见 `z-device-evidence.json.gz` 方法 0x06000058，通知缓存见 0x06000041。
- [Python 接口核对](../tests/test_dsx_direct_motion.py) 与 [报告提取回归](../tests/test_dsx_direct_inputs.py) 仅读取静态记录和测试数据。[C# 状态机自测](../native/dsx_direct/tests/MotionTests.cs) 使用测试替身，覆盖断连、到位偏差、独立停止、照明及异常退出。以上均未连接实机。
