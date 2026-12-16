# 位置查询、迟到回复与停止终结：定向静态补证

2026-10-28。本轮使用已保存的完整 REA 成员证据和原来解析出的 CIL。原 `/Volumes/LARD/2.中转/OLYMPUS` 未挂载，**没有重新核验原程序集字节**。REA `inspect_analysis_view` 成功认证六份历史 Evidence 并生成新摘要投影；没有打开或切换 native 目标、没有 CLR 加载、原厂执行、设备连接或产品修改。结论适用于记录 SHA 对应构建，不是本次实机观察。

## 新结论

1. **两级 FIFO 只保证发送顺序，不保证单在途。** 硬件发送线程把命令交给端口队列；端口发送线程登记后 `WriteLine`，随即处理下一项，不等待上一项回复。同名并发只写 warning，继续入队。
2. **底层按“固定设备索引＋命令名”匹配，没有逐请求 wire ID。** 同名命令按 FIFO 取第一条未 Dispose 对象。超时 Dispose 不从匹配表移除；旧回复迟到时可能跳过旧对象而满足新对象。`FP?` / `XYP?` 直接查询比 UI 缓存更明确，但不能在超时后的新一轮请求中无条件当作 fresh barrier。
3. **查询返回和 DAO 通知是分开的线程路径。** 回复先写命令参数并 SetResponse；`NFP`/`NXYP` 则用 delegate BeginInvoke 排到异步回调。旧通知可能在新查询写 DAO 后执行，覆盖共享缓存。直接返回值本身不会被这条 DAO 回调改写，但随后读取 DAO/UI 不能保证还是同一次查询结果。
4. **原厂 busy/idle 和高层方法返回不能单独区分到达、停止或失败。** XY 底层会忽略两个错误码；部分 Z 工作流 catch 后通过错误事件报告，finally 仍设置 IDLE。停止任务等待的是独立 FSTP handle；它不自动查询位置，也不证明旧移动请求、所有通知及曝光都已结束。

因此可设计的候选仍是：在已证明干净、独占的控制世代内，等待具体 move 对象的回复并保留终止类别，再发独立硬件查询，直接保存其返回值和自有序号。**一旦发生超时、失联或未知终止，不能原样在同一匹配表上自动重发同名查询并继续扫描。** 如何重新建立无旧在途/迟到回复的干净世代仍须实机和实际初始化/退出链证明；固定延时、连续几次相等回读或仅断开上层 RDK socket都不能补上这一证明。

## 证据身份

以下简称用于后文。完整历史 Evidence、认证摘要和选定 CIL 已保存；`retained-manifest.json` 含每个选定方法的 token、原 IL SHA-256、完整 anchors 的 canonical JSON SHA-256。token 只能在对应文件 SHA/MVID 下解释。

| 简称 / 文件 | 文件 SHA-256 | 历史 REA Evidence ID |
|---|---|---|
| P / OlydPort.dll | `5f1c56f28a6f5c6a0ca5a0dc1918133bc4404b13fd5aa186fa909ed9e9ce804b` | `ev_d193d31052eeead1ce4148d5861e465877578ddc558080699b2be969c4770040` |
| D / OlydDevice.dll | `5e1da5ce793f71258b95fd06f3960e1376841403acfe5e7b6f6753fde8a7183d` | `ev_c66f21c1077a53c53582e76d6e5227554440c9c3e2d311a0e8d689d59491cb0b` |
| Z / OlydMicroscope.dll | `f3d42e588a5ea19570db681ec1886b05da8e7a69d858ff04d6698d58a654d810` | `ev_cd772ef6ffceef23ce1f6c17757bac986e7fd8d56df2539e0c994aac8a9e1b0a` |
| XY / OlydStage.dll | `2b81ecb535e5e9f8b96b2dfdf7e871a2a9310ffbf3d59e36fdb8300130ff6194` | `ev_8a1d2a1a382d16fb79f914c50837e789cf8fa654e8ed058ee30020fa68e67ebe` |
| WZ / OlybMicroscopeDomain.dll | `7f443e9916c0f1a5230a0093f73a68dddd546ee369e72779619a9b7042df2f9e` | `ev_3a11f4f672b22c536ff4a0b883514fbf5e6f5de8288ae07abde4955e5183cc74` |
| WXY / OlybStageDomain.dll | `2c8091cb74dd3b20ff14363d8810b739c0d972008ec6fc7b7560d659c150e0ff` | `ev_f358e75a4fb3a68e478952f023c231ddf2bebe9ebd8428237e2a7d4906ae8f4c` |

当前认证投影分别为 P `ev_f47cb251304fc8ad50d75cb2bfb1858b6ead72ee3c02a6fb1699aec47babbc6e`、D `ev_c071d985d20cd2baea3bdfd217e41f4b012556dc5bcf8d283a6429dd8f168274`、Z `ev_09a51b7ea80ffd78547b05f6d3a39136f93d450632638d3c00e4e13a37ca796f`、XY `ev_c24d212667b22546bbd4277b4e2d9eb6a44259880ee0bc7525dfad5bc2b25ebf`、WZ `ev_466178b6ebb9925dcd0af482160ab3856d022c2106c5b15f72b4d664ccd6d833`、WXY `ev_5c49214854362b495a9819768b99012b26eeb7034ab1b9e366d745e9dd51d31a`。认证历史记录不等于重新读取原文件。

## 最小迟到回复错配路径

以 `FP?` 为例，Q1/Q2 是分析者赋予的本地身份，**不在原厂线协议中传输**。

| 步骤 | 已证代码位置（十六进制 IL offset） | 结果 |
|---|---|---|
| Q1 创建、入队 | Z `06000084:001f–0032`；D `06000022:0000–003a` | CreateQueryCommand("FP?")；设置硬件固定 Index、timeout，硬件队列 Put，返回 CommandHandle |
| Q1 登记并发送 | D `06000026:0009–002c`；P `06000075:0000–000e`、`0600007b:001f–0034` | 两级队列；先 SendCommandTable.AddCommand，再 WriteLine |
| Q1 超时 | P `06000029:001c–0031`；D `06000023:001f–005e` | WaitOne(timeout)未满足，置 IsTimeout；调用方抛 CommandTimeoutException |
| Q1 Dispose | D `06000021:0015–001b` finally → `0600002e:0000–000d`；P `06000027`→`0600002b` | 关闭事件、清空参数、置 disposed；**无 table remove** |
| Q2 同名登记发送 | P `06000034:0011–003b` | 发现同名已有项只记 warning，仍 Enqueue Q2；表为 `[Q1(disposed), Q2]` |
| Q1 的旧数值回复迟到 | P `0600007c:016c–0187`、`06000037:0027–0035` | 根据响应命令及参数类型构造 query key，SearchCommand取同名队列 |
| 跳过 Q1，返回 Q2 | P `06000035:0015–004c` | Dequeue Q1；IsDisposed真，循环；Dequeue Q2，IsDisposed假，返回 |
| 旧参数满足 Q2 | P `0600007c:0192–01a1`；`06000028:0000–000c` | AddRange旧值到Q2.ReceiveParameter，SetResponse；Q2未超时，正常返回旧位置 |

关键核对：P `0600001f` 的 SendCommand 仅 `Index + Name`；P `0600002a` 把参数拼成文本，没有 sequence。索引由 D `06000022:0001–0007` 取固定 `_strCommonIndex`，并非每次增长的请求 ID。P `06000035` 看的是 `IsDisposed`，不是对响应携带的请求号进行比较。

`SendCommandTable.SearchCommand` 在本程序集的调用点只有接收处理和 WriteLine 失败清理。`CommandHandle.Close`、`ASendCommand.Dispose`、超时路径均没有删表调用。Monitor 保护 FIFO/Dictionary 的读写；反例的全部步骤可以严格顺序执行，不依赖数据竞争，故这些锁不能阻断。发送线程没有 WaitForResponse，多个等待者可以同时在途。反例前提是 Q1 已经实际写出、旧回复在 Q2 登记后到达；它不是声称所有超时都会错配。

如果旧回复在 Q2 登记前已经被消费并丢弃，则这个具体反例不成立；软件没有给外部调用者“旧回复已全部排空”的可识别证明。重复/乱序设备回复、上层后台轮询以及重新打开串口对残留缓冲的影响仍须实机核实。

## 直接查询与 DAO 的顺序边界

正常未受旧回复污染的查询链明确存在：

- Z `06000084`：SendQuery的字符串结果存局部变量，再 Int32.Parse 和 pulse→nm 后直接返回；不是读取 UI 缓存。
- XY `0600005f`：SendQuery("XYP?",5000)，要求两个参数，分别转换后写 `out x/y`。
- WZ `06000156:0020–0030`：等待 GetZPosition(1500) 返回，随后 set_CurrentPoint 和 DAO.Update。
- WXY `0600005a:0036–0105`：等待 GetCoodinates，转换 hard→soft，值变化才写 CurrentHard/SoftCoordinate 并 Update；相等时没有新的 DAO 更新事件。

查询回复 P `0600007c:0192–01a1` 写结果并 SetResponse，唤醒等待线程。通知则在 `01c6–0202` 构造独立 NotifyCommand、填参数、调用 **BeginInvoke**；没有等待该通知执行完毕再接收下一行。P `0600002f` 每次新建 NotifyCommand，反例不是复用同一个通知参数对象引起的。

Z 通知名为 `NFP`（Z `06000089:0000–0038`），通过同步 Moved.Invoke 进入 WZ `06000159`，后者无generation比较地写 CurrentPoint。XY通知为 `NXYP`（XY `06000071`），WXY `0600007b` 比较整数 µm 格，必要时更新 DAO，也没有消息时间/序号检查。

因此存在另一种允许的调度：旧 NFP 到达→BeginInvoke尚未运行→新 FP?回复返回200→查询任务写DAO=200→旧回调运行写DAO=100。串口接收顺序仍正确，最终DAO却回退；DAO内部互斥也只能串行化写入，不能生成缺失的因果序号。**本次查询保存的局部返回值仍是200**。建议未来桥接保存 `(controller_epoch, query_id, receive_time, direct_raw_position)`，单独记录通知/UI缓存作为观察，不把后者替换成已经确认的直接返回值。

## 正常到达、停止和限位应分开保存

- Z硬件 override（Z `06000004`）对非零 request result抛 MicroscopeHardwareException，能保留原始终止码；但高层 WZ `MoveAbsolutely 0600015e:003f–006d` catch 后通知错误事件或写warning，再返回，finally `0071–0080` 设置IDLE。IDLE是工作流状态，不是位置验证。
- `IsErrorForZHardwareException 06000162` 含停止、近/远限位、RDK状态与系统状态39的条件分支。日志中“RDK does not handle this as an error”只是字符串，不能覆盖实际返回分支。原有 `_MoveZPitch 0600008a` 的 ErrorType7/8确实会分别写停止/近限位日志后返回；精细栈不能仅凭下一层被调度判定既定Z已到达。
- XY `AStageHardware 06000004` 将错误码 `0x01100133`（原错误表：命令停止，ErrorType10）及 `0x013F0110` 转成0；因此高层正常返回可丢失“曾被停止”的区别。其他非忽略硬件错误仍抛异常。见此前 [错误码补证](../../xy-ignored-error-cil.txt) 与 [主控制报告](../../findings.md)。
- WXY `MoveRelatively 06000066` 和 MoveAbsolutely 的 finally都会恢复STAGE_IDLE；其中即使发生异常也执行。单看该状态不能判定完整执行成功。
- WZ `MoveZStopTask 0600014f` 对旧连续移动wait handle最多等待500ms并丢弃WaitOne布尔结果，再 `StopZAsync(5000)` 保存独立 `_zStopCommandHandle`。`WaitMoveZStopResponseTask/WaitZStopResponseTask 06000150/151` 等待该FSTP handle后清GUI/CSL移动标志，finally关闭该handle。**这两个任务没有 FP? 查询，也没有把原移动handle和停止handle合为一个到位结果。**
- `WaitForMoveZContinously 06000161` 捕获错误后，finally仍Set `_zMovedEvent`；这表示本次等待流程结束，并不独自证明目标到达。
- FSTP/XYSTP也走普通发送队列，没有优先队列。因为发送线程本身不等待移动回复，停止可以在移动回复未到时写出；但队列拥塞、设备接收时机、停止回复的机械语义及恢复接管时限仍未实测。

软件同步返回只能证明匹配到了满足其解析规则的回复；厂商日志称“stopped successfully”也不是本轮观察到机械停止。需要现场建立：原移动请求的终止类别、停止命令应答、后续可信查询、实际图像稳定四者的关系。取消后的采集任务不能用“连接已关闭”或“IDLE”自动升级成 stopped/arrived。

## 可复核产物与未证边界

- [选定方法及身份](retained-manifest.json)：84个方法，保留异常区、IL offset、原IL SHA与anchors SHA。`switch` anchors只保存项数，表目标没有重新恢复；涉及7/8分支采用之前已从原字节解析的 `fine-z-and-query-cil.txt`，不从条目顺序猜目标。
- [迟到回复的逐段锚点](late-reply-path.json)：保存九段关键路径的精确 token、IL offset、选定 anchors SHA 及相关调用边，可与完整历史 Evidence 逐项核对。
- `*-retained-cil.txt`：由完整历史anchors生成，所有选中方法 `truncated_instructions=0`、decoded count与anchors数一致。
- `*-evidence.json.gz`：六份完整历史 Evidence 记录；由[提取脚本](extract_retained.py)从原研究归档复现。运行 `python3 extract_retained.py` 只读取历史 JSON 并生成投影；添加 `--materialize-json` 可生成供 REA evidence-file 读取的未压缩记录，不读取或执行原程序集。
- `*-authenticated-view.json`：六份由REA认证的历史摘要，明确原文件身份与覆盖边界。
- [调度反例模型](response_match_model.py)及[结果](response-match-model-results.json)：6个确定性案例覆盖正常配对、FP?/XYP?迟到错配、旧回复先排空、不同命令键不匹配和通知回退。只执行分析者写的模型，没有执行厂商代码；模型结果证明逻辑反例可表达，不证明它已在设备发生。
- [文件校验表](SHA256SUMS.txt)覆盖本目录报告、记录、投影和分析脚本；[本轮复核结果](verification.json)记录投影再生成的一致性、84个方法的完整性及模型六项结果。

本轮关闭的是“队列会不会等待上一条”“怎样匹配回复”“超时Close会不会删除请求”“通知是否同步到DAO”这些软件边界。仍未关闭：本机可用控制实例及所有后台访问者的独占管理、固件回复/停止的机械含义、跨超时/重启的残留清除契约、设备位置与曝光对应关系。r4的真实自动采集状态不因这份静态分析而改变。
