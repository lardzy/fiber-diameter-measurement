# CM74 相机原生单帧、停止与回调边界

2026-10-28。本轮只读分析已恢复挂载的原始 DLL；没有运行原厂程序、打开设备或修改 FDM/r4。Ghidra 12.1.4 在 Java 修复后静态导入，完整证据与可重用 snapshot 已在关闭 native session 前导出。

**结论：CM74 的普通单帧路径确实发起新的静态图采集，经过中断等待、DMA 读取和应用缓冲写入后才回调。原生停止也确实有等待，不能再从托管层未见等待推出驱动无屏障。但停止拒绝、完成竞态、超时和消息队列边界使 `Stop` 返回不能统一解释为“所有旧回调已排空，可以立即下一层”。** 这些新事实推进的是独占、串行、无异常路径及桥接设计，仍未证明实机到位—新帧—完整 Z 栈。

## 文件与适用对象

| 文件 | 大小 | SHA-256 |
| --- | ---: | --- |
| `DSX-BSW-CTRL/CamDriver64.dll`（本轮唯一 native target） | 3476992 | `2a5469f216345909be66d8bfe59a9a3ab03f05ba962d075440980336729566d1` |
| `Tools/Maintenance/CamDriver64.dll`（仅静态身份/导出目录核对） | 3464704 | `107ce55cddee33611670bf4a788d3b07f6a2e6e89a490c8f191692cff0c6fd2c` |

原件根目录 `/Volumes/LARD/2.中转/OLYMPUS/OLYMPUS/DSX-BSW`，PE x64、ImageBase `0x180000000`。两个文件导出数都为 1714，但函数地址不同，不能混用。参见 [PE 身份与导出表](pe-identities-exports.json)。现场二维样本 SHA `62f216e09c08ffaf93cbd06c2dede60e9bb40b6429961e4e1b551b7bb680b786` 的 `CameraName=CM74` 见 [既有方向/标定研究](../../../calibration/vendor-xy-direction-review.md)；这是选择本分支的现场依据，不是本轮重新采集。

`CAM_CreateCameraEx2` → factory `0x1800a96c0` 检查 `CM74:` → constructor `0x180001090` → 基类 constructor `0x180111ab0`，最后安装 **CCameraCM74 vtable `0x18016c568`**。实际三个虚函数继承 DP74 家族实现：

| 外部入口 | 导出 VA | vtable 偏移 | CM74 实际函数 |
| --- | --- | --- | --- |
| `CAM_LV_StopMovieEx` | `0x1800b7190` | `+0x3c8` | `0x18012def0`，日志标识 `CCameraDP74::StopLVMovie` |
| `CAM_SIA_CaptureEx` | `0x1800b85d0` | `+0x4f0` | `0x180113110`，`CCameraDP74::CaptureSIA` |
| `CAM_SIA_StopEx` | `0x1800ba500` | `+0x4f8` | `0x18012e2e0`，`CCameraDP74::StopSIA` |

证据：factory `ev_b15af314c1c8ed2f1a1b11d969814af9af05c6150528d589242304888ba66a96`；CM74 constructor `ev_1676a98fad5bc540d6686e138fa18e85504bf2c8d6490d857b83b3758708da21`；vtable 字节 `ev_8da819a1609a32fe63d658b2c94b04c2196b914e4b6e420bfff777375b3d7170`。开始检索时读到的通用 `CCameraDP::CaptureSIA/StopSIA` 不适用于这三个 CM74 槽，已保留但不用于以下结论。

## 普通单帧成功链

限定：非 HDR、非像素移位分支；若开启累积，单个应用请求仍可能需要多个硬件帧。本轮没有把“一次 SHOT”解释为“一次曝光”，没有把原厂处理后的彩色图解释为 Bayer 原始数据。

1. `CaptureSIA(0, appBuffer)`：状态表允许 native state `3/8`；拒绝同步参数值 1、空缓冲等。向相机设置 SGL 模式（参数 ID `0x24`），启动拍照超时 timer，清取消标志 `camera+0x59430=0`，清累计计数，置 state `6`，保存 `appBuffer` 到 `camera+0x593d8`。然后派发命令 4（某些移位模式为 6）。**API 返回 1 代表请求发起，未等待图像。**
2. 命令 4 经 `InstructCamera 0x180132a60` 的固定表到 `DispatchCmdSglStart 0x1801302d0`：调用 `MALPCI_ClearDMAST_INT`、清 communication cancel `+0x208`、置运行标志 `+0x200`、SetEvent `+0x210` 唤醒单独的 Sgl 请求线程。
3. `RequestCameraFrameThread_Sgl 0x180134700`：Wait/Reset 启动事件，检查取消；写 shift index 0；StartDmaScan；设置 UserOFlag；发 **STL_START `0x1200`**（命令等待参数 2000）；打开中断掩码；`MALPCI_ExtInterruptWait`；`MALPCI_ImgDataDmaRead`；StopDmaScan；发 **STL_STOP `0x1201`**；清 UserOFlag；读取 CPLX1；再次检查取消。各关键失败进入 C++ catch。
4. 成功时从三槽描述符队列取空闲槽，标记占用；`CopyRawData 0x180131800` 先复制 0x1000 字节头，再逐行复制刚读取的 DMA 像素；填充参数；向接收线程 `PostThreadMessage(0x8102, descriptor, 0)`。这不是直接取全局预览图片。
5. `ReceiveCameraFrameThread 0x180122250` 收到 `0x8102`，取得 `camera+0x170` critical section，以 **当前 state** 分派。state6 普通分支停止拍照 timer、`CopySiaImage 0x1801155b0` 将 descriptor 的图像转换/复制到 `camera+0x593d8`，再生成 SIA metadata、释放描述符占用标志。累积设置可能继续请求，直到指定次数后才回调。
6. 接收线程复制 0x30 字节 SIA 信息到 `camera+0x59400`，**先改 state 到 3/8**，再读取消标志。取消标志为 0 时同步调用注册回调：`callback(camera, 3, 0, 0, errorId, userContext)`；完成调用后才释放接收 critical section。该普通成功分支 `errorId=0`。取消标志非 0 时不调用 event3，而是 SetEvent `camera+0x59438`。

成功交付的静态顺序已明确：`STL_START → 等待中断 → DMA → STL_STOP → 描述符消息 → AppBuf 写入 → event3`。**曝光开始/结束的设备时间戳、DMA 中断对物理曝光的精确含义仍需要硬件/更低层资料确认。** 本轮没有分析 `MALPCI64.dll` 函数体，也没有伪造其返回语义。

主要证据：Capture `ev_dcee3fba73b1aab1e533dd7dae51a9dffe9548645d107facbe9b70c9a33d9d8b`；SglStart `ev_bf937f0dc8f521a26195c5c7adf25aee91894c57ec8e186cbe126ed99ffdda5b`；Sgl worker `ev_7c3523eadf1787a3b1b133527be5d96ec996af80ba916533252e2126454bd3ce`；CopyRawData `ev_47501ebcd712045445079d54cd9a52504ad3cf1cf9748e5abf3ef2f8be2a1141`；CopySiaImage `ev_bdc5e4ed8ef805ce701cc106a7e2d7f49bbd96bbd131ae4e819b25b7579f2293`；ReceiveThread `ev_5a91b1838a3dca53fbe17ecb10bd079544fe1e7a20a16260ea7087ee12263334`。

## 拍照身份与错误不能丢失

`CaptureEx` 参数是对象、模式、应用缓冲；没有逐请求 cookie。注册的 `userContext` 位于 `camera+0x1f8`，是回调注册上下文，不能自动当作每次 SHOT 身份。普通 event3 的第三、四参数在汇编 `0x180122916–0x180122925` 明确清零；第五参数来自本次处理的错误值。全局 `AppBuf` 会跨请求复用，地址相同不代表同一采集。

**新增错误证据：** `CopySiaImage` 返回非 1 时，接收线程清空临时 SIA info 并令 `errorId=0x65`，仍可能进入 event3；缓冲区未必完整覆盖。普通成功/失败 callback 共享入口。既有 [托管相机报告](../camera/findings.md) 已证明 `_OnCapturedCallbackProcess` 没有读取原生第五参数，仍使用全局 SnapBuffer 继续发布。二者结合说明桥接不能仅相信 `CurrentSnap.State=1` 或“收到了 event3”；必须保留底层错误并拒绝将错误回调的缓冲作为新层。这里没有声称现场已发生旧图混入。

`SetSiaImageInfo 0x18012be90` 可见尺寸/格式/曝光等字段及 raw header 副本，但本轮未完整解码 raw header，**不作“整个驱动不存在帧序号”的否定断言**。已证明的边界是当前托管交付没有可用逐 SHOT token，普通 callback 两个附加参数也不是 token。

## StopSIA 的真实等待与完成竞态

状态检查函数 `0x180113800` 使用固定表 `0x18025cb10`。导出的 [解码表](decoded-contract-tables.json) 显示：

- StopLive function ID `0x71` 只允许 state4/9；
- Capture ID `0x8d` 只允许 state3/8；
- StopSIA ID `0x8e` **只允许 state6**。

`StopSIA 0x18012e2e0` 拒绝模式 0；状态不允许时设 error4，直接返回 0。状态允许时：

```text
camera.cancel = 1                       // +0x59430
InstructCamera(5)                       // 返回值未检查
WaitForSingleObject(cancelEvent, INFINITE) // +0x59438，返回值未检查
ResetEvent(cancelEvent)
可选 HDR 清理
return 1
```

`DispatchCmdSglCancel 0x1801303b0` 置 communication cancel `+0x208=1`，调用 `MALPCI_ExtInterruptWaitCancel`；缺失 Sgl worker 则返回 `0x62`，上层 StopSIA 仍进入等待。该函数没有唤醒 Sgl 的启动事件。INFINITE 没有可给桥接保证的最大恢复时间。

取消完成有两条已证生产路径：

1. **收到可处理图像，但在 callback 前观察到 camera.cancel。** AppBuf/metadata 已处理，state 已切 idle；`0x180122940/947` SetEvent，跳过 event3，然后释放接收锁。事件置位略早于释放锁，不是线程退出信号。
2. **Sgl worker 检测取消/异常。** C++ catch `0x180167730` 先 StopDmaScan、STL_STOP，清槽占用；根据 communication.cancel 发送 `0x8102,wParam=0,lParam=3`（普通错误为 1）。接收线程在 state6 下调用 `RequestFrameErrorProc 0x1801231e0`；参数 `(6,3)` 分支停 timer、切 idle、SetEvent `+0x59438` 后直接 return，**没有 event3**。catch 归属由该 worker 的 x64 unwind/FuncInfo 表与 catch handler 地址共同验证，不能因主函数伪码省略 catch 就漏掉这条边。

需要与上面两条分开的窗口：

| 交错/错误 | 静态结果 | 能否认为全回调排空 |
| --- | --- | --- |
| 接收线程切 idle 后，尚未判断 cancel/调用 event3；另一线程调用 StopSIA | Stop 状态检查拒绝、error4、不写 cancel、不等待；event3 随后仍可进入托管 | **不能** |
| 正常 event3 已进入但未返回时调用 StopSIA | 同样可能见 idle 而拒绝；正常 callback 返回后只释放锁/继续 GetMessage，不 SetEvent59438 | **不能** |
| Stop 先检查 state6，正常处理随后越过 cancel 检查，Stop 才置 cancel 并等待 | 两函数没有共同持锁包围该检查/置位，静态交错未被排除；正常路径不置取消事件，而 Sgl worker 可能已回到启动事件等待 | 无界等待风险，需要独立现场竞态实验；不能称已发生 |
| 接收线程/timer/设备异常，底层取消返回错误或消息投递失败 | 部分返回值未检查；可能没有对应 SetEvent | **不能** |

准确汇编锚点：`ReceiveThread 0x1801228d4` 调 state setter；`0x1801228d9` 读 cancel；`0x18012292c` 同步调用 callback；`0x180122947` 仅取消分支 SetEvent；`RequestFrameErrorProc 0x180123323` 是另一处取消 SetEvent。**正常 callback 返回后没有 SetEvent59438。** 事件在 InitCamera `0x18011efe0` 由 `CreateEvent(NULL,TRUE,FALSE,"")` 创建；`CaptureSIA` 仅清 cancel flag，没有每次 Reset 该事件。现场也需记录异常是否留下信号，不能给新请求复用旧信号。

证据：StopSIA `ev_257e25f238d69ccc1484d5e381eaa7568a893a47fc0ec592e76763a634f06917`；状态表 `ev_f3af7b1ac989483922880fc9c24a619ccc8f243392f48137ccf1f2e848f19250`；SglCancel `ev_80e9e59f91428995c28b2bcbeda47932f74e517a07219cc0a37cb673403be333`；catch `ev_886e8f949e07d8822580b74c0a3f5e988eff04ce5eb35fec98c589816e836c04`；catch 表 `ev_c495a7b737675726a3330ef5e15225b93f8e3e61e0b1f2d1d44e2f4611135644` / `ev_f6180a6391e9788359b9cb0cace7323eb4fd447fd912fb6f2a383f45ec5fcb07`；错误分派 `ev_cd8ca99a00b6d9e742df599e8d3c27324f1c8e0dfa7d3acac5e26be8810bc0dc`。

## StopLive 不是空壳，但消息队列屏障仍未证明

`StopLVMovie 0x18012def0` 持 `camera+0x1c0` 锁，停止 live timer，先将 state 改 3/8，然后派发命令1。`DispatchCmdLvStop 0x18012ff40` 发 `0x1101`，清生产运行标志，循环直到 `GetExitCodeThread` 成功且 exit code==`0x1000`；该已读循环未见超时，线程若异常退出为其他码也不满足退出条件。期间取消中断等待并 Sleep10；最后关闭 live 生产线程句柄、StopDmaScan、清描述符占用。外层再循环等待 `camera+0x218 != 1`，这个标志由接收线程在 live 图像处理/回调前后置 1/0。

这比“只是发停止命令”强得多。但本轮路径中未见等待 `0x8102` 消息队列为空的哨兵/确认；接收线程按**当前 state**解释消息，描述符消息没有应用请求 generation。不能从生产线程退出和 active flag==0 推出尚未处理的所有消息已被消费。原厂后续任务之间可能有其他顺序约束；本轮没有用它们填补这个缺口，也没有断言实际会混入旧 live 帧。

证据：StopLive `ev_390dccbdac89a0b31da16ee8e03e11c588788e79330d6a2ca2f4482db6e1052d`；实际停止生产线程 `ev_efaba46dcf8a2b09178a49fd2c989a75c66c3e4b7fa6b5ecd823428938a8fb7a`；接收线程同上。

## 对下一步实现和现场验证的具体约束

1. 无异常串行候选：合法独占初始化、明确到位证据、live 关闭、安装一次受控 callback、提交唯一应用请求、接受 `event3 && errorId==0`，在回调所属缓冲生命周期内复制到自有内存，绑定应用请求身份再保存。应用身份是串行控制器提供的关联，不能冒充硬件 token。
2. 不能在 native callback 内递归发起下一次移动/拍照；callback 同步且处于接收锁内。应完成自有复制后返回，由控制线程推进。完成状态早于 callback，所以只轮询 idle 不够。
3. 请求取消后：若 StopSIA 拒绝 error4，仍等待原 capture 的终结回调/已开始 callback 完全退出，或者隔离为未知；不要简单释放/复用全局 buffer。接受 StopSIA 也只在上述适用路径提供取消完成等待，不能替代异常状态机。
4. 同一采集出现错误 callback、超时、失联、原厂退出后停止调度；不自动重试下一层。原生 INFINITE 调用应放在可观测的独立桥接进程，UI 超时不等价于中止了内部 DLL。强杀、自动重启是否安全不在本轮授权/证据范围。
5. 最小新增现场记录：普通单帧的 native start/stop、callback entry/exit、errorId、AppBuf 已复制完成；人为制造曝光期间取消与完成临界取消，记录 Stop 返回值、error4、callback 是否在 Stop 后进入；随后再评估是否可恢复。保留原厂“停止拍照”手段，不先做批量循环。
6. 多层目标仍要求 XY/Z 的可靠实际位置、非取整小数 Z、逐层身份和输出持久化。当前证据只推进相机边界，未完成设备验收。

场景补充：根任务恢复读取的 CSV 中 `200` 最终到 `CameraSnapStart`、`202` 到 `CameraSnapStop`；`finally` 的 `1605` 是 `MIC_SLEEPMODE_TIMER_PAUSE`，**不是 cleanup/drain**。见 [场景恢复报告目录](../scenario-restored/)。CSV 不是现场实时 DB，不把它当作运行轨迹。

## 证据使用与复验

- [完整函数索引](function-index.json)，35 个函数各有精确地址、完整 REA evidence ID、body 范围；[functions/](functions/) 保存可读伪码和原始汇编。
- `camdriver64-evidence.json.gz`：48 条本轮 Ghidra Evidence，原始 canonical JSON 压缩保存。`camdriver64-analysis-snapshot.json.gz`：同目标绑定的 snapshot，35 primitive entries、48 records，可解压到临时目录供 REA 恢复；不是原二进制副本。
- [project_evidence.py](project_evidence.py) 从保留 bundle 重建函数文本和关键表，检查 CM74 三槽与三项状态表。脚本只解析 JSON，未调用 DLL；成功运行仅证明证据投影/表解码一致，不是设备测试。
- `SHA256SUMS.txt` 覆盖本目录交付文件。`session-lifecycle.json` 记录导出/关闭结果。原盘短暂不可用时的 [cache audit](../cache-availability-camera.md) 保持历史原样；本报告是恢复挂载后的新增分析。

本轮未深入 MALPCI 内核驱动、HDR/像素移位整个状态机、完整 raw header、运行时消息顺序；这些未知没有被替换成模拟成功结论。
