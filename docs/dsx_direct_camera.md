# DSX1000 独立工作台的 CM74 相机适配

> 两种启动方式的现场回执与最新调焦、曝光策略见 [r5 验证记录](dsx_direct_r5.md)。

本版提供 Windows x64 的 CM74 初始化、手动曝光、预览、逐张扫描与关闭路径。实机扫描须先设置手动曝光并通过一次预拍，再逐层检查本次曝光。该实现依据原厂副本静态分析和无硬件测试编写，仍需原机验证。工作台的扫描还需要台面、焦轴、限位、标定和到位检查通过。

## 支持范围

- `Inspect` 仅读取 DSX-BSW-CTRL 目录下 CamDriver64、CamBoard64、OlydCamera 的文件身份。原厂安装目录其他位置存在同名驱动，版本不匹配时要先核对差异。
- 操作者启动初始化后，宿主确认设备独占，再用绝对路径加载匹配的 CamDriver64。枚举使用十个 33 字节缓冲区和地址表。只接受一台 CM74，标识范围为 `CM74:1` 至 `CM74:5`。
- 只接受驱动回读的普通全幅 1920×1200、每通道 8 位、无像素移位、无像素合并、无累积、普通 CCD、关闭 HDR 的彩色模式。该尺寸来自 CM74 初始化代码。以前的 1200×1200 原厂文件不能用于反推传给驱动的缓冲区容量。
- 按原厂 ImageManager 的快照容量预分配独占缓冲。正式调用前核验模式及有效尺寸，快照完成后再次检查 48 字节描述信息，检查前后保护区和未覆盖的连续数据块，再复制到独立数组。该检查可发现部分空写、写入不全或越界，不能证明其余像素全部有效。
- 保持单次在途，每次预览单独发起 SIA 快照。未开启原厂 Live 连续流，吞吐量需实测。返回的 `host-…` 标识属于程序会话，实际通道顺序、视场方向及曝光相对运动的时间关系尚待现场校验。默认按 BGR24 解释。
- 手动曝光通过 CAM_EXP 选择模式 0，用分数秒写入并读取实际快门设置。原厂托管层允许 39 µs 至 60 s，工作台采用更小的操作范围。实际亮度和清晰度还需观察预拍画面。

## 试拍和逐层采集

1. 初始化和每次修改曝光后，`CanVerifyFreshness` 为假。普通 `Capture` 可显示自动曝光画面。只有手动曝光预拍通过下列核对，才允许调用 `CaptureScan`。
2. 逐帧检查工作模式、尺寸、方向、色彩空间、ISO 和手动快门。首次检查与前次合格预拍或扫描的设定不一致时，严格采集在调用驱动前终止。
3. 使用空闲态的 CM74 注册接口，逐次更新回调的用户参数并回读注册的函数和参数。只允许一个请求在途。前次事件及接收线程返回已确认后才继续。注册值保存在相机对象中，接收线程通知时才读取，单凭参数一致无法识别所有旧通知。
4. 本版本的普通 SIA 调用启动单拍，板卡执行 STL_START、等待中断、DMA、STL_STOP，随后读 CPLX1。接收线程写入图像与 SIA 描述信息，再调用事件 3。适配器检查事件、错误码、接收线程返回、注册值、描述信息、像素覆盖与边界，然后复制独立像素并复查取图参数。
5. 驱动的手动快门 getter 向设备发出 EXP_T2 查询。曝光设置后的读回值、本次拍前与拍后 EXP_T2、SIA 描述中的 CPLX1 分数均须相等，分母须为 1,000,000。主机派发至回调入口的时间还要足以容纳这次曝光。这个时间窗口包含其他驱动开销，不能用于计量曝光时长。
6. 对原始紧密排列的 6,912,000 字节计算 SHA-256。与会话内任一既有缓冲完全相同时，不授予扫描资格。纯黑、全白等场景也可能被拒绝。像素差异本身不能证明拍摄时间。预览若仅缺少新帧证据，允许查看并在回执注明原因。严格扫描遇到任一不一致，立即中止本次交付。

`LastReceipt` 记录 `camera_session`、`request_seq`、`request_id`、`callback_token`、`frame_id`、`pixel_sha256` 和各项回读值。主机的 `request_ticks`、`callback_ticks`、`fence_ticks`、`copy_ticks` 共用 `Stopwatch.Frequency`，可与同进程的机械到位与位置复查时点比较。标记 `freshness_basis=serialized-sia-exp-t2-cplx1-v1` 仅适用于本版本驱动、全新会话、普通串行 SIA、没有超时遗留或其他采集者的条件。没有独立的传感器帧号和曝光起始时间戳。传感器帧号、时间戳及绝对色序的验证字段始终为假。

## 2026-12-14 原厂副本核对

只读检查 DSX-BSW-CTRL 的 CamDriver64.dll，SHA-256 为 `2a5469f216345909be66d8bfe59a9a3ab03f05ba962d075440980336729566d1`。下表是该 x64 PE 的虚拟地址，映像基址 `0x180000000`，CM74 虚表 `0x18016c568`。运行时只调用导出 API。

| 复核目标 | 具体依据 |
|---|---|
| 注册及回读 | `0x180122fb0` 与 `0x18011d0c0` 存取相同的函数和用户值。状态表 `0x18025cb10` 的功能编号 5 和 6 允许状态 1 和 3。 |
| 手动快门 | `0x180125900` 写 EXP_T，`0x180118f90` 通过 `0x180131d20` 查询 EXP_T2，返回微秒数和分母 1,000,000。 |
| 帧内曝光值 | `0x180134700` 的单拍路径在停止后读 CPLX1，向描述符 +0x5c 写入其中的值。`0x18012be90` 将其与分母 1,000,000 放入 SIA 信息 +0x18 和 +0x1c。另一路 Live 接收程序 `0x180122b1e` 从相同布局的 +0x5c 填入自动快门读数，由 `0x180118970` 返回。由此推断这组分数可与手动曝光比对。现场如不匹配，保留回执并停用扫描，不能据此猜测帧号。 |
| 颜色和方向 | `0x18011a690`、`0x18011a790`、`0x18011b460` 分别读取颜色模式、色彩空间和翻转方向。SIA 信息 +0x20、+0x10 取自相同的色彩空间和方向字段。它们均不表明 RGB/BGR 绝对顺序。 |
| 特殊模式排除 | `0x18011db00` 的第三个输出和 `0x18011d5b0` 的 CCD 类型分别读取 +0x593e8 和 +0x593f8。HDR 查询 `0x18011ad40` 经 `0x18011e3e0` 写出 0x60 字节，仅取首个 32 位模式字段。关闭分支 `0x18013ce05` 同时清零该字段及 HDR 活动标志。不读取内部指针。 |

现场首次验证建议在同一固定位置以两种明显不同的手动曝光各预拍一次，交叉核对回执中的 `exposure_us`、`exposure_after_us`、`sia_exposure_us` 及画面亮度。再在有红蓝标识和方向标识的样本上检查通道顺序及翻转，最后进行小范围逐层试扫。保留失败时的完整回执。

## 完成、错误与退出

初始化调用和快照调用返回 1 仅表示驱动接受请求。回调须同时匹配相机、会话、事件和错误码。初始化事件 0 可能携带错误 5，快照事件 3 可能携带错误 101。两者都拒绝交付。

初始化成功事件之后，原厂工作线程还会建立监控定时器。适配器在该线程回调内取得只用于同步的线程句柄，在控制线程等待其退出，参见 [WaitForSingleObject](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject)。

普通快照的原厂接收线程先发出事件 3，回调返回后才离开临界区，随后回到消息循环。适配器在该线程上创建自有的消息窗口，在控制线程用 [SendMessageTimeoutW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendmessagetimeoutw) 发送 WM_NULL，检查同一线程能否重新处理同步消息。有关同步消息分发见 [GetMessageW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getmessagew)。此方法以已分析的普通接收路径为前提，仍需在现场验证。它不能替代硬件时间戳、独立曝光证明或机械到位检查。

发出停止请求后，不再接受下一帧，等待当前调用完成。避免在回调期间并发调用含无界等待的 StopSIA。停止和释放分别报告。超时、错序、回调来源异常、线程结束未确认或删除失败时保留委托及像素缓冲，不自动重试、不报告释放成功。若原厂关闭操作阻塞，界面可能先报告超时，宿主仍可能占用设备。

## 可复核依据

路径以 [原厂静态资料目录](research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028/) 为基准。

| 结论 | 资料 |
|---|---|
| 设备创建、缓冲分配及枚举 | [Camera host inputs](research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028/camera-host-inputs/findings.md) |
| 初始化、工作线程及错误码 | [Camera init lifecycle](research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028/camera-init-lifecycle/findings.md) |
| CM74 全幅模式、通道宽度及默认值 | [InitCameraParam 静态投影](research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028/camera-init-lifecycle/functions/0x180002d10.c.txt) |
| 单帧事件与停止竞态 | [Camera native](research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028/camera-native/findings.md) |
| 图像大小、布局、模式和头信息 | [Camera frame contract](research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028/camera-frame-contract/findings.md) |
| 手动曝光和参数布局 | `camera/OlybCameraDomain.dll.retained.json` 的 `_AutoExposureOff` 及 `camera-init-lifecycle/managed-full-evidence.json.gz` 的 `CAM_RATIONAL` |

[离线回归测试](../tests/test_dsx_direct_camera.py) 复核导出表、托管参数和曝光方法字节。将 `DSX_CTRL_COPY` 指向原厂 CTRL 副本时，还会直接读取 PE 的虚表、状态表和关键指令，整个过程不加载驱动。Windows 下同一测试还编译并启动 [CameraCheck](../native/dsx_direct/tests/CameraCheck.cs)，仅使用测试替身和 Win32 消息线程。
