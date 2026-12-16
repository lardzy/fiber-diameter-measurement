# 相机独立宿主的输入与顺序合同（静态收束，2026-10-28）

本轮把相机创建、初始化参数、缓冲和设置来源缩小到可核对的方法。**`SupInitializeCamera` 在本版本传入的是固定 `(IntPtr)1`，并不需要先构造一个未知的大型初始化结构；但这不等于相机已经可由独立程序安全启动。** 型号选择、缓冲生命周期、用户模式、原生驱动配置和完成回调仍构成前置合同。没有执行原厂 DLL、设备命令或数据库查询；没有打开或切换共享 native target。

本结论仅对应 [source-identities.json](source-identities.json) 中的五个托管程序集 SHA-256/MVID，以及已有 CamDriver64 SHA-256 `2a5469f216345909be66d8bfe59a9a3ab03f05ba962d075440980336729566d1`。五个托管原件均重新计算哈希且匹配。证据方法的完整性和身份见 [method-index.json](method-index.json)，不是按名称猜测。

## 1. SC1 中相机段的职责

已恢复的静态表把相机初始化放在 workflow **4**，其 task 顺序如下；1000 是 task，不是 workflow ID。绑定来自 `CameraFacade.SetTaskCommandBind(0x060000e5)`，`ev_017d98bf3a6386367f7dc645d041deb0ca95d072f14670638c4801b15915882f`。表内容见 [camera-workflow.json](camera-workflow.json)。这是导出的 CSV/DDL 证据；DBSELECTFLAG=2 对应现场 DB2 的内容和执行情况仍须核对，不能把静态表等同实机运行记录。

| task | 精确入口（OlybCameraDomain.dll） | 本轮确认的作用 |
|---|---|---|
| 1000 | `InitializeCameraTask 0x060000e8` | `_CreateCamera` → `_InitializeCamera` → `_ReLoadUserSetting`；发生异常则包装并抛出 WorkflowCameraInitializeException |
| 1006 | `GetCameraInfoTask 0x060000e9` | 遍历版本项调用 `DplibCamGetVersion` 并记日志；返回值被丢弃，不能用这一步证明 ready |
| 1512 | `AutoSetOrientationTask 0x06000039` | 读取 SystemVariationMaster，并在本版本固定调用 `SetIpOrientation(1)`；记录 FrameID，不是按 FrameID 算出不同方向 |
| 1002 | `SetLiveEventHandler 0x06000017` → `0x06000016` | 装配 live 设置通知和 UnexpectedLiveStop；读取监控间隔 |
| 1003 | `SetSnapEventHandler 0x060000c1` → `0x060000c2` | 装配 SnapProgressChanged / InputSnap 事件 |
| 1005 | `SetMovieEventHandlerTask 0x060000b4` → `0x060000b3` | 装配录像停止/状态与 SystemStatusDao 更新事件 |
| 1164 | `MonochromeModeReappearanceTask 0x0600007c` | 读取 LiveMonochromeModeDao.MonochromeModeEnable，调用 SetIPColor(1/0) |

完整原厂 SC1 在此前还有端口、DAO、系统变体及图像内存初始化，之后还有状态和配置检查。**上表是相机段的依赖线索，不是给桥接程序直接执行的最小启动脚本。** 录像和 GUI 通知能否删除，需要单独论证；本轮没有宣称原厂整条流程可裁剪后直接运行。

## 2. 创建与初始化的确定顺序

证据为 [OlybCameraDomain.dll.cil.txt](OlybCameraDomain.dll.cil.txt)、[OlydCamera.dll.cil.txt](OlydCamera.dll.cil.txt)、[Camera-create-and-buffer.cil.txt](Camera-create-and-buffer.cil.txt)、[Camera-enum-and-format.cil.txt](Camera-enum-and-format.cil.txt)。对应主要证据 ID：

- `ev_436dafc4e543e0915af79a448656b415171a14ce40ccd5e751b0762f0252cb43`
- `ev_d62fd184b6f8d18dcfe82aa10333ef907db31c7f627426d3f873675e70b35c1e`

确定的调用关系为：

1. `DPController..ctor 0x060001b7` 保存默认参数 `(IntPtr)1` 并创建 DPLinkPort。`InitInstance 0x060001c5` 创建回调字典和保留在字段中的委托；这使 native function pointer 有托管生命周期支撑。
2. `CameraInitService._CreateCamera 0x060000ed` 读取 `SystemConfigurationDao.Get().CameraID` → `SupCreateCamera 0x060001c8` → `_CreateCamera 0x060001cd`。
3. `DplibCamEnumCamera 0x060001c7` 为 10 个、每个 33 字节的候选字符串准备内存，调用 `CAM_EnumCameraEx(1, …, 10, 33)`；返回 1 才解析**第一个**字符串为 ASCII。它并未向调用者返回完整多相机列表。不能由这里推出“任意相机自动选择”。
4. `_CreateCamera` 比较配置型号与发现型号。`CM74:1` 至 `CM74:5` 被映射到数值 4，配置匹配后建立 **DP74Camera** 托管对象；传给 native 的标识仍为 `CM74:n`。型号不一致会抛异常，不能用托管类名把 CM74 改称普通 DP74。两个 switch 已按原始 IL 字节复核，见 [camera-create-switches.json](camera-create-switches.json)。
5. `_SetCallbackProcessTable 0x060001d0` 装配事件 0 初始化、2 live frame、3 captured，以及 18/19 DPLink 响应/命令、录像等分支；Camera.InitInstance 创建同步事件表。然后调用托管声明 `CAM_CreateCameraEx(..., 1)`。本报告不凭声明名称替代尚未核对的 P/Invoke entry-point 别名。
6. `DplibCamCreateCameraSucceeded 0x06000102` 保存对象指针并调用 `ReCreateFrameBufferList 0x0600015e` 和 `SetSnapBuffer 0x06000160`，读取此前已创建的 ImageManager 缓冲。DPLinkPort 同样保存对象指针。
7. `SupCreateCamera` 随后用保留的委托注册 native callback（`DplibCamRegisterCallback 0x06000105`），检查错误。**回调注册发生在初始化调用前；task 1002/1003 的业务事件订阅是更晚的另一层。**
8. `SupInitializeCamera 0x060001c9` → `DplibCamInitCamera 0x06000104` → `_DplibCamInitCamera 0x06000158`。参数为相机指针、sync=0、pInit=`(IntPtr)1`。先 reset 事件 0，再调用 `CAM_InitCameraEx`；即时返回非 1 读取错误并失败，返回 1 才 `WaitOne(10000,false)`。超时会调用 DeleteCamera 并返回 0。随后 SupInitializeCamera 设置 BaseFrameSize（此托管类为 1920×1200）；该设置调用的返回值被丢弃。

**ready 仍有重要缺口：**`_OnInitializedCallbackProcess 0x060001cf` 先 `event.Set()`，再依次设置 DPController 状态 0、Camera 状态 0、AE 状态 3；它没有读取参数中的 errorId。等待线程可在这些状态更新前醒来。因而“事件 0 已到 / WaitOne 返回 true”不能单独作为独立宿主完成初始化的充分条件；10 秒也只是原厂这个封装的超时值，未证明是设备最坏耗时。

## 3. 缓冲容量与像素格式必须分别确定

上游 `ApplicationService.CreateImageBufferTask 0x06000025` 调用 `ImageManager.ReCreateImageBufferAll 0x06000028`，另申请 800 MiB GPU 内存。后者删除旧缓冲，并创建大量 live、Snap、拼接、扩展和处理缓冲。不能把这一整套 GUI/算法内存分配直接当桥接最低需求。

已确认与相机直接相关的容量参数：

- `FRAME_BUFFER_COUNT=10`（ImageManager 静态构造 `0x06000033`），每个初始 camera frame 参数为 `1920×1200×6`。
- 全局 camera snap 初始参数为 `5760×3600×3`。
- `CreateImageBuffer 0x06000030` 将这三项相乘后交给分配器，并建立 header/pointer/ImageStructure。`SetImageStructure 0x06000069` 克隆结构。Camera 创建成功后只包装这些已经存在的 header/pointer。

这些数值证明**分配容量与先后关系**，不证明当前有效图像总是 1920×1200 或 5760×3600，也不证明六字节容量就是最终交付的 RGB48 帧。`SetLiveConvertType 0x060000c8` 在本段仅写 ConfidenceInfo.CamBit：convertType=4 写 48，其余写 32，未在该方法内调用硬件转换函数。选定分辨率、stride、色序、有效位数、回调内存有效期和复制屏障仍要与取帧链路共同校验。

缓冲证据：`ev_b5f8582dd75c2699c7ec70ec35efe805097a8c93eb2df60292982e5dee291258`、`ev_b6beeb8d361e1af5876a4a04165d62b97a7f1e9741d3e1ef872ebd11ca50b739`，见 [ImageManager-buffer.cil.txt](ImageManager-buffer.cil.txt)、[ImageManager-capacity.cil.txt](ImageManager-capacity.cil.txt)、[Application-buffer.cil.txt](Application-buffer.cil.txt)。

## 4. 已追到的配置输入及实际来源

| 输入 | 来源及精确方法 | 已证 / 未证边界 |
|---|---|---|
| 配置相机型号 | `SystemConfigurationDao.LoadFromDB 0x06000ddf` 查询 USEHARDWARE 的 CAMERA_ID，同时读取 SYSTEMVARIATION_ID / MONITOR_ID | 已证列名和转换，不代表现场 DB2 当前行值 |
| 设备标识 | `DplibCamEnumCamera 0x060001c7` 第一项 ASCII 标识 | 已证 CM74:n 分支；现场枚举结果及设备占用未验证 |
| live binning、convert type | `LiveConditionDao.LoadFromObservationSettingXML 0x06000e44` 从 ObservationSetting.Camera.LiveCondition 读取 BinningMode / ConvertType | `_ReLoadLiveCondition 0x060000eb` 先 GetLiveSize 并写宽高，再 SetLiveBinningMode / SetLiveConvertType，再 UpdateOrCreate；不要倒推该宽高已反映刚设定的 binning |
| Snap 宽、高、shift | `_ReLoadSnapCondition 0x060000ec` 以 LiveCondition.CameraID + AcquisitionCondition.CCdMode 查 CameraSiaImageSizeDao；`LoadFromDB 0x06001026` 读 CAMERASIAIMAGESIZE 的 CAMERA_ID、CCD_MODE、X_SIZE、Y_SIZE、SHIFT_MODE | 宽高 UInt16，shift Int32；实际模式对应行仍未读现场 DB |
| CCdMode 的来源 | `AcquisitionConditionDao.LoadFromObservationSettingXML 0x06000aa5`：缺实体时设 0，HeadID 非 0 时再强制设 0 | **这个加载方法没有读取 HighResolutionMode。** `SaveToObservationSettingXML 0x06000aa6` 会把 CCdMode 写到 Snap.HighResolutionMode，但不能把保存关系反推成读取关系。非默认有效值的赋值入口留待后续 |
| 黑白模式 | `LiveMonochromeModeDao.LoadFromObservationSettingXML 0x06000937` 读 MonochromeMode.MonochromeModeEnable | task 1164 恢复；不能假定颜色模式总为彩色 |
| 图像方向 | task 1512 固定 `SetIpOrientation(1)` | 本版本固定调用已证；值 1 的像素方向、与 XY 方向对应仍需图案验证 |
| live 监控间隔 | LiveService `0x06000016` 读取 AppSettings `LIVEMONITORINGTIMER_INTERVAL` | 副本 exe.config 的该值为 **63000**，只抽取此键并记录文件 SHA，见 selected-app-config.json；不能作为曝光/运动稳定时间 |
| 原生内部缓冲 | CamDriver64 `0x18011efe0` 从 `[DP74]` 读取 AllocBufCount / AllocBufSize，缺省为 3 / 150，后者乘 `1<<20` | 这是原生内部缓冲，不能与上面 10 个托管 frame 混为同一层；实际 INI 内容未获得 |

DAO/设置证据为 `ev_69ceb61a3d4b3de3906de1e8626a104e3bc5a4a265448ff4c6126df5486d076d`、`ev_6c371fea4adc264d5284115c78997e5eff7af2d98e2e73d9c4dd084faf8f635e`、`ev_b54f11703ff4c7ba15d7f3b848c4370a5df476f7435a813bbd1518c3106fe753`，业务事件证据为 `ev_6e047e084fc72dfeee90522d8eb99a11c815d9e00711a7065c3bc70267608244`。完整方法分别保留在 Memory-inputs、Xml-inputs、SystemInfo-paths、Camera-handlers 的 CIL 文件。

### 设置文件选择与写入副作用

`SystemInfo..ctor 0x0600114c` 将默认 XML 目录设为 `GetUserPublicPath()\Olympus\DSX-BSW\DSX-BSW-CTRL\UserSetting`，文件名为 `ObservationReappearance.dsxuc`；getter `0x06001159` 拼出默认完整路径。这里是 API 返回公共路径，不能硬编码为某个盘符。

`DataProvider.LoadFromXML 0x06000d9a` 通过 DaoHelper 获得用户目录/用户 ObservationReappearance 路径，目录不存在则创建。`XMLDataProvider.LoadFromUserObservationReappearanceXML 0x060011c4` 优先存在的用户文件，否则使用默认文件；`LoadUserObservationFile 0x060011d2` 在缺文件时会生成默认设置并 SaveFile。`LoadFromXMLBootLogin 0x06000d99` 的 head mismatch 路径会调用 `_DeleteXMLFoldersAndFiles 0x06000d89` 再重新载入。

因此原厂 DAO 的“Load”不是纯读取 API。独立宿主应先明确自己的只读配置快照/校验合同，不能以“需要设置”作为直接调用整个 DataProvider 初始化的理由。当前用户目录 DaoHelper 的最终解析、现场用户文件及默认文件内容没有在本轮穷举。

## 5. 复用原生证据所得的依赖边界

未启动新 native 分析会话，复用 [camera-native](../camera-native/) 的保留证据：

- factory `0x1800a96c0` 识别 CM74 → CM74 ctor `0x180001090` → vtable `0x18016c568`。vtable `+0x28` 为 `0x18011efe0`，按保留字节重新解码见 [cm74-init-binding.json](cm74-init-binding.json)，而非仅凭 DP74 字符串关联。
- init `0x18011efe0` 要求 callback 已存在，检查状态并进入硬件函数，建立原生内存与工作线程；托管固定 pInit 并不消除原生硬件/驱动依赖。
- base ctor `0x180111ab0` 用 `GetModuleFileNameA(DAT_1808905e8)` 所在目录拼 `CamDriver.ini`。不是从任意工作目录寻找；这个全局 module handle 的赋值源未在本轮继续追。副本目录中未取得该 INI，不据此断言实机没有文件或应该使用缺省值。

函数证据 ID 分别为 `ev_b15af314c1c8ed2f1a1b11d969814af9af05c6150528d589242304888ba66a96`、`ev_1676a98fad5bc540d6686e138fa18e85504bf2c8d6490d857b83b3758708da21`、`ev_55c9fb1c91e99e0fdfbd641120016e2ce232e36cdbd925717cc383c2f0e827ca`、`ev_da94577344da628359c9332d3a59fe17b605dc5ed2ae15804948e1c2f48f791b`。vtable 证据 `ev_8da819a1609a32fe63d658b2c94b04c2196b914e4b6e420bfff777375b3d7170`。

## 6. 对精确桥接下一步的影响

已能明确列出独立宿主需要的输入：版本匹配的型号配置、实际 CM74 标识、live 模式、当前有效 Snap 模式对应的宽高/shift、方向与黑白设置、与原生库一致的 INI/依赖，以及由宿主拥有且跨回调有效的内存和委托。固定 pInit=1、配置查表位置和初始化前置顺序已收束，不再作为笼统“未知初始化”阻断。

尚不能关闭的合同是：现场有效 DB2/用户设置与 native INI 的值；非默认 CCdMode 赋值入口；初始化错误与 ready 的联合判定；底层依赖加载、对象销毁和 late callback 屏障；实际像素结构与新帧身份；原厂退出后的独占、恢复接管。上述最后两项还需与已有相机采集/停止链路合并验证。这些都不能被“原厂初始化任务没有抛异常”替代。

本轮仅补充静态合同，没有增加可执行设备操作，也没有降低完整小数 Z 栈目标。建议 bridge v2 使用这些输入形成显式配置快照和状态机；在 ready/error/内存生命期未闭合前，继续保持无硬件执行边界。

复核入口：`python3 verify_evidence.py`。该脚本只读取保留 JSON/GZIP、字节和原件哈希，不加载程序集、不访问 DB、不连接设备。结果见 verification.json；本目录文件清单见 SHA256SUMS。
