# 恢复原盘后的启动、退出与 Z 显示转换补证

2026-10-28。原盘恢复后，对指定托管文件重新静态解析；未装载或执行原厂程序集，未连接设备，未改原厂配置、FDM 产品或冻结的 r4／collector，未切换共享 native target。10 个本轮解析文件的 SHA-256 均与既有安装副本清单一致，另对历史 RDK 原记录的文件 SHA 重新核对，见 [identity-rechecked.json](identity-rechecked.json)。这是副本一致性，尚未核对实机安装。

本轮补到了此前缓存缺失的两条关键方法体。`CreateDeviceController` 的正常上层调用者是 `ApplicationService.InitializePortTask`；`ZPosition.ConvertForDisp` 在 µm 模式采用 **向下取整**，不能据 RDK 返回整数反推实际 Z 位于整数 µm。独立桥接路线仍有价值，但尚不能把下面的工作流片段拼成现场可执行的安全启动／退出程序。

## 1. 证据身份与复核方式

[rea-evidence-bundle.json.gz](rea-evidence-bundle.json.gz) 是 REA 导出的完整 canonical bundle 的 gzip 副本（18 条记录），不是自行重造的 Evidence。独立的 `*.members.json` 保存相关原记录；另有 RDK 原记录来自既有 `entrypoints/rea-evidence-bundle.json.gz`，其 4 个方法不计入本次 18 条 bundle。[method-index.json](method-index.json) 给出 52 个所选方法的完整 token、IL SHA、MVID、文件 SHA、Evidence ID 和指令覆盖；52 个方法均无截断，且保留 anchor 数等于 decoded instruction 数。`*.selected.cil.txt` 是这些记录的可读投影；[render_saved_evidence.py](render_saved_evidence.py) 可不依赖原盘重建。

| 程序集／记录 | 本轮关键方法 |
|---|---|
| `OlybApplicationDomain.dll`，`ev_b6beeb8d361e1af5876a4a04165d62b97a7f1e9741d3e1ef872ebd11ca50b739` | `SetTaskCommandBind 0x06000004`，`InitializePortTask 0x0600001a`，`InitDevice 0x06000019`，`FinalizePortTask 0x0600001b`，`ExitDeviceTask 0x06000021` |
| `OlydDeviceControl.dll`，`ev_db93b9b5c269f1f8aff4e413b12b1469bbed7bc009349ac89e2727c0c26b602f` | `CreateDeviceController 0x0600001a`，`DestroyDeviceController 0x0600001b`，`InitInstance/ExitInstance/PortInitInstance/PortExitInstance 0x0600001c–1f` |
| `OlydPort.dll`，`ev_d193d31052eeead1ce4148d5861e465877578ddc558080699b2be969c4770040` | `ReadPortConfigFile 0x0600004b`，构造 `0x0600004d`，静态构造 `0x0600004e` |
| `OlyuUiUtility.dll`，`ev_8ea8f844eeb755deed71dea11e44273ccbb62005650fc766e8daf7b8edd4a5f6` | `ZPosition.ConvertForDisp 0x0600012c`，`UnitConverter 0x060000f2/f7/f8`，`RoundValue 0x06000114` |
| `OlyuUiCalculator.dll`，`ev_5e460ae7786d86de74c0664086195f6a9170ae03ca32b4c4b1a9bc9882057737` | `ConvertZPosToUMForDisp 0x06000002` 与 `ConvertZPosForDisp 0x06000003`，不可混为一方法 |
| `OlymApiWin32CSharp.dll`，`ev_468447ef88ab68f2c2634731e84f4948991a5976955e3922566c7470963d8516` | `StringConversionUtil.DoubleToString(double) 0x060001c8` |

## 2. CreateDeviceController 的上层链已闭合

正常任务绑定为：

```text
TSK_APP_PORT_INITIALIZE
  ApplicationFacade.SetTaskCommandBind (0x06000004)
  → ApplicationService.InitializePortTask (0x0600001a)
      config = PortConfig.ReadPortConfigFile()
      DeviceController.CreateDeviceController(new DeviceControllerParam(config, config))
      InitDevice()
        订阅 SystemExceptionCatched / DeviceExceptionCatched / AbnormalErrorOccurred
        DeviceController.Instance.InitInstance()
      DeviceController.Instance.PortInitInstance()
```

这证明原厂不是简单取一个已有单例，也不是只调用 `InitInstance`。同一 `PortConfig` 被用于 controller 与 microscope 两个参数；底层 Create 对可复用端口的判定仍见其原方法。`PortInitInstance` 才逐端口调用 `IPort.InitInstance`，其串口分支会打开通信并启动发送线程，不能作为只读检测执行。

`PortConfig.PORTCONFIG_DIR` 的静态构造取 `ApiWin32External.GetUserPublicPath()`，追加 `OLYMPUS\DSX-BSW\DSX-BSW-CTRL\System`；读取其中 `PortConfig.xml`。目录基准来自原厂 API，不能在新宿主中硬当当前工作目录。构造默认值为 PortType=1、COM1、115200、8 data bits、Parity=2、StopBits=2、ASCII；原厂读取函数若文件不存在会返回构造默认值。**缺配置时能构造对象不等于它适配实际设备。** 本次指定 OLYMPUS 软件副本内未找到该 XML，不代表现场 public-data 路径没有它。未写入或生成替代配置。

`InitializeApplicationTask 0x06000018` 随后还执行 DetectUnits、按实际 Frame/Head 选择数据、`DataProvider.LoadDaoData`、`BoManager.InitBo/FlashPoolEvents` 等，证明新桥接不能仅装入设备 DLL 就认为标定、设备型号、缓存和业务对象全部就绪。

## 3. 随附场景导出的启动与退出顺序

[startup-scenario-expansion.json](startup-scenario-expansion.json) 对应随附 DB2 导出 CSV，字段顺序以 `OMSDKDB_Create.ddl` 和 IMPORT 文件为准，复用主分析线的 resolver 并单独保存 [resolve_startup_scenarios.py](resolve_startup_scenarios.py)。含每张源表的路径、SHA、编码、列名、行号和展开结果。**CTRL 的 DBSELECTFLAG=2 走 live DB2；随附 CSV 不是实机 live DB2，也不证明分支实际执行。** 脚本仅静态读取这些表；未运行 DB 工具或执行 SQL。

SC1 `SC_SYSTEM_INITIALIZE` 的注册任务均为 timing=4，按 sequence 依次为：

1. 初始化准备（24）、UI 初始化（11）、与 APP 的应用初始化交接（3000）。
2. 端口初始化（4，实际调用上述 Create 链）、错误码读取（25）、应用系统初始化（1）。
3. 初始化状态通知（7000）、CUDA 版本／HDR 检查（22/23）、建立图像缓冲（3）。
4. 相机初始化 workflow：1000→1006→1512→1002→1003→1005→1164（初始化、相机信息、图像方向、live/snap/movie 回调、单色模式恢复）。
5. 当前数据初始化（10）、系统配置检查（15）。

这张表中的 Create 位于 SC1 sequence=4；它不证明显微镜和样品台机械初始化此刻已经全部完成。原厂还有后续状态机、观察条件恢复、InitializeHW／Stage／Z 等独立控制入口。本轮没有将整个开机界面状态机穷举为无条件直线程序。

SC11 `SC_SYSTEM_FINALIZE` 的关键顺序为：系统保存（2）→测量取消（10001）→显微镜结束 workflow→台面结束 workflow→**端口退出（5，sequence=5）→相机结束（1001，sequence=6）**→各 domain 清理→删除图像缓冲（7，sequence=20）→**设备 ExitInstance（8，sequence=21）**→结束状态（7019）。`InitializeController.FinalizeSystem 0x06000152` 明确发起 scenario 11。

实际方法也证明退出会涉及机械动作，而非仅仅方法名称：

- `OlybMicroscopeDomain` `SetZFinalizePositionTask 0x0600013b` 在其状态及 ZWithoutInitialize 条件允许时，选择原始 Z 绝对点 0 或 55,500,000 nm，调用 `MoveAbsolutely(speed=5, position)`。`MICROSCOPE_READY` 相等分支会跳过，异常时还有 system-status=39 的处理，不能声称每次退出都移动。
- `OlybStageDomain` `StageMoveToOriginPointTask 0x0600004a` 在非 emergency-stop、且有电动台时先 `DecelerationStop`，设置 speed=15，调用 `MoveAbsolutely(...,0,0,true,false)`；status=39 分支有最多 3 次的异常重试结构。这不是可直接复用的“无运动释放”。对应 Evidence 为 `ev_0951848188a96d25296e0bdd76dc476b38969765a843d36a76f3e67dad661bb5` 与 `ev_f358e75a4fb3a68e478952f023c231ddf2bebe9ebd8428237e2a7d4906ae8f4c`。

SC13/14 是重新初始化失败后的简化退出，均先端口退出，再向 APP 发相应结束通知；并不等同 SC11 全部清理。`DestroyDeviceController` 仍只是清端口列表和清 static 实例，不负责停止／关闭。已检查上层 ApplicationService 内未见调用 Destroy；不能自行补一个 Destroy 来推断释放成功。

## 4. ZPosition.ConvertForDisp 的精确语义

设 `R` 为原始 nm 移动范围，`p` 为 uint 原始 nm 位置，在设备正常数值范围内记 `x=(R/2-p)/1000`（µm，正负方向沿用原厂显示定义）。两条 calculator 必须区分：

- `FocusCalculator.ConvertZPosForDisp 0x06000003` 仅返回有符号整数 **nm**：`R/2-p`，没有乘 0.001，也没有截 µm。
- `FocusCalculator.ConvertZPosToUMForDisp 0x06000002` 将这个差转 double、乘 0.001、`conv.i4`，即向零截断到整数 µm。

`ZPosition.ConvertForDisp 0x0600012c` 调前者，然后调用 `ConvertUnitOfLength(value, sourceUnit=3, destinationUnit=UserCommonData.Unit, digits=0, roundMode=0)`。原始 CIL switch 的目标表在 REA anchor 中仅显示 case 数；因此本轮另按原 PE 的方法 IL SHA 校验字节，再直接解出 switch 跳转表，保存在 [switch-tables.json](switch-tables.json)（带 IL hex 和 SHA，不执行程序集）。由具体分支可证：单位 3 是 nm、0 是 µm、1 是 mm；roundMode 0 进入 `Math.Floor`。

| 用户单位 | `ConvertForDisp` 返回数值（数学表达，忽略边界上的浮点舍入） |
|---|---|
| µm（enum 0） | `floor(x)` |
| mm（enum 1） | `floor(x)/1000`（目标单位增加 3 位） |
| nm（enum 3） | `R/2-p` |

Focus 的 `get_ZCurrentPos 0x06005100` 将此 double 交给 `StringConversionUtil.DoubleToString(double)`；后者明确使用 **InvariantCulture**。**MVZR 第一读**随后使用未给 provider 的 `Convert.ToDouble(string)`，解析受 **CurrentCulture** 影响。格式化与解析的 culture 并未通过这条链自动绑定；真实请求解析线程的 CurrentCulture 仍需现场记录核对。不能以机器 UI 语言替代数值文化。

**必须另分 ZPOS? 查询：它不读用户单位的 ZCurrentPos。** `CCommandAction.ProcZPOS_REQ 0x06000002` 直接读 `RawZCurrentPos`，调用 `ConvertZPosForDisp`，然后显式传 `(source=3,target=0,digits=0,mode=0)`，故回复固定为 µm 的 `floor(x)`，最后使用普通 `Double.ToString()`。此链在 `OlyuRdkMicroscopeControl` 的旧完整记录 `ev_65fec493efc403e113aea715f07bba33ccb14f9aa7c2e35d543eb784aa47a93b` 已保留，本次逐指令复核并另存 `OlyuRdkMicroscopeControl.retained.members.json`。ZPOS? 的固定 µm 标签不是用户单位错配问题；危险的错配发生在 **MVZR 内部重新读取用户单位的 ZCurrentPos，再把所得目标当 µm**。二者共享原始缓存，但转换路径不同。

## 5. 对前版 Z 算例和旧 collector 的修正

前版 [z-entry](../z-entry/findings.md) 已正确区分“相对 wire 请求”与“内部整数目标”，但当时未取得本节的显示转换方法体。其 `c1` 应理解为**用户单位及 floor 后的显示数值**，而不是任意原始小数 µm；旧算例中直接令 c1=10.72 等的前提，不适用于本版本 µm 显示模式。旧文件作为历史证据保留，本报告给出更精确版本。

令 `d` 为 MVZR 的请求数值，`x1/x2` 为两次原始位置缓存换算出的 µm 值。忽略异常、范围 guard、并假设数字被正确解析且所有后续 guard 通过：

```text
一般：Δµm = trunc(displayValueInUserUnit(x1) + d) - trunc(x2)
µm 模式：Δµm = trunc(floor(x1) + d) - trunc(x2)
```

这是软件生成的有符号相对长度，不是已观测机械位移。c1/c2 的 fresh barrier 仍未证明。12 个可重读静态算例见 [z_arithmetic.json](z_arithmetic.json)，生成脚本 [z_arithmetic.py](z_arithmetic.py) 无原厂依赖；12/12 仅证明本数学表达与列出的预期一致，不验证硬件、完整 guards 或 .NET 边界浮点。

| x1=x2（µm） | wire d | µm 模式生成 Δ（µm） | 意义 |
|---:|---:|---:|---|
| +0.72 | +1 | +1 | 整数增量可保留实际小数余数 |
| −0.72 | +1 | 0 | floor 与 trunc 在负数上不同，跨零请求可能无位移 |
| −0.72 | −1 | −2 | 负数小数起点可多出 1 µm 名义长度 |
| −2.00 | +1 | +1 | 整数负起点没有该差异 |
| +10.72 | +21.72 | +21 | 不能实现精确 21.72 µm 相对步进 |

旧 collector 的 MoveZ 发的是相对 delta，这一点无需修正；它对 reportedZ／delta 的整数要求和 `cache+delta` 名义范围检查，**不能证明真实起点没有小数，也不能发现所有上述负坐标差异**。仅靠 ZPOS? 返回整数不能升级为精确运动验证。

现场修正建议（不修改冻结包）：

1. 受控 Z 测试前明确记录并核对原厂用户长度单位为 **µm**，不要只看 collector 对 ZPOS? 的固定 µm 标签。非 µm 时暂不以该收集器执行 Z 验证；数值为整数也不够。例如 x=1000 µm 时 ZPOS? 仍返回 1000，但 mm 模式的 **MVZR 内部 ZCurrentPos 第一读为 1**；若发送数字 1 且其他 guard 通过，内部会以目标 2 µm 与当前截断 1000 µm 相减，得到 −998 µm 的软件名义长度。此例没有发送到设备。
2. 记录 OS／CTRL 数值文化、小数点与分组符、原厂单位。getter 使用 InvariantCulture 并不保证 RDK 的默认 CurrentCulture 相同；尤其不能把 mm 小数的解析成功直接当作单位正确。无需为收集工作升级系统或批量更改区域设置。
3. 把 ZPOS? 当作固定 µm、向下取整的 UI 原始缓存转换值，不当作 raw nm 实测位置或到位屏障。若要验证精确小数 Z，需建立 raw position 与请求／运动完成对应关系；现有整数查询无法补这个证据。

## 6. 本轮闭合与仍开放的边界

已闭合：Create 的上层调用与端口配置来源、正常任务绑定；随附 SC1/11/12/13/14 展开；退出机械动作的具体方法；显示单位转换、floor 与第二次 trunc 的区别；格式化文化；旧 collector 整数门槛的实际局限。

仍未证明：设备当前 public-data/DB2/PortConfig 与副本是否一致；整个原厂 UI 状态机与独立宿主的最小初始化合同；独立桥接下相机、标定、位置缓存新鲜性和回调生命周期；初始化/退出异常后每个句柄和线程的真实释放；每种设备状态下的机械动作及原厂重新接管。新证据没有使 MVZR 获得精确小数 Z 能力，也没有给出可直接执行的独立桥接程序。
