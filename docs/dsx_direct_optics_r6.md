# DSX1000 独立工作台 r6 光学机构与换镜

2026 年 12 月 17 日。范围限于本站 DSX10-TF、DSX10-SZH、DSX10-MTS 和已核对的 DSX-BSW 1.2.4 程序集。下文列出原厂程序的静态证据、历史日志以及独立工作台的准入条件。**r6 的实际镜位、变倍、检偏角、换座补偿和复位仍需设备现场核对。**

## 原厂登记与镜位

[配置助手](../native/dsx_direct/MechanicalOptical.cs)复用原厂本机 DSXMSDB 连接，按固定列执行三条 `SELECT … FOR READ ONLY`。原厂 DLL、数据库、配置和导入用 CSV 均不改写。物镜目录和镜位登记在机械初始化时读取一次，会话期间以此为原厂快照。[本地登记](../src/fdm/dsx/direct_optics.py)另存，修改前再次核对原厂镜位和型号。新会话检测到原厂登记变化时需重新确认。

来源是 `Tools/MicroscopeDBTool/DSXMS_CSV_IM_EXPORT/DSXMSDB_Create.ddl`。以下行号对应本站副本。

| 表和行号 | 业务含义 |
| --- | --- |
| LENSMASTER 380–394，LENSMICROSCOPYACCESSCONTROL 523–526 | 型号、类别、物镜倍率、齐焦距离、交叉检偏标志及 PO 权限。MICROSCOPYMASTER.csv 的 Polarize 为 3，PolarizedBrightField 为 5，两者分开处理。 |
| LENSSEAT_MATCHING 1206–1210 | 按镜座类型、镜座编号、镜位查物镜 ID。空值或 −1 为未登记。不能用导入用 CSV 替代设备当前登记。 |
| ZOOMINDEXCONVERTMASTER 1237–1239 | 从设备当前表逐行读取变倍档位和目标脉冲，单独核验。 |

原厂 `OlydDeviceControl.dll` 的 `DeviceController.GetRevolverPosition`（0x06000027）经原厂命令工厂查询 OB?，取两项回值，第一项为镜座编号字符串，第二项转为转座枚举。传感器只能区分镜座和镜位，物镜型号来自登记。根据 `OlybMemoryDatabase.dll` 的 0x06000c5e、0x06000c5f、0x0600106d 及 CIL 分支表，独立工作台按以下编号解析。

| 转座枚举 | 镜座类型 | 数据库镜位 |
| --- | --- | --- |
| 1 / 4 | 3，UIS | 1 / 2 |
| 2 / 5 | 2，XLOB | 1 / 2 |
| 3 | 1，SXLOB | 1 |
| 0、未知或镜座编号非 1–8 | 未确认 | 0，不沿用上次镜头 |

本地可登记与镜座同类型、目录中唯一匹配的型号。使用本地型号计算明场位置和 PO 权限。若原厂该位已有型号且禁止 PO，即使本地登记支持 PO 也禁止切入。原厂明确未登记的镜位可以使用手动核实的本地型号。目录缺失、重复、镜座映射无效时关闭相应能力，保留可独立核实的机械配置。

## 换座与齐焦补偿

1. 原厂 `OlybMicroscopeDomain.dll` 0x0600010f 将镜座标识 X 映射为 0。原厂 `GetRevolverPosition` 也会将第二项解析失败降为 0。**X 和枚举 0 共同出现只表示控制器未识别有效镜座，不能证明镜座已经完全移出或具备机械净空。** 读取失败另记为 `seat_read_ok=false`，不转换成 X。
2. 原厂 `OlyuMicroscope.dll` 0x06004923、0x06005581 涉及镜座选择窗口和等待逻辑。`DSX-BSW-CTRL.exe.config` 第 120 行将 `LENS_ATTACHMENT_SELECTION_DIALOG_DELAY` 设为 3000 毫秒。独立工作台要求操作者明确发起换座，核实实际净空与目标类别。约 3 秒内 4 次采样都要得到缺座信号。移动前重查起始坐标，[主机](../native/dsx_direct/Program.cs)仅在换镜座请求中调用 `VerifySeatAbsent()`，使用原厂 `DeviceControllerCommandFactory` 的 OB? 原始应答再核对两次，中间检查机构已经停止。每次必须恰好为两个字符串 X 和 0。未到位、意外重装、非数字、异常或字段数不符均中止。该严格条件在设备上返回的具体格式仍待验证。
3. 原厂 `OlyuMicroscope.dll` 0x06000c7c、0x06000d66、0x0600493d、0x0600491f、0x06005101、0x06005181、0x06005584、0x06005585 表明，按镜座类别取该类别最小齐焦距离。相同类型不做补偿。换座的物理目标为 `新 Z (µm) = 当前 Z (µm) + 1000 × (旧类别距离 (mm) − 新类别距离 (mm))`。原厂导入用表中 SXLOB、XLOB、UIS 分别为 140、75、45 mm，独立程序实机分支使用已读取的数据库行。原厂 `OlybMicroscopeDomain.dll` 0x0600010c 记录的反向差值不能直接当作移动量。
4. 原厂另有边界截断和基准、近端调整（0x06000108、0x06000109）。独立工作台保留已核验的硬件行程，超界拒绝，XY 不变。换入的物镜比本次初始物镜齐焦距离更长时，再按增加量缩小软件近端范围。对已移动待装入的状态禁止重复补偿。装入后需核对镜座类别与实际焦位。补偿值仅用于换座，不能推导样品焦面。

## 变倍与检偏

[原生光控](../native/dsx_direct/MotionOptical.cs)使用既有 DLL 哈希检查、原厂类型和方法签名。所有操作按本次连接串行处理。写入前确认镜位、目标范围、可用表、机构状态和相应读取能力，发送前再核对一次镜位。写入后校验命令、成功应答、镜位和独立位置读数。写入后出现未知状态时锁定故障并保留释放路径。普通光学读取不驱动机构。

- **变倍**。原厂 `OlybMicroscopeDomain.dll` 0x0600017a 将光学变倍乘 10 取整数，经 `OlybMemoryDatabase.dll` 0x0600072f 查表。`OlydMicroscope.dll` 0x06000093、0x06000094 将最小脉冲限制为 960，所以 1.0× 的表值 0 对应实际写入 960。10.0× 对应 42851。现场表须连续覆盖 10–100 共 91 档，以 ASCII 的 `档号,脉冲` 加 LF 逐行计算 SHA-256，结果需为 `0fa6ff685de6e763564a3e278dfae1e4dcf72e0c5fed422f78620b8e27615c0e`。只承认精确匹配的回读，不猜测最近档位。该倍率是光学变倍，不含物镜倍率、显示倍率或 µm/px 标定。
- **明场和偏光**。原厂 `OlybMicroscopeDomain.dll` 0x06000018 按观测方式选择检偏位置。0x06000013、0x06000017 为退出、调角调用。`OlybMemoryDatabase.dll` 0x06000c3b、0x060010fa 读取 ANPO_CROSSNICOL。普通 BF 退出检偏镜，特定低倍镜的 BF 要求 90°。例如导入用表中 MPLFLN1.25X 为交叉 BF 且禁止 PO，MPLFLN10XBDP 与 LMPLFLN50XBD 允许 PO。进入 PO 时主机先设 0°，由工作台恢复已保存角度。兼容性变化后保持 BF，重新允许选择 PO。
- **角度换算**。原厂 `OlyuMicroscope.dll` 0x06000d9e、0x06000d9f 的调节范围为 0–180°。`OlydMicroscope.dll` 0x06000008 将退出值 −1 换算为脉冲 0，其他角度为 `5600 + sign(角度 − 90) × ceil(abs(角度 − 90) / 0.05126)`。取回时分别处理脉冲 0 和 3844–7356。90° 在不同型号上的含义取决于交叉检偏标志。这里的模式由位置和登记推断，无法凭检偏位置还原原厂所有观测方式。
- **回读边界**。`OlydMicroscope.dll` 0x06000095 的变倍通知可复用请求值。0x06000009 的 GetAnAngle 以请求键 ANPO 创建查询，返回值还会混淆退出和交叉位置。独立工作台改用同库 0x06000066 已登记的 ZM?、ANPO?，经 `OlydDevice.dll` 0x06000029、0x0600002a 的命令工厂和 0x06000021 的 `SendQuery(QueryCommand, int)` 读取单一无符号位置数值，每次超时 1500 毫秒。任一可选查询失败后，本会话不重复请求该项，避免预览持续等待。无法确定的读数标为未确认。历史日志尚未证明本站固件响应这两条查询，要以 r6 实测为准。

## 退出复位与普通释放

只在明确确认复位时执行 `ParkOptics`。逐步记录开始和应答，单步失败即停止后续操作。所有应答均按原厂句柄核实命令名、超时标识与唯一的成功参数 `+`。返回的 `ack` 仅表示控制器成功应答，不能替代独立位置读数。单独释放或异常清理不执行光学复位。

| 顺序 | 原厂方法与目标 | 依据 |
| --- | --- | --- |
| 1 | IlluminationAS.AsyncEASLRMove(OUT, 10000)，OUT 数值 1 | OlybMicroscopeDomain 0x06000027、0x06000033 |
| 跳过 | 成像光阑 IMG_AS 和 DIC，标记 skipped_szh | 同库 0x06000114、0x06000129，HeadID=1 无已核实的对应机构 |
| 2 | AnPo.SetAnAngle(−1, 10000)，退出 | 同库 0x06000013、0x06000017 |
| 3 | Zoom.AsyncSetPulse(960, 10000)，停放 | 同库 0x06000172、0x0600017c |

历史记录 `DSX1000-passive-20261027-14d2f72d.zip` 内 `Olympus_20261027_101449_209.log.sanitized.utf8.log` 第 120340–120415 行包含 EASLR 1、ANPO 0、ZM 960 成功应答。另一次 EAS 1 返回 E013F0130，不能将成像光阑与照明光阑视作同一机构。新程序将原厂异步动作拆成顺序确认。

## 主机字段与验收

| 字段 | 解释 |
| --- | --- |
| `seat_raw`、`seat_read_ok`、`seat_absent_signal` | 原始镜座字符串、是否读到镜座字段、是否收到 X 且原厂解码枚举为 0。最后一项仅是换座候选信号。 |
| `revolver`、`seat_type`、`seat_id`、`slot` | 原厂解码枚举和归一化后的类别、编号、镜位。无效时后三者归零。 |
| `lens`、`registered`、`supports_po` | 主机原厂登记及权限。工作台结合本地型号和冲突状态后再判定有效权限。 |
| `registry`、`catalog` | 镜位与目录。目录字段为 lens_id、seat_type、lens、magnification、parfocal_mm、cross_nicol、supports_po，镜位行另有 seat_id、slot。 |
| `zoom_table_verified`、`zoom_pulse`、`zoom_index`、`zoom`、`zoom_source` | 表校验、可选原始脉冲、十分之一档位、光学倍率、数据源。未确认时档位和倍率为 0，来源 unknown。 |
| `analyzer_pulse`、`angle`、`mode`、`reason` | 可选原始检偏脉冲、角度、推断的 BF / PO / unknown、未确认原因。mode 为 unknown 时不能按 −1 推断已退出。 |

离线覆盖见[数据库测试](../native/dsx_direct/tests/DatabaseTests.cs)和[动作测试](../native/dsx_direct/tests/MotionTests.cs)。检查曲线篡改、镜位重复和变化、异常应答、181 档角度、未登记手动核实、PO 禁用、普通释放不复位及复位失败停止。

现场先核对只读目录、实物、镜座和档位，再检查每次切换前后的原始脉冲与图像。核对不支持 PO 的物镜是否回到正确的 BF 位置，换回后是否保持 BF。换座补偿需单独核实移除信号、当前位置、拟移动量与有效行程。分别检查普通释放和确认复位的记录、设备实际状态。保留未知值和失败步骤，不以模拟结果替代实机结论。

## 证据定位

方法令牌仅对应本站副本。设备层库 SHA-256 已列在 [MotionVendor.cs](../native/dsx_direct/MotionVendor.cs)。补充的静态分析样本如下。

| 程序集 | SHA-256 |
| --- | --- |
| OlybMemoryDatabase.dll | `1a61f387ddc242b91f85716ebe3586f205020ec678276e9355b628f14b29208b` |
| OlybMicroscopeDomain.dll | `7f443e9916c0f1a5230a0093f73a68dddd546ee369e72779619a9b7042df2f9e` |
| OlyuMicroscope.dll | `f35ce70de806aa1103e5e6c8b8d672d3ba1de2576f07beb1ed53e1f6141eb067` |
