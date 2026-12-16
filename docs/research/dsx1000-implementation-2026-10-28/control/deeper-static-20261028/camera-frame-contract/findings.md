# CM74 普通单帧的缓冲、布局与交付合同

2026-10-29，静态补证。**本版本 Capture 接收裸像素指针，没有容量或逐请求身份参数；普通三通道输出行是紧密排列，原始 DMA 的行距不能拿来复制应用输出。** 新找到的 SIA 信息查询复制 48 字节描述信息，其中另含驱动拥有的 4096 字节 raw header 指针，不是像素指针或内存所有权转移。颜色顺序和最终物理方向仍须按受限模式验证，不能从 live 的 RGB 枚举推定 SIA 输出已经是 RGB。

本轮没有运行原厂程序/DLL、访问设备/数据库或修改产品。分析复用前轮完整证据及同身份 snapshot，仅补查 13 个 native 函数和一份枚举程序集。20 份关键函数投影包括 7 份复用函数，不能把它们都算作本轮新增。原件 `DSX-BSW-CTRL/CamDriver64.dll` SHA-256 为 `2a5469f216345909be66d8bfe59a9a3ab03f05ba962d075440980336729566d1`；托管 `OlydCamera.dll` 为 `19a1e1b01cafda823c8daafe11f3b461705157213798f116fd90dc25119a0955`。Maintenance 副本未混用。

## 1. 可以写入宿主接口声明的事实

| 入口 | 本版本已证合同 | 边界 |
|---|---|---|
| `CAM_SIA_CaptureEx` / `0x1800b85d0` | 托管 token `0x0600024a`：`int32(IntPtr camera, int32 sync, IntPtr appPixels)`；ImplMap `0x0100` Winapi，实际同名导出；CM74 slot `+0x4f0` 到 `0x180113110` | 原厂传 sync=0；sync=1 拒绝。指针非空仅是最低检查，没有长度/header/cookie 参数。返回 1 表示已派发，不是图像完成 |
| `CAM_SIA_GetCaptureImageSizeEx` / `0x1800b8ec0` | native slot `+0x4d8` 到 `0x18011d6b0`，x64 参数为 camera、int32 sync、int32* width、int32* height，sync=0 拒绝 | 本项根据 native 汇编与实现推导 ABI，未在 OlydCamera 的 P/Invoke 表中找到对应声明；必须使用 32 位 out 值，不能因同类托管 getter 使用 IntPtr 而扩大成 64 位整数 |
| `CAM_SIA_GetImageInformation` / `0x1800b90e0` | native slot `+0x5d0` 到 `0x18011d9f0`，x64 camera、int32 sync、void* outInfo；outInfo 至少 48 字节，sync=0 拒绝；返回 1 时复制 48 字节 | 根据 native 汇编推导，尚无正式 SDK 结构定义。本函数没有获取接收线程锁，不是完成、鲜度或回调排空屏障 |

Capture 的返回值与 mode 是四字节 Win32 BOOL 枚举，不是 C# 的一字节 `bool`；其类型来源复用前轮 TypeRef/enum 原字节投影。额外查询入口仅形成拟议声明，未被加载测试。所有指针与回调按本次 x64 版本解释，不能照搬到 x86。

`SetSnapBuffer 0x06000160` 只从 `ImageManager.GetCamSnapBufferHeader()` → `GetImageBuffer()` → `GetPLiveBuff()` 缓存像素地址；`DplibCamSiaCapture 0x06000146` 将该地址传给 Capture。ImageManager 的 header 是托管管理对象，不是应当传给 Capture 的 native 头。对本台已分析完整 native 导出目录和 OlydCamera 成员表的限定搜索没有 `SetAppBuf` / `PictureData` 这两个入口名称；不能据概念名称发明 P/Invoke。

证据：Capture 旧 `ev_dcee3fba73b1aab1e533dd7dae51a9dffe9548645d107facbe9b70c9a33d9d8b`；GetCaptureImageSize 新 `ev_e3dff6b34c829150e53950952801607765a38c9b8d4642c374b878cc0a10f684` / `ev_0b91e64c72afadcd9e2454eab4834f5886b3be78fc70ba6dc0c271c3956bf2ad`；GetImageInformation 新 `ev_b9fcc158e518679d58ef5d5017c6122d0f3e231dfd96c23684eb3e58198bd00e` / `ev_28a7bb68d4a6515fde6101cc551e7a78a8fe49e1efeea17f9688695ce6cf248e`。见 [managed-buffer-projection.json](managed-buffer-projection.json)、[完整 IL](managed-buffer.cil.txt)、[原件 vtable/状态表字节](native-slot-state-projection.json)。

## 2. 三层缓冲不是一种布局

### DMA → 描述符

`SetSiaDmaFrameInfo 0x18012bf10` 形成 0x44 字节参数区，`SetDmaFrameInfo 0x180135b20` 写入通信对象 `+0x23c`。普通非 shift 分支的原始 DMA 行距按 4096 字节对齐：`align_up(rawWidth * rawBytesPerPixel, 4096)`，总 DMA 长度是 `stride * rawHeight + 4096`。彩色模式分支使用四字节原始像素；灰度等模式有其他分支。这里只分析本模块控制值，没有验证板卡/固件对每个字节的色彩定义。

`CopyRawData 0x180131800` 先复制 4096 字节原始头，再逐行从有对齐间隔的 DMA 区取 `rawWidth * rawBytesPerPixel` 字节，紧密存入内部 descriptor 缓冲。最后将 0x44 参数区复制到 descriptor+0x18。因此 descriptor 的像素从其 buffer+0x1000 开始，DMA stride 与 descriptor 紧密 stride 不同。

| descriptor 偏移 | 本轮能够根据生成、消费两端确定的含义 |
|---|---|
| +0x00 | 内部 buffer 指针，头后才是像素 |
| +0x0c | 槽占用标志 |
| +0x18 / +0x1c | 原始宽、高 |
| +0x20 / +0x24 | DMA stride、原始每像素字节数 |
| +0x28 | 输出每通道字节数（普通分支 1 或 2） |
| +0x2c / +0x30 | 裁切位置控制值 |
| +0x34 / +0x38 | 转换中间平面的宽、高 |
| +0x3c / +0x40 | 应用输出宽、高 |
| +0x50 | binning 控制值，由 camera+0x593ec 填入 |
| +0x54 | 特殊/shift 控制值，由 camera+0x593f8 填入 |
| +0x5c | worker 从 CPLX1 回复组合出的 32 位值；不视作时间戳或帧号 |

其他槽位及 raw header 的完整协议仍未解码。descriptor 内部结构仅用于解释证据，不建议宿主越过导出接口读写相机内部偏移。

证据：旧 `ev_47501ebcd712045445079d54cd9a52504ad3cf1cf9748e5abf3ef2f8be2a1141`；新 `ev_911c371d074d52ccf27e332be6e9a281f17ad4f0ef0a04299e6cda41628d76c2`、`ev_0002d02493d39991a5231c1b1700040530d264f9cbab252085ca8b9bfa7b6701`。

### 描述符 → 应用像素

`CopySiaImage 0x1801155b0` 的普通分支按 descriptor+0x28 区分每通道 1/2 字节：

- **1 字节/通道：**转换中间平面以 DWORD 边界对齐，stride=`(intermediateWidth + 1)*3 & ~3`；最终 `0x18015e230` 的目的 stride 明确传入 `outputWidth*3`。应用输出没有每行 DWORD padding。1920×1200 普通输出的紧密容量例子是 6,912,000 字节；这只是特定尺寸示例，不是固定全局容量。
- **2 字节/通道：**`0x180162160` 无缩放/无翻转分支复制 `width*height*6`；纵向翻转分支 `0x180161d10` 每行复制 `width*6`，行之间紧密排列。16 位数据是三通道，共六字节/像素，不能按 8 位三字节缓冲交付。
- **特殊 raw/shift 分支：**descriptor+0x54 为 1、7、8、9 的路径直接复制 `rawWidth*rawHeight*2` Bayer/特殊数据，不能按普通 RGB 三通道处理。本轮没有补齐这些模式的全部语义，也没有把它们纳入首个自动序列。

普通八位彩色转换 `0x18015f540` 把每个四字节源像素的前三字节按原顺序保留，丢弃第四字节。**这只能证明拷贝顺序不交换通道，不能证明固件源前三字节绝对是 R/G/B 或 B/G/R。** 16 位源转换及终端字节语义也不能由 live 的 `kCAM_CONVERT_RGB48` 名称替代。首轮桥接应保留明确的像素格式来源，未知色序时仅作为候选原始证据保存，不直接认证可用于 FDM 颜色/清晰度分析的 RGB 图。

native 字段 `camera+0x5933c` 经 `0x180116e70` 转为复制方向：0→保持，1→纵向翻转，2→横向翻转，3→双向翻转。`0x18015e230` / `0x180162160` 再按该方向复制。这个字段到复制方向的关系已证；本轮未额外追 `CAM_IP_SetOrientationEx` setter，因此原厂 task1512 的 `SetIpOrientation(1)` 不能单独作为已验证的最终像素方向或 XY 方向。视场/台面映射仍需七图及图案验证。

证据：旧 CopySia `ev_bdc5e4ed8ef805ce701cc106a7e2d7f49bbd96bbd131ae4e819b25b7579f2293`；新转换/复制 `ev_71927127b1bc2ebebe693ac9b4a6d6ec21d5de836cc494676902585c6207871e`、`ev_db6f87fee63c21be38e3cd9541098be822e1adcd4d0a1e7d7f9266c4f66d66a7`、`ev_44458239d829b81f57283377b338558e2bac4acd3356519ca910d6597bae4d18`、`ev_0c0b1d2541171c7738a725db9dce568bd1b38c26dd5644df7ba95799aa2a1000`、`ev_b718ad866ebd79ed20d9b5ec56a5219a68b6a6092737e9ff55b73e8616da67c9`、方向 `ev_db28eba8d55ebc4bc27fb097c1f747d158464e3f8ebd1b5e72853289d3bd20d2`。

### 应用像素 → 宿主自有副本

应先从受限模式及尺寸计算并用 checked 算术校验所需容量，确认容量、地址和委托的生命周期，再提交 Capture。**回调后才发现容量不足已经太晚**：native API 没有接收容量且内部按尺寸直接写入。

只有 event3、error=0、上下文对应当前单请求、尺寸/模式一致且所有前置条件仍成立时，宿主才在缓冲可能复用前复制到自有内存。不得把 callback 的 wParam/lParam 当像素地址：普通 event3 两者为零。对 callback error 非零、异常、未知调用状态或格式/容量不符，保留证据并停止推进，不能将残留缓冲发布成一层。

还有一个静态返回值边界：CopySiaImage 没有检查所有转换/helper 返回值，普通分支若 channel-byte 不是 1/2，可能绕过像素分支仍返回 1。`memcpy_s` 的返回也未统一向上转换成 event 错误。**本发现不是“合法原厂配置必然产生坏帧”的结论**，没有证明那些非法内部值可以通过正常 setter 到达；它说明 event3/error0 不能替代宿主事先核对精确模式、尺寸、容量及现场结果。第一版应只支持已核对的普通非 HDR、非 shift、已知累积设置组合。

## 3. 48 字节 SIA 信息与 4096 字节头

SetSiaImageInfo `0x18012be90` 将下列值写入临时结构，并把 descriptor 的 4096 字节原始头复制到 `camera+0x58230`。ReceiveCameraFrameThread 再将信息结构复制 48 字节到 `camera+0x59400`，之后切 idle 并调用 event3。

| 信息区偏移 | 大小 | 确定来源/含义 |
|---|---:|---|
| 0x00 | 4 | 输出宽 descriptor+0x3c |
| 0x04 | 4 | 输出高 descriptor+0x40 |
| 0x08 | 4 | binning 控制值 descriptor+0x50 |
| 0x0c | 4 | 本函数未赋值，保持不透明 |
| 0x10 | 4 | native 复制方向字段 camera+0x5933c |
| 0x14 | 4 | 每通道字节数 descriptor+0x28 |
| 0x18 | 4 | descriptor+0x5c，来自 CPLX1，准确协议仍未闭合 |
| 0x1c | 4 | 常量 1,000,000；不据此把 0x18 解释成曝光开始时间 |
| 0x20 | 4 | camera+0x5934c，当前语义未进一步追踪 |
| 0x24 | 4 | 本函数未赋值，保持不透明；不作为序号 |
| 0x28 | 8 | camera 自有 raw header 地址，指向 4096 字节 |

`GetImageInformation(sync=1)` 仅复制上述 48 字节，不复制指针背后的 4096 字节，更不会转移所有权。raw header 会被下一次帧处理覆盖；不能将其地址直接跨 IPC 传给 FDM，也不能在对象释放后读取。若后续适配器使用这一查询，应在已明确定义的缓冲有效期内取有界副本，并保留未解释字节与解析版本。不要在未知/超时状态任意查询和解引用驱动内部地址。

状态表额外确认：信息查询 ID 0x98 在 3/4/8/9 允许；尺寸查询 ID 0x97 在 3/4/7/8/9 允许。因此它们不专门要求“本次拍照刚完成”；live 状态也可能允许读取旧 SIA 信息。轮询到非零尺寸、相同 header 或查询成功都不是新帧证明。

字段证据旧 `ev_46819e1f6fcec9b08d010d02e2e881d7cc00ca56239ae2593997f481cdf9c2a9`，并与新 GetImageInformation 精确 0x30 复制相互校验。本轮没有将部分结构重建命名成官方 SDK 头文件。

## 4. 因果归属与 callback-return 边界

普通无异常串行候选仍成立：已证明的到位 → 唯一 Capture → 驱动新 STL_START/中断/DMA/停止 → 本次缓冲写入 → event3。前提是新世代初始化、从未启动 live、没有未终结旧 capture、所有模式已核对。应用 generation/request ID 是宿主的因果归属，不是硬件 cookie；当前 raw header 尚不能补充逐请求硬件序号或曝光起始时间。

这次查到的两个查询入口**没有补上 callback-return 屏障**。event3 仍在 receiver 的 critical section 内调用；精确锁地址是 **camera+0x170**：`0x1801223bf` 为 `LEA R14,[RDI+0x170]`，随后 EnterCriticalSection，event3 返回后才 LeaveCriticalSection。它与 InitCameraThread `0x180121b80` 使用的 **camera+0x148** 是不同的锁，不能混为一谈。

GetImageInformation 的完整导出跳转、CM74 实现和 CheckFuncEnable 均已保存：除可选日志外，路径只是状态表查询与 48 字节 memcpy，没有获取 +0x170 或 +0x148，也没有等待 receiver 退出。尺寸 getter 同样未形成这种等待。因此即使控制线程在收到 callback 内部信号后成功读取这些元数据，也不能证明 callback 已经返回 native 或 +0x170 已释放；日志内部可能有自己的锁，不构成此处要求的相机同步合同。

Capture 导出及 `0x180113110` 主体也没有直接 Enter/LeaveCriticalSection，它先检查状态，随后修改状态、buffer 地址并派发硬件工作；本轮未穷尽全部传递 helper 的锁行为，故不把“主体没有直接取锁”扩写成“任何子调用都不取锁”。无论如何 Capture 不是只读屏障，不能用下一次 Capture 的成功来倒推上次 callback 退出。回调体的 finally、计数归零或 TaskCompletionSource 只描述宿主回调体的局部进度；idle 又在 callback 前发布。不能用这两个查询、Capture 成功或额外固定等待填这个缺口。

宿主现在可以实现准确的分配/复制检查与“候选图像已复制”事件，但不能因为这些检查通过就发布“全部回调已排空，可以再次接管设备”。自动序列还需要更强的控制线程/消息屏障合同或现场证实的受限可重入顺序。旧 live 消息、超时、错误、取消及重建都继续隔离；与前轮 Stop/Delete 证据合并处理。

## 5. 交付、复验与剩余问题

- `project_evidence.py` 只读原件与保存 JSON，核对两个程序集/二进制 SHA、三个托管方法 IL、四个 vtable 槽和三项状态表，重建 20 份可读 native 函数。结果见 [projection-check.json](projection-check.json)。这不是设备测试。
- `frame-evidence.json.gz` 保留 81 条完整 Evidence；`frame-snapshot.json.gz` 保留当前 native replay bindings 与 Evidence。输入 snapshot 是前轮的文件，身份保存在 `snapshot-provenance.json`；没有覆盖前轮证据。
- 原生会话已关闭。首次 close 因 macOS ownership `sysctl_errno_22` 报未确认；只读 `ps` 被沙箱拒绝，未推定进程已结束，也没有强杀或打开新目标。重试同一个 cleanup handle 后 `close_binary` 成功，`binary_session` 确认 `open:false, cleanup_pending:false`。原始诊断与最终状态分别保留。
- 本轮依旧未证明：固件 RGB/BGR 绝对色序；完整 raw header 帧号/时间字段；native callback 全部退出屏障；非默认/HDR/shift 全链路；实机模式、可恢复独占和真实完整 Z 栈。所有未知保持为明确限制，没有用函数名、模拟像素或应用 UUID 替代。

对实现的直接收益是：不再猜传入结构，按裸像素指针分配；普通输出用紧密行距；16 位通道严格分开；header 单独复制且不跨进程传地址；所有缓冲容量在 native 调用之前校验；保留 native error 和模式限制。完整多焦层采集与精确拼接目标未缩减。
