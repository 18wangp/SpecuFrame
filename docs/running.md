# 接入与实验

[English guide](#running-specuframe) · [中文 README](../README.zh-CN.md)

## 模型

配置文件开头的 `preferences` 默认为空。按需在第一个 TOML 表头之前填写偏好。避免在公开配置中保存个人信息或密钥。

```bash
python3 -m pip install -e '.[live]'
python3 -m unittest discover -s tests -v
```

真实请求使用 OpenAI 兼容的 vLLM 聊天接口，服务需支持原生工具调用、流式 usage 和图片 UUID。示例配置假设本机端口 8000 和 8001 分别提供 Qwen4 服务，思考关闭，采用双坐标滑动。服务地址、模型名及密钥环境变量名在 TOML 中配置。启动时读取每个地址的 `/models`。执行器密钥默认取自 `MOBILE_AGENT_API_KEY`，本地服务可留空。

Helper 默认从 `DEEPSEEK_API_KEY` 读取凭据，通过 Messages 和 Files 接口发送会话与画面，普通审阅允许后台联网。结束和求助审查可读取已有联网结果，不发起新搜索。关闭 Helper 后不创建客户端，也不需要该凭据。图片优先使用 libvips，缺失时使用 Pillow，可用 `SPECUFRAME_LIBVIPS` 指向指定动态库。

启动真实运行前核对配置中的服务、偏好和设备。真实模型会收到指令、历史画面和相关文字。只有用户确认直连共享后，App 才开始传输画面。会话目录包含真实的画面、指令和回复，请保存在私有路径，不要发布。

## 选择执行器路径

默认 [SF-S1](../configs/sf-s1.toml) 适合模型实例有限时按步调度。[SF-S2](../configs/sf-s2.toml) 适合有充足模型实例维持连续发起节奏的场景。在同一份配置的 `[executor]` 段中选择路径。以下示例使用 SF-S2，丢弃跨步结果并开启重复操作和循环提醒。

```toml
[executor]
execution = "SF-S2"
request_interval_ms = 100
reuse_cross_step = false
repeat_feedback = true
repeat_recovery = true
prefill = "off"

[context]
compaction = "sync"
wait_for_sync = false
```

`request_interval_ms` 控制所有执行器实例相邻两次推理请求发起的最小间隔，默认 100 ms，设为 0 可关闭限速。首次请求、后续请求和重试共用同一时钟。间隔到达后，调度器选择就绪实例，再读取最新观察。若实例都在忙，就等其中一个就绪。下一次间隔从实际发起时刻算起，模型返回后没有额外等待。Helper 请求和历史预填充不占用这个间隔。

- SF-S1 每一步重新计时。采纳动作后取消本步其余请求。完成动作回执和页面等待后，新一步的首个就绪实例可以立即发起请求。
- SF-S2 在同一运行中的会话内跨步骤和用户指令计时。普通动作采纳后保留在途推理。新指令立即中断旧推理，重置候选队列和动作提醒，沿用会话历史和发起时钟。若距上次发起已超过间隔，就绪实例可立即推理。空闲期间不发请求。
- 从同一会话的第二条用户指令起，Qwen 执行器在该指令第一步的每个候选请求末尾，用单独的 user 消息复述「用户最新指令：原文」。该提示不写入历史，也不进入预填充、Helper 或后续步骤。

旧配置中的 `stagger_ms` 按全局最小间隔读取，`repeat_delay_ms` 已停用。建议迁移到单个 `request_interval_ms` 参数。

省略 `context.compaction` 或设置为 `"auto"` 时，SF-S1 默认分组换班，SF-S2 和串行默认统一切换历史。Python 中通过 `cfg.compaction` 查看生效的模式。显式指定的 `rolling`、`sync` 或 `off` 优先。

`context.wait_for_sync` 控制统一切换历史后是否等待全组完成推理。SF-S2 默认关闭，实例再次就绪时取用最新画面，首个通过校验的结果即可下发。开启后，压缩步须等每个实例都完成一次使用新历史的推理。分组换班流程保持原样。

SF-S2 默认关闭跨步采纳。推理持续进行，候选资格按请求发起时刻确定。

- 上一步的迟到结果和本步在成功回执前发起的请求都不能采纳。后者在日志中标记为 `before_receipt`，即使回执后才返回，也不进入动作校验、重复计数或结束与求助审查。
- 成功回执后发起的请求可以立即获得重复和循环提醒，并为动态点击校验提供观察。页面等待结束后，调度器按 SF-S1 的规则校验候选。回执只表示动作执行完成，页面仍可能变化。
- 设置 `reuse_cross_step = true` 可复核上一步符合条件的点击，并保留原有的推测执行逻辑。该模式下重复与循环提醒、动态点击观察和重复纠错仍从页面等待结束后开始。

切回 SF-S1 默认配置时使用 [sf-s1.toml](../configs/sf-s1.toml)。两条路径默认都检查点击后的画面稳定性。SF-S1 在下一步首发前等待，SF-S2 在下一步候选复核前等待。

## ADB 与设备桥

下列外部组件不随仓库分发。只验证调度器时，可直接使用[离线回放](../README.zh-CN.md)。

需要已启动的兼容 Android 动作桥、adb 和视频采集组件。默认的 F80 滑动还依赖单独的手势组件。设置 `SPECUFRAME_PHONE_DIR` 指向部署目录，默认值为 `~/.local/share/specuframe/phone`。目录包含以下文件。

- `runtime/connection.json` 包含设备序列号、ADB 服务和连接凭据，也可用 `device.phone_connection` 单独指定。
- `runtime/scrcpy-5.1-signal.jar` 用于带画面确认信号的视频流。关闭信号时使用 `runtime/scrcpy-5.1.jar`。
- `glide/glide.jar` 提供滑动手势，`launchers/launchers.jar` 获取启动列表。

### 滑动手势

SF-S1 和 SF-S2 默认使用 `[device]` 下的 `swipe_gesture = "f80"`。手机端移动 200 ms 后立即抬手，放行惯性 80 ms，在原路径中点再次按下，20 ms 后发送 `ACTION_CANCEL`。这些是目标时长，实际时间可能受系统调度影响。模型仍只需提供起点和终点。

ADB 模式要求 Glide 支持启动参数 `F80` 并返回 `READY 2 F80`。每行仍发送四个像素坐标，回执为 `OK move_ms total_ms move_events coast_ms press_ms`。使用旧版 JAR 时可显式设置 `swipe_gesture = "d"`（旧名 `"glide"`），在终点停留 100 ms 再抬手。

没有 `glide.jar` 时，可在已有的 `[device]` 段中设置 `swipe_gesture = "adb"`，改用 Android 系统滑动。该设置只替代 Glide，仍需设备桥和视频组件。

直连模式由 App 执行手势，不调用 ADB。旧版 App 只支持 D，后端会记录实际手势并在不匹配时告警，不会重复执行已完成的滑动。

### 启动 ADB 会话

`ADB_SERVER_SOCKET` 与桥接配置应指向同一台设备所用的 ADB 服务。启动后输入文字，运行期间可继续输入，支持 `/stop`、`/new`、`/resume 会话ID`、`/exit`。

```bash
specuframe chat --config configs/sf-s1.toml
specuframe benchmark /path/to/your-tasks.jsonl --config configs/sf-s1.toml
```

如需独立环境重置、权限检查、断点续测和 PDF 轨迹，请使用[评测模块](evaluation.md)的 `evaluate` 命令。

批测文件由使用者提供，仓库不包含数据集。批测接受 JSON 数组或 JSONL，每行使用 `task_id` 与 `task_name`，原始指令保持不变。可选应用元数据用于选择动态说明。每个样本使用新会话，同批共用设备和采集通道，样本间保留手机页面。工具结果未知时中止，避免重复输入或点击。运行不会自动解锁、重置应用、启动 GPU 服务或安装手机软件。

## App 直连

需要兼容 voice3 协议的 App、OpenSSL 和用户在手机上的共享确认。用设备可达的本机地址和空闲端口启动新服务，`--ticket` 指向尚未创建的私有文件。此命令会监听网络端口。

```bash
specuframe direct --host "$PHONE_REACHABLE_IP" --port "$PORT" --ticket "$PRIVATE_DIR/app.ticket" --config configs/sf-s1.toml
```

通过已有 App 配对导入方式交付一次性文件。默认等待首次配对 600 秒，`--timeout` 只控制首次配对。TLS 证书和重连凭据保存在输出目录下的 `device/credentials`，恢复连接时复用。会话无固定时限。使用 `--once` 可在本次断连后退出。App 文字和语音共用一个消息入口，恢复历史时只回传公开对话。已提交的客户端消息 ID 不会重复执行。

直连只使用 App 提供的画面和动作通道。视频不可用时不会越过直连权限去启动 ADB。ADB 模式保留普通截图及独立 OCR 回退。黑屏时只有同一观察真实附带 UI 树，Helper 才能使用它。

## 视频与 OCR

`SPECUFRAME_OCR_DIR` 默认指向 `~/.local/share/specuframe/ocr`。工作进程使用其中的 `venv/bin/python`、`lib/`、`characters.json` 和与本机 GPU 兼容的 `tiny-*.plan`，需要 PyTorch、TensorRT、OpenCV 和 NumPy。没有这套资源时，在 TOML 的 `[device]` 下设 `video_ocr = false`，明确使用纯视觉输入。视频匹配使用帧标识及几何尺寸。OCR 坐标从原始视频帧按截图尺寸转换到 0–1000，点击下发时才转换到物理像素。

## 动作采纳

SF-S1 和 SF-S2 对当前步使用相同的页面变化校验。每次仍需取得参照帧并确认画面尺寸一致。跨步候选沿用原有复核规则。

- `answer`、`interact` 的页面变化拒绝阈值为 30%，`wait` 为 40%。同一步内，首次因画面变化被拒后，连续输出同一工具且输入帧严格晚于首次拒绝的参照帧时，跳过页面变化检查。若并行请求的输入帧还不够新，第二次仍按正常阈值检查。连续两次因页面变化被拒后，第三次同一工具可通过，无需等更晚的输入帧。
- `open` 直接通过页面变化校验。连续返回、连续滑动（不限方向、区域），以及紧跟 `answer`、`interact`、`wait` 的返回或滑动，也跳过页面变化检查。
- `type` 和系统键（返回、主页、最近任务）在页面主体变化达到 40% 时拒绝，`swipe` 在页面主体和滑动区域的变化都达到 40% 时拒绝。同一步中连续两次因页面变化被拒，第三次相同提议跳过页面变化检查。所有实例按进入校验的顺序共同计数，第三次输入帧可以早于首次拒绝的参照帧。

输入文字须完全一致，系统键须相同。滑动须主方向相同，起点和终点相对前两次的横纵坐标偏差均不超过 80（范围 0–1000）。只执行获选提议。换步、换工具、参数不匹配或校验缺少有效参照时重新计数。跨步返回的候选不参与计数。多步重复操作检测只跟踪已采纳的动作，独立生效。

`trace.jsonl` 的 `validate` 事件中，`retry_after` 记录重试所用的首次拒绝参照帧编号。`page_exemption` 的 `third_action_retry`、`fresh_retry`、`repeated_action`、`after_non_device` 分别表示同一步第三次确认、新帧重试、跨步连续同类动作、跟在无手机操作的步骤之后。

### 点击与长按校验

本节的点击规则同时适用于 `click` 和 `long_press`。两者共用局部像素、文字、动态区域、重试、页面加载和跨步复核逻辑。重试只累计同一种动作，长按时长也须相同，省略时按 0.8 秒计算。动态区域校验（D）可以放行原本被拒的点击。OCR 页面结构检查只记录建议，实际采纳结果保持不变。

#### 动态区域校验（D）

`device.dynamic_click` 默认开启。局部像素稳定或原有文字匹配规则已经通过时，直接采用原结论。其余同一步点击可复用后续并行请求的中间帧，或上一次同位置候选被拒时的输入帧。两段变化都要集中在点击附近，动态网格交并比至少为 40%，点击点不能覆盖 OCR 文字。整个过程不额外取帧。

该规则只使用当前步符合上述时序要求的竖屏视频观察，要求亮度图、时间戳及 OCR 齐全。跨步候选不使用动态放行。当前步目标靠近上一步点击或长按的位置时，仅凭 OCR 文字相同无法放行。无文字区域仍可使用动态校验和同一步重试。可在 `trace.jsonl` 的 `validate.click_rule` 查看 `dynamic_intermediate` 或 `dynamic_retry`。设为 `false` 可关闭新增判断。

在 140×304 亮度图上，两段变化各需在点击中心 12×12 区域内至少有 8 个像素的亮度差超过 16。页面主体的变化比例仅保留 12% 上限，小型播放标记也可以触发动态校验。

#### 同一步点击重试

`device.click_retry` 默认开启，依赖 `device.dynamic_click`。SF-S1 和 SF-S2 按候选进入校验的顺序，在同一步内合并所有实例的结果。普通校验和动态校验连续两次拒绝同一位置后，第三次相同提议可通过重试校验。即使第三次输入帧早于首次拒绝的参照帧也计入。每个候选仍须有自己的有效参照帧，视频时间戳差须大于 0 且不超过 500 ms。

相对首次和前一次提议，横向偏差均不超过 20、纵向偏差均不超过 12（坐标范围 0–1000）。换步、改用其他工具、位置超出范围或页面主体变化达到 40% 会中断计数。三次提议的点击位置可以始终无文字，也可以始终命中同一段 OCR 文字。输入帧与参照帧之间文字出现、消失或改变，或观察不可靠时，中断计数。上一步已执行的动作不参与本步计数。日志标记为 `third_click_retry`。多次预测同一位置仍可能误点广告或暂停播放，可将 `device.click_retry` 设为 `false` 单独关闭重试。

#### OCR 页面结构检查（仅记录）

SF-S1 和 SF-S2 对已通过校验、位置靠近上一次点击的当前步点击，复用模型输入帧和校验参照帧。点击点没有匹配文字、页面主体变化至少 5%、原图至少有 8 条有效 OCR 文字且保留在原位的文字不足 20% 时，记录建议拒绝。原位要求文字经规范化后相同，中心坐标横向偏差小于 40、纵向偏差小于 25（坐标范围 0–1000）。关闭 D 仍会记录这项检查。

`trace.jsonl` 的 `validate.ocr_layout` 包含帧编号、耗时、判断原因及 `would_reject`。值为 `true` 表示建议拒绝，`false` 表示不建议拒绝，`null` 表示证据不足。仅记录实际计算的指标，包括主体变化百分比和 OCR 数量、匹配数、原位保留百分比。未进入检查的候选没有该字段。用 `specuframe report` 查看 `ocr_layout` 汇总。

#### 等待后页面加载检查

`device.check_load_after_wait` 默认开启。上一步是 `wait`、当前步的 `click` 或 `long_press` 通过常规校验，且输入帧和参照帧都已完成 OCR 时，框架会比较页面主体的有效文字框数量。有效框的中心纵坐标在 45–955 之间（满量程 1000），去除标点和空白后至少有两个字母、汉字或数字。

当文字框数量至少翻倍、净增至少 8 个且主体画面变化至少 12% 时，框架丢弃这次点击（`loaded_after_wait`），让执行器根据新帧判断。已经发出且输入帧早于该参照帧的并行点击也会被丢弃（`stale_after_wait`）。每步最多触发一次，不额外等待 OCR 或固定时长。可在 `trace.jsonl` 的 `validate.load_after_wait` 查看帧号、数量、画面变化和耗时。

### 重复操作反馈与纠错

Qwen4 执行器关闭思考。动作推理采用 `temperature=1.0`、`top_p=0.95`、`top_k=20`、`min_p=0`、`presence_penalty=0`、`repetition_penalty=1`。缓存预填充仍使用温度 0。

`[executor]` 下的 `repeat_feedback` 默认开启。最近两次采纳的动作如果是同位置附近的点击，或同方向且起点接近的滑动，框架会比较两次操作前的画面和当前观察。连续两次都缺少可见变化时，框架会在当前观察（截图及可用的 OCR）之后追加一条独立的 `user` 消息，向执行器提供操作反馈。列表回弹时，框架还会检查滑动区域内相同文字的位置。提示仅用于本次推理，不写入会话历史。单独开启反馈不会拒绝动作。

同一位置连续点击后画面仍无明显变化时，执行器收到「提醒：你已连续点击同一位置 {N} 次。」每次请求只带最新一条提示。N 只统计已采纳的连续点击，并行请求和重试不会增加计数。画面明显变化、改点其他位置或切换动作时重新计数。滑动沿用原有提示。

点击和长按的局部画面须稳定。若页面主体变化超过 10%，还可用稳定面板确认停滞。点击点上下各 12% 屏高的区域内，排除系统栏后，变化像素不超过 3%，目标文字相同且唯一，至少 70% 的唯一文字位置稳定，并且另一行也有稳定文字。仅有固定标题栏不足以确认停滞。

反馈不额外取帧或调用模型。SF-S2 关闭跨步采纳时，从成功回执后的首个请求开始判断是否需要提示。可在 `trace.jsonl` 的 `request` 事件中查看 `repeat_feedback`，或将配置设为 `false` 做对照。

`executor.repeat_recovery` 独立控制重复操作纠错（方案 C）。SF-S1 和 SF-S2 示例配置都开启此项。未指定时关闭。两个开关都设为 `false` 即可关闭反馈和纠错。

- 连续两次相似操作后画面均无明显进展才触发。检测同位置点击、同位置且同时长的长按、方向与起终点相近的滑动、重复打开同一应用和重复按同一系统键。前两次返回不受影响。等待、文字输入、结束和人工请求不参与。
- 同一步的所有请求使用相同的完整历史，包括重复操作的截图、OCR、工具调用和回执。重复纠错不删减步骤。常规上下文压缩仍由 `context.compaction` 控制。
- 候选先通过常规校验。若参照帧仍无明显进展且动作仍然重复，同一步内所有实例合并计数，第 1 个这样的候选被拒绝，第 2 个可以执行。未通过常规校验的候选不计数。SF-S2 仅对符合条件的当前步请求做纠错。
- 在 `trace.jsonl` 中，`request.repeat_count` 和 `request.omitted_steps` 分别记录纠错检测到的连续操作次数和省略步数（保留兼容字段，当前为 0）。`validate.repeat_attempt` 记录本步的重复候选序号，拒绝原因是 `stalled_repeat`，触发兜底时标记 `validate.repeat_fallback`。

开启 `repeat_feedback` 后，连续两轮相同的页面往返也会触发提示。每轮先点击或长按，再点另一控件或按系统返回。两轮中每次进出前的画面差异须达到 40%，且至少一侧页面在两轮之间的差异低于 40%。每个请求独立比较当前观察与上次入口，主体变化不超过 20% 时才显示「提醒：同一组操作已完成 {N} 轮。若已满足用户要求，可用 answer 汇报结果。」N 只计已采纳的完整往返，重试和并行请求不增加轮数。仍在中间页时不提示。可在 `request.cycle_feedback` 查看提示。它不隐藏历史、不拒绝动作，也不改变结束审阅。

循环诊断独立运行。若最近两组已采纳动作以 2–6 步为周期重复，且本步与上一周期对应位置的主体画面变化不超过 8%，框架会在非等待步骤记录 `action_cycle`，包含周期、重复次数、动作类型和变化比例。连续重复同一动作不计入。用 `specuframe report` 查看 `action_cycles` 和 `load_after_wait` 汇总。

## 回放和比较

按[快速开始](../README.zh-CN.md#快速开始)运行离线模拟后，可用 `python examples/scheduler_matrix.py` 检查不同实例数、预填充、历史压缩和调度方式的组合。

点击后默认从收到回执的第 50 ms 开始检查画面，等待上限为 150 ms，取帧与调度可能产生额外开销。`device.stable_click_transition` 控制大范围变化后的稳定性检查，`device.early_click_settle` 允许局部更新稳定后提前结束等待。两者默认开启，均不影响动作下发前的校验。

`specuframe report` 的 `click_settle_reasons` 分别统计单帧变化（changed）、连续帧稳定（stable_large、stable_small）、到达等待上限（deadline）和尺寸变化（geometry）。`milliseconds.click_settle` 是点击回执后的等待耗时。持续推理模式下它约束采纳前的复核，模型请求可能已经发出。

`click_breakdown_ms` 统计相邻点击之间的六段耗时。依次为上次点击到回执、回执到首个请求、首个请求到获胜请求发起、获胜请求到校验开始、校验、校验结束到下发。各段平均值可相加。仅计入时序完整且无重叠的样本。持续推理时，重叠的点击仍计入 `click_mean_ms`。校验还可在 `milliseconds.reference` 和 `milliseconds.compare` 中分别查看取参照帧和比较的分布。

```bash
specuframe replay --config configs/sf-s1.toml --trajectory /path/to/execute.jsonl
specuframe report runs/SESSION_ID
```

轨迹回放读取同目录截图和历史工具调用，按已记录的动作顺序驱动运行时，使用该步截图作为复核帧。需要完整、步号连续、以结束或求助收尾的记录。这可以发现格式、坐标和历史构造问题。它无法重现当时的页面过渡，也不能测量真实模型的准确度或延时。

`session.jsonl` 记录用户消息、已采纳工具和回执、有效建议、摘要检查点、正式答复。`trace.jsonl` 使用进程内单调时钟，记录请求、验证、获胜、设备下发、预填充等待及换班。统计相邻点击时只计算同一轮指令中相邻的两次点击下发。

`cache.shared = true` 要求事先配置兼容的服务端 KV 连接器。客户端核对模型名、根路径、上下文容量及各服务的 `/metrics`，使用会话内一致的图像标识，仍按实例独立维护图片上传确认。关闭时记录可获得的服务器外部缓存计数器差值。服务端计数可能包括其他客户端，不能由此断言某个请求命中远端。仅有该开关无法在服务器上安装或启用连接器。前缀排序是客户端估计，实际命中以模型服务返回的 usage 及后端观测为准。

## Running SpecuFrame

Start with the [offline replay](../README.md#quick-start). To test scheduler combinations, run `python examples/scheduler_matrix.py`. Run the test suite with `python -m unittest discover -s tests -v`. Some adapter tests require the optional live dependencies.

Use the session ID from the replay to run `specuframe report runs/SESSION_ID`. Inspect `trace.jsonl` in that directory for request launches, validation, and dispatch events. Simulated timings are for debugging only.

### Action admission

SF-S2 shares one launch clock across instructions within a live session. Each new instruction cancels outstanding predictions and resets feedback. By default, SF-S2 discards late predictions and requests launched before the previous action’s successful receipt. The latter carry `before_receipt` in the trace, even if they finish later. They never enter validation, retry counts or terminal review. After the receipt, new requests can receive repeat and cycle hints and supply intermediate frames for dynamic taps. Validation and repeat recovery follow SF-S1 rules once the page wait ends.

Set `executor.reuse_cross_step = true` to opt into revalidation of eligible late taps. In this mode, speculative predictions remain eligible and the scheduler waits until the page wait ends to collect dynamic tap observations, issue hints or detect stalled sequences.

Both schedulers require a reference frame and matching dimensions. The following exceptions apply only to current-step predictions.

- A page change of 30% rejects `answer` and `interact`. The threshold for `wait` is 40%. Consecutive predictions of the same tool can skip that check once the input frame is strictly newer than the first rejected reference in this step. A second prediction from an overlapping frame still undergoes normal validation. After two consecutive visual rejections, the third proposal for the same tool qualifies even with an overlapping frame.
- `open` skips page-change checks. `Back` and `swipe` also skip these checks when repeating the previous executed tool or immediately following `answer`, `interact` or `wait`. Swipe direction and region can change across steps.
- `type` and system keys (back, home, recents) require less than 40% change in the screen body. A swipe passes if either the body or gesture region changes by less than 40%. After two consecutive page-change rejections in one step, a third matching proposal skips this check. Replicas share the count in validation order. The third input may predate the first rejected reference.

Text and key names must match exactly. Swipes must share the dominant direction, with both endpoints within 80 units per axis of both earlier proposals on the 0–1000 scale. Only the winner executes. A new step, a changed action or a missing or incompatible reference resets the count. Late proposals never contribute. Multi-step repeat detection tracks accepted actions separately.

The `validate` event reports the original rejected frame ID in `retry_after` and the applied exception in `page_exemption`. Look for `third_action_retry` for a third matching proposal.

### Click and long-press admission

Clicks and long presses share local pixel and text checks, dynamic admission, retries, post-wait load checks and cross-step revalidation. A change of tool or press duration resets the retry count. An omitted duration counts as 0.8 seconds. The dynamic check (D) can admit a rejected click. The OCR layout check only logs a recommendation.

#### Dynamic content (D)

`device.dynamic_click` defaults to true. When local pixels and text cannot confirm a tap, the validator can reuse an intermediate observation from a parallel request or the input from a rejected nearby tap in the same step. Motion must stay localized in both intervals with at least 40% overlap of the moving grid cells. All three portrait video frames need timestamps, luminance and completed OCR with no text at the tap. The check never waits for another frame. Only eligible current-step observations contribute. Near the previous tap or press, matching OCR text alone cannot qualify a target. Unlabeled targets remain eligible for dynamic admission and same-step retries. Look for `dynamic_intermediate` or `dynamic_retry` in the `click_rule` field of the `validate` event.

On the 140×304 luminance image, each interval needs at least 8 pixels with a luminance difference above 16 inside the central 12×12 patch. The screen body retains a 12% maximum change with no minimum, allowing small playback indicators.

#### Same-step click retry

`device.click_retry` defaults to true and requires `device.dynamic_click`. SF-S1 and SF-S2 count consecutive proposals across all replicas in validation order within a step. After two rejections at the same location, the third matching proposal can qualify even if its input predates the first rejected reference. Each candidate still needs its own valid reference with a positive video timestamp difference of at most 500 ms.

The tap must stay within 20 horizontal and 12 vertical units of both the initial and preceding proposals on the 0–1000 scale. A new step, a different tool or target, or a body change of at least 40% breaks the sequence. The tap may remain unlabeled or show the same OCR text across all three input and reference pairs. Text appearing, disappearing or changing within a pair, or unreliable evidence, resets the count. The previous executed action never counts toward the three proposals. Look for `third_click_retry` in the trace. Repeated predictions can still open an ad or pause playback. Set `device.click_retry` to `false` to disable this exception independently.

#### OCR layout (logging only)

Both schedulers reuse the input and reference frames for current-step clicks that passed validation near the previous tap. The check flags a potential page switch when text at the tap does not match, at least 5% of the body changed, and fewer than 20% of at least eight original OCR labels remain in place. Normalized label centers must differ by less than 40 horizontally and 25 vertically on the 0–1000 scale. This runs independently of D.

Look for `ocr_layout` in the `validate` event for frame IDs, timing, reason and computed metrics. A `would_reject` value of `null` indicates insufficient evidence. Other candidates omit this field. The `ocr_layout` section of `specuframe report` summarizes these observations.

#### Page loads after a wait

`device.check_load_after_wait` is on by default. After a `wait`, a current-step `click` or `long_press` that passes normal validation gets an extra check if both frames have completed OCR. The check counts labels centered at y=45–955 on the 0–1000 scale with at least two alphanumeric characters, including Chinese characters.

If the count at least doubles, increases by at least eight and the screen body changes by at least 12%, the scheduler drops the click (`loaded_after_wait`) so the executor can use a fresh frame. It also drops in-flight clicks based on frames older than that reference (`stale_after_wait`). The check triggers at most once per step and adds no sleep or OCR wait. See `validate.load_after_wait` in `trace.jsonl` for frame IDs, counts, visual change and timing.

### Repeated actions

Qwen4 runs with thinking disabled. Action requests use `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0`, `presence_penalty=0` and `repetition_penalty=1`. Cache warmup uses temperature 0.

With `executor.repeat_feedback` enabled (the default), the executor gets a short hint after two nearby clicks or two similar swipes with little visible progress. The check uses existing images and any available OCR. The hint is a separate `user` message immediately after the current observation. It applies to this request only and stays out of session history. It never blocks a gesture or adds a model call. With cross-step reuse off, SF-S2 starts checking for hints at the first launch after a successful receipt. Inspect `repeat_feedback` on each `request` event or set the option to `false` for a comparison.

For taps and long presses, the local patch must remain stable. If the screen body changes by more than 10%, the detector checks a full-width band extending 12% of the screen height above and below the tap, excluding system bars. It requires at most 3% pixel change, a unique matching target label and stable positions for at least 70% of unique labels, including one on another row.

The click hint reports only the number of consecutive clicks at the same location. Each request carries only the latest hint. Only accepted clicks count. Parallel requests and retries do not increase the count. A visible change, a different target or another action resets the count. Swipe hints keep the same wording.

`executor.repeat_recovery` independently enables recovery. Both example profiles enable it. Configurations that omit the option leave it off. Set both options to `false` to disable hints and recovery.

Every request in a step uses the same full history, including repeated actions, observations and receipts. The trace field `omitted_steps` stays at zero. Regular context compaction remains independent. Recovery checks for two similar actions with little visible progress. It applies to nearby taps, nearby long presses of equal duration, swipes with similar directions and endpoints, repeated launches of the same app and repeated presses of the same system key.

A candidate must pass normal validation first. If it repeats the stalled action and the reference still shows little progress, the scheduler rejects the first such candidate per step and allows the second. All instances share the count. Candidates that fail normal validation do not count. SF-S2 applies recovery only to eligible current-step requests. Inspect `repeat_count` and `omitted_steps` on requests, `repeat_attempt` and `repeat_fallback` on validation events, and the rejection reason `stalled_repeat`.

With `repeat_feedback` enabled, the reminder after two or more matching round trips reports the number of completed rounds and suggests using `answer` if the user’s request has been fulfilled. Only accepted actions count toward a round. Retries and parallel requests do not increase the count. Each trip starts with a tap or long press and ends with another control or system Back. The entrance and intermediate screens must differ by at least 40% on both trips. At least one of those screens must change by less than 40% between trips. Each request gets the hint only if its observation differs from the last entrance by at most 20% of the screen body. Inspect `request.cycle_feedback` in the trace. This hint leaves history, admission and terminal review unchanged.

Cycle diagnostics run independently. When two consecutive groups of 2–6 accepted actions match and the screen body changes by at most 8% from the corresponding point in the previous cycle, a non-wait step can emit `action_cycle`. The event includes the period, repetition count, action types and visual change. Repetitions of a single action are excluded. See `action_cycles` and `load_after_wait` in `specuframe report` for totals.

### Live deployments

Install the client with `python -m pip install -e '.[live]'`. You need compatible model services and either an Android bridge with video capture or a direct-connect app. These components are external to this repository.

- **Models.** Set a distinct endpoint for each executor instance in the [SF-S1 profile](../configs/sf-s1.toml). Set `DEEPSEEK_API_KEY` for the Helper or disable it with `helper.enabled = false`.
- **ADB.** Set `SPECUFRAME_PHONE_DIR` to the bridge directory (default `~/.local/share/specuframe/phone`). Both schedulers default to F80 swipes. Place a compatible JAR in `glide/glide.jar` under that directory. For a legacy D JAR, set `swipe_gesture = "d"` under `[device]`. Without a JAR, use `swipe_gesture = "adb"`. Direct connections rely on the app for gestures.
- **OCR.** Set `device.video_ocr = false` if you do not have a compatible OCR engine.

Check service endpoints and supervise the device. Model providers may receive instructions, screen images, and extracted text. Keep credentials, pairing material, and session logs private.
