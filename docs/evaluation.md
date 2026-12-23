# SpecuFrame 批量评测

[English quick start](#english-quick-start) · [评测配置](../configs/evaluation.toml) · [运行指南](running.md)

`evaluate` 使用正式的 SF-S1 或 SF-S2 运行时。每次尝试新建会话，批内复用设备通道。评测程序不向任务原文增加要求。原有 `benchmark` 仍保留，适合只需要逐条调用并输出结果的场景。

## 准备数据

接受 JSON 数组或逐行 JSON。先用模拟模式走通记录、续测和报告流程。

```bash
cat > /tmp/specuframe-sample.json <<'JSON'
[
  {
    "task_id": "calc_1",
    "task_name": "打开计算器，计算 37 乘以 24。",
    "app_name_CHN": "计算器",
    "evaluation_checks": {"reply_contains": ["888"]}
  }
]
JSON
specuframe evaluate /tmp/specuframe-sample.json --config configs/sf-s1.toml \
  --evaluation configs/evaluation.toml --output runs/demo --simulate
specuframe evaluate-report runs/demo
```

- 每行要求唯一的 `task_id` 和非空字符串 `task_name`。模拟模式只用固定动作和模拟回复验证程序，跳过任务评分规则。不会调用手机或模型。
- 默认允许跨应用操作，任务无需声明目标应用。仅在启用 `guard` 和 `restrict_apps` 时，真机评测才要求目标应用，按 `package`、`app_name_CHN`、`app_name` 的顺序选择第一个非空值。此时可用 `allowed_packages` 数组补充允许的应用。
- 用 `--tasks calc_1 calc_2` 选择任务并指定顺序，省略时执行全部。用 `--repeats 2` 依次运行两轮。先加 `--dry-run` 检查数据格式和实验计划，输出配置摘要，不连接设备、不写入结果。它无法检查设备是否安装目标应用。

## 真机运行

先按[设备接入说明](running.md)启动兼容的 ADB 设备桥、视频流和模型服务，确保手机已解锁。评测本身不会读取 PIN、解锁手机、启动桥或调整系统权限。真机操作会发送可见截图和文字至已配置的模型服务。首次运行建议用独立测试设备核对应用、弹窗和日志。

```bash
specuframe evaluate /tmp/specuframe-sample.json --config configs/sf-s1.toml \
  --evaluation configs/evaluation.toml --output runs/phone-01
```

评测 TOML 和模型 TOML 分开管理。命令行 `--output` 指定独立批次目录。批次结束会自动生成 JSON 和 CSV。每次尝试在 `index.jsonl` 写入 start 和 done。运行目录还包含屏幕图像、OCR、工具参数等敏感数据，请留在受控存储中。

### 环境与权限

- 省略评测 TOML 时默认 `reset = "none"`，保留当前页面。示例配置使用 `"home"`，每次尝试前后回到指定桌面。请将 `home_package` 改为实际桌面包名。评测器不会发送媒体暂停键。返回桌面后是否继续播放由应用和系统决定。
- **仅限专用测试机**。显式配置 `reset = "recents"` 后，程序会在每次尝试前回桌面，并移除 Android 主用户的全部普通最近任务，包括其他应用，可能丢失未保存状态。该逻辑基于小米设备的 recents 格式，会复核桌面和清理结果。不会清除应用存储、登录状态或服务端个性化数据。
- `guard = true` 保留工具、系统键、滑动起点和敏感文字检查。应用范围与系统弹窗可单独设置。默认 `restrict_apps = false`、`dialogs = "agent"`，评测器不逐步查询前台应用，Agent 自行处理系统弹窗。
- 如需限制，设置 `restrict_apps = true` 可限定目标应用范围。设置 `dialogs = "dismiss"` 只允许返回或点击已识别的拒绝、关闭等按钮，其他操作会收到未下发反馈。`dialogs = "stop"` 会拦截已识别的系统弹窗操作。开启任一限制后，操作前无法识别前台会停批。
- OCR 可能漏字，页面可能在检查后变化，策略无法保证绝对安全。前台检查发生在动作下发前，不提供持续的屏幕隐私过滤。`guard = false` 关闭评测动作拦截，不会关闭 Agent 的视觉校验，也不会禁用环境重置。两种配置的时延应分开比较。
- `timeout_s` 限制单条指令运行时长，设为 0 关闭。上限不包含创建会话、环境重置、等待已发出的设备操作收尾、结果导出。

### 中断与恢复

在原命令后加 `--resume`，仅执行尚未启动的任务轮次。数据、顺序、配置和模拟模式须与原批次一致。相同目录禁止并行写入。独立运行其他配置请换输出目录。

- 只有模型初始化或推理异常且没有采纳步骤时才会按 `retries` 自动重试。每次尝试均保留。超时、设备回执未知、环境异常或清理失败会停止当前批次，先检查手机。
- 只记录了 start 的轮次在报告中标为中断。确认可以重新执行后，额外加 `--retry-failed` 可为失败与中断轮次创建新尝试。会从任务原文重新开始，可能重复已生效的操作。正常结束、申请接手、达到步数上限、策略拦截不会被该选项重跑。
- 状态包括 `completed`、`handoff`、`step_limit`、`policy_blocked`、`device_error`、`model_error`、`environment_error`、`runtime_error`、`timeout` 和 `interrupted`。设备桥批次预检错误另记在 `setup.jsonl`，不占用任务次数。

## 评分、时延与轨迹

`evaluation/summary.json` 同时给出全部尝试和已结束轮次（正常答复、接手和步数上限）的统计。每次尝试单独计入。未执行的任务不作为已评样本。正常结束不自动判成功。按 `session` 关联评价，重试不会覆盖上一轮结果。

1. 可选的 `evaluation_checks` 接受三个非空字符串数组。`final_ocr_contains` 检查结束或接手时可用的最后一帧 OCR 是否包含全部指定字符串，作为目标完成度的代理指标。`reply_contains` 检查答复是否包含所有指定字符串。缺少对应证据时留空。`forbidden_tools` 记录已下发的禁用工具并判处理失败，未触发不自动判处理通过。这些规则只用于评分。
2. 将 `evaluation/reviews-template.csv` 复制为 `reviews.csv`。填写目标完成度 `goal`（pass / partial / fail）、系统处理 `handling`、答复准确性 `answer`（后两者 pass / fail）和评语 `notes`。人工填写优先于规则判定。缺少判断依据时留空。通过率为通过数除以该项已评数，partial 计入分母。PDF 以星号标出规则判定。
3. 用 `evaluate-report` 重新生成报告，原始日志不变。每次生成时都应传入要采用的评分文件。支持含有 `index.jsonl` 和独立会话目录的历史批次。旧记录不含的指标保持空缺。

```bash
python -m pip install -e '.[pdf]'
python -m playwright install chromium
specuframe evaluate-report runs/phone-01 --reviews runs/phone-01/reviews.csv --pdf
```

PDF 需要系统中文字体，生成时使用离线浏览器。不需要人工评分时可省略 `--reviews`。结果位于 `evaluation/trajectory.pdf`，包括汇总、动作落点、工具、当步提醒、Helper 建议及最终回复。

- `attempts.json` 和 `steps.csv` 提供分轮与分步数据。`steps` 为已采纳步骤，`sent` 只计回执明确标为已下发的动作，`waits` 与结束或接手提议 `terminal` 单列。
- `click_ms` 使用连续且已下发的点击之间的框架调度时间，兼容旧实验。`adapter_click_ms` 使用检查后进入设备适配器的时刻，不能代表手机真实触摸时刻。`policy_ms` 独立记录权限检查耗时。跨步采纳不强行填入同一步决策时延。
- `click_lengths` 只描述相近坐标连续点击长度，`abab_windows` 为相邻四步的交替匹配窗口数。不能直接用于判定无效操作。另看运行时实际触发的提醒与循环事件。
- `candidates = true` 导出 `candidates.jsonl`。可用 `save_frames = false` 禁止额外存储候选图像，不影响正式会话本身的步骤截图。输入帧、校验参照帧和已采纳步骤分别记录。中断可能导致候选记录不完整。

## English quick start

Use the sample above with `--simulate` to exercise the harness offline. Use `--dry-run` to inspect a plan. Live evaluation requires a prepared, unlocked ADB test device, a compatible bridge and model services. By default the agent can switch apps and handle system dialogs. Tool and sensitive-label checks remain enabled. The harness sends no media pause commands. The sample profile returns to the configured home launcher. Opting into `reset = "recents"` removes **all** standard recent tasks for Android user 0. Screenshots and action logs may contain private information.

Use `--resume` with the same inputs to skip started attempts. Only request `--retry-failed` after checking for side effects. Copy the generated review template, grade goal completion, handling and answer quality separately, then run `evaluate-report` with the copy. Missing grades stay unscored. PDF generation is optional and runs locally.
