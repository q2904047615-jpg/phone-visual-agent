# 通用手机视觉 Agent 网页控制台

网页控制台是 Universal Agent 的当前服务入口，不包含固定 App 工作流、后台兼容
worker、旧任务队列或旧语义执行接口。

## 启动与配置

用户自行双击根目录 `启动机械臂网页控制台.cmd`。Agent 不得启动、停止或重启卖家
`main.exe`。

视觉模型配置：

- `DASHSCOPE_API_KEY`：访问凭据；
- `VISION_MODEL`：正式模型固定为 `qwen3-vl-plus`；
- `VISION_MODEL_BASE_URL`：可选服务地址。

正式运行只要求 Qwen 配置；DeepSeek 不再是启动依赖。密钥不写入报告、不输出到终端，也不通过临时
HTTP 命令传递。

### 本地回归依赖

网页层依赖由 `requirements-web.txt` 声明；机械/图像层还依赖本机已有的 Python 图像及 Windows 环境，不应将该文件当作从空系统安装全部硬件依赖的保证。前端浏览器合同测试的 Node 依赖由
`package.json` 与 `package-lock.json` 固定；首次运行前在 `poc` 目录执行：

```powershell
npm ci
npm test
```

`npm test` 依次运行不启动浏览器的协议测试和 Playwright 浏览器合同测试。真实模式启动脚本
使用 `agent_api_cli.py bootstrap` 校验当前服务的 OpenAPI 与认证，不再硬编码探测某个业务路由。

### ADB Keyboard 文字 transport

`ROBOT_ADB_KEYBOARD_REGISTRY` 可指向本机 ADB Keyboard JSON 注册表；未设置时读取
`adb_keyboard_registry.json`（仓库默认不提供，缺失时文字 transport 不可用）。每个启用设备只能登记一个固定 profile、一个固定 ADB 可执行文件和
一个固定 serial。最小结构为：

```json
{
  "version": "2026-09-02-adb-keyboard-runtime-v1",
  "devices": [{
    "profile": {
      "protocol_version": "2026-09-02-adb-keyboard-v1",
      "profile_id": "adb-keyboard-device-local-01",
      "device_id": "device-local-01",
      "adb_serial": "REPLACE_WITH_ADB_SERIAL",
      "enabled": true,
      "capabilities": ["append_text", "clear_text"],
      "command_timeout_seconds": 10.0
    },
    "adb_executable": "C:\\path\\to\\platform-tools\\adb.exe"
  }]
}
```

可从 [`adb_keyboard_registry.example.json`](adb_keyboard_registry.example.json) 复制本机注册表。ADB
Keyboard APK 必须先安装、在系统输入法设置中启用，并选为当前输入法；运行时只读核对这三个条件，
任一不成立都在广播前以 0 动作停止。输入只执行一次固定 `ADB_INPUT_B64 --es msg <UTF-8 Base64>`
广播，清空只执行一次固定 `ADB_CLEAR_TEXT` 广播。两者互不隐式组合，失败不重试、不回退机械键盘。
广播完成只算 transport 回执；正文和高层完成仍由动作后新截图进入 Runtime/Verifier 判断，Qwen 只提供模型网关观察建议。

Visual Agent Companion IME、TLS bridge、配对、editor session 和旧注册表自 2026-09-02 起永久退役，
不再由项目 API 导入、启动或作为回退路径。ADB 可执行文件、serial、IME ID 和广播 action 均由本地
可信代码与注册表固定，Model Gateway（当前可用 Qwen）、网页和任务文本不能提供任意 ADB/Shell/Intent 参数。

可选 App 包名直启配置：

- `ROBOT_APP_PACKAGE_REGISTRY`：指向本机可信的 JSON 注册表；未设置时读取
  `app_package_registry.json`（仓库默认不提供，缺失时 `launch_app` 不可用）；
- 可从 [`app_package_registry.example.json`](app_package_registry.example.json) 复制并按本机设备填写；不要提交真实 serial、IP 或用户目录。
- 注册表按 `device_id` 绑定固定 `adb_executable`、`adb_serial`、App alias、opaque
  `launch_ref` 与 Android package；只有 `enabled=true`、ADB 文件存在、serial 非空且当前
  App 唯一匹配时才开放 `launch_app`；
- 用户目标、Qwen 和网页请求都不能传入 package、Shell、Intent、组件或任意命令。能力未配置或目标未登记时，
  不生成直启候选，仍按当前截图寻找 App 图标；
- 仓库默认注册表保持关闭。启用前应由设备维护者核对 ADB serial 和包名；可信 `launch_app` 只验证
  注册表绑定和 transport 回执。直启后必须重新截图，页面、下一动作和 `finish` 仍须经过下一次 Planner
  绑定的 ToolIntent。系统包名不形成第二完成裁决，也不能把 ADB 返回码当作高层任务成功。

### 证据生命周期

每个任务仍保存完整截图历史，模型请求不会因为配额而静默截断。服务启动时会删除超过保留期的非活动
证据目录；可用 `ROBOT_EVIDENCE_RETENTION_SECONDS`、`ROBOT_EVIDENCE_MAX_BYTES` 和
`ROBOT_EVIDENCE_MAX_RUN_BYTES` 调整总目录与单任务配额。达到配额时任务报告明确的存储错误并停止写入，
不会伪称模型已经收到完整历史。

### 卖家系统多机位

卖家 `main.exe` 的 1～10 号按钮对应机位配置。网页顶部提供 1～10 号机位按钮，点击后通过
`POST /api/device/{device_id}/machine-position` 在硬件锁内切换卖家控制端，并刷新当前摄像头画面；
任务执行中禁止切换。`device_registry.json` 中每个设备可选 `machine_position`（1～10）；任务开始时项目
在首次真实观察前选择该机位，然后使用该设备的 `calibration_path`。机位选择只发生一次，不会在每轮
观察或只读预览时移动机械臂。

`machine_position` 必须与卖家 `me_config` 下的机位 JSON、控制端摄像头绑定和该手机的物理安装位置一致；
未知串口、标定文件或机位编号不要写入正式注册表，先在模拟模式和只读 doctor 中核对。

## 当前公开能力

- `GET /api/session`：读取本地控制会话元数据；
- `GET /api/apps`：读取通用 Agent 能力说明；
- `GET /api/device`：读取设备、控制器、相机、占用和协议状态；
- `/api/agent/generic-scene/*`：四帧只读场景观察；
- `/api/agent/capability-acceptance/*`：通用动作能力验收；
- `/api/agent/generic-supervised/*`：一次一动作的通用任务闭环；
- `POST /api/stop`：请求当前项目控制器停止；
- `/api/preview.jpg`、`/api/preview.mjpg`：只读预览。

完整方法、路径和请求体必须以运行中服务的 `/openapi.json` 为准。本地命令行只使用
`local_agent_api_client.py` 或 `agent_api_cli.py`，不得手写通用 Agent HTTP 请求。

## 执行合同

每次 Model Gateway 调用只处理当前新截图，并在同一响应中发布 scene 与一个推进当前目标的 `action`，或以同帧
证据报告 `finish` 候选。Planner 将候选绑定为唯一 ToolIntent；当前没有最终控件、需要中间导航或单步不能完成高层目标时仍必须选择推进动作；
Qwen 不再拥有普通语义停止状态。
点按 `action` 只绑定同帧 decision.target/tap_point；非点按绑定该动作需要的当前元素、字段或方向。本地不得另建候选目录、排序或替模型改选。执行一次后必须取得下一张
新截图再调用 Model Gateway；`matched` 只证明刚才动作符合预期，只有 Runtime/Verifier 在当前截图上接受绑定的 `finish` 才推进高层目标。
目标变化后必须按新目标重新截图，禁止预取后继目标上下文、缓存上一轮 decision 或复用旧坐标。执行前
画面已变化且尚未产生物理动作时，丢弃旧 scope 并把新截图交给 Planner/Model Gateway；已经执行动作后同样只把新截图交给
Planner 重新签发 ToolIntent，不进入本地 corrective selector。Model Gateway 同时接收整任务和实际执行历史，不再调用 DeepSeek 或固定子目标。
受信任包名直启只是可选的单次设备 transport，不绕过同一 canonical、scope、执行回执和动作后新观察；
App 内部操作继续完全使用当前视觉闭环和机械臂。
文字输入时，`input_structure.application_inputs[*].text` 是当前应用输入内容的唯一视觉权威；scene 输入元素只是可选页面上下文，不要求重复正文、标签、状态或几何重合，也不得否决正文。
配置 ADB Keyboard 的设备只使用该设备唯一的非机械文字 transport；广播回执只证明 transport 接受命令，
仍须通过动作后的新截图验证输入结果。输入失败不得自动改用机械键盘重输。
发布内容、发送消息或评论、登录/身份认证和付款/资金交易要求用户先确认，其余合法动作按任务授权自动执行。

输出证据默认位于 `output/web/`。报告必须区分代码测试、Mock/离线结果和真机结果。

## 当前代码分层

项目采用轻量、渐进式 DDD 模块化单体，不拆微服务。正式业务切片已经迁入 `agent/`，根目录只保留受 allowlist 约束的 interfaces/tools/evals：

- `agent/domain/` 定义轻量目标、当前 UI scene、canonical action、Controller 硬校验、瞬时 typed 文字事务及设备/会话/风险不变量；
- `agent/application/` 管理整任务及实际执行历史，把 Model Gateway scene/input/decision 交给 Planner 封装为 ToolIntent，并编排一次观察、一次执行和下一张截图；
- `agent/infrastructure/` 提供 Model Gateway provider（当前可用 Qwen）、场景观察、单动作执行 adapter、Robot/Replay 执行、设备独占、文件系统证据持久化、相机/动作协调、标定/方向门和设备控制器注册表；
- `web_app.py` 是入口和组合根，HTTP/Pydantic 转换在 `web/` 的路由模块里，共享对象在 `web/shared.py`。

正式运行不存在 selector、动作后 replan、持久视觉/输入 lineage、decision cache、scene-only decision
回退或第二完成裁决。不得为目录整齐增加转发包装、兼容开关或第二套权威。
