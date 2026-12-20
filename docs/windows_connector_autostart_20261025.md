# Windows 连接器登录自启与恢复记录

日期：2026-10-25。用户明确要求恢复连接器并设置自动启动。

## 结论与运行边界

已验证可行：Windows 当前用户交互式计划任务启动、HTTPS 连接恢复、设备状态回传和网页机位按钮恢复。实际注销/重新登录、重启 Windows 后的触发尚未演练；不能把任务配置存在说成已经完成重启验收。

启动前没有运行中的连接器、活动 Runtime 会话或在途物理命令；云端仅有网页生成的 device_status 查询。本机三个设备/物理控制租约均空闲。已有 PhoneVisualAgent-InteractiveAPI 任务属于 6e64，保留且未停止或更改。连接器仍使用原有设备独占机制。

公网 current 仍为 `/opt/phone-agent/releases/20261023-21696e1/poc`，连接器协议 v2。f064 开发分支已有未部署的 v3，不能直接启动旧的、从当前开发目录导入模块的临时启动脚本。本次从 Git 提交 `21696e16e26a892a0f4fc6382c3be06f75b42599` 导出独立发布包；没有升级云端、降级开发分支或加入协议兼容分支。

## 已安装配置

- 任务名：`PhoneVisualAgent-DeviceConnector`。
- 位置：`C:\Users\Administrator\AppData\Local\PhoneVisualAgent\connector`，不依赖开发工作树在运行时保持不变。
- 运行用户：当前 Administrator，InteractiveToken、Limited，使用 pythonw.exe 隐藏运行。登录 Windows 后延迟 20 秒启动；不是登录前的 Session 0 服务。卖家控制端需要用户在同一交互桌面打开并保持展开；连接器不启动、停止、点击或重启 main.exe。
- 异常退出后间隔 1 分钟重试，最多 999 次；任务无运行时长上限，允许电池模式，MultipleInstances=IgnoreNew。
- 初始 SSH 读取失败由启动器自己重试（2 秒起、最长每 60 秒一次，直到连上）；2026-12-20 重启实测：任务计划没有在程序报错退出后重新启动它，上一行的 999 次重试不能依赖。运行中的 HTTPS 网络故障沿用 1～15 秒退避。认证/协议拒绝退出并记录固定错误码，不吞错继续执行。
- 凭据通过既有 SSH 连接读取到进程内存；不进入参数、配置 JSON 或日志。日志只记录固定事件、HTTP 状态码或异常类型，256 KiB × 4 文件轮换。
- 启动校验本地 REVISION 及远端实际 release 路径，避免新版服务和旧本机连接器未经验证地混用。未来升级需要配套更新固定发布版本。
- 原 `poc/output/connector-live/windows.sqlite3` 通过 SQLite backup 复制到独立目录，保留全部 3,840 条交付记录、未知结果和防重放记录；完整性为 ok。旧账本保留备份用途，不再是当前运行账本。

## 验证

1. 新启动器 5 项测试以及既有连接器 24 项测试：共 29 项全部通过。覆盖匹配版本、错误版本、SSH 失败、空凭据、错误日志脱敏，以及原有一次交付/未知效果不重放合同。
2. 初次沙箱测试出现临时目录 PermissionError，29 项报告 49 个错误（包含清理错误）；在正常用户权限下原样重跑后 29 项通过，属于环境权限问题。
3. PowerShell 安装脚本解析通过；安装后从 Task Scheduler 读取实际 principal、触发器、重试/多实例/时限设置，与上述配置一致。
4. 固定发布包导入得到协议 `2026-10-23-remote-device-connector-v2`，依赖可导入；启动器日志记录对应完整 revision。
5. 实际任务启动后进程为 pythonw.exe。再次 Start-ScheduledTask 后仍为同一个 PID、一个实例。
6. OpenCLI 当前网站会话保持 local-owner，controller_online=true、camera_online=true、error=null、active_tasks=[]，10 个机位按钮全部可用。未点击任何机位或手机控件。
7. 新账本仅新增状态查询与预览，存在 capture_preview completed/ok=true/acknowledged=1；浏览器 naturalWidth=0 的显示问题仍单独核对，不能以回执代替可见画面。
8. 后续复查原 pythonw.exe PID 20648 仍在运行；日志记录数次 transport_unavailable 后约 1 秒 transport_reconnected。当前账本相对安装时仅新增 capture_preview 与 device_status，没有机械动作。短暂暂停网页预览轮询的诊断已自动恢复；网页会话再次经正常 GitHub 入口登录后设备在线、10 个按钮可用，图片宽高仍为 0。该现象不属于连接器启动失败，具体图片显示根因尚未定位。

二号机位实际落点、网页旧机位记录与控制端重启后默认一号的同步问题、网页控制令牌自动恢复缺陷不在本批自启实现范围内，仍待修复/验收。没有调用模型，没有发送手机动作，没有重载公网服务。

## 安装与回退

源码：`poc/scripts/install_windows_connector_autostart.ps1`、`poc/scripts/windows_connector_start.py`。安装器要求显式传入发布 ZIP、完整 SHA、Python 路径、既有账本、SSH 配置及远端发布路径；已有任务或目标目录时拒绝覆盖，应先检查后再更新。安装与启动分开执行。

只取消以后自启（不停止当前连接）：

```powershell
Disable-ScheduledTask -TaskName 'PhoneVisualAgent-DeviceConnector'
```

若需停止或移除，先确认云端和本机没有在途动作，再停止该精确任务并注销它；保留独立目录、账本、日志和发布包，不删除数据。不恢复旧临时脚本与新任务并行运行。

任务 XML 快照位于安装目录的 `scheduled-task.xml`；运行日志为 `connector.log`，配置文件为 `config.json`（无密钥）。本批只创建本地提交，不推送 GitHub。
