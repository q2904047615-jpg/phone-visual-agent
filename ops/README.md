# 运维

线上只跑主线上的某一个提交：服务器和本机连接器始终是同一个版本，网站上显示的版本号就是这个提交的完整 git 哈希。不再手工往旧版本上拼补丁。

## 发布

在装着连接器的这台 Windows 电脑上，从仓库根目录运行：

```powershell
python ops/release.py deploy                 # 打包主线最新提交，传到服务器，在服务器上跑全套测试，到此为止
python ops/release.py deploy --yes           # 测试通过后，服务器和本机连接器一起切换
python ops/release.py deploy --commit <提交> --yes
python ops/release.py status                 # 服务器和连接器现在各跑什么
python ops/release.py rollback --name <发布名>  # 撤销某次发布，两边一起退回
```

- 只能发布已经合进主线的提交。
- 发布包名叫 `<日期>-<提交前 12 位>`，里面只有 `poc/`、`ops/`、`trial.json` 和 `REVISION`。服务器上放在 `/opt/phone-agent/releases/<发布名>/`，本机放在 `%LOCALAPPDATA%\PhoneVisualAgent\connector\releases\<完整哈希>\`。
- 有任务在跑、或者还有发给手机的命令没执行完，就不切换。
- 切换前会备份：服务器的 `current` 指向、两个 env 文件、运维脚本、systemd 配置、runtime 和 dispatch 两个库，都放在 `/opt/phone-agent/state/backups/release-<发布名>/`；本机的连接器配置和 `windows.sqlite3` 也各备份一份，文件名带 `.before-<发布名>`。
- 服务器切换后 90 秒内网站没恢复，会自动退回。连接器启动失败，两边一起退回。
- 服务器端的切换脚本是 `server/release_switch.sh`，以 root 运行。

## 服务器上的运维文件

每次发布都从同一个提交装到服务器上：

| 仓库里 | 服务器上 |
|---|---|
| `server/systemd/*` | `/etc/systemd/system/` |
| `server/phone-agent-backup` | `/opt/phone-agent/state/maintenance/phone-agent-backup`（每天 02:15 备份） |
| `poc/evals/production_backup.py` 等 | `/opt/phone-agent/state/maintenance/production-backup/` |
| `server/phone_agent_health.py` | `/opt/phone-agent/state/maintenance/phone_agent_health.py`（每 5 分钟检查） |
| `server/phone_agent_reminder.py` | `/opt/phone-agent/state/maintenance/phone_agent_reminder.py`（常驻，任务等用户确认时发提醒） |

## 健康检查和提醒

每 5 分钟检查一次：

- 网站能不能打开；
- 硬盘剩余是否少于 5 GB；
- 最近一次备份是否成功、是否超过 30 小时；
- 连接器是否超过 2 小时没连上服务器；
- 这台电脑上的备份副本是否超过 50 小时没更新。

某一项出问题时发一次提醒，一直没好就每 12 小时再提醒一次，恢复了也会说一声。

提醒发到哪里，写在服务器的 `/etc/phone-agent/alert.env` 里（root 所有，权限 600），可以只配一种，也可以两种都配：

```
# 企业微信群机器人
ALERT_WECOM_WEBHOOK=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=...
# 邮箱（SSL，例如 QQ 邮箱用 smtp.qq.com、465，密码填授权码）
ALERT_SMTP_HOST=smtp.qq.com
ALERT_SMTP_PORT=465
ALERT_SMTP_USER=发件邮箱
ALERT_SMTP_PASSWORD=授权码
ALERT_EMAIL_TO=收件邮箱
```

配好后发一条测试提醒：

```
sudo python3 /opt/phone-agent/state/maintenance/phone_agent_health.py --test-alert --env-file /etc/phone-agent/alert.env
```

两种都没配时，提醒只写进系统日志（`journalctl -u phone-agent-healthcheck`）。只看检查结果、不发提醒：`python3 /opt/phone-agent/state/maintenance/phone_agent_health.py --dry-run`。

## 等用户确认的提醒

任务停在发布、发送、登录或付款前等用户确认，满 1 分钟还没有回答，就发一条提醒，写明是几号手机、要做什么，并附上网站地址。同一个问题只发一次；同一任务再次来问会再发一条；发送失败每分钟重试。登录和付款任务不写任务原文，避免带出密码。

它是单独的服务 `phone-agent-reminder`，只读任务库，不碰任务；收件人和通道跟健康检查共用 `alert.env`（所以所有成员的任务都提醒到同一个邮箱）。改过 `alert.env` 后要重启它：

```
sudo systemctl restart phone-agent-reminder
```

看它发过什么：`journalctl -u phone-agent-reminder`。只看现在有没有任务在等、不发提醒：`sudo -u ubuntu python3 /opt/phone-agent/state/maintenance/phone_agent_reminder.py --dry-run`。

## 异地备份

`windows/pull_backups.py` 每天把服务器上最新的一份完整备份复制到这台电脑的 `D:\PhoneAgentBackups\`，核对文件大小，再把三个库还原到临时目录里做完整性检查，最多保留 7 份。用的是连接器的 SSH 设置，不需要新密钥。成功后会通知服务器，服务器的健康检查据此判断副本新不新。

安装或更新计划任务（每天 03:40，错过了开机后补跑）：

```powershell
powershell -ExecutionPolicy Bypass -File ops\windows\install_backup_pull_task.ps1
```
