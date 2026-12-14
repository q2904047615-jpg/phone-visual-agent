# 公网预览加载被轮询打断

2026-10-25。用户要求修复反复出现的网页黑屏。

## 根因与修改

本批只修改 `refreshPreview` 和前端资源版本号。旧网页每 700 ms 重写 img.src；网络/回传耗时超过刷新间隔时浏览器取消尚未完成的图片。线上观察到 completed 取图回执和 HTTP 200，却反复 naturalWidth=0；截图确认预览框黑屏。这不是凭“设备在线”就能排除的问题。

在隔离浏览器把图片响应固定延迟 1.8 秒，旧实现等待 5 秒仍不能显示，定向测试失败；修复后约 2.2 秒显示。新增请求以账号 epoch、device_id、machine_position 为绑定；同一绑定正在加载时等待，最多 30 秒后允许重试，失败完成后下轮重试。账号/设备/机位改变立即换图，不等待旧请求。不改动作、模型、权限或后端协议。

## 验证与发布

- 隔离网站 6 项通过，包括慢图、失败重试、机位切换、加载中退出登录及已有跨用户隔离。
- 完整 npm test：68 项通过、0 失败。未调用模型或执行手机动作。
- 发布前公网 app.js/index.html 与 21696e1 基准哈希一致；app.js 除本批预览函数外与基准相同，避免发布开发分支未上线的远程工具 v3。
- 已发布本地提交 `13bd89b` 的两份静态资源，未重启 API、Runtime、连接器或卖家控制端。备份：`/opt/phone-agent/state/backups/frontend-preview-20261025-13bd89b`。原 current 仍为 21696e1，仅叠加此次前端修复；回滚只需恢复备份中的 app.js/index.html。
- 发布后 SHA256：app.js=`56039829fc4a65ba09c19d7238eccc4f0cea587e7d677ffbd6f6c02870290a52`，index.html=`ece7e90df55b6844615fe838fa292ef0b31f41b673bcc0f945afc647c2e35258`。中断后续查已再次核对，哈希与备份目录均一致。
- 发布后 OpenCLI 在当前用户标签页使用普通导航加载新资源（navigation.type=navigate，没有触发原 browser reload 的 API 重载行为）。账号保持 local-owner，设备在线、无活动任务，新预览函数已加载。
- 发布后的实际网页截图已目视确认右侧显示手机主屏，包含应用商店、设置、微信、支付宝等图标。证据：`C:/Users/Administrator/AppData/Local/Temp/agent-preview-before-fix.png`、`C:/Users/Administrator/AppData/Local/Temp/agent-preview-after-fix.png`，含私人手机画面，不进入 Git。
- 同一轮真实 img.load 观察约 14 秒记录 15 次成功、0 次 error，加载尺寸 810×1440，证明连续请求可完成。正在下一张加载时 naturalWidth 瞬时为 0 不能单独当成持续黑屏，应结合 load 事件与实际截图。未声称覆盖所有公网网络条件。
- 上述真实验收已完成，随后写入文档时自动审批额度不足，因此本次恢复工作补记证据；没有把中断后新的网页会话默认当成仍已登录。

## 未覆盖

控制端重启后机位状态同步、二号实际落点、控制令牌自动恢复为独立问题，不由本批预览修复宣称已解决。之前连接器自启已完成，不能以此替代图片可见性验收。
