const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const { chromium } = require("playwright");
const { execFileSync } = require("node:child_process");
const pythonCandidates = [
  process.env.PYTHON_BIN,
  path.join(__dirname, "..", ".venv", "Scripts", "python.exe"),
  path.join(__dirname, "..", ".venv", "bin", "python"),
  process.platform === "win32" ? "python" : "python3",
].filter(Boolean);
const python = pythonCandidates.find(candidate => !path.isAbsolute(candidate) || fs.existsSync(candidate));
if (!python) throw new Error("No Python interpreter found; set PYTHON_BIN for browser contract tests.");
const runtimeWire = JSON.parse(execFileSync(python,
  ["-B", "-X", "utf8", path.join(__dirname, "runtime_contract_fixture.py")], {encoding: "utf8"}));

const staticRoot = path.join(__dirname, "..", "static");
const taskFixture = require("./frontend_contract_fixtures/whole_task.json");
const qwenFixture = require("./frontend_contract_fixtures/qwen_whole_task_decision.json");
const requests = {
  start: [], approveEffect: [], confirm: [], next: [], auto: [], pause: [], cancel: [], stop: [],
  luckyPause: [], luckyCancel: [],
  capabilityStart: [], capabilityConfirm: [], capabilityPromote: [], capabilityCancel: [],
  restore: [], previewDevices: [], assets: [], startTokens: [],
};

test("machine position controls select a position and refresh its preview", { timeout: 30000 }, async () => {
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  let position = 1;
  let online = true;
  const submitted = [];
  try {
    await page.route("**/api/device", route => route.fulfill({ json: {
      controller_online: online, camera_online: false, busy: false,
      default_device_id: "phone-01",
      devices: [{ device_id: "phone-01", machine_position: position, controller_online: online }],
      generic_supervised_execution: { active_sessions: [] },
    } }));
    await page.route("**/api/device/phone-01/machine-position", async route => {
      assert.equal(route.request().method(), "POST");
      const body = route.request().postDataJSON();
      submitted.push(body);
      position = body.machine_position;
      await route.fulfill({ json: { device_id: "phone-01", machine_position: position } });
    });
    await page.evaluate(async () => { await refreshDevice(); render(); });
    assert.equal(await page.locator("#machinePositionButtons button").count(), 10);
    for (const target of [2, 10]) {
      await page.getByRole("button", { name: `切换到${target}号机位`, exact: true }).click();
      await page.waitForFunction(n => document.querySelector(`[aria-label="切换到${n}号机位"]`)?.getAttribute("aria-pressed") === "true", target);
    }
    assert.deepEqual(submitted, [{ machine_position: 2 }, { machine_position: 10 }]);
    assert.ok(requests.previewDevices.includes("phone-01"));
    online = false;
    await page.evaluate(() => refreshDevice());
    assert.equal(await page.getByRole("button", { name: "切换到2号机位", exact: true }).isDisabled(), true);
    online = true;
    await page.evaluate(() => refreshDevice());
    assert.equal(await page.getByRole("button", { name: "切换到2号机位", exact: true }).isEnabled(), true);
    await page.evaluate(async () => { state.busy = true; await refreshDevice(); });
    assert.equal(await page.getByRole("button", { name: "切换到2号机位", exact: true }).isDisabled(), true);
    await page.evaluate(async () => { state.busy = false; await refreshDevice(); });
    assert.equal(await page.getByRole("button", { name: "切换到10号机位", exact: true }).getAttribute('aria-pressed'), 'true');
    assert.deepEqual(submitted, [{ machine_position: 2 }, { machine_position: 10 }]);
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("position buttons pick the phone fixed at that position", { timeout: 30000 }, async () => {
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  const submitted = [];
  let arm = 1;
  try {
    await page.route("**/api/device", route => route.fulfill({ json: {
      controller_online: true, camera_online: true, busy: false,
      default_device_id: "phone-01",
      devices: [
        { device_id: "phone-01", machine_position: 1, configured_machine_position: 1, controller_online: true },
        { device_id: "phone-02", machine_position: 2, configured_machine_position: 2, controller_online: true },
      ],
      generic_supervised_execution: { active_sessions: [] },
    } }));
    await page.route("**/api/device/*/machine-position", async route => {
      const deviceId = decodeURIComponent(route.request().url().split("/api/device/")[1].split("/")[0]);
      const body = route.request().postDataJSON();
      submitted.push([deviceId, body.machine_position]);
      arm = body.machine_position;
      await route.fulfill({ json: { device_id: deviceId, machine_position: body.machine_position } });
    });
    await page.evaluate(async () => { await refreshDevice(); render(); });
    for (const empty of [3, 10]) {
      assert.equal(await page.getByRole("button", { name: `${empty}号机位没有启用的手机`, exact: true }).isDisabled(), true);
    }
    assert.equal(await page.getByRole("button", { name: "切换到1号机位的手机 phone-01", exact: true }).getAttribute("aria-pressed"), "true");
    let posted = page.waitForRequest(request => request.url().includes("/machine-position"), { timeout: 10000 });
    await page.getByRole("button", { name: "切换到2号机位的手机 phone-02", exact: true }).click();
    await posted;
    await page.waitForFunction(() => !state.busy);
    assert.equal(await page.getByRole("button", { name: "切换到2号机位的手机 phone-02", exact: true }).getAttribute("aria-pressed"), "true");
    assert.deepEqual(submitted, [["phone-02", 2]]);
    assert.equal(await page.locator("#deviceId").inputValue(), "phone-02");
    assert.equal(await page.evaluate(() => state.deviceId), "phone-02");
    assert.equal(arm, 2);
    posted = page.waitForRequest(request => request.url().includes("/machine-position"), { timeout: 10000 });
    await page.getByRole("button", { name: "切换到1号机位的手机 phone-01", exact: true }).click();
    await posted;
    await page.waitForFunction(() => state.deviceId === "phone-01" && !state.busy);
    assert.deepEqual(submitted, [["phone-02", 2], ["phone-01", 1]]);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

for (const kind of ["swipe", "click_pair"]) {
  test(`manual ${kind} submits PX settings and refreshes progress`, { timeout: 30000 }, async () => {
    const server = createServer();
    const { browser, page } = await launchFixturePage(server);
    let motion = null;
    let submitted = null;
    try {
      await page.route("**/api/device", async route => {
        const response = await route.fetch();
        const device = await response.json();
        device.manual_motion_tests = motion ? [motion] : [];
        await route.fulfill({ response, json: device });
      });
      await page.route("**/api/manual-motion/**", async route => {
        if (route.request().url().endsWith("/start")) {
          submitted = route.request().postDataJSON();
          motion = { motion_id: "fixture-motion", status: "running", profile: submitted, cycles_dispatched: 0 };
        } else if (route.request().url().endsWith("/stop")) {
          motion.status = "stopped";
        } else {
          throw new Error("Unexpected manual motion route");
        }
        await route.fulfill({ json: { motion, qwen_called: false } });
      });
      await page.locator(kind === "swipe" ? "#trajectorySwipePreset" : "#fixedTapPreset").click();
      assert.equal(await page.locator("#manualDurationHours").inputValue(), "24");
      await page.locator("#manualPointAX").fill("100");
      await page.locator("#manualPointAY").fill("700");
      await page.locator("#manualPointBX").fill("120");
      await page.locator("#manualPointBY").fill("200");
      await page.locator("#manualInterval").fill("7.5");
      await page.locator("#manualDurationHours").fill("1.2");
      assert.equal(await page.locator("#manualMotionForm").evaluate(form => form.checkValidity()), true);
      const started = page.waitForResponse(response => response.url().endsWith("/api/manual-motion/start"));
      await page.locator("#manualMotionSubmit").click();
      await started;
      assert.deepEqual(submitted, { kind, device_id: "phone-01", point_a: [100,700], point_b: [120,200], interval_seconds: 7.5, duration_seconds: 4320 });
      await page.waitForFunction(() => !document.querySelector("#manualMotionDialog").open);
      motion.cycles_dispatched = 7;
      await page.waitForFunction(() => document.querySelector("#manualMotionStatusDetail").textContent.includes("7 轮"));
      await page.locator("#stopManualMotion").click();
      await page.waitForFunction(() => document.querySelector("#manualMotionStatusLabel").textContent.includes("stopped"));
      assert.equal(await page.locator("#stopManualMotion").isVisible(), false);
    } finally {
      await browser.close();
      server.closeAllConnections();
      await new Promise(resolve => server.close(resolve));
    }
  });
}

function externalSession() {
  return {
    session_id: "session-browser-external",
    device_id: "phone-01",
    status: "awaiting_effect_confirmation",
    ...clone(taskFixture.task),
    effect_confirmation_scope: {
      session_id: "session-browser-external",
      task_id: "task-map-001",
      device_id: "phone-01",
      revision: 1,
      step_id: "step_1",
      effect_ids: ["financial_transaction"],
      intent_digest: "d".repeat(64),
    },
    effect_confirmation_ready: true,
    qwen_decision: { ...clone(qwenFixture.decision),
      reason: "当前页面显示向演示商户支付20元的确认按钮",
      next_action: { ...clone(qwenFixture.decision.next_action), params: {
        role: "button", target: "financial_transaction", label: "确认支付20元", tap_point: [0.5,0.6],
      }},
    },
    effect_confirmation_preview: { action: "tap_semantic", params: {
      role: "button", target: "financial_transaction", label: "确认支付20元", tap_point: [0.5,0.6],
    }},
    physical_actions: 0,
    evidence: [],
    history: [],
  };
}

function externalActionSession() {
  const session = externalSession();
  session.status = "awaiting_confirmation";
  session.effect_confirmation_ready = false;
  session.confirmed_effect_ids = ["financial_transaction"];
  session.qwen_decision = clone(qwenFixture.decision);
  session.controller_decision = {
    allowed: true,
    reason: "当前外部状态动作已通过作用域确认。",
    canonical_class: "external",
    policy_version: "2026-08-13-universal-action-policy-v3",
  };
  session.confirmation_scope = {
    ...session.effect_confirmation_scope,
    observation_id: "obs_0123456789abcdef0123456789abcdef",
    fingerprint: "51277d0d9e6f986b00dc",
    decision_node_id: "qwen_visual_revision_1",
    action_digest: "a".repeat(64),
  };
  session.confirmation_ready = true;
  return session;
}

function externalExecutedSession() {
  const session = externalActionSession();
  session.status = "succeeded";
  session.physical_actions = 1;
  session.confirmation_scope = null;
  session.confirmation_ready = false;
  return session;
}

function safeActionSession() {
  const decision = clone(qwenFixture.decision);
  return {
    session_id: "session-browser-action",
    device_id: "phone-01",
    status: "awaiting_confirmation",
    ...clone(taskFixture.task),
    qwen_decision: decision,
    controller_decision: {
      allowed: true,
      reason: "同响应动作已绑定当前截图。",
      canonical_class: "tap_semantic",
      policy_version: "2026-08-12-phase-one-navigation-v1",
    },
    confirmation_scope: {
      session_id: "session-browser-action",
      task_id: "task-map-001",
      device_id: "phone-01",
      revision: 1,
      step_id: "step_1",
      effect_ids: [],
      observation_id: "obs_0123456789abcdef0123456789abcdef",
      fingerprint: "51277d0d9e6f986b00dc",
      decision_node_id: "qwen_visual_revision_1",
      action_digest: "a".repeat(64),
    },
    confirmation_ready: true,
    physical_actions: 0,
    evidence: ["before_step_1_frame_1.jpg"],
    history: [],
  };
}

function afterActionSession() {
  const session = safeActionSession();
  session.qwen_decision.observation_id = "obs_after_0123456789abcdef";
  session.qwen_decision.fingerprint = "after-frame-fingerprint";
  session.confirmation_scope.observation_id = session.qwen_decision.observation_id;
  session.confirmation_scope.fingerprint = session.qwen_decision.fingerprint;
  session.physical_actions = 1;
  session.evidence = ["before-1.jpg", "after-1.jpg", "after-2.jpg", "after-3.jpg", "after-4.jpg"];
  session.history = [{
    step_number: 1,
    qwen_decision: clone(qwenFixture.decision),
    execution: {
      physical_actions: 1,
      evidence: ["before-1.jpg", "after-1.jpg"],
      after_frame_paths: ["after-1.jpg", "after-2.jpg", "after-3.jpg", "after-4.jpg"],
    },
    reason: "动作后新画面已验证",
  }];
  return session;
}

function cancelledSession() {
  const session = safeActionSession();
  session.status = "cancelled";

  return session;
}

function safeActionSessionForDevice(deviceId, sessionId) {
  const session = safeActionSession();
  session.session_id = sessionId;
  session.device_id = deviceId;

  session.qwen_decision.device_id = deviceId;
  session.confirmation_scope.session_id = sessionId;
  session.confirmation_scope.device_id = deviceId;
  return session;
}

function capabilityTrial({ failed = false, completed = false, promoted = false } = {}) {
  const session = safeActionSession();
  session.session_id = "capability-session-browser";
  session.qwen_decision.next_action.action = "drag";
  session.confirmation_scope = {
    ...session.confirmation_scope,
    session_id: session.session_id,
  };
  if (completed) {
    session.status = "paused";
    session.physical_actions = 1;
  }
  const report = completed ? {
    status: failed ? "failed" : "passed",
    trial_id: "capability-trial-browser",
    device_id: "phone-01",
    candidate_action: "drag",
    physical_actions: 1,
    action_outcome: failed ? "mismatch" : "matched",
    error: failed ? "动作后验证未通过" : "",
    before_frame_paths: ["before-1.jpg", "before-2.jpg", "before-3.jpg", "before-4.jpg"],
    after_frame_paths: ["after-1.jpg", "after-2.jpg", "after-3.jpg", "after-4.jpg"],
  } : null;
  return {
    trial_id: "capability-trial-browser",
    device_id: "phone-01",
    candidate_action: "drag",
    text: failed ? "失败验收样本" : "拖动安全测试滑块",
    code_revision: "330d4c1",
    session,
    action_confirmation_scope: completed ? null : {
      ...session.confirmation_scope,
      trial_id: "capability-trial-browser",
      action: "drag",
    },
    effect_confirmation_scope: null,
    report,
    promotion_scope: completed && !failed ? {
      trial_id: "capability-trial-browser",
      device_id: "phone-01",
      action: "drag",
      report_sha256: "a".repeat(64),
      registry_sha256: "b".repeat(64),
    } : null,
    promotion: promoted ? { device_id: "phone-01", action: "drag", requires_restart: true } : null,
    requires_restart: promoted,
  };
}

function readOnlyRecoveredCapabilityTrial() {
  const trial = capabilityTrial();
  trial.trial_id = "capability-history-browser";
  trial.session.session_id = "capability-history-session-browser";
  trial.session.status = "failed";
  trial.session.confirmation_ready = false;
  trial.action_confirmation_scope = null;
  trial.read_only_recovered = true;
  return trial;
}

function json(response, status, body) {
  response.writeHead(status, { "Content-Type": "application/json; charset=utf-8" });
  response.end(JSON.stringify(body));
}

function readBody(request) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    request.on("data", chunk => chunks.push(chunk));
    request.on("end", () => {
      try {
        resolve(chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {});
      } catch (error) {
        reject(error);
      }
    });
    request.on("error", reject);
  });
}

function createServer({
  devices = null,
  activeSessions = [],
  restoredSessions = {},
  luckyMonitors = [],
  restoredCapabilityTrials = [],
  runtimeSession = { token: "browser-contract-token" },
  enforceToken = false,
  reloadSupported = false,
  deviceDelayMs = 0,
  deviceLoad = { active: 0, max: 0, total: 0 },
} = {}) {
  let currentCapabilityTrial = null;
  let capabilityShouldFail = false;
  const genericStartTasks = new Map();
  return http.createServer(async (request, response) => {
    const url = new URL(request.url, "http://127.0.0.1");
    if (url.pathname === "/") {
      response.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      response.end(fs.readFileSync(path.join(staticRoot, "index.html")));
      return;
    }
    if (url.pathname.startsWith("/assets/")) {
      requests.assets.push(`${url.pathname}${url.search}`);
      const filename = path.basename(url.pathname);
      const mime = filename.endsWith(".js") ? "text/javascript" : "text/css";
      response.writeHead(200, { "Content-Type": `${mime}; charset=utf-8` });
      response.end(fs.readFileSync(path.join(staticRoot, filename)));
      return;
    }
    if (request.method === "POST" && url.pathname === "/api/session/reload") {
      if (!reloadSupported) {
        json(response, 404, { detail: "not found" });
        return;
      }
      if (runtimeSession.reload_token) runtimeSession.token = runtimeSession.reload_token;
      json(response, 200, { reloading: true });
      return;
    }
    if (url.pathname === '/api/control-plane/auth/browser-session') {
      json(response, 200, { data: { authenticated: true, github_available: true, session: {
        user_id: 'local-owner', organization_id: 'local-org', role: 'owner',
        permissions: ['task.create', 'device.execute'], expires_at: '2030-01-01T00:00:00Z',
      } } }); return;
    }
    if (url.pathname === "/api/session") {
      json(response, 200, {
        token: runtimeSession.token,
        mock: true,
        reload_supported: reloadSupported,
      });
      return;
    }
    if (url.pathname === "/api/device") {
      deviceLoad.total += 1;
      deviceLoad.active += 1;
      deviceLoad.max = Math.max(deviceLoad.max, deviceLoad.active);
      if (deviceDelayMs) await new Promise(resolve => setTimeout(resolve, deviceDelayMs));
      deviceLoad.active -= 1;
      const registeredDevices = devices || [{
        device_id: "phone-01",
        verified_actions: ["tap_semantic", "dismiss_overlay", "swipe", "back", "wait_for_change"],
        capability_acceptance_actions: runtimeWire.capabilities,
      }];
      json(response, 200, {
        controller_online: true,
        camera_online: true,
        busy: false,
        default_device_id: "phone-01",
        devices: registeredDevices,
        generic_supervised_execution: { active_sessions: activeSessions },
        execution_architecture: { universal_agent: { observer: { current_stage: "idle" } } },
      });
      return;
    }
    if (url.pathname === "/api/preview.jpg") {
      requests.previewDevices.push(url.searchParams.get("device_id"));
      response.writeHead(200, { "Content-Type": "image/png" });
      response.end(Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", "base64"));
      return;
    }
    if (request.method === "GET" && url.pathname === "/api/features/lucky-bag/monitors") {
      json(response, 200, { monitors: clone(luckyMonitors) });
      return;
    }
    const luckyMonitorMatch = url.pathname.match(/^\/api\/features\/lucky-bag\/([^/]+)$/);
    if (request.method === "GET" && luckyMonitorMatch) {
      const monitorId = decodeURIComponent(luckyMonitorMatch[1]);
      const entry = luckyMonitors.find(item => item.monitor?.monitor_id === monitorId);
      if (!entry) {
        json(response, 404, { detail: "not found" });
        return;
      }
      json(response, 200, { feature_id: "lucky_bag", stage: "monitoring", ...clone(entry) });
      return;
    }
    const luckyActionMatch = url.pathname.match(/^\/api\/features\/lucky-bag\/([^/]+)\/(pause|resume|cancel)$/);
    if (request.method === "POST" && luckyActionMatch) {
      const monitorId = decodeURIComponent(luckyActionMatch[1]);
      const action = luckyActionMatch[2];
      const entry = luckyMonitors.find(item => item.monitor?.monitor_id === monitorId);
      if (!entry) {
        json(response, 404, { detail: "not found" });
        return;
      }
      const body = await readBody(request);
      if (action === "pause") requests.luckyPause.push(body);
      if (action === "cancel") requests.luckyCancel.push(body);
      entry.monitor.status = action === "pause" ? "paused" : action === "resume" ? "running" : "cancelled";
      entry.monitor.current_phase = entry.monitor.status;
      entry.monitor.detail = entry.monitor.status === "cancelled" ? "用户已取消任务。" : entry.monitor.detail;
      json(response, 200, { feature_id: "lucky_bag", monitor: clone(entry.monitor) });
      return;
    }
    if (request.method === "POST" && url.pathname === "/api/agent/chat") {
      requests.startTokens.push(String(request.headers["x-control-token"] || ""));
      if (enforceToken && request.headers["x-control-token"] !== runtimeSession.token) {
        json(response, 403, { detail: "控制令牌无效。" });
        return;
      }
      const body = await readBody(request);
      requests.start.push(body);
      if (body.text.includes("slow chat")) await new Promise(resolve => setTimeout(resolve, 8000));
      else if (body.text.includes("slow")) await new Promise(resolve => setTimeout(resolve, 300));
      const taskId = `browser-start-${genericStartTasks.size + 1}`;
      if (body.text.includes("live progress")) {
        // An automatic run whose ticket stays "running" while the session
        // already exists and has executed one step.
        const live = afterActionSession();
        const finished = afterActionSession();
        finished.status = "succeeded";
        restoredSessions[live.session_id] = live;
        genericStartTasks.set(taskId, {
          status: "running", session_id: live.session_id, pollsLeft: 6,
          finalResult: { session: finished },
        });
        json(response, 200, { task_id: taskId, status: "running" });
        return;
      }
      if (body.text.includes("start failure")) {
        genericStartTasks.set(taskId, { status: "failed", error: "规划服务暂时不可用" });
      } else {
        const session = body.text.includes("succeeded")
          ? externalExecutedSession()
          : body.text.includes("本地确认")
          ? externalSession()
          : safeActionSession();
        session.conversation = [...(body.conversation || []), {role: "user", content: body.text},
          {role: "assistant", content: "已收到，我会根据当前画面处理。"}];
        restoredSessions[session.session_id] = session;
        genericStartTasks.set(taskId, { status: "completed", result: { session } });
      }
      json(response, 200, { task_id: taskId, status: "running" });
      return;
    }
    if (request.method === "POST" && url.pathname === "/api/agent/generic-supervised/start") {
      requests.startTokens.push(String(request.headers["x-control-token"] || ""));
      if (enforceToken && request.headers["x-control-token"] !== runtimeSession.token) {
        json(response, 403, { detail: "控制令牌无效。" });
        return;
      }
      const body = await readBody(request);
      requests.start.push(body);
      if (body.text.includes("slow")) {
        await new Promise(resolve => setTimeout(resolve, 300));
      }
      if (body.text.includes("start failure")) {
        json(response, 409, {
          detail: {
            error: "规划服务暂时不可用",
            physical_actions: 0,
            session: null,
          },
        });
        return;
      }
      const session = body.text.includes("succeeded")
        ? externalExecutedSession()
        : body.text.includes("本地确认")
        ? externalSession()
        : safeActionSession();
      json(response, 200, { session });
      return;
    }
    if (request.method === "POST" && url.pathname === "/api/capability-acceptance/start") {
      const body = await readBody(request);
      requests.capabilityStart.push(body);
      capabilityShouldFail = body.text.includes("失败");
      currentCapabilityTrial = capabilityTrial({ failed: capabilityShouldFail });
      json(response, 200, { physical_actions: 0, trial: currentCapabilityTrial });
      return;
    }
    const genericStartMatch = url.pathname.match(/^\/api\/agent\/generic-supervised\/start-async\/([^/]+)$/);
    if (request.method === "GET" && genericStartMatch) {
      const taskId = decodeURIComponent(genericStartMatch[1]);
      const task = genericStartTasks.get(taskId);
      if (task?.status === "running" && task.pollsLeft !== undefined && --task.pollsLeft <= 0) {
        task.status = "completed";
        task.result = task.finalResult;
      }
      if (!task) json(response, 404, { detail: "not found" });
      else {
        const { pollsLeft, finalResult, ...publicTask } = task;
        json(response, 200, { task_id: taskId, ...publicTask });
      }
      return;
    }
    const restoredMatch = url.pathname.match(/^\/api\/agent\/generic-supervised\/([^/]+)$/);
    if (request.method === "GET" && restoredMatch) {
      const sessionId = decodeURIComponent(restoredMatch[1]);
      requests.restore.push(sessionId);
      const session = restoredSessions[sessionId];
      if (!session) json(response, 404, { detail: "not found" });
      else json(response, 200, { session });
      return;
    }
    if (request.method === "GET" && url.pathname === "/api/capability-acceptance") {
      json(response, 200, { trials: restoredCapabilityTrials });
      return;
    }
    if (request.method === "GET" && url.pathname === "/api/capability-acceptance/capability-trial-browser") {
      json(response, 200, { trial: currentCapabilityTrial });
      return;
    }
    if (request.method === "POST" && url.pathname === "/api/capability-acceptance/capability-trial-browser/confirm") {
      requests.capabilityConfirm.push(await readBody(request));
      currentCapabilityTrial = capabilityTrial({ failed: capabilityShouldFail, completed: true });
      if (capabilityShouldFail) {
        json(response, 409, { detail: { error: "动作后验证未通过", physical_actions: 1, trial: currentCapabilityTrial } });
      } else {
        json(response, 200, { physical_actions: 1, execution: { physical_actions: 1 }, trial: currentCapabilityTrial });
      }
      return;
    }
    if (request.method === "GET" && url.pathname === "/api/capability-acceptance/capability-trial-browser/promotion-preview") {
      json(response, 200, { physical_actions: 0, promotion_scope: currentCapabilityTrial.promotion_scope });
      return;
    }
    if (request.method === "POST" && url.pathname === "/api/capability-acceptance/capability-trial-browser/promote") {
      requests.capabilityPromote.push(await readBody(request));
      currentCapabilityTrial = capabilityTrial({ completed: true, promoted: true });
      json(response, 200, {
        physical_actions: 0,
        promotion: currentCapabilityTrial.promotion,
        trial: currentCapabilityTrial,
      });
      return;
    }
    if (request.method === "POST" && url.pathname === "/api/capability-acceptance/capability-trial-browser/cancel") {
      requests.capabilityCancel.push(await readBody(request));
      currentCapabilityTrial.session.status = "cancelled";
      json(response, 200, { physical_actions: 0, trial: currentCapabilityTrial });
      return;
    }
    if (request.method === "GET" && /\/api\/capability-acceptance\/capability-trial-browser\/evidence\/(before|after)\/[0-3]$/.test(url.pathname)) {
      response.writeHead(200, { "Content-Type": "image/png" });
      response.end(Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", "base64"));
      return;
    }
    if (request.method === "POST" && url.pathname.endsWith("/confirm")) {
      requests.confirm.push(await readBody(request));
      json(response, 200, { session: afterActionSession() });
      return;
    }
    if (request.method === "POST" && url.pathname.endsWith("/approve-effect")) {
      requests.approveEffect.push(await readBody(request));
      json(response, 200, { physical_actions: 1, session: externalExecutedSession() });
      return;
    }
    if (request.method === "POST" && url.pathname.endsWith("/next")) {
      requests.next.push(await readBody(request));
      json(response, 200, { session: safeActionSession() });
      return;
    }
    if (request.method === "POST" && url.pathname.endsWith("/auto")) {
      requests.auto.push(await readBody(request));
      json(response, 200, {
        execution: { physical_actions: 1, iterations: 1, pause_reason: "达到动作上限" },
        session: Object.values(runtimeWire).find(wire => wire.session &&
          url.pathname.includes(wire.session.session_id))?.resumed || afterActionSession(),
      });
      return;
    }
    if (request.method === "POST" && url.pathname.endsWith("/pause")) {
      requests.pause.push(await readBody(request));
      const id = decodeURIComponent(url.pathname.split("/").at(-2));
      const source = restoredSessions[id] || safeActionSession();
      const paused = {...source, status: "paused", confirmation_scope: null, confirmation_ready: false};
      restoredSessions[id] = paused;
      json(response, 200, { physical_actions: 0, session: paused });
      return;
    }
    if (request.method === "POST" && url.pathname.endsWith("/cancel")) {
      requests.cancel.push(await readBody(request));
      json(response, 200, { session: cancelledSession() });
      return;
    }
    if (request.method === "POST" && url.pathname === "/api/stop") {
      requests.stop.push(await readBody(request));
      json(response, 200, { note: "mock stop" });
      return;
    }
    json(response, 404, { detail: "not found" });
  });
}

async function launchFixturePage(server, { deviceId = "phone-01" } = {}) {
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  const launchOptions = { headless: true };
  if (process.env.BROWSER_EXECUTABLE) launchOptions.executablePath = process.env.BROWSER_EXECUTABLE;
  else if (process.platform === "win32") launchOptions.channel = "msedge";
  try {
    const browser = await chromium.launch(launchOptions);
    const page = await browser.newPage();
    await page.addInitScript(value => localStorage.setItem("visual-agent-local-org%2Flocal-owner:device-id", value), deviceId);
    await page.goto(`http://127.0.0.1:${address.port}/`);
    return { browser, page };
  } catch (error) {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    throw error;
  }
}

test("task budget fields submit configured limits", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  try {
    assert.equal(await page.locator("#agentActionBudget").inputValue(), "100");
    assert.equal(await page.locator("#agentObservationBudget").inputValue(), "200");
    await page.locator("details.advanced-settings > summary").click();
    await page.locator("#agentActionBudget").fill("123");
    await page.locator("#agentObservationBudget").fill("456");
    await page.locator("#agentText").fill("打开系统设置");
    const response = page.waitForResponse(response => response.url().endsWith("/api/agent/chat"));
    await page.locator("#startSupervisedAgent").click();
    await response;
    assert.equal(requests.start.at(-1).max_physical_actions, 123);
    assert.equal(requests.start.at(-1).max_observations, 456);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("budget pause restores progress and resumes via the budget endpoint", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const session = safeActionSessionForDevice("phone-01", "budget-paused-test");
  session.status = "budget_paused";
  session.confirmation_scope = null;
  session.confirmation_ready = false;
  session.qwen_decision = null;
  session.physical_actions = 100;
  session.execution_budget = { max_physical_actions: 100, max_observations: 200, observation_attempts: 150 };
  session.auto_pause_reason = "达到整任务设备动作预算，已暂停并保留进度。";
  const server = createServer({ activeSessions: [session], restoredSessions: { [session.session_id]: session } });
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#continueTaskButton").waitFor();
    assert.match(await page.locator("#sceneMeta").innerText(), /100 \/ 100/);
    assert.match(await page.locator("#sceneMeta").innerText(), /150 \/ 200/);
    assert.equal(await page.locator("#reviewAction").count(), 0);
    await page.locator("details.advanced-settings > summary").click();
    await page.locator("#agentActionBudget").fill("300");
    await page.locator("#agentObservationBudget").fill("600");
    const response = page.waitForResponse(response => response.url().endsWith("/auto"));
    await page.locator("#continueTaskButton").click();
    await response;
    assert.deepEqual(requests.auto.at(-1), { device_id: "phone-01", max_physical_actions: 300, max_observations: 600 });
    assert.equal(requests.confirm.length, 0);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("browser requests versioned task-status assets instead of stale cached URLs", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer();
  const { browser } = await launchFixturePage(server);
  try {
    assert.ok(requests.assets.includes("/assets/app.js?v=20261220-waiting-survives-v1"));
    assert.ok(requests.assets.includes("/assets/protocol_adapter.js?v=20261219-confirm-publish-v1"));
    assert.ok(requests.assets.includes("/assets/styles.css?v=20261219-confirm-publish-v1"));
    assert.equal(requests.assets.includes("/assets/app.js"), false);
    assert.equal(requests.assets.includes("/assets/styles.css"), false);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("browser stops showing a vanished backend session as running", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const restored = safeActionSessionForDevice("phone-01", "session-vanished-after-reload");
  const activeSessions = [{
    session_id: restored.session_id,
    device_id: "phone-01",
    status: restored.status,
  }];
  const restoredSessions = { [restored.session_id]: restored };
  const server = createServer({ activeSessions, restoredSessions });
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#taskRunStatusLabel").getByText("进行中", { exact: true }).waitFor({ timeout: 5000 });
    activeSessions.splice(0, activeSessions.length);
    delete restoredSessions[restored.session_id];

    await page.locator("#taskRunStatusLabel").getByText("失败", { exact: true }).waitFor({ timeout: 7000 });
    assert.equal(await page.locator("#taskRunStatus").getAttribute("data-task-state"), "failure");
    assert.match(await page.locator("#taskRunStatusDetail").innerText(), /已不在当前服务中.*停止显示为进行中/);
    assert.equal(await page.locator("#startSupervisedAgent").isEnabled(), true);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("browser refreshes the control token after a service reload", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const runtimeSession = { token: "browser-token-before-reload" };
  const server = createServer({ runtimeSession, enforceToken: true });
  const { browser, page } = await launchFixturePage(server);
  try {
    runtimeSession.token = "browser-token-after-reload";
    await page.waitForTimeout(3500);
    await page.locator("#agentText").fill("succeeded after reload");
    await page.locator("#startSupervisedAgent").click();
    await page.locator("#taskRunStatusLabel").getByText("成功", { exact: true }).waitFor({ timeout: 5000 });
    assert.equal(requests.startTokens.at(-1), "browser-token-after-reload");
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("multi-device console restores only the selected device session", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const phoneA = safeActionSessionForDevice("phone-01", "session-phone-01");
  const phoneB = safeActionSessionForDevice("phone-02", "session-phone-02");
  const server = createServer({
    devices: [
      { device_id: "phone-01", verified_actions: ["tap_semantic"] },
      { device_id: "phone-02", verified_actions: ["tap_semantic"] },
    ],
    activeSessions: [
      { session_id: phoneA.session_id, device_id: "phone-01", status: phoneA.status },
      { session_id: phoneB.session_id, device_id: "phone-02", status: phoneB.status },
    ],
    restoredSessions: {
      [phoneA.session_id]: phoneA,
      [phoneB.session_id]: phoneB,
    },
  });
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#goalSummary").getByText("会话 · session-phone-01", { exact: true }).waitFor({ state: "attached", timeout: 5000 });
    await page.locator("#taskRunStatusLabel").getByText("进行中", { exact: true }).waitFor({ timeout: 5000 });
    assert.equal(await page.locator("#taskRunStatus").getAttribute("data-task-state"), "running");
    assert.deepEqual(requests.restore, ["session-phone-01"]);
    await page.waitForFunction(() => document.querySelector("#phonePreview")?.complete);
    assert.equal(requests.previewDevices.at(-1), "phone-01");

    const phoneTwoPreview = page.waitForRequest(
      request => new URL(request.url()).pathname === "/api/preview.jpg"
        && new URL(request.url()).searchParams.get("device_id") === "phone-02",
    );
    await page.locator("#deviceId").evaluate(select => {
      select.disabled = false;
      select.value = "phone-02";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await phoneTwoPreview;

    await page.waitForTimeout(500);
    assert.deepEqual(requests.restore, ["session-phone-01", "session-phone-02"]);
    assert.match(await page.locator("#goalSummary").textContent(), /会话 · session-phone-02/);
    assert.equal(await page.locator("#deviceId").inputValue(), "phone-02");
    assert.match(await page.locator("#goalSummary").textContent(), /phone-02/);
    assert.equal(requests.previewDevices.at(-1), "phone-02");
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("ordinary task status stays explicit through running success failure and refresh", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#taskRunStatusLabel").getByText("当前没有任务", { exact: true }).waitFor({ timeout: 5000 });
    assert.equal(await page.locator("#taskRunStatus").getAttribute("data-task-state"), "not-started");

    await page.locator("#agentText").fill("slow succeeded");
    await page.locator("#startSupervisedAgent").click();
    await page.locator("#taskRunStatusLabel").getByText("进行中", { exact: true }).waitFor({ timeout: 5000 });
    assert.equal(await page.locator("#taskRunStatus").getAttribute("data-task-state"), "running");
    await page.locator("#taskRunStatusLabel").getByText("成功", { exact: true }).waitFor({ timeout: 5000 });
    assert.equal(await page.locator("#taskRunStatus").getAttribute("data-task-state"), "success");
    assert.match(await page.locator("#taskRunStatusDetail").innerText(), /目标已完成/);

    await page.locator("#agentText").fill("start failure");
    await page.locator("#startSupervisedAgent").click();
    await page.locator("#taskRunStatusLabel").getByText("失败", { exact: true }).waitFor({ timeout: 5000 });
    assert.equal(await page.locator("#taskRunStatus").getAttribute("data-task-state"), "failure");
    assert.match(await page.locator("#taskRunStatusDetail").innerText(), /规划服务暂时不可用/);
    await page.waitForTimeout(3800);
    assert.equal(await page.locator("#taskRunStatusLabel").innerText(), "失败");

    await page.reload();
    await page.locator("#taskRunStatusLabel").getByText("当前没有任务", { exact: true }).waitFor({ timeout: 5000 });
    assert.equal(await page.locator("#taskRunStatus").getAttribute("data-task-state"), "not-started");
    assert.doesNotMatch(await page.locator("#taskRunStatusDetail").innerText(), /规划服务暂时不可用/);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("an automatic run shows live steps while its start ticket is still running", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#agentText").fill("live progress");
    await page.locator("#startSupervisedAgent").click();
    // Before the ticket completes, the page reads the live session and shows its executed step.
    // (one executed round plus the current decision round)
    // (#traceCount lives in a collapsed panel, so wait on its text rather than visibility)
    await page.waitForFunction(() => document.querySelector("#traceCount")?.textContent === "2 个轮次",
      null, { timeout: 6000 });
    assert.equal(await page.locator("#taskRunStatus").getAttribute("data-task-state"), "running");
    assert.match(await page.locator("#taskRunStatusDetail").innerText(), /已完成 1 轮，执行 1 个动作/);
    assert.equal(await page.locator("#taskRunSessionId").innerText(), "session-browser-action");
    assert.ok(requests.restore.includes("session-browser-action"));
    // The ticket then completes normally instead of being reported as a failure.
    await page.locator("#taskRunStatusLabel").getByText("成功", { exact: true }).waitFor({ timeout: 8000 });
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("a slow device-status endpoint is polled one request at a time", { timeout: 40000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const deviceLoad = { active: 0, max: 0, total: 0 };
  const server = createServer({ deviceDelayMs: 4000, deviceLoad });
  const { browser, page } = await launchFixturePage(server);
  try {
    // The browser queues identical GETs, so a pile-up shows up as page-side requests
    // that have been issued but not answered, not as server-side concurrency.
    let pending = 0;
    let maxPending = 0;
    const isDevice = request => new URL(request.url()).pathname === "/api/device";
    page.on("request", request => { if (isDevice(request)) maxPending = Math.max(maxPending, ++pending); });
    const settle = request => { if (isDevice(request)) pending -= 1; };
    page.on("requestfinished", settle);
    page.on("requestfailed", settle);
    // Let the first load finish, then an 8 s request: the 750 ms progress poll and the
    // 3 s refresh must not stack requests behind a 4 s device-status response.
    await page.waitForTimeout(5000);
    maxPending = pending;
    await page.locator("#agentText").fill("slow chat succeeded");
    await page.locator("#startSupervisedAgent").click();
    await page.waitForTimeout(10000);
    assert.ok(maxPending <= 1, `at most one /api/device request outstanding, saw ${maxPending}`);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("browser refresh reinitializes the preview after an API reload", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const runtimeSession = { token: "browser-token-before-reload", reload_token: "browser-token-after-reload" };
  const server = createServer({ runtimeSession, reloadSupported: true });
  const { browser, page } = await launchFixturePage(server);
  const pageErrors = [];
  page.on("pageerror", error => pageErrors.push(error.message));
  try {
    await page.locator("#taskRunStatusLabel").getByText("当前没有任务", { exact: true }).waitFor({ timeout: 5000 });
    const preview = page.waitForRequest(request => new URL(request.url()).pathname === "/api/preview.jpg");
    await page.reload();
    await preview;
    await page.locator("#taskRunStatusLabel").getByText("当前没有任务", { exact: true }).waitFor({ timeout: 15000 });
    assert.deepEqual(pageErrors, []);
    assert.ok(requests.previewDevices.includes("phone-01"), "refresh must restart preview polling");
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("browser refresh cancels the current session and does not restore it", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const session = safeActionSessionForDevice("phone-01", "session-refresh-cancel");
  const server = createServer({
    activeSessions: [{ session_id: session.session_id, device_id: session.device_id, status: session.status }],
    restoredSessions: { [session.session_id]: session },
  });
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#goalSummary").getByText("会话 · session-refresh-cancel", { exact: true }).waitFor({ state: "attached", timeout: 5000 });
    await page.reload();
    await page.locator("#taskRunStatusLabel").getByText("当前没有任务", { exact: true }).waitFor({ timeout: 5000 });
    assert.equal(await page.locator("#taskRunStatus").getAttribute("data-task-state"), "not-started");
    assert.ok(requests.cancel.length >= 1, "refresh must cancel the previously active session");
    assert.deepEqual(requests.restore, ["session-refresh-cancel"]);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("read-only recovered capability history is not restored into the current panel", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer({
    restoredCapabilityTrials: [readOnlyRecoveredCapabilityTrial()],
  });
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#capabilityBadge").getByText("未开始").waitFor({ state: "attached", timeout: 5000 });
    assert.equal(await page.locator("#resetCapabilityTrial").count(), 0);
    assert.equal(await page.locator("#startSupervisedAgent").isEnabled(), true);
    assert.equal(await page.locator("#deviceId").isEnabled(), true);

    await page.locator("#agentText").fill("执行一个普通通用目标");
    await page.locator("#startSupervisedAgent").click();
    await page.waitForFunction(() => document.querySelector("#goalSummary")?.textContent.includes("任务"));
    assert.equal(requests.start.length, 1);
    assert.equal(requests.capabilityCancel.length, 0);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("an active capability trial still blocks the ordinary agent", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer({
    restoredCapabilityTrials: [capabilityTrial(), readOnlyRecoveredCapabilityTrial()],
  });
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#capabilityBadge").getByText("等待单步确认").waitFor({ state: "attached", timeout: 5000 });
    assert.equal(await page.locator("#startSupervisedAgent").isDisabled(), true);
    assert.equal(await page.locator("#deviceId").isDisabled(), true);
    assert.equal(requests.start.length, 0);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("chat displays only user and Qwen replies and preserves pause resume stop device scope", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  try {
    await page.locator("#agentText").fill("运行真实协议快照");
    await page.locator("#startSupervisedAgent").click();
    await page.locator("#chatMessages .conversation-qwen").waitFor();
    assert.equal(await page.locator("#chatMessages .conversation-user").count(), 1);
    assert.equal(await page.locator("#chatMessages .conversation-qwen").count(), 1);
    assert.match(await page.locator("#chatMessages").innerText(), /已收到，我会根据当前画面处理/);
    assert.doesNotMatch(await page.locator("#chatMessages").innerText(), /element_id|fingerprint|可信候选唯一|2026-09/);
    assert.equal(await page.locator("#goalSummary").isHidden(), true);
    assert.equal(await page.locator("#actionContent").isHidden(), true);
    assert.equal(requests.confirm.length, 0);
    assert.equal(requests.auto.length, 0);
    const pauseResponse = page.waitForResponse(r => r.url().endsWith("/pause"));
    await page.locator("#pauseButton").click();
    await pauseResponse;
    await page.locator("#continueTaskButton").waitFor();
    assert.deepEqual(requests.pause[0], {device_id: "phone-01"});
    assert.equal(await page.locator("#pauseButton").isHidden(), true);
    const resumeResponse = page.waitForResponse(r => r.url().endsWith("/auto"));
    await page.locator("#continueTaskButton").click();
    await resumeResponse;
    assert.equal(requests.auto.length, 1);
    assert.equal(requests.auto[0].device_id, "phone-01");
    const cancelResponse = page.waitForResponse(r => r.url().endsWith("/cancel"));
    await page.locator("#stopButton").click();
    await cancelResponse;
    await page.locator("#sessionBadge").getByText("已停止", {exact: true}).waitFor();
    assert.equal(requests.stop.length, 1);
    assert.equal(requests.cancel.length, 1);
    assert.equal(requests.stop[0].device_id, "phone-01");
    assert.equal(requests.cancel[0].device_id, "phone-01");
    assert.equal(await page.locator("#stopButton").isHidden(), true);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("top stop cancels the active lucky-bag monitor", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const luckyEntry = {
    monitor: {
      monitor_id: "lucky-monitor-browser",
      status: "running",
      session_id: "",
      device_id: "phone-01",
      current_phase: "find_bag",
      detail: "当前画面未确认福袋，等待后重新观察。",
      last_qwen_reply: "",
      last_action: "wait_for_change",
      last_decision_reason: "等待下一次画面。",
    },
    profile: { device_id: "phone-01" },
  };
  const server = createServer({ luckyMonitors: [luckyEntry] });
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#taskRunStatusLabel").getByText("福袋监控已暂停", { exact: true }).waitFor();
    const cancelResponse = page.waitForResponse(
      response => response.url().includes("/api/features/lucky-bag/lucky-monitor-browser/cancel"),
    );
    await page.locator("#stopButton").click();
    await cancelResponse;
    await page.locator("#taskRunStatusLabel").getByText("当前没有任务", { exact: true }).waitFor();
    assert.equal(requests.luckyCancel.length, 1);
    assert.deepEqual(requests.luckyCancel[0], { device_id: "phone-01" });
    assert.equal(luckyEntry.monitor.status, "cancelled");
    assert.equal(requests.stop.length, 1);
    assert.equal(await page.locator("#stopButton").isHidden(), true);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

// A task that typed a note and now stands in front of the publish button.
function publishSession() {
  const session = externalSession();
  const typed = text => ({ step_number: 1, qwen_decision: { next_action: {
    action: "input_verified_text", params: { text } } } });
  session.effect_confirmation_scope.effect_ids = ["publish_content"];
  session.effect_confirmation_preview.params = { tap_point: [0.6, 0.9], effect_kind: "publish_content" };
  session.qwen_decision.reason = "内容已填好，点击底部红色的发布笔记按钮";
  session.qwen_decision.next_action.params = { tap_point: [0.6, 0.9], effect_kind: "publish_content" };
  session.history = [typed("测试标题"), typed("正文第一行"), typed("正文第一行\n第二行")];
  return session;
}

async function openPublishQuestion(page, control) {
  const base = `/api/agent/generic-supervised/${control.session.session_id}`;
  const called = { approve: [], auto: 0 };
  await page.route("**/api/agent/generic-supervised/start-async/*", route => route.fulfill({
    json: { task_id: "publish", status: "completed", result: { session: control.session } } }));
  await page.route(url => url.pathname === base, route => route.fulfill({ json: { session: control.session } }));
  await page.route(url => url.pathname === `${base}/approve-effect`, async route => {
    called.approve.push(route.request().postDataJSON());
    control.session = control.afterApproval;
    await route.fulfill({ json: { physical_actions: 1, session: control.session } });
  });
  await page.route(url => url.pathname === `${base}/auto`, async route => {
    called.auto += 1;
    await control.onAuto(route);
  });
  await page.locator("#agentText").fill("发一篇小红书笔记");
  await page.locator("#startSupervisedAgent").click();
  await page.locator("#sessionBadge").getByText("等你确认").waitFor();
  return called;
}

test("publishing waits for a yes, shows the typed text, then the task carries on by itself", { timeout: 40000 }, async () => {
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  const running = { ...afterActionSession(), session_id: "session-browser-external", automatic_loop_enabled: true };
  const control = { session: publishSession(), afterApproval: { ...running, automatic_loop_enabled: false } };
  control.onAuto = async route => {
    // The web server gives up on the long request; the task goes on and finishes.
    control.session = running;
    setTimeout(() => { control.session = { ...running, status: "succeeded", automatic_loop_enabled: false }; }, 3500);
    await route.fulfill({ status: 504, contentType: "text/html", body: "Gateway Time-out" });
  };
  try {
    const called = await openPublishQuestion(page, control);
    assert.match(await page.title(), /^【等你确认发布】/);
    assert.equal(await page.locator("#taskRunStatusLabel").innerText(), "等你确认");
    assert.equal(await page.locator("#reviewAction").innerText(), "查看并确认发布");
    await page.locator("#reviewAction").click();
    assert.equal(await page.locator("#riskTitle").innerText(), "发布前请你确认");
    assert.equal(await page.locator("#riskTyped").innerText(), "测试标题\n\n正文第一行\n第二行");
    assert.equal(await page.locator("#riskExpectedRow").isHidden(), true);
    assert.equal(await page.locator("#confirmRiskAction").innerText(), "确认发布");
    await page.locator("#riskDialog button[value=cancel]").click();
    assert.equal(called.approve.length, 0);
    assert.equal(await page.locator("#reviewAction").count(), 1);

    await page.locator("#reviewAction").click();
    await page.locator("#confirmRiskAction").click();
    await page.locator("#sessionBadge").getByText("目标完成").waitFor({ timeout: 15000 });
    assert.equal(called.approve.length, 1);
    assert.deepEqual(called.approve[0].confirmation.effect_ids, ["publish_content"]);
    assert.equal(called.auto, 1);
    assert.doesNotMatch(await page.title(), /等你确认/);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("a waiting task survives closing, refreshing and opening the page elsewhere", { timeout: 60000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const waiting = publishSession();
  waiting.device_id = waiting.effect_confirmation_scope.device_id = "phone-02";
  const server = createServer({
    reloadSupported: true,
    devices: ["phone-01", "phone-02"].map(device_id => ({ device_id, verified_actions: ["tap_semantic"] })),
    activeSessions: [{ session_id: waiting.session_id, device_id: "phone-02", status: waiting.status }],
    restoredSessions: { [waiting.session_id]: waiting },
  });
  // The page was last used for phone-01; the mail is about phone-02.
  const { browser, page } = await launchFixturePage(server);
  const showsQuestion = async target => {
    await target.locator("#sessionBadge").getByText("等你确认").waitFor({ timeout: 10000 });
    assert.equal(await target.locator("#deviceId").inputValue(), "phone-02");
    assert.equal(await target.locator("#reviewAction").innerText(), "查看并确认发布");
    assert.equal(await target.locator("#reviewAction").isEnabled(), true);
  };
  try {
    await showsQuestion(page);
    await page.reload();
    await showsQuestion(page);
    const address = page.url();
    const second = await browser.newPage({ viewport: { width: 390, height: 844 } });
    await second.goto(address);
    await showsQuestion(second);
    // A phone shows the question without the user scrolling past the account panel.
    await second.waitForFunction(() => {
      const box = document.querySelector("#reviewAction").getBoundingClientRect();
      return box.top > 0 && box.bottom < window.innerHeight;
    }, null, { timeout: 5000 });
    await second.goto("about:blank");
    await page.goto("about:blank");
    await page.waitForTimeout(500);
    assert.deepEqual([requests.pause, requests.cancel], [[], []]);

    // While the yes is being carried out, closing the page stops the task as before.
    await page.goto(address);
    await showsQuestion(page);
    await page.route("**/approve-effect", () => {});
    await page.locator("#reviewAction").click();
    await page.locator("#confirmRiskAction").click();
    await page.waitForTimeout(300);
    await page.goto("about:blank");
    await new Promise(resolve => setTimeout(resolve, 500));
    assert.deepEqual(requests.cancel, [{ device_id: "phone-02" }]);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("a task paused during the approved step does not carry on", { timeout: 30000 }, async () => {
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  const control = { session: publishSession(), onAuto: route => route.fulfill({ json: {} }),
    afterApproval: { ...afterActionSession(), session_id: "session-browser-external", status: "paused", pause_requested: true } };
  try {
    const called = await openPublishQuestion(page, control);
    await page.locator("#reviewAction").click();
    await page.locator("#confirmRiskAction").click();
    await page.locator("#sessionBadge").getByText("已暂停，进度已保留").waitFor();
    await page.waitForTimeout(500);
    assert.equal(called.approve.length, 1);
    assert.equal(called.auto, 0);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("current action approval executes exactly one bound login or payment action", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);

  try {
    await page.locator("#agentText").fill("需要本地确认的付款演示任务");
    await page.locator("#startSupervisedAgent").click();
    await page.locator("#sessionBadge").getByText("等你确认").waitFor();
    assert.equal(await page.locator("#autoSupervisedAgent").count(), 0);
    assert.equal(await page.locator("#reviewAction").count(), 1);
    assert.equal(await page.locator("#reviewAction").innerText(), "查看并确认付款");
    assert.equal(requests.auto.length, 0);
    const goalText = await page.locator("#goalSummary").textContent();
    assert.match(goalText, /确认门 · awaiting_effect_confirmation/);
    assert.match(goalText, /required=true/);
    assert.match(goalText, /效果 financial_transaction · financial_transaction/);
    assert.match(goalText, /确认作用域 · active · 后端 scope 与当前权威任务、观察和动作字段一致/);
    assert.match(await page.locator("#actionContent").textContent(), /点击语义控件/);
    await page.locator("#reviewAction").click();
    assert.equal(await page.locator("#riskTitle").innerText(), "付款前请你确认");
    assert.equal(await page.locator("#riskLevel").innerText(), "Agent 下一步要付款，你同意后才会点");
    assert.match(await page.locator("#riskAction").innerText(), /付款 · 确认支付20元/);
    assert.equal(await page.locator("#riskTypedRow").isHidden(), true);
    assert.match(await page.locator("#riskReason").innerText(), /演示商户/);
    assert.match(await page.locator("#riskReason").innerText(), /20元/);
    assert.match(await page.locator("#riskWarning").innerText(), /同意后只点这一下/);
    const approvalResponse = page.waitForResponse(
      response => response.url().endsWith("/approve-effect"),
      { timeout: 5000 },
    );
    await page.locator("#confirmRiskAction").click();
    await approvalResponse;
    await page.locator("#sessionBadge").getByText("目标完成").waitFor({ timeout: 5000 });
    assert.deepEqual(requests.approveEffect[0], {
      confirmed: true,
      confirmation: {
        session_id: "session-browser-external",
        task_id: "task-map-001",
        device_id: "phone-01",
        revision: 1,
        step_id: "step_1",
        effect_ids: ["financial_transaction"],
        intent_digest: "d".repeat(64),
      },
    });
    assert.equal(requests.confirm.length, 0);
    assert.equal(await page.locator("#reviewAction").isHidden(), true);
    assert.equal(await page.locator("#autoSupervisedAgent").count(), 0);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("browser never offers one-confirmation multi-action execution", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  try {
    await page.locator("#agentText").fill("需要本地确认的付款演示任务");
    await page.locator("#startSupervisedAgent").click();
    await page.locator("#reviewAction").click();
    await page.locator("#riskDialog").waitFor({ state: "visible" });
    assert.equal(await page.locator("#confirmSafeLoop").count(), 0);
    assert.match(await page.locator("#riskWarning").innerText(), /同意后只点这一下/);
    await page.keyboard.press("Escape");
    assert.equal(requests.auto.length, 0);
    assert.equal(requests.confirm.length, 0);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("capability panel performs one confirmed action then a separate zero-action promotion", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  const pageErrors = [];
  page.on("pageerror", error => pageErrors.push(error.message));
  try {
    assert.equal(await page.locator("#capabilityAcceptancePanel").isHidden(), true);
    await page.locator("details.utility-capability").evaluate(panel => { panel.hidden = false; panel.open = true; });

    await page.locator("#capabilityAction").selectOption("drag");
    await page.locator("#capabilityGoal").fill("拖动安全测试滑块");
    await page.locator("#startCapabilityTrial").click();
    await page.locator("#capabilityStatus").getByText(/trial capability-trial-browser/).waitFor({ timeout: 5000 });
    assert.deepEqual(requests.capabilityStart, [{
      device_id: "phone-01",
      action: "drag",
      text: "拖动安全测试滑块",
    }]);
    assert.equal(requests.capabilityConfirm.length, 0);
    assert.match(await page.locator("#capabilityStatus").innerText(), /physical_actions 0/);

    await page.locator("#reviewCapabilityAction").click();
    assert.match(await page.locator("#riskWarning").innerText(), /trial=capability-trial-browser/);
    assert.match(await page.locator("#riskWarning").innerText(), /action=drag/);
    const confirmResponse = page.waitForResponse(
      response => response.url().endsWith("/capability-trial-browser/confirm"),
    );
    await page.locator("#confirmRiskAction").click();
    await confirmResponse;
    await page.locator("#capabilityBadge").getByText("待确认启用").waitFor({ timeout: 5000 });
    assert.equal(requests.capabilityConfirm.length, 1);
    assert.equal(requests.capabilityConfirm[0].confirmation.trial_id, "capability-trial-browser");
    assert.equal(requests.capabilityConfirm[0].confirmation.action, "drag");
    assert.equal(requests.capabilityConfirm[0].confirmation.observation_id, "obs_0123456789abcdef0123456789abcdef");
    await page.locator("#capabilityEvidence figure").nth(7).waitFor({ timeout: 5000 });
    assert.equal(await page.locator("#capabilityEvidence figure").count(), 8);

    await page.locator("#reviewCapabilityPromotion").click();
    await page.locator("#promotionDialog").waitFor({ state: "visible", timeout: 5000 });
    assert.match(await page.locator("#promotionTarget").innerText(), /phone-01 \/ drag/);
    assert.equal(requests.capabilityPromote.length, 0);
    const promotionResponse = page.waitForResponse(
      response => response.url().endsWith("/capability-trial-browser/promote"),
    );
    await page.locator("#confirmPromotion").click();
    await promotionResponse;
    await page.locator("#capabilityBadge").getByText("等待重启").waitFor({ timeout: 5000 });
    assert.deepEqual(requests.capabilityPromote, [{
      confirmed: true,
      trial_id: "capability-trial-browser",
      device_id: "phone-01",
      action: "drag",
      report_sha256: "a".repeat(64),
      registry_sha256: "b".repeat(64),
    }]);
    assert.equal(requests.confirm.length, 0);
    assert.deepEqual(pageErrors, []);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("failed capability evidence never exposes a promotion button or retries", { timeout: 30000 }, async () => {
  Object.values(requests).forEach(items => { items.length = 0; });
  const server = createServer();
  const { browser, page } = await launchFixturePage(server);
  try {
    assert.equal(await page.locator("#capabilityAcceptancePanel").isHidden(), true);
    await page.locator("details.utility-capability").evaluate(panel => { panel.hidden = false; panel.open = true; });

    await page.locator("#capabilityAction").selectOption("drag");
    await page.locator("#capabilityGoal").fill("失败验收样本");
    await page.locator("#startCapabilityTrial").click();
    await page.locator("#reviewCapabilityAction").click();
    const failedResponse = page.waitForResponse(
      response => response.url().endsWith("/capability-trial-browser/confirm"),
    );
    await page.locator("#confirmRiskAction").click();
    await failedResponse;
    await page.locator("#capabilityBadge").getByText("验收失败").waitFor({ timeout: 5000 });
    assert.equal(requests.capabilityConfirm.length, 1);
    assert.equal(requests.capabilityPromote.length, 0);
    assert.equal(await page.locator("#reviewCapabilityPromotion").count(), 0);
    await page.locator("#capabilityEvidence figure").nth(7).waitFor({ timeout: 5000 });
    assert.equal(await page.locator("#capabilityEvidence figure").count(), 8);
    assert.match(await page.locator("#capabilityStatus").innerText(), /动作后验证未通过/);
  } finally {
    await browser.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

for (const mode of ["paused", "budget_paused"]) {
  test("browser restores actual runtime/repository " + mode, {timeout: 30000}, async () => {
    Object.values(requests).forEach(items => { items.length = 0; });
    const wire = runtimeWire[mode];
    assert.equal(wire.active.length, 1);
    const session = wire.session;
    const server = createServer({
      devices: [{device_id: session.device_id, verified_actions: ["swipe"],
        capability_acceptance_actions: runtimeWire.capabilities}],
      activeSessions: wire.active, restoredSessions: {[session.session_id]: session},
    });
    const {browser, page} = await launchFixturePage(server, {deviceId: session.device_id});
    try {
      await page.locator("#sessionBadge").getByText(
        "已暂停，进度已保留", {exact: true}).waitFor();
      assert.equal(await page.locator("#reviewAction").count(), 0);
      const response = page.waitForResponse(response => response.url().endsWith("/auto"));
      await page.locator("#continueTaskButton").click();
      await response;
      assert.equal(requests.auto.length, 1);
      await page.locator("#sessionBadge").getByText("目标完成", {exact: true}).waitFor();
      assert.equal(requests.confirm.length, 0);
      assert.equal(wire.resumed.status, "succeeded");
      assert.equal(wire.resumed.physical_actions, 1);
    } finally {
      await browser.close();
      server.closeAllConnections();
      await new Promise(resolve => server.close(resolve));
    }
  });
}
