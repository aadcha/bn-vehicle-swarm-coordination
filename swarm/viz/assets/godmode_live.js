(function () {
  "use strict";

  const Engine = window.SwarmCityEngine;
  if (!Engine) {
    throw new Error("SwarmCityEngine failed to load before godmode_live.js.");
  }

  const REGIME_LABELS = {
    pure_av_no_peds: "100% AV",
    pure_av_with_peds: "100% AV + Peds",
    mixed_human_av_peds: "Mixed + Peds"
  };

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function syncSliderFill(sliderEl) {
    if (!sliderEl) return;
    const min = parseFloat(sliderEl.min || "0");
    const max = parseFloat(sliderEl.max || "100");
    const val = parseFloat(sliderEl.value || "0");
    const pct = max > min ? ((val - min) / (max - min)) * 100.0 : 0.0;
    sliderEl.style.setProperty("--control-value", clamp(pct, 0, 100).toFixed(1) + "%");
  }

  function projectWorldToClient(viewport, wx, wy, wz) {
    if (!viewport || !viewport.lastMvp || !viewport.canvas) return null;
    const mvp = viewport.lastMvp;
    const cx = mvp[0] * wx + mvp[4] * wy + mvp[8] * wz + mvp[12];
    const cy = mvp[1] * wx + mvp[5] * wy + mvp[9] * wz + mvp[13];
    const cw = mvp[3] * wx + mvp[7] * wy + mvp[11] * wz + mvp[15];
    if (cw <= 0.08) return null;
    const ndcX = cx / cw;
    const ndcY = cy / cw;
    if (ndcX < -0.82 || ndcX > 0.55 || ndcY < -0.75 || ndcY > 0.70) return null;
    const rect = viewport.canvas.getBoundingClientRect();
    return {
      clientX: rect.left + (ndcX * 0.5 + 0.5) * rect.width,
      clientY: rect.top + (0.5 - ndcY * 0.5) * rect.height
    };
  }

  function bootLiveSandbox() {
    const canvas = document.getElementById("gl-canvas");
    if (!canvas) {
      throw new Error("Missing #gl-canvas element.");
    }

    const sharedVehicleMesh = Engine.buildSculptedVehicleTemplate();
    const sharedDecalQuads = Engine.buildDecalQuadBuffer();

    let viewport = null;
    let liveStream = null;
    let currentScene = null;
    let focusBounds = { centerX: 0.0, centerY: 0.0, spanX: 250.0, spanY: 250.0 };
    let maxCameraDist = 1800.0;

    // Damped Camera State (matching offline CityWebGL2Viewport camera rig)
    let cameraMode = "orbit"; // "orbit" | "birdseye" | "follow"
    const camGoal = { x: 0.0, y: 0.0, yaw: -Math.PI * 0.64, pitch: (42.0 * Math.PI) / 180.0, distance: 260.0 };
    const camCurr = { x: 0.0, y: 0.0, yaw: -Math.PI * 0.64, pitch: (42.0 * Math.PI) / 180.0, distance: 260.0 };
    const chaseState = { initialized: false, x: 0.0, y: 0.0, yaw: 0.0 };
    const eyeScratch = new Float32Array(3);
    const targetScratch = new Float32Array(3);
    let lastCamInfo = { isOrtho: false, enableFade: false, dist: 260.0 };

    // Render layer & God-Mode overlay options passed into viewport.render(...)
    const renderOpts = {
      showDBN: true,
      showConflictCells: true,
      showBuildings: true,
      showPedestrians: true,
      forceSignalFree: false,
      gripMuOverride: 0.85,
      closedLanesOverride: null,
      hoveredLane: null,
      activeMapTool: "inspect"
    };

    let selectedVehId = null;
    let activeTool = "inspect";

    // Live simulation & WebSocket state
    let ws = null;
    let wsConnected = false;
    let reconnectTimer = null;
    let serverState = {
      scenario_id: "",
      network_id: "",
      policy_name: "neural_dbn",
      seed: 3000,
      step_dt: 0.5,
      paused: false,
      speed: 1.0,
      signal_free: false,
      regime: "mixed_human_av_peds",
      av_share: 0.65,
      ped_rate_per_min: 24.0,
      jaywalk_prob: 0.10,
      grip_mu: 0.85,
      wireless_dropout: false,
      closed_lanes: [],
      checkpoint_status: "ready",
      status_text: "Connecting to live SUMO engine..."
    };
    let latestTelemetry = {
      sim_time: 0.0,
      step_idx: 0,
      av_count: 0,
      human_count: 0,
      ped_count: 0,
      throughput_veh_per_hr: 0.0,
      mean_delay_s: 0.0,
      weaving_clearance_pct: null,
      total_collisions: 0,
      grip_mu: 0.85,
      signal_free: false
    };

    let renderSimTime = 0.0;
    let latestSimTime = 0.0;
    let sliderDebounceTimer = null;
    let isDraggingSlider = false;

    // Frame rate counters
    let framesRendered = 0;
    let fpsSmooth = 60.0;
    let lastRafMs = performance.now();
    let lastHudSyncMs = 0.0;

    // DOM Elements
    const connDot = document.getElementById("conn-dot");
    const connLabel = document.getElementById("conn-label");
    const selScenario = document.getElementById("select-scenario");
    const selPolicy = document.getElementById("select-policy");
    const pillSignalFree = document.getElementById("pill-signal-free");
    const toggleSignalFree = document.getElementById("toggle-signal-free");

    const camButtons = Array.from(document.querySelectorAll("[data-cam]"));
    const btnCamFit = document.getElementById("btn-cam-fit");
    const btnLayerArcs = document.getElementById("btn-layer-arcs");
    const btnLayerCells = document.getElementById("btn-layer-cells");
    const btnLayerBldgs = document.getElementById("btn-layer-bldgs");
    const btnDrawerToggle = document.getElementById("btn-drawer-toggle");
    const drawerEl = document.getElementById("godmode-drawer");

    const kpiClock = document.getElementById("kpi-clock");
    const kpiFleet = document.getElementById("kpi-fleet");
    const kpiThroughput = document.getElementById("kpi-throughput");
    const kpiDelay = document.getElementById("kpi-delay");
    const kpiWeave = document.getElementById("kpi-weave");
    const kpiCollisions = document.getElementById("kpi-collisions");
    const kpiGrip = document.getElementById("kpi-grip");

    const regimeTag = document.getElementById("regime-tag");
    const regimeButtons = Array.from(document.querySelectorAll("[data-regime]"));
    const sliderAvShare = document.getElementById("slider-av-share");
    const valAvShare = document.getElementById("val-av-share");
    const sliderPedRate = document.getElementById("slider-ped-rate");
    const valPedRate = document.getElementById("val-ped-rate");
    const sliderJaywalk = document.getElementById("slider-jaywalk");
    const valJaywalk = document.getElementById("val-jaywalk");

    const toggleRain = document.getElementById("toggle-rain");
    const toggleDropout = document.getElementById("toggle-dropout");
    const btnRushWave = document.getElementById("btn-rush-wave");
    const btnDispatchEmerg = document.getElementById("btn-dispatch-emerg");
    const btnClearBlocks = document.getElementById("btn-clear-blocks");
    const statusLine = document.getElementById("status-line");
    const ckptBadge = document.getElementById("ckpt-badge");

    const inspectorCard = document.getElementById("inspector-card");
    const inspId = document.getElementById("insp-id");
    const inspClass = document.getElementById("insp-class");
    const inspSpeed = document.getElementById("insp-speed");
    const inspMode = document.getElementById("insp-mode");
    const inspDelay = document.getElementById("insp-delay");
    const btnInspClose = document.getElementById("btn-insp-close");

    const btnPlayPause = document.getElementById("btn-play-pause");
    const btnStep = document.getElementById("btn-step");
    const btnRestart = document.getElementById("btn-restart");
    const speedButtons = Array.from(document.querySelectorAll("[data-speed]"));
    const toolButtons = Array.from(document.querySelectorAll("[data-tool]"));
    const hoverLaneReadout = document.getElementById("hover-lane-readout");

    function resetCameraToScene(scene, snapImmediately) {
      focusBounds = Engine.computeSmartFocusBounds(scene);
      const focusDiag = Math.hypot(focusBounds.spanX, focusBounds.spanY);
      const minOverviewDist = focusDiag > 360.0 ? 285.0 : 160.0;
      const initDist = Math.max(minOverviewDist, Math.min(415.0, focusDiag * 0.50));
      maxCameraDist = Math.max(950.0, focusDiag * 2.4);

      camGoal.x = focusBounds.centerX;
      camGoal.y = focusBounds.centerY;
      camGoal.yaw = -Math.PI * 0.64;
      camGoal.pitch = (42.0 * Math.PI) / 180.0;
      camGoal.distance = initDist;
      chaseState.initialized = false;

      if (snapImmediately) {
        camCurr.x = camGoal.x;
        camCurr.y = camGoal.y;
        camCurr.yaw = camGoal.yaw;
        camCurr.pitch = camGoal.pitch;
        camCurr.distance = camGoal.distance;
      }
    }

    function computeCurrentEyeAndTarget(dtSec) {
      const alpha = dtSec > 0 ? 1.0 - Math.exp(-16.0 * dtSec) : 1.0;
      camCurr.x += (camGoal.x - camCurr.x) * alpha;
      camCurr.y += (camGoal.y - camCurr.y) * alpha;
      camCurr.yaw += Engine.wrapAngle(camGoal.yaw - camCurr.yaw) * alpha;
      camCurr.pitch += (camGoal.pitch - camCurr.pitch) * alpha;
      camCurr.distance += (camGoal.distance - camCurr.distance) * alpha;

      if (cameraMode === "follow" && viewport) {
        let snap = selectedVehId ? viewport.getVehicleSnapshotById(selectedVehId) : null;
        if (!snap) {
          const nextLead = viewport.findBestLeadVehicleId(focusBounds.centerX, focusBounds.centerY, null);
          if (nextLead) {
            selectedVehId = nextLead;
            snap = viewport.getVehicleSnapshotById(nextLead);
          }
        }
        if (snap) {
          const followAlpha = !chaseState.initialized || dtSec <= 0 ? 1.0 : 1.0 - Math.exp(-6.5 * dtSec);
          chaseState.x += (snap.x - chaseState.x) * followAlpha;
          chaseState.y += (snap.y - chaseState.y) * followAlpha;
          chaseState.yaw +=
            Engine.wrapAngle(snap.yaw - chaseState.yaw) *
            (chaseState.initialized ? 1.0 - Math.exp(-5.0 * dtSec) : 1.0);
          chaseState.initialized = true;

          const c = Math.cos(chaseState.yaw);
          const s = Math.sin(chaseState.yaw);
          targetScratch[0] = chaseState.x + c * 9.0;
          targetScratch[1] = chaseState.y + s * 9.0;
          targetScratch[2] = 1.4;
          eyeScratch[0] = chaseState.x - c * 28.0;
          eyeScratch[1] = chaseState.y - s * 28.0;
          eyeScratch[2] = 14.5;
          return { isOrtho: false, enableFade: true, dist: 32.0 };
        }
      } else {
        chaseState.initialized = false;
      }

      if (cameraMode === "birdseye") {
        targetScratch[0] = camCurr.x;
        targetScratch[1] = camCurr.y;
        targetScratch[2] = 0.0;
        eyeScratch[0] = camCurr.x;
        eyeScratch[1] = camCurr.y;
        eyeScratch[2] = Math.max(120.0, camCurr.distance * 1.25);
        return { isOrtho: true, enableFade: false, dist: camCurr.distance };
      }

      const horiz = camCurr.distance * Math.cos(camCurr.pitch);
      const ez = camCurr.distance * Math.sin(camCurr.pitch);
      targetScratch[0] = camCurr.x;
      targetScratch[1] = camCurr.y;
      targetScratch[2] = 0.0;
      eyeScratch[0] = camCurr.x + horiz * Math.cos(camCurr.yaw);
      eyeScratch[1] = camCurr.y + horiz * Math.sin(camCurr.yaw);
      eyeScratch[2] = Math.max(8.0, ez);
      return {
        isOrtho: false,
        enableFade: camCurr.pitch < 0.88 && camCurr.distance < 165.0,
        dist: camCurr.distance
      };
    }

    function panWorldByScreenDelta(dxPx, dyPx) {
      const panScale = camGoal.distance * 0.00145;
      if (cameraMode === "birdseye") {
        camGoal.x -= dxPx * panScale;
        camGoal.y += dyPx * panScale;
        return;
      }
      const rx = -Math.sin(camCurr.yaw);
      const ry = Math.cos(camCurr.yaw);
      const fx = -Math.cos(camCurr.yaw);
      const fy = -Math.sin(camCurr.yaw);
      const pitchComp = 1.0 / Math.max(0.38, Math.sin(camCurr.pitch));
      camGoal.x += (-rx * dxPx + fx * dyPx * pitchComp) * panScale;
      camGoal.y += (-ry * dxPx + fy * dyPx * pitchComp) * panScale;
    }

    function sendCommand(payload) {
      if (!ws || ws.readyState !== WebSocket.OPEN) return false;
      ws.send(JSON.stringify(payload));
      return true;
    }

    function updateConnectionBadge() {
      connDot.classList.remove("is-live", "is-paused", "is-error");
      if (!wsConnected) {
        connDot.classList.add("is-error");
        connLabel.textContent = "RECONNECTING";
      } else if (serverState.paused) {
        connDot.classList.add("is-paused");
        connLabel.textContent = "PAUSED";
      } else {
        connDot.classList.add("is-live");
        connLabel.textContent = "LIVE";
      }
    }

    function populateSelectOptions(selectEl, items, currentValue) {
      if (!Array.isArray(items) || items.length === 0) return;
      const sig = items.map((it) => it.id).join("|");
      if (selectEl.dataset.sig !== sig) {
        selectEl.textContent = "";
        for (let i = 0; i < items.length; i++) {
          const opt = document.createElement("option");
          opt.value = items[i].id;
          opt.textContent = items[i].label || items[i].id;
          selectEl.appendChild(opt);
        }
        selectEl.dataset.sig = sig;
      }
      if (currentValue) {
        selectEl.value = currentValue;
      }
    }

    function updateMixReadouts(avPct, pedRate, jwPct) {
      const cleanAv = Math.round(clamp(avPct, 0, 100));
      const cleanHum = 100 - cleanAv;
      valAvShare.textContent = cleanAv + "% AV · " + cleanHum + "% HUM";
      valPedRate.textContent = Math.round(Math.max(0, pedRate)) + " /min";
      valJaywalk.textContent = Math.round(clamp(jwPct, 0, 95)) + "%";
      syncSliderFill(sliderAvShare);
      syncSliderFill(sliderPedRate);
      syncSliderFill(sliderJaywalk);
    }

    function applyServerStateToUI(st) {
      serverState = Object.assign({}, serverState, st || {});
      updateConnectionBadge();

      if (serverState.scenario_id && selScenario.options.length > 0) {
        selScenario.value = serverState.scenario_id;
      }
      if (serverState.policy_name && selPolicy.options.length > 0) {
        selPolicy.value = serverState.policy_name;
      }

      const sigFree = Boolean(serverState.signal_free);
      toggleSignalFree.checked = sigFree;
      pillSignalFree.classList.toggle("is-weave-active", sigFree);
      renderOpts.forceSignalFree = sigFree;

      btnPlayPause.textContent = serverState.paused ? "Play" : "Pause";
      btnPlayPause.classList.toggle("is-active", !serverState.paused);

      const spdNum = Number(serverState.speed || 1.0);
      for (let i = 0; i < speedButtons.length; i++) {
        const bSpd = Number(speedButtons[i].dataset.speed);
        speedButtons[i].classList.toggle("is-active", Math.abs(bSpd - spdNum) < 0.05);
      }

      const reg = serverState.regime || "mixed_human_av_peds";
      regimeTag.textContent = REGIME_LABELS[reg] || reg;
      for (let i = 0; i < regimeButtons.length; i++) {
        regimeButtons[i].classList.toggle("is-active", regimeButtons[i].dataset.regime === reg);
      }

      if (!isDraggingSlider) {
        const avPct = Math.round(Number(serverState.av_share ?? 0.65) * 100);
        const pedRate = Math.round(Number(serverState.ped_rate_per_min ?? 0));
        const jwPct = Math.round(Number(serverState.jaywalk_prob ?? 0) * 100);
        sliderAvShare.value = String(clamp(avPct, 0, 100));
        sliderPedRate.value = String(clamp(pedRate, 0, 80));
        sliderJaywalk.value = String(clamp(jwPct, 0, 50));
        updateMixReadouts(avPct, pedRate, jwPct);
      }

      const mu = Number(serverState.grip_mu ?? 0.85);
      renderOpts.gripMuOverride = mu;
      toggleRain.checked = mu < 0.70;
      toggleDropout.checked = Boolean(serverState.wireless_dropout);

      if (Array.isArray(serverState.closed_lanes)) {
        renderOpts.closedLanesOverride = serverState.closed_lanes.slice();
      }

      if (serverState.status_text) {
        statusLine.textContent = serverState.status_text;
      }
      if (serverState.checkpoint_status) {
        ckptBadge.textContent = "DBN · " + serverState.checkpoint_status;
      }

      if (liveStream && liveStream.frames.length > 0) {
        const headFrame = liveStream.frames[liveStream.frames.length - 1];
        headFrame.signalFree = sigFree;
        headFrame.gripMu = mu;
        if (Array.isArray(serverState.closed_lanes)) {
          headFrame.closedLanes = serverState.closed_lanes.slice();
        }
      }
    }

    function updateTelemetryDOM() {
      const tel = latestTelemetry;
      const dispTime = liveStream && liveStream.frames.length > 0 ? renderSimTime : (tel.sim_time || 0.0);
      kpiClock.textContent = Engine.formatMMSS(dispTime) + " · " + Math.round(fpsSmooth) + " fps";
      kpiFleet.textContent =
        (tel.av_count || 0) + " AV · " + (tel.human_count || 0) + " HUM · " + (tel.ped_count || 0) + " PED";
      kpiThroughput.textContent = Math.round(tel.throughput_veh_per_hr || 0).toLocaleString() + " veh/h";
      kpiDelay.textContent = Number(tel.mean_delay_s || 0.0).toFixed(1) + " s";

      if (tel.weaving_clearance_pct === null || tel.weaving_clearance_pct === undefined) {
        kpiWeave.textContent = serverState.signal_free ? "100%" : "--";
      } else {
        kpiWeave.textContent = Math.round(tel.weaving_clearance_pct) + "%";
      }
      kpiWeave.classList.toggle("is-weave", Boolean(serverState.signal_free));

      const cols = Number(tel.total_collisions || 0);
      kpiCollisions.textContent = String(cols);
      kpiCollisions.classList.toggle("is-alert", cols > 0);

      const mu = Number(tel.grip_mu ?? serverState.grip_mu ?? 0.85);
      kpiGrip.textContent = mu.toFixed(2) + " mu";

      // Update selected vehicle inspector if open
      if (viewport && selectedVehId) {
        const snap = viewport.getVehicleSnapshotById(selectedVehId);
        if (snap) {
          inspectorCard.hidden = false;
          inspId.textContent = snap.id;
          inspClass.textContent = snap.is_emerg ? "EMERG" : (snap.is_av ? "AV" : "HUMAN");
          inspSpeed.textContent = snap.v.toFixed(1) + " m/s";
          const mMeta = Engine.MODE_META[String(snap.mode)] || { label: "FREE" };
          inspMode.textContent = mMeta.label || "FREE";
          inspDelay.textContent = "P(d) " + Math.round((snap.d_post || 0) * 100) + "%";
        } else {
          inspectorCard.hidden = true;
        }
      } else {
        inspectorCard.hidden = true;
      }
    }

    function setCameraMode(mode) {
      cameraMode = mode;
      for (let j = 0; j < camButtons.length; j++) {
        camButtons[j].classList.toggle("is-active", camButtons[j].dataset.cam === mode);
      }
    }

    function setActiveTool(toolName) {
      activeTool = toolName;
      renderOpts.activeMapTool = toolName;
      for (let i = 0; i < toolButtons.length; i++) {
        toolButtons[i].classList.toggle("is-active", toolButtons[i].dataset.tool === toolName);
      }
      const isMapTool = toolName !== "inspect";
      canvas.classList.toggle("tool-crosshair", isMapTool);
      if (!isMapTool) {
        renderOpts.hoveredLane = null;
        hoverLaneReadout.textContent = "DRAG ORBIT · CLICK VEHICLE";
      } else {
        hoverLaneReadout.textContent = "CLICK LANE · " + toolName.toUpperCase();
      }
    }

    function pickLaneNow(clientX, clientY) {
      if (!viewport) return null;
      return viewport.pickLaneAtClientXY(
        clientX,
        clientY,
        eyeScratch,
        targetScratch,
        lastCamInfo.dist,
        lastCamInfo.isOrtho
      );
    }

    function handleSceneInit(msg) {
      currentScene = msg.scene;
      const st = msg.state || {};
      const stepDt = Number(st.step_dt || 0.5);

      populateSelectOptions(selScenario, msg.available_scenarios || [], st.scenario_id);
      populateSelectOptions(selPolicy, msg.available_policies || [], st.policy_name);

      liveStream = Engine.createLiveTraceStream(300, stepDt);
      if (msg.initial_frame) {
        liveStream.pushStepFrame(msg.initial_frame);
        latestSimTime = Number(msg.initial_frame.t || 0.0);
        renderSimTime = latestSimTime;
      } else {
        latestSimTime = 0.0;
        renderSimTime = 0.0;
      }

      const cityBuffers = Engine.buildStaticCityBuffers(currentScene);
      if (!viewport) {
        viewport = new Engine.CityWebGL2Viewport(
          canvas,
          currentScene,
          cityBuffers,
          liveStream,
          sharedVehicleMesh,
          sharedDecalQuads
        );
      } else {
        viewport.setSceneAndTrace(currentScene, cityBuffers, liveStream);
      }

      selectedVehId = null;
      renderOpts.hoveredLane = null;
      hoverLaneReadout.textContent =
        activeTool === "inspect" ? "DRAG ORBIT · CLICK VEHICLE" : "CLICK LANE · " + activeTool.toUpperCase();
      resetCameraToScene(currentScene, true);
      setCameraMode("orbit");

      if (msg.telemetry) {
        latestTelemetry = Object.assign({}, latestTelemetry, msg.telemetry);
      }
      applyServerStateToUI(st);

      lastCamInfo = computeCurrentEyeAndTarget(0.0);
      viewport.render(
        eyeScratch,
        targetScratch,
        lastCamInfo.dist,
        lastCamInfo.isOrtho,
        lastCamInfo.enableFade,
        renderSimTime,
        performance.now() * 0.001,
        renderOpts,
        -1
      );
      framesRendered += 1;
      updateTelemetryDOM();
    }

    function handleStepMessage(msg) {
      if (!liveStream || !msg.frame) return;
      const frame = msg.frame;
      const t = Number(frame.t || 0.0);
      if (liveStream.frames.length > 0 && t < latestSimTime - 1e-4) {
        liveStream.resetStream(Number(serverState.step_dt || 0.5));
        renderSimTime = t;
      }
      const hadZeroFrames = liveStream.frames.length === 0;
      liveStream.pushStepFrame(frame);
      if (viewport) {
        viewport.ensureSlotCapacity(Math.max(256, liveStream.numSlots));
        viewport.ensurePedCapacity(Math.max(128, liveStream.numPedSlots));
      }
      latestSimTime = t;
      if (hadZeroFrames) {
        renderSimTime = t;
      }
      if (Array.isArray(frame.closed_lanes)) {
        serverState.closed_lanes = frame.closed_lanes;
        renderOpts.closedLanesOverride = frame.closed_lanes.slice();
      }
      if (typeof frame.grip_mu === "number") {
        serverState.grip_mu = frame.grip_mu;
        renderOpts.gripMuOverride = frame.grip_mu;
      }
      if (typeof frame.signal_free === "boolean" && frame.signal_free !== serverState.signal_free) {
        serverState.signal_free = frame.signal_free;
        renderOpts.forceSignalFree = frame.signal_free;
        toggleSignalFree.checked = frame.signal_free;
        pillSignalFree.classList.toggle("is-weave-active", frame.signal_free);
      }
      if (msg.telemetry) {
        latestTelemetry = Object.assign({}, latestTelemetry, msg.telemetry);
      }
    }

    function connectWebSocket() {
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = wsProto + "//" + window.location.host + "/ws";
      ws = new WebSocket(wsUrl);

      ws.addEventListener("open", () => {
        wsConnected = true;
        updateConnectionBadge();
      });

      ws.addEventListener("message", (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "scene_init") {
          handleSceneInit(msg);
        } else if (msg.type === "step") {
          handleStepMessage(msg);
        } else if (msg.type === "state_sync") {
          if (msg.telemetry) {
            latestTelemetry = Object.assign({}, latestTelemetry, msg.telemetry);
          }
          applyServerStateToUI(msg.state || {});
          updateTelemetryDOM();
        } else if (msg.type === "error") {
          statusLine.textContent = "Error: " + (msg.message || "command rejected");
        }
      });

      ws.addEventListener("close", () => {
        wsConnected = false;
        updateConnectionBadge();
        reconnectTimer = setTimeout(connectWebSocket, 1000);
      });

      ws.addEventListener("error", () => {
        wsConnected = false;
        updateConnectionBadge();
      });
    }

    // UI Event Bindings
    selScenario.addEventListener("change", () => {
      statusLine.textContent = "Loading " + selScenario.value + "...";
      sendCommand({ type: "set_scenario", scenario_id: selScenario.value });
    });

    selPolicy.addEventListener("change", () => {
      statusLine.textContent = "Switching policy to " + selPolicy.value + "...";
      sendCommand({ type: "set_policy", policy_name: selPolicy.value });
    });

    toggleSignalFree.addEventListener("change", () => {
      const enabled = toggleSignalFree.checked;
      pillSignalFree.classList.toggle("is-weave-active", enabled);
      renderOpts.forceSignalFree = enabled;
      sendCommand({ type: "set_signal_free", enabled: enabled });
    });

    for (let i = 0; i < camButtons.length; i++) {
      camButtons[i].addEventListener("click", () => {
        setCameraMode(camButtons[i].dataset.cam);
      });
    }

    btnCamFit.addEventListener("click", () => {
      if (currentScene) {
        resetCameraToScene(currentScene, false);
        setCameraMode("orbit");
      }
    });

    btnLayerArcs.addEventListener("click", () => {
      renderOpts.showDBN = !renderOpts.showDBN;
      btnLayerArcs.classList.toggle("is-active", renderOpts.showDBN);
    });

    btnLayerCells.addEventListener("click", () => {
      renderOpts.showConflictCells = !renderOpts.showConflictCells;
      btnLayerCells.classList.toggle("is-active", renderOpts.showConflictCells);
    });

    btnLayerBldgs.addEventListener("click", () => {
      renderOpts.showBuildings = !renderOpts.showBuildings;
      btnLayerBldgs.classList.toggle("is-active", renderOpts.showBuildings);
    });

    btnDrawerToggle.addEventListener("click", () => {
      const isHidden = !drawerEl.hidden;
      drawerEl.hidden = isHidden;
      btnDrawerToggle.setAttribute("aria-expanded", String(!isHidden));
      btnDrawerToggle.classList.toggle("is-active", !isHidden);
    });

    for (let i = 0; i < regimeButtons.length; i++) {
      regimeButtons[i].addEventListener("click", () => {
        const regime = regimeButtons[i].dataset.regime;
        sendCommand({ type: "set_regime", regime: regime });
      });
    }

    function scheduleMixUpdate() {
      const avPct = Number(sliderAvShare.value);
      const pedRate = Number(sliderPedRate.value);
      const jwPct = Number(sliderJaywalk.value);
      updateMixReadouts(avPct, pedRate, jwPct);
      if (sliderDebounceTimer) clearTimeout(sliderDebounceTimer);
      sliderDebounceTimer = setTimeout(() => {
        sendCommand({
          type: "set_traffic_mix",
          av_share: clamp(avPct / 100.0, 0.0, 1.0),
          ped_rate_per_min: Math.max(0.0, pedRate),
          jaywalk_prob: clamp(jwPct / 100.0, 0.0, 0.95)
        });
      }, 60);
    }

    [sliderAvShare, sliderPedRate, sliderJaywalk].forEach((sl) => {
      sl.addEventListener("pointerdown", () => { isDraggingSlider = true; });
      sl.addEventListener("pointerup", () => { isDraggingSlider = false; });
      sl.addEventListener("pointercancel", () => { isDraggingSlider = false; });
      sl.addEventListener("input", scheduleMixUpdate);
      sl.addEventListener("change", () => {
        isDraggingSlider = false;
        scheduleMixUpdate();
      });
    });

    toggleRain.addEventListener("change", () => {
      const rain = toggleRain.checked;
      const mu = rain ? 0.50 : 0.85;
      renderOpts.gripMuOverride = mu;
      sendCommand({ type: "set_weather", rain: rain, grip_mu: mu });
    });

    toggleDropout.addEventListener("change", () => {
      sendCommand({ type: "set_wireless_dropout", enabled: toggleDropout.checked });
    });

    btnRushWave.addEventListener("click", () => {
      sendCommand({ type: "trigger_rush_wave", count: 12 });
    });

    btnDispatchEmerg.addEventListener("click", () => {
      sendCommand({ type: "map_tool", tool: "emergency" });
    });

    btnClearBlocks.addEventListener("click", () => {
      sendCommand({ type: "clear_roadblocks" });
    });

    btnInspClose.addEventListener("click", () => {
      selectedVehId = null;
      inspectorCard.hidden = true;
    });

    btnPlayPause.addEventListener("click", () => {
      sendCommand({ type: "set_playback", paused: !serverState.paused });
    });

    btnStep.addEventListener("click", () => {
      sendCommand({ type: "step_once" });
    });

    btnRestart.addEventListener("click", () => {
      sendCommand({ type: "reset_episode" });
    });

    for (let i = 0; i < speedButtons.length; i++) {
      speedButtons[i].addEventListener("click", () => {
        const spd = Number(speedButtons[i].dataset.speed || "1");
        sendCommand({ type: "set_playback", speed: spd });
      });
    }

    for (let i = 0; i < toolButtons.length; i++) {
      toolButtons[i].addEventListener("click", () => {
        setActiveTool(toolButtons[i].dataset.tool);
      });
    }

    // Canvas Pointer Orbit / Pan / Zoom & Map Raycast Picking
    let dragState = null;

    canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());

    canvas.addEventListener("pointerdown", (ev) => {
      if (!viewport) return;
      if (canvas.setPointerCapture) {
        canvas.setPointerCapture(ev.pointerId);
      }
      const isPan = ev.button === 2 || ev.button === 1 || ev.shiftKey;
      dragState = {
        pointerId: ev.pointerId,
        startX: ev.clientX,
        startY: ev.clientY,
        lastX: ev.clientX,
        lastY: ev.clientY,
        isPan: isPan,
        moved: false
      };
    });

    canvas.addEventListener("pointermove", (ev) => {
      if (!viewport) return;
      if (dragState && dragState.pointerId === ev.pointerId) {
        const dx = ev.clientX - dragState.lastX;
        const dy = ev.clientY - dragState.lastY;
        dragState.lastX = ev.clientX;
        dragState.lastY = ev.clientY;
        if (Math.hypot(ev.clientX - dragState.startX, ev.clientY - dragState.startY) > 4.5) {
          dragState.moved = true;
        }
        if (cameraMode === "follow" && dragState.moved) {
          setCameraMode("orbit");
        }
        if (dragState.isPan || cameraMode === "birdseye") {
          panWorldByScreenDelta(dx, dy);
        } else {
          camGoal.yaw -= dx * 0.0052;
          camGoal.pitch = clamp(camGoal.pitch + dy * 0.0042, 0.16, 1.46);
        }
        return;
      }

      if (activeTool !== "inspect") {
        const hit = pickLaneNow(ev.clientX, ev.clientY);
        if (hit) {
          renderOpts.hoveredLane = hit;
          hoverLaneReadout.textContent = hit.laneId + " · " + activeTool.toUpperCase();
        } else {
          renderOpts.hoveredLane = null;
          hoverLaneReadout.textContent = "CLICK LANE · " + activeTool.toUpperCase();
        }
      }
    });

    function finishPointer(ev) {
      if (!viewport || !dragState || dragState.pointerId !== ev.pointerId) return;
      const wasClick = !dragState.moved && ev.button === 0 && !ev.shiftKey;
      dragState = null;
      if (!wasClick) return;

      if (activeTool === "inspect") {
        selectedVehId = viewport.pickVehicleAtClientXY(ev.clientX, ev.clientY);
        updateTelemetryDOM();
      } else {
        const hit = pickLaneNow(ev.clientX, ev.clientY);
        if (hit) {
          sendCommand({
            type: "map_tool",
            tool: activeTool,
            lane_id: hit.laneId,
            edge_id: hit.edgeId,
            lane_index: hit.laneIndex
          });
        } else if (activeTool === "emergency") {
          sendCommand({ type: "map_tool", tool: "emergency" });
        } else {
          statusLine.textContent = "Click closer to a street lane";
        }
      }
    }

    canvas.addEventListener("pointerup", finishPointer);
    canvas.addEventListener("pointercancel", () => { dragState = null; });

    canvas.addEventListener("wheel", (ev) => {
      if (!viewport) return;
      ev.preventDefault();
      if (cameraMode === "follow") {
        setCameraMode("orbit");
      }
      const factor = Math.exp(ev.deltaY * 0.0011);
      camGoal.distance = clamp(camGoal.distance * factor, 22.0, maxCameraDist);
    }, { passive: false });

    window.addEventListener("resize", () => {
      if (viewport) viewport._sizeDirty = true;
    });

    window.addEventListener("keydown", (ev) => {
      const tag = ev.target && ev.target.tagName ? ev.target.tagName.toLowerCase() : "";
      if (tag === "input" || tag === "select" || tag === "textarea") return;
      if (ev.code === "Space") {
        ev.preventDefault();
        sendCommand({ type: "set_playback", paused: !serverState.paused });
      } else if (ev.key === ".") {
        ev.preventDefault();
        sendCommand({ type: "step_once" });
      } else if (ev.key === "1") {
        setActiveTool("inspect");
      } else if (ev.key === "2") {
        setActiveTool("roadblock");
      } else if (ev.key === "3") {
        setActiveTool("delivery");
      } else if (ev.key === "4") {
        setActiveTool("emergency");
      } else if (ev.key === "w" || ev.key === "W") {
        toggleSignalFree.checked = !toggleSignalFree.checked;
        toggleSignalFree.dispatchEvent(new Event("change"));
      } else if (ev.key === "r" || ev.key === "R") {
        btnCamFit.click();
      }
    });

    // Smooth 60-120 Hz Animation & Sub-Step Hermite Interpolation Loop
    function onAnimationFrame(nowMs) {
      const rawDt = (nowMs - lastRafMs) * 0.001;
      lastRafMs = nowMs;
      if (rawDt > 0.001 && rawDt < 0.25) {
        const instFps = 1.0 / rawDt;
        fpsSmooth = fpsSmooth * 0.90 + instFps * 0.10;
      }
      const wallDt = clamp(rawDt, 0.0, 0.08);

      if (viewport && liveStream && liveStream.frames.length > 0) {
        const stepDt = Math.max(0.05, Number(serverState.step_dt || 0.5));
        const minBufferedT = liveStream.frames[0].t;
        if (renderSimTime < minBufferedT) {
          renderSimTime = minBufferedT;
        }

        if (serverState.paused) {
          const diff = latestSimTime - renderSimTime;
          if (Math.abs(diff) > 1e-4) {
            const stepGlide = Math.min(Math.abs(diff), wallDt * Math.max(2.5, Math.abs(diff) * 8.0));
            renderSimTime += Math.sign(diff) * stepGlide;
          } else {
            renderSimTime = latestSimTime;
          }
        } else {
          const spd = Math.max(0.1, Number(serverState.speed || 1.0));
          const lag = latestSimTime - renderSimTime;
          const targetLag = stepDt;
          if (lag > stepDt * 8.0) {
            renderSimTime = latestSimTime - targetLag;
          } else {
            let rateScale = 1.0;
            if (lag > targetLag * 1.6) {
              rateScale = 1.0 + clamp((lag - targetLag) * 0.45, 0.0, 1.25);
            } else if (lag < targetLag * 0.35) {
              rateScale = clamp(lag / Math.max(0.05, targetLag * 0.35), 0.0, 1.0);
            }
            renderSimTime = Math.min(latestSimTime, renderSimTime + wallDt * spd * rateScale);
          }
        }

        lastCamInfo = computeCurrentEyeAndTarget(wallDt);
        const selSlot = selectedVehId ? (liveStream.idToSlot.get(selectedVehId) ?? -1) : -1;
        viewport.render(
          eyeScratch,
          targetScratch,
          lastCamInfo.dist,
          lastCamInfo.isOrtho,
          lastCamInfo.enableFade,
          renderSimTime,
          nowMs * 0.001,
          renderOpts,
          selSlot
        );
        framesRendered += 1;
      }

      if (nowMs - lastHudSyncMs >= 100.0) {
        lastHudSyncMs = nowMs;
        updateTelemetryDOM();
      }

      requestAnimationFrame(onAnimationFrame);
    }

    // Diagnostic & Real-Browser QA API
    window.__GODMODE_LIVE__ = {
      getState: function () {
        return Object.assign({}, serverState);
      },
      getTelemetry: function () {
        return Object.assign({}, latestTelemetry);
      },
      getStats: function () {
        return {
          connected: wsConnected,
          fps: Number(fpsSmooth.toFixed(1)),
          framesRendered: framesRendered,
          streamFrames: liveStream ? liveStream.frames.length : 0,
          renderSimTime: Number(renderSimTime.toFixed(3)),
          latestSimTime: Number(latestSimTime.toFixed(3)),
          glError: viewport && viewport.gl ? viewport.gl.getError() : -1,
          activeTool: activeTool,
          hoveredLaneId: renderOpts.hoveredLane ? renderOpts.hoveredLane.laneId : null,
          selectedVehId: selectedVehId,
          canvasWidth: canvas.width,
          canvasHeight: canvas.height
        };
      },
      sendCommand: sendCommand,
      setTool: setActiveTool,
      pickLaneAt: pickLaneNow,
      findVisibleLaneScreenPoint: function () {
        if (!viewport || !viewport.staticBuffers) return null;
        const segs = viewport.staticBuffers.lanePickSegments || [];
        for (let i = 0; i < segs.length; i++) {
          const s = segs[i];
          const mx = 0.5 * (s.ax + s.bx);
          const my = 0.5 * (s.ay + s.by);
          const pt = projectWorldToClient(viewport, mx, my, 0.04);
          if (!pt) continue;
          const rx = Math.round(pt.clientX);
          const ry = Math.round(pt.clientY);
          if (document.elementFromPoint(rx, ry) !== canvas) continue;
          const verify = pickLaneNow(rx, ry);
          if (verify && verify.laneId) {
            return {
              clientX: rx,
              clientY: ry,
              laneId: verify.laneId,
              edgeId: verify.edgeId,
              laneIndex: verify.laneIndex
            };
          }
        }
        return null;
      }
    };

    syncSliderFill(sliderAvShare);
    syncSliderFill(sliderPedRate);
    syncSliderFill(sliderJaywalk);
    connectWebSocket();
    requestAnimationFrame(onAnimationFrame);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootLiveSandbox);
  } else {
    bootLiveSandbox();
  }
})();
