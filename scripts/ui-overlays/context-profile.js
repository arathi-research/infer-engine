/**
 * Infer-server switcher for the llama Web UI (:8080).
 * Keeps the native bottom-right model pill (info popover) intact — that
 * dropdown only knows the one loaded GGUF. Our extra chevron opens the same
 * dark card: Models (switch-model.sh) then Contexts (switch-context.sh),
 * via infer-context-router on the same host :8090 (Tailscale-safe).
 * Injected by scripts/patch-llama-ui.sh — do not edit the staged .ui-llama copy.
 */
(function () {
  "use strict";

  if (window.__inferContextProfile) return;
  window.__inferContextProfile = true;

  const ROUTER_PORT = 8090;
  const ROUTER_BASE =
    location.protocol + "//" + location.hostname + ":" + ROUTER_PORT;

  // Never persist the LAN credential or borrow the chat client's credentials.
  let lanBearer = "";
  async function routerFetch(url, options = {}) {
    if (!lanBearer) throw new Error("Enter the existing LAN API key in the switcher.");
    const headers = new Headers(options.headers || {});
    headers.set("Authorization", "Bearer " + lanBearer);
    const response = await fetch(url, { ...options, headers });
    if (response.status === 401) lanBearer = "";
    return response;
  }
  // 3090 picker seeds — live list comes from GET :8090/status.
  // Labels match context-router MODEL_META / UI_MODELS / UI_PRESETS.
  const MODELS = [
    {
      id: "moe",
      label: "Qwen3 MoE",
      hint: "18G Q4 · 30B-A3B · daily driver",
      role: "daily",
    },
    {
      id: "glmflash",
      label: "GLM-Flash",
      hint: "18G Q4 · 4.7 Flash · premium",
      role: "premium",
    },
  ];

  const PRESETS = [
    {
      id: "agent-daily",
      label: "Agent daily",
      hint: "MoE · 32k · infer",
    },
    {
      id: "agent-long",
      label: "Agent long",
      hint: "MoE · 48k GPU · infer",
    },
    {
      id: "glm-premium",
      label: "GLM premium",
      hint: "Flash · 32k · infer",
    },
    {
      id: "glm-long",
      label: "GLM long",
      hint: "Flash · long-gpu · infer",
    },
    {
      id: "strata-coder",
      label: "Strata Coder128",
      hint: "Flash-Next IQ1_M · 128k · stops infer",
    },
    {
      id: "strata-flash",
      label: "Strata Flash-Next",
      hint: "Q2_0 · 128k · vision · stops infer",
    },
  ];

  const PROFILES = [
    {
      id: "daily",
      label: "Daily",
      hint: "32k · fast",
    },
    {
      id: "daily-spec",
      label: "Daily Spec",
      hint: "32k · draft 0.5B",
    },
    {
      id: "long-gpu",
      label: "Long GPU",
      hint: "64k",
    },
    {
      id: "long-ram",
      label: "Long RAM",
      hint: "128k · slow",
    },
  ];

  // Native pill shows llama-server --alias (real GGUF name), often with spaces
  // ("Bonsai 27B Q1 0"). Match family tokens, not a single hyphenated spelling.
  // Keep gpt-4o-mini* so an un-restarted leftover server still gets the card.
  const MODEL_RE =
    /(?:Qwen3|Qwen2\.5|Qwen_|Meta-Llama|Llama-3|GLM-4\.7|glm-4\.7|glm-4|GLM-4|Ternary[\s-]*Bonsai|Bonsai|gpt-4o-mini)/i;
  const CHROME_RE =
    /^(send|add files|open |new chat|settings|expand|collapse|search)/i;
  const PILL_ATTR = "data-infer-ctx-pill";
  const HOST_ATTR = "data-infer-ctx-host";

  const style = document.createElement("style");
  style.textContent = `
/* Keep native model button visible; only row-align our chevron beside it. */
[${HOST_ATTR}] {
  display: inline-flex !important;
  flex-direction: row !important;
  align-items: center !important;
  gap: 0.15rem;
  position: relative;
}
#infer-ctx-pill-root {
  position: relative;
  display: inline-flex;
  align-items: center;
  z-index: 5;
  font: 600 12px/1.2 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
#infer-ctx-pill-root .infer-ctx-trigger {
  appearance: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 1.5rem;
  height: 1.5rem;
  padding: 0;
  border: 0;
  border-radius: 0.25rem;
  background: color-mix(in srgb, CanvasText 10%, transparent);
  color: inherit;
  cursor: pointer;
  font: inherit;
}
#infer-ctx-pill-root .infer-ctx-trigger:hover:not(:disabled) {
  background: color-mix(in srgb, CanvasText 18%, transparent);
}
#infer-ctx-pill-root .infer-ctx-trigger:focus-visible {
  outline: 2px solid color-mix(in srgb, CanvasText 35%, transparent);
  outline-offset: 2px;
}
#infer-ctx-pill-root .infer-ctx-trigger:disabled {
  opacity: 0.6;
  cursor: wait;
}
#infer-ctx-pill-root .infer-ctx-chevron {
  width: 0.875rem;
  height: 0.875rem;
  opacity: 0.9;
}
#infer-ctx-menu-portal,
#infer-ctx-pill-root .infer-ctx-menu {
  /* fixed + body portal: chat form ancestors use backdrop-filter/overflow and trap fixed */
  position: fixed;
  min-width: 15.5rem;
  max-width: min(22rem, calc(100vw - 1.5rem));
  max-height: min(70vh, 34rem);
  overflow-y: auto;
  padding: 0.3rem;
  border-radius: 0.5rem;
  border: 1px solid color-mix(in srgb, CanvasText 18%, transparent);
  background: #1e2420;
  color: #e8ece8;
  backdrop-filter: blur(10px);
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
  z-index: 2147483000;
  font: 600 12px/1.2 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
#infer-ctx-menu-portal .infer-ctx-heading,
#infer-ctx-pill-root .infer-ctx-heading {
  padding: 0.4rem 0.55rem 0.2rem;
  color: color-mix(in srgb, #e8ece8 50%, transparent);
  font-size: 0.62rem;
  font-weight: 650;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
#infer-ctx-menu-portal .infer-ctx-option + .infer-ctx-heading,
#infer-ctx-pill-root .infer-ctx-option + .infer-ctx-heading {
  margin-top: 0.15rem;
  padding-top: 0.45rem;
  border-top: 1px solid color-mix(in srgb, #e8ece8 12%, transparent);
}
#infer-ctx-menu-portal[hidden],
#infer-ctx-pill-root .infer-ctx-menu[hidden] {
  display: none !important;
}
#infer-ctx-menu-portal .infer-ctx-option,
#infer-ctx-pill-root .infer-ctx-option {
  appearance: none;
  width: 100%;
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 0.15rem 0.65rem;
  align-items: baseline;
  text-align: left;
  border: 0;
  border-radius: 0.35rem;
  padding: 0.45rem 0.55rem;
  background: transparent;
  color: inherit;
  cursor: pointer;
  font: inherit;
}
#infer-ctx-menu-portal .infer-ctx-option:hover:not(:disabled),
#infer-ctx-menu-portal .infer-ctx-option:focus-visible,
#infer-ctx-pill-root .infer-ctx-option:hover:not(:disabled),
#infer-ctx-pill-root .infer-ctx-option:focus-visible {
  background: color-mix(in srgb, CanvasText 12%, transparent);
  outline: none;
}
#infer-ctx-menu-portal .infer-ctx-option.active,
#infer-ctx-pill-root .infer-ctx-option.active {
  background: color-mix(in srgb, CanvasText 10%, transparent);
  box-shadow: inset 2px 0 0 #c4a35a;
}
#infer-ctx-menu-portal .infer-ctx-option:disabled,
#infer-ctx-pill-root .infer-ctx-option:disabled {
  opacity: 0.55;
  cursor: wait;
}
#infer-ctx-menu-portal .infer-ctx-option .mid,
#infer-ctx-pill-root .infer-ctx-option .mid {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.72rem;
  font-weight: 600;
}
#infer-ctx-menu-portal .infer-ctx-option .sub,
#infer-ctx-pill-root .infer-ctx-option .sub {
  grid-column: 1 / -1;
  color: color-mix(in srgb, #e8ece8 55%, transparent);
  font-size: 0.68rem;
  font-weight: 500;
}
#infer-ctx-menu-portal .infer-ctx-option .tag,
#infer-ctx-pill-root .infer-ctx-option .tag {
  color: color-mix(in srgb, #e8ece8 55%, transparent);
  font-size: 0.65rem;
  font-weight: 600;
}
#infer-ctx-menu-portal .infer-ctx-status,
#infer-ctx-pill-root .infer-ctx-status {
  margin-top: 0.25rem;
  padding: 0.35rem 0.45rem 0.15rem;
  border-top: 1px solid color-mix(in srgb, #e8ece8 12%, transparent);
  color: color-mix(in srgb, #e8ece8 60%, transparent);
  font-size: 0.65rem;
  font-weight: 500;
}
#infer-ctx-menu-portal .infer-ctx-status .busy,
#infer-ctx-pill-root .infer-ctx-status .busy {
  color: #d4a574;
  font-weight: 650;
}
#infer-ctx-menu-portal .infer-ctx-status .err,
#infer-ctx-pill-root .infer-ctx-status .err {
  color: #e0a090;
  font-weight: 550;
}
`;
  document.documentElement.appendChild(style);

  const ICON_CHEVRON =
    '<svg class="infer-ctx-chevron" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>';

  let currentProfile = "daily";
  let currentModel = "moe";
  let currentModelId = "";
  let currentFamily = "";
  let currentNctx = null;
  let currentEngine = "infer";
  let currentPreset = "";
  let currentStrataPreset = "";
  let liveProfiles = PROFILES.slice();
  let livePresets = PRESETS.slice();
  let liveModels = MODELS.slice();
  let modelButtons = [];
  let presetButtons = [];
  let presetHost = null;
  let modelHost = null;
  let ctxHost = null;
  let switching = false;
  let open = false;
  let pollTimer = null;
  let rootEl = null;
  let triggerEl = null;
  let menuEl = null;
  let busyEl = null;
  let errEl = null;
  let nctxEl = null;
  let modelEl = null;
  let optionButtons = [];
  let mountedHost = null;

  function sleep(ms) {
    return new Promise((r) => setTimeout(r, ms));
  }

  function profileById(id) {
    return (
      liveProfiles.find((p) => p.id === id) ||
      PROFILES.find((p) => p.id === id) ||
      liveProfiles[0] ||
      PROFILES[0]
    );
  }

  function contextHint(p) {
    if (!p) return "";
    let hint = p.hint || "";
    if (!hint && p.n_ctx != null) {
      const n = Number(p.n_ctx);
      hint =
        Number.isFinite(n) && n >= 1024 && n % 1024 === 0
          ? n / 1024 + "k"
          : String(p.n_ctx);
    }
    if (p.available === false && p.reason) {
      hint = hint ? hint + " · " + p.reason : p.reason;
    }
    return hint;
  }

  function makeRow(item, kind) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "infer-ctx-option";
    b.setAttribute("role", "option");
    if (kind === "preset") b.dataset.preset = item.id;
    else if (kind === "model") b.dataset.alias = item.id;
    else b.dataset.profile = item.id;
    b.innerHTML =
      '<span class="mid"></span>' +
      '<span class="tag"></span>' +
      '<span class="sub"></span>';
    b.querySelector(".mid").textContent = item.label || item.id;
    b.querySelector(".tag").textContent =
      kind === "preset" && item.engine ? item.engine : item.id;
    let sub = item.hint || "";
    if (kind === "profile") sub = contextHint(item);
    b.querySelector(".sub").textContent = sub;
    if (kind === "profile" && item.available === false) {
      b.disabled = true;
      b.dataset.unavailable = "1";
      if (item.reason) b.title = item.reason;
    }
    b.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      if (kind === "preset") {
        if (item.id === currentPreset && !switching) {
          setOpen(false);
          return;
        }
        switchToPreset(item.id);
        return;
      }
      if (kind === "model") {
        if (
          item.id === currentModel &&
          currentEngine === "infer" &&
          !switching
        ) {
          setOpen(false);
          return;
        }
        switchToModel(item.id);
        return;
      }
      if (
        item.id === currentProfile &&
        currentEngine === "infer" &&
        !switching
      ) {
        setOpen(false);
        return;
      }
      switchTo(item.id);
    });
    return b;
  }

  function rebuildOptionButtons() {
    optionButtons = presetButtons.concat(modelButtons);
    if (ctxHost) {
      optionButtons = optionButtons.concat(
        Array.from(ctxHost.querySelectorAll(".infer-ctx-option"))
      );
    }
  }

  function syncPresetRows(presets) {
    if (!presetHost) return;
    const incoming = (presets || []).filter((p) => p && p.id);
    livePresets = incoming.length ? incoming : PRESETS.slice();
    presetHost.replaceChildren();
    presetButtons = livePresets.map((p) => {
      const b = makeRow(p, "preset");
      presetHost.appendChild(b);
      return b;
    });
    rebuildOptionButtons();
  }

  function syncModelRows(models) {
    if (!modelHost) return;
    const incoming = (models || []).filter((m) => m && m.id);
    liveModels = incoming.length ? incoming : MODELS.slice();
    modelHost.replaceChildren();
    modelButtons = liveModels.map((m) => {
      const b = makeRow(m, "model");
      modelHost.appendChild(b);
      return b;
    });
    rebuildOptionButtons();
  }

  function syncContextRows(profiles) {
    if (!ctxHost) return;
    // Family rows from GET :8090/status.profiles (hint, n_ctx, available/reason).
    // Hardcoded PROFILES only if the router sent nothing.
    const incoming = (profiles || []).filter((p) => p && p.id);
    liveProfiles = incoming.length ? incoming : PROFILES.slice();
    ctxHost.replaceChildren();
    liveProfiles.forEach((p) => {
      const row = { ...p };
      if (currentEngine === "strata" || currentEngine === "sglang") {
        row.available = false;
        row.reason = "infer only — pick Agent/GLM preset to return";
      }
      ctxHost.appendChild(makeRow(row, "profile"));
    });
    rebuildOptionButtons();
  }

  function setError(msg) {
    if (!errEl) return;
    if (!msg) {
      errEl.hidden = true;
      errEl.textContent = "";
      return;
    }
    errEl.hidden = false;
    errEl.textContent = msg;
  }

  function positionMenu() {
    if (!menuEl || !triggerEl || menuEl.hidden) return;
    // Portal to body so position:fixed isn't trapped by backdrop-filter ancestors.
    if (menuEl.parentElement !== document.body) {
      document.body.appendChild(menuEl);
    }
    const rect = triggerEl.getBoundingClientRect();
    const gap = 6;
    const mh = menuEl.offsetHeight || 420;
    const mw = Math.max(
      menuEl.offsetWidth || 248,
      Math.min(280, Math.max(rect.width, 200))
    );
    let top = rect.top - mh - gap;
    if (top < 8) {
      top = Math.min(rect.bottom + gap, window.innerHeight - mh - 8);
    }
    let left = rect.right - mw;
    left = Math.max(8, Math.min(left, window.innerWidth - mw - 8));
    menuEl.style.top = Math.round(Math.max(8, top)) + "px";
    menuEl.style.left = Math.round(left) + "px";
    menuEl.style.right = "auto";
    menuEl.style.bottom = "auto";
    menuEl.style.width = Math.round(mw) + "px";
  }

  function setOpen(next) {
    open = !!next;
    if (!menuEl || !triggerEl) return;
    menuEl.hidden = !open;
    triggerEl.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      positionMenu();
      requestAnimationFrame(positionMenu);
    } else if (menuEl.parentElement === document.body && rootEl) {
      rootEl.appendChild(menuEl);
    }
  }

  function formatSwitchLine(s, fallbackTarget) {
    const target = (s && s.switching_to) || fallbackTarget || "";
    const stage = (s && s.switch_stage) || "";
    const detail = (s && s.switch_detail) || "";
    const elapsed = s && s.switch_elapsed_s;
    const expected = s && s.switch_expected_s;
    let line = target ? "switching → " + target : "switching…";
    if (stage && stage !== "starting") {
      line += " · " + String(stage).replace(/_/g, " ");
    }
    if (detail) {
      const short = detail.length > 64 ? detail.slice(0, 61) + "…" : detail;
      if (line.indexOf(short.slice(0, 20)) < 0) line += " · " + short;
    }
    if (elapsed != null) {
      line += " · " + Math.round(Number(elapsed)) + "s";
      if (expected) line += "/" + expected + "s";
    } else if (expected) {
      line += " · up to ~" + expected + "s";
    }
    const strataish =
      String(target).indexOf("strata") >= 0 ||
      String(stage).indexOf("strata") >= 0 ||
      String(detail).toLowerCase().indexOf("strata") >= 0;
    if (strataish && line.indexOf("30–120") < 0 && line.indexOf("30-120") < 0) {
      line += " (Strata ~30–120s)";
    }
    return line;
  }

  function setBusyUi(busy, switchingTo, statusObj) {
    switching = !!busy;
    if (triggerEl) triggerEl.disabled = switching;
    optionButtons.forEach((b) => {
      b.disabled = switching;
    });
    if (!busyEl) return;
    if (switching) {
      busyEl.hidden = false;
      busyEl.textContent = formatSwitchLine(statusObj || {}, switchingTo);
      setOpen(true);
    } else {
      busyEl.hidden = true;
      busyEl.textContent = "";
    }
  }

  function applyStatus(s) {
    currentProfile = s.profile || currentProfile || "daily";
    currentModel = s.model || currentModel || "moe";
    currentModelId = s.model_id || currentModelId;
    currentFamily = s.family || currentFamily;
    currentNctx = s.n_ctx != null ? s.n_ctx : currentNctx;
    currentEngine = s.engine || currentEngine || "infer";
    currentPreset = s.preset || "";
    currentStrataPreset = s.strata_preset || "";
    if (s.presets) syncPresetRows(s.presets);
    if (s.models) syncModelRows(s.models);
    if (s.profiles) syncContextRows(s.profiles);
    const p = profileById(currentProfile);
    const onDisk = {};
    (s.models || []).forEach((m) => {
      onDisk[m.id] = m.on_disk;
    });
    if (nctxEl) {
      const engBit =
        currentEngine === "strata"
          ? "strata · " + (currentStrataPreset || "?") + " · "
          : currentFamily
            ? currentFamily + " · "
            : "";
      nctxEl.textContent =
        engBit +
        "n_ctx " +
        (currentNctx != null ? String(currentNctx) : "?");
    }
    if (modelEl) {
      if (currentEngine === "strata") {
        modelEl.textContent =
          "engine strata · " + (currentStrataPreset || "running");
      } else {
        modelEl.textContent = currentModelId
          ? "model " + currentModel + " · " + currentModelId
          : "model " + currentModel;
      }
    }
    optionButtons.forEach((b) => {
      let active = false;
      if (b.dataset.preset) active = b.dataset.preset === currentPreset;
      else if (b.dataset.alias)
        active = currentEngine === "infer" && b.dataset.alias === currentModel;
      else if (b.dataset.profile)
        active =
          currentEngine === "infer" && b.dataset.profile === currentProfile;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
      const missing = !!b.dataset.alias && onDisk[b.dataset.alias] === false;
      const unavailable = b.dataset.unavailable === "1";
      b.disabled = !!s.busy || switching || missing || unavailable;
    });
    if (triggerEl) {
      const who =
        currentEngine === "strata"
          ? "strata " + (currentStrataPreset || "")
          : currentModel + ", " + p.id;
      triggerEl.setAttribute(
        "aria-label",
        "Switch preset, model, or context (" + who.trim() + ")"
      );
      triggerEl.title =
        currentEngine === "strata"
          ? "Engine: Strata · " +
            (currentStrataPreset || "?") +
            " · click to switch"
          : "Model: " +
            currentModel +
            " · context: " +
            p.label +
            " · click to switch";
    }
    // Always mirror server busy/progress — keep polling live during switches.
    setBusyUi(!!s.busy || switching, s.switching_to, s);
    if (s.switch_error) setError(String(s.switch_error));
    else if (!s.busy && !switching) setError("");
    if (triggerEl) triggerEl.disabled = !!s.busy || switching;
  }

  async function refreshStatus() {
    const r = await routerFetch(ROUTER_BASE + "/status", { cache: "no-store" });
    if (!r.ok) throw new Error("status HTTP " + r.status);
    const s = await r.json();
    applyStatus(s);
    return s;
  }

  async function waitLlamaReady(timeoutMs) {
    const deadline = Date.now() + (timeoutMs || 180000);
    while (Date.now() < deadline) {
      try {
        const r = await fetch("./health", { cache: "no-store" });
        if (r.ok) return true;
      } catch (_) {
        /* restarting — also fine to probe router */
      }
      try {
        const s = await refreshStatus();
        if (s && ["strata", "sglang"].includes(s.engine) && !s.busy) return true;
      } catch (_) {
        /* router briefly unavailable */
      }
      await sleep(800);
    }
    return false;
  }

  async function waitSwitchDone(timeoutMs) {
    const deadline = Date.now() + (timeoutMs || 320000);
    let last = null;
    while (Date.now() < deadline) {
      try {
        last = await refreshStatus();
        if (last && !last.busy) {
          if (last.switch_error) throw new Error(last.switch_error);
          return last;
        }
      } catch (e) {
        if (e && e.message && String(e.message).indexOf("switch") >= 0) {
          throw e;
        }
        /* transient */
      }
      await sleep(1000);
    }
    throw new Error(
      (last && (last.switch_error || last.switch_detail)) ||
        "switch timed out after " +
          Math.round((timeoutMs || 320000) / 1000) +
          "s"
    );
  }

  async function postAndReload(url, body, label) {
    setError("");
    const strataish = /strata|sglang/.test(String(label));
    setBusyUi(true, label, {
      switching_to: label,
      switch_stage: "starting",
      switch_expected_s: strataish ? 120 : 45,
      switch_detail: strataish
        ? "Engine loading — authenticated status updates live"
        : "restarting infer (~10–40s)",
    });
    try {
      const r = await routerFetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok && r.status !== 202) {
        throw new Error(
          (data.error && data.error.message) || "switch HTTP " + r.status
        );
      }
      applyStatus(data);
      // Async job: poll /status for stages + elapsed instead of blocking POST.
      if (data.async || r.status === 202 || data.busy) {
        await waitSwitchDone(strataish ? 910000 : 200000);
      }
      if (busyEl) {
        busyEl.hidden = false;
        busyEl.textContent = "reconnecting…";
      }
      const ok = await waitLlamaReady(strataish ? 60000 : 180000);
      if (!ok) {
        throw new Error(":8080 did not come back after switch");
      }
      // Non-infer engines do not serve this picker; use the authenticated router UI.
      if (strataish || ["strata", "sglang"].includes(currentEngine)) {
        location.href = ROUTER_BASE + "/";
        return;
      }
      location.reload();
    } catch (e) {
      setError(String(e.message || e));
      switching = false;
      setBusyUi(false, null);
      try {
        await refreshStatus();
      } catch (_) {
        /* ignore */
      }
    }
  }

  function switchTo(profile) {
    return postAndReload(ROUTER_BASE + "/switch", { profile }, profile);
  }

  function switchToModel(alias) {
    return postAndReload(
      ROUTER_BASE + "/switch-model",
      { alias },
      alias
    );
  }

  function switchToPreset(preset) {
    return postAndReload(
      ROUTER_BASE + "/switch-preset",
      { preset },
      preset
    );
  }

  function buildRoot() {
    const root = document.createElement("div");
    root.id = "infer-ctx-pill-root";
    root.setAttribute(PILL_ATTR, "1");
    root.setAttribute("role", "group");
    root.setAttribute("aria-label", "Preset, model, and context switcher");

    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = "infer-ctx-trigger";
    trigger.setAttribute("aria-haspopup", "listbox");
    trigger.setAttribute("aria-expanded", "false");
    trigger.title = "Switch preset, model, or context";
    trigger.innerHTML = ICON_CHEVRON;

    const menu = document.createElement("div");
    menu.id = "infer-ctx-menu-portal";
    menu.className = "infer-ctx-menu";
    menu.setAttribute("role", "listbox");
    menu.setAttribute("aria-label", "Presets, models, and context profiles");
    menu.hidden = true;

    function heading(text) {
      const h = document.createElement("div");
      h.className = "infer-ctx-heading";
      h.textContent = text;
      return h;
    }
    const auth = document.createElement("form");
    const authLabel = document.createElement("label");
    authLabel.textContent = "Existing LAN API key (this page only)";
    const authInput = document.createElement("input");
    authInput.type = "password";
    authInput.autocomplete = "off";
    authInput.required = true;
    authInput.setAttribute("aria-label", "Existing LAN API key");
    const authButton = document.createElement("button");
    authButton.type = "submit";
    authButton.textContent = "Unlock switcher";
    authLabel.appendChild(authInput);
    auth.appendChild(authLabel);
    auth.appendChild(authButton);
    auth.addEventListener("submit", (event) => {
      event.preventDefault();
      event.stopPropagation();
      lanBearer = authInput.value;
      authInput.value = "";
      refreshStatus().catch((error) => setError(String(error.message || error)));
    });
    menu.appendChild(auth);

    menu.appendChild(heading("Presets"));
    presetHost = document.createElement("div");
    presetHost.className = "infer-ctx-presethost";
    menu.appendChild(presetHost);
    syncPresetRows(livePresets);

    menu.appendChild(heading("Infer models"));
    modelHost = document.createElement("div");
    modelHost.className = "infer-ctx-modelhost";
    menu.appendChild(modelHost);
    syncModelRows(liveModels);

    menu.appendChild(heading("Context"));
    ctxHost = document.createElement("div");
    ctxHost.className = "infer-ctx-ctxhost";
    menu.appendChild(ctxHost);
    syncContextRows(liveProfiles);

    const status = document.createElement("div");
    status.className = "infer-ctx-status";
    status.innerHTML =
      '<div id="infer-ctx-model">model …</div>' +
      '<div id="infer-ctx-nctx">n_ctx …</div>' +
      '<div class="busy" id="infer-ctx-busy" hidden></div>' +
      '<div class="err" id="infer-ctx-err" hidden></div>';
    menu.appendChild(status);

    trigger.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      if (switching) {
        setOpen(true);
        return;
      }
      setOpen(!open);
    });

    root.appendChild(trigger);
    root.appendChild(menu);

    rootEl = root;
    triggerEl = trigger;
    menuEl = menu;
    nctxEl = status.querySelector("#infer-ctx-nctx");
    modelEl = status.querySelector("#infer-ctx-model");
    busyEl = status.querySelector("#infer-ctx-busy");
    errEl = status.querySelector("#infer-ctx-err");
    return root;
  }

  function isInputAreaButton(btn) {
    return !!(
      btn.closest("form.conversation-chat-form") ||
      btn.closest(".conversation-chat-form") ||
      btn.closest(".chat-screen-form-wrapper")
    );
  }

  function pillWrap(btn) {
    return (
      btn.closest("div.relative.inline-flex") ||
      btn.parentElement ||
      btn
    );
  }

  function scoreComposerPill(btn) {
    if (btn.closest("#infer-ctx-pill-root")) return -1;
    if (btn.classList.contains("infer-ctx-option")) return -1;
    if (btn.classList.contains("infer-ctx-trigger")) return -1;
    if (btn.classList.contains("infer-ctx-heading")) return -1;
    // Composer only — never top bar / under-message badges.
    if (!isInputAreaButton(btn)) return -1;
    const text = (btn.textContent || "").replace(/\s+/g, " ").trim();
    if (CHROME_RE.test(text)) return -1;
    const aria = btn.getAttribute("aria-label") || "";
    if (CHROME_RE.test(aria)) return -1;
    const cs = getComputedStyle(btn);
    if (cs.display === "none" || cs.visibility === "hidden") return -1;
    const r = btn.getBoundingClientRect();
    const area = Math.max(0, r.width) * Math.max(0, r.height);
    if (area <= 0) return -1;
    const wrap = pillWrap(btn);
    const wrapCls = String((wrap && wrap.className) || "");
    const preferredWrap =
      wrapCls.includes("items-end") && wrapCls.includes("inline-flex");
    const nameHit = MODEL_RE.test(text);
    // Name match is preferred, but Bonsai / unknown aliases must still mount
    // on the composer model slot so Qwen Coder stays one click away.
    if (!nameHit && !preferredWrap) return -1;
    const onScreen =
      r.bottom > 0 &&
      r.top < window.innerHeight &&
      r.right > 0 &&
      r.left < window.innerWidth;
    return (
      area +
      (onScreen ? 1e6 : 0) +
      (preferredWrap ? 1e5 : 0) +
      (nameHit ? 1e4 : 0)
    );
  }

  function findNativeHost() {
    let best = null;
    let bestScore = -1;
    const buttons = Array.from(document.querySelectorAll("button"));
    for (const btn of buttons) {
      const score = scoreComposerPill(btn);
      if (score < 0 || score <= bestScore) continue;
      bestScore = score;
      best = pillWrap(btn);
    }
    return best;
  }

  function mountPill() {
    // Svelte replaces the composer after first mount; never treat a detached
    // card as success or Bonsai restarts look like the switcher vanished.
    if (rootEl && !rootEl.isConnected) {
      mountedHost = null;
    }

    const host = findNativeHost();
    if (!host) return false;

    try {
      if (!rootEl) buildRoot();
    } catch (e) {
      console.warn("infer overlay buildRoot", e);
      return false;
    }

    if (
      mountedHost === host &&
      host.getAttribute(HOST_ATTR) === "1" &&
      host.contains(rootEl)
    ) {
      return true;
    }

    // Detach from a previous host if Svelte remounted the composer.
    if (mountedHost && mountedHost !== host) {
      mountedHost.removeAttribute(HOST_ATTR);
    }

    host.setAttribute(HOST_ATTR, "1");
    mountedHost = host;
    if (!host.contains(rootEl)) {
      host.appendChild(rootEl);
    }
    applyStatus({
      profile: currentProfile,
      model: currentModel,
      model_id: currentModelId,
      n_ctx: currentNctx,
      busy: switching,
      switching_to: null,
    });
    return true;
  }

  function onDocClick(ev) {
    if (!open || !rootEl) return;
    if (rootEl.contains(ev.target)) return;
    if (menuEl && menuEl.contains(ev.target)) return;
    setOpen(false);
  }

  function onKeyDown(ev) {
    if (ev.key === "Escape" && open) {
      setOpen(false);
    }
  }

  function startPoll() {
    if (pollTimer) clearInterval(pollTimer);
    // Always poll — including mid-switch — so stage/elapsed stay live.
    pollTimer = setInterval(() => {
      refreshStatus().catch(() => {});
    }, 1500);
  }

  function onResize() {
    if (open) positionMenu();
  }

  document.addEventListener("click", onDocClick, true);
  document.addEventListener("keydown", onKeyDown, true);
  window.addEventListener("resize", onResize);
  window.addEventListener("scroll", onResize, true);

  const observer = new MutationObserver(() => {
    try {
      mountPill();
    } catch (_) {
      /* ignore */
    }
  });
  observer.observe(document.documentElement, {
    childList: true,
    subtree: true,
  });

  function boot() {
    mountPill();
    refreshStatus()
      .catch((e) => setError(String(e.message || e)))
      .finally(startPoll);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
  // Keep remounting through Svelte hydration. Stopping on first success is
  // why the card disappeared after switch-model (composer rebuild).
  let tries = 0;
  const retry = setInterval(() => {
    tries += 1;
    try {
      mountPill();
    } catch (e) {
      console.warn("infer overlay mount", e);
    }
    if (tries > 80) clearInterval(retry);
  }, 250);
})();
