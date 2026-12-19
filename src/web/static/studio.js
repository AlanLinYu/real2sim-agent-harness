/* ==========================================================================
   Real2Sim Agent Harness Studio — 零依赖本地可视化工作台交互引擎
   ========================================================================== */

(() => {
  "use strict";

  // -------------------- 全局应用状态 --------------------
  const state = {
    runs: [],
    scenes: [],
    selectedRunId: null,
    runDetail: null,
    activeTab: "visual",        // visual | code | scorecard | physics
    visualMode: "curtain",      // curtain | diag2x2 | overview | prior
    selectedStepIdx: -1,        // -1 = 最新/终版
    curtainPct: 50,
    composerMode: "mock",       // mock | live
    activeJob: null,
    activeJobLogs: [],
    testJob: null,
    testLogs: [],
    providerState: null,
    editingProviderId: null,     // null = 新建供应商草稿
    editingModels: [],
    editingPresetId: "custom",
    lastDiscoveredModels: [],
    selectedVideoUrl: null,
    expandedTurns: new Set(),
    expandedInstances: new Set(),
    pollTimer: null,
  };

  // -------------------- 主题预设与图标 --------------------
  const THEME_META = {
    light: {
      label: "极简浅白",
      icon: `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4"></circle><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path></svg>`,
    },
    paper: {
      label: "暖纸护眼",
      icon: `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path></svg>`,
    },
    dim: {
      label: "柔和深灰",
      icon: `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="9"></circle><path d="M12 3a9 9 0 0 0 0 18z" fill="currentColor" stroke="none"></path></svg>`,
    },
    dark: {
      label: "静谧墨黑",
      icon: `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>`,
    },
    auto: {
      label: "跟随系统",
      icon: `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="2" y="3" width="20" height="14" rx="2"></rect><line x1="8" y1="21" x2="16" y2="21"></line><line x1="12" y1="17" x2="12" y2="21"></line></svg>`,
    },
  };

  const STATUS_META = {
    approved: { text: "审核通过", cls: "status-ok" },
    frozen: { text: "已冻结交付", cls: "status-running" },
    running: { text: "运行中", cls: "status-running" },
    needs_fix: { text: "待修复穿模", cls: "status-warn" },
    in_progress: { text: "阶段演进", cls: "status-warn" },
    prior_ready: { text: "先验就绪", cls: "status-cache" },
    empty: { text: "空目录", cls: "status-neutral" },
  };

  // -------------------- 工具函数 --------------------
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtNum(v, digits = 1, suffix = "") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${Number(v).toFixed(digits)}${suffix}`;
  }

  function fmtInt(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toLocaleString("zh-CN");
  }

  function showToast(msg) {
    const box = $("#toast-container");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 200ms ease";
      setTimeout(() => el.remove(), 220);
    }, 2600);
  }

  async function apiGet(url) {
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
  }

  async function apiPost(url, body) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const data = await resp.json().catch(() => ({ ok: false, error: `HTTP ${resp.status}` }));
    return { status: resp.status, data };
  }

  // -------------------- 明暗主题系统 --------------------
  function applyTheme(mode, persist = true) {
    const m = THEME_META[mode] ? mode : "dim";
    let resolved = m;
    if (m === "auto") {
      const isLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
      resolved = isLight ? "light" : "dim";
    }
    document.documentElement.setAttribute("data-theme", resolved);
    document.documentElement.setAttribute("data-theme-mode", m);
    if (persist) {
      try {
        localStorage.setItem("r2s_theme_mode", m);
      } catch (_) {}
    }

    const meta = THEME_META[m];
    $("#theme-trigger-icon").innerHTML = meta.icon;
    $("#theme-trigger-label").textContent = meta.label;

    $$("[data-theme-choice]").forEach((btn) => {
      const active = btn.getAttribute("data-theme-choice") === m;
      btn.classList.toggle("selected", active);
      btn.setAttribute("aria-checked", String(active));
    });
    $("#theme-auto-check").textContent = m === "auto" ? "已启用" : "";
  }

  function initThemeControls() {
    const saved = localStorage.getItem("r2s_theme_mode") || "dim";
    applyTheme(saved, false);

    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: light)");
      mq.addEventListener?.("change", () => {
        if ((localStorage.getItem("r2s_theme_mode") || "dim") === "auto") {
          applyTheme("auto", false);
        }
      });
    }

    const popover = $("#theme-popover");
    const trigger = $("#btn-theme-trigger");
    const togglePopover = (ev) => {
      ev.stopPropagation();
      const willOpen = popover.classList.contains("hidden");
      popover.classList.toggle("hidden", !willOpen);
      trigger.setAttribute("aria-expanded", String(willOpen));
    };

    trigger.addEventListener("click", togglePopover);
    $("#btn-sidebar-appearance").addEventListener("click", togglePopover);

    $$("[data-theme-choice]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const choice = btn.getAttribute("data-theme-choice");
        applyTheme(choice, true);
        popover.classList.add("hidden");
        trigger.setAttribute("aria-expanded", "false");
        showToast(`已切换为「${THEME_META[choice].label}」外观`);
      });
    });

    document.addEventListener("click", (ev) => {
      if (!popover.classList.contains("hidden") && !popover.contains(ev.target) && !trigger.contains(ev.target)) {
        popover.classList.add("hidden");
        trigger.setAttribute("aria-expanded", "false");
      }
    });
  }

  // -------------------- 顶部与左侧运行列表渲染 --------------------
  function renderSidebar() {
    $("#sidebar-run-count").textContent = String(state.runs.length);
    $("#sidebar-scene-count").textContent = String(state.scenes.length);

    const listEl = $("#run-list");
    if (!state.runs.length) {
      listEl.innerHTML = `<div class="empty-hint">outputs/ 目录下暂无运行记录，可在下方发起一次 Mock 彩排。</div>`;
      return;
    }

    listEl.innerHTML = state.runs
      .map((r) => {
        const active = r.run_id === state.selectedRunId;
        const subParts = [];
        if (r.turns_used != null) subParts.push(`${r.turns_used} 轮`);
        if (r.depth_mae_cm != null) subParts.push(`MAE ${Number(r.depth_mae_cm).toFixed(1)}cm`);
        else subParts.push((STATUS_META[r.status] || STATUS_META.empty).text);
        if (r.cache_hit_rate_pct != null && r.cache_hit_rate_pct > 0) {
          subParts.push(`缓存 ${r.cache_hit_rate_pct}%`);
        }
        return `
          <button class="run-item ${active ? "active" : ""}" data-run-id="${esc(r.run_id)}" role="option" aria-selected="${active}">
            <span class="run-dot ${esc(r.status)}"></span>
            <span class="run-item-main">
              <span class="run-item-name">${esc(r.display_name)}</span>
              <span class="run-item-sub">${esc(subParts.join(" · "))}</span>
            </span>
            <span class="run-item-time">${esc(r.updated_rel || "")}</span>
          </button>
        `;
      })
      .join("");

    $$(".run-item").forEach((btn) => {
      btn.addEventListener("click", () => selectRun(btn.getAttribute("data-run-id")));
    });
  }

  function renderSceneSelect() {
    const sel = $("#select-scene");
    const cur = sel.value;
    if (!state.scenes.length) {
      sel.innerHTML = `<option value="arkit_40753679_desk">arkit_40753679_desk</option>`;
      return;
    }
    sel.innerHTML = state.scenes
      .map((s) => `<option value="${esc(s.scene_id)}">${esc(s.scene_id)}</option>`)
      .join("");
    if (cur && state.scenes.some((s) => s.scene_id === cur)) {
      sel.value = cur;
    }
  }

  // -------------------- 中间主舞台渲染 (Agent Trajectory) --------------------
  function renderTopAndSummary(detail) {
    const sum = detail.summary;
    const st = STATUS_META[sum.status] || STATUS_META.empty;
    $("#topbar-run-title").textContent = sum.run_id;
    const badge = $("#topbar-run-badge");
    badge.className = `status-pill ${st.cls}`;
    badge.innerHTML = sum.status === "running"
      ? `<span class="pulse-dot"></span><span>${st.text}</span>`
      : st.text;

    const sc = detail.scorecard;
    const primary = $("#summary-pill-primary");
    const metrics = $("#summary-pill-metrics");

    if (sc) {
      const rgbd = sc.rgbd_alignment_metrics || {};
      const geom = sc.geometry_audit || {};
      const turns = sc.turns_used ?? "—";
      primary.textContent = `${turns} 轮完成 · ${sc.model || "gpt-6.3-astra"}`;

      const bits = [];
      if (rgbd.primary_planes_max_abs_bias_cm != null) {
        const ok = rgbd.primary_planes_depth_ok;
        bits.push(`<span class="${ok ? "metric-delta-ok" : "metric-delta-warn"}">主平面偏差 ${fmtNum(rgbd.primary_planes_max_abs_bias_cm, 1, "cm")}</span>`);
      }
      if (rgbd.depth_mae_cm != null) {
        bits.push(`<span>MAE ${fmtNum(rgbd.depth_mae_cm, 1, "cm")}</span>`);
      }
      if (rgbd.rgb_ssim != null) {
        bits.push(`<span>SSIM ${fmtNum(rgbd.rgb_ssim, 3)}</span>`);
      }
      if (geom.collision_count != null) {
        const c = Number(geom.collision_count);
        bits.push(`<span class="${c === 0 ? "metric-delta-ok" : "metric-delta-err"}">${c === 0 ? "0 穿模" : `${c} 处穿模`}</span>`);
      }
      if (sc.cache_hit_rate_pct != null && sc.total_input_tokens > 0) {
        bits.push(`<span class="metric-delta-cache">缓存命中 ${fmtNum(sc.cache_hit_rate_pct, 1, "%")}</span>`);
      }
      metrics.innerHTML = bits.join('<span style="opacity:.35">·</span>');
    } else if (detail.render_steps && detail.render_steps.length) {
      primary.textContent = `阶段演进 · ${detail.render_steps.length} 步渲染 · ${detail.checkpoints.length} 检查点`;
      metrics.innerHTML = `<span>尚未冻结交付</span>`;
    } else if (detail.prior) {
      const nInst = (detail.prior.semantic_instances_3d || detail.prior.semantic_3d_instances || []).length;
      primary.textContent = `语义 3D 先验已就绪（${nInst} 个目标实例）`;
      metrics.innerHTML = `<span class="metric-delta-ok">重投影误差 0.000px</span><span>可直接在底部启动建图</span>`;
    } else {
      primary.textContent = sum.run_id;
      metrics.innerHTML = "";
    }
  }

  function renderAgentStream(detail) {
    const stream = $("#agent-stream");
    const blocks = [];

    // 1. 活跃后台任务实时日志流
    const job = state.activeJob;
    if (job && (job.status === "running" || job.run_id === detail.summary.run_id)) {
      const isRun = job.status === "running";
      const elapsed = Math.max(0, Math.round(((job.finished_at || Date.now() / 1000) - job.started_at)));
      blocks.push(`
        <div class="live-console-card">
          <div class="live-console-head">
            <span>${isRun ? '<span class="pulse-dot" style="margin-right:6px"></span>' : ""}实时执行控制台 · ${esc(job.run_id)} (${esc(job.mode.toUpperCase())})</span>
            <span>${esc(job.status)} · ${elapsed}s</span>
          </div>
          <pre id="live-console-pre" class="live-console-body">${esc(state.activeJobLogs.join("\n") || "正在等待子进程输出...")}</pre>
        </div>
      `);
    }

    // 2. 右对齐任务输入气泡（实拍 RGB-D 传感器输入）
    const prior = detail.prior;
    const realThumb = detail.prior_images?.real_rgb_url;
    const frameId = prior?.frame_id || detail.scorecard?.frame_id || "40753679_6792.114";
    const dataset = prior?.dataset || detail.scorecard?.dataset || "Apple ARKitScenes RGB-D";
    const nInst = (prior?.semantic_instances_3d || prior?.semantic_3d_instances || []).length;
    blocks.push(`
      <div class="task-bubble-row">
        <div class="task-bubble">
          ${realThumb ? `<img class="task-thumb" src="${esc(realThumb)}" alt="实拍 RGB" data-lightbox="${esc(realThumb)}" data-caption="实拍 RGB-D 传感器画面 (${esc(frameId)})" />` : ""}
          <div>
            <div class="task-bubble-title">Real2Sim 路线 A 建图任务 · ${esc(frameId)}</div>
            <div class="task-bubble-meta">${esc(dataset)}${nInst ? ` · SAM+LiDAR ${nInst} 实例` : ""} · 零真值 3D 框 · 零人工坐标</div>
          </div>
        </div>
      </div>
    `);

    // 3. Turn-by-Turn 折叠轨迹（呼应 Antigravity "Worked for Xs >"）
    const turns = detail.trace?.turns || [];
    if (turns.length) {
      turns.forEach((t, idx) => {
        const key = `${detail.summary.run_id}#${t.turn ?? idx}`;
        const isOpen = state.expandedTurns.has(key) || idx === turns.length - 1;
        const calls = t.tool_calls || [];
        const dur = t.duration_s != null ? `${Number(t.duration_s).toFixed(1)}s` : "—";
        const effort = t.effort ? `${t.effort}` : "";
        const cachePill = t.input_tokens > 0
          ? `<span class="status-pill status-cache">${fmtNum((t.cached_tokens || 0) / t.input_tokens * 100, 0, "%")} 缓存</span>`
          : "";
        const callCountPill = `<span class="status-pill status-neutral">${calls.length} 工具</span>`;

        const toolsHtml = calls.map((c) => {
          const stLow = String(c.status || "ok").toLowerCase();
          let stCls = "ok";
          if (stLow.includes("reject") || stLow.includes("block") || stLow.includes("fail") || stLow.includes("err")) stCls = "err";
          else if (stLow.includes("warn") || stLow.includes("audit")) stCls = "warn";
          else if (stLow === "pending") stCls = "info";
          const stepLbl = c.step_label || c.label || "";
          return `
            <div class="tool-row">
              <span class="tool-name mono-text">${esc(c.name)}</span>
              ${stepLbl ? `<span class="tool-step">${esc(stepLbl)}</span>` : ""}
              <span class="tool-status ${stCls}">${esc(c.status || "ok")}</span>
            </div>
          `;
        }).join("");

        const noteHtml = t.assistant_text_preview
          ? `<div class="turn-assistant-note">${esc(t.assistant_text_preview)}</div>`
          : "";

        blocks.push(`
          <div class="turn-block ${isOpen ? "open" : ""}" data-turn-key="${esc(key)}">
            <button class="turn-header" type="button">
              <svg class="turn-chevron" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"></polyline></svg>
              <span class="turn-label">Turn ${String(t.turn ?? idx + 1).padStart(2, "0")} · ${esc(dur)}</span>
              <span class="turn-meta">${esc(effort)}</span>
              <span class="turn-pills">${cachePill}${callCountPill}</span>
            </button>
            <div class="turn-body ${isOpen ? "" : "hidden"}">
              ${toolsHtml || `<div class="turn-meta">无工具调用</div>`}
              ${noteHtml}
            </div>
          </div>
        `);
      });
    } else if (detail.render_steps && detail.render_steps.length) {
      // 无完整 trace 但有阶段渲染（如 rgbd_mcp_v2 对照档案）
      blocks.push(`
        <div class="section-card">
          <div class="section-card-head">
            <div>
              <h3 class="card-title">阶段渲染演进档案（共 ${detail.render_steps.length} 步）</h3>
              <p class="card-subtitle">点击任意渲染卡片即可在右侧卷帘视图中与真实 RGB-D 照片逐像素对比</p>
            </div>
            <span class="status-pill status-warn">过程档案</span>
          </div>
          <div class="evolution-grid">
            ${detail.render_steps.map((s, idx) => `
              <div class="evo-card" data-jump-step="${idx}">
                <img src="${esc(s.sim_rgb_url || s.diagnostic_2x2_url)}" alt="${esc(s.tag)}" loading="lazy" />
                <div class="evo-card-foot mono-text">#${idx + 1} ${esc(s.tag)}</div>
              </div>
            `).join("")}
          </div>
        </div>
      `);
    } else if (prior) {
      blocks.push(`
        <div class="section-card">
          <div class="section-card-head">
            <div>
              <h3 class="card-title">阶段 0 感知先验已完成，随时可以发起建图</h3>
              <p class="card-subtitle">已完成 RANSAC 地板/正交墙面对齐与 SAM+LiDAR 实例 3D 融合（${(prior.semantic_instances_3d || prior.semantic_3d_instances || []).length} 个实例）。</p>
            </div>
            <span class="status-pill status-cache">先验就绪</span>
          </div>
          <div style="font-size:12px;color:var(--text-secondary);">
            可在底部悬浮栏选择 <strong>Mock 彩排 $0</strong>（几秒钟零费用体验完整 Harness 门禁闭环）或切换 <strong>Live GPT-6.3</strong> 执行真实路线 A 建图。
          </div>
        </div>
      `);
    }

    // 4. 独立无状态 VLM Auditor 审查意见卡
    const verdicts = detail.scorecard?.independent_auditor_verdicts || detail.trace?.auditor_verdicts || [];
    if (verdicts.length) {
      verdicts.forEach((v, i) => {
        const ok = Boolean(v.approved);
        blocks.push(`
          <div class="auditor-card ${ok ? "approved" : "rejected"}">
            <div class="auditor-head">
              <span class="card-title">独立无状态 VLM 视觉审查 #${i + 1}</span>
              <span class="status-pill ${ok ? "status-ok" : "status-warn"}">
                ${ok ? "APPROVED 放行" : "REJECTED 返工"} · ${fmtNum(v.visual_score_10, 1, " / 10")}
              </span>
            </div>
            ${v.critical_issues?.length ? `
              <div>
                <div class="turn-meta" style="margin-bottom:4px">发现关键问题：</div>
                <ul class="auditor-list">${v.critical_issues.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
              </div>` : ""}
            ${v.required_fixes?.length ? `
              <div>
                <div class="turn-meta" style="margin-bottom:4px">要求修改项：</div>
                <ul class="auditor-list">${v.required_fixes.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
              </div>` : ""}
          </div>
        `);
      });
    }

    stream.innerHTML = blocks.join("");

    // 绑定折叠切换
    $$(".turn-block .turn-header").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        const blk = hdr.closest(".turn-block");
        const key = blk.getAttribute("data-turn-key");
        const body = blk.querySelector(".turn-body");
        const nowOpen = !blk.classList.contains("open");
        blk.classList.toggle("open", nowOpen);
        body.classList.toggle("hidden", !nowOpen);
        if (nowOpen) state.expandedTurns.add(key);
        else state.expandedTurns.delete(key);
      });
    });

    // 绑定阶段渲染卡片跳转
    $$("[data-jump-step]").forEach((card) => {
      card.addEventListener("click", () => {
        state.selectedStepIdx = Number(card.getAttribute("data-jump-step"));
        switchTab("visual");
        renderVisualPanel(detail);
      });
    });

    // 绑定灯箱点击
    $$("#agent-stream [data-lightbox]").forEach((el) => {
      el.addEventListener("click", () => openLightbox(el.getAttribute("data-lightbox"), el.getAttribute("data-caption") || ""));
    });

    const pre = $("#live-console-pre");
    if (pre) pre.scrollTop = pre.scrollHeight;
  }

  // -------------------- 右侧 Tab 1: 视觉与深度对比 (含卷帘滑块) --------------------
  function getVisualSteps(detail) {
    const steps = (detail.render_steps || []).map((s) => ({ ...s }));
    const lat = detail.latest_visuals || {};
    // 若有终版 64spp 产物且与最后一步不同，追加为终版条目
    if (lat.sim_rgb_url && (!steps.length || steps[steps.length - 1].sim_rgb_url !== lat.sim_rgb_url)) {
      steps.push({
        tag: "终版交付",
        sim_rgb_url: lat.sim_rgb_url,
        diagnostic_2x2_url: lat.diagnostic_2x2_url,
        overview_url: lat.overview_url,
      });
    }
    return steps;
  }

  function renderVisualPanel(detail) {
    const stage = $("#visual-stage");
    const steps = getVisualSteps(detail);
    let idx = state.selectedStepIdx;
    if (idx < 0 || idx >= steps.length) idx = steps.length - 1;
    const curStep = idx >= 0 ? steps[idx] : null;

    const realUrl = detail.prior_images?.real_rgb_url;
    const simUrl = curStep?.sim_rgb_url || detail.latest_visuals?.sim_rgb_url;
    const diagUrl = curStep?.diagnostic_2x2_url || detail.latest_visuals?.diagnostic_2x2_url;
    const ovUrl = curStep?.overview_url || detail.latest_visuals?.overview_url;

    // 卷帘快捷按钮仅在卷帘模式显示
    $("#curtain-quick-btns").classList.toggle("hidden", state.visualMode !== "curtain");

    if (state.visualMode === "curtain") {
      if (realUrl && simUrl) {
        stage.innerHTML = `
          <div id="curtain-box" class="curtain-container" style="--wipe: ${state.curtainPct}%" tabindex="0" aria-label="实拍与仿真卷帘对比，左右拖动">
            <img class="curtain-img" src="${esc(simUrl)}" alt="Cycles 仿真渲染" />
            <img class="curtain-img curtain-top" src="${esc(realUrl)}" alt="实拍 RGB-D 照片" />
            <div class="curtain-divider"></div>
            <div class="curtain-handle" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="8 7 3 12 8 17"></polyline>
                <polyline points="16 7 21 12 16 17"></polyline>
              </svg>
            </div>
            <span class="curtain-tag curtain-tag-left">实拍 RGB-D · Apple LiDAR</span>
            <span class="curtain-tag curtain-tag-right">Cycles 仿真 · ${esc(curStep?.tag || "最新")}</span>
          </div>
        `;
        bindCurtainSlider($("#curtain-box"));
      } else if (realUrl) {
        stage.innerHTML = `
          <div class="single-media-frame">
            <img src="${esc(realUrl)}" alt="实拍 RGB-D 照片" data-lightbox="${esc(realUrl)}" data-caption="实拍 RGB-D 原图（尚无仿真渲染结果）" />
            <div class="turn-meta">当前目录尚无仿真渲染图，正在展示实拍 RGB-D 输入原图。</div>
          </div>
        `;
      } else {
        stage.innerHTML = `<div class="empty-state">暂无可视化对比图像。</div>`;
      }
    } else if (state.visualMode === "diag2x2") {
      if (diagUrl) {
        stage.innerHTML = `
          <div class="single-media-frame">
            <img src="${esc(diagUrl)}" alt="2x2 深度残差诊断图" data-lightbox="${esc(diagUrl)}" data-caption="2x2 视觉与 3D 深度残差诊断（青色=缺失，品红=多出幻影）" />
            <div class="turn-meta">青色 = 仿真缺失物体（MISSING） · 品红色 = 仿真多出/突出（PHANTOM）</div>
          </div>
        `;
      } else {
        stage.innerHTML = `<div class="empty-state">当前运行尚无 2×2 深度残差诊断图。</div>`;
      }
    } else if (state.visualMode === "overview") {
      if (ovUrl) {
        stage.innerHTML = `
          <div class="single-media-frame">
            <img src="${esc(ovUrl)}" alt="去吊顶 3D 俯视图" data-lightbox="${esc(ovUrl)}" data-caption="去吊顶 3D 全局空间布局俯视 (${esc(curStep?.tag || "最新")})" />
            <div class="turn-meta">自动隐藏天花板后的全局 3D 俯视检查（核验空间布局、桌椅朝向与防遮挡）</div>
          </div>
        `;
      } else {
        stage.innerHTML = `<div class="empty-state">当前运行尚无去吊顶 3D 俯视图。</div>`;
      }
    } else if (state.visualMode === "prior") {
      const semUrl = detail.prior_images?.semantic_overlay_url;
      const lidUrl = detail.prior_images?.lidar_topdown_url;
      const depUrl = detail.prior_images?.real_depth_vis_url;
      const cards = [];
      if (semUrl) cards.push({ url: semUrl, cap: "SAM 语义实例 + 3D LiDAR 融合叠图" });
      if (lidUrl) cards.push({ url: lidUrl, cap: "RANSAC 地板/正交墙面 LiDAR 俯视平面图" });
      if (!cards.length && depUrl) cards.push({ url: depUrl, cap: "真实 Apple LiDAR 深度可视化" });

      if (cards.length) {
        stage.innerHTML = `
          <div class="dual-prior-grid">
            ${cards.map((c) => `
              <div class="prior-img-card">
                <img src="${esc(c.url)}" alt="${esc(c.cap)}" data-lightbox="${esc(c.url)}" data-caption="${esc(c.cap)}" />
                <div class="prior-img-cap">${esc(c.cap)}</div>
              </div>
            `).join("")}
          </div>
        `;
      } else {
        stage.innerHTML = `<div class="empty-state">当前目录暂无 SAM 语义叠图或 LiDAR 俯视图。</div>`;
      }
    }

    // 绑定大图灯箱
    $$("#visual-stage [data-lightbox]").forEach((img) => {
      img.addEventListener("click", () => openLightbox(img.getAttribute("data-lightbox"), img.getAttribute("data-caption") || ""));
    });

    // 底部阶段渲染缩略图时间轴
    const stripWrap = $("#render-filmstrip-wrap");
    const stripRow = $("#render-filmstrip");
    if (steps.length > 0) {
      stripWrap.classList.remove("hidden");
      $("#filmstrip-active-tag").textContent = curStep?.tag || "—";
      stripRow.innerHTML = steps
        .map((s, i) => `
          <button class="film-item ${i === idx ? "active" : ""}" data-step-idx="${i}" title="${esc(s.tag)}">
            <img src="${esc(s.sim_rgb_url || s.diagnostic_2x2_url)}" alt="${esc(s.tag)}" loading="lazy" />
            <div class="film-item-cap mono-text">${esc(s.tag)}</div>
          </button>
        `)
        .join("");
      $$(".film-item").forEach((b) => {
        b.addEventListener("click", () => {
          state.selectedStepIdx = Number(b.getAttribute("data-step-idx"));
          renderVisualPanel(detail);
        });
      });
    } else {
      stripWrap.classList.add("hidden");
    }
  }

  function bindCurtainSlider(el) {
    if (!el) return;
    let dragging = false;
    const updateFromClientX = (clientX) => {
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
      state.curtainPct = Math.round(pct * 10) / 10;
      el.style.setProperty("--wipe", `${state.curtainPct}%`);
    };

    el.addEventListener("pointerdown", (ev) => {
      dragging = true;
      el.setPointerCapture?.(ev.pointerId);
      updateFromClientX(ev.clientX);
    });
    el.addEventListener("pointermove", (ev) => {
      if (!dragging) return;
      updateFromClientX(ev.clientX);
    });
    const endDrag = () => { dragging = false; };
    el.addEventListener("pointerup", endDrag);
    el.addEventListener("pointercancel", endDrag);
    el.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowLeft") {
        state.curtainPct = Math.max(0, state.curtainPct - 5);
        el.style.setProperty("--wipe", `${state.curtainPct}%`);
      } else if (ev.key === "ArrowRight") {
        state.curtainPct = Math.min(100, state.curtainPct + 5);
        el.style.setProperty("--wipe", `${state.curtainPct}%`);
      }
    });
  }

  // -------------------- 右侧 Tab 2: 冻结代码查看器 (安全 Python 高亮) --------------------
  const PY_TOKEN_RE = /(#.*$)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(def|class|import|from|as|if|elif|else|for|in|while|return|try|except|with|None|True|False|and|or|not|pass|break|continue|lambda)\b|\b(bpy|bmesh|mathutils|math)\b|\b(\d+(?:\.\d+)?)\b/gm;

  function highlightPythonLine(line) {
    let out = "";
    let last = 0;
    PY_TOKEN_RE.lastIndex = 0;
    let m;
    while ((m = PY_TOKEN_RE.exec(line)) !== null) {
      if (m.index > last) out += esc(line.slice(last, m.index));
      const full = esc(m[0]);
      if (m[1]) out += `<span class="syn-cmt">${full}</span>`;
      else if (m[2]) out += `<span class="syn-str">${full}</span>`;
      else if (m[3]) out += `<span class="syn-kw">${full}</span>`;
      else if (m[4]) out += `<span class="syn-bpy">${full}</span>`;
      else if (m[5]) out += `<span class="syn-num">${full}</span>`;
      else out += full;
      last = PY_TOKEN_RE.lastIndex;
    }
    if (last < line.length) out += esc(line.slice(last));
    return out || " ";
  }

  function renderCodePanel(detail) {
    const code = detail.frozen_code || "";
    const pathEl = $("#code-file-path");
    const countEl = $("#code-line-count");
    const viewer = $("#code-viewer");
    const ckptBar = $("#checkpoint-bar");

    if (detail.checkpoints && detail.checkpoints.length) {
      ckptBar.classList.remove("hidden");
      ckptBar.innerHTML = `<span>已保存检查点：</span>` + detail.checkpoints
        .map((c) => `<span class="ckpt-chip mono-text">${esc(c.name)} (${c.size_kb} KB)</span>`)
        .join("");
    } else {
      ckptBar.classList.add("hidden");
    }

    if (!code) {
      pathEl.textContent = "尚未生成冻结脚本";
      countEl.textContent = "0 行";
      viewer.innerHTML = `<div class="empty-state">该运行尚未冻结交付 <code>frozen_scene_steps.py</code>。</div>`;
      return;
    }

    const lines = code.replace(/\r\n/g, "\n").split("\n");
    pathEl.textContent = detail.frozen_code_path || "frozen_scene_steps.py";
    countEl.textContent = `${lines.length} 行`;

    const maxRender = Math.min(lines.length, 1500);
    let html = "";
    for (let i = 0; i < maxRender; i++) {
      html += `<div class="code-line"><span class="code-ln mono-text">${i + 1}</span><span class="code-src mono-text">${highlightPythonLine(lines[i])}</span></div>`;
    }
    if (lines.length > maxRender) {
      html += `<div class="empty-hint">已展示前 ${maxRender} 行（共 ${lines.length} 行），可点击右上角「复制代码」获取全文。</div>`;
    }
    viewer.innerHTML = html;
  }

  // -------------------- 右侧 Tab 3: 记分卡与 Prompt Cache SVG 遥测 --------------------
  function buildTelemetrySvg(turns) {
    if (!turns || !turns.length) {
      return `<div class="empty-hint">暂无逐轮 Token 轨迹数据。</div>`;
    }
    const hasCache = turns.some((t) => (t.input_tokens || 0) > 0);
    const W = 620;
    const H = 186;
    const padL = 44;
    const padR = 14;
    const padT = 16;
    const padB = 28;
    const chartW = W - padL - padR;
    const chartH = H - padT - padB;

    const maxVal = Math.max(
      100,
      ...turns.map((t) =>
        hasCache
          ? Math.max(t.input_tokens || 0, (t.reasoning_tokens || 0) + (t.output_tokens || 0))
          : Math.max((t.reasoning_tokens || 0) + (t.output_tokens || 0), 100)
      )
    );

    const stepW = chartW / turns.length;
    const barW = Math.max(6, Math.min(22, stepW * 0.62));

    let gridSvg = "";
    for (let g = 0; g <= 3; g++) {
      const ratio = g / 3;
      const y = padT + chartH * (1 - ratio);
      const val = Math.round(maxVal * ratio);
      const label = val >= 1000 ? `${(val / 1000).toFixed(1)}k` : String(val);
      gridSvg += `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="currentColor" stroke-opacity="0.10" stroke-dasharray="3,3" />
        <text x="${padL - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="currentColor" fill-opacity="0.52">${label}</text>
      `;
    }

    let barsSvg = "";
    turns.forEach((t, i) => {
      const cx = padL + i * stepW + stepW / 2;
      const x = cx - barW / 2;
      const tNum = t.turn ?? i + 1;

      if (hasCache) {
        const inp = t.input_tokens || 0;
        const cached = Math.min(inp, t.cached_tokens || 0);
        const hInp = (inp / maxVal) * chartH;
        const hCache = (cached / maxVal) * chartH;
        const hitPct = inp > 0 ? ((cached / inp) * 100).toFixed(1) : "0.0";
        const tip = `Turn ${tNum} | 输入 ${fmtInt(inp)} · 缓存命中 ${fmtInt(cached)} (${hitPct}%) · 输出 ${fmtInt(t.output_tokens || 0)}`;
        barsSvg += `
          <g>
            <title>${esc(tip)}</title>
            <rect x="${x.toFixed(1)}" y="${(padT + chartH - hInp).toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1, hInp).toFixed(1)}" rx="3" fill="var(--accent)" fill-opacity="0.28" />
            <rect x="${x.toFixed(1)}" y="${(padT + chartH - hCache).toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(0, hCache).toFixed(1)}" rx="3" fill="var(--cache)" />
          </g>
        `;
      } else {
        const out = t.output_tokens || 0;
        const reas = t.reasoning_tokens || 0;
        const hTotal = ((out + reas) / maxVal) * chartH;
        const hReas = (reas / maxVal) * chartH;
        const tip = `Turn ${tNum} | 推理 ${fmtInt(reas)} · 输出 ${fmtInt(out)} · 耗时 ${fmtNum(t.duration_s, 1, "s")}`;
        barsSvg += `
          <g>
            <title>${esc(tip)}</title>
            <rect x="${x.toFixed(1)}" y="${(padT + chartH - hTotal).toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, hTotal).toFixed(1)}" rx="3" fill="var(--accent)" fill-opacity="0.45" />
            <rect x="${x.toFixed(1)}" y="${(padT + chartH - hReas).toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(0, hReas).toFixed(1)}" rx="3" fill="var(--warn)" fill-opacity="0.88" />
          </g>
        `;
      }

      if (turns.length <= 16 || i % 2 === 0 || i === turns.length - 1) {
        barsSvg += `<text x="${cx.toFixed(1)}" y="${H - 8}" text-anchor="middle" font-size="10" fill="currentColor" fill-opacity="0.55">T${tNum}</text>`;
      }
    });

    const legend = hasCache
      ? `<div class="chart-legend">
           <span class="legend-item"><span class="legend-dot" style="background:var(--cache)"></span>Prompt Cache 命中</span>
           <span class="legend-item"><span class="legend-dot" style="background:var(--accent);opacity:.38"></span>总输入 Token</span>
         </div>`
      : `<div class="chart-legend">
           <span class="legend-item"><span class="legend-dot" style="background:var(--warn)"></span>推理 Reasoning Token</span>
           <span class="legend-item"><span class="legend-dot" style="background:var(--accent);opacity:.55"></span>输出 Output Token</span>
           <span style="margin-left:auto;color:var(--text-muted)">历史 V1 运行（V2 运行将自动采集逐轮缓存命中率）</span>
         </div>`;

    return `
      ${legend}
      <div class="svg-chart-wrap">
        <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="逐轮 Token 与缓存遥测图">
          ${gridSvg}
          ${barsSvg}
        </svg>
      </div>
    `;
  }

  function renderScorecardPanel(detail) {
    const box = $("#scorecard-content");
    const sc = detail.scorecard;
    if (!sc) {
      box.innerHTML = `<div class="empty-state">该运行尚未产出冻结记分卡（<code>scorecard.json</code>）。<br/>可在底部发起一次 <strong>Mock 彩排 $0</strong> 或 <strong>Live GPT-6.3</strong> 建图以实时查看完整 Real2SimLab 记分卡与缓存命中率。</div>`;
      return;
    }

    const rgbd = sc.rgbd_alignment_metrics || {};
    const geom = sc.geometry_audit || {};
    const turns = detail.trace?.turns || [];

    const cacheVal = sc.total_input_tokens > 0
      ? `${fmtNum(sc.cache_hit_rate_pct, 1, "%")}`
      : "V1 档案";
    const cacheSub = sc.total_input_tokens > 0
      ? `命中 ${fmtInt(sc.total_cached_tokens)} / ${fmtInt(sc.total_input_tokens)}`
      : `推理 ${fmtInt(sc.total_reasoning_tokens)} · 输出 ${fmtInt(sc.total_output_tokens)}`;

    const primaryBias = rgbd.primary_planes_max_abs_bias_cm;
    const depthKpi = primaryBias != null ? `${fmtNum(primaryBias, 1, " cm")}` : `${fmtNum(rgbd.depth_mae_cm, 1, " cm")}`;
    const depthLabel = primaryBias != null ? "主平面最大偏差 (门禁 ≤6cm)" : "全局 LiDAR 深度 MAE";

    const geomOk = Boolean(geom.passed);
    const manipList = geom.manip_objects || [];

    // Per-group 深度表
    const perGroup = rgbd.per_group_depth_diag || {};
    const photoDiag = rgbd.per_group_photometric_diag || {};
    const groupRows = Object.entries(perGroup)
      .sort((a, b) => (b[1].pixel_pct || 0) - (a[1].pixel_pct || 0))
      .map(([g, d]) => {
        const p = photoDiag[g];
        const bias = d.signed_bias_cm;
        const biasCls = Math.abs(bias || 0) <= 6 ? "metric-delta-ok" : (Math.abs(bias || 0) <= 15 ? "metric-delta-warn" : "metric-delta-err");
        return `
          <tr>
            <td class="mono-text">${esc(g)}</td>
            <td>${fmtNum(d.pixel_pct, 1, "%")}</td>
            <td>${fmtNum(d.mae_cm, 1, " cm")}</td>
            <td class="${biasCls}">${bias > 0 ? "+" : ""}${fmtNum(bias, 1, " cm")}</td>
            <td>${fmtNum(d.sim_median_m, 2, "m")} / ${fmtNum(d.real_median_m, 2, "m")}</td>
            <td>${p ? `ΔL ${p.delta_L > 0 ? "+" : ""}${fmtNum(p.delta_L, 1)}` : "—"}</td>
          </tr>
        `;
      }).join("");

    // 碰撞清单
    const cols = geom.collisions || [];
    const colHtml = cols.length
      ? cols.map((c) => `
          <div class="tool-row">
            <span class="tool-name mono-text">${esc(c.group_a)} ↔ ${esc(c.group_b)}</span>
            <span class="tool-step">重叠三角对 ${c.tri_overlap_pairs} · 穿透 ${fmtNum(c.min_penetration_cm, 1, "cm")}</span>
            <span class="tool-status err">穿模</span>
          </div>
        `).join("")
      : `<div class="turn-meta" style="color:var(--ok)">零网格级 BVHTree 三角穿模、零着地违规、相机内参外参完全锁定。</div>`;

    box.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">${esc(depthLabel)}</div>
          <div class="kpi-val">${esc(depthKpi)}</div>
          <div class="kpi-sub">覆盖率 ${fmtNum(rgbd.depth_coverage_pct, 1, "%")} · &lt;10cm ${fmtNum(rgbd.depth_within_10cm_pct, 1, "%")}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Cycles RGB SSIM</div>
          <div class="kpi-val">${fmtNum(rgbd.rgb_ssim, 3)}</div>
          <div class="kpi-sub">总耗时 ${fmtNum(sc.duration_s, 1, "s")} · ${sc.turns_used ?? "—"} 轮</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">几何与物理硬审计</div>
          <div class="kpi-val" style="color:${geomOk ? "var(--ok)" : "var(--warn)"}">${geomOk ? "PASS" : `${geom.collision_count || 0} 异常`}</div>
          <div class="kpi-sub">${geom.mesh_count ?? 0} 网格 · ${geom.group_count ?? 0} 分组 · ${manipList.length} 可抓取</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Prompt Cache 命中率</div>
          <div class="kpi-val" style="color:var(--cache)">${esc(cacheVal)}</div>
          <div class="kpi-sub">${esc(cacheSub)}</div>
        </div>
      </div>

      <div class="section-card">
        <div class="section-card-head">
          <div>
            <h3 class="card-title">逐轮 Token 与 Prompt Caching 遥测</h3>
            <p class="card-subtitle">鼠标悬停单柱查看每轮输入、前缀缓存命中、推理与输出 Token 详情</p>
          </div>
          ${sc.prompt_cache_key ? `<span class="meta-chip mono-text">key: ${esc(sc.prompt_cache_key.slice(0, 14))}</span>` : ""}
        </div>
        ${buildTelemetrySvg(turns)}
      </div>

      <div class="section-card">
        <div class="section-card-head">
          <div>
            <h3 class="card-title">四道硬退出门禁与 BVHTree 碰撞审查</h3>
            <p class="card-subtitle">严格拦截穿模、悬空、未着地家具、缺失桌面抓取件与越权 API</p>
          </div>
          <span class="status-pill ${geomOk ? "status-ok" : "status-warn"}">${geomOk ? "几何清零" : "存在告警"}</span>
        </div>
        <div class="gate-grid">
          <div class="gate-item">
            <span>Gate A · 几何/着地/锁相机</span>
            <span class="status-pill ${geomOk ? "status-ok" : "status-err"}">${geomOk ? "PASS" : "FAIL"}</span>
          </div>
          <div class="gate-item">
            <span>Gate B · 主平面深度与覆盖</span>
            <span class="status-pill ${rgbd.primary_planes_depth_ok === false ? "status-warn" : "status-ok"}">${rgbd.primary_planes_depth_ok === false ? "需微调" : "PASS"}</span>
          </div>
          <div class="gate-item">
            <span>Gate C · 桌面可抓取资产 (≥2)</span>
            <span class="status-pill ${manipList.length >= 2 ? "status-ok" : "status-warn"}">${manipList.length} 个</span>
          </div>
          <div class="gate-item">
            <span>Gate D · 独立无状态 Auditor</span>
            <span class="status-pill ${sc.agent_self_terminated_approved ? "status-ok" : "status-neutral"}">${sc.agent_self_terminated_approved ? "APPROVED" : "未终审"}</span>
          </div>
        </div>
        ${colHtml}
      </div>

      ${groupRows ? `
      <div class="section-card">
        <div class="section-card-head">
          <div>
            <h3 class="card-title">分物体深度对齐与色度诊断表</h3>
            <p class="card-subtitle">对比仿真针孔 Z-Depth 与实拍 Apple LiDAR 真实毫米级深度</p>
          </div>
        </div>
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>物体分组</th>
                <th>画面占比</th>
                <th>深度 MAE</th>
                <th>符号偏差</th>
                <th>仿真 / 实拍中位深度</th>
                <th>亮度 ΔL</th>
              </tr>
            </thead>
            <tbody>${groupRows}</tbody>
          </table>
        </div>
      </div>` : ""}
    `;
  }

  // -------------------- 右侧 Tab 4: 物理视频与测试金字塔 --------------------
  function renderPhysicsAndTests(detail) {
    // 1. 视频列表
    const sel = $("#select-video");
    const videos = detail?.videos || [];
    if (videos.length) {
      const prev = state.selectedVideoUrl;
      sel.innerHTML = videos
        .map((v) => `<option value="${esc(v.url)}">${esc(v.name)} (${v.size_mb} MB)</option>`)
        .join("");
      const chosen = prev && videos.some((v) => v.url === prev) ? prev : videos[0].url;
      sel.value = chosen;
      if (state.selectedVideoUrl !== chosen || !$("#video-player-wrap video")) {
        state.selectedVideoUrl = chosen;
        $("#video-player-wrap").innerHTML = `<video controls preload="metadata" src="${esc(chosen)}"></video>`;
      }
    } else {
      sel.innerHTML = `<option value="">无视频</option>`;
      $("#video-player-wrap").innerHTML = `<div class="empty-hint">outputs/ 目录下暂无 MP4 演示视频。</div>`;
    }

    // 2. 测试状态
    renderTestStatus();
  }

  function renderTestStatus() {
    const job = state.testJob;
    const pill = $("#test-status-pill");
    const sideBadge = $("#sidebar-test-badge");
    const grid = $("#test-cases-grid");
    const logBox = $("#test-log-box");

    if (!job) {
      pill.className = "status-pill status-neutral";
      pill.textContent = "就绪";
      return;
    }

    if (job.status === "running") {
      pill.className = "status-pill status-running";
      pill.innerHTML = `<span class="pulse-dot"></span><span>执行中 (${esc(job.suite)})</span>`;
      sideBadge.classList.remove("hidden");
      sideBadge.textContent = "运行中";
    } else if (job.status === "passed") {
      const n = (job.cases || []).length;
      pill.className = "status-pill status-ok";
      pill.textContent = `全部通过 (${n} 项)`;
      sideBadge.classList.remove("hidden");
      sideBadge.textContent = `${n} PASS`;
    } else {
      pill.className = "status-pill status-err";
      pill.textContent = `存在失败 (rc=${job.returncode})`;
      sideBadge.classList.remove("hidden");
      sideBadge.textContent = "FAIL";
    }

    if (job.cases && job.cases.length) {
      grid.classList.remove("hidden");
      grid.innerHTML = job.cases
        .map((c) => {
          const ok = c.result === "PASSED";
          return `
            <div class="test-case-row">
              <span class="mono-text" style="overflow:hidden;text-overflow:ellipsis">${esc(c.name)}</span>
              <span class="tool-status ${ok ? "ok" : "err"}">${esc(c.result)}</span>
            </div>
          `;
        })
        .join("");
    } else {
      grid.classList.add("hidden");
    }

    if (state.testLogs && state.testLogs.length) {
      logBox.classList.remove("hidden");
      logBox.textContent = state.testLogs.join("\n");
      logBox.scrollTop = logBox.scrollHeight;
    }
  }

  // -------------------- 最右侧场景图谱抽屉 --------------------
  function renderSceneExplorer(detail) {
    const body = $("#explorer-body");
    const prior = detail.prior;
    if (!prior) {
      $("#explorer-count").textContent = "0";
      body.innerHTML = `<div class="empty-hint">该目录未包含 <code>rgbd_geometry_prior.json</code>。</div>`;
      return;
    }

    const instances = prior.semantic_instances_3d || prior.semantic_3d_instances || [];
    const scGroups = Object.entries(detail.scorecard?.rgbd_alignment_metrics?.per_group_depth_diag || {});
    $("#explorer-count").textContent = String(instances.length || scGroups.length);

    const wallBack = (prior.walls || []).find((w) => String(w.role || "").includes("back"));
    const wallRight = (prior.walls || []).find((w) => String(w.role || "").includes("right"));
    const tbl = prior.primary_table || {};
    const cam = prior.camera_calibration || {};

    const roomHtml = `
      <div class="explorer-group-title">房间几何约束</div>
      <div class="inst-card">
        <div class="inst-dims mono-text">地板 RANSAC: Z = 0.000m</div>
        ${wallBack ? `<div class="inst-dims mono-text">后墙面: Y = ${fmtNum(wallBack.y_m, 3, "m")}</div>` : ""}
        ${wallRight ? `<div class="inst-dims mono-text">右墙面: X = ${fmtNum(wallRight.x_m, 3, "m")}</div>` : ""}
        ${tbl.surface_z_m != null ? `<div class="inst-dims mono-text">主桌面高度: Z = ${fmtNum(tbl.surface_z_m, 3, "m")}</div>` : ""}
        <div class="inst-tags" style="margin-top:3px">
          <span class="tiny-tag ok">重投影 ${fmtNum(cam.reprojection_self_test_max_px_err, 3, "px")}</span>
          <span class="tiny-tag accent">零 GT 3D 框</span>
        </div>
      </div>
    `;

    let itemsHtml = "";
    if (instances.length) {
      const instCards = instances.map((inst) => {
        const sz = inst.size_3d_m || [0, 0, 0];
        const srgb = inst.appearance?.median_srgb || [140, 140, 140];
        const isExp = state.expandedInstances.has(inst.instance_id);
        const tags = [];
        if (inst.is_tabletop_manip) tags.push(`<span class="tiny-tag accent">可抓取</span>`);
        if (inst.must_touch_floor) tags.push(`<span class="tiny-tag ok">着地铁律</span>`);
        if (inst.likely_occluded_bottom) tags.push(`<span class="tiny-tag warn">底部遮挡</span>`);
        if (inst.clipped_by_image_edge?.length) tags.push(`<span class="tiny-tag warn">边缘裁切</span>`);

        return `
          <div class="inst-card" data-inst-id="${esc(inst.instance_id)}">
            <div class="inst-head">
              <span class="color-swatch" style="background:rgb(${srgb[0]},${srgb[1]},${srgb[2]})"></span>
              <span class="inst-name mono-text" title="${esc(inst.instance_id)}">${esc(inst.instance_id)}</span>
            </div>
            <div class="inst-dims mono-text">${fmtNum(sz[0], 2)}×${fmtNum(sz[1], 2)}×${fmtNum(sz[2], 2)}m · z_min ${fmtNum(inst.min_3d_m?.[2], 2)}m</div>
            ${tags.length ? `<div class="inst-tags">${tags.join("")}</div>` : ""}
            ${isExp ? `
              <div class="inst-detail-desc">
                <div><strong>外观描述：</strong>${esc(inst.visual_desc || "—")}</div>
                ${inst.physical_prior_warning ? `<div style="margin-top:4px;color:var(--warn)">${esc(inst.physical_prior_warning)}</div>` : ""}
              </div>
            ` : ""}
          </div>
        `;
      }).join("");
      itemsHtml = `<div class="explorer-group-title">语义 3D 实例 (${instances.length})</div>${instCards}`;
    } else if (scGroups.length) {
      const groupCards = scGroups
        .sort((a, b) => (b[1].pixel_pct || 0) - (a[1].pixel_pct || 0))
        .map(([g, d]) => {
          const isManip = g.toLowerCase().startsWith("manip_");
          const bias = d.signed_bias_cm ?? 0;
          const biasTag = Math.abs(bias) <= 6 ? "ok" : "warn";
          return `
            <div class="inst-card">
              <div class="inst-head">
                <span class="inst-name mono-text" title="${esc(g)}">${esc(g)}</span>
              </div>
              <div class="inst-dims mono-text">占比 ${fmtNum(d.pixel_pct, 1, "%")} · MAE ${fmtNum(d.mae_cm, 1, "cm")}</div>
              <div class="inst-tags">
                <span class="tiny-tag ${biasTag}">偏差 ${bias > 0 ? "+" : ""}${fmtNum(bias, 1, "cm")}</span>
                ${isManip ? `<span class="tiny-tag accent">可抓取</span>` : ""}
              </div>
            </div>
          `;
        }).join("");
      itemsHtml = `<div class="explorer-group-title">重建物体分组 (${scGroups.length})</div>${groupCards}`;
    }

    body.innerHTML = `${roomHtml}${itemsHtml}`;

    $$("[data-inst-id]").forEach((card) => {
      card.addEventListener("click", () => {
        const id = card.getAttribute("data-inst-id");
        if (state.expandedInstances.has(id)) state.expandedInstances.delete(id);
        else state.expandedInstances.add(id);
        renderSceneExplorer(detail);
      });
    });
  }

  // -------------------- 灯箱与场景库 Modal --------------------
  function openLightbox(url, caption) {
    if (!url) return;
    $("#lightbox-img").src = url;
    $("#lightbox-caption").textContent = caption || "高清预览";
    $("#lightbox").classList.remove("hidden");
  }

  function closeLightbox() {
    $("#lightbox").classList.add("hidden");
    $("#lightbox-img").src = "";
  }

  function openScenesModal() {
    const body = $("#scenes-modal-body");
    if (!state.scenes.length) {
      body.innerHTML = `<div class="empty-hint">data/rgbd_scenes/ 目录下未发现场景。</div>`;
    } else {
      body.innerHTML = state.scenes.map((s) => `
        <div class="scene-card">
          <div class="scene-card-imgs">
            ${s.rgb_url ? `<img src="${esc(s.rgb_url)}" alt="${esc(s.scene_id)} RGB" />` : ""}
            ${s.depth_vis_url ? `<img src="${esc(s.depth_vis_url)}" alt="${esc(s.scene_id)} Depth" />` : ""}
          </div>
          <div class="scene-card-body">
            <div style="font-weight:600;margin-bottom:3px">${esc(s.scene_id)}</div>
            <div class="turn-meta">${esc(s.dataset)} · 帧 ${esc(s.frame_id)}</div>
            <div class="turn-meta mono-text" style="margin-top:4px">
              有效深度 ${s.valid_depth_ratio != null ? `${(Number(s.valid_depth_ratio) * 100).toFixed(1)}%` : "—"}
              ${s.depth_range_m ? ` · 范围 ${s.depth_range_m[0]}–${s.depth_range_m[1]}m` : ""}
            </div>
          </div>
        </div>
      `).join("");
    }
    $("#scenes-modal").classList.remove("hidden");
  }

  // -------------------- 标签切换与数据加载 --------------------
  function switchTab(tab) {
    state.activeTab = tab;
    $$(".wb-tab").forEach((b) => {
      const active = b.getAttribute("data-tab") === tab;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    $$(".wb-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `panel-${tab}`);
    });
  }

  async function selectRun(runId) {
    if (!runId) return;
    state.selectedRunId = runId;
    state.selectedStepIdx = -1;
    renderSidebar();
    try {
      const detail = await apiGet(`/api/runs/${encodeURI(runId)}`);
      state.runDetail = detail;
      renderAllRunViews(detail);
    } catch (err) {
      showToast(`加载运行详情失败：${err.message}`);
    }
  }

  function renderAllRunViews(detail) {
    if (!detail) return;
    renderTopAndSummary(detail);
    renderAgentStream(detail);
    renderVisualPanel(detail);
    renderCodePanel(detail);
    renderScorecardPanel(detail);
    renderPhysicsAndTests(detail);
    renderSceneExplorer(detail);
  }

  // -------------------- 模型能力推导、快捷切换与 CC-Switch 供应商管理 --------------------
  const EFFORT_FALLBACK_LABELS = {
    none: { label: "关闭思考", short: "关闭" },
    off: { label: "关闭思考", short: "关闭" },
    minimal: { label: "极简思考", short: "minimal" },
    low: { label: "轻度思考", short: "low" },
    medium: { label: "均衡思考", short: "medium" },
    high: { label: "深度思考", short: "high" },
    xhigh: { label: "极致思考 (xhigh)", short: "xhigh" },
    max: { label: "最高预算 (max)", short: "max" },
    auto: { label: "原生自动推理", short: "auto" },
  };

  function inferClientModelCaps(modelId, wireApi = "responses") {
    const raw = String(modelId || "").trim();
    const low = raw.toLowerCase();
    const short = low.includes("/") ? low.split("/").slice(1).join("/") : low;
    const labels = state.providerState?.effort_labels || EFFORT_FALLBACK_LABELS;
    const mapOpts = (arr) => arr.map((v) => ({ value: v, ...(labels[v] || EFFORT_FALLBACK_LABELS[v] || { label: v, short: v }) }));

    if (/gpt-6|astra|gpt-5|codex/.test(short)) {
      const hasXhigh = /gpt-6|astra|codex|gpt-5\.[234]|pro/.test(short);
      const levels = hasXhigh ? ["none", "low", "medium", "high", "xhigh"] : ["none", "low", "medium", "high"];
      const def = /gpt-6|astra|codex/.test(short) ? "xhigh" : "high";
      return {
        family: "openai_gpt5_6",
        badge: hasXhigh ? "xhigh" : "reasoning",
        supports_reasoning: true,
        effort_levels: levels,
        default_effort: def,
        effort_options: mapOpts(levels),
        param_hint: wireApi === "responses" ? "Responses API reasoning.effort" : "Chat reasoning_effort",
      };
    }
    if (/^o[134]($|[-_])/.test(short)) {
      const levels = ["low", "medium", "high"];
      return {
        family: "openai_o",
        badge: "o-series",
        supports_reasoning: true,
        effort_levels: levels,
        default_effort: "high",
        effort_options: mapOpts(levels),
        param_hint: "o-series reasoning.effort (low/medium/high)",
      };
    }
    if (short.includes("claude") && /(3-7|3\.7|4-|4\.|opus-4|sonnet-4|haiku-4)/.test(short)) {
      const levels = ["off", "low", "medium", "high", "max"];
      return {
        family: "claude_thinking",
        badge: "thinking",
        supports_reasoning: true,
        effort_levels: levels,
        default_effort: "high",
        effort_options: mapOpts(levels),
        param_hint: "Claude Thinking Budget (off / 2k / 8k / 16k / 32k)",
      };
    }
    if (short.includes("gemini") && /(2\.5|2-5|3-|3\.|thinking)/.test(short)) {
      const levels = ["minimal", "low", "medium", "high"];
      return {
        family: "gemini_thinking",
        badge: "gemini-think",
        supports_reasoning: true,
        effort_levels: levels,
        default_effort: "high",
        effort_options: mapOpts(levels),
        param_hint: "Gemini Thinking Level (minimal / low / medium / high)",
      };
    }
    if (/reasoner|deepseek-r1|qwq|r1:/.test(short)) {
      return {
        family: "native_reasoner",
        badge: "原生思考",
        supports_reasoning: true,
        effort_levels: ["auto"],
        default_effort: "auto",
        effort_options: mapOpts(["auto"]),
        param_hint: "原生内置思考链（请求自动省略 effort 字段防报错）",
      };
    }
    return {
      family: "standard",
      badge: "标准",
      supports_reasoning: false,
      effort_levels: [],
      default_effort: "none",
      effort_options: [],
      param_hint: "标准非推理模型（请求时自动省略 reasoning 字段）",
    };
  }

  function formatNormalizedPreviewUrl(url) {
    const u = String(url || "").trim().replace(/\/+$/, "");
    if (!u) return "";
    if (!u.endsWith("/v1") && !u.includes("/v1/") && !u.endsWith("/openai")) return `→ ${u}/v1`;
    return `→ ${u}`;
  }

  function extractHost(url) {
    try {
      return new URL(url).host;
    } catch (_) {
      return url || "—";
    }
  }

  function populateEffortSelect(selectEl, caps, currentEffort) {
    if (!caps.supports_reasoning || !caps.effort_options.length) {
      selectEl.innerHTML = `<option value="none">不支持调节</option>`;
      selectEl.value = "none";
      selectEl.disabled = true;
      return "none";
    }
    selectEl.disabled = false;
    selectEl.innerHTML = caps.effort_options
      .map((o) => `<option value="${esc(o.value)}">${esc(o.short || o.label)}</option>`)
      .join("");
    const valid = caps.effort_levels.includes(currentEffort) ? currentEffort : caps.default_effort;
    selectEl.value = valid;
    return valid;
  }

  function renderComposerProviderControls() {
    const ps = state.providerState;
    if (!ps) return;
    const providers = ps.providers || [];
    $("#sidebar-provider-count").textContent = String(providers.length);

    const activeP = providers.find((p) => p.id === ps.active_provider_id) || providers[0];
    const activeModel = ps.active_model || activeP?.default_model || "gpt-6.3-astra";
    const activeWire = activeP?.wire_api || "responses";
    const caps = ps.active_capabilities || inferClientModelCaps(activeModel, activeWire);

    $("#composer-model-label").textContent = activeModel;
    $("#btn-model-picker").title = `当前供应商：${activeP?.name || "—"} (${activeWire}) · 模型：${activeModel}`;

    const effSel = $("#select-effort");
    const effWrap = $("#effort-wrap");
    const resolvedEff = populateEffortSelect(effSel, caps, ps.active_effort);
    effWrap.classList.toggle("disabled-chip", !caps.supports_reasoning);
    effWrap.title = caps.param_hint || "思考强度映射";
    if (caps.supports_reasoning && caps.effort_levels.length === 1 && caps.effort_levels[0] === "auto") {
      effSel.disabled = true;
    }

    renderModelPopoverList($("#input-model-search")?.value || "");
    updateComposerJobUi(activeP, activeModel, resolvedEff);
  }

  function renderModelPopoverList(filterText = "") {
    const ps = state.providerState;
    const listEl = $("#model-pop-list");
    if (!ps || !listEl) return;

    const q = filterText.trim().toLowerCase();
    const providers = ps.providers || [];
    const blocks = [];

    providers.forEach((p) => {
      const models = (p.models || []).filter((m) => {
        if (!q) return true;
        return m.toLowerCase().includes(q) || (p.name || "").toLowerCase().includes(q);
      });
      if (!models.length) return;
      const latChip = p.last_test?.ok ? `<span class="tiny-tag ok">${p.last_test.latency_ms}ms</span>` : "";
      const wireChip = `<span class="tiny-tag">${p.wire_api === "responses" ? "Responses" : "Chat"}</span>`;
      const itemsHtml = models
        .map((m) => {
          const isActive = p.id === ps.active_provider_id && m === ps.active_model;
          const cap = inferClientModelCaps(m, p.wire_api);
          const capTag = cap.supports_reasoning
            ? `<span class="tiny-tag accent" style="margin-left:auto">${esc(cap.badge)}</span>`
            : `<span class="tiny-tag" style="margin-left:auto">标准</span>`;
          return `
            <button type="button" class="model-pop-item ${isActive ? "active" : ""}" data-pick-provider="${esc(p.id)}" data-pick-model="${esc(m)}">
              <span class="model-pop-item-name mono-text">${esc(m)}</span>
              ${capTag}
            </button>
          `;
        })
        .join("");
      blocks.push(`
        <div>
          <div class="model-pop-group-head">
            <span>${esc(p.name)}</span>
            <span style="display:inline-flex;gap:4px">${latChip}${wireChip}</span>
          </div>
          ${itemsHtml}
        </div>
      `);
    });

    listEl.innerHTML = blocks.length ? blocks.join("") : `<div class="empty-hint" style="padding:14px">未匹配到模型，可点击下方新增供应商或添加自定义模型。</div>`;

    $$("#model-pop-list [data-pick-model]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pid = btn.getAttribute("data-pick-provider");
        const model = btn.getAttribute("data-pick-model");
        const { data } = await apiPost("/api/providers/select", { provider_id: pid, model });
        if (data.ok && data.state) {
          state.providerState = data.state;
          renderComposerProviderControls();
          $("#model-popover").classList.add("hidden");
          $("#btn-model-picker").setAttribute("aria-expanded", "false");
          const eff = data.state.active_effort;
          showToast(`已切换模型：${model}（思考强度：${eff}）`);
        } else {
          showToast(data.error || "切换模型失败");
        }
      });
    });
  }

  function updateComposerJobUi(activeP, activeModel, activeEffort) {
    const running = state.activeJob && state.activeJob.status === "running";
    $("#btn-launch-run").classList.toggle("hidden", Boolean(running));
    $("#btn-stop-run").classList.toggle("hidden", !running);
    const hint = $("#composer-status-hint");
    const ps = state.providerState;
    const mName = activeModel || ps?.active_model || "gpt-6.3-astra";
    const eff = activeEffort || ps?.active_effort || "xhigh";
    if (running) {
      hint.textContent = `正在执行 ${state.activeJob.run_id}...`;
    } else if (state.composerMode === "mock") {
      hint.textContent = `本地彩排 $0 · 演练 ${eff}`;
    } else {
      const pName = activeP?.name || (ps?.providers || []).find((p) => p.id === ps?.active_provider_id)?.name || "当前供应商";
      hint.textContent = `${pName} · ${mName}`;
    }
  }

  // ---------- CC-Switch × OpenCode 供应商管理弹窗 ----------
  function openProvidersModal(selectId = null) {
    if (!state.providerState) return;
    $("#model-popover").classList.add("hidden");
    const providers = state.providerState.providers || [];
    const targetId = selectId || state.providerState.active_provider_id || providers[0]?.id || null;
    loadProviderIntoEditor(targetId);
    renderProviderPresetStrip();
    renderProviderCardsList();
    $("#providers-modal").classList.remove("hidden");
  }

  function renderProviderPresetStrip() {
    const presets = state.providerState?.presets || [];
    $("#provider-preset-strip").innerHTML = presets
      .map((pr) => `
        <button type="button" class="preset-pill" data-apply-preset="${esc(pr.preset_id)}" title="${esc(pr.notes)}">
          <span>${esc(pr.name)}</span>
          <span class="tiny-tag accent">${esc(pr.badge)}</span>
        </button>
      `)
      .join("");
    $$("[data-apply-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = presets.find((x) => x.preset_id === btn.getAttribute("data-apply-preset"));
        if (!preset) return;
        state.editingPresetId = preset.preset_id;
        $("#prov-name").value = preset.name;
        $("#prov-wire").value = preset.wire_api;
        $("#prov-url").value = preset.base_url;
        $("#prov-url-preview").textContent = formatNormalizedPreviewUrl(preset.base_url);
        $("#prov-notes").value = preset.notes || "";
        state.editingModels = [...preset.models];
        renderEditingModelTags(preset.default_model, preset.default_effort);
        showToast(`已套用「${preset.name}」预设，填入 API Key 即可保存`);
      });
    });
  }

  function renderProviderCardsList() {
    const ps = state.providerState;
    if (!ps) return;
    const listEl = $("#provider-cards-list");
    listEl.innerHTML = (ps.providers || [])
      .map((p) => {
        const isActive = p.id === ps.active_provider_id;
        const isEditing = p.id === state.editingProviderId;
        const lat = p.last_test
          ? p.last_test.ok
            ? `<span class="tiny-tag ok">${p.last_test.latency_ms}ms</span>`
            : `<span class="tiny-tag warn">HTTP ${p.last_test.http_status || "ERR"}</span>`
          : "";
        return `
          <button type="button" class="prov-card ${isEditing ? "editing" : ""}" data-edit-prov="${esc(p.id)}">
            <div class="prov-card-top">
              <span class="run-dot ${isActive ? "approved" : "empty"}"></span>
              <span class="prov-card-name">${esc(p.name)}</span>
              ${isActive ? `<span class="tiny-tag ok" style="margin-left:auto">使用中</span>` : ""}
            </div>
            <div class="prov-card-host mono-text">${esc(extractHost(p.base_url))}</div>
            <div class="prov-card-badges">
              <span class="tiny-tag">${p.wire_api === "responses" ? "Responses" : "Chat"}</span>
              <span class="tiny-tag">${(p.models || []).length} 模型</span>
              ${lat}
            </div>
          </button>
        `;
      })
      .join("");

    $$("[data-edit-prov]").forEach((btn) => {
      btn.addEventListener("click", () => {
        loadProviderIntoEditor(btn.getAttribute("data-edit-prov"));
        renderProviderCardsList();
      });
    });
  }

  function loadProviderIntoEditor(providerId) {
    const ps = state.providerState;
    const existing = providerId ? (ps?.providers || []).find((p) => p.id === providerId) : null;
    state.editingProviderId = existing ? existing.id : null;
    state.editingPresetId = existing ? (existing.preset_id || "custom") : "custom";
    state.lastDiscoveredModels = [];

    $("#prov-test-result").classList.add("hidden");
    $("#prov-key").value = "";
    $("#prov-key").type = "password";

    if (existing) {
      $("#prov-name").value = existing.name || "";
      $("#prov-wire").value = existing.wire_api || "responses";
      $("#prov-url").value = existing.base_url || "";
      $("#prov-url-preview").textContent = formatNormalizedPreviewUrl(existing.base_url);
      $("#prov-key-hint").textContent = existing.has_api_key
        ? `已保存 (${existing.api_key_masked}) · 留空保持不变`
        : "未设置密钥";
      $("#prov-notes").value = existing.notes || "";
      state.editingModels = [...(existing.models || [])];
      renderEditingModelTags(existing.default_model, existing.default_effort);
      $("#btn-delete-provider").disabled = (ps?.providers || []).length <= 1;
      $("#btn-sync-env").disabled = false;
    } else {
      $("#prov-name").value = "";
      $("#prov-wire").value = "responses";
      $("#prov-url").value = "https://api.openai.com/v1";
      $("#prov-url-preview").textContent = formatNormalizedPreviewUrl("https://api.openai.com/v1");
      $("#prov-key-hint").textContent = "新建供应商密钥";
      $("#prov-notes").value = "";
      state.editingModels = ["gpt-6.3-astra", "gpt-5.4"];
      renderEditingModelTags("gpt-6.3-astra", "xhigh");
      $("#btn-delete-provider").disabled = true;
      $("#btn-sync-env").disabled = true;
    }
  }

  function renderEditingModelTags(preferredDefaultModel = null, preferredEffort = null) {
    const wire = $("#prov-wire").value || "responses";
    const box = $("#prov-models-tags");
    if (!state.editingModels.length) {
      box.innerHTML = `<span class="turn-meta">暂无模型，请在下方输入框添加或点击「测速并拉取 /models」</span>`;
    } else {
      box.innerHTML = state.editingModels
        .map((m) => {
          const cap = inferClientModelCaps(m, wire);
          return `
            <span class="model-tag-pill mono-text">
              <span>${esc(m)}</span>
              <span class="tiny-tag ${cap.supports_reasoning ? "accent" : ""}">${esc(cap.badge)}</span>
              <button type="button" class="model-tag-remove" data-rm-model="${esc(m)}" title="移除模型">×</button>
            </span>
          `;
        })
        .join("");
      $$("[data-rm-model]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const m = btn.getAttribute("data-rm-model");
          state.editingModels = state.editingModels.filter((x) => x !== m);
          renderEditingModelTags($("#prov-default-model").value, $("#prov-default-effort").value);
        });
      });
    }

    const dmSel = $("#prov-default-model");
    const curDm = preferredDefaultModel || dmSel.value;
    dmSel.innerHTML = state.editingModels.length
      ? state.editingModels.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("")
      : `<option value="">请先添加模型</option>`;
    if (curDm && state.editingModels.includes(curDm)) dmSel.value = curDm;
    else if (state.editingModels.length) dmSel.value = state.editingModels[0];

    updateEditorEffortAndPreview(preferredEffort);
  }

  function updateEditorEffortAndPreview(preferredEffort = null) {
    const model = $("#prov-default-model").value;
    const wire = $("#prov-wire").value || "responses";
    const caps = inferClientModelCaps(model, wire);
    const effSel = $("#prov-default-effort");
    const chosen = populateEffortSelect(effSel, caps, preferredEffort || effSel.value);
    if (caps.supports_reasoning && caps.effort_levels.length === 1 && caps.effort_levels[0] === "auto") {
      effSel.disabled = true;
    }

    const banner = $("#prov-mapping-preview");
    let wirePreview = "自动省略 reasoning 参数";
    if (caps.supports_reasoning && !["none", "off", "auto"].includes(chosen)) {
      if (caps.family === "claude_thinking") {
        wirePreview = `Claude thinking budget ← ${chosen}`;
      } else if (wire === "responses") {
        wirePreview = `Responses API: reasoning={"effort": "${chosen}", "summary": "auto"}`;
      } else {
        wirePreview = `Chat Completions: reasoning_effort="${chosen}"`;
      }
    }
    banner.innerHTML = `
      <span><strong>思考强度映射：</strong>${esc(caps.param_hint)}</span>
      <code style="font-size:11px;color:var(--accent)">${esc(wirePreview)}</code>
    `;
  }

  async function saveEditingProvider(activate = false) {
    const payload = {
      id: state.editingProviderId || undefined,
      name: $("#prov-name").value.trim(),
      preset_id: state.editingPresetId,
      base_url: $("#prov-url").value.trim(),
      api_key: $("#prov-key").value.trim(),
      wire_api: $("#prov-wire").value,
      models: state.editingModels,
      default_model: $("#prov-default-model").value,
      default_effort: $("#prov-default-effort").value,
      notes: $("#prov-notes").value.trim(),
      activate,
    };
    const { data } = await apiPost("/api/providers", payload);
    if (!data.ok) {
      showToast(data.error || "保存供应商失败");
      return null;
    }
    state.providerState = data.state;
    state.editingProviderId = data.provider.id;
    renderComposerProviderControls();
    renderProviderCardsList();
    loadProviderIntoEditor(data.provider.id);
    showToast(activate ? `已保存并切换至「${data.provider.name}」` : `已保存供应商「${data.provider.name}」`);
    return data.provider;
  }

  function renderTestResultBox(res) {
    const box = $("#prov-test-result");
    box.classList.remove("hidden", "ok", "err");
    box.classList.add(res.ok ? "ok" : "err");
    const discovered = res.discovered_models || [];
    state.lastDiscoveredModels = discovered;

    const chips = discovered.length
      ? `
        <div class="turn-meta">点击下方发现的模型可一键加入当前供应商（共 ${discovered.length} 个）：</div>
        <div class="discovered-models-wrap">
          ${discovered.map((m) => `<button type="button" class="discovered-chip mono-text" data-import-model="${esc(m)}">+ ${esc(m)}</button>`).join("")}
        </div>
      `
      : "";

    box.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
        <strong style="color:${res.ok ? "var(--ok)" : "var(--err)"}">${esc(res.message || (res.ok ? "连通成功" : "连接失败"))}</strong>
        <span class="mono-text" style="font-size:11px;color:var(--text-muted)">${esc(res.endpoint || "")}</span>
      </div>
      ${chips}
    `;

    $$("[data-import-model]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const m = btn.getAttribute("data-import-model");
        if (!state.editingModels.includes(m)) {
          state.editingModels.push(m);
          renderEditingModelTags($("#prov-default-model").value, $("#prov-default-effort").value);
          showToast(`已导入模型 ${m}（记得点击保存）`);
        } else {
          showToast(`${m} 已在模型列表中`);
        }
      });
    });
  }

  async function refreshOverview(autoSelect = false) {
    try {
      const ov = await apiGet("/api/overview");
      $("#repo-breadcrumb-root").textContent = ov.repo_name || "real2sim-agent-harness";
      state.runs = ov.runs || [];
      state.scenes = ov.scenes || [];
      state.activeJob = ov.active_job?.job || null;
      state.activeJobLogs = ov.active_job?.logs || [];
      state.testJob = ov.test_job?.job || null;
      state.testLogs = ov.test_job?.logs || [];
      if (ov.provider_state) state.providerState = ov.provider_state;

      renderSceneSelect();
      renderSidebar();
      renderTestStatus();
      renderComposerProviderControls();

      if (autoSelect && state.runs.length) {
        const preferred =
          state.runs.find((r) => r.status === "running") ||
          state.runs.find((r) => r.has_scorecard) ||
          state.runs[0];
        await selectRun(preferred.run_id);
      } else if (state.selectedRunId) {
        await selectRun(state.selectedRunId);
      }

      ensurePolling();
    } catch (err) {
      showToast(`连接后端失败：${err.message}`);
    }
  }

  function ensurePolling() {
    const needPoll =
      (state.activeJob && state.activeJob.status === "running") ||
      (state.testJob && state.testJob.status === "running");

    if (needPoll && !state.pollTimer) {
      state.pollTimer = setInterval(pollLiveJobs, 1400);
    } else if (!needPoll && state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function pollLiveJobs() {
    let runJustEnded = false;
    let testJustEnded = false;

    if (state.activeJob && state.activeJob.status === "running") {
      try {
        const res = await apiGet("/api/job");
        const prevStatus = state.activeJob.status;
        state.activeJob = res.job;
        state.activeJobLogs = res.logs || [];
        updateComposerJobUi();
        if (state.runDetail) renderAgentStream(state.runDetail);
        if (prevStatus === "running" && state.activeJob && state.activeJob.status !== "running") {
          runJustEnded = true;
        }
      } catch (_) {}
    }

    if (state.testJob && state.testJob.status === "running") {
      try {
        const res = await apiGet("/api/tests");
        const prevStatus = state.testJob.status;
        state.testJob = res.job;
        state.testLogs = res.logs || [];
        renderTestStatus();
        if (prevStatus === "running" && state.testJob && state.testJob.status !== "running") {
          testJustEnded = true;
        }
      } catch (_) {}
    }

    if (runJustEnded) {
      showToast(`建图任务已结束：${state.activeJob.status}`);
      await refreshOverview(false);
      if (state.activeJob?.run_id) await selectRun(state.activeJob.run_id);
    }
    if (testJustEnded) {
      showToast(state.testJob.status === "passed" ? "测试金字塔全部通过！" : "测试存在失败项，请检查日志。");
    }
    ensurePolling();
  }

  // -------------------- 交互事件绑定 --------------------
  function bindEvents() {
    // 顶部工作台标签切换
    $$(".wb-tab").forEach((b) => {
      b.addEventListener("click", () => switchTab(b.getAttribute("data-tab")));
    });

    // 左右抽屉折叠
    $("#btn-toggle-sidebar").addEventListener("click", () => {
      $("#sidebar").classList.toggle("collapsed");
    });
    $("#btn-toggle-explorer").addEventListener("click", (ev) => {
      const exp = $("#scene-explorer");
      const hidden = exp.classList.toggle("collapsed");
      ev.currentTarget.classList.toggle("active", !hidden);
    });

    // 刷新
    $("#btn-refresh-all").addEventListener("click", async () => {
      await refreshOverview(false);
      showToast("已刷新最新运行产物");
    });

    // 左侧快捷入口
    $("#nav-new-run").addEventListener("click", () => {
      $("#input-run-name").focus();
      showToast("请在底部悬浮栏配置参数并点击蓝色箭头启动");
    });
    $("#nav-tests").addEventListener("click", () => switchTab("physics"));
    $("#nav-providers").addEventListener("click", () => openProvidersModal());
    $("#nav-scenes").addEventListener("click", openScenesModal);
    $("#btn-quick-review").addEventListener("click", () => {
      switchTab("visual");
      state.visualMode = "curtain";
      $$("#visual-mode-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("data-vmode") === "curtain"));
      if (state.runDetail) renderVisualPanel(state.runDetail);
    });

    // 视觉对比模式切换 & 卷帘快捷预设
    $$("#visual-mode-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.visualMode = b.getAttribute("data-vmode");
        $$("#visual-mode-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        if (state.runDetail) renderVisualPanel(state.runDetail);
      });
    });

    $$("#curtain-quick-btns [data-wipe]").forEach((b) => {
      b.addEventListener("click", () => {
        state.curtainPct = Number(b.getAttribute("data-wipe"));
        const box = $("#curtain-box");
        if (box) box.style.setProperty("--wipe", `${state.curtainPct}%`);
      });
    });

    // 放大灯箱
    $("#btn-open-lightbox").addEventListener("click", () => {
      if (!state.runDetail) return;
      const steps = getVisualSteps(state.runDetail);
      const cur = steps[state.selectedStepIdx >= 0 ? state.selectedStepIdx : steps.length - 1];
      let url = cur?.sim_rgb_url || state.runDetail.latest_visuals?.sim_rgb_url;
      let cap = "Cycles 仿真渲染高清图";
      if (state.visualMode === "diag2x2") {
        url = cur?.diagnostic_2x2_url || state.runDetail.latest_visuals?.diagnostic_2x2_url;
        cap = "2×2 深度残差诊断图";
      } else if (state.visualMode === "overview") {
        url = cur?.overview_url || state.runDetail.latest_visuals?.overview_url;
        cap = "去吊顶 3D 全局俯视图";
      } else if (state.visualMode === "prior") {
        url = state.runDetail.prior_images?.semantic_overlay_url;
        cap = "SAM 语义 3D 融合叠图";
      }
      openLightbox(url, cap);
    });
    $("#btn-close-lightbox").addEventListener("click", closeLightbox);
    $("#lightbox").addEventListener("click", (ev) => {
      if (ev.target === $("#lightbox")) closeLightbox();
    });

    // 场景库弹窗与供应商管理弹窗
    $("#btn-close-scenes").addEventListener("click", () => $("#scenes-modal").classList.add("hidden"));
    $("#scenes-modal").addEventListener("click", (ev) => {
      if (ev.target === $("#scenes-modal")) $("#scenes-modal").classList.add("hidden");
    });
    $("#btn-close-providers").addEventListener("click", () => $("#providers-modal").classList.add("hidden"));
    $("#providers-modal").addEventListener("click", (ev) => {
      if (ev.target === $("#providers-modal")) $("#providers-modal").classList.add("hidden");
    });

    // Antigravity × OpenCode 快捷模型切换弹窗
    const modelBtn = $("#btn-model-picker");
    const modelPop = $("#model-popover");
    modelBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const open = modelPop.classList.contains("hidden");
      modelPop.classList.toggle("hidden", !open);
      modelBtn.setAttribute("aria-expanded", String(open));
      if (open) {
        $("#input-model-search").value = "";
        renderModelPopoverList("");
        setTimeout(() => $("#input-model-search").focus(), 30);
      }
    });
    $("#input-model-search").addEventListener("input", (ev) => {
      renderModelPopoverList(ev.target.value);
    });
    $("#btn-open-providers-from-pop").addEventListener("click", () => openProvidersModal());
    document.addEventListener("click", (ev) => {
      if (!modelPop.classList.contains("hidden") && !modelPop.contains(ev.target) && !modelBtn.contains(ev.target)) {
        modelPop.classList.add("hidden");
        modelBtn.setAttribute("aria-expanded", "false");
      }
    });

    // Composer 思考强度动态切换并持久化映射
    $("#select-effort").addEventListener("change", async (ev) => {
      const effort = ev.target.value;
      const { data } = await apiPost("/api/providers/select", {
        provider_id: state.providerState?.active_provider_id,
        model: state.providerState?.active_model,
        reasoning_effort: effort,
      });
      if (data.ok && data.state) {
        state.providerState = data.state;
        renderComposerProviderControls();
        showToast(`已更新思考强度映射：${data.state.active_effort}`);
      }
    });

    // 供应商弹窗表单交互
    $("#btn-add-provider").addEventListener("click", () => {
      loadProviderIntoEditor(null);
      renderProviderCardsList();
      $("#prov-name").focus();
    });
    $("#prov-url").addEventListener("input", (ev) => {
      $("#prov-url-preview").textContent = formatNormalizedPreviewUrl(ev.target.value);
    });
    $("#btn-toggle-key-vis").addEventListener("click", () => {
      const inp = $("#prov-key");
      inp.type = inp.type === "password" ? "text" : "password";
    });
    const addCustomModelTag = () => {
      const inp = $("#prov-new-model-input");
      const raw = inp.value.trim();
      if (!raw) return;
      raw.split(/[,\s]+/).forEach((m) => {
        const clean = m.trim();
        if (clean && !state.editingModels.includes(clean)) state.editingModels.push(clean);
      });
      inp.value = "";
      renderEditingModelTags($("#prov-default-model").value || state.editingModels[0], $("#prov-default-effort").value);
    };
    $("#btn-add-model-tag").addEventListener("click", addCustomModelTag);
    $("#prov-new-model-input").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        addCustomModelTag();
      }
    });
    $("#prov-default-model").addEventListener("change", () => updateEditorEffortAndPreview());
    $("#prov-default-effort").addEventListener("change", () => updateEditorEffortAndPreview($("#prov-default-effort").value));
    $("#prov-wire").addEventListener("change", () => renderEditingModelTags($("#prov-default-model").value, $("#prov-default-effort").value));

    $("#btn-save-provider").addEventListener("click", () => saveEditingProvider(false));
    $("#btn-save-activate-provider").addEventListener("click", () => saveEditingProvider(true));

    $("#btn-test-provider").addEventListener("click", async () => {
      let pid = state.editingProviderId;
      if (!pid) {
        const saved = await saveEditingProvider(false);
        if (!saved) return;
        pid = saved.id;
      } else {
        // 先保存最新编辑的 URL / Key 再测速
        const saved = await saveEditingProvider(false);
        if (!saved) return;
        pid = saved.id;
      }
      const btn = $("#btn-test-provider");
      btn.textContent = "测速中...";
      btn.disabled = true;
      try {
        const { data } = await apiPost(`/api/providers/${encodeURIComponent(pid)}/test`, {});
        if (data.state) {
          state.providerState = data.state;
          renderComposerProviderControls();
          renderProviderCardsList();
        }
        renderTestResultBox(data);
      } finally {
        btn.textContent = "⚡ 测速并拉取 /models";
        btn.disabled = false;
      }
    });

    $("#btn-sync-env").addEventListener("click", async () => {
      if (!state.editingProviderId) return;
      const saved = await saveEditingProvider(false);
      if (!saved) return;
      const { data } = await apiPost(`/api/providers/${encodeURIComponent(saved.id)}/sync-env`, {});
      showToast(data.ok ? data.message : (data.error || "同步 .env 失败"));
    });

    $("#btn-delete-provider").addEventListener("click", async () => {
      if (!state.editingProviderId) return;
      const { data } = await apiPost(`/api/providers/${encodeURIComponent(state.editingProviderId)}/delete`, {});
      if (!data.ok) {
        showToast(data.error || "删除失败");
        return;
      }
      state.providerState = data.state;
      renderComposerProviderControls();
      loadProviderIntoEditor(data.state.active_provider_id);
      renderProviderCardsList();
      showToast("已删除该模型供应商");
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        closeLightbox();
        $("#scenes-modal").classList.add("hidden");
        $("#providers-modal").classList.add("hidden");
        $("#theme-popover").classList.add("hidden");
        modelPop.classList.add("hidden");
      }
    });

    // 复制冻结代码
    $("#btn-copy-code").addEventListener("click", async () => {
      const code = state.runDetail?.frozen_code;
      if (!code) {
        showToast("当前没有可复制的冻结脚本");
        return;
      }
      try {
        await navigator.clipboard.writeText(code);
        showToast("已复制 frozen_scene_steps.py 到剪贴板");
      } catch (_) {
        showToast("复制失败，请手动选中复制");
      }
    });

    // 视频切换
    $("#select-video").addEventListener("change", (ev) => {
      const url = ev.target.value;
      if (!url) return;
      state.selectedVideoUrl = url;
      $("#video-player-wrap").innerHTML = `<video controls preload="metadata" src="${esc(url)}"></video>`;
    });

    // 测试金字塔一键触发
    $$("[data-suite]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const suite = btn.getAttribute("data-suite");
        const { data } = await apiPost("/api/tests/run", { suite });
        if (!data.ok) {
          showToast(data.error || "启动测试失败");
          return;
        }
        state.testJob = { suite, status: "running", cases: [] };
        state.testLogs = [`正在启动 pytest (${suite})...`];
        renderTestStatus();
        ensurePolling();
        showToast(`已启动 ${suite.toUpperCase()} 自动化测试`);
      });
    });

    // Composer 模式切换 (Mock / Live)
    $$(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.composerMode = btn.getAttribute("data-mode");
        $$(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
        const isLive = state.composerMode === "live";
        $("#polyhaven-wrap").classList.toggle("hidden", !isLive);
        updateComposerJobUi();
      });
    });

    // 启动 / 停止运行（自动携带当前活跃供应商、模型与映射后的思考强度）
    const launchRun = async () => {
      const payload = {
        scene_id: $("#select-scene").value || "arkit_40753679_desk",
        mode: state.composerMode,
        run_name: $("#input-run-name").value.trim(),
        provider_id: state.providerState?.active_provider_id,
        model: state.providerState?.active_model,
        reasoning_effort: $("#select-effort").value,
        enable_polyhaven: $("#chk-polyhaven").checked,
      };
      const { data } = await apiPost("/api/runs/start", payload);
      if (!data.ok) {
        showToast(data.error || "无法启动任务");
        return;
      }
      $("#input-run-name").value = "";
      showToast(`已启动 ${data.mode.toUpperCase()} 任务：${data.run_id}`);
      await refreshOverview(false);
      await selectRun(data.run_id);
      ensurePolling();
    };

    $("#btn-launch-run").addEventListener("click", launchRun);
    $("#input-run-name").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !(state.activeJob && state.activeJob.status === "running")) {
        launchRun();
      }
    });

    $("#btn-stop-run").addEventListener("click", async () => {
      const { data } = await apiPost("/api/runs/stop", {});
      showToast(data.ok ? "已发送停止信号" : (data.error || "停止失败"));
      await pollLiveJobs();
    });

    // 中右可拖拽分隔条
    const splitter = $("#splitter-main");
    const center = $("#center-stage");
    const right = $("#right-workbench");
    let resizing = false;
    splitter.addEventListener("pointerdown", (ev) => {
      resizing = true;
      splitter.classList.add("dragging");
      splitter.setPointerCapture?.(ev.pointerId);
    });
    splitter.addEventListener("pointermove", (ev) => {
      if (!resizing) return;
      const bodyRect = $(".workspace-body").getBoundingClientRect();
      const sidebarW = $("#sidebar").classList.contains("collapsed") ? 0 : $("#sidebar").getBoundingClientRect().width;
      const expW = $("#scene-explorer").classList.contains("collapsed") ? 0 : $("#scene-explorer").getBoundingClientRect().width;
      const avail = bodyRect.width - sidebarW - expW - 4;
      if (avail < 760) return;
      const centerW = Math.max(360, Math.min(avail - 380, ev.clientX - bodyRect.left - sidebarW));
      const pct = (centerW / avail) * 100;
      center.style.flex = `0 0 ${pct.toFixed(1)}%`;
      right.style.flex = `1 1 ${(100 - pct).toFixed(1)}%`;
    });
    const stopResize = () => {
      resizing = false;
      splitter.classList.remove("dragging");
    };
    splitter.addEventListener("pointerup", stopResize);
    splitter.addEventListener("pointercancel", stopResize);
  }

  // -------------------- 启动初始化 --------------------
  document.addEventListener("DOMContentLoaded", () => {
    initThemeControls();
    bindEvents();
    refreshOverview(true);
  });
})();
