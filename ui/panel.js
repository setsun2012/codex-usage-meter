(() => {
  const RAW_PANEL_VERSION = "__PANEL_VERSION__";
  const PANEL_VERSION = /^__.*__$/.test(RAW_PANEL_VERSION) ? "0.4.2" : RAW_PANEL_VERSION;
  const POLL_INTERVAL_MS = 2000;
  const IDLE_SLEEP_THRESHOLD_MS = 60000;
  const SLEEP_PROBE_INTERVAL_MS = 30000;
  const REQUEST_TIMEOUT_MS = 10000;

  const TPS_REASON_TEXT = {
    too_short: "样本不足 1 秒",
    missing_timing: "缺少整轮计时",
    below_ttft: "时长低于首字时间",
    no_output: "暂无输出",
  };

  const EMPTY_STATES = {
    no_thread: {
      title: "尚未关联对话",
      desc: "请从本地 Codex 对话的右侧栏打开此面板。",
    },
    not_found: {
      title: "暂未找到对话记录",
      desc: "新对话在首次交互后才会写入记录，请发送消息后查看。",
    },
    empty: {
      title: "暂无用量数据",
      desc: "当前对话还没有可统计的回复，模型输出后会自动更新。",
    },
    error: {
      title: "暂时无法读取用量",
      desc: "读取本地用量数据时发生异常，稍后会自动重试。",
    },
  };

  const intFmt = new Intl.NumberFormat("zh-CN");
  const oneDecimalFmt = new Intl.NumberFormat("zh-CN", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });
  const pctFmt = new Intl.NumberFormat("zh-CN", {
    style: "percent",
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });

  const pending = new Map();
  let requestId = 0;
  let timer = null;
  let active = true;
  let initialized = false;
  let refreshing = false;
  let targetOrigin = "*";
  let hasRenderedOk = false;
  let lastModelsThreadKey;
  let modelsUserToggled = false;
  let modelsAutoExpanded = false;
  let expectedProgrammaticModelsOpen = null;
  let lastModelsSignature = "";
  let sleepState = createIdleSleepState(Date.now());

  const el = id => document.getElementById(id);

  function isFiniteNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function formatInt(value) {
    return isFiniteNumber(value) && value >= 0 ? intFmt.format(Math.round(value)) : "—";
  }

  function formatTps(value) {
    return isFiniteNumber(value) && value >= 0 ? oneDecimalFmt.format(value) : null;
  }

  function formatTpsReason(reason) {
    if (typeof reason === "string" && reason && reason !== "ok") {
      if (Object.prototype.hasOwnProperty.call(TPS_REASON_TEXT, reason)) {
        return TPS_REASON_TEXT[reason];
      }
      if (/[\u4e00-\u9fff]/.test(reason)) {
        return reason;
      }
    }
    return "暂不计算速度";
  }

  function formatDuration(ms) {
    if (!isFiniteNumber(ms) || ms < 0) return "—";
    if (ms === 0) return "0秒";
    if (ms < 100) return "< 0.1秒";
    if (ms < 60000) return `${oneDecimalFmt.format(ms / 1000)}秒`;
    const totalSec = Math.round(ms / 1000);
    const hours = Math.floor(totalSec / 3600);
    const minutes = Math.floor((totalSec % 3600) / 60);
    const seconds = totalSec % 60;
    if (hours > 0) return `${hours}小时${minutes}分${seconds}秒`;
    return `${minutes}分${seconds}秒`;
  }

  function formatTtft(ms) {
    if (!isFiniteNumber(ms) || ms < 0) return "—";
    if (ms === 0) return "0.0秒";
    if (ms < 100) return "< 0.1秒";
    return `${oneDecimalFmt.format(ms / 1000)}秒`;
  }

  function formatRate(rate) {
    if (!isFiniteNumber(rate) || rate < 0) return null;
    const clamped = Math.min(1, Math.max(0, rate));
    return {
      text: pctFmt.format(rate),
      widthPct: `${(clamped * 100).toFixed(1)}%`,
    };
  }

  function formatVersion(version) {
    const raw = typeof version === "string" && version.trim() ? version.trim() : PANEL_VERSION;
    return /^[vV]/.test(raw) ? raw : `v${raw}`;
  }

  function extractPayload(result) {
    if (!result || typeof result !== "object") return null;
    if (result.structuredContent && typeof result.structuredContent === "object") {
      return result.structuredContent;
    }
    if (Array.isArray(result.content)) {
      for (const item of result.content) {
        if (item && typeof item.text === "string" && item.text.trim()) {
          try {
            const parsed = JSON.parse(item.text);
            if (parsed && typeof parsed === "object") return parsed;
          } catch {
            // Try next content entry if any
          }
        }
      }
    }
    if (typeof result.status === "string") return result;
    return null;
  }

  function normalizeStatus(status) {
    if (status === "ok" || status === "ready") return "ok";
    if (status === "no_thread" || status === "no-thread") return "no_thread";
    if (status === "not_found") return "not_found";
    if (status === "empty" || status === "waiting") return "empty";
    return "error";
  }

  function computeActivitySignature(payload) {
    if (!payload || typeof payload !== "object") return "invalid";
    const status = normalizeStatus(payload.status);
    const turn = payload.turn && typeof payload.turn === "object" ? payload.turn : null;
    const session = payload.session && typeof payload.session === "object" ? payload.session : null;
    const activity = payload.activity && typeof payload.activity === "object" ? payload.activity : null;
    const models = Array.isArray(payload.models) ? payload.models : [];
    const warnings = Array.isArray(payload.warnings) ? payload.warnings : [];

    return JSON.stringify([
      status,
      typeof payload.threadId === "string" ? payload.threadId : null,
      typeof payload.model === "string" ? payload.model : null,
      typeof payload.provider === "string" ? payload.provider : null,
      isFiniteNumber(activity?.fileMtimeMs) ? activity.fileMtimeMs : null,
      isFiniteNumber(activity?.fileSize) ? activity.fileSize : null,
      isFiniteNumber(activity?.lastEventAtMs) ? activity.lastEventAtMs : null,
      typeof turn?.id === "string" ? turn.id : null,
      Boolean(turn?.inProgress),
      isFiniteNumber(turn?.durationMs) ? turn.durationMs : null,
      isFiniteNumber(turn?.outputTokens) ? turn.outputTokens : null,
      isFiniteNumber(turn?.inputTokens) ? turn.inputTokens : null,
      isFiniteNumber(turn?.reasoningOutputTokens) ? turn.reasoningOutputTokens : null,
      isFiniteNumber(session?.totalTokens) ? session.totalTokens : null,
      isFiniteNumber(session?.outputTokens) ? session.outputTokens : null,
      isFiniteNumber(session?.inputTokens) ? session.inputTokens : null,
      models.length,
      warnings.length,
    ]);
  }

  function createIdleSleepState(nowMs = 0) {
    return {
      sleeping: false,
      lastSignature: null,
      lastThreadId: null,
      lastActivityAtMs: isFiniteNumber(nowMs) ? nowMs : 0,
    };
  }

  function evaluateSleepTransition(
    state,
    payload,
    nowMs,
    {
      idleThresholdMs = IDLE_SLEEP_THRESHOLD_MS,
      activePollIntervalMs = POLL_INTERVAL_MS,
      sleepProbeIntervalMs = SLEEP_PROBE_INTERVAL_MS,
    } = {},
  ) {
    const current = state || createIdleSleepState(nowMs);
    const now = isFiniteNumber(nowMs) ? nowMs : current.lastActivityAtMs;
    const inProgress = Boolean(payload?.turn?.inProgress);
    const threadId = typeof payload?.threadId === "string" ? payload.threadId : null;
    const signature = computeActivitySignature(payload);

    if (current.lastSignature === null) {
      const wokeUp = current.sleeping && inProgress;
      const sleeping = wokeUp ? false : current.sleeping;
      return {
        nextState: {
          sleeping,
          lastSignature: signature,
          lastThreadId: threadId,
          lastActivityAtMs: now,
        },
        hasActivity: inProgress,
        wokeUp,
        enteredSleep: false,
        nextPollDelayMs: sleeping ? sleepProbeIntervalMs : activePollIntervalMs,
      };
    }

    const threadChanged = threadId !== current.lastThreadId;
    const signatureChanged = signature !== current.lastSignature;
    const hasActivity = inProgress || threadChanged || signatureChanged;

    if (hasActivity) {
      return {
        nextState: {
          sleeping: false,
          lastSignature: signature,
          lastThreadId: threadId,
          lastActivityAtMs: now,
        },
        hasActivity: true,
        wokeUp: current.sleeping,
        enteredSleep: false,
        nextPollDelayMs: activePollIntervalMs,
      };
    }

    const idleMs = Math.max(0, now - current.lastActivityAtMs);
    const shouldSleep = current.sleeping || idleMs >= idleThresholdMs;
    return {
      nextState: {
        sleeping: shouldSleep,
        lastSignature: signature,
        lastThreadId: threadId,
        lastActivityAtMs: current.lastActivityAtMs,
      },
      hasActivity: false,
      wokeUp: false,
      enteredSleep: !current.sleeping && shouldSleep,
      nextPollDelayMs: shouldSleep ? sleepProbeIntervalMs : activePollIntervalMs,
    };
  }

  function evaluateSleepErrorTransition(
    state,
    nowMs,
    {
      idleThresholdMs = IDLE_SLEEP_THRESHOLD_MS,
      activePollIntervalMs = POLL_INTERVAL_MS,
      sleepProbeIntervalMs = SLEEP_PROBE_INTERVAL_MS,
    } = {},
  ) {
    const current = state || createIdleSleepState(nowMs);
    const now = isFiniteNumber(nowMs) ? nowMs : current.lastActivityAtMs;
    const idleMs = Math.max(0, now - current.lastActivityAtMs);
    const shouldSleep = current.sleeping || idleMs >= idleThresholdMs;
    return {
      nextState: {
        ...current,
        sleeping: shouldSleep,
      },
      enteredSleep: !current.sleeping && shouldSleep,
      nextPollDelayMs: shouldSleep ? sleepProbeIntervalMs : activePollIntervalMs,
    };
  }

  function wakeFromSleep(state, nowMs) {
    const current = state || createIdleSleepState(nowMs);
    const now = isFiniteNumber(nowMs) ? nowMs : current.lastActivityAtMs;
    return {
      ...current,
      sleeping: false,
      lastActivityAtMs: now,
    };
  }

  function renderSleepBanner(sleeping) {
    const banner = el("sleep-banner");
    if (!banner) return;
    banner.hidden = !sleeping;
  }

  function renderWarnings(warnings) {
    const container = el("warnings");
    const list = el("warnings-list");
    if (!container || !list) return;
    list.textContent = "";
    const items = Array.isArray(warnings)
      ? warnings.filter(item => typeof item === "string" && item.trim())
      : [];
    if (items.length === 0) {
      container.hidden = true;
      return;
    }
    for (const text of items) {
      const li = document.createElement("li");
      li.textContent = text.trim();
      list.appendChild(li);
    }
    container.hidden = false;
  }

  function renderNotice(message) {
    const notice = el("notice");
    if (!notice) return;
    const text = typeof message === "string" ? message.trim() : "";
    notice.textContent = text;
    notice.hidden = !text;
  }

  function renderEmptyState(status, message) {
    const info = EMPTY_STATES[status] || EMPTY_STATES.error;
    const titleEl = el("empty-title");
    const descEl = el("empty-desc");
    if (titleEl) titleEl.textContent = info.title;
    if (descEl) {
      descEl.textContent = typeof message === "string" && message.trim()
        ? message.trim()
        : info.desc;
    }
    const emptyCard = el("empty-state");
    const content = el("content");
    if (emptyCard) emptyCard.hidden = false;
    if (content) content.hidden = true;
  }

  function renderSpeedCard(valueId, unitId, reasonId, tps, reason) {
    const formatted = formatTps(tps);
    const valueEl = el(valueId);
    const unitEl = el(unitId);
    const reasonEl = el(reasonId);
    if (formatted !== null) {
      if (valueEl) valueEl.textContent = formatted;
      if (unitEl) unitEl.hidden = false;
      if (reasonEl) {
        reasonEl.textContent = "";
        reasonEl.hidden = true;
      }
    } else {
      if (valueEl) valueEl.textContent = "—";
      if (unitEl) unitEl.hidden = true;
      if (reasonEl) {
        reasonEl.textContent = formatTpsReason(reason);
        reasonEl.hidden = false;
      }
    }
  }

  function renderCacheRate(rateId, barId, noteId, rate, note, fallbackNote) {
    const formatted = formatRate(rate);
    const rateEl = el(rateId);
    const barEl = el(barId);
    const noteEl = el(noteId);
    if (formatted) {
      if (rateEl) rateEl.textContent = formatted.text;
      if (barEl) barEl.style.width = formatted.widthPct;
    } else {
      if (rateEl) rateEl.textContent = "—";
      if (barEl) barEl.style.width = "0%";
    }
    if (noteEl) {
      noteEl.textContent = typeof note === "string" && note.trim() ? note.trim() : fallbackNote;
    }
  }

  function renderCacheWriteRow(rowId, valueId, value) {
    const row = el(rowId);
    const valueEl = el(valueId);
    const show = isFiniteNumber(value) && value > 0;
    if (row) row.hidden = !show;
    if (valueEl) valueEl.textContent = show ? formatInt(value) : "—";
  }

  function formatCachedSubNote(cachedTokens, providerStyle) {
    if (providerStyle === "anthropic_additive") {
      return isFiniteNumber(cachedTokens) && cachedTokens > 0
        ? `不含缓存 · 另计缓存读取 ${formatInt(cachedTokens)}`
        : "不含缓存（独立计入缓存读取/写入）";
    }
    if (providerStyle === "unknown") {
      return isFiniteNumber(cachedTokens) && cachedTokens > 0
        ? `缓存读取 ${formatInt(cachedTokens)}（口径未确认）`
        : "";
    }
    if (isFiniteNumber(cachedTokens) && cachedTokens > 0) {
      return `含缓存读取 ${formatInt(cachedTokens)}`;
    }
    return "";
  }

  function computeTotalTokens(data) {
    if (isFiniteNumber(data.totalTokens)) return data.totalTokens;
    if (isFiniteNumber(data.inputTokens) && isFiniteNumber(data.outputTokens)) {
      const isAdditive = data.providerStyle === "anthropic_additive";
      return data.inputTokens
        + (isAdditive && isFiniteNumber(data.cachedInputTokens) ? data.cachedInputTokens : 0)
        + (isAdditive && isFiniteNumber(data.cacheWriteInputTokens) ? data.cacheWriteInputTokens : 0)
        + data.outputTokens;
    }
    return null;
  }

  function renderCachedSubNote(noteId, cachedTokens, providerStyle) {
    const noteEl = el(noteId);
    if (!noteEl) return;
    const text = formatCachedSubNote(cachedTokens, providerStyle);
    noteEl.textContent = text;
    noteEl.hidden = !text;
  }

  function renderFooter(payload) {
    const modelEl = el("model-tag");
    const providerEl = el("provider-tag");
    const versionEl = el("version-tag");

    const model = typeof payload?.model === "string" ? payload.model.trim() : "";
    const provider = typeof payload?.provider === "string" ? payload.provider.trim() : "";

    if (modelEl) {
      modelEl.textContent = model;
      modelEl.title = model;
      modelEl.hidden = !model;
    }
    if (providerEl) {
      providerEl.textContent = provider;
      providerEl.title = provider;
      providerEl.hidden = !provider;
    }
    if (versionEl) {
      versionEl.textContent = formatVersion(payload?.version);
    }
  }

  function renderTurn(turn, sessionProviderStyle) {
    const data = turn && typeof turn === "object" ? turn : {};
    const providerStyle = data.providerStyle || sessionProviderStyle;

    const stateEl = el("turn-state");
    if (stateEl) {
      if (typeof data.inProgress === "boolean") {
        stateEl.textContent = data.inProgress ? "生成中" : "已完成";
        stateEl.classList.toggle("is-live", data.inProgress);
        stateEl.hidden = false;
      } else {
        stateEl.hidden = true;
      }
    }

    renderSpeedCard(
      "turn-overall-tps",
      "turn-overall-unit",
      "turn-overall-reason",
      data.overallTps,
      data.overallTpsReason,
    );
    renderSpeedCard(
      "turn-active-tps",
      "turn-active-unit",
      "turn-active-reason",
      data.activeTps,
      data.activeTpsReason,
    );

    const durationEl = el("turn-duration");
    const ttftEl = el("turn-ttft");
    if (durationEl) durationEl.textContent = formatDuration(data.durationMs);
    if (ttftEl) ttftEl.textContent = formatTtft(data.ttftMs);

    const waitNoteEl = el("turn-wait-note");
    if (waitNoteEl) {
      if (isFiniteNumber(data.nonModelDurationMs) && data.nonModelDurationMs > 0) {
        const waitText = formatDuration(data.nonModelDurationMs);
        const activeText = isFiniteNumber(data.activeDurationMs) && data.activeDurationMs >= 0
          ? `活跃 ${formatDuration(data.activeDurationMs)} · `
          : "";
        waitNoteEl.textContent = `${activeText}工具/压缩等待 ${waitText}`;
        waitNoteEl.hidden = false;
      } else {
        waitNoteEl.textContent = "";
        waitNoteEl.hidden = true;
      }
    }

    renderCacheRate(
      "turn-cache-rate",
      "turn-cache-bar",
      "turn-cache-note",
      data.cacheHitRate,
      data.cacheRateNote,
      "本轮按 token 加权",
    );

    const inputEl = el("turn-input");
    const outputEl = el("turn-output");
    const reasoningEl = el("turn-reasoning");
    if (inputEl) inputEl.textContent = formatInt(data.inputTokens);
    if (outputEl) outputEl.textContent = formatInt(data.outputTokens);
    if (reasoningEl) reasoningEl.textContent = formatInt(data.reasoningOutputTokens);

    renderCachedSubNote("turn-cached-note", data.cachedInputTokens, providerStyle);
    renderCacheWriteRow("turn-cache-write-row", "turn-cache-write", data.cacheWriteInputTokens);
  }

  function renderSession(session) {
    const data = session && typeof session === "object" ? session : {};
    const isAdditive = data.providerStyle === "anthropic_additive";

    const stylePill = el("session-style-pill");
    if (stylePill) {
      if (isAdditive) {
        stylePill.textContent = "含缓存写入口径";
        stylePill.hidden = false;
      } else {
        stylePill.textContent = "";
        stylePill.hidden = true;
      }
    }

    const computedTotal = computeTotalTokens(data);

    const totalEl = el("session-total");
    const totalUnitEl = el("session-total-unit");
    if (isFiniteNumber(computedTotal) && computedTotal >= 0) {
      if (totalEl) totalEl.textContent = formatInt(computedTotal);
      if (totalUnitEl) totalUnitEl.hidden = false;
    } else {
      if (totalEl) totalEl.textContent = "—";
      if (totalUnitEl) totalUnitEl.hidden = true;
    }

    renderCacheRate(
      "session-cache-rate",
      "session-cache-bar",
      "session-cache-note",
      data.cacheHitRate,
      data.cacheRateNote,
      "累计含每步重复发送的上下文",
    );

    const inputEl = el("session-input");
    const outputEl = el("session-output");
    const reasoningEl = el("session-reasoning");
    if (inputEl) inputEl.textContent = formatInt(data.inputTokens);
    if (outputEl) outputEl.textContent = formatInt(data.outputTokens);
    if (reasoningEl) reasoningEl.textContent = formatInt(data.reasoningOutputTokens);

    renderCachedSubNote("session-cached-note", data.cachedInputTokens, data.providerStyle);
    renderCacheWriteRow("session-cache-write-row", "session-cache-write", data.cacheWriteInputTokens);
  }

  function setModelsDetailsOpen(detailsEl, nextOpen) {
    if (!detailsEl || detailsEl.open === nextOpen) return;
    expectedProgrammaticModelsOpen = nextOpen;
    detailsEl.open = nextOpen;
  }

  function resetModelsSection({ preserveUserState = false } = {}) {
    if (!preserveUserState) {
      lastModelsThreadKey = undefined;
      modelsUserToggled = false;
      modelsAutoExpanded = false;
    }
    lastModelsSignature = "";
    const section = el("models-section");
    const listEl = el("models-list");
    if (section) {
      section.hidden = true;
      if (!preserveUserState) {
        setModelsDetailsOpen(section, false);
      }
    }
    if (listEl) listEl.textContent = "";
  }

  function createMetricRow(labelText, valueText, subText) {
    const row = document.createElement("div");
    row.className = "metric-row";

    const dt = document.createElement("dt");
    dt.className = "metric-term";

    const label = document.createElement("span");
    label.className = "metric-label";
    label.textContent = labelText;
    dt.appendChild(label);

    if (subText) {
      const sub = document.createElement("span");
      sub.className = "metric-sub";
      sub.textContent = subText;
      dt.appendChild(sub);
    }

    const dd = document.createElement("dd");
    dd.className = "metric-value";
    dd.textContent = valueText;

    row.appendChild(dt);
    row.appendChild(dd);
    return row;
  }

  function buildModelCard(item) {
    const article = document.createElement("article");
    article.className = "model-item";

    const modelName = typeof item.model === "string" && item.model.trim()
      ? item.model.trim()
      : "未知模型";
    const providerName = typeof item.provider === "string" ? item.provider.trim() : "";

    const header = document.createElement("div");
    header.className = "model-item-header";

    const identity = document.createElement("div");
    identity.className = "model-item-identity";

    const nameEl = document.createElement("span");
    nameEl.className = "model-item-name";
    nameEl.textContent = modelName;
    nameEl.title = modelName;
    identity.appendChild(nameEl);

    if (item.isCurrent === true) {
      const currentBadge = document.createElement("span");
      currentBadge.className = "model-current-badge";
      currentBadge.textContent = "当前";
      identity.appendChild(currentBadge);
    }

    const reqEl = document.createElement("span");
    reqEl.className = "model-item-requests";
    reqEl.textContent = isFiniteNumber(item.requests) && item.requests >= 0
      ? `${formatInt(item.requests)} 次`
      : "—";

    header.appendChild(identity);
    header.appendChild(reqEl);
    article.appendChild(header);

    if (providerName) {
      const providerEl = document.createElement("div");
      providerEl.className = "model-item-provider";
      providerEl.textContent = providerName;
      providerEl.title = providerName;
      article.appendChild(providerEl);
    }

    const summaryGrid = document.createElement("div");
    summaryGrid.className = "model-summary-grid";

    const totalStat = document.createElement("div");
    totalStat.className = "model-stat";

    const totalLabel = document.createElement("span");
    totalLabel.className = "model-stat-label";
    totalLabel.textContent = "累计处理量";

    const totalValRow = document.createElement("div");
    totalValRow.className = "model-stat-value-row";

    const computedTotal = computeTotalTokens(item);
    const hasTotal = isFiniteNumber(computedTotal) && computedTotal >= 0;

    const totalVal = document.createElement("span");
    totalVal.className = "model-stat-value";
    totalVal.textContent = hasTotal ? formatInt(computedTotal) : "—";
    totalValRow.appendChild(totalVal);

    if (hasTotal) {
      const totalUnit = document.createElement("span");
      totalUnit.className = "model-stat-unit";
      totalUnit.textContent = "tok";
      totalValRow.appendChild(totalUnit);
    }

    totalStat.appendChild(totalLabel);
    totalStat.appendChild(totalValRow);
    summaryGrid.appendChild(totalStat);

    const rateStat = document.createElement("div");
    rateStat.className = "model-stat";

    const rateLabel = document.createElement("span");
    rateLabel.className = "model-stat-label";
    rateLabel.textContent = "缓存命中率";

    const rateFormatted = formatRate(item.cacheHitRate);
    const rateVal = document.createElement("span");
    rateVal.className = "model-stat-value";
    rateVal.textContent = rateFormatted ? rateFormatted.text : "—";

    const meterTrack = document.createElement("div");
    meterTrack.className = "meter-track model-meter-track";
    meterTrack.setAttribute("aria-hidden", "true");

    const meterFill = document.createElement("div");
    meterFill.className = "meter-fill";
    meterFill.style.width = rateFormatted ? rateFormatted.widthPct : "0%";
    meterTrack.appendChild(meterFill);

    rateStat.appendChild(rateLabel);
    rateStat.appendChild(rateVal);
    rateStat.appendChild(meterTrack);
    summaryGrid.appendChild(rateStat);

    article.appendChild(summaryGrid);

    const metricsList = document.createElement("dl");
    metricsList.className = "metrics-list model-metrics-list";

    const inputSub = formatCachedSubNote(item.cachedInputTokens, item.providerStyle);
    metricsList.appendChild(createMetricRow("输入", formatInt(item.inputTokens), inputSub));
    metricsList.appendChild(createMetricRow("输出", formatInt(item.outputTokens), ""));
    metricsList.appendChild(createMetricRow("推理 token", formatInt(item.reasoningOutputTokens), ""));

    if (isFiniteNumber(item.cacheWriteInputTokens) && item.cacheWriteInputTokens > 0) {
      metricsList.appendChild(
        createMetricRow("缓存写入", formatInt(item.cacheWriteInputTokens), "新写入缓存"),
      );
    }

    article.appendChild(metricsList);
    return article;
  }

  function renderModels(models, threadId) {
    const section = el("models-section");
    const countEl = el("models-count");
    const listEl = el("models-list");
    if (!section || !countEl || !listEl) return;

    const threadKey = typeof threadId === "string" && threadId.trim() ? threadId.trim() : null;
    const isFirstRender = lastModelsThreadKey === undefined;
    const threadChanged = !isFirstRender && threadKey !== lastModelsThreadKey;
    if (threadChanged) {
      modelsUserToggled = false;
      modelsAutoExpanded = false;
      lastModelsSignature = "";
    }
    lastModelsThreadKey = threadKey;

    const items = Array.isArray(models)
      ? models.filter(item => item && typeof item === "object")
      : [];

    if (items.length === 0) {
      section.hidden = true;
      listEl.textContent = "";
      lastModelsSignature = "";
      if (threadChanged || isFirstRender) {
        setModelsDetailsOpen(section, false);
      }
      return;
    }

    section.hidden = false;
    countEl.textContent = `${intFmt.format(items.length)} 个模型`;

    if (!modelsUserToggled) {
      if (items.length > 1) {
        if (!modelsAutoExpanded) {
          setModelsDetailsOpen(section, true);
          modelsAutoExpanded = true;
        }
      } else if (threadChanged || isFirstRender) {
        setModelsDetailsOpen(section, false);
      }
    }

    const signature = JSON.stringify(items);
    if (signature === lastModelsSignature) return;
    lastModelsSignature = signature;

    const fragment = document.createDocumentFragment();
    for (const item of items) {
      fragment.appendChild(buildModelCard(item));
    }
    listEl.textContent = "";
    listEl.appendChild(fragment);
  }

  function render(result) {
    const payload = extractPayload(result);
    if (!payload) {
      hasRenderedOk = false;
      resetModelsSection({ preserveUserState: true });
      renderWarnings([]);
      renderNotice("");
      renderFooter(null);
      renderEmptyState("error", "收到的数据格式异常，稍后自动重试。");
      return null;
    }

    renderFooter(payload);
    renderWarnings(payload.warnings);

    const status = normalizeStatus(payload.status);
    if (status !== "ok") {
      hasRenderedOk = false;
      resetModelsSection({ preserveUserState: status === "error" });
      renderNotice("");
      renderEmptyState(status, payload.message);
      return payload;
    }

    hasRenderedOk = true;
    renderNotice(payload.message);

    const emptyCard = el("empty-state");
    const content = el("content");
    if (emptyCard) emptyCard.hidden = true;
    if (content) content.hidden = false;

    renderTurn(payload.turn, payload.session?.providerStyle ?? null);
    renderSession(payload.session);
    renderModels(payload.models, payload.threadId);
    return payload;
  }

  function applyHostContext(context) {
    if (context?.theme === "light" || context?.theme === "dark") {
      document.documentElement.dataset.theme = context.theme;
    } else if (context?.theme === "system" || context?.theme === null) {
      delete document.documentElement.dataset.theme;
    }
    const vars = context?.styles?.variables;
    if (vars && typeof vars === "object") {
      for (const [name, value] of Object.entries(vars)) {
        if (name.startsWith("--") && typeof value === "string") {
          document.documentElement.style.setProperty(name, value);
        }
      }
    }
  }

  function post(message) {
    window.parent.postMessage({ jsonrpc: "2.0", ...message }, targetOrigin);
  }

  function request(method, params) {
    return new Promise((resolve, reject) => {
      const id = ++requestId;
      const timeout = setTimeout(() => {
        pending.delete(id);
        reject(new Error("Request timed out"));
      }, REQUEST_TIMEOUT_MS);
      pending.set(id, { resolve, reject, timeout });
      post({ id, method, params });
    });
  }

  function scheduleRefresh(delay = sleepState.sleeping ? SLEEP_PROBE_INTERVAL_MS : POLL_INTERVAL_MS) {
    clearTimeout(timer);
    if (active && initialized && !document.hidden && !refreshing) {
      timer = setTimeout(refresh, delay);
    }
  }

  function wakeAndRefresh({ onlyIfSleeping = false } = {}) {
    if (!active || !initialized) return;
    if (onlyIfSleeping && !sleepState.sleeping) return;
    sleepState = wakeFromSleep(sleepState, Date.now());
    renderSleepBanner(false);
    if (!document.hidden) {
      scheduleRefresh(0);
    }
  }

  async function refresh() {
    refreshing = true;
    clearTimeout(timer);
    let nextDelay = sleepState.sleeping ? SLEEP_PROBE_INTERVAL_MS : POLL_INTERVAL_MS;
    try {
      const result = await request("tools/call", { name: "conversation_usage", arguments: {} });
      if (active) {
        const payload = render(result);
        const transition = evaluateSleepTransition(sleepState, payload, Date.now());
        sleepState = transition.nextState;
        renderSleepBanner(sleepState.sleeping);
        nextDelay = transition.nextPollDelayMs;
      }
    } catch {
      if (active) {
        if (hasRenderedOk) {
          renderNotice("刷新遇到波动，稍后自动重试。");
        } else {
          renderEmptyState("error", "刷新失败，稍后自动重试。");
        }
        const transition = evaluateSleepErrorTransition(sleepState, Date.now());
        sleepState = transition.nextState;
        renderSleepBanner(sleepState.sleeping);
        nextDelay = transition.nextPollDelayMs;
      }
    } finally {
      refreshing = false;
      scheduleRefresh(nextDelay);
    }
  }

  const modelsSectionEl = el("models-section");
  if (modelsSectionEl) {
    modelsSectionEl.addEventListener("toggle", () => {
      if (
        expectedProgrammaticModelsOpen !== null
        && modelsSectionEl.open === expectedProgrammaticModelsOpen
      ) {
        expectedProgrammaticModelsOpen = null;
        return;
      }
      expectedProgrammaticModelsOpen = null;
      modelsUserToggled = true;
    });
  }

  const sleepBannerEl = el("sleep-banner");
  if (sleepBannerEl) {
    sleepBannerEl.addEventListener("click", () => {
      if (window.__CODEX_USAGE_PREVIEW__ === true) {
        sleepState = wakeFromSleep(sleepState, Date.now());
        renderSleepBanner(false);
        return;
      }
      wakeAndRefresh();
    });
  }

  window.__codexUsagePanel = {
    version: PANEL_VERSION,
    render,
    applyHostContext,
    extractPayload,
    setSleepState(isSleeping) {
      sleepState = {
        ...sleepState,
        sleeping: Boolean(isSleeping),
        lastActivityAtMs: Date.now(),
      };
      renderSleepBanner(sleepState.sleeping);
    },
    sleepPolicy: {
      POLL_INTERVAL_MS,
      IDLE_SLEEP_THRESHOLD_MS,
      SLEEP_PROBE_INTERVAL_MS,
      computeActivitySignature,
      createIdleSleepState,
      evaluateSleepTransition,
      evaluateSleepErrorTransition,
      wakeFromSleep,
    },
  };

  if (window.__CODEX_USAGE_PREVIEW__ === true) {
    return;
  }

  window.addEventListener("message", event => {
    const message = event.data;
    if (
      event.source !== window.parent ||
      message?.jsonrpc !== "2.0" ||
      (targetOrigin !== "*" && event.origin !== targetOrigin)
    ) {
      return;
    }

    const response = pending.get(message.id);
    if (response && ("result" in message || "error" in message)) {
      pending.delete(message.id);
      clearTimeout(response.timeout);
      if (event.origin && event.origin !== "null") targetOrigin = event.origin;
      if (message.error) response.reject(new Error(message.error.message || "RPC error"));
      else response.resolve(message.result);
      return;
    }

    if (message.method === "ui/notifications/tool-result" && active) {
      const payload = render(message.params);
      const transition = evaluateSleepTransition(sleepState, payload, Date.now());
      sleepState = transition.nextState;
      renderSleepBanner(sleepState.sleeping);
      if (transition.wokeUp && !refreshing && !document.hidden) {
        scheduleRefresh(transition.nextPollDelayMs);
      }
    }
    if (message.method === "ui/notifications/host-context-changed") {
      applyHostContext(message.params);
    }
    if (message.method === "ui/resource-teardown") {
      active = false;
      clearTimeout(timer);
      post({ id: message.id, result: {} });
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearTimeout(timer);
    } else {
      wakeAndRefresh();
    }
  });

  window.addEventListener("focus", () => {
    wakeAndRefresh({ onlyIfSleeping: true });
  });

  async function initialize() {
    renderFooter({ version: PANEL_VERSION });
    try {
      const response = await request("ui/initialize", {
        appInfo: { name: "codex-usage-panel", version: PANEL_VERSION },
        appCapabilities: {},
        protocolVersion: "2026-01-26",
      });
      applyHostContext(response?.hostContext);
      post({ method: "ui/notifications/initialized" });
      initialized = true;
      sleepState = createIdleSleepState(Date.now());
      scheduleRefresh(0);
    } catch {
      renderEmptyState("error", "无法连接面板宿主，请关闭后重新打开。");
    }
  }

  initialize();
})();
