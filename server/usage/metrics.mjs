export const METRICS_VERSION = "0.4.2";

const NON_MODEL_ITEM_TYPES = new Set([
  "commandexecution",
  "contextcompaction",
  "filechange",
  "imageview",
]);

const TURN_CACHE_NOTE = "本轮按 token 加权";
const SESSION_CACHE_NOTE = "累计含每步重复发送的上下文";

function isSafeCounter(value) {
  return Number.isSafeInteger(value) && value >= 0;
}

function isPositiveFinite(value) {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

function parseIsoTimestampMs(value) {
  if (typeof value !== "string" || !value) return null;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function round1(value) {
  return Math.round(value * 10) / 10;
}

function round4(value) {
  return Math.round(value * 10000) / 10000;
}

export function isNonModelItemType(type) {
  return typeof type === "string" && NON_MODEL_ITEM_TYPES.has(type.toLowerCase());
}

/**
 * Compute union duration (in milliseconds) of valid positive intervals,
 * optionally clipped to [clipStartMs, clipEndMs].
 */
export function mergeIntervalDuration(intervals, clipStartMs = null, clipEndMs = null) {
  if (!Array.isArray(intervals) || intervals.length === 0) return 0;
  const clipped = [];
  const hasStartBound = clipStartMs != null && Number.isFinite(clipStartMs);
  const hasEndBound = clipEndMs != null && Number.isFinite(clipEndMs);

  for (const item of intervals) {
    if (!Array.isArray(item) || item.length < 2) continue;
    const rawStart = item[0];
    const rawEnd = item[1];
    if (!isSafeCounter(rawStart) || !isSafeCounter(rawEnd) || rawEnd <= rawStart) continue;
    const start = hasStartBound ? Math.max(rawStart, clipStartMs) : rawStart;
    const end = hasEndBound ? Math.min(rawEnd, clipEndMs) : rawEnd;
    if (end > start) {
      clipped.push([start, end]);
    }
  }

  if (clipped.length === 0) return 0;
  clipped.sort((a, b) => a[0] - b[0] || a[1] - b[1]);

  let total = 0;
  let currentStart = clipped[0][0];
  let currentEnd = clipped[0][1];

  for (let i = 1; i < clipped.length; i += 1) {
    const [start, end] = clipped[i];
    if (start <= currentEnd) {
      if (end > currentEnd) currentEnd = end;
    } else {
      total += currentEnd - currentStart;
      currentStart = start;
      currentEnd = end;
    }
  }
  total += currentEnd - currentStart;
  return total;
}

/**
 * Compute tokens per second with strict anti-spike guards.
 */
export function computeTps(outputTokens, durationMs, ttftMs = null) {
  if (durationMs == null || !Number.isFinite(durationMs)) {
    return { tps: null, reason: "missing_timing" };
  }
  if (durationMs < 1000) {
    return { tps: null, reason: "too_short" };
  }
  if (ttftMs != null && Number.isFinite(ttftMs) && ttftMs > 0 && durationMs < ttftMs) {
    return { tps: null, reason: "below_ttft" };
  }
  if (outputTokens == null || !Number.isFinite(outputTokens) || outputTokens <= 0) {
    return { tps: null, reason: "no_output" };
  }
  return {
    tps: round1((outputTokens * 1000) / durationMs),
    reason: "ok",
  };
}

function parseUsageBlock(raw) {
  if (!raw || typeof raw !== "object") return null;
  if (!isSafeCounter(raw.input_tokens) || !isSafeCounter(raw.output_tokens)) {
    return null;
  }

  let invalidCache = false;
  let cachedInputTokens = null;
  if (raw.cached_input_tokens !== undefined && raw.cached_input_tokens !== null) {
    if (isSafeCounter(raw.cached_input_tokens)) {
      cachedInputTokens = raw.cached_input_tokens;
    } else {
      invalidCache = true;
    }
  }

  let cacheWriteInputTokens = 0;
  if (raw.cache_write_input_tokens !== undefined && raw.cache_write_input_tokens !== null) {
    if (isSafeCounter(raw.cache_write_input_tokens)) {
      cacheWriteInputTokens = raw.cache_write_input_tokens;
    } else {
      invalidCache = true;
      cacheWriteInputTokens = null;
    }
  }

  let reasoningOutputTokens = null;
  if (raw.reasoning_output_tokens !== undefined && raw.reasoning_output_tokens !== null) {
    if (isSafeCounter(raw.reasoning_output_tokens)) {
      reasoningOutputTokens = raw.reasoning_output_tokens;
    }
  }

  let totalTokens = null;
  if (raw.total_tokens !== undefined && raw.total_tokens !== null && isSafeCounter(raw.total_tokens)) {
    totalTokens = raw.total_tokens;
  }

  return {
    inputTokens: raw.input_tokens,
    cachedInputTokens,
    cacheWriteInputTokens,
    outputTokens: raw.output_tokens,
    reasoningOutputTokens,
    totalTokens,
    invalidCache,
  };
}

function subtractUsageBlock(current, baseline) {
  if (!current || !baseline) return null;
  if (current.inputTokens < baseline.inputTokens || current.outputTokens < baseline.outputTokens) {
    return null;
  }

  const invalidCache = Boolean(current.invalidCache || baseline.invalidCache);
  let cachedInputTokens = null;
  if (current.cachedInputTokens != null && baseline.cachedInputTokens != null) {
    if (current.cachedInputTokens < baseline.cachedInputTokens) return null;
    cachedInputTokens = current.cachedInputTokens - baseline.cachedInputTokens;
  } else if (current.cachedInputTokens != null && baseline.cachedInputTokens == null) {
    cachedInputTokens = current.cachedInputTokens;
  }

  let cacheWriteInputTokens = 0;
  if (current.cacheWriteInputTokens != null && baseline.cacheWriteInputTokens != null) {
    if (current.cacheWriteInputTokens < baseline.cacheWriteInputTokens) return null;
    cacheWriteInputTokens = current.cacheWriteInputTokens - baseline.cacheWriteInputTokens;
  } else if (current.cacheWriteInputTokens == null) {
    cacheWriteInputTokens = null;
  }

  let reasoningOutputTokens = null;
  if (current.reasoningOutputTokens != null && baseline.reasoningOutputTokens != null) {
    if (current.reasoningOutputTokens >= baseline.reasoningOutputTokens) {
      reasoningOutputTokens = current.reasoningOutputTokens - baseline.reasoningOutputTokens;
    }
  } else if (current.reasoningOutputTokens != null && baseline.reasoningOutputTokens == null) {
    reasoningOutputTokens = current.reasoningOutputTokens;
  }

  let totalTokens = null;
  if (current.totalTokens != null && baseline.totalTokens != null && current.totalTokens >= baseline.totalTokens) {
    totalTokens = current.totalTokens - baseline.totalTokens;
  }

  return {
    inputTokens: current.inputTokens - baseline.inputTokens,
    cachedInputTokens,
    cacheWriteInputTokens,
    outputTokens: current.outputTokens - baseline.outputTokens,
    reasoningOutputTokens,
    totalTokens,
    invalidCache,
  };
}

export function computeCacheMetrics(usage, providerHint = null) {
  if (!usage) {
    return { cacheHitRate: null, providerStyle: null, warning: null };
  }
  if (usage.invalidCache) {
    return {
      cacheHitRate: null,
      providerStyle: "unknown",
      warning: "检测到非法的缓存 token 计数，已跳过缓存命中率计算。",
    };
  }
  if (usage.cachedInputTokens == null || usage.cacheWriteInputTokens == null) {
    return {
      cacheHitRate: null,
      providerStyle: "unknown",
      warning: null,
    };
  }

  const input = usage.inputTokens;
  const cached = usage.cachedInputTokens;
  const cacheWrite = usage.cacheWriteInputTokens;
  const output = usage.outputTokens;
  const total = usage.totalTokens;

  const isAnthropicProvider = typeof providerHint === "string" && /anthropic|claude/i.test(providerHint);
  const matchesAdditiveTotal =
    total != null &&
    (cached > 0 || cacheWrite > 0) &&
    total === input + cached + cacheWrite + output;
  const matchesInclusiveTotal = total != null && total === input + output;

  const isAnthropicAdditive =
    (cacheWrite > 0 && (cached > input || cached + cacheWrite > input || isAnthropicProvider || matchesAdditiveTotal)) ||
    (isAnthropicProvider && !matchesInclusiveTotal) ||
    (cached > input && (isAnthropicProvider || matchesAdditiveTotal));

  if (isAnthropicAdditive) {
    const denom = input + cached + cacheWrite;
    const rate = denom > 0 ? round4(cached / denom) : null;
    if (rate != null && (rate < 0 || rate > 1 || !Number.isFinite(rate))) {
      return {
        cacheHitRate: null,
        providerStyle: "unknown",
        warning: "Anthropic 缓存命中率超出合理范围，已隐藏异常值。",
      };
    }
    return {
      cacheHitRate: rate,
      providerStyle: "anthropic_additive",
      warning: null,
    };
  }

  const isOpenAiInclusive =
    cached <= input && (cacheWrite === 0 || cached + cacheWrite <= input);

  if (isOpenAiInclusive) {
    const rate = input > 0 ? round4(cached / input) : null;
    if (rate != null && (rate < 0 || rate > 1 || !Number.isFinite(rate))) {
      return {
        cacheHitRate: null,
        providerStyle: "unknown",
        warning: "缓存命中率超出合理范围，已隐藏异常值。",
      };
    }
    return {
      cacheHitRate: rate,
      providerStyle: "openai_inclusive",
      warning: null,
    };
  }

  return {
    cacheHitRate: null,
    providerStyle: "unknown",
    warning: "缓存读取 token 大于输入 token 且无法确认计费口径，已隐藏缓存命中率。",
  };
}

function resolveTotalTokens(usage, providerStyle) {
  if (!usage) return null;
  if (usage.totalTokens != null) return usage.totalTokens;
  if (providerStyle === "anthropic_additive" && usage.cachedInputTokens != null && usage.cacheWriteInputTokens != null) {
    return usage.inputTokens + usage.cachedInputTokens + usage.cacheWriteInputTokens + usage.outputTokens;
  }
  return usage.inputTokens + usage.outputTokens;
}

export function createEmptyTurn() {
  return {
    id: null,
    inProgress: false,
    durationMs: null,
    activeDurationMs: null,
    nonModelDurationMs: null,
    ttftMs: null,
    overallTps: null,
    overallTpsReason: "missing_timing",
    activeTps: null,
    activeTpsReason: "missing_timing",
    inputTokens: null,
    cachedInputTokens: null,
    cacheWriteInputTokens: null,
    outputTokens: null,
    reasoningOutputTokens: null,
    totalTokens: null,
    cacheHitRate: null,
    cacheRateNote: TURN_CACHE_NOTE,
    providerStyle: null,
  };
}

export function createEmptySession() {
  return {
    inputTokens: null,
    cachedInputTokens: null,
    cacheWriteInputTokens: null,
    outputTokens: null,
    reasoningOutputTokens: null,
    totalTokens: null,
    cacheHitRate: null,
    cacheRateNote: SESSION_CACHE_NOTE,
    providerStyle: null,
  };
}

export function createUsageEnvelope({
  version = METRICS_VERSION,
  status = "empty",
  message = null,
  threadId = null,
  model = null,
  provider = null,
  turn = createEmptyTurn(),
  session = createEmptySession(),
  models = [],
  warnings = [],
  activity = null,
} = {}) {
  return {
    version,
    status,
    message,
    threadId,
    model,
    provider,
    turn,
    session,
    models,
    warnings,
    activity: activity ?? {
      fileMtimeMs: null,
      fileSize: null,
      lastEventAtMs: null,
    },
  };
}

export class ConversationMetrics {
  #threadUsage = null;
  #modelThreadBaseline = null;
  #legacyUsage = null;
  #model = null;
  #provider = null;
  #turns = new Map();
  #models = new Map();
  #currentTurnId = null;
  #warnings = new Set();
  #lastEventAtMs = null;

  #recordEventTime(ms) {
    if (typeof ms === "number" && Number.isFinite(ms) && ms > 0) {
      const truncated = Math.trunc(ms);
      if (this.#lastEventAtMs == null || truncated > this.#lastEventAtMs) {
        this.#lastEventAtMs = truncated;
      }
    }
  }

  #getOrCreateTurn(turnId) {
    if (!turnId || typeof turnId !== "string") return null;
    let turn = this.#turns.get(turnId);
    if (!turn) {
      turn = {
        id: turnId,
        model: null,
        provider: null,
        hasTaskStarted: false,
        inProgress: false,
        completed: false,
        aborted: false,
        startedAtSec: null,
        startedAtTimestampMs: null,
        completedAtSec: null,
        completedAtTimestampMs: null,
        completedDurationMs: null,
        ttftMs: null,
        turnUsage: null,
        modelTurnBaseline: null,
        legacyBaseline: null,
        legacyTurnUsage: null,
        nonModelIntervals: [],
      };
      this.#turns.set(turnId, turn);
    }
    return turn;
  }

  #recordModelUsage(modelKey, recordProvider, usage) {
    let entry = this.#models.get(modelKey);
    if (!entry) {
      entry = {
        model: modelKey,
        provider: recordProvider,
        requests: 0,
        inputTokens: 0,
        cachedInputTokens: 0,
        hasCachedInputTokens: false,
        missingCachedInputTokens: false,
        cacheWriteInputTokens: 0,
        hasInvalidCacheWrite: false,
        outputTokens: 0,
        reasoningOutputTokens: 0,
        hasReasoningOutputTokens: false,
        totalTokens: 0,
        allHaveTotalTokens: true,
        invalidCache: false,
      };
      this.#models.set(modelKey, entry);
    } else if (!entry.provider && recordProvider) {
      entry.provider = recordProvider;
    }

    entry.requests += 1;
    entry.inputTokens += usage.inputTokens;
    entry.outputTokens += usage.outputTokens;
    if (usage.invalidCache) {
      entry.invalidCache = true;
    }

    if (usage.cachedInputTokens != null) {
      entry.cachedInputTokens += usage.cachedInputTokens;
      entry.hasCachedInputTokens = true;
    } else {
      entry.missingCachedInputTokens = true;
    }

    if (usage.cacheWriteInputTokens != null) {
      entry.cacheWriteInputTokens += usage.cacheWriteInputTokens;
    } else {
      entry.hasInvalidCacheWrite = true;
    }

    if (usage.reasoningOutputTokens != null) {
      entry.reasoningOutputTokens += usage.reasoningOutputTokens;
      entry.hasReasoningOutputTokens = true;
    }

    if (usage.totalTokens != null) {
      entry.totalTokens += usage.totalTokens;
    } else {
      entry.allHaveTotalTokens = false;
    }
  }

  setMetadata({ model = null, provider = null } = {}) {
    if (!this.#model && typeof model === "string" && model) {
      this.#model = model;
    }
    if (!this.#provider && typeof provider === "string" && provider) {
      this.#provider = provider;
    }
  }

  append(record, threadId = null) {
    if (!record || typeof record !== "object") return;
    const payload = record.payload;
    if (!payload || typeof payload !== "object") return;

    const normalizedThreadId = typeof threadId === "string" ? threadId.toLowerCase() : null;

    if (record.type === "session_meta") {
      this.#recordEventTime(parseIsoTimestampMs(record.timestamp));
      if (typeof payload.model_provider === "string" && payload.model_provider) {
        this.#provider = payload.model_provider;
      }
      const provenanceModel = payload.base_instructions?.provenance?.model;
      if (!this.#model && typeof provenanceModel === "string" && provenanceModel) {
        this.#model = provenanceModel;
      }
      return;
    }

    if (record.type === "turn_context") {
      this.#recordEventTime(parseIsoTimestampMs(record.timestamp));
      if (typeof payload.model === "string" && payload.model) {
        this.#model = payload.model;
        const turnId = typeof payload.turn_id === "string" && payload.turn_id ? payload.turn_id : this.#currentTurnId;
        if (turnId) {
          const turn = this.#getOrCreateTurn(turnId);
          turn.model = payload.model;
        }
      }
      return;
    }

    if (record.type === "token_usage_record") {
      const recordThreadId = typeof payload.thread_id === "string" ? payload.thread_id.toLowerCase() : null;
      if (normalizedThreadId && recordThreadId && recordThreadId !== normalizedThreadId) {
        return;
      }

      this.#recordEventTime(parseIsoTimestampMs(record.timestamp));

      if (typeof payload.model === "string" && payload.model) {
        this.#model = payload.model;
      }

      const recordProvider =
        typeof payload.model_provider === "string" && payload.model_provider
          ? payload.model_provider
          : (typeof payload.provider === "string" && payload.provider ? payload.provider : null);

      const prevThreadBaseline = this.#modelThreadBaseline;
      const threadUsage = parseUsageBlock(payload.thread_token_usage);
      if (threadUsage) {
        this.#threadUsage = threadUsage;
      }

      const explicitTurnId = typeof payload.turn_id === "string" && payload.turn_id ? payload.turn_id : null;
      const turnId = explicitTurnId ?? this.#currentTurnId;
      const singleUsage = parseUsageBlock(payload.usage);
      const parsedTurnUsage = parseUsageBlock(payload.turn_token_usage);
      let turn = null;
      let prevTurnBaseline = null;

      if (turnId) {
        turn = this.#getOrCreateTurn(turnId);
        if (
          !this.#currentTurnId ||
          (explicitTurnId && explicitTurnId !== this.#currentTurnId && !turn.completed && !turn.aborted)
        ) {
          this.#currentTurnId = turnId;
        }
        if (typeof payload.model === "string" && payload.model) {
          turn.model = payload.model;
        }
        if (recordProvider) {
          turn.provider = recordProvider;
        }
        prevTurnBaseline = turn.modelTurnBaseline;
        if (parsedTurnUsage) {
          turn.turnUsage = parsedTurnUsage;
        } else if (!turn.turnUsage && singleUsage) {
          turn.turnUsage = singleUsage;
        }
      }

      let requestUsage = singleUsage;
      if (requestUsage) {
        if (turn && parsedTurnUsage && (!prevTurnBaseline || subtractUsageBlock(parsedTurnUsage, prevTurnBaseline) != null)) {
          turn.modelTurnBaseline = parsedTurnUsage;
        }
        if (threadUsage && (!prevThreadBaseline || subtractUsageBlock(threadUsage, prevThreadBaseline) != null)) {
          this.#modelThreadBaseline = threadUsage;
        }
      } else if (turn && parsedTurnUsage) {
        if (prevTurnBaseline) {
          const delta = subtractUsageBlock(parsedTurnUsage, prevTurnBaseline);
          if (delta) {
            requestUsage = delta;
            turn.modelTurnBaseline = parsedTurnUsage;
            if (threadUsage && (!prevThreadBaseline || subtractUsageBlock(threadUsage, prevThreadBaseline) != null)) {
              this.#modelThreadBaseline = threadUsage;
            }
          } else {
            this.#warnings.add("检测到累计 token 计数回退或乱序，已跳过部分按模型增量统计。");
          }
        } else {
          requestUsage = parsedTurnUsage;
          turn.modelTurnBaseline = parsedTurnUsage;
          if (threadUsage && (!prevThreadBaseline || subtractUsageBlock(threadUsage, prevThreadBaseline) != null)) {
            this.#modelThreadBaseline = threadUsage;
          }
        }
      } else if (threadUsage) {
        if (prevThreadBaseline) {
          const delta = subtractUsageBlock(threadUsage, prevThreadBaseline);
          if (delta) {
            requestUsage = delta;
            this.#modelThreadBaseline = threadUsage;
          } else {
            this.#warnings.add("检测到累计 token 计数回退或乱序，已跳过部分按模型增量统计。");
          }
        } else {
          requestUsage = threadUsage;
          this.#modelThreadBaseline = threadUsage;
        }
      }

      if (requestUsage) {
        const modelKey =
          typeof payload.model === "string" && payload.model
            ? payload.model
            : (this.#model || "unknown");
        this.#recordModelUsage(modelKey, recordProvider, requestUsage);
      }
      return;
    }

    if (record.type !== "event_msg") return;

    if (payload.type === "task_started") {
      const turnId = typeof payload.turn_id === "string" && payload.turn_id ? payload.turn_id : null;
      if (!turnId) return;
      const turn = this.#getOrCreateTurn(turnId);
      this.#currentTurnId = turnId;
      turn.hasTaskStarted = true;
      if (!turn.completed) {
        turn.inProgress = true;
      }
      if (isPositiveFinite(payload.started_at)) {
        turn.startedAtSec = payload.started_at;
      }
      const tsMs = parseIsoTimestampMs(record.timestamp);
      if (tsMs != null) {
        turn.startedAtTimestampMs = tsMs;
      }
      this.#recordEventTime(tsMs ?? (isPositiveFinite(payload.started_at) ? payload.started_at * 1000 : null));
      if (turn.legacyBaseline == null) {
        turn.legacyBaseline = this.#legacyUsage ? { ...this.#legacyUsage } : {
          inputTokens: 0,
          cachedInputTokens: 0,
          cacheWriteInputTokens: 0,
          outputTokens: 0,
          reasoningOutputTokens: 0,
          totalTokens: 0,
          invalidCache: false,
        };
      }
      return;
    }

    if (payload.type === "task_complete") {
      const turnId = typeof payload.turn_id === "string" && payload.turn_id ? payload.turn_id : this.#currentTurnId;
      if (!turnId) return;
      const turn = this.#getOrCreateTurn(turnId);
      this.#currentTurnId = turnId;
      turn.completed = true;
      turn.inProgress = false;

      if (payload.duration_ms !== undefined && payload.duration_ms !== null) {
        if (isSafeCounter(payload.duration_ms)) {
          turn.completedDurationMs = payload.duration_ms;
        } else {
          this.#warnings.add("检测到非法的 task_complete.duration_ms，已忽略该时长。");
        }
      }
      if (turn.startedAtSec == null && isPositiveFinite(payload.started_at)) {
        turn.startedAtSec = payload.started_at;
      }
      if (isPositiveFinite(payload.completed_at)) {
        turn.completedAtSec = payload.completed_at;
      }
      const tsMs = parseIsoTimestampMs(record.timestamp);
      if (tsMs != null) {
        turn.completedAtTimestampMs = tsMs;
      }
      this.#recordEventTime(tsMs ?? (isPositiveFinite(payload.completed_at) ? payload.completed_at * 1000 : null));
      if (isSafeCounter(payload.time_to_first_token_ms)) {
        turn.ttftMs = payload.time_to_first_token_ms;
      }
      return;
    }

    if (payload.type === "turn_aborted") {
      const turnId = typeof payload.turn_id === "string" && payload.turn_id ? payload.turn_id : this.#currentTurnId;
      if (!turnId) return;
      const turn = this.#getOrCreateTurn(turnId);
      turn.inProgress = false;
      turn.aborted = true;
      const tsMs = parseIsoTimestampMs(record.timestamp);
      if (tsMs != null && turn.completedAtTimestampMs == null) {
        turn.completedAtTimestampMs = tsMs;
      }
      this.#recordEventTime(tsMs);
      return;
    }

    if (payload.type === "token_count") {
      const usage = parseUsageBlock(payload.info?.total_token_usage);
      if (!usage) return;
      this.#recordEventTime(parseIsoTimestampMs(record.timestamp));
      this.#legacyUsage = usage;
      if (this.#currentTurnId) {
        const turn = this.#turns.get(this.#currentTurnId);
        if (turn?.legacyBaseline) {
          const delta = subtractUsageBlock(usage, turn.legacyBaseline);
          if (delta) {
            turn.legacyTurnUsage = delta;
          }
        }
      }
      return;
    }

    if (payload.type === "item_completed") {
      const itemType = payload.item?.type;
      if (!isNonModelItemType(itemType)) return;

      const turnId = typeof payload.turn_id === "string" && payload.turn_id ? payload.turn_id : null;
      if (!turnId) return;

      const startMs = payload.started_at_ms;
      const endMs = payload.completed_at_ms;
      if (!isSafeCounter(startMs) || !isSafeCounter(endMs) || endMs <= startMs) return;

      const turn = this.#getOrCreateTurn(turnId);
      turn.nonModelIntervals.push([startMs, endMs]);
      this.#recordEventTime(endMs);
    }
  }

  /**
   * Merge backup turn timing / non-model wait intervals from thread_history_1.sqlite
   * ONLY when the rollout is missing timing for the current turn.
   */
  applyHistoryFallback(historyTurn) {
    if (!historyTurn || typeof historyTurn !== "object") return false;
    const turnId = typeof historyTurn.turnId === "string" && historyTurn.turnId ? historyTurn.turnId : this.#currentTurnId;
    if (!turnId) return false;

    const existing = this.#turns.get(turnId);
    const hasRolloutTiming = Boolean(
      existing &&
      (existing.completedDurationMs != null ||
        existing.startedAtSec != null ||
        existing.startedAtTimestampMs != null),
    );
    if (hasRolloutTiming) return false;

    const turn = this.#getOrCreateTurn(turnId);
    if (!this.#currentTurnId) {
      this.#currentTurnId = turnId;
    }

    let applied = false;
    if (isSafeCounter(historyTurn.durationMs)) {
      turn.completedDurationMs = historyTurn.durationMs;
      turn.completed = true;
      turn.inProgress = false;
      applied = true;
    }
    if (turn.startedAtSec == null && isPositiveFinite(historyTurn.startedAt)) {
      turn.startedAtSec = historyTurn.startedAt;
      turn.hasTaskStarted = true;
      applied = true;
    }
    if (turn.completedAtSec == null && isPositiveFinite(historyTurn.completedAt)) {
      turn.completedAtSec = historyTurn.completedAt;
      turn.completed = true;
      turn.inProgress = false;
      applied = true;
    }
    if (historyTurn.status === "inProgress" && !turn.completed) {
      turn.inProgress = true;
    }
    if (Array.isArray(historyTurn.nonModelIntervals) && turn.nonModelIntervals.length === 0) {
      for (const pair of historyTurn.nonModelIntervals) {
        if (Array.isArray(pair) && pair.length >= 2 && isSafeCounter(pair[0]) && isSafeCounter(pair[1]) && pair[1] > pair[0]) {
          turn.nonModelIntervals.push([pair[0], pair[1]]);
          applied = true;
        }
      }
    }
    if (applied) {
      if (isPositiveFinite(historyTurn.completedAt)) {
        this.#recordEventTime(historyTurn.completedAt * 1000);
      } else if (isPositiveFinite(historyTurn.startedAt)) {
        this.#recordEventTime(historyTurn.startedAt * 1000);
      }
      this.#warnings.add("部分轮次计时来自 thread_history_1.sqlite 备份记录。");
    }
    return applied;
  }

  get currentTurnId() {
    return this.#currentTurnId;
  }

  hasTimingForCurrentTurn() {
    if (!this.#currentTurnId) return false;
    const turn = this.#turns.get(this.#currentTurnId);
    if (!turn) return false;
    return (
      turn.completedDurationMs != null ||
      turn.startedAtSec != null ||
      turn.startedAtTimestampMs != null
    );
  }

  snapshot({
    threadId = null,
    version = METRICS_VERSION,
    nowMs = Date.now(),
    message = null,
    extraWarnings = [],
    fileMtimeMs = null,
    fileSize = null,
  } = {}) {
    const warnings = new Set(this.#warnings);
    for (const warning of extraWarnings) {
      if (typeof warning === "string" && warning) warnings.add(warning);
    }

    const sessionUsage = this.#threadUsage ?? this.#legacyUsage;
    const turnState = this.#currentTurnId ? this.#turns.get(this.#currentTurnId) : null;
    const turnUsage = turnState?.turnUsage ?? turnState?.legacyTurnUsage ?? null;

    const models = [];
    for (const entry of this.#models.values()) {
      const provider = entry.provider ?? this.#provider;
      const modelUsage = {
        inputTokens: entry.inputTokens,
        cachedInputTokens:
          entry.invalidCache || entry.missingCachedInputTokens || !entry.hasCachedInputTokens
            ? null
            : entry.cachedInputTokens,
        cacheWriteInputTokens:
          entry.invalidCache || entry.hasInvalidCacheWrite
            ? null
            : entry.cacheWriteInputTokens,
        outputTokens: entry.outputTokens,
        reasoningOutputTokens: entry.hasReasoningOutputTokens ? entry.reasoningOutputTokens : null,
        totalTokens: entry.allHaveTotalTokens ? entry.totalTokens : null,
        invalidCache: entry.invalidCache,
      };
      const providerHint = [provider, entry.model].filter(Boolean).join(" ") || null;
      const modelCache = computeCacheMetrics(modelUsage, providerHint);
      if (modelCache.warning) warnings.add(modelCache.warning);
      const totalTokens = resolveTotalTokens(modelUsage, modelCache.providerStyle);

      models.push({
        model: entry.model,
        provider,
        requests: entry.requests,
        inputTokens: modelUsage.inputTokens,
        cachedInputTokens: modelUsage.cachedInputTokens,
        cacheWriteInputTokens: modelUsage.cacheWriteInputTokens,
        outputTokens: modelUsage.outputTokens,
        reasoningOutputTokens: modelUsage.reasoningOutputTokens,
        totalTokens,
        cacheHitRate: modelCache.cacheHitRate,
        providerStyle: modelCache.providerStyle,
        isCurrent: Boolean(this.#model && entry.model === this.#model),
      });
    }

    models.sort((a, b) => {
      const diff = (b.totalTokens ?? 0) - (a.totalTokens ?? 0);
      if (diff !== 0) return diff;
      if (a.isCurrent !== b.isCurrent) return a.isCurrent ? -1 : 1;
      return b.requests - a.requests || a.model.localeCompare(b.model);
    });

    const hasUsage = sessionUsage !== null || turnUsage !== null || models.length > 0;

    // Session cache metrics
    const hasOpenAiModel = models.some(m => m.providerStyle === "openai_inclusive");
    const hasAnthropicModel = models.some(m => m.providerStyle === "anthropic_additive");
    const isMixedStyleSession = models.length > 1 && hasOpenAiModel && hasAnthropicModel;

    let sessionCache;
    let sessionTotalTokens = null;

    if (!sessionUsage) {
      sessionCache = { cacheHitRate: null, providerStyle: null, warning: null };
    } else if (isMixedStyleSession) {
      if (sessionUsage.invalidCache) {
        sessionCache = {
          cacheHitRate: null,
          providerStyle: "unknown",
          warning: "检测到非法的缓存 token 计数，已跳过缓存命中率计算。",
        };
      } else {
        let validCached = 0;
        let validEffectiveInput = 0;
        for (const m of models) {
          if (m.providerStyle === "openai_inclusive" && m.cachedInputTokens != null) {
            validCached += m.cachedInputTokens;
            validEffectiveInput += m.inputTokens;
          } else if (
            m.providerStyle === "anthropic_additive" &&
            m.cachedInputTokens != null &&
            m.cacheWriteInputTokens != null
          ) {
            validCached += m.cachedInputTokens;
            validEffectiveInput += m.inputTokens + m.cachedInputTokens + m.cacheWriteInputTokens;
          }
        }
        const rate = validEffectiveInput > 0 ? round4(validCached / validEffectiveInput) : null;
        if (rate != null && (rate < 0 || rate > 1 || !Number.isFinite(rate))) {
          sessionCache = {
            cacheHitRate: null,
            providerStyle: "unknown",
            warning: "缓存命中率超出合理范围，已隐藏异常值。",
          };
        } else {
          sessionCache = {
            cacheHitRate: rate,
            providerStyle: "unknown",
            warning: null,
          };
        }
      }
      if (sessionUsage.totalTokens != null) {
        sessionTotalTokens = sessionUsage.totalTokens;
      } else {
        let anthropicAdditiveExtra = 0;
        for (const m of models) {
          if (
            m.providerStyle === "anthropic_additive" &&
            m.cachedInputTokens != null &&
            m.cacheWriteInputTokens != null
          ) {
            anthropicAdditiveExtra += m.cachedInputTokens + m.cacheWriteInputTokens;
          }
        }
        sessionTotalTokens = sessionUsage.inputTokens + sessionUsage.outputTokens + anthropicAdditiveExtra;
      }
    } else {
      let sessionProviderHint;
      if (models.length === 1) {
        const onlyModel = models[0];
        const modelName = onlyModel.model !== "unknown" ? onlyModel.model : this.#model;
        sessionProviderHint = [onlyModel.provider ?? this.#provider, modelName].filter(Boolean).join(" ") || null;
      } else if (models.length > 1) {
        const targetStyle = hasAnthropicModel
          ? "anthropic_additive"
          : (hasOpenAiModel ? "openai_inclusive" : null);
        const hintParts = [this.#provider];
        if (targetStyle) {
          for (const m of models) {
            if (m.providerStyle !== targetStyle) continue;
            if (m.provider) hintParts.push(m.provider);
            if (m.model && m.model !== "unknown") hintParts.push(m.model);
          }
        } else if (this.#model) {
          hintParts.push(this.#model);
        }
        sessionProviderHint = hintParts.filter(Boolean).join(" ") || null;
      } else {
        sessionProviderHint = [this.#provider, this.#model].filter(Boolean).join(" ") || null;
      }
      sessionCache = computeCacheMetrics(sessionUsage, sessionProviderHint);
      sessionTotalTokens = resolveTotalTokens(sessionUsage, sessionCache.providerStyle);
    }

    if (sessionCache.warning) warnings.add(sessionCache.warning);

    const session = sessionUsage
      ? {
          inputTokens: sessionUsage.inputTokens,
          cachedInputTokens: sessionUsage.cachedInputTokens,
          cacheWriteInputTokens: sessionUsage.cacheWriteInputTokens,
          outputTokens: sessionUsage.outputTokens,
          reasoningOutputTokens: sessionUsage.reasoningOutputTokens,
          totalTokens: sessionTotalTokens,
          cacheHitRate: sessionCache.cacheHitRate,
          cacheRateNote: SESSION_CACHE_NOTE,
          providerStyle: sessionCache.providerStyle,
        }
      : createEmptySession();

    // Turn timing & dual-metric speed
    let durationMs = null;
    let clipStartMs = null;
    let clipEndMs = null;
    const inProgress = Boolean(turnState && turnState.inProgress && !turnState.completed);

    if (turnState) {
      if (turnState.completed) {
        if (turnState.completedDurationMs != null) {
          durationMs = turnState.completedDurationMs;
        } else if (
          turnState.startedAtSec != null &&
          turnState.completedAtSec != null &&
          turnState.completedAtSec >= turnState.startedAtSec
        ) {
          durationMs = Math.trunc((turnState.completedAtSec - turnState.startedAtSec) * 1000);
        } else if (
          turnState.startedAtTimestampMs != null &&
          turnState.completedAtTimestampMs != null &&
          turnState.completedAtTimestampMs > turnState.startedAtTimestampMs
        ) {
          durationMs = Math.trunc(turnState.completedAtTimestampMs - turnState.startedAtTimestampMs);
        }

        if (
          turnState.startedAtTimestampMs != null &&
          (turnState.startedAtSec == null ||
            Math.abs(turnState.startedAtTimestampMs - turnState.startedAtSec * 1000) <= 5000)
        ) {
          clipStartMs = turnState.startedAtTimestampMs;
        } else if (turnState.startedAtSec != null) {
          clipStartMs = Math.trunc(turnState.startedAtSec * 1000);
        } else if (turnState.completedAtTimestampMs != null && durationMs != null) {
          clipStartMs = turnState.completedAtTimestampMs - durationMs;
        }

        if (
          turnState.completedAtTimestampMs != null &&
          (clipStartMs == null || turnState.completedAtTimestampMs > clipStartMs)
        ) {
          clipEndMs = turnState.completedAtTimestampMs;
        } else if (clipStartMs != null && durationMs != null) {
          clipEndMs = clipStartMs + durationMs;
        } else if (turnState.completedAtSec != null) {
          clipEndMs = Math.trunc(turnState.completedAtSec * 1000);
        }
      } else if (inProgress) {
        const startMs =
          turnState.startedAtSec != null
            ? Math.trunc(turnState.startedAtSec * 1000)
            : turnState.startedAtTimestampMs;
        if (startMs != null && Number.isFinite(nowMs) && nowMs > startMs) {
          durationMs = Math.trunc(nowMs - startMs);
          clipStartMs = startMs;
          clipEndMs = Math.trunc(nowMs);
        }
      } else if (
        turnState.startedAtTimestampMs != null &&
        turnState.completedAtTimestampMs != null &&
        turnState.completedAtTimestampMs > turnState.startedAtTimestampMs
      ) {
        durationMs = Math.trunc(turnState.completedAtTimestampMs - turnState.startedAtTimestampMs);
        clipStartMs = turnState.startedAtTimestampMs;
        clipEndMs = turnState.completedAtTimestampMs;
      }
    }

    let nonModelDurationMs = null;
    let activeDurationMs = null;
    if (durationMs != null) {
      const unionMs = mergeIntervalDuration(
        turnState?.nonModelIntervals ?? [],
        clipStartMs,
        clipEndMs,
      );
      nonModelDurationMs = Math.min(durationMs, unionMs);
      activeDurationMs = Math.max(0, durationMs - nonModelDurationMs);
    }

    const ttftMs = turnState?.ttftMs ?? null;
    const turnOutputTokens = turnUsage?.outputTokens ?? null;
    const overall = computeTps(turnOutputTokens, durationMs, ttftMs);
    const active = computeTps(turnOutputTokens, activeDurationMs, ttftMs);

    const turnProvider = turnState?.provider ?? this.#provider;
    const turnModel = turnState?.model ?? this.#model;
    const turnProviderHint = [turnProvider, turnModel].filter(Boolean).join(" ") || null;
    const turnCache = computeCacheMetrics(turnUsage, turnProviderHint);
    if (turnCache.warning) warnings.add(turnCache.warning);

    // If session had no providerStyle yet, inherit from turnCache if available
    if (session.providerStyle == null && turnCache.providerStyle != null) {
      session.providerStyle = turnCache.providerStyle;
    }

    const turn = {
      id: turnState?.id ?? null,
      inProgress,
      durationMs,
      activeDurationMs,
      nonModelDurationMs,
      ttftMs,
      overallTps: overall.tps,
      overallTpsReason: overall.reason,
      activeTps: active.tps,
      activeTpsReason: active.reason,
      inputTokens: turnUsage?.inputTokens ?? null,
      cachedInputTokens: turnUsage?.cachedInputTokens ?? null,
      cacheWriteInputTokens: turnUsage?.cacheWriteInputTokens ?? null,
      outputTokens: turnOutputTokens,
      reasoningOutputTokens: turnUsage?.reasoningOutputTokens ?? null,
      totalTokens: resolveTotalTokens(turnUsage, turnCache.providerStyle),
      cacheHitRate: turnCache.cacheHitRate,
      cacheRateNote: TURN_CACHE_NOTE,
      providerStyle: turnCache.providerStyle,
    };

    return createUsageEnvelope({
      version,
      status: hasUsage ? "ok" : "empty",
      message,
      threadId: typeof threadId === "string" ? threadId.toLowerCase() : null,
      model: this.#model,
      provider: this.#provider,
      turn,
      session,
      models,
      warnings: [...warnings],
      activity: {
        fileMtimeMs: typeof fileMtimeMs === "number" && Number.isFinite(fileMtimeMs) ? Math.trunc(fileMtimeMs) : null,
        fileSize: isSafeCounter(fileSize) ? fileSize : null,
        lastEventAtMs: this.#lastEventAtMs,
      },
    });
  }
}
