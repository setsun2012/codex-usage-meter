import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { access, cp, mkdtemp, mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import {
  ConversationMetrics,
  computeCacheMetrics,
  computeTps,
  mergeIntervalDuration,
} from "../server/usage/metrics.mjs";
import {
  clearSessionCache,
  conversationUsage,
  readRolloutFile,
} from "../server/usage/sessions.mjs";
import {
  RESOURCE_URI,
  TOOL_NAME,
  createMcpHandler,
  loadPanelHtml,
} from "../server/index.mjs";

const REPO_ROOT = fileURLToPath(new URL("../", import.meta.url));
const FIXTURE_PATH = join(REPO_ROOT, "fixtures", "sample-rollout.jsonl");
const SAMPLE_THREAD_ID = "00000000-0000-4000-8000-000000000001";

test("fixture replay matches verified dual-metric numbers and cache rates", async () => {
  const raw = await readFile(FIXTURE_PATH, "utf8");
  const records = raw
    .trim()
    .split(/\r?\n/)
    .map(line => JSON.parse(line));

  // Verify fixture includes >= 27 zero-duration Reasoning/AgentMessage items and all 4 non-model wait types
  const zeroDistractions = records.filter(
    r =>
      r.type === "event_msg" &&
      r.payload?.type === "item_completed" &&
      (r.payload.item?.type === "Reasoning" || r.payload.item?.type === "AgentMessage") &&
      r.payload.started_at_ms === r.payload.completed_at_ms,
  );
  assert.ok(zeroDistractions.length >= 27, `Expected >= 27 zero-duration distractions, got ${zeroDistractions.length}`);

  const nonModelTypes = new Set(
    records
      .filter(r => r.type === "event_msg" && r.payload?.type === "item_completed")
      .map(r => r.payload.item?.type),
  );
  for (const requiredType of ["CommandExecution", "ContextCompaction", "FileChange", "ImageView"]) {
    assert.ok(nonModelTypes.has(requiredType), `Fixture missing non-model item type ${requiredType}`);
  }

  // Mid-replay after Turn 1 completes
  const metricsTurn1 = new ConversationMetrics();
  for (const rec of records.slice(0, 6)) {
    metricsTurn1.append(rec, SAMPLE_THREAD_ID);
  }
  const snap1 = metricsTurn1.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snap1.status, "ok");
  assert.equal(snap1.turn.id, "turn-0001");
  assert.equal(snap1.turn.outputTokens, 46794);
  assert.equal(snap1.turn.durationMs, 2673449);
  assert.equal(snap1.turn.ttftMs, 10414);
  assert.equal(snap1.turn.inputTokens, 10618583);
  assert.equal(snap1.turn.cachedInputTokens, 9233701);
  assert.equal(snap1.turn.reasoningOutputTokens, 9321);
  assert.equal(snap1.turn.cacheHitRate, 0.8696);

  // Full streaming replay via readRolloutFile
  const result = await readRolloutFile(FIXTURE_PATH, { threadId: SAMPLE_THREAD_ID });
  assert.equal(result.version, "0.4.0");
  assert.equal(result.status, "ok");
  assert.equal(result.threadId, SAMPLE_THREAD_ID);
  assert.equal(result.model, "gpt-5.4");
  assert.equal(result.provider, "openai");

  assert.equal(result.turn.id, "turn-0002");
  assert.equal(result.turn.inProgress, false);
  assert.equal(result.turn.durationMs, 3147478);
  assert.equal(result.turn.nonModelDurationMs, 1097818);
  assert.equal(result.turn.activeDurationMs, 2049660);
  assert.equal(result.turn.ttftMs, 72289);
  assert.equal(result.turn.overallTps, 20.5);
  assert.notEqual(result.turn.overallTps, 1277.8);
  assert.equal(result.turn.overallTpsReason, "ok");
  assert.equal(result.turn.activeTps, 31.4);
  assert.equal(result.turn.activeTpsReason, "ok");

  assert.equal(result.turn.inputTokens, 10656105);
  assert.equal(result.turn.cachedInputTokens, 8195442);
  assert.equal(result.turn.cacheWriteInputTokens, 0);
  assert.equal(result.turn.outputTokens, 64399);
  assert.equal(result.turn.reasoningOutputTokens, 12759);
  assert.equal(result.turn.totalTokens, 10720504);
  assert.equal(result.turn.cacheHitRate, 0.7691);
  assert.equal(result.turn.cacheRateNote, "本轮按 token 加权");

  assert.equal(result.session.inputTokens, 21274688);
  assert.equal(result.session.cachedInputTokens, 17429143);
  assert.equal(result.session.cacheWriteInputTokens, 0);
  assert.equal(result.session.outputTokens, 111193);
  assert.equal(result.session.reasoningOutputTokens, 22080);
  assert.equal(result.session.totalTokens, 21385881);
  assert.equal(result.session.cacheHitRate, 0.8192);
  assert.equal(result.session.cacheRateNote, "累计含每步重复发送的上下文");
  assert.equal(result.session.providerStyle, "openai_inclusive");
  assert.deepEqual(result.models, [
    {
      model: "gpt-5.4",
      provider: "openai",
      requests: 2,
      inputTokens: 21274688,
      cachedInputTokens: 17429143,
      cacheWriteInputTokens: 0,
      outputTokens: 111193,
      reasoningOutputTokens: 22080,
      totalTokens: 21385881,
      cacheHitRate: 0.8192,
      providerStyle: "openai_inclusive",
      isCurrent: true,
    },
  ]);
  assert.deepEqual(result.warnings, []);
});

test("multi-model session splits per-model usage, respects thread_id filter, and preserves provider/model", () => {
  const metrics = new ConversationMetrics();
  metrics.append({
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "keyruo" },
  }, SAMPLE_THREAD_ID);

  // Turn 1: gpt-6.3-astra (2 requests, OpenAI inclusive style)
  metrics.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "turn-m1", started_at: 1767170000 },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "turn-m1",
      model: "gpt-6.3-astra",
      usage: {
        input_tokens: 10000,
        cached_input_tokens: 8000,
        cache_write_input_tokens: 0,
        output_tokens: 500,
        reasoning_output_tokens: 100,
        total_tokens: 10500,
      },
      turn_token_usage: {
        input_tokens: 10000,
        cached_input_tokens: 8000,
        cache_write_input_tokens: 0,
        output_tokens: 500,
        reasoning_output_tokens: 100,
        total_tokens: 10500,
      },
      thread_token_usage: {
        input_tokens: 10000,
        cached_input_tokens: 8000,
        cache_write_input_tokens: 0,
        output_tokens: 500,
        reasoning_output_tokens: 100,
        total_tokens: 10500,
      },
    },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "turn-m1",
      model: "gpt-6.3-astra",
      usage: {
        input_tokens: 20000,
        cached_input_tokens: 16000,
        cache_write_input_tokens: 0,
        output_tokens: 1000,
        reasoning_output_tokens: 200,
        total_tokens: 21000,
      },
      turn_token_usage: {
        input_tokens: 30000,
        cached_input_tokens: 24000,
        cache_write_input_tokens: 0,
        output_tokens: 1500,
        reasoning_output_tokens: 300,
        total_tokens: 31500,
      },
      thread_token_usage: {
        input_tokens: 30000,
        cached_input_tokens: 24000,
        cache_write_input_tokens: 0,
        output_tokens: 1500,
        reasoning_output_tokens: 300,
        total_tokens: 31500,
      },
    },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "turn-m1", duration_ms: 15000, time_to_first_token_ms: 1000 },
  }, SAMPLE_THREAD_ID);

  // Unrelated thread record must be ignored
  metrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: "00000000-0000-4000-8000-000000000099",
      turn_id: "turn-other",
      model: "subagent-ignored-model",
      usage: {
        input_tokens: 99999,
        cached_input_tokens: 50000,
        cache_write_input_tokens: 0,
        output_tokens: 9999,
        reasoning_output_tokens: 1000,
        total_tokens: 109998,
      },
      turn_token_usage: {
        input_tokens: 99999,
        cached_input_tokens: 50000,
        cache_write_input_tokens: 0,
        output_tokens: 9999,
        reasoning_output_tokens: 1000,
        total_tokens: 109998,
      },
      thread_token_usage: {
        input_tokens: 99999,
        cached_input_tokens: 50000,
        cache_write_input_tokens: 0,
        output_tokens: 9999,
        reasoning_output_tokens: 1000,
        total_tokens: 109998,
      },
    },
  }, SAMPLE_THREAD_ID);

  // Turn 2: switch to claude-sonnet-4 (1 request, Anthropic additive style, lower totalTokens than gpt-6.3-astra)
  metrics.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "turn-m2", started_at: 1767170100 },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "turn-m2",
      model: "claude-sonnet-4",
      usage: {
        input_tokens: 1000,
        cached_input_tokens: 3000,
        cache_write_input_tokens: 1000,
        output_tokens: 400,
        reasoning_output_tokens: 80,
        total_tokens: 5400,
      },
      turn_token_usage: {
        input_tokens: 1000,
        cached_input_tokens: 3000,
        cache_write_input_tokens: 1000,
        output_tokens: 400,
        reasoning_output_tokens: 80,
        total_tokens: 5400,
      },
      thread_token_usage: {
        input_tokens: 31000,
        cached_input_tokens: 27000,
        cache_write_input_tokens: 1000,
        output_tokens: 1900,
        reasoning_output_tokens: 380,
        total_tokens: 36900,
      },
    },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "turn-m2", duration_ms: 8000, time_to_first_token_ms: 900 },
  }, SAMPLE_THREAD_ID);

  const snap = metrics.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snap.version, "0.4.0");
  assert.equal(snap.status, "ok");
  assert.equal(snap.provider, "keyruo");
  assert.equal(snap.model, "claude-sonnet-4");

  assert.equal(snap.models.length, 2);
  assert.ok(snap.models[0].totalTokens > snap.models[1].totalTokens);

  assert.deepEqual(snap.models[0], {
    model: "gpt-6.3-astra",
    provider: "keyruo",
    requests: 2,
    inputTokens: 30000,
    cachedInputTokens: 24000,
    cacheWriteInputTokens: 0,
    outputTokens: 1500,
    reasoningOutputTokens: 300,
    totalTokens: 31500,
    cacheHitRate: 0.8,
    providerStyle: "openai_inclusive",
    isCurrent: false,
  });

  assert.deepEqual(snap.models[1], {
    model: "claude-sonnet-4",
    provider: "keyruo",
    requests: 1,
    inputTokens: 1000,
    cachedInputTokens: 3000,
    cacheWriteInputTokens: 1000,
    outputTokens: 400,
    reasoningOutputTokens: 80,
    totalTokens: 5400,
    cacheHitRate: 0.6,
    providerStyle: "anthropic_additive",
    isCurrent: true,
  });

  const sumBy = key => snap.models.reduce((acc, item) => acc + item[key], 0);
  assert.equal(sumBy("requests"), 3);
  assert.equal(sumBy("inputTokens"), snap.session.inputTokens);
  assert.equal(sumBy("outputTokens"), snap.session.outputTokens);
  assert.equal(sumBy("reasoningOutputTokens"), snap.session.reasoningOutputTokens);
  assert.equal(sumBy("totalTokens"), snap.session.totalTokens);
});

test("legacy token_count returns models: [] safely and missing payload.model falls back to current model or unknown", () => {
  // Legacy token_count only (no token_usage_record)
  const legacyMetrics = new ConversationMetrics();
  legacyMetrics.append({
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "openai" },
  }, SAMPLE_THREAD_ID);
  legacyMetrics.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "turn-legacy", started_at: 1767170000 },
  }, SAMPLE_THREAD_ID);
  legacyMetrics.append({
    type: "event_msg",
    payload: {
      type: "token_count",
      info: {
        total_token_usage: {
          input_tokens: 4000,
          cached_input_tokens: 2000,
          output_tokens: 400,
          reasoning_output_tokens: 50,
          total_tokens: 4400,
        },
      },
    },
  }, SAMPLE_THREAD_ID);
  legacyMetrics.append({
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "turn-legacy", duration_ms: 5000 },
  }, SAMPLE_THREAD_ID);

  const legacySnap = legacyMetrics.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(legacySnap.status, "ok");
  assert.equal(legacySnap.session.outputTokens, 400);
  assert.deepEqual(legacySnap.models, []);

  // Missing payload.model falls back to current this.#model (from turn_context)
  const fallbackModelMetrics = new ConversationMetrics();
  fallbackModelMetrics.append({
    type: "turn_context",
    payload: { turn_id: "turn-fb", model: "gpt-5.4" },
  }, SAMPLE_THREAD_ID);
  fallbackModelMetrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "turn-fb",
      usage: { input_tokens: 2000, cached_input_tokens: 1000, output_tokens: 200, total_tokens: 2200 },
      turn_token_usage: { input_tokens: 2000, cached_input_tokens: 1000, output_tokens: 200, total_tokens: 2200 },
      thread_token_usage: { input_tokens: 2000, cached_input_tokens: 1000, output_tokens: 200, total_tokens: 2200 },
    },
  }, SAMPLE_THREAD_ID);
  const fbSnap = fallbackModelMetrics.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(fbSnap.models.length, 1);
  assert.equal(fbSnap.models[0].model, "gpt-5.4");
  assert.equal(fbSnap.models[0].isCurrent, true);

  // Missing payload.model and no prior model falls back to "unknown"
  const unknownModelMetrics = new ConversationMetrics();
  unknownModelMetrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "turn-unk",
      usage: { input_tokens: 1000, cached_input_tokens: 500, output_tokens: 100, total_tokens: 1100 },
      turn_token_usage: { input_tokens: 1000, cached_input_tokens: 500, output_tokens: 100, total_tokens: 1100 },
      thread_token_usage: { input_tokens: 1000, cached_input_tokens: 500, output_tokens: 100, total_tokens: 1100 },
    },
  }, SAMPLE_THREAD_ID);
  const unkSnap = unknownModelMetrics.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(unkSnap.models.length, 1);
  assert.equal(unkSnap.models[0].model, "unknown");
  assert.equal(unkSnap.models[0].isCurrent, false);
});

test("anti-spike guards reject too_short, below_ttft, active too_short, and no_output", () => {
  // durationMs < 1000 -> too_short
  assert.deepEqual(computeTps(500, 999, null), { tps: null, reason: "too_short" });
  assert.deepEqual(computeTps(500, 0, null), { tps: null, reason: "too_short" });

  // durationMs < ttftMs -> below_ttft
  assert.deepEqual(computeTps(500, 5000, 7500), { tps: null, reason: "below_ttft" });

  // outputTokens null or <= 0 -> no_output
  assert.deepEqual(computeTps(0, 5000, 1000), { tps: null, reason: "no_output" });
  assert.deepEqual(computeTps(null, 5000, 1000), { tps: null, reason: "no_output" });

  // End-to-end: durationMs < 1000
  const mShort = new ConversationMetrics();
  mShort.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "t-short", started_at: 1767170000 },
  }, SAMPLE_THREAD_ID);
  mShort.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-short",
      turn_token_usage: { input_tokens: 1000, cached_input_tokens: 500, output_tokens: 300, total_tokens: 1300 },
      thread_token_usage: { input_tokens: 1000, cached_input_tokens: 500, output_tokens: 300, total_tokens: 1300 },
    },
  }, SAMPLE_THREAD_ID);
  mShort.append({
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "t-short", duration_ms: 850, time_to_first_token_ms: 200 },
  }, SAMPLE_THREAD_ID);
  const snapShort = mShort.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snapShort.turn.overallTps, null);
  assert.equal(snapShort.turn.overallTpsReason, "too_short");
  assert.equal(snapShort.turn.activeTps, null);
  assert.equal(snapShort.turn.activeTpsReason, "too_short");

  // End-to-end: durationMs < ttftMs
  const mBelowTtft = new ConversationMetrics();
  mBelowTtft.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "t-ttft", started_at: 1767170000 },
  }, SAMPLE_THREAD_ID);
  mBelowTtft.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-ttft",
      turn_token_usage: { input_tokens: 1000, cached_input_tokens: 500, output_tokens: 300, total_tokens: 1300 },
      thread_token_usage: { input_tokens: 1000, cached_input_tokens: 500, output_tokens: 300, total_tokens: 1300 },
    },
  }, SAMPLE_THREAD_ID);
  mBelowTtft.append({
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "t-ttft", duration_ms: 4000, time_to_first_token_ms: 6000 },
  }, SAMPLE_THREAD_ID);
  const snapTtft = mBelowTtft.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snapTtft.turn.overallTps, null);
  assert.equal(snapTtft.turn.overallTpsReason, "below_ttft");
  assert.equal(snapTtft.turn.activeTps, null);
  assert.equal(snapTtft.turn.activeTpsReason, "below_ttft");

  // End-to-end: activeDurationMs < 1000 while overall durationMs >= 1000
  const mActiveShort = new ConversationMetrics();
  mActiveShort.append({
    timestamp: "2025-12-31T08:33:20.000Z",
    type: "event_msg",
    payload: { type: "task_started", turn_id: "t-active-short", started_at: 1767170000 },
  }, SAMPLE_THREAD_ID);
  mActiveShort.append({
    type: "event_msg",
    payload: {
      type: "item_completed",
      turn_id: "t-active-short",
      item: { type: "CommandExecution", id: "cmd-long" },
      started_at_ms: 1767170000100,
      completed_at_ms: 1767170009500,
    },
  }, SAMPLE_THREAD_ID);
  mActiveShort.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-active-short",
      turn_token_usage: { input_tokens: 2000, cached_input_tokens: 1000, output_tokens: 200, total_tokens: 2200 },
      thread_token_usage: { input_tokens: 2000, cached_input_tokens: 1000, output_tokens: 200, total_tokens: 2200 },
    },
  }, SAMPLE_THREAD_ID);
  mActiveShort.append({
    timestamp: "2025-12-31T08:33:30.000Z",
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "t-active-short", duration_ms: 10000, time_to_first_token_ms: 500 },
  }, SAMPLE_THREAD_ID);
  const snapActiveShort = mActiveShort.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snapActiveShort.turn.durationMs, 10000);
  assert.equal(snapActiveShort.turn.nonModelDurationMs, 9400);
  assert.equal(snapActiveShort.turn.activeDurationMs, 600);
  assert.equal(snapActiveShort.turn.overallTps, 20);
  assert.equal(snapActiveShort.turn.overallTpsReason, "ok");
  assert.equal(snapActiveShort.turn.activeTps, null);
  assert.equal(snapActiveShort.turn.activeTpsReason, "too_short");
});

test("in-progress turn uses nowMs safely and missing task_started returns missing_timing", () => {
  // In-progress with task_started and no task_complete
  const mInProgress = new ConversationMetrics();
  mInProgress.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "t-live", started_at: 1767170000 },
  }, SAMPLE_THREAD_ID);
  mInProgress.append({
    type: "event_msg",
    payload: {
      type: "item_completed",
      turn_id: "t-live",
      item: { type: "FileChange", id: "fc-live" },
      started_at_ms: 1767170001000,
      completed_at_ms: 1767170003000,
    },
  }, SAMPLE_THREAD_ID);
  mInProgress.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-live",
      turn_token_usage: { input_tokens: 5000, cached_input_tokens: 2500, output_tokens: 400, total_tokens: 5400 },
      thread_token_usage: { input_tokens: 5000, cached_input_tokens: 2500, output_tokens: 400, total_tokens: 5400 },
    },
  }, SAMPLE_THREAD_ID);

  const nowMs = 1767170000 * 1000 + 10000;
  const liveSnap = mInProgress.snapshot({ threadId: SAMPLE_THREAD_ID, nowMs });
  assert.equal(liveSnap.turn.inProgress, true);
  assert.equal(liveSnap.turn.durationMs, 10000);
  assert.equal(liveSnap.turn.nonModelDurationMs, 2000);
  assert.equal(liveSnap.turn.activeDurationMs, 8000);
  assert.equal(liveSnap.turn.overallTps, 40);
  assert.equal(liveSnap.turn.overallTpsReason, "ok");
  assert.equal(liveSnap.turn.activeTps, 50);
  assert.equal(liveSnap.turn.activeTpsReason, "ok");

  // Non-positive nowMs - started_at * 1000 -> missing_timing
  const badClockSnap = mInProgress.snapshot({ threadId: SAMPLE_THREAD_ID, nowMs: 1767170000 * 1000 - 500 });
  assert.equal(badClockSnap.turn.durationMs, null);
  assert.equal(badClockSnap.turn.overallTps, null);
  assert.equal(badClockSnap.turn.overallTpsReason, "missing_timing");
  assert.equal(badClockSnap.turn.activeTps, null);
  assert.equal(badClockSnap.turn.activeTpsReason, "missing_timing");

  // Missing task_started AND missing task_complete -> missing_timing
  const mNoStart = new ConversationMetrics();
  mNoStart.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-orphan",
      turn_token_usage: { input_tokens: 3000, cached_input_tokens: 1500, output_tokens: 300, total_tokens: 3300 },
      thread_token_usage: { input_tokens: 3000, cached_input_tokens: 1500, output_tokens: 300, total_tokens: 3300 },
    },
  }, SAMPLE_THREAD_ID);
  const noStartSnap = mNoStart.snapshot({ threadId: SAMPLE_THREAD_ID, nowMs });
  assert.equal(noStartSnap.turn.durationMs, null);
  assert.equal(noStartSnap.turn.overallTps, null);
  assert.equal(noStartSnap.turn.overallTpsReason, "missing_timing");
  assert.equal(noStartSnap.turn.activeTps, null);
  assert.equal(noStartSnap.turn.activeTpsReason, "missing_timing");
});

test("Anthropic additive cache_write_input_tokens and invalid cache counters are handled safely", () => {
  // Anthropic style: cache_write_input_tokens > 0 and cached > input
  const mAnthropic = new ConversationMetrics();
  mAnthropic.append({
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "anthropic" },
  }, SAMPLE_THREAD_ID);
  mAnthropic.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "t-anth", started_at: 1767170000 },
  }, SAMPLE_THREAD_ID);
  mAnthropic.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-anth",
      model: "claude-sonnet-4-6",
      turn_token_usage: {
        input_tokens: 1000,
        cached_input_tokens: 8000,
        cache_write_input_tokens: 1000,
        output_tokens: 500,
        reasoning_output_tokens: 120,
        total_tokens: 10500,
      },
      thread_token_usage: {
        input_tokens: 2000,
        cached_input_tokens: 16000,
        cache_write_input_tokens: 2000,
        output_tokens: 1000,
        reasoning_output_tokens: 240,
        total_tokens: 21000,
      },
    },
  }, SAMPLE_THREAD_ID);
  mAnthropic.append({
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "t-anth", duration_ms: 10000, time_to_first_token_ms: 1000 },
  }, SAMPLE_THREAD_ID);

  const snap = mAnthropic.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snap.session.providerStyle, "anthropic_additive");
  assert.equal(snap.turn.cacheWriteInputTokens, 1000);
  assert.equal(snap.turn.cacheHitRate, 0.8); // 8000 / (1000 + 8000 + 1000)
  assert.equal(snap.session.cacheHitRate, 0.8); // 16000 / (2000 + 16000 + 2000)
  assert.ok(snap.turn.cacheHitRate >= 0 && snap.turn.cacheHitRate <= 1);
  assert.deepEqual(snap.warnings, []);

  // Even without provider hint, cache_write_input_tokens > 0 && cached > input is classified as anthropic_additive
  const inferred = computeCacheMetrics({
    inputTokens: 1500,
    cachedInputTokens: 6000,
    cacheWriteInputTokens: 500,
    outputTokens: 200,
    totalTokens: null,
    invalidCache: false,
  });
  assert.equal(inferred.providerStyle, "anthropic_additive");
  assert.equal(inferred.cacheHitRate, 0.75); // 6000 / (1500 + 6000 + 500)
  assert.equal(inferred.warning, null);

  // Anomalous cached > input with cache_write === 0 and unknown provider -> null + Chinese warning
  const anomalous = computeCacheMetrics({
    inputTokens: 1000,
    cachedInputTokens: 5000,
    cacheWriteInputTokens: 0,
    outputTokens: 200,
    totalTokens: null,
    invalidCache: false,
  });
  assert.equal(anomalous.cacheHitRate, null);
  assert.equal(anomalous.providerStyle, "unknown");
  assert.ok(typeof anomalous.warning === "string" && anomalous.warning.length > 0);

  // Invalid negative cache counter -> null + Chinese warning
  const invalidMetrics = new ConversationMetrics();
  invalidMetrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-bad",
      turn_token_usage: { input_tokens: 1000, cached_input_tokens: -5, cache_write_input_tokens: 0, output_tokens: 100 },
      thread_token_usage: { input_tokens: 1000, cached_input_tokens: -5, cache_write_input_tokens: 0, output_tokens: 100 },
    },
  }, SAMPLE_THREAD_ID);
  const invalidSnap = invalidMetrics.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(invalidSnap.turn.cacheHitRate, null);
  assert.equal(invalidSnap.session.cacheHitRate, null);
  assert.ok(invalidSnap.warnings.length > 0);
});

test("interval union clips to turn bounds and merges overlapping intervals", () => {
  const unionMs = mergeIntervalDuration(
    [
      [900, 1200],  // clipped to [1000, 1200] -> 200
      [1100, 1500], // merges with above -> [1000, 1500] -> 500
      [2000, 2000], // zero-length ignored
      [2500, 2400], // negative ignored
      [2800, 3500], // clipped to [2800, 3000] -> 200
    ],
    1000,
    3000,
  );
  assert.equal(unionMs, 700);
});

test("sessions.mjs resolves state_5.sqlite and falls back to thread_history_1.sqlite safely", async () => {
  clearSessionCache();
  const tempHome = await mkdtemp(join(tmpdir(), "codex-usage-meter-test-"));
  try {
    const sessionsDir = join(tempHome, "sessions", "2025", "12", "31");
    await mkdir(sessionsDir, { recursive: true });
    const rolloutRel = join("sessions", "2025", "12", "31", "rollout-sample.jsonl");
    const rolloutAbs = join(tempHome, rolloutRel);
    await cp(FIXTURE_PATH, rolloutAbs);

    // Build minimal read-only test state_5.sqlite
    const stateDb = new DatabaseSync(join(tempHome, "state_5.sqlite"));
    stateDb.exec(`
      CREATE TABLE threads (
        id TEXT PRIMARY KEY,
        rollout_path TEXT NOT NULL,
        model TEXT,
        model_provider TEXT,
        attached_thread_parent_id TEXT
      );
    `);
    stateDb
      .prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
      .run(SAMPLE_THREAD_ID, rolloutRel, "gpt-5.4", "openai");

    // Second thread whose rollout is missing task_started/task_complete, backed up by thread_history_1.sqlite
    const fallbackThreadId = "00000000-0000-4000-8000-000000000002";
    const fallbackRel = join("sessions", "2025", "12", "31", "rollout-fallback.jsonl");
    await writeFile(
      join(tempHome, fallbackRel),
      [
        JSON.stringify({
          timestamp: "2025-12-31T10:00:00.000Z",
          type: "session_meta",
          payload: { id: fallbackThreadId, model_provider: "openai" },
        }),
        JSON.stringify({
          timestamp: "2025-12-31T10:01:00.000Z",
          type: "token_usage_record",
          payload: {
            thread_id: fallbackThreadId,
            turn_id: "turn-hist-1",
            model: "gpt-5.4",
            turn_token_usage: { input_tokens: 10000, cached_input_tokens: 8000, cache_write_input_tokens: 0, output_tokens: 1000, reasoning_output_tokens: 200, total_tokens: 11000 },
            thread_token_usage: { input_tokens: 10000, cached_input_tokens: 8000, cache_write_input_tokens: 0, output_tokens: 1000, reasoning_output_tokens: 200, total_tokens: 11000 },
          },
        }),
      ].join("\n") + "\n",
      "utf8",
    );
    stateDb
      .prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
      .run(fallbackThreadId, fallbackRel, "gpt-5.4", "openai");
    stateDb.close();

    const historyDb = new DatabaseSync(join(tempHome, "thread_history_1.sqlite"));
    historyDb.exec(`
      CREATE TABLE thread_turns (
        thread_id TEXT NOT NULL,
        turn_id TEXT NOT NULL,
        rollout_ordinal INTEGER NOT NULL,
        status TEXT NOT NULL,
        started_at INTEGER,
        completed_at INTEGER,
        duration_ms INTEGER
      );
      CREATE TABLE thread_items (
        thread_id TEXT NOT NULL,
        turn_id TEXT NOT NULL,
        item_id TEXT NOT NULL,
        item_type TEXT NOT NULL,
        started_at_ms INTEGER,
        completed_at_ms INTEGER
      );
    `);
    historyDb
      .prepare("INSERT INTO thread_turns VALUES (?, ?, ?, ?, ?, ?, ?)")
      .run(fallbackThreadId, "turn-hist-1", 1, "completed", 1767175200, 1767175250, 50000);
    historyDb
      .prepare("INSERT INTO thread_items VALUES (?, ?, ?, ?, ?, ?)")
      .run(fallbackThreadId, "turn-hist-1", "item-cmd-1", "commandExecution", 1767175210000, 1767175220000);
    historyDb.close();

    // Verify normal lookup
    const usage = await conversationUsage(SAMPLE_THREAD_ID, { codexHome: tempHome });
    assert.equal(usage.status, "ok");
    assert.equal(usage.turn.overallTps, 20.5);
    assert.equal(usage.turn.activeTps, 31.4);

    // Verify thread_history_1.sqlite fallback timing + non-model items
    const fallbackUsage = await conversationUsage(fallbackThreadId, { codexHome: tempHome });
    assert.equal(fallbackUsage.status, "ok");
    assert.equal(fallbackUsage.turn.durationMs, 50000);
    assert.equal(fallbackUsage.turn.nonModelDurationMs, 10000);
    assert.equal(fallbackUsage.turn.activeDurationMs, 40000);
    assert.equal(fallbackUsage.turn.overallTps, 20);
    assert.equal(fallbackUsage.turn.activeTps, 25);
    assert.ok(fallbackUsage.warnings.some(w => w.includes("thread_history_1.sqlite")));

    // Verify invalid / missing thread handling
    const noThread = await conversationUsage(null, { codexHome: tempHome });
    assert.equal(noThread.status, "no_thread");

    const notFound = await conversationUsage("00000000-0000-4000-8000-000000000099", { codexHome: tempHome });
    assert.equal(notFound.status, "not_found");

    // Verify path traversal outside sessions/archived_sessions is rejected
    const outsidePath = join(tempHome, "outside.jsonl");
    await cp(FIXTURE_PATH, outsidePath);
    const traversalId = "00000000-0000-4000-8000-000000000003";
    const stateDb2 = new DatabaseSync(join(tempHome, "state_5.sqlite"));
    stateDb2
      .prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
      .run(traversalId, "outside.jsonl", "gpt-5.4", "openai");
    stateDb2.close();
    const blocked = await conversationUsage(traversalId, { codexHome: tempHome });
    assert.equal(blocked.status, "not_found");
  } finally {
    await rm(tempHome, { recursive: true, force: true });
  }
});

test("MF-2: unreadable or unopenable thread_history_1.sqlite degrades silently without losing rollout usage", async () => {
  clearSessionCache();
  const tempHome = await mkdtemp(join(tmpdir(), "codex-usage-meter-mf2-"));
  try {
    const sessionsDir = join(tempHome, "sessions", "2025", "12", "31");
    await mkdir(sessionsDir, { recursive: true });
    const threadId = "00000000-0000-4000-8000-000000000010";
    const rolloutRel = join("sessions", "2025", "12", "31", "rollout-no-timing.jsonl");
    await writeFile(
      join(tempHome, rolloutRel),
      [
        JSON.stringify({
          timestamp: "2025-12-31T10:00:00.000Z",
          type: "session_meta",
          payload: { id: threadId, model_provider: "openai" },
        }),
        JSON.stringify({
          timestamp: "2025-12-31T10:01:00.000Z",
          type: "token_usage_record",
          payload: {
            thread_id: threadId,
            turn_id: "turn-only-usage",
            model: "gpt-5.4",
            turn_token_usage: {
              input_tokens: 10000,
              cached_input_tokens: 7500,
              cache_write_input_tokens: 0,
              output_tokens: 1200,
              reasoning_output_tokens: 300,
              total_tokens: 11200,
            },
            thread_token_usage: {
              input_tokens: 10000,
              cached_input_tokens: 7500,
              cache_write_input_tokens: 0,
              output_tokens: 1200,
              reasoning_output_tokens: 300,
              total_tokens: 11200,
            },
          },
        }),
      ].join("\n") + "\n",
      "utf8",
    );

    const stateDb = new DatabaseSync(join(tempHome, "state_5.sqlite"));
    stateDb.exec(`
      CREATE TABLE threads (
        id TEXT PRIMARY KEY,
        rollout_path TEXT NOT NULL,
        model TEXT,
        model_provider TEXT
      );
    `);
    stateDb
      .prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
      .run(threadId, rolloutRel, "gpt-5.4", "openai");
    stateDb.close();

    // Case 1: thread_history_1.sqlite is a directory so new DatabaseSync() itself throws SQLITE_CANTOPEN
    const badHistoryPath = join(tempHome, "thread_history_1.sqlite");
    await mkdir(badHistoryPath);
    const usageWithDirDb = await conversationUsage(threadId, { codexHome: tempHome, bypassCache: true });
    assert.equal(usageWithDirDb.status, "ok");
    assert.equal(usageWithDirDb.turn.id, "turn-only-usage");
    assert.equal(usageWithDirDb.turn.outputTokens, 1200);
    assert.equal(usageWithDirDb.turn.cacheHitRate, 0.75);
    assert.equal(usageWithDirDb.session.outputTokens, 1200);
    assert.equal(usageWithDirDb.turn.overallTps, null);
    assert.equal(usageWithDirDb.turn.overallTpsReason, "missing_timing");
    assert.deepEqual(usageWithDirDb.warnings, []);

    // Case 2: thread_history_1.sqlite is corrupted non-SQLite bytes
    await rm(badHistoryPath, { recursive: true, force: true });
    await writeFile(badHistoryPath, "corrupted-not-a-sqlite-database", "utf8");
    const usageWithCorruptDb = await conversationUsage(threadId, { codexHome: tempHome, bypassCache: true });
    assert.equal(usageWithCorruptDb.status, "ok");
    assert.equal(usageWithCorruptDb.turn.outputTokens, 1200);
    assert.equal(usageWithCorruptDb.turn.overallTpsReason, "missing_timing");
    assert.deepEqual(usageWithCorruptDb.warnings, []);
  } finally {
    await rm(tempHome, { recursive: true, force: true });
  }
});

test("MF-3: targetTurnId miss in thread_history_1.sqlite does not fall back to an older turn or emit false warning", async () => {
  clearSessionCache();
  const tempHome = await mkdtemp(join(tmpdir(), "codex-usage-meter-mf3-"));
  try {
    const sessionsDir = join(tempHome, "sessions", "2025", "12", "31");
    await mkdir(sessionsDir, { recursive: true });
    const threadId = "00000000-0000-4000-8000-000000000011";
    const rolloutRel = join("sessions", "2025", "12", "31", "rollout-new-turn.jsonl");
    await writeFile(
      join(tempHome, rolloutRel),
      [
        JSON.stringify({
          timestamp: "2025-12-31T10:00:00.000Z",
          type: "session_meta",
          payload: { id: threadId, model_provider: "openai" },
        }),
        JSON.stringify({
          timestamp: "2025-12-31T10:05:00.000Z",
          type: "token_usage_record",
          payload: {
            thread_id: threadId,
            turn_id: "turn-new-2",
            model: "gpt-5.4",
            turn_token_usage: {
              input_tokens: 5000,
              cached_input_tokens: 4000,
              cache_write_input_tokens: 0,
              output_tokens: 600,
              reasoning_output_tokens: 100,
              total_tokens: 5600,
            },
            thread_token_usage: {
              input_tokens: 15000,
              cached_input_tokens: 12000,
              cache_write_input_tokens: 0,
              output_tokens: 1600,
              reasoning_output_tokens: 300,
              total_tokens: 16600,
            },
          },
        }),
      ].join("\n") + "\n",
      "utf8",
    );

    const stateDb = new DatabaseSync(join(tempHome, "state_5.sqlite"));
    stateDb.exec(`
      CREATE TABLE threads (
        id TEXT PRIMARY KEY,
        rollout_path TEXT NOT NULL,
        model TEXT,
        model_provider TEXT
      );
    `);
    stateDb
      .prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
      .run(threadId, rolloutRel, "gpt-5.4", "openai");
    stateDb.close();

    // thread_history_1.sqlite only has an older turn ("turn-old-1"), NOT "turn-new-2"
    const historyDb = new DatabaseSync(join(tempHome, "thread_history_1.sqlite"));
    historyDb.exec(`
      CREATE TABLE thread_turns (
        thread_id TEXT NOT NULL,
        turn_id TEXT NOT NULL,
        rollout_ordinal INTEGER NOT NULL,
        status TEXT NOT NULL,
        started_at INTEGER,
        completed_at INTEGER,
        duration_ms INTEGER
      );
      CREATE TABLE thread_items (
        thread_id TEXT NOT NULL,
        turn_id TEXT NOT NULL,
        item_id TEXT NOT NULL,
        item_type TEXT NOT NULL,
        started_at_ms INTEGER,
        completed_at_ms INTEGER
      );
    `);
    historyDb
      .prepare("INSERT INTO thread_turns VALUES (?, ?, ?, ?, ?, ?, ?)")
      .run(threadId, "turn-old-1", 1, "completed", 1767175200, 1767175245, 45000);
    historyDb
      .prepare("INSERT INTO thread_items VALUES (?, ?, ?, ?, ?, ?)")
      .run(threadId, "turn-old-1", "item-old-cmd", "commandExecution", 1767175210000, 1767175220000);
    historyDb.close();

    const usage = await conversationUsage(threadId, { codexHome: tempHome, bypassCache: true });
    assert.equal(usage.status, "ok");
    assert.equal(usage.turn.id, "turn-new-2");
    assert.equal(usage.turn.durationMs, null);
    assert.equal(usage.turn.nonModelDurationMs, null);
    assert.equal(usage.turn.activeDurationMs, null);
    assert.equal(usage.turn.overallTps, null);
    assert.equal(usage.turn.overallTpsReason, "missing_timing");
    assert.equal(usage.turn.activeTps, null);
    assert.equal(usage.turn.activeTpsReason, "missing_timing");
    assert.equal(usage.turn.outputTokens, 600);
    assert.deepEqual(usage.warnings, []);
  } finally {
    await rm(tempHome, { recursive: true, force: true });
  }
});

test("MCP stdio child process handles initialize, resources/read, and tools/call end-to-end", async () => {
  const tempHome = await mkdtemp(join(tmpdir(), "codex-usage-meter-stdio-"));
  try {
    const sessionsDir = join(tempHome, "sessions", "2025", "12", "31");
    await mkdir(sessionsDir, { recursive: true });
    const rolloutRel = join("sessions", "2025", "12", "31", "rollout-sample.jsonl");
    await cp(FIXTURE_PATH, join(tempHome, rolloutRel));

    const stateDb = new DatabaseSync(join(tempHome, "state_5.sqlite"));
    stateDb.exec(`
      CREATE TABLE threads (
        id TEXT PRIMARY KEY,
        rollout_path TEXT NOT NULL,
        model TEXT,
        model_provider TEXT
      );
    `);
    stateDb
      .prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
      .run(SAMPLE_THREAD_ID, rolloutRel, "gpt-5.4", "openai");
    stateDb.close();

    const child = spawn(
      process.execPath,
      ["--disable-warning=ExperimentalWarning", join(REPO_ROOT, "server", "index.mjs")],
      {
        env: { ...process.env, CODEX_HOME: tempHome },
        stdio: ["pipe", "pipe", "pipe"],
      },
    );

    const requests = [
      { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-11-25" } },
      { jsonrpc: "2.0", method: "notifications/initialized" },
      { jsonrpc: "2.0", id: 2, method: "resources/read", params: { uri: RESOURCE_URI } },
      {
        jsonrpc: "2.0",
        id: 3,
        method: "tools/call",
        params: {
          name: TOOL_NAME,
          arguments: {},
          _meta: { thread_id: SAMPLE_THREAD_ID },
        },
      },
    ];

    let stdout = "";
    let stderr = "";
    child.stdout.on("data", chunk => {
      stdout += chunk.toString("utf8");
    });
    child.stderr.on("data", chunk => {
      stderr += chunk.toString("utf8");
    });

    for (const req of requests) {
      child.stdin.write(`${JSON.stringify(req)}\n`);
    }
    child.stdin.end();

    const exitCode = await new Promise((resolveExit, rejectExit) => {
      child.on("error", rejectExit);
      child.on("close", resolveExit);
    });

    assert.equal(exitCode, 0, `Server exited with ${exitCode}: ${stderr}`);
    const responses = stdout
      .trim()
      .split(/\r?\n/)
      .map(line => JSON.parse(line));
    assert.equal(responses.length, 3);
    assert.equal(responses[0].result.serverInfo.version, "0.4.0");
    assert.equal(responses[1].result.contents[0].uri, RESOURCE_URI);
    assert.equal(responses[2].result.structuredContent.status, "ok");
    assert.equal(responses[2].result.structuredContent.turn.overallTps, 20.5);
    assert.equal(responses[2].result.structuredContent.turn.activeTps, 31.4);
    assert.deepEqual(
      JSON.parse(responses[2].result.content[0].text),
      responses[2].result.structuredContent,
    );
  } finally {
    await rm(tempHome, { recursive: true, force: true });
  }
});

test("MCP server registers conversation_usage, UI resource, and returns structuredContent + text JSON", async () => {
  const sampleResult = await readRolloutFile(FIXTURE_PATH, { threadId: SAMPLE_THREAD_ID });
  const handle = createMcpHandler({
    getUsage: async threadId => {
      assert.equal(threadId, SAMPLE_THREAD_ID);
      return sampleResult;
    },
  });

  const initRes = await handle({ id: 1, method: "initialize", params: { protocolVersion: "2025-11-25" } });
  assert.equal(initRes.result.serverInfo.name, "codex-usage-panel");
  assert.equal(initRes.result.serverInfo.title, "模型用量");
  assert.equal(initRes.result.serverInfo.version, "0.4.0");

  const toolsRes = await handle({ id: 2, method: "tools/list", params: {} });
  assert.equal(toolsRes.result.tools.length, 1);
  assert.equal(toolsRes.result.tools[0].name, TOOL_NAME);
  assert.equal(toolsRes.result.tools[0]._meta.ui.resourceUri, RESOURCE_URI);

  const resList = await handle({ id: 3, method: "resources/list", params: {} });
  assert.equal(resList.result.resources[0].uri, RESOURCE_URI);

  const resRead = await handle({ id: 4, method: "resources/read", params: { uri: RESOURCE_URI } });
  assert.equal(resRead.result.contents[0].uri, RESOURCE_URI);
  assert.ok(resRead.result.contents[0].text.includes("<!doctype html>"));
  assert.equal(resRead.result.contents[0].text.includes("/* panel.css */"), false);
  assert.equal(resRead.result.contents[0].text.includes("/* panel.js */"), false);
  assert.equal(resRead.result.contents[0].text.includes("__PANEL_VERSION__"), false);

  const callRes = await handle({
    id: 5,
    method: "tools/call",
    params: {
      name: TOOL_NAME,
      arguments: {},
      _meta: { thread_id: SAMPLE_THREAD_ID },
    },
  });
  assert.deepEqual(callRes.result.structuredContent, sampleResult);
  assert.equal(callRes.result.content.length, 1);
  assert.equal(callRes.result.content[0].type, "text");
  assert.deepEqual(JSON.parse(callRes.result.content[0].text), sampleResult);

  // Reject non-plain-object or non-empty arguments with -32602
  for (const invalidArgs of [[], null, "text", 123, true, { extra: 1 }]) {
    const errRes = await handle({
      id: 6,
      method: "tools/call",
      params: {
        name: TOOL_NAME,
        arguments: invalidArgs,
        _meta: { thread_id: SAMPLE_THREAD_ID },
      },
    });
    assert.equal(errRes.error?.code, -32602, `Expected -32602 for arguments=${JSON.stringify(invalidArgs)}`);
  }

  // Omitted arguments (undefined) is accepted
  const omittedArgsRes = await handle({
    id: 7,
    method: "tools/call",
    params: {
      name: TOOL_NAME,
      _meta: { thread_id: SAMPLE_THREAD_ID },
    },
  });
  assert.deepEqual(omittedArgsRes.result.structuredContent, sampleResult);
});

test("resources/read replaces panel.css, panel.js, and __PANEL_VERSION__ placeholders and retries after failure", async () => {
  const tempUi = await mkdtemp(join(tmpdir(), "codex-usage-meter-ui-"));
  try {
    await writeFile(
      join(tempUi, "panel.html"),
      "<!doctype html><html><head><style>/* panel.css */</style></head><body><script>/* panel.js */</script></body></html>",
      "utf8",
    );
    await writeFile(join(tempUi, "panel.css"), ".meter-card { font-weight: 600; }", "utf8");
    await writeFile(join(tempUi, "panel.js"), 'const PANEL_VERSION = "__PANEL_VERSION__";', "utf8");

    const uiUrl = pathToFileURL(`${tempUi}${sep}`);
    const handle = createMcpHandler({
      version: "0.4.0",
      getHtml: () => loadPanelHtml("0.4.0", uiUrl),
    });

    const readRes = await handle({ id: 1, method: "resources/read", params: { uri: RESOURCE_URI } });
    const html = readRes.result.contents[0].text;
    assert.equal(html.includes("/* panel.css */"), false);
    assert.equal(html.includes("/* panel.js */"), false);
    assert.equal(html.includes("__PANEL_VERSION__"), false);
    assert.ok(html.includes(".meter-card { font-weight: 600; }"));
    assert.ok(html.includes('const PANEL_VERSION = "0.4.0";'));

    // Verify replacement callback safely handles $-patterns in version string
    const specialHtml = await loadPanelHtml("0.4.0-$&", uiUrl);
    assert.ok(specialHtml.includes('const PANEL_VERSION = "0.4.0-$&";'));
    assert.equal(specialHtml.includes("__PANEL_VERSION__"), false);

    // Verify cachedHtmlPromise is cleared on failure so subsequent reads can retry
    let attempts = 0;
    const retryHandle = createMcpHandler({
      getHtml: async () => {
        attempts += 1;
        if (attempts === 1) throw new Error("transient read failure");
        return loadPanelHtml("0.4.0", uiUrl);
      },
    });
    await assert.rejects(
      retryHandle({ id: 2, method: "resources/read", params: { uri: RESOURCE_URI } }),
      /transient read failure/,
    );
    const retryRes = await retryHandle({ id: 3, method: "resources/read", params: { uri: RESOURCE_URI } });
    assert.equal(attempts, 2);
    assert.ok(retryRes.result.contents[0].text.includes('const PANEL_VERSION = "0.4.0";'));
  } finally {
    await rm(tempUi, { recursive: true, force: true });
  }
});

test("security audit: server/ and ui/ (when present) have no network calls and fixture has no sensitive data", async () => {
  async function collectFiles(dir) {
    const entries = await readdir(dir, { withFileTypes: true });
    const files = [];
    for (const entry of entries) {
      const fullPath = join(dir, entry.name);
      if (entry.isDirectory()) {
        files.push(...(await collectFiles(fullPath)));
      } else {
        files.push(fullPath);
      }
    }
    return files;
  }

  const forbiddenNetworkPatterns = [
    "fetch(",
    "XMLHttpRequest",
    "WebSocket(",
    "EventSource(",
    "sendBeacon(",
    "node:http",
    "node:https",
    "node:net",
    "node:tls",
    "from \"http\"",
    "from 'http'",
    "from \"https\"",
    "from 'https'",
    "from \"net\"",
    "from 'net'",
    "from \"tls\"",
    "from 'tls'",
  ];

  const auditFiles = await collectFiles(join(REPO_ROOT, "server"));
  assert.ok(auditFiles.length >= 3);

  const uiDir = join(REPO_ROOT, "ui");
  let hasUiDir = false;
  try {
    await access(uiDir);
    hasUiDir = true;
  } catch {
    hasUiDir = false;
  }
  if (hasUiDir) {
    auditFiles.push(...(await collectFiles(uiDir)));
  }

  for (const filePath of auditFiles) {
    const source = await readFile(filePath, "utf8");
    for (const pattern of forbiddenNetworkPatterns) {
      assert.equal(
        source.includes(pattern),
        false,
        `Forbidden network keyword "${pattern}" found in ${filePath}`,
      );
    }
  }

  const fixtureText = await readFile(FIXTURE_PATH, "utf8");
  assert.equal(/[A-Za-z]:\\Users\\/i.test(fixtureText), false, "Fixture must not contain Windows user profile paths");
  assert.equal(/\/Users\/[^/]+\//i.test(fixtureText), false, "Fixture must not contain macOS user profile paths");
  assert.equal(/sk-[A-Za-z0-9]{16,}/.test(fixtureText), false, "Fixture must not contain API keys");
});

test("UI contract: ui/panel.js uses anthropic_additive and never anthropic_exclusive", async () => {
  const panelJsPath = join(REPO_ROOT, "ui", "panel.js");
  let exists = false;
  try {
    await access(panelJsPath);
    exists = true;
  } catch {
    exists = false;
  }
  if (!exists) return;

  const panelSource = await readFile(panelJsPath, "utf8");
  assert.equal(
    panelSource.includes("anthropic_additive"),
    true,
    'ui/panel.js must reference "anthropic_additive"',
  );
  assert.equal(
    panelSource.includes("anthropic_exclusive"),
    false,
    'ui/panel.js must not reference "anthropic_exclusive"',
  );
});
