import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { access, cp, mkdtemp, mkdir, readdir, readFile, rename, rm, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { PassThrough } from "node:stream";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import vm from "node:vm";

import {
  ConversationMetrics,
  METRICS_VERSION,
  computeCacheMetrics,
  computeTps,
  mergeIntervalDuration,
} from "../server/usage/metrics.mjs";
import {
  clearSessionCache,
  conversationUsage,
  findStateDatabases,
  getStateCacheStats,
  readRolloutFile,
} from "../server/usage/sessions.mjs";
import {
  RESOURCE_URI,
  SERVER_VERSION,
  TOOL_NAME,
  createMcpHandler,
  loadPanelHtml,
  startStdioServer,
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
  assert.equal(result.version, "0.4.2");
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
  assert.equal(result.turn.providerStyle, "openai_inclusive");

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
    payload: { id: SAMPLE_THREAD_ID, model_provider: "custom-relay" },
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
  assert.equal(snap.version, "0.4.2");
  assert.equal(snap.status, "ok");
  assert.equal(snap.provider, "custom-relay");
  assert.equal(snap.model, "claude-sonnet-4");
  assert.equal(snap.turn.providerStyle, "anthropic_additive");
  assert.equal(snap.turn.cacheHitRate, 0.6);
  // Mixed OpenAI (24000 / 30000) + Anthropic (3000 / (1000 + 3000 + 1000)) = 27000 / 35000 = 0.7714 (not 0.871)
  assert.equal(snap.session.cacheHitRate, 0.7714);
  assert.notEqual(snap.session.cacheHitRate, 0.871);
  assert.equal(snap.session.providerStyle, "unknown");

  assert.equal(snap.models.length, 2);
  assert.ok(snap.models[0].totalTokens > snap.models[1].totalTokens);

  assert.deepEqual(snap.models[0], {
    model: "gpt-6.3-astra",
    provider: "custom-relay",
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
    provider: "custom-relay",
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
    assert.equal(responses[0].result.serverInfo.version, "0.4.2");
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
  assert.equal(initRes.result.serverInfo.version, "0.4.2");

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
      version: "0.4.2",
      getHtml: () => loadPanelHtml("0.4.2", uiUrl),
    });

    const readRes = await handle({ id: 1, method: "resources/read", params: { uri: RESOURCE_URI } });
    const html = readRes.result.contents[0].text;
    assert.equal(html.includes("/* panel.css */"), false);
    assert.equal(html.includes("/* panel.js */"), false);
    assert.equal(html.includes("__PANEL_VERSION__"), false);
    assert.ok(html.includes(".meter-card { font-weight: 600; }"));
    assert.ok(html.includes('const PANEL_VERSION = "0.4.2";'));

    // Verify replacement callback safely handles $-patterns in version string
    const specialHtml = await loadPanelHtml("0.4.2-$&", uiUrl);
    assert.ok(specialHtml.includes('const PANEL_VERSION = "0.4.2-$&";'));
    assert.equal(specialHtml.includes("__PANEL_VERSION__"), false);

    // Verify cachedHtmlPromise is cleared on failure so subsequent reads can retry
    let attempts = 0;
    const retryHandle = createMcpHandler({
      getHtml: async () => {
        attempts += 1;
        if (attempts === 1) throw new Error("transient read failure");
        return loadPanelHtml("0.4.2", uiUrl);
      },
    });
    await assert.rejects(
      retryHandle({ id: 2, method: "resources/read", params: { uri: RESOURCE_URI } }),
      /transient read failure/,
    );
    const retryRes = await retryHandle({ id: 3, method: "resources/read", params: { uri: RESOURCE_URI } });
    assert.equal(attempts, 2);
    assert.ok(retryRes.result.contents[0].text.includes('const PANEL_VERSION = "0.4.2";'));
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

test("v0.4.1 MF-1: mixed OpenAI/Anthropic weighted session cacheHitRate avoids double-counting when cached > input", () => {
  const metrics = new ConversationMetrics();
  metrics.append({
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "custom-relay" },
  }, SAMPLE_THREAD_ID);

  // Turn 1: OpenAI inclusive (10,000 input including 8,000 cached, 500 output)
  metrics.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "t-mix-1", started_at: 1767170000 },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-mix-1",
      model: "gpt-5.4",
      usage: {
        input_tokens: 10000,
        cached_input_tokens: 8000,
        cache_write_input_tokens: 0,
        output_tokens: 500,
      },
      turn_token_usage: {
        input_tokens: 10000,
        cached_input_tokens: 8000,
        cache_write_input_tokens: 0,
        output_tokens: 500,
      },
      thread_token_usage: {
        input_tokens: 10000,
        cached_input_tokens: 8000,
        cache_write_input_tokens: 0,
        output_tokens: 500,
      },
    },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "t-mix-1", duration_ms: 5000 },
  }, SAMPLE_THREAD_ID);

  // Turn 2: Anthropic additive (1,000 input, 10,000 cached, 1,000 cache_write, 400 output)
  // Combined raw thread_token_usage has cached (18,000) > input (11,000)!
  metrics.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "t-mix-2", started_at: 1767170010 },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-mix-2",
      model: "claude-sonnet-4-6",
      usage: {
        input_tokens: 1000,
        cached_input_tokens: 10000,
        cache_write_input_tokens: 1000,
        output_tokens: 400,
      },
      turn_token_usage: {
        input_tokens: 1000,
        cached_input_tokens: 10000,
        cache_write_input_tokens: 1000,
        output_tokens: 400,
      },
      thread_token_usage: {
        input_tokens: 11000,
        cached_input_tokens: 18000,
        cache_write_input_tokens: 1000,
        output_tokens: 900,
      },
    },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "t-mix-2", duration_ms: 5000 },
  }, SAMPLE_THREAD_ID);

  const snap = metrics.snapshot({ threadId: SAMPLE_THREAD_ID });
  // True weighted rate: (8000 + 10000) / (10000 + (1000 + 10000 + 1000)) = 18000 / 22000 = 0.8182
  // Must NOT misclassify whole session as anthropic_additive (which would give 18000 / 30000 = 0.6)
  assert.equal(snap.session.cacheHitRate, 0.8182);
  assert.equal(snap.session.providerStyle, "unknown");
  assert.equal(snap.session.totalTokens, 22900); // 10500 + 12400, no double-count of OpenAI's 8000 cached
  assert.equal(snap.turn.providerStyle, "anthropic_additive");
  assert.equal(snap.turn.cacheHitRate, 0.8333); // 10000 / 12000
  assert.deepEqual(snap.warnings, []);
});

test("v0.4.1 MF-1: custom relay single claude-* model uses consistent anthropic_additive across turn, session, and models[0]", () => {
  const metrics = new ConversationMetrics();
  metrics.append({
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "custom-relay" },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "event_msg",
    payload: { type: "task_started", turn_id: "t-relay-1", started_at: 1767170000 },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-relay-1",
      model: "claude-sonnet-4-6",
      usage: {
        input_tokens: 2000,
        cached_input_tokens: 1000,
        cache_write_input_tokens: 0,
        output_tokens: 300,
      },
      turn_token_usage: {
        input_tokens: 2000,
        cached_input_tokens: 1000,
        cache_write_input_tokens: 0,
        output_tokens: 300,
      },
      thread_token_usage: {
        input_tokens: 2000,
        cached_input_tokens: 1000,
        cache_write_input_tokens: 0,
        output_tokens: 300,
      },
    },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "t-relay-1", duration_ms: 4000 },
  }, SAMPLE_THREAD_ID);

  const snap = metrics.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snap.turn.providerStyle, "anthropic_additive");
  assert.equal(snap.session.providerStyle, "anthropic_additive");
  assert.equal(snap.models[0].providerStyle, "anthropic_additive");
  assert.equal(snap.turn.cacheHitRate, 0.3333);
  assert.equal(snap.session.cacheHitRate, 0.3333);
  assert.equal(snap.models[0].cacheHitRate, 0.3333);
  assert.equal(snap.turn.totalTokens, 3300);
  assert.equal(snap.session.totalTokens, 3300);
  assert.equal(snap.models[0].totalTokens, 3300);
});

test("v0.4.1 MF-2: models[] sanitizes invalid cache fields to null, merges model warnings, and outputs null when reasoning is absent", () => {
  // Case 1: Invalid negative cache counter & omitted reasoning_output_tokens
  const mInvalid = new ConversationMetrics();
  mInvalid.append({
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "custom-relay" },
  }, SAMPLE_THREAD_ID);
  mInvalid.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-mf2-1",
      model: "gpt-5.4",
      usage: {
        input_tokens: 2000,
        cached_input_tokens: -10,
        cache_write_input_tokens: -5,
        output_tokens: 200,
      },
      turn_token_usage: {
        input_tokens: 2000,
        cached_input_tokens: 1000,
        cache_write_input_tokens: 0,
        output_tokens: 200,
      },
      thread_token_usage: {
        input_tokens: 2000,
        cached_input_tokens: 1000,
        cache_write_input_tokens: 0,
        output_tokens: 200,
      },
    },
  }, SAMPLE_THREAD_ID);

  const snapInvalid = mInvalid.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snapInvalid.models.length, 1);
  assert.equal(snapInvalid.models[0].cachedInputTokens, null);
  assert.equal(snapInvalid.models[0].cacheWriteInputTokens, null);
  assert.equal(snapInvalid.models[0].cacheHitRate, null);
  assert.equal(snapInvalid.models[0].providerStyle, "unknown");
  assert.equal(snapInvalid.models[0].reasoningOutputTokens, null);
  assert.equal(snapInvalid.session.reasoningOutputTokens, null);
  // Model-level warning must be merged into top-level warnings even when session/turn usage had valid cache
  assert.ok(snapInvalid.warnings.some(w => w.includes("非法")));

  // Case 2: Multi-model where one model has anomalous cached > input (unknown style) -> warning bubbles up & deduplicates
  const mAnomalous = new ConversationMetrics();
  mAnomalous.append({
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "custom-relay" },
  }, SAMPLE_THREAD_ID);
  mAnomalous.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-mf2-2",
      model: "mystery-model-a",
      usage: {
        input_tokens: 1000,
        cached_input_tokens: 5000,
        cache_write_input_tokens: 0,
        output_tokens: 100,
      },
      turn_token_usage: {
        input_tokens: 1000,
        cached_input_tokens: 5000,
        cache_write_input_tokens: 0,
        output_tokens: 100,
      },
      thread_token_usage: {
        input_tokens: 10000,
        cached_input_tokens: 5000,
        cache_write_input_tokens: 0,
        output_tokens: 500,
      },
    },
  }, SAMPLE_THREAD_ID);
  const snapAnom = mAnomalous.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snapAnom.models[0].providerStyle, "unknown");
  assert.equal(snapAnom.models[0].cacheHitRate, null);
  assert.equal(snapAnom.models[0].reasoningOutputTokens, null);
  assert.equal(snapAnom.warnings.filter(w => w.includes("无法确认计费口径")).length, 1);
});

test("v0.4.1 MF-3: missing payload.usage fallback never double-counts on counter regression or missing turn_id", () => {
  // Case 1: turn_token_usage counter regression with turn_id
  const mReg = new ConversationMetrics();
  mReg.append({
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "openai" },
  }, SAMPLE_THREAD_ID);
  mReg.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-reg",
      model: "gpt-5.4",
      turn_token_usage: { input_tokens: 20000, cached_input_tokens: 16000, output_tokens: 1000, total_tokens: 21000 },
      thread_token_usage: { input_tokens: 20000, cached_input_tokens: 16000, output_tokens: 1000, total_tokens: 21000 },
    },
  }, SAMPLE_THREAD_ID);
  // Out-of-order / regressed cumulative block
  mReg.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-reg",
      model: "gpt-5.4",
      turn_token_usage: { input_tokens: 12000, cached_input_tokens: 9000, output_tokens: 600, total_tokens: 12600 },
      thread_token_usage: { input_tokens: 12000, cached_input_tokens: 9000, output_tokens: 600, total_tokens: 12600 },
    },
  }, SAMPLE_THREAD_ID);
  // Next valid monotonic record after regression must diff against high-water mark (20000), not regressed (12000)
  mReg.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "t-reg",
      model: "gpt-5.4",
      turn_token_usage: { input_tokens: 25000, cached_input_tokens: 20000, output_tokens: 1200, total_tokens: 26200 },
      thread_token_usage: { input_tokens: 25000, cached_input_tokens: 20000, output_tokens: 1200, total_tokens: 26200 },
    },
  }, SAMPLE_THREAD_ID);

  const snapReg = mReg.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snapReg.models.length, 1);
  assert.equal(snapReg.models[0].requests, 2);
  assert.equal(snapReg.models[0].inputTokens, 25000);
  assert.equal(snapReg.models[0].cachedInputTokens, 20000);
  assert.equal(snapReg.models[0].outputTokens, 1200);
  assert.equal(snapReg.models[0].totalTokens, 26200);
  assert.ok(snapReg.warnings.some(w => w.includes("回退")));

  // Case 2: Missing payload.turn_id and #currentTurnId === null -> diff thread_token_usage with regression protection
  const mNoTurnId = new ConversationMetrics();
  mNoTurnId.append({
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "openai" },
  }, SAMPLE_THREAD_ID);
  for (const [inp, cached, out] of [
    [10000, 8000, 500],
    [20000, 16000, 1000],
    [30000, 24000, 1500],
    [15000, 12000, 800], // regressed!
  ]) {
    mNoTurnId.append({
      type: "token_usage_record",
      payload: {
        thread_id: SAMPLE_THREAD_ID,
        model: "gpt-5.4",
        turn_token_usage: { input_tokens: inp, cached_input_tokens: cached, output_tokens: out, total_tokens: inp + out },
        thread_token_usage: { input_tokens: inp, cached_input_tokens: cached, output_tokens: out, total_tokens: inp + out },
      },
    }, SAMPLE_THREAD_ID);
  }
  const snapNoTurnId = mNoTurnId.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snapNoTurnId.models.length, 1);
  assert.equal(snapNoTurnId.models[0].requests, 3);
  assert.equal(snapNoTurnId.models[0].inputTokens, 30000);
  assert.equal(snapNoTurnId.models[0].cachedInputTokens, 24000);
  assert.equal(snapNoTurnId.models[0].outputTokens, 1500);
  assert.ok(snapNoTurnId.warnings.some(w => w.includes("回退")));

  // Case 3: Missing payload.turn_id, #currentTurnId === null, and no thread_token_usage -> skip safely
  const mTurnOnlyNoId = new ConversationMetrics();
  mTurnOnlyNoId.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      model: "gpt-5.4",
      turn_token_usage: { input_tokens: 10000, cached_input_tokens: 8000, output_tokens: 500 },
    },
  }, SAMPLE_THREAD_ID);
  mTurnOnlyNoId.append({
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      model: "gpt-5.4",
      turn_token_usage: { input_tokens: 20000, cached_input_tokens: 16000, output_tokens: 1000 },
    },
  }, SAMPLE_THREAD_ID);
  const snapTurnOnlyNoId = mTurnOnlyNoId.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.deepEqual(snapTurnOnlyNoId.models, []);
});

test("UI contract: ui/panel.js uses anthropic_additive, handles unknown style, and preserves user toggle on error", async () => {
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
  const legacyRemovedStyle = ["anthropic", "exclusive"].join("_");
  assert.equal(
    panelSource.includes("anthropic_additive"),
    true,
    'ui/panel.js must reference "anthropic_additive"',
  );
  assert.equal(
    panelSource.includes(legacyRemovedStyle),
    false,
    "ui/panel.js must not reference removed legacy anthropic style",
  );
  assert.equal(
    panelSource.includes("口径未确认"),
    true,
    'ui/panel.js must render neutral copy for providerStyle === "unknown"',
  );
  assert.equal(
    panelSource.includes('preserveUserState: status === "error"'),
    true,
    'ui/panel.js must preserve modelsUserToggled across transient status === "error"',
  );
});

test("v0.4.2 #4: token_usage_record with new turn_id switches currentTurnId without task_started and triggers history fallback", async () => {
  // Unit level: Turn 1 completes, Turn 2 arrives with turn_context + token_usage_record but NO task_started
  const metrics = new ConversationMetrics();
  metrics.append({
    timestamp: "2025-12-31T10:00:00.000Z",
    type: "session_meta",
    payload: { id: SAMPLE_THREAD_ID, model_provider: "openai" },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    timestamp: "2025-12-31T10:00:01.000Z",
    type: "event_msg",
    payload: { type: "task_started", turn_id: "turn-1", started_at: 1767175201 },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    timestamp: "2025-12-31T10:00:10.000Z",
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "turn-1",
      model: "gpt-5.4",
      usage: { input_tokens: 4000, cached_input_tokens: 3000, output_tokens: 500, total_tokens: 4500 },
      turn_token_usage: { input_tokens: 4000, cached_input_tokens: 3000, output_tokens: 500, total_tokens: 4500 },
      thread_token_usage: { input_tokens: 4000, cached_input_tokens: 3000, output_tokens: 500, total_tokens: 4500 },
    },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    timestamp: "2025-12-31T10:00:11.000Z",
    type: "event_msg",
    payload: { type: "task_complete", turn_id: "turn-1", duration_ms: 10000, time_to_first_token_ms: 800 },
  }, SAMPLE_THREAD_ID);

  assert.equal(metrics.currentTurnId, "turn-1");
  assert.equal(metrics.hasTimingForCurrentTurn(), true);

  // Turn 2 has turn_context and token_usage_record, NO task_started
  metrics.append({
    timestamp: "2025-12-31T10:01:00.000Z",
    type: "turn_context",
    payload: { turn_id: "turn-2", model: "gpt-5.4" },
  }, SAMPLE_THREAD_ID);
  metrics.append({
    timestamp: "2025-12-31T10:01:15.000Z",
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "turn-2",
      model: "gpt-5.4",
      usage: { input_tokens: 6000, cached_input_tokens: 4800, output_tokens: 800, total_tokens: 6800 },
      turn_token_usage: { input_tokens: 6000, cached_input_tokens: 4800, output_tokens: 800, total_tokens: 6800 },
      thread_token_usage: { input_tokens: 10000, cached_input_tokens: 7800, output_tokens: 1300, total_tokens: 11300 },
    },
  }, SAMPLE_THREAD_ID);

  assert.equal(metrics.currentTurnId, "turn-2");
  assert.equal(metrics.hasTimingForCurrentTurn(), false);

  const snapBeforeFallback = metrics.snapshot({ threadId: SAMPLE_THREAD_ID });
  assert.equal(snapBeforeFallback.turn.id, "turn-2");
  assert.equal(snapBeforeFallback.turn.outputTokens, 800);
  assert.equal(snapBeforeFallback.turn.durationMs, null);
  assert.equal(snapBeforeFallback.turn.overallTps, null);
  assert.equal(snapBeforeFallback.turn.overallTpsReason, "missing_timing");

  // Late record for already-completed turn-1 must NOT regress currentTurnId back to turn-1
  metrics.append({
    timestamp: "2025-12-31T10:01:16.000Z",
    type: "token_usage_record",
    payload: {
      thread_id: SAMPLE_THREAD_ID,
      turn_id: "turn-1",
      model: "gpt-5.4",
      usage: { input_tokens: 100, cached_input_tokens: 0, output_tokens: 10, total_tokens: 110 },
    },
  }, SAMPLE_THREAD_ID);
  assert.equal(metrics.currentTurnId, "turn-2");

  // End-to-end with sessions.mjs + thread_history_1.sqlite fallback for turn-2
  clearSessionCache();
  const tempHome = await mkdtemp(join(tmpdir(), "codex-usage-meter-turn-switch-"));
  try {
    const sessionsDir = join(tempHome, "sessions", "2025", "12", "31");
    await mkdir(sessionsDir, { recursive: true });
    const threadId = "00000000-0000-4000-8000-000000000042";
    const rolloutRel = join("sessions", "2025", "12", "31", "rollout-turn-switch.jsonl");
    await writeFile(
      join(tempHome, rolloutRel),
      [
        JSON.stringify({
          timestamp: "2025-12-31T10:00:00.000Z",
          type: "session_meta",
          payload: { id: threadId, model_provider: "openai" },
        }),
        JSON.stringify({
          timestamp: "2025-12-31T10:00:01.000Z",
          type: "event_msg",
          payload: { type: "task_started", turn_id: "turn-1", started_at: 1767175201 },
        }),
        JSON.stringify({
          timestamp: "2025-12-31T10:00:10.000Z",
          type: "token_usage_record",
          payload: {
            thread_id: threadId,
            turn_id: "turn-1",
            model: "gpt-5.4",
            turn_token_usage: { input_tokens: 4000, cached_input_tokens: 3000, output_tokens: 500, total_tokens: 4500 },
            thread_token_usage: { input_tokens: 4000, cached_input_tokens: 3000, output_tokens: 500, total_tokens: 4500 },
          },
        }),
        JSON.stringify({
          timestamp: "2025-12-31T10:00:11.000Z",
          type: "event_msg",
          payload: { type: "task_complete", turn_id: "turn-1", duration_ms: 10000 },
        }),
        // Turn 2 missing task_started and task_complete in rollout
        JSON.stringify({
          timestamp: "2025-12-31T10:01:15.000Z",
          type: "token_usage_record",
          payload: {
            thread_id: threadId,
            turn_id: "turn-2",
            model: "gpt-5.4",
            turn_token_usage: { input_tokens: 6000, cached_input_tokens: 4800, output_tokens: 800, total_tokens: 6800 },
            thread_token_usage: { input_tokens: 10000, cached_input_tokens: 7800, output_tokens: 1300, total_tokens: 11300 },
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
      .run(threadId, "turn-1", 1, "completed", 1767175201, 1767175211, 10000);
    historyDb
      .prepare("INSERT INTO thread_turns VALUES (?, ?, ?, ?, ?, ?, ?)")
      .run(threadId, "turn-2", 2, "completed", 1767175260, 1767175280, 20000);
    historyDb.close();

    const usage = await conversationUsage(threadId, { codexHome: tempHome });
    assert.equal(usage.status, "ok");
    assert.equal(usage.turn.id, "turn-2");
    assert.equal(usage.turn.outputTokens, 800);
    assert.equal(usage.turn.durationMs, 20000);
    assert.equal(usage.turn.overallTps, 40);
    assert.ok(usage.warnings.some(w => w.includes("thread_history_1.sqlite")));
  } finally {
    await rm(tempHome, { recursive: true, force: true });
  }
});

test("v0.4.2 #2: state_*.sqlite dynamic numeric version scanning selects highest version and degrades safely", async () => {
  clearSessionCache();
  const tempHome = await mkdtemp(join(tmpdir(), "codex-usage-meter-state-scan-"));
  try {
    // Empty directory -> no matches, safe not_found
    const emptyScan = await findStateDatabases(tempHome);
    assert.deepEqual(emptyScan, []);
    const emptyUsage = await conversationUsage(SAMPLE_THREAD_ID, { codexHome: tempHome });
    assert.equal(emptyUsage.status, "not_found");

    const sessionsDir = join(tempHome, "sessions", "2025", "12", "31");
    await mkdir(sessionsDir, { recursive: true });
    const rollout5Rel = join("sessions", "2025", "12", "31", "rollout-v5.jsonl");
    const rollout10Rel = join("sessions", "2025", "12", "31", "rollout-v10.jsonl");
    await cp(FIXTURE_PATH, join(tempHome, rollout5Rel));
    await writeFile(
      join(tempHome, rollout10Rel),
      [
        JSON.stringify({
          timestamp: "2025-12-31T12:00:00.000Z",
          type: "session_meta",
          payload: { id: SAMPLE_THREAD_ID, model_provider: "openai" },
        }),
        JSON.stringify({
          timestamp: "2025-12-31T12:00:01.000Z",
          type: "event_msg",
          payload: { type: "task_started", turn_id: "turn-v10", started_at: 1767182401 },
        }),
        JSON.stringify({
          timestamp: "2025-12-31T12:00:11.000Z",
          type: "token_usage_record",
          payload: {
            thread_id: SAMPLE_THREAD_ID,
            turn_id: "turn-v10",
            model: "gpt-5.4-v10",
            turn_token_usage: { input_tokens: 5000, cached_input_tokens: 4000, output_tokens: 500, total_tokens: 5500 },
            thread_token_usage: { input_tokens: 5000, cached_input_tokens: 4000, output_tokens: 500, total_tokens: 5500 },
          },
        }),
        JSON.stringify({
          timestamp: "2025-12-31T12:00:11.000Z",
          type: "event_msg",
          payload: { type: "task_complete", turn_id: "turn-v10", duration_ms: 10000 },
        }),
      ].join("\n") + "\n",
      "utf8",
    );

    const createDb = (fileName, rolloutRel, model) => {
      const db = new DatabaseSync(join(tempHome, fileName));
      db.exec(`
        CREATE TABLE threads (
          id TEXT PRIMARY KEY,
          rollout_path TEXT NOT NULL,
          model TEXT,
          model_provider TEXT
        );
      `);
      db.prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
        .run(SAMPLE_THREAD_ID, rolloutRel, model, "openai");
      db.close();
    };

    createDb("state_2.sqlite", rollout5Rel, "gpt-5.4-v2");
    createDb("state_5.sqlite", rollout5Rel, "gpt-5.4-v5");
    createDb("state_6.sqlite", rollout5Rel, "gpt-5.4-v6");
    createDb("state_10.sqlite", rollout10Rel, "gpt-5.4-v10");

    // Non-matching decoys and a directory named state_99.sqlite must be ignored
    await writeFile(join(tempHome, "state_10.sqlite-wal"), "not-a-db", "utf8");
    await writeFile(join(tempHome, "state_10.sqlite-shm"), "not-a-db", "utf8");
    await writeFile(join(tempHome, "state_backup.sqlite"), "not-a-db", "utf8");
    await writeFile(join(tempHome, "state_.sqlite"), "not-a-db", "utf8");
    await mkdir(join(tempHome, "state_99.sqlite"));

    const found = await findStateDatabases(tempHome);
    assert.deepEqual(
      found.map(p => p.slice(tempHome.length + 1)),
      ["state_10.sqlite", "state_6.sqlite", "state_5.sqlite", "state_2.sqlite"],
    );

    // Must select state_10.sqlite (10 > 6 > 5 > 2 numerically, not lexicographically)
    clearSessionCache();
    const usageV10 = await conversationUsage(SAMPLE_THREAD_ID, { codexHome: tempHome });
    assert.equal(usageV10.status, "ok");
    assert.equal(usageV10.turn.id, "turn-v10");
    assert.equal(usageV10.model, "gpt-5.4-v10");

    // Corrupt state_12.sqlite placed above state_10.sqlite -> degrades safely to state_10.sqlite
    await writeFile(join(tempHome, "state_12.sqlite"), "corrupted-sqlite-bytes", "utf8");
    const usageFallback = await conversationUsage(SAMPLE_THREAD_ID, { codexHome: tempHome });
    assert.equal(usageFallback.status, "ok");
    assert.equal(usageFallback.turn.id, "turn-v10");
    assert.equal(usageFallback.model, "gpt-5.4-v10");
  } finally {
    await rm(tempHome, { recursive: true, force: true });
  }
});

test("v0.4.2 #3: SQLite state DB, schema, and thread path cache hits and invalidates on path loss, mtime change, or DB upgrade", async () => {
  clearSessionCache();
  const tempHome = await mkdtemp(join(tmpdir(), "codex-usage-meter-cache-"));
  try {
    const sessionsDir = join(tempHome, "sessions", "2025", "12", "31");
    const archivedDir = join(tempHome, "archived_sessions");
    await mkdir(sessionsDir, { recursive: true });
    await mkdir(archivedDir, { recursive: true });

    const threadA = "00000000-0000-4000-8000-0000000000a1";
    const threadB = "00000000-0000-4000-8000-0000000000b2";
    const rolloutARel = join("sessions", "2025", "12", "31", "rollout-a.jsonl");
    const rolloutBRel = join("sessions", "2025", "12", "31", "rollout-b.jsonl");

    const writeSimpleRollout = async (relPath, tid, turnId, outputTokens) => {
      await writeFile(
        join(tempHome, relPath),
        [
          JSON.stringify({
            timestamp: "2025-12-31T10:00:00.000Z",
            type: "session_meta",
            payload: { id: tid, model_provider: "openai" },
          }),
          JSON.stringify({
            timestamp: "2025-12-31T10:00:01.000Z",
            type: "event_msg",
            payload: { type: "task_started", turn_id: turnId, started_at: 1767175201 },
          }),
          JSON.stringify({
            timestamp: "2025-12-31T10:00:11.000Z",
            type: "token_usage_record",
            payload: {
              thread_id: tid,
              turn_id: turnId,
              model: "gpt-5.4",
              turn_token_usage: { input_tokens: 2000, cached_input_tokens: 1000, output_tokens: outputTokens, total_tokens: 2000 + outputTokens },
              thread_token_usage: { input_tokens: 2000, cached_input_tokens: 1000, output_tokens: outputTokens, total_tokens: 2000 + outputTokens },
            },
          }),
          JSON.stringify({
            timestamp: "2025-12-31T10:00:11.000Z",
            type: "event_msg",
            payload: { type: "task_complete", turn_id: turnId, duration_ms: 10000 },
          }),
        ].join("\n") + "\n",
        "utf8",
      );
    };

    await writeSimpleRollout(rolloutARel, threadA, "turn-a1", 400);
    await writeSimpleRollout(rolloutBRel, threadB, "turn-b1", 600);

    const db5Path = join(tempHome, "state_5.sqlite");
    const db5 = new DatabaseSync(db5Path);
    db5.exec(`
      CREATE TABLE threads (
        id TEXT PRIMARY KEY,
        rollout_path TEXT NOT NULL,
        model TEXT,
        model_provider TEXT
      );
    `);
    db5.prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
      .run(threadA, rolloutARel, "gpt-5.4", "openai");
    db5.prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
      .run(threadB, rolloutBRel, "gpt-5.4", "openai");
    db5.close();

    // 1. First read of threadA: scans dir, opens DB, probes schema
    const firstA = await conversationUsage(threadA, { codexHome: tempHome });
    assert.equal(firstA.status, "ok");
    assert.equal(firstA.turn.outputTokens, 400);
    assert.ok(typeof firstA.activity.fileMtimeMs === "number" && firstA.activity.fileSize > 0);
    let stats = getStateCacheStats();
    assert.equal(stats.dirScans, 1);
    assert.equal(stats.dbOpens, 1);
    assert.equal(stats.schemaProbes, 1);
    assert.equal(stats.threadHits, 0);

    // 2. Repeated poll of threadA: full cache hit (ZERO extra dir scans, DB opens, or schema probes)
    const secondA = await conversationUsage(threadA, { codexHome: tempHome });
    assert.equal(secondA.status, "ok");
    assert.equal(secondA.turn.outputTokens, 400);
    stats = getStateCacheStats();
    assert.equal(stats.dirScans, 1);
    assert.equal(stats.dbOpens, 1);
    assert.equal(stats.schemaProbes, 1);
    assert.equal(stats.threadHits, 1);

    // 3. First read of threadB in the SAME unchanged DB: opens DB once, REUSES cached schema (no extra pragma!)
    const firstB = await conversationUsage(threadB, { codexHome: tempHome });
    assert.equal(firstB.status, "ok");
    assert.equal(firstB.turn.outputTokens, 600);
    stats = getStateCacheStats();
    assert.equal(stats.dirScans, 1);
    assert.equal(stats.dbOpens, 2);
    assert.equal(stats.schemaProbes, 1);

    // 4. Cached rollout_path archived/moved & DB updated -> invalidates and recovers automatically
    const archivedARel = join("archived_sessions", "rollout-a.jsonl");
    await rename(join(tempHome, rolloutARel), join(tempHome, archivedARel));
    const db5Update = new DatabaseSync(db5Path);
    db5Update.prepare("UPDATE threads SET rollout_path = ? WHERE id = ?").run(archivedARel, threadA);
    db5Update.close();
    const futureTime = new Date(Date.now() + 5000);
    await utimes(db5Path, futureTime, futureTime);

    const archivedA = await conversationUsage(threadA, { codexHome: tempHome });
    assert.equal(archivedA.status, "ok");
    assert.equal(archivedA.turn.outputTokens, 400);
    stats = getStateCacheStats();
    assert.ok(stats.invalidations >= 1);
    assert.ok(stats.dbOpens >= 3);

    // 5. Upgrade to state_10.sqlite (new higher-version file in codexHome) -> rescans and switches
    const rolloutA10Rel = join("sessions", "2025", "12", "31", "rollout-a-v10.jsonl");
    await writeSimpleRollout(rolloutA10Rel, threadA, "turn-a10", 950);
    const db10Path = join(tempHome, "state_10.sqlite");
    const db10 = new DatabaseSync(db10Path);
    db10.exec(`
      CREATE TABLE threads (
        id TEXT PRIMARY KEY,
        rollout_path TEXT NOT NULL,
        model TEXT,
        model_provider TEXT
      );
    `);
    db10.prepare("INSERT INTO threads (id, rollout_path, model, model_provider) VALUES (?, ?, ?, ?)")
      .run(threadA, rolloutA10Rel, "gpt-5.4", "openai");
    db10.close();
    const newerDirTime = new Date(Date.now() + 10000);
    await utimes(tempHome, newerDirTime, newerDirTime);

    const upgradedA = await conversationUsage(threadA, { codexHome: tempHome });
    assert.equal(upgradedA.status, "ok");
    assert.equal(upgradedA.turn.id, "turn-a10");
    assert.equal(upgradedA.turn.outputTokens, 950);

    // 6. Cached rollout_path disappears on disk without modifying DB mtime -> triggers cache invalidation & re-probe
    const statsBeforeMissing = getStateCacheStats();
    await rm(join(tempHome, rolloutA10Rel));
    const missingA = await conversationUsage(threadA, { codexHome: tempHome });
    assert.equal(missingA.status, "not_found");
    const statsAfterMissing = getStateCacheStats();
    assert.ok(statsAfterMissing.invalidations > statsBeforeMissing.invalidations);
    assert.ok(statsAfterMissing.dbOpens > statsBeforeMissing.dbOpens);
  } finally {
    await rm(tempHome, { recursive: true, force: true });
  }
});

test("v0.4.2 #8: notifications/cancelled suppresses in-flight response without leaking state", async () => {
  const sampleResult = await readRolloutFile(FIXTURE_PATH, { threadId: SAMPLE_THREAD_ID });

  // Part 1: Direct handler verification (deferred resolve, deferred reject, ID reuse, unknown requestId)
  const deferredByCall = [];
  const handle = createMcpHandler({
    getUsage: async () =>
      new Promise((resolve, reject) => {
        deferredByCall.push({ resolve, reject });
      }),
  });

  const call1Promise = handle({
    id: 10,
    method: "tools/call",
    params: { name: TOOL_NAME, arguments: {}, _meta: { thread_id: SAMPLE_THREAD_ID } },
  });
  const cancel1Res = await handle({
    method: "notifications/cancelled",
    params: { requestId: 10, reason: "user_cancelled" },
  });
  assert.equal(cancel1Res, null);
  deferredByCall[0].resolve(sampleResult);
  assert.equal(await call1Promise, null);

  // Reusing id=10 later must NOT remain suppressed (proves cleanup / no memory leak)
  const call1ReusePromise = handle({
    id: 10,
    method: "tools/call",
    params: { name: TOOL_NAME, arguments: {}, _meta: { thread_id: SAMPLE_THREAD_ID } },
  });
  deferredByCall[1].resolve(sampleResult);
  const reuseRes = await call1ReusePromise;
  assert.equal(reuseRes.id, 10);
  assert.equal(reuseRes.result.structuredContent.status, "ok");

  // Cancelling an unknown requestId must be silent and must NOT taint future requests with that ID
  assert.equal(
    await handle({ method: "notifications/cancelled", params: { requestId: 999 } }),
    null,
  );
  const call999Promise = handle({
    id: 999,
    method: "tools/call",
    params: { name: TOOL_NAME, arguments: {}, _meta: { thread_id: SAMPLE_THREAD_ID } },
  });
  deferredByCall[2].resolve(sampleResult);
  const res999 = await call999Promise;
  assert.equal(res999.id, 999);

  // Cancelling an in-flight request that subsequently rejects suppresses the error response
  const callErrPromise = handle({
    id: "req-err",
    method: "tools/call",
    params: { name: TOOL_NAME, arguments: {}, _meta: { thread_id: SAMPLE_THREAD_ID } },
  });
  assert.equal(
    await handle({ method: "notifications/cancelled", params: { requestId: "req-err" } }),
    null,
  );
  deferredByCall[3].reject(new Error("boom after cancel"));
  assert.equal(await callErrPromise, null);

  // Part 2: Stdio stream verification via startStdioServer (no stdout output for cancelled request or notifications)
  const input = new PassThrough();
  const output = new PassThrough();
  let stdout = "";
  output.on("data", chunk => {
    stdout += chunk.toString("utf8");
  });

  let releaseSlowCall;
  const slowCallStarted = new Promise(resolve => {
    const rl = startStdioServer({
      input,
      output,
      getUsage: () =>
        new Promise(resolveUsage => {
          releaseSlowCall = () => resolveUsage(sampleResult);
          resolve();
        }),
    });
    input.on("end", () => rl.close());
  });

  input.write(
    `${JSON.stringify({
      jsonrpc: "2.0",
      id: 21,
      method: "tools/call",
      params: { name: TOOL_NAME, arguments: {}, _meta: { thread_id: SAMPLE_THREAD_ID } },
    })}\n`,
  );
  await slowCallStarted;

  input.write(`${JSON.stringify({ jsonrpc: "2.0", method: "notifications/cancelled", params: { requestId: 21 } })}\n`);
  input.write(`${JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" })}\n`);
  input.write(`${JSON.stringify({ jsonrpc: "2.0", id: 22, method: "ping" })}\n`);

  releaseSlowCall();
  await new Promise(resolve => setTimeout(resolve, 25));
  input.end();

  const lines = stdout
    .trim()
    .split(/\r?\n/)
    .filter(Boolean)
    .map(line => JSON.parse(line));
  assert.equal(lines.length, 1);
  assert.deepEqual(lines[0], { jsonrpc: "2.0", id: 22, result: {} });
});

test("v0.4.2 #6: UI idle sleep policy transitions, activity wake-up, manual wake, and version/engines alignment", async () => {
  // Verify package.json engines.node >=22.12.0 and unified version 0.4.2
  const pkg = JSON.parse(await readFile(join(REPO_ROOT, "package.json"), "utf8"));
  const plugin = JSON.parse(await readFile(join(REPO_ROOT, "plugin.json"), "utf8"));
  assert.equal(pkg.version, "0.4.2");
  assert.equal(pkg.engines.node, ">=22.12.0");
  assert.equal(plugin.version, "0.4.2");
  assert.equal(SERVER_VERSION, "0.4.2");
  assert.equal(METRICS_VERSION, "0.4.2");

  // Load real ui/panel.js in a sandboxed VM (preview mode) to test its pure sleep policy directly
  const panelSource = await readFile(join(REPO_ROOT, "ui", "panel.js"), "utf8");
  const mockSleepBanner = { hidden: true, listeners: new Map(), addEventListener(evt, fn) { this.listeners.set(evt, fn); } };
  const context = {
    window: { __CODEX_USAGE_PREVIEW__: true },
    document: {
      hidden: false,
      getElementById: id => (id === "sleep-banner" ? mockSleepBanner : null),
      createElement: () => ({}),
      createDocumentFragment: () => ({}),
    },
    Intl,
    Date,
    setTimeout,
    clearTimeout,
  };
  vm.runInNewContext(panelSource, context, { filename: "ui/panel.js" });

  const panelApi = context.window.__codexUsagePanel;
  assert.equal(panelApi.version, "0.4.2");
  const {
    POLL_INTERVAL_MS,
    IDLE_SLEEP_THRESHOLD_MS,
    SLEEP_PROBE_INTERVAL_MS,
    createIdleSleepState,
    evaluateSleepTransition,
    evaluateSleepErrorTransition,
    wakeFromSleep,
  } = panelApi.sleepPolicy;

  assert.equal(POLL_INTERVAL_MS, 2000);
  assert.equal(IDLE_SLEEP_THRESHOLD_MS, 60000);
  assert.ok(SLEEP_PROBE_INTERVAL_MS >= 15000);

  const idlePayload = {
    status: "ok",
    threadId: SAMPLE_THREAD_ID,
    model: "gpt-5.4",
    provider: "openai",
    turn: { id: "turn-1", inProgress: false, durationMs: 12000, outputTokens: 500, inputTokens: 4000, reasoningOutputTokens: 100 },
    session: { totalTokens: 4500, outputTokens: 500, inputTokens: 4000 },
    models: [{ model: "gpt-5.4" }],
    warnings: [],
    activity: { fileMtimeMs: 1767175212000, fileSize: 1024, lastEventAtMs: 1767175212000 },
  };

  // 1. First observation records signature and stays awake
  let state = createIdleSleepState(1000);
  let t = evaluateSleepTransition(state, idlePayload, 1000);
  state = t.nextState;
  assert.equal(state.sleeping, false);
  assert.equal(t.nextPollDelayMs, POLL_INTERVAL_MS);

  // 2. Just before 60s threshold -> still awake
  t = evaluateSleepTransition(state, idlePayload, 1000 + IDLE_SLEEP_THRESHOLD_MS - 1);
  state = t.nextState;
  assert.equal(state.sleeping, false);
  assert.equal(t.enteredSleep, false);
  assert.equal(t.nextPollDelayMs, POLL_INTERVAL_MS);

  // 3. At 60s idle with no change and inProgress=false -> enters sleep mode
  t = evaluateSleepTransition(state, idlePayload, 1000 + IDLE_SLEEP_THRESHOLD_MS);
  state = t.nextState;
  assert.equal(state.sleeping, true);
  assert.equal(t.enteredSleep, true);
  assert.equal(t.nextPollDelayMs, SLEEP_PROBE_INTERVAL_MS);

  // 4. Subsequent unchanged probe while sleeping stays in sleep mode
  t = evaluateSleepTransition(state, idlePayload, 1000 + IDLE_SLEEP_THRESHOLD_MS + SLEEP_PROBE_INTERVAL_MS);
  state = t.nextState;
  assert.equal(state.sleeping, true);
  assert.equal(t.enteredSleep, false);
  assert.equal(t.wokeUp, false);
  assert.equal(t.nextPollDelayMs, SLEEP_PROBE_INTERVAL_MS);

  // 5. File mtime change wakes automatically and restores 2s polling
  const mtimeUpdatedPayload = {
    ...idlePayload,
    activity: { ...idlePayload.activity, fileMtimeMs: 1767175300000 },
  };
  t = evaluateSleepTransition(state, mtimeUpdatedPayload, 100000);
  state = t.nextState;
  assert.equal(state.sleeping, false);
  assert.equal(t.wokeUp, true);
  assert.equal(t.nextPollDelayMs, POLL_INTERVAL_MS);

  // 6. Active turn (inProgress=true) NEVER enters sleep even after 5 minutes
  const livePayload = {
    ...mtimeUpdatedPayload,
    turn: { ...mtimeUpdatedPayload.turn, inProgress: true },
  };
  t = evaluateSleepTransition(state, livePayload, 102000);
  state = t.nextState;
  t = evaluateSleepTransition(state, livePayload, 402000);
  state = t.nextState;
  assert.equal(state.sleeping, false);
  assert.equal(t.nextPollDelayMs, POLL_INTERVAL_MS);

  // 7. Manual wake clears sleep and grants a fresh 60s active polling window
  const sleepingState = evaluateSleepTransition(
    evaluateSleepTransition(createIdleSleepState(1000), idlePayload, 1000).nextState,
    idlePayload,
    70000,
  ).nextState;
  assert.equal(sleepingState.sleeping, true);

  const wokenState = wakeFromSleep(sleepingState, 80000);
  assert.equal(wokenState.sleeping, false);
  const afterWakeUnchanged = evaluateSleepTransition(wokenState, idlePayload, 100000);
  assert.equal(afterWakeUnchanged.nextState.sleeping, false);
  assert.equal(afterWakeUnchanged.nextPollDelayMs, POLL_INTERVAL_MS);
  const afterWakeExpired = evaluateSleepTransition(wokenState, idlePayload, 80000 + IDLE_SLEEP_THRESHOLD_MS);
  assert.equal(afterWakeExpired.nextState.sleeping, true);
  assert.equal(afterWakeExpired.nextPollDelayMs, SLEEP_PROBE_INTERVAL_MS);

  // 8. Repeated RPC errors eventually back off to sleep too
  const errTransition = evaluateSleepErrorTransition(wokenState, 80000 + IDLE_SLEEP_THRESHOLD_MS);
  assert.equal(errTransition.nextState.sleeping, true);
  assert.equal(errTransition.enteredSleep, true);
  assert.equal(errTransition.nextPollDelayMs, SLEEP_PROBE_INTERVAL_MS);

  // 9. Sleep banner toggle & click in preview
  panelApi.setSleepState(true);
  assert.equal(mockSleepBanner.hidden, false);
  mockSleepBanner.listeners.get("click")();
  assert.equal(mockSleepBanner.hidden, true);
});

test("v0.4.2 #6: live panel runtime pauses when hidden, enters sleep after 60s, and wakes on click/focus/visibility/push", async () => {
  const panelSource = await readFile(join(REPO_ROOT, "ui", "panel.js"), "utf8");
  let fakeNow = 100000;
  let nextTimerId = 1;
  const activeTimers = new Map();
  const windowListeners = new Map();
  const documentListeners = new Map();
  const elements = new Map();
  const parentMessages = [];

  function makeElement(id) {
    const listeners = new Map();
    const elem = {
      id,
      hidden: id === "sleep-banner" || id === "content" || id === "warnings" || id === "notice",
      textContent: "",
      title: "",
      open: false,
      style: { width: "", setProperty() {} },
      dataset: {},
      classList: { toggle() {} },
      appendChild() {},
      setAttribute() {},
      addEventListener(type, fn) {
        listeners.set(type, fn);
      },
      trigger(type) {
        const fn = listeners.get(type);
        if (fn) fn();
      },
    };
    elements.set(id, elem);
    return elem;
  }

  const sleepBanner = makeElement("sleep-banner");
  const mockParent = {
    postMessage(msg) {
      parentMessages.push(msg);
    },
  };
  const mockWindow = {
    parent: mockParent,
    addEventListener(type, fn) {
      if (!windowListeners.has(type)) windowListeners.set(type, []);
      windowListeners.get(type).push(fn);
    },
  };
  const mockDocument = {
    hidden: false,
    documentElement: { dataset: {}, style: { setProperty() {} } },
    getElementById(id) {
      return elements.get(id) ?? makeElement(id);
    },
    createElement: () => makeElement("dynamic"),
    createDocumentFragment: () => ({ appendChild() {} }),
    addEventListener(type, fn) {
      if (!documentListeners.has(type)) documentListeners.set(type, []);
      documentListeners.get(type).push(fn);
    },
  };

  const FakeDate = class extends Date {
    static now() {
      return fakeNow;
    }
  };

  function fakeSetTimeout(fn, delay) {
    const id = nextTimerId++;
    activeTimers.set(id, { fn, delay });
    return id;
  }

  function fakeClearTimeout(id) {
    activeTimers.delete(id);
  }

  function emitWindow(type, event = {}) {
    for (const fn of windowListeners.get(type) ?? []) {
      fn(event);
    }
  }

  function emitDocument(type) {
    for (const fn of documentListeners.get(type) ?? []) {
      fn();
    }
  }

  function respondRpc(id, result) {
    emitWindow("message", {
      source: mockParent,
      origin: "https://codex.local",
      data: { jsonrpc: "2.0", id, result },
    });
  }

  function flushMicrotasks() {
    return new Promise(resolve => setImmediate(resolve));
  }

  const context = {
    window: mockWindow,
    document: mockDocument,
    Intl,
    Date: FakeDate,
    setTimeout: fakeSetTimeout,
    clearTimeout: fakeClearTimeout,
  };
  vm.runInNewContext(panelSource, context, { filename: "ui/panel.js" });

  // 1. Complete ui/initialize handshake
  assert.equal(parentMessages.length, 1);
  assert.equal(parentMessages[0].method, "ui/initialize");
  respondRpc(parentMessages[0].id, { hostContext: { theme: "dark" } });
  await flushMicrotasks();

  // Should send ui/notifications/initialized and schedule immediate refresh (delay 0)
  assert.equal(parentMessages[1].method, "ui/notifications/initialized");
  assert.equal(activeTimers.size, 1);
  let [[timerId, timerEntry]] = [...activeTimers.entries()];
  assert.equal(timerEntry.delay, 0);

  const idleResult = {
    structuredContent: {
      version: "0.4.2",
      status: "ok",
      message: null,
      threadId: SAMPLE_THREAD_ID,
      model: "gpt-5.4",
      provider: "openai",
      turn: { id: "turn-1", inProgress: false, durationMs: 10000, outputTokens: 500, inputTokens: 4000, reasoningOutputTokens: 100 },
      session: { totalTokens: 4500, outputTokens: 500, inputTokens: 4000 },
      models: [{ model: "gpt-5.4", requests: 1, inputTokens: 4000, outputTokens: 500, totalTokens: 4500 }],
      warnings: [],
      activity: { fileMtimeMs: 1767175210000, fileSize: 2048, lastEventAtMs: 1767175210000 },
    },
  };

  // Run initial refresh -> schedules 2000ms active poll
  activeTimers.delete(timerId);
  timerEntry.fn();
  const call1 = parentMessages.at(-1);
  assert.equal(call1.method, "tools/call");
  respondRpc(call1.id, idleResult);
  await flushMicrotasks();
  assert.equal(sleepBanner.hidden, true);
  [[timerId, timerEntry]] = [...activeTimers.entries()];
  assert.equal(timerEntry.delay, 2000);

  // 2. Advance 60s with identical idle payload -> enters sleep mode (30000ms probe, banner visible)
  fakeNow += 60000;
  activeTimers.delete(timerId);
  timerEntry.fn();
  const call2 = parentMessages.at(-1);
  respondRpc(call2.id, idleResult);
  await flushMicrotasks();
  assert.equal(sleepBanner.hidden, false);
  [[timerId, timerEntry]] = [...activeTimers.entries()];
  assert.equal(timerEntry.delay, 30000);

  // 3. Page hidden -> pauses all timers (0 active timers)
  mockDocument.hidden = true;
  emitDocument("visibilitychange");
  assert.equal(activeTimers.size, 0);

  // 4. Page visible again -> wakes up and schedules immediate refresh (0ms)
  mockDocument.hidden = false;
  fakeNow += 5000;
  emitDocument("visibilitychange");
  assert.equal(sleepBanner.hidden, true);
  [[timerId, timerEntry]] = [...activeTimers.entries()];
  assert.equal(timerEntry.delay, 0);

  // Run poll and let it sleep again after 60s
  activeTimers.delete(timerId);
  timerEntry.fn();
  respondRpc(parentMessages.at(-1).id, idleResult);
  await flushMicrotasks();
  [[timerId, timerEntry]] = [...activeTimers.entries()];
  fakeNow += 60000;
  activeTimers.delete(timerId);
  timerEntry.fn();
  respondRpc(parentMessages.at(-1).id, idleResult);
  await flushMicrotasks();
  assert.equal(sleepBanner.hidden, false);

  // 5. Window focus while sleeping -> wakes immediately (0ms)
  fakeNow += 1000;
  emitWindow("focus");
  assert.equal(sleepBanner.hidden, true);
  [[timerId, timerEntry]] = [...activeTimers.entries()];
  assert.equal(timerEntry.delay, 0);

  // Let it sleep again, then wake via click on #sleep-banner
  activeTimers.delete(timerId);
  timerEntry.fn();
  respondRpc(parentMessages.at(-1).id, idleResult);
  await flushMicrotasks();
  [[timerId, timerEntry]] = [...activeTimers.entries()];
  fakeNow += 60000;
  activeTimers.delete(timerId);
  timerEntry.fn();
  respondRpc(parentMessages.at(-1).id, idleResult);
  await flushMicrotasks();
  assert.equal(sleepBanner.hidden, false);

  // 6. Click #sleep-banner -> wakes immediately (0ms)
  fakeNow += 1000;
  sleepBanner.trigger("click");
  assert.equal(sleepBanner.hidden, true);
  [[timerId, timerEntry]] = [...activeTimers.entries()];
  assert.equal(timerEntry.delay, 0);

  // Let it sleep one more time, then wake via host tool-result push with inProgress=true
  activeTimers.delete(timerId);
  timerEntry.fn();
  respondRpc(parentMessages.at(-1).id, idleResult);
  await flushMicrotasks();
  [[timerId, timerEntry]] = [...activeTimers.entries()];
  fakeNow += 60000;
  activeTimers.delete(timerId);
  timerEntry.fn();
  respondRpc(parentMessages.at(-1).id, idleResult);
  await flushMicrotasks();
  assert.equal(sleepBanner.hidden, false);

  // 7. Host push with inProgress=true -> auto-exits sleep and resumes 2000ms polling
  fakeNow += 2000;
  emitWindow("message", {
    source: mockParent,
    origin: "https://codex.local",
    data: {
      jsonrpc: "2.0",
      method: "ui/notifications/tool-result",
      params: {
        structuredContent: {
          ...idleResult.structuredContent,
          turn: { ...idleResult.structuredContent.turn, inProgress: true },
        },
      },
    },
  });
  assert.equal(sleepBanner.hidden, true);
  [[timerId, timerEntry]] = [...activeTimers.entries()];
  assert.equal(timerEntry.delay, 2000);
});
