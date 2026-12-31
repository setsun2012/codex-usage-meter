import { access, open, readdir, realpath, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import {
  ConversationMetrics,
  METRICS_VERSION,
  createUsageEnvelope,
  isNonModelItemType,
} from "./metrics.mjs";

const THREAD_ID_PATTERN = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;
const STATE_DB_FILENAME_PATTERN = /^state_(\d+)\.sqlite$/i;
const OPTIONAL_THREAD_COLUMNS = ["attached_thread_parent_id", "model", "model_provider"];
const RELEVANT_RECORD_MARKERS = [
  "token_usage_record",
  "token_count",
  "task_started",
  "task_complete",
  "item_completed",
  "turn_context",
  "session_meta",
  "turn_aborted",
];
const MAX_HEADER_BYTES = 1024 * 1024;
const READ_CHUNK_BYTES = 128 * 1024;
const MAX_CACHED_SESSIONS = 8;
const MAX_CACHED_STATE_DBS = 8;
const MAX_CACHED_THREADS_PER_DB = 64;
const SQLITE_TIMEOUT_MS = 1000;

const cachedSessions = new Map();
const stateDbCache = new Map();
const pendingReads = new Map();

const stateCacheStats = {
  dirScans: 0,
  dbOpens: 0,
  schemaProbes: 0,
  threadHits: 0,
  threadMisses: 0,
  invalidations: 0,
};

export function clearSessionCache() {
  cachedSessions.clear();
  stateDbCache.clear();
  stateCacheStats.dirScans = 0;
  stateCacheStats.dbOpens = 0;
  stateCacheStats.schemaProbes = 0;
  stateCacheStats.threadHits = 0;
  stateCacheStats.threadMisses = 0;
  stateCacheStats.invalidations = 0;
}

export function getStateCacheStats() {
  return { ...stateCacheStats };
}

function defaultCodexHome() {
  return process.env.CODEX_HOME || join(homedir(), ".codex");
}

async function fileExists(filePath) {
  try {
    await access(filePath);
    return true;
  } catch {
    return false;
  }
}

function parseStateDbVersion(fileName) {
  if (typeof fileName !== "string") return null;
  const match = STATE_DB_FILENAME_PATTERN.exec(fileName);
  if (!match) return null;
  try {
    return BigInt(match[1]);
  } catch {
    return null;
  }
}

function arraysEqual(left, right) {
  if (left.length !== right.length) return false;
  for (let i = 0; i < left.length; i += 1) {
    if (left[i] !== right[i]) return false;
  }
  return true;
}

function setBoundedMapEntry(map, key, value, maxSize) {
  map.delete(key);
  map.set(key, value);
  if (map.size > maxSize) {
    map.delete(map.keys().next().value);
  }
}

function invalidateStateCache(codexHome) {
  const cacheKey = resolve(codexHome);
  if (stateDbCache.delete(cacheKey)) {
    stateCacheStats.invalidations += 1;
  }
}

async function getDirSignature(dirPath) {
  try {
    const info = await stat(dirPath);
    if (!info.isDirectory()) return null;
    return `${info.dev}:${info.ino}:${info.mtimeMs}:${info.ctimeMs}`;
  } catch (error) {
    if (error.code === "ENOENT" || error.code === "ENOTDIR") return null;
    throw error;
  }
}

async function getDbFileSignature(dbPath) {
  try {
    const info = await stat(dbPath);
    if (!info.isFile()) return null;
    let walSig = "-";
    try {
      const walInfo = await stat(`${dbPath}-wal`);
      if (walInfo.isFile()) {
        walSig = `${walInfo.size}:${walInfo.mtimeMs}:${walInfo.ctimeMs}`;
      }
    } catch (error) {
      if (error.code !== "ENOENT" && error.code !== "ENOTDIR") throw error;
    }
    return `${info.dev}:${info.ino}:${info.size}:${info.mtimeMs}:${info.ctimeMs}|${walSig}`;
  } catch (error) {
    if (error.code === "ENOENT" || error.code === "ENOTDIR") return null;
    throw error;
  }
}

/**
 * Scan codexHome for state_<N>.sqlite files sorted by numeric version descending.
 */
export async function findStateDatabases(codexHome) {
  stateCacheStats.dirScans += 1;
  let entries;
  try {
    entries = await readdir(codexHome, { withFileTypes: true });
  } catch (error) {
    if (error.code === "ENOENT" || error.code === "ENOTDIR") return [];
    throw error;
  }

  const candidates = [];
  for (const entry of entries) {
    if (entry.isDirectory()) continue;
    const version = parseStateDbVersion(entry.name);
    if (version === null) continue;
    candidates.push({ name: entry.name, version });
  }

  candidates.sort((a, b) => {
    if (a.version !== b.version) return a.version > b.version ? -1 : 1;
    if (a.name.length !== b.name.length) return a.name.length - b.name.length;
    return a.name.localeCompare(b.name);
  });

  return candidates.map(item => join(codexHome, item.name));
}

function probeThreadsColumns(database) {
  stateCacheStats.schemaProbes += 1;
  const cols = new Set(
    database
      .prepare("SELECT name FROM pragma_table_info('threads')")
      .all()
      .map(row => row.name),
  );
  if (!cols.has("rollout_path")) return null;

  const selectCols = ["rollout_path"];
  for (const col of OPTIONAL_THREAD_COLUMNS) {
    if (cols.has(col)) selectCols.push(col);
  }
  return selectCols;
}

function queryThreadRow(dbPath, selectCols, threadId) {
  let database = null;
  try {
    stateCacheStats.dbOpens += 1;
    database = new DatabaseSync(dbPath, { readOnly: true, timeout: SQLITE_TIMEOUT_MS });
    const row = database
      .prepare(`SELECT ${selectCols.join(", ")} FROM threads WHERE id = ?`)
      .get(threadId) ?? null;
    return row ? { ...row } : null;
  } finally {
    if (database) database.close();
  }
}

async function lookupStateThread(codexHome, threadId, { bypassCache = false, forceRefresh = false } = {}) {
  const cacheKey = resolve(codexHome);
  const dirSig = await getDirSignature(codexHome);
  if (!dirSig) {
    stateDbCache.delete(cacheKey);
    return { row: null, fromCache: false };
  }

  let entry = bypassCache || forceRefresh ? null : stateDbCache.get(cacheKey);
  let countedMiss = false;
  let preScannedCandidates = null;

  if (entry) {
    if (entry.dirSig !== dirSig) {
      const nextCandidates = await findStateDatabases(codexHome);
      if (!arraysEqual(entry.candidates, nextCandidates)) {
        stateDbCache.delete(cacheKey);
        stateCacheStats.invalidations += 1;
        entry = null;
        preScannedCandidates = nextCandidates;
      } else {
        entry.dirSig = dirSig;
      }
    }
  }

  if (entry && entry.skippedHigherSigs?.length > 0) {
    for (const skipped of entry.skippedHigherSigs) {
      const currentSig = await getDbFileSignature(skipped.path);
      if (currentSig !== skipped.sig) {
        stateDbCache.delete(cacheKey);
        stateCacheStats.invalidations += 1;
        entry = null;
        break;
      }
    }
  }

  if (entry) {
    if (entry.dbPath === null) {
      setBoundedMapEntry(stateDbCache, cacheKey, entry, MAX_CACHED_STATE_DBS);
      return { row: null, fromCache: true };
    }

    const currentDbSig = await getDbFileSignature(entry.dbPath);
    if (!currentDbSig || currentDbSig !== entry.dbSig) {
      stateDbCache.delete(cacheKey);
      stateCacheStats.invalidations += 1;
      entry = null;
    } else if (entry.threads.has(threadId)) {
      const cachedRow = entry.threads.get(threadId);
      setBoundedMapEntry(entry.threads, threadId, cachedRow, MAX_CACHED_THREADS_PER_DB);
      setBoundedMapEntry(stateDbCache, cacheKey, entry, MAX_CACHED_STATE_DBS);
      stateCacheStats.threadHits += 1;
      return { row: { ...cachedRow }, fromCache: true };
    } else if (entry.selectCols) {
      countedMiss = true;
      stateCacheStats.threadMisses += 1;
      try {
        const row = queryThreadRow(entry.dbPath, entry.selectCols, threadId);
        if (row?.rollout_path) {
          setBoundedMapEntry(entry.threads, threadId, row, MAX_CACHED_THREADS_PER_DB);
        }
        setBoundedMapEntry(stateDbCache, cacheKey, entry, MAX_CACHED_STATE_DBS);
        return { row: row ? { ...row } : null, fromCache: false };
      } catch {
        // Schema or DB state changed unexpectedly; invalidate and fall through to full re-probe.
        stateDbCache.delete(cacheKey);
        stateCacheStats.invalidations += 1;
        entry = null;
      }
    }
  }

  if (!countedMiss) {
    stateCacheStats.threadMisses += 1;
  }

  const candidates = preScannedCandidates ?? (await findStateDatabases(codexHome));
  if (candidates.length === 0) {
    if (!bypassCache) {
      setBoundedMapEntry(
        stateDbCache,
        cacheKey,
        {
          dirSig,
          candidates: [],
          dbPath: null,
          dbSig: null,
          selectCols: null,
          skippedHigherSigs: [],
          threads: new Map(),
        },
        MAX_CACHED_STATE_DBS,
      );
    }
    return { row: null, fromCache: false };
  }

  let lastError = null;
  const skippedHigherSigs = [];
  for (const candidatePath of candidates) {
    const dbSig = await getDbFileSignature(candidatePath);
    if (!dbSig) {
      skippedHigherSigs.push({ path: candidatePath, sig: null });
      continue;
    }

    let database = null;
    try {
      stateCacheStats.dbOpens += 1;
      database = new DatabaseSync(candidatePath, { readOnly: true, timeout: SQLITE_TIMEOUT_MS });
      const selectCols = probeThreadsColumns(database);
      if (!selectCols) {
        skippedHigherSigs.push({ path: candidatePath, sig: dbSig });
        continue;
      }

      const rawRow = database
        .prepare(`SELECT ${selectCols.join(", ")} FROM threads WHERE id = ?`)
        .get(threadId) ?? null;
      const row = rawRow ? { ...rawRow } : null;

      if (!bypassCache) {
        const threads = new Map();
        if (row?.rollout_path) {
          threads.set(threadId, row);
        }
        setBoundedMapEntry(
          stateDbCache,
          cacheKey,
          {
            dirSig,
            candidates,
            dbPath: candidatePath,
            dbSig,
            selectCols,
            skippedHigherSigs,
            threads,
          },
          MAX_CACHED_STATE_DBS,
        );
      }

      return { row: row ? { ...row } : null, fromCache: false };
    } catch (error) {
      lastError = error;
      skippedHigherSigs.push({ path: candidatePath, sig: dbSig });
    } finally {
      if (database) database.close();
    }
  }

  stateDbCache.delete(cacheKey);
  if (lastError) {
    throw lastError;
  }
  return { row: null, fromCache: false };
}

async function lookupThreadHistory(codexHome, threadId, targetTurnId = null) {
  const dbPath = join(codexHome, "thread_history_1.sqlite");
  if (!(await fileExists(dbPath))) return null;

  let database = null;
  try {
    database = new DatabaseSync(dbPath, { readOnly: true, timeout: SQLITE_TIMEOUT_MS });
    const turnTables = new Set(
      database
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table'")
        .all()
        .map(row => row.name),
    );
    if (!turnTables.has("thread_turns")) return null;

    const turnRow = targetTurnId
      ? (database
          .prepare(
            "SELECT turn_id, status, started_at, completed_at, duration_ms FROM thread_turns WHERE thread_id = ? AND turn_id = ? LIMIT 1",
          )
          .get(threadId, targetTurnId) ?? null)
      : (database
          .prepare(
            "SELECT turn_id, status, started_at, completed_at, duration_ms FROM thread_turns WHERE thread_id = ? ORDER BY rollout_ordinal DESC LIMIT 1",
          )
          .get(threadId) ?? null);
    if (!turnRow) return null;

    const nonModelIntervals = [];
    if (turnTables.has("thread_items")) {
      const items = database
        .prepare(
          "SELECT item_type, started_at_ms, completed_at_ms FROM thread_items WHERE thread_id = ? AND turn_id = ? AND started_at_ms IS NOT NULL AND completed_at_ms IS NOT NULL",
        )
        .all(threadId, turnRow.turn_id);
      for (const item of items) {
        if (isNonModelItemType(item.item_type) && item.completed_at_ms > item.started_at_ms) {
          nonModelIntervals.push([item.started_at_ms, item.completed_at_ms]);
        }
      }
    }

    return {
      turnId: turnRow.turn_id,
      status: turnRow.status,
      startedAt: turnRow.started_at ?? null,
      completedAt: turnRow.completed_at ?? null,
      durationMs: turnRow.duration_ms ?? null,
      nonModelIntervals,
    };
  } catch {
    return null;
  } finally {
    if (database) database.close();
  }
}

async function resolveSessionPath(codexHome, storedPath) {
  if (!storedPath || typeof storedPath !== "string") return null;
  let candidate;
  try {
    candidate = await realpath(resolve(codexHome, storedPath));
  } catch (error) {
    if (error.code === "ENOENT") return null;
    throw error;
  }
  if (extname(candidate).toLowerCase() !== ".jsonl") return null;

  for (const folder of ["sessions", "archived_sessions"]) {
    try {
      const base = await realpath(join(codexHome, folder));
      const rel = relative(base, candidate);
      if (rel && !isAbsolute(rel) && rel !== ".." && !rel.startsWith(`..${sep}`)) {
        return candidate;
      }
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }
  return null;
}

async function readSessionHeader(file, end, expectedThreadId = null) {
  const chunks = [];
  let offset = 0;
  const buffer = Buffer.allocUnsafe(16 * 1024);

  while (offset < Math.min(end, MAX_HEADER_BYTES)) {
    const length = Math.min(end - offset, MAX_HEADER_BYTES - offset, buffer.length);
    const { bytesRead } = await file.read(buffer, 0, length, offset);
    if (bytesRead === 0) break;
    const slice = buffer.subarray(0, bytesRead);
    const newline = slice.indexOf(10);
    if (newline < 0) {
      chunks.push(Buffer.from(slice));
      offset += bytesRead;
      continue;
    }
    chunks.push(slice.subarray(0, newline));
    try {
      const rawLine = Buffer.concat(chunks).toString("utf8").replace(/^\uFEFF/, "");
      const header = JSON.parse(rawLine);
      const id = header?.payload?.id;
      if (header?.type === "session_meta" && typeof id === "string") {
        if (!expectedThreadId || id.toLowerCase() === expectedThreadId.toLowerCase()) {
          return { offset: offset + newline + 1, header, threadId: id.toLowerCase() };
        }
      }
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
    }
    return { status: "error" };
  }

  return { status: end >= MAX_HEADER_BYTES ? "error" : "empty" };
}

function consumeLine(bytes, threadId, metrics) {
  if (bytes.length === 0) return;
  if (!RELEVANT_RECORD_MARKERS.some(marker => bytes.includes(marker))) return;
  let record;
  try {
    record = JSON.parse(bytes.toString("utf8").replace(/^\uFEFF/, ""));
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error;
    return;
  }
  metrics.append(record, threadId);
}

async function readAppendedRecords(file, end, entry, threadId, { includeUnterminatedTail = false } = {}) {
  const buffer = Buffer.allocUnsafe(READ_CHUNK_BYTES);
  let position = entry.offset;
  let fragments = [];

  while (position < end) {
    const { bytesRead } = await file.read(buffer, 0, Math.min(end - position, buffer.length), position);
    if (bytesRead === 0) break;
    const chunk = buffer.subarray(0, bytesRead);
    let start = 0;

    for (let newline = chunk.indexOf(10); newline >= 0; newline = chunk.indexOf(10, start)) {
      const tail = chunk.subarray(start, newline);
      if (fragments.length > 0) fragments.push(tail);
      consumeLine(fragments.length > 0 ? Buffer.concat(fragments) : tail, threadId, entry.metrics);
      fragments = [];
      start = newline + 1;
      entry.offset = position + start;
    }

    if (start < bytesRead) {
      fragments.push(Buffer.from(chunk.subarray(start)));
    }
    position += bytesRead;
  }

  if (includeUnterminatedTail && fragments.length > 0) {
    consumeLine(Buffer.concat(fragments), threadId, entry.metrics);
    entry.offset = position;
  }
}

/**
 * Stream-read any standalone rollout JSONL file (useful for fixtures and tests).
 */
export async function readRolloutFile(filePath, { threadId = null, nowMs = Date.now(), version = METRICS_VERSION } = {}) {
  let file;
  try {
    file = await open(filePath, "r");
    const stat = await file.stat();
    if (!stat.isFile()) {
      return createUsageEnvelope({
        version,
        status: "error",
        message: "rollout 路径不是普通文件。",
        threadId,
      });
    }

    const metrics = new ConversationMetrics();
    const headerResult = await readSessionHeader(file, stat.size, threadId);
    let resolvedThreadId = threadId ? threadId.toLowerCase() : null;
    let startOffset = 0;

    if (headerResult.header) {
      resolvedThreadId = resolvedThreadId ?? headerResult.threadId;
      metrics.append(headerResult.header, resolvedThreadId);
      startOffset = headerResult.offset;
    } else if (headerResult.status === "empty" && stat.size === 0) {
      return createUsageEnvelope({
        version,
        status: "empty",
        message: "等待 Codex 写入当前对话的用量。",
        threadId: resolvedThreadId,
        activity: {
          fileMtimeMs: Math.trunc(stat.mtimeMs),
          fileSize: stat.size,
          lastEventAtMs: null,
        },
      });
    }

    const entry = { offset: startOffset, metrics };
    await readAppendedRecords(file, stat.size, entry, resolvedThreadId, { includeUnterminatedTail: true });
    return metrics.snapshot({
      threadId: resolvedThreadId,
      version,
      nowMs,
      message: null,
      fileMtimeMs: stat.mtimeMs,
      fileSize: stat.size,
    });
  } catch (error) {
    if (error.code === "ENOENT") {
      return createUsageEnvelope({
        version,
        status: "not_found",
        message: "未找到指定的 rollout 日志文件。",
        threadId,
      });
    }
    return createUsageEnvelope({
      version,
      status: "error",
      message: "读取 rollout 日志失败。",
      threadId,
    });
  } finally {
    if (file) await file.close();
  }
}

async function readSession(codexHome, threadId, row, { nowMs, version, bypassCache = false, resolvedPath = undefined }) {
  let file;
  const cacheKey = `${codexHome}\0${threadId}`;

  try {
    const filePath = resolvedPath !== undefined
      ? resolvedPath
      : await resolveSessionPath(codexHome, row?.rollout_path);
    if (!filePath) {
      const historyTurn = await lookupThreadHistory(codexHome, threadId);
      if (historyTurn) {
        const metrics = new ConversationMetrics();
        metrics.setMetadata({ model: row?.model ?? null, provider: row?.model_provider ?? null });
        metrics.applyHistoryFallback(historyTurn);
        return metrics.snapshot({
          threadId,
          version,
          nowMs,
          message: "未找到 rollout 日志，仅恢复了 thread_history_1.sqlite 计时记录，等待用量数据。",
        });
      }
      return createUsageEnvelope({
        version,
        status: "not_found",
        message: "未找到当前对话的本地用量记录。",
        threadId,
        model: row?.model ?? null,
        provider: row?.model_provider ?? null,
      });
    }

    file = await open(filePath, "r");
    const stat = await file.stat();
    if (!stat.isFile()) {
      return createUsageEnvelope({
        version,
        status: "error",
        message: "暂时无法读取本地用量，稍后自动重试。",
        threadId,
      });
    }

    let entry = bypassCache ? null : cachedSessions.get(cacheKey);
    const cacheInvalid =
      !entry ||
      entry.path !== filePath ||
      entry.device !== stat.dev ||
      entry.inode !== stat.ino ||
      entry.size > stat.size ||
      (entry.size === stat.size && entry.mtime !== stat.mtimeMs);

    if (cacheInvalid) {
      const headerResult = await readSessionHeader(file, stat.size, threadId);
      if (headerResult.status) {
        cachedSessions.delete(cacheKey);
        return createUsageEnvelope({
          version,
          status: headerResult.status,
          message:
            headerResult.status === "empty"
              ? "等待 Codex 写入当前对话的用量。"
              : "无法校验当前对话的 rollout 文件头。",
          threadId,
          model: row?.model ?? null,
          provider: row?.model_provider ?? null,
          activity: {
            fileMtimeMs: Math.trunc(stat.mtimeMs),
            fileSize: stat.size,
            lastEventAtMs: null,
          },
        });
      }

      const metrics = new ConversationMetrics();
      metrics.setMetadata({ model: row?.model ?? null, provider: row?.model_provider ?? null });
      metrics.append(headerResult.header, threadId);
      entry = {
        path: filePath,
        device: stat.dev,
        inode: stat.ino,
        offset: headerResult.offset,
        size: 0,
        mtime: 0,
        metrics,
      };
    }

    if (entry.size !== stat.size || entry.mtime !== stat.mtimeMs) {
      await readAppendedRecords(file, stat.size, entry, threadId);
      entry.size = stat.size;
      entry.mtime = stat.mtimeMs;
    }

    if (!entry.metrics.hasTimingForCurrentTurn()) {
      const historyTurn = await lookupThreadHistory(codexHome, threadId, entry.metrics.currentTurnId);
      if (historyTurn) {
        entry.metrics.applyHistoryFallback(historyTurn);
      }
    }

    if (!bypassCache) {
      cachedSessions.delete(cacheKey);
      cachedSessions.set(cacheKey, entry);
      if (cachedSessions.size > MAX_CACHED_SESSIONS) {
        cachedSessions.delete(cachedSessions.keys().next().value);
      }
    }

    const result = entry.metrics.snapshot({
      threadId,
      version,
      nowMs,
      fileMtimeMs: entry.mtime,
      fileSize: entry.size,
    });
    if (result.status === "empty" && !result.message) {
      result.message = "等待 Codex 写入当前对话的用量。";
    }
    return result;
  } catch (error) {
    if (error.code === "ENOENT") {
      return createUsageEnvelope({
        version,
        status: "not_found",
        message: "未找到当前对话的本地用量记录。",
        threadId,
      });
    }
    console.error("Could not read Codex usage:", error.code ?? error.name, error.errcode ?? "");
    return createUsageEnvelope({
      version,
      status: "error",
      message: "暂时无法读取本地用量，稍后自动重试。",
      threadId,
    });
  } finally {
    if (file) await file.close();
  }
}

async function readConversationForThread(codexHome, threadId, options) {
  let lookup = await lookupStateThread(codexHome, threadId, { bypassCache: options.bypassCache });
  let resolvedPath;

  if (lookup.row?.rollout_path) {
    resolvedPath = await resolveSessionPath(codexHome, lookup.row.rollout_path);
    if (!resolvedPath && lookup.fromCache) {
      invalidateStateCache(codexHome);
      lookup = await lookupStateThread(codexHome, threadId, {
        bypassCache: options.bypassCache,
        forceRefresh: true,
      });
      resolvedPath = lookup.row?.rollout_path
        ? await resolveSessionPath(codexHome, lookup.row.rollout_path)
        : null;
    }
  } else {
    resolvedPath = null;
  }

  let result = await readSession(codexHome, threadId, lookup.row, { ...options, resolvedPath });
  if (lookup.fromCache && lookup.row?.rollout_path && result.status === "not_found") {
    invalidateStateCache(codexHome);
    lookup = await lookupStateThread(codexHome, threadId, {
      bypassCache: options.bypassCache,
      forceRefresh: true,
    });
    const refreshedPath = lookup.row?.rollout_path
      ? await resolveSessionPath(codexHome, lookup.row.rollout_path)
      : null;
    result = await readSession(codexHome, threadId, lookup.row, { ...options, resolvedPath: refreshedPath });
  }

  return { row: lookup.row, result };
}

async function readConversation(codexHome, threadId, options) {
  try {
    const { row, result: own } = await readConversationForThread(codexHome, threadId, options);

    const parentId = row?.attached_thread_parent_id?.toLowerCase();
    if (
      (own.status !== "empty" && own.status !== "not_found") ||
      !row ||
      !parentId ||
      parentId === threadId ||
      !THREAD_ID_PATTERN.test(parentId)
    ) {
      return own;
    }

    const { result: parent } = await readConversationForThread(codexHome, parentId, options);
    if (parent.status === "ok") {
      return {
        ...parent,
        message: "当前附属对话暂无单独用量，显示关联主对话的数据。",
      };
    }
    return own;
  } catch (error) {
    if (error.code === "ENOENT") {
      return createUsageEnvelope({
        version: options.version,
        status: "not_found",
        message: "未找到当前对话的本地用量记录。",
        threadId,
      });
    }
    console.error("Could not find Codex usage:", error.code ?? error.name, error.errcode ?? "");
    return createUsageEnvelope({
      version: options.version,
      status: "error",
      message: "暂时无法读取本地用量，稍后自动重试。",
      threadId,
    });
  }
}

export async function conversationUsage(threadId, options = {}) {
  const version = options.version ?? METRICS_VERSION;
  const nowMs = options.nowMs ?? Date.now();
  const codexHome = options.codexHome ?? defaultCodexHome();
  const bypassCache = Boolean(options.bypassCache);

  if (typeof threadId !== "string" || !THREAD_ID_PATTERN.test(threadId)) {
    return createUsageEnvelope({
      version,
      status: "no_thread",
      message: "请从本地 Codex 对话的右侧面板打开。",
      threadId: null,
    });
  }

  const normalizedThreadId = threadId.toLowerCase();
  if (bypassCache || options.codexHome || options.nowMs !== undefined) {
    return readConversation(codexHome, normalizedThreadId, { nowMs, version, bypassCache });
  }

  const pendingKey = `${codexHome}\0${normalizedThreadId}`;
  if (!pendingReads.has(pendingKey)) {
    pendingReads.set(
      pendingKey,
      readConversation(codexHome, normalizedThreadId, { nowMs, version, bypassCache }).finally(() => {
        pendingReads.delete(pendingKey);
      }),
    );
  }
  return pendingReads.get(pendingKey);
}
