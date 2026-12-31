import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { conversationUsage } from "./usage/sessions.mjs";

export const TOOL_NAME = "conversation_usage";
export const PANEL_TITLE = "模型用量";
export const RESOURCE_URI = "ui://codex-usage-panel/conversation";
export const RESOURCE_MIME_TYPE = "text/html;profile=mcp-app";

const DESCRIPTION = "查看当前 Codex 对话的双口径输出速度、推理 token、会话累计用量和缓存命中率。";
const PROTOCOLS = new Set(["2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28"]);

const pluginMeta = JSON.parse(
  await readFile(new URL("../plugin.json", import.meta.url), "utf8"),
);
export const SERVER_VERSION = pluginMeta.version;

const RESOURCE = {
  uri: RESOURCE_URI,
  name: PANEL_TITLE,
  description: DESCRIPTION,
  mimeType: RESOURCE_MIME_TYPE,
};

function buildFallbackHtml(version) {
  return [
    "<!doctype html>",
    '<html lang="zh-CN">',
    "<head>",
    '<meta charset="utf-8">',
    `<title>${PANEL_TITLE} v${version}</title>`,
    "</head>",
    "<body>",
    `<main><h1>${PANEL_TITLE}</h1><p>UI 资源尚未打包，当前仅提供 MCP 数据接口。</p></main>`,
    "</body>",
    "</html>",
  ].join("");
}

export async function loadPanelHtml(version, uiDir = new URL("../ui/", import.meta.url)) {
  try {
    const [layout, styles, script] = await Promise.all(
      ["panel.html", "panel.css", "panel.js"].map(name =>
        readFile(new URL(name, uiDir), "utf8"),
      ),
    );
    return layout
      .replace("/* panel.css */", () => styles)
      .replace("/* panel.js */", () =>
        script.replace('"__PANEL_VERSION__"', () => JSON.stringify(version)),
      );
  } catch (error) {
    if (error.code === "ENOENT") {
      return buildFallbackHtml(version);
    }
    throw error;
  }
}

function isValidEmptyArguments(args) {
  if (args === undefined) return true;
  if (args === null || typeof args !== "object" || Array.isArray(args)) return false;
  const proto = Object.getPrototypeOf(args);
  if (proto !== Object.prototype && proto !== null) return false;
  return Object.keys(args).length === 0;
}

function isValidRequestId(id) {
  return typeof id === "string" || typeof id === "number";
}

export function createMcpHandler({
  version = SERVER_VERSION,
  getUsage = conversationUsage,
  getHtml = () => loadPanelHtml(version),
} = {}) {
  let cachedHtmlPromise = null;
  const inFlight = new Map();

  function trackRequest(id) {
    const token = { cancelled: false };
    let tokens = inFlight.get(id);
    if (!tokens) {
      tokens = new Set();
      inFlight.set(id, tokens);
    }
    tokens.add(token);
    return token;
  }

  function releaseRequest(id, token) {
    const tokens = inFlight.get(id);
    if (!tokens) return;
    tokens.delete(token);
    if (tokens.size === 0) {
      inFlight.delete(id);
    }
  }

  function cancelRequest(requestId) {
    if (!isValidRequestId(requestId)) return;
    const tokens = inFlight.get(requestId);
    if (!tokens) return;
    for (const token of tokens) {
      token.cancelled = true;
    }
  }

  async function dispatchRequest(id, method, params) {
    switch (method) {
      case "initialize":
        return {
          id,
          result: {
            protocolVersion: PROTOCOLS.has(params?.protocolVersion)
              ? params.protocolVersion
              : "2025-11-25",
            serverInfo: {
              name: "codex-usage-panel",
              title: PANEL_TITLE,
              version,
            },
            capabilities: { tools: {}, resources: {} },
          },
        };

      case "ping":
        return { id, result: {} };

      case "tools/list":
        return {
          id,
          result: {
            tools: [
              {
                name: TOOL_NAME,
                title: PANEL_TITLE,
                description: DESCRIPTION,
                inputSchema: {
                  type: "object",
                  properties: {},
                  additionalProperties: false,
                },
                annotations: {
                  title: PANEL_TITLE,
                  readOnlyHint: true,
                  idempotentHint: true,
                  openWorldHint: false,
                },
                _meta: {
                  ui: { resourceUri: RESOURCE_URI, visibility: ["app"] },
                  "openai/ui": { entrypoints: [{ type: "thread" }] },
                },
              },
            ],
          },
        };

      case "resources/list":
        return { id, result: { resources: [RESOURCE] } };

      case "resources/templates/list":
        return { id, result: { resourceTemplates: [] } };

      case "resources/read": {
        if (params?.uri !== RESOURCE_URI) {
          return { id, error: { code: -32002, message: "Unknown resource" } };
        }
        if (!cachedHtmlPromise) {
          cachedHtmlPromise = Promise.resolve()
            .then(() => getHtml())
            .catch(error => {
              cachedHtmlPromise = null;
              throw error;
            });
        }
        const text = await cachedHtmlPromise;
        return {
          id,
          result: {
            contents: [
              {
                uri: RESOURCE_URI,
                mimeType: RESOURCE_MIME_TYPE,
                text,
                _meta: { ui: { csp: {} } },
              },
            ],
          },
        };
      }

      case "tools/call": {
        if (params?.name !== TOOL_NAME || !isValidEmptyArguments(params.arguments)) {
          return { id, error: { code: -32602, message: "Unknown tool or invalid arguments" } };
        }
        const threadId = params._meta?.thread_id ?? params._meta?.threadId;
        const usage = await getUsage(threadId, { version });
        return {
          id,
          result: {
            content: [{ type: "text", text: JSON.stringify(usage) }],
            structuredContent: usage,
          },
        };
      }

      default:
        return { id, error: { code: -32601, message: "Method not found" } };
    }
  }

  return async function handleMessage(message) {
    const { id, method, params } = message;
    if (id === undefined) {
      if (method === "notifications/cancelled") {
        cancelRequest(params?.requestId);
      }
      return null;
    }

    const token = isValidRequestId(id) ? trackRequest(id) : null;
    try {
      const response = await dispatchRequest(id, method, params);
      if (token?.cancelled) return null;
      return response;
    } catch (error) {
      if (token?.cancelled) return null;
      throw error;
    } finally {
      if (token) releaseRequest(id, token);
    }
  };
}

export function startStdioServer(options = {}) {
  const { input = process.stdin, output = process.stdout, ...handlerOptions } = options;
  const handle = createMcpHandler(handlerOptions);

  function send(payload) {
    output.write(`${JSON.stringify({ jsonrpc: "2.0", ...payload })}\n`);
  }

  function failure(id, code, message) {
    send({ id, error: { code, message } });
  }

  const rl = createInterface({ input, crlfDelay: Infinity });
  rl.on("line", line => {
    if (!line.trim()) return;
    let message;
    try {
      message = JSON.parse(line);
    } catch {
      failure(null, -32700, "Invalid JSON");
      return;
    }
    if (message?.jsonrpc !== "2.0" || typeof message.method !== "string") {
      failure(message?.id ?? null, -32600, "Invalid request");
      return;
    }
    handle(message)
      .then(response => {
        if (response) send(response);
      })
      .catch(error => {
        console.error("MCP request failed:", error.code ?? error.name);
        if (message.id !== undefined) {
          failure(message.id, -32603, "Internal error");
        }
      });
  });

  return rl;
}

const isMain =
  process.argv[1] &&
  resolve(fileURLToPath(import.meta.url)) === resolve(process.argv[1]);

if (isMain) {
  startStdioServer();
}
