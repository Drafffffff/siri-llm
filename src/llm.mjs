import { USER_AGENT } from "./constants.mjs";
import { fetch, wait } from "./deps.mjs";
import { headerOf } from "./headers.mjs";
import { log } from "./log.mjs";
import { describeNow } from "./now.mjs";
import { DEFAULT_AZURE_VERSION } from "./urls.mjs";

export const ANTHROPIC_VERSION = "2023-06-01";
/** Claude 必须带 max_tokens；用户没填时用这个值。Sonnet 5.5 默认会先思考，思考也占这份额度，太小会把回答挤没 */
const ANTHROPIC_DEFAULT_MAX_TOKENS = 16000;

/** 模型服务返回的错误。message 是可以直接给用户看的中文，status 是 HTTP 状态码（网络层面的失败没有） */
export class UpstreamError extends Error {
	constructor(message, status) {
		super(message);
		this.name = "UpstreamError";
		this.status = status;
	}
}

/**
 * 判断这个错误是不是「模型 / 中转不支持工具调用」。是的话可以去掉工具再试一次（Claude 的管理员关了联网搜索时，400 里只说 web search is not enabled，也算）。
 * 正则里的「工具」用 Unicode 转义写，保证打包后的脚本全是 ASCII。
 * @param {unknown} error 捕获到的错误
 * @returns {boolean} 是否应该改用不带工具的请求重试
 */
export const toolsRejected = error => error instanceof UpstreamError && [400, 404, 422].includes(error.status) && /tool|function|web.?search|google.?search|\u5de5\u5177/i.test(error.message);

/**
 * \u5224\u65ad\u8fd9\u4e2a\u9519\u8bef\u662f\u4e0d\u662f\u300c\u6a21\u578b\u4e0d\u63a5\u53d7\u56fe\u7247\u300d\uff08\u6587\u5b57\u6a21\u578b\u6536\u5230\u56fe\u7247\u65f6\uff0c\u670d\u52a1\u5546\u901a\u5e38\u56de 400 / 415 / 422 \u5e76\u63d0\u5230 image\uff09\u3002
 * \u7528\u6765\u5728\u5931\u8d25\u8bf4\u660e\u91cc\u63d0\u9192\u7528\u6237\uff1a\u8fd9\u4e2a\u6a21\u578b\u53ef\u80fd\u4e0d\u80fd\u8bc6\u56fe\u3002\u6b63\u5219\u91cc\u7684\u300c\u56fe\u300d\u7528 Unicode \u8f6c\u4e49\u5199\uff0c\u4fdd\u8bc1\u6253\u5305\u540e\u7684\u811a\u672c\u5168\u662f ASCII\u3002
 * @param {unknown} error \u6355\u83b7\u5230\u7684\u9519\u8bef
 * @returns {boolean} \u662f\u4e0d\u662f\u56fe\u7247\u88ab\u62d2\u7edd\u4e86
 */
export const imageRejected = error => error instanceof UpstreamError && [400, 415, 422].includes(error.status) && /image|vision|multimodal|multi-modal|input_image|inline_?data|\u56fe/i.test(error.message);

/**
 * 网络请求失败时，把错误变成一句话（Surge 的 $httpClient 回调给的错误可能是字符串）。
 * @param {unknown} error 捕获到的错误
 * @returns {string} 错误说明
 */
export const failureText = error => (typeof error === "string" ? error : (error?.message ?? String(error)));

/** 连接被对方断开一类的瞬时错误（不含超时）：多半是复用了已经失效的空闲连接，重发一次就能通 */
const DROPPED = /\bEOF\b|connection reset|broken pipe|socket hang up|socket closed|stream closed|unexpected end/i;
/** iOS CFNetwork 310（kCFErrorHTTPSProxyConnectionFailure）：HTTPS 代理隧道连接失败或被重置，短暂退避后重发一次 */
const PROXY_FAILURE = /kCFErrorDomainCFNetwork[\s\S]*?\b310\b|CFNetwork[\s\S]*?(?:error|\u9519\u8bef)\s*310\b/i;
/** 判断错误是不是 iOS CFNetwork 310 代理连接失败（用于自动退避重试与用户侧排查提示） */
export const isProxyFailure = error => PROXY_FAILURE.test(failureText(error));
/** 上游回 503 是模型太忙（Gemini 的「high demand」就是这样）：隔一会儿再发一次，多半就通了 */
const BUSY_STATUS = 503;
const BUSY_PAUSE_MS = 1000;
const PROXY_RETRY_PAUSE_MS = 1000;
/** 剩下的时间不到这么多秒，就不重发了 */
const MIN_RETRY_SECONDS = 10;

/**
 * 计算字符串的 UTF-8 字节数（不依赖 TextEncoder / Buffer，兼容所有代理脚本引擎）。
 * @param {string} text 文本
 * @returns {number} 字节数
 */
export function utf8ByteLength(text) {
	if (typeof text !== "string" || !text) return 0;
	let bytes = 0;
	for (let i = 0; i < text.length; i++) {
		const code = text.charCodeAt(i);
		if (code < 0x80) bytes += 1;
		else if (code < 0x800) bytes += 2;
		else if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
			bytes += 4;
			i++;
		} else bytes += 3;
	}
	return bytes;
}

/** 字节数格式化为易读体积，用于无隐私诊断日志 */
export const formatBytes = bytes => (bytes >= 1024 * 1024 ? `${(bytes / (1024 * 1024)).toFixed(2)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`);

/**
 * 发请求。连接被对方断开、遇到 CFNetwork 310 代理连接失败、或上游回 503（太忙），剩下的时间又够用时，自动重发一次（重发的超时是剩下的时间）。
 * 断开的连接马上重发；CFNetwork 310 与 503 隔 1 秒再发。只重发一次，重发之后仍然失败就把第二次的结果交出去。
 * 不加 Connection: close：上游走 HTTP/2 时这是非法的头，而断掉的连接本来就已经被连接池丢掉了。
 * @param {object} request 交给 fetch 的请求，timeout 单位是秒
 * @param {() => number} [now] 当前毫秒时间，供测试注入
 * @param {(ms:number) => Promise<void>} [pause] 等待一会儿，供测试注入
 * @returns {Promise<object>} 响应
 */
export async function fetchWithRetry(request, now = Date.now, pause = wait) {
	const started = now();
	const secondsLeft = () => Math.floor(((Number(request.timeout) || 0) * 1000 - (now() - started)) / 1000);
	let response;
	let left;
	try {
		response = await fetch(request);
	} catch (error) {
		left = secondsLeft();
		const text = failureText(error);
		if (left < MIN_RETRY_SECONDS) throw error;
		if (DROPPED.test(text)) return fetch({ ...request, timeout: left });
		if (!PROXY_FAILURE.test(text)) throw error;
		log.warn(`代理连接失败（CFNetwork 310），${PROXY_RETRY_PAUSE_MS / 1000} 秒后重发一次`);
		await pause(PROXY_RETRY_PAUSE_MS);
		return fetch({ ...request, timeout: Math.max(1, left - PROXY_RETRY_PAUSE_MS / 1000) });
	}
	if (response.status !== BUSY_STATUS) return response;
	left = secondsLeft();
	if (left < MIN_RETRY_SECONDS) return response;
	log.info(`上游回 ${BUSY_STATUS}（太忙），${BUSY_PAUSE_MS / 1000} 秒后重发一次`);
	await pause(BUSY_PAUSE_MS);
	return fetch({ ...request, timeout: left - BUSY_PAUSE_MS / 1000 });
}

/**
 * 拼出接口地址。用户已经写到完整接口（以 path 结尾）时原样使用。
 * @param {string} baseURL 接口前缀，如 https://api.x.ai/v1
 * @param {string} path 接口路径，如 /chat/completions
 * @returns {string} 完整地址
 */
export function endpoint(baseURL, path) {
	const base = baseURL.trim().replace(/\/+$/, "");
	return base.endsWith(path) ? base : `${base}${path}`;
}

/**
 * 接口前缀。用户有时会把完整的接口地址（…/chat/completions、…/messages 或 …/responses）填进来，去掉末尾的接口路径，剩下的就是前缀。
 * @param {string} baseURL 用户填写的地址
 * @returns {string} 前缀，如 https://api.x.ai/v1
 */
export const apiRoot = baseURL => baseURL.trim().replace(/\/+$/, "").replace(/\/(?:chat\/completions|messages|responses)$/, "");

/**
 * 各家的认证请求头。Claude 格式用 x-api-key；第三方中转（中转和自定义服务商）对 Claude 格式的认证方式不一，两种都带上；
 * Azure OpenAI 用 api-key；其余用 Authorization: Bearer。
 * @param {{format:string,provider:string,key:string,thirdParty?:boolean}} cfg 配置
 * @returns {Record<string, string>} 请求头（没有密钥时只有版本头或为空）
 */
export function authHeaders(cfg) {
	if (cfg.format === "anthropic") {
		const headers = { "anthropic-version": ANTHROPIC_VERSION };
		if (cfg.key) {
			headers["x-api-key"] = cfg.key;
			if (cfg.thirdParty || cfg.provider === "relay") headers.Authorization = `Bearer ${cfg.key}`;
		}
		return headers;
	}
	if (cfg.format === "gemini") return cfg.key ? { "x-goog-api-key": cfg.key } : {};
	if (cfg.format === "azure") return cfg.key ? { "api-key": cfg.key } : {};
	return cfg.key ? { Authorization: `Bearer ${cfg.key}` } : {};
}

/**
 * 合并请求头：后面的覆盖前面的，名字不分大小写（HTTP 的头名不区分大小写，同一个头出现两次会出乱子）。
 * @param {Record<string, string>} base 原有的请求头
 * @param {Record<string, string>|undefined} extra 要加上、或者换掉的请求头
 * @returns {Record<string, string>} 合并后的请求头
 */
export function mergeHeaders(base, extra) {
	const result = { ...base };
	for (const [name, value] of Object.entries(extra ?? {})) {
		for (const existing of Object.keys(result)) if (existing.toLowerCase() === name.toLowerCase()) delete result[existing];
		result[name] = value;
	}
	return result;
}

/**
 * 发给服务商的请求头：默认的头 + 认证 + 用户在自定义服务商里加的头（User-Agent 用用户指定的）。
 * @param {object} cfg 配置（来自 resolveConfig，或画图 / 列模型用的同形配置）
 * @param {Record<string, string>} [defaults] 这类请求自己要带的头，如 Content-Type
 * @returns {Record<string, string>} 请求头
 */
export const requestHeaders = (cfg, defaults = {}) => mergeHeaders({ ...defaults, Accept: "application/json", "User-Agent": cfg.userAgent || USER_AGENT, ...authHeaders(cfg) }, cfg.headers);

/** 发给对话模型前去掉本地生成图引用（仅用于本地改图，不能作为 assistant 图片发给上游） */
const modelParts = parts => (Array.isArray(parts) ? parts.filter(part => part?.type !== "image_ref") : []);

/**
 * 内部 parts → OpenAI content。没有图片时压成字符串，兼容最广的 OpenAI 兼容服务。
 * @param {object[]} parts 内部消息片段
 * @returns {string|object[]} 字符串或 content 数组
 */
function openAIContent(parts) {
	const list = modelParts(parts);
	if (list.every(p => p.type === "text")) return list.map(p => p.text).join("\n");
	return list.map(p => (p.type === "text" ? { type: "text", text: p.text } : { type: "image_url", image_url: { url: `data:${p.mime};base64,${p.data}` } }));
}

/**
 * 工具调用编号：优先沿用上游给的 id / call_id，缺省时按顺序生成稳定的回退编号。
 * @param {unknown} raw 原始编号
 * @param {number} index 在本轮工具调用里的序号（从 0 开始）
 * @returns {string} 非空的工具调用编号
 */
function callId(raw, index) {
	return typeof raw === "string" && raw.trim() ? raw.trim() : `call_${index + 1}`;
}

/**
 * 工具调用参数序列化成 JSON 字符串（OpenAI / Responses 回传 tool_calls 时要求字符串）。
 * @param {unknown} args 参数对象或文本
 * @returns {string} JSON 字符串
 */
function stringifyToolArgs(args) {
	if (typeof args === "string") return args;
	try {
		return JSON.stringify(args ?? {});
	} catch {
		return "{}";
	}
}

/**
 * 工具执行结果转成字符串，供各协议回传给模型。
 * @param {unknown} content 工具结果
 * @returns {string} 文本
 */
const toolOutputText = content => (typeof content === "string" ? content : JSON.stringify(content ?? ""));

/**
 * 内部 part → Anthropic content block。
 * @param {object} part 内部消息片段
 * @returns {object} text 或 image block
 */
const anthropicBlock = part => (part.type === "text" ? { type: "text", text: part.text } : { type: "image", source: { type: "base64", media_type: part.mime, data: part.data } });

/**
 * 内部消息数组 → Anthropic messages。
 * 助手带工具调用时拼成 text/image + tool_use content blocks；
 * 连续的 role:"tool" 消息合并进同一条 user 消息的 tool_result blocks（Anthropic 要求 user / assistant 严格交替）。
 * @param {object[]} messages 内部消息
 * @returns {object[]} Anthropic 格式的 messages
 */
function anthropicMessages(messages) {
	const out = [];
	for (const m of messages) {
		if (m.role === "tool") {
			const block = {
				type: "tool_result",
				tool_use_id: m.callId,
				content: toolOutputText(m.content),
				...(m.isError && { is_error: true }),
			};
			const prev = out.at(-1);
			if (prev?.role === "user" && prev._toolResult) prev.content.push(block);
			else out.push({ role: "user", content: [block], _toolResult: true });
			continue;
		}
		if (m.role === "assistant" && m.toolCalls?.length) {
			const content = [
				...(Array.isArray(m.thinkingBlocks) ? m.thinkingBlocks : []),
				...modelParts(m.parts).map(anthropicBlock),
				...m.toolCalls.map((call, index) => ({
					type: "tool_use",
					id: callId(call.id, index),
					name: call.name,
					input: call.arguments && typeof call.arguments === "object" && !Array.isArray(call.arguments) ? call.arguments : {},
				})),
			];
			out.push({ role: "assistant", content });
			continue;
		}
		out.push({ role: m.role, content: modelParts(m.parts).map(anthropicBlock) });
	}
	return out.map(({ _toolResult, ...item }) => item);
}

/**
 * 内部 part → OpenAI Responses 的 content。用户的文字是 input_text、图片是 input_image，助手说过的话是 output_text。
 * @param {string} role 这条消息是谁说的
 * @param {object} part 内部消息片段
 * @returns {object} input_text / output_text / input_image
 */
const responsesPart = (role, part) => (part.type === "text" ? { type: role === "assistant" ? "output_text" : "input_text", text: part.text } : { type: "input_image", image_url: `data:${part.mime};base64,${part.data}` });

/**
 * 内部消息数组 → OpenAI Responses 的 input 条目列表。
 * 支持普通消息、assistant 工具调用（function_call）以及工具返回（function_call_output）。
 * @param {object[]} messages 内部消息
 * @returns {object[]} Responses 格式的 input
 */
function responsesInput(messages) {
	const items = [];
	for (const m of messages) {
		if (m.role === "tool") {
			items.push({ type: "function_call_output", call_id: m.callId, output: toolOutputText(m.content) });
			continue;
		}
		if (m.role === "assistant" && m.toolCalls?.length) {
			if (Array.isArray(m.reasoningItems) && m.reasoningItems.length) items.push(...m.reasoningItems);
			const visible = modelParts(m.parts);
			if (visible.length) items.push({ role: "assistant", content: visible.map(part => responsesPart("assistant", part)) });
			for (const [index, call] of m.toolCalls.entries()) {
				items.push({
					type: "function_call",
					call_id: callId(call.id, index),
					name: call.name,
					arguments: typeof call.rawArguments === "string" ? call.rawArguments : stringifyToolArgs(call.arguments),
				});
			}
			continue;
		}
		items.push({ role: m.role, content: modelParts(m.parts).map(part => responsesPart(m.role, part)) });
	}
	return items;
}

/**
 * 内部消息 → OpenAI / Azure Chat Completions 消息。
 * @param {object} m 内部消息
 * @returns {object} OpenAI Chat 格式的消息
 */
function openAIMessage(m) {
	if (m.role === "tool") {
		return { role: "tool", tool_call_id: m.callId, content: toolOutputText(m.content) };
	}
	if (m.role === "assistant" && m.toolCalls?.length) {
		const message = {
			role: "assistant",
			content: m.parts?.length ? openAIContent(m.parts) : null,
			tool_calls: m.toolCalls.map((call, index) => {
				const extraContent = call.extraContent ?? call.extra_content;
				const thoughtSignature = call.thoughtSignature ?? call.thought_signature;
				return {
					id: callId(call.id, index),
					type: "function",
					function: {
						name: call.name,
						arguments: typeof call.rawArguments === "string" ? call.rawArguments : stringifyToolArgs(call.arguments),
					},
					...(extraContent !== undefined && extraContent !== null && { extra_content: extraContent }),
					...(thoughtSignature !== undefined && thoughtSignature !== null && { thought_signature: thoughtSignature }),
				};
			}),
		};
		const reasoningContent = m.reasoningContent ?? m.reasoning_content;
		const extraContent = m.extraContent ?? m.extra_content;
		const thoughtSignature = m.thoughtSignature ?? m.thought_signature;
		if (reasoningContent !== undefined && reasoningContent !== null) message.reasoning_content = reasoningContent;
		if (extraContent !== undefined && extraContent !== null) message.extra_content = extraContent;
		if (thoughtSignature !== undefined && thoughtSignature !== null) message.thought_signature = thoughtSignature;
		return message;
	}
	return { role: m.role, content: openAIContent(m.parts) };
}

/** 内部 part → Gemini 原生 part（文字或 inlineData 图片） */
const geminiPart = part => (part.type === "text" ? { text: part.text } : { inlineData: { mimeType: part.mime, data: part.data } });

/** JSON Schema 转 Gemini 原生 functionDeclarations.parameters（type 转大写） */
function geminiSchema(schema) {
	if (!schema || typeof schema !== "object") return schema;
	if (Array.isArray(schema)) return schema.map(geminiSchema);
	return Object.fromEntries(Object.entries(schema).map(([key, value]) => [key, key === "type" && typeof value === "string" ? value.toUpperCase() : geminiSchema(value)]));
}

const geminiEndpoint = (baseURL, model) => `${apiRoot(baseURL).replace(/\/openai$/i, "")}/models/${encodeURIComponent(model.replace(/^models\//, ""))}:generateContent`;

/**
 * 内部消息数组 → Gemini 原生 contents。
 * - assistant 带工具调用时优先原样回传保存的 geminiParts（完整保留 thought 与 thoughtSignature），缺失时由 toolCalls 构造 functionCall；
 * - 连续的 role:"tool" 消息合并进同一条 user 消息的 functionResponse parts（与原生多轮函数调用规范一致）。
 * @param {object[]} messages 内部消息
 * @returns {object[]} Gemini 原生 contents
 */
function geminiContents(messages) {
	const out = [];
	for (const m of messages) {
		if (m.role === "tool") {
			const part = {
				functionResponse: {
					name: m.name,
					response: m.isError ? { error: toolOutputText(m.content) } : { result: toolOutputText(m.content) },
					...(m.nativeCallId && { id: m.nativeCallId }),
				},
			};
			const prev = out.at(-1);
			if (prev?.role === "user" && prev._toolResult) prev.parts.push(part);
			else out.push({ role: "user", parts: [part], _toolResult: true });
			continue;
		}
		if (m.role === "assistant" && m.toolCalls?.length) {
			if (Array.isArray(m.geminiParts) && m.geminiParts.length > 0) {
				out.push({ role: "model", parts: m.geminiParts });
				continue;
			}
			const parts = [
				...modelParts(m.parts).map(geminiPart),
				...m.toolCalls.map(call => {
					const thoughtSignature = call.thoughtSignature ?? call.thought_signature;
					const fc = {
						name: call.name,
						args: call.arguments && typeof call.arguments === "object" && !Array.isArray(call.arguments) ? call.arguments : {},
						...(call.nativeId && { id: call.nativeId }),
					};
					return {
						functionCall: fc,
						...(thoughtSignature !== undefined && thoughtSignature !== null && { thoughtSignature }),
					};
				}),
			];
			out.push({ role: "model", parts });
			continue;
		}
		const parts = modelParts(m.parts).map(geminiPart);
		if (parts.length > 0) out.push({ role: m.role === "assistant" ? "model" : "user", parts });
	}
	return out.map(({ _toolResult, ...item }) => item);
}

/**
 * Azure OpenAI 的接口地址：{资源地址}/openai/deployments/{部署名}{接口}?api-version=…
 * @param {{baseURL:string,model:string,apiVersion?:string}} cfg 配置（model 填的是部署名）
 * @param {string} path 接口路径，如 /chat/completions
 * @returns {string} 完整地址
 */
const azureEndpoint = (cfg, path) => `${cfg.baseURL.replace(/\/+$/, "")}/openai/deployments/${encodeURIComponent(cfg.model)}${path}?api-version=${encodeURIComponent(cfg.apiVersion ?? DEFAULT_AZURE_VERSION)}`;

/**
 * 把工具写进请求体：客户端工具（模型调用后由脚本执行）按各家的写法转一遍，后面接上服务商自己执行的工具；一个都没有就不写 tools。
 * @param {object} body 请求体（直接修改）
 * @param {{name:string,description:string,parameters:object}[]|undefined} tools 客户端工具
 * @param {object[]|undefined} serverTools 服务商自己执行的工具，原样放进去
 * @param {(tool:{name:string,description:string,parameters:object}) => object} shape 这一家的客户端工具写法
 */
function setTools(body, tools, serverTools, shape) {
	const list = [...(tools ?? []).map(shape), ...(serverTools ?? [])];
	if (list.length > 0) body.tools = list;
}

/**
 * 按配置构造发给模型的请求（非流式：Surge 脚本只能等完整结果再一次性返回给 Siri）。
 * 接口格式有四种：openai（/chat/completions）、responses（/responses）、anthropic（/messages）、azure（Azure OpenAI 的部署地址）。
 * 自定义服务商里填的「额外请求头」「额外请求体参数」最后合并进去，同名的以用户填的为准。
 * @param {object} cfg resolveConfig 的成功结果
 * @param {string} system 系统提示词
 * @param {object[]} messages 内部消息（支持普通 user/assistant、assistant toolCalls 与 role:"tool" 结果消息）
 * @param {{maxTokens?:number,tools?:{name:string,description:string,parameters:object}[],serverTools?:object[],toolChoice?:"none"|"auto"}} [options] maxTokens 覆盖 cfg.maxTokens；tools 是可以让模型调用的工具；serverTools 是服务商自己执行的工具（如 DeepSeek 联网搜索），原样放进 tools；toolChoice 为 "none" 时要求模型收口直接回答
 * @returns {{url:string,headers:Record<string,string>,body:string}} 请求
 */
export function buildRequest(cfg, system, messages, { maxTokens = cfg.maxTokens, tools, serverTools, toolChoice } = {}) {
	const headers = requestHeaders(cfg, { "Content-Type": "application/json" });
	const finish = (url, body) => ({ url, headers, body: JSON.stringify({ ...body, ...cfg.body }) });
	if (cfg.format === "anthropic") {
		const body = {
			model: cfg.model,
			max_tokens: maxTokens || ANTHROPIC_DEFAULT_MAX_TOKENS,
			system,
			messages: anthropicMessages(messages),
		};
		setTools(body, tools, serverTools, t => ({ name: t.name, description: t.description, input_schema: t.parameters }));
		if (body.tools && toolChoice === "none") body.tool_choice = { type: "none" };
		return finish(endpoint(cfg.baseURL, "/messages"), body);
	}
	if (cfg.format === "gemini") {
		const { generationConfig, ...restBody } = cfg.body ?? {};
		const body = {
			systemInstruction: { parts: [{ text: system }] },
			contents: geminiContents(messages),
		};
		if (maxTokens || generationConfig) body.generationConfig = { ...(maxTokens && { maxOutputTokens: maxTokens }), ...generationConfig };
		const geminiTools = [];
		if (tools?.length) geminiTools.push({ functionDeclarations: tools.map(t => ({ name: t.name, description: t.description, parameters: geminiSchema(t.parameters) })) });
		if (serverTools?.length) geminiTools.push(...serverTools);
		if (geminiTools.length > 0) body.tools = geminiTools;
		if (tools?.length && toolChoice === "none") body.toolConfig = { functionCallingConfig: { mode: "NONE" } };
		return { url: geminiEndpoint(cfg.baseURL, cfg.model), headers, body: JSON.stringify({ ...body, ...restBody }) };
	}
	if (cfg.format === "responses") {
		// store: false —— 不让服务商替你保存这次对话
		const body = { model: cfg.model, stream: false, store: false, instructions: system, input: responsesInput(messages) };
		if (maxTokens) body.max_output_tokens = maxTokens;
		setTools(body, tools, serverTools, t => ({ type: "function", name: t.name, description: t.description, parameters: t.parameters }));
		if (body.tools && toolChoice === "none") body.tool_choice = "none";
		return finish(endpoint(cfg.baseURL, "/responses"), body);
	}
	const body = {
		model: cfg.model,
		stream: false,
		messages: [{ role: "system", content: system }, ...messages.map(openAIMessage)],
	};
	// 不默认限制长度：GPT-5 / o 系列等推理模型不接受 max_tokens，且会把额度花在思考上
	if (maxTokens) body[cfg.maxTokensField ?? "max_tokens"] = maxTokens;
	setTools(body, tools, serverTools, t => ({ type: "function", function: { name: t.name, description: t.description, parameters: t.parameters } }));
	if (body.tools && toolChoice === "none") body.tool_choice = "none";
	return finish(cfg.format === "azure" ? azureEndpoint(cfg, "/chat/completions") : endpoint(cfg.baseURL, "/chat/completions"), body);
}

/**
 * 从错误响应体里挑出人能看懂的一句话。
 * @param {string} body 响应体
 * @returns {string} 错误信息（最多 200 字）
 */
export function errorMessage(body) {
	let message = body.trim();
	try {
		const json = JSON.parse(body);
		const error = json.error ?? json.message ?? json.detail ?? json;
		message = typeof error === "string" ? error : (error.message ?? JSON.stringify(error));
	} catch {
		// 不是 JSON（比如中转站返回的网页），直接用原文
	}
	return message.replace(/\s+/g, " ").slice(0, 200) || "（没有内容）";
}

/** 「内容不是 JSON」的报错；内容是空的时单独说明，多半是入口没开放这个接口，或被它前面的防护拦了 */
export function notJsonError(status, body, contentType = "") {
	if (body.trim()) return new UpstreamError(`上游返回的不是 JSON：${errorMessage(body)}`);
	return new UpstreamError(`上游返回 ${status}，但内容是空的${contentType ? `（Content-Type: ${contentType}）` : ""}。可能是这个入口没开放这个接口，或被它前面的防护拦了。`);
}

/**
 * 工具调用的参数：OpenAI 给的是 JSON 字符串，Claude 给的是对象。
 * @param {unknown} raw 原始参数
 * @returns {object} 参数对象，解析不了时为空对象
 */
function toolArguments(raw) {
	if (raw && typeof raw === "object") return raw;
	try {
		return JSON.parse(String(raw));
	} catch {
		return {};
	}
}

/**
 * 把诊断元数据以不可枚举属性挂到解析结果上，既方便调用方读取 `reply.meta` 打日志，又不影响普通字段序列化与相等断言。
 * @param {object} reply 解析结果
 * @param {object|undefined} meta 诊断元数据（不含密钥与正文）
 * @returns {object} 原 reply 对象
 */
function attachMeta(reply, meta) {
	if (meta) Object.defineProperty(reply, "meta", { value: meta, enumerable: false, configurable: true });
	return reply;
}

/**
 * 描述 content / output 字段的形态，用于空回包诊断日志（绝不包含正文或密钥）。
 * @param {unknown} value 字段值
 * @returns {string} 形态标签
 */
function contentShape(value) {
	if (value === undefined) return "undefined";
	if (value === null) return "null";
	if (typeof value === "string") return value.length === 0 ? "empty_string" : "string";
	if (Array.isArray(value)) return value.length === 0 ? "empty_array" : `array(${value.length})`;
	return typeof value;
}

/**
 * 从响应 JSON 提取纯数字的 token 用量摘要（兼容 OpenAI / Gemini / Anthropic / Responses）。
 * @param {object} json 解析后的响应
 * @returns {object|undefined} 用量摘要；无可用数字时返回 undefined
 */
function extractUsage(json) {
	const u = json?.usage ?? json?.response?.usage ?? json?.usageMetadata;
	if (!u || typeof u !== "object") return undefined;
	const num = v => (typeof v === "number" && Number.isFinite(v) ? v : undefined);
	const promptTokens = num(u.prompt_tokens ?? u.input_tokens ?? u.promptTokenCount);
	const completionTokens = num(u.completion_tokens ?? u.output_tokens ?? u.candidatesTokenCount);
	const reasoningTokens = num(u.completion_tokens_details?.reasoning_tokens ?? u.output_tokens_details?.reasoning_tokens ?? u.thoughts_token_count ?? u.thoughtsTokenCount);
	const totalTokens = num(u.total_tokens ?? u.totalTokenCount);
	const out = {
		...(promptTokens !== undefined && { promptTokens }),
		...(completionTokens !== undefined && { completionTokens }),
		...(reasoningTokens !== undefined && { reasoningTokens }),
		...(totalTokens !== undefined && { totalTokens }),
	};
	return Object.keys(out).length > 0 ? out : undefined;
}

/**
 * 从 OpenAI / Gemini 兼容格式的 content（字符串或分段数组）提取可见正文与拒答文本，自动跳过思考分段。
 * @param {unknown} content message.content 或 delta.content
 * @returns {{text:string,refusal:string,hasThought:boolean}} 提取结果
 */
function textFromOpenAIContent(content) {
	if (typeof content === "string") return { text: content, refusal: "", hasThought: false };
	if (!Array.isArray(content)) return { text: "", refusal: "", hasThought: false };
	const texts = [];
	const refusals = [];
	let hasThought = false;
	for (const part of content) {
		if (typeof part === "string") {
			texts.push(part);
			continue;
		}
		if (!part || typeof part !== "object") continue;
		const type = typeof part.type === "string" ? part.type.toLowerCase() : "";
		if (part.thought === true || type === "thinking" || type === "thought" || type === "reasoning") {
			hasThought = true;
			continue;
		}
		if (type === "refusal") {
			if (typeof part.refusal === "string") refusals.push(part.refusal);
			else if (typeof part.text === "string") refusals.push(part.text);
			continue;
		}
		if (typeof part.text === "string") texts.push(part.text);
		else if (typeof part.text?.value === "string") texts.push(part.text.value);
		else if ((type === "text" || type === "output_text") && typeof part.content === "string") texts.push(part.content);
	}
	return { text: texts.join(""), refusal: refusals.join(""), hasThought };
}

/**
 * 把 reply.meta 格式化成一行紧凑、无密钥的诊断摘要，供空回包日志排查。
 * @param {{meta?:object}|undefined} reply parseResponse 的结果
 * @returns {string} 诊断摘要（无 meta 时返回空串）
 */
export function describeReplyMeta(reply) {
	const meta = reply?.meta;
	if (!meta) return "";
	const parts = [];
	if (meta.finishReason) parts.push(`finish_reason=${meta.finishReason}`);
	if (meta.nativeFinishReason) parts.push(`native_finish_reason=${meta.nativeFinishReason}`);
	if (meta.contentType) parts.push(`content=${meta.contentType}`);
	if (typeof meta.choicesCount === "number") parts.push(`choices=${meta.choicesCount}`);
	if (typeof meta.toolCallsCount === "number") parts.push(`tool_calls=${meta.toolCallsCount}`);
	if (meta.hasReasoning) parts.push("reasoning=yes");
	if (meta.strippedThinkingOnly) parts.push("thinking_only=yes");
	if (meta.usage) {
		if (meta.usage.promptTokens !== undefined) parts.push(`prompt_tokens=${meta.usage.promptTokens}`);
		if (meta.usage.completionTokens !== undefined) parts.push(`completion_tokens=${meta.usage.completionTokens}`);
		if (meta.usage.reasoningTokens !== undefined) parts.push(`reasoning_tokens=${meta.usage.reasoningTokens}`);
	}
	return parts.join(", ");
}

/**
 * 从 OpenAI Responses 的返回里取出回答、工具调用与多轮回传所需的 reasoning 条目。
 * output 是一串条目：message（里面的 output_text 是回答）、function_call（工具调用）、reasoning（含 tool_calls 时保留用于多轮回传）。
 * @param {{output:object[],output_text?:string,status?:string,incomplete_details?:{reason?:string},usage?:object}} json 解析后的响应
 * @returns {{text:string,toolCalls:{id:string,name:string,arguments:object,rawArguments?:string}[],reasoningItems?:object[]}} 回答文本、工具调用与推理条目
 */
function extractResponses(json) {
	const parts = json.output
		.filter(item => item.type === "message")
		.flatMap(item => (typeof item.content === "string" ? [{ type: "output_text", text: item.content }] : Array.isArray(item.content) ? item.content : []));
	const text = parts
		.filter(part => part.type === "output_text" || part.type === "text")
		.map(part => part.text ?? "")
		.join("");
	const refusal = parts
		.filter(part => part.type === "refusal")
		.map(part => part.refusal ?? "")
		.join("");
	const toolCalls = json.output
		.filter(item => item.type === "function_call" && typeof item.name === "string" && item.name.trim())
		.map((item, index) => ({
			id: callId(item.call_id ?? item.id, index),
			name: item.name,
			arguments: toolArguments(item.arguments),
			...(typeof item.arguments === "string" && { rawArguments: item.arguments }),
		}));
	const reasoningItems = toolCalls.length > 0 ? json.output.filter(item => item?.type === "reasoning") : [];
	const usage = extractUsage(json);
	const finishReason =
		typeof json.incomplete_details?.reason === "string" && json.incomplete_details.reason
			? json.incomplete_details.reason
			: typeof json.status === "string" && json.status
				? json.status
				: null;
	return attachMeta(
		{
			text: text || refusal || (typeof json.output_text === "string" ? json.output_text : ""),
			toolCalls,
			...(reasoningItems.length > 0 && { reasoningItems }),
		},
		{
			format: "responses",
			finishReason,
			contentType: contentShape(json.output),
			toolCallsCount: toolCalls.length,
			hasReasoning: json.output.some(item => item?.type === "reasoning"),
			hasRefusal: Boolean(refusal),
			...(usage && { usage }),
		},
	);
}

/** 最多保留多少条网址引用，免得一个响应事件太大 */
export const MAX_CITATIONS = 20;

/**
 * 把一条原始引用（字符串、{ title, url } 或 { type: "url_citation", url_citation }）归整后追加到 out，按网址去重，只收 http(s)，最多 MAX_CITATIONS 条。
 * @param {unknown} item 原始引用
 * @param {object[]} out 目标数组
 * @param {Set<string>} seen 已收录的网址集合
 */
function pushCitation(item, out, seen) {
	if (out.length >= MAX_CITATIONS) return;
	const cite = item?.url_citation ?? item;
	const url = typeof item === "string" ? item.trim() : typeof cite?.url === "string" ? cite.url.trim() : "";
	if (!/^https?:\/\/\S+$/i.test(url) || seen.has(url)) return;
	seen.add(url);
	const title = typeof cite?.title === "string" ? cite.title.replace(/\s+/g, " ").trim() : "";
	out.push({ type: "url_citation", url_citation: { index: out.length, title: title || url, url } });
}

/**
 * 合并多组网址引用（例如模型原生引用与 Tavily 搜索结果），统一成 Siri 认的 url_citation，按网址去重、只收 http(s)、最多 MAX_CITATIONS 条。
 * @param {...(object[]|string[]|undefined)} lists 一组或多组引用列表
 * @returns {object[]} 合并并重新编号后的 url_citation 数组
 */
export function mergeAnnotations(...lists) {
	const out = [];
	const seen = new Set();
	for (const list of lists) {
		if (!Array.isArray(list)) continue;
		for (const item of list) pushCitation(item, out, seen);
	}
	return out;
}

/**
 * 从响应里取出网址引用，统一成 Siri 认的 { type: "url_citation", url_citation: { index, title, url } }，按网址去重，只收 http(s)。
 * 各家放的位置不一样：Chat 的 message.annotations（流式是 delta.annotations）、Responses 的 output[].content[].annotations 和
 * annotation.added 事件、Anthropic 的 content[].citations 和 citations_delta、顶层的 citations（网址字符串数组）。
 * @param {object} json 解析后的响应，或流式的一个分片
 * @param {object[]} [out] 收集到这个数组里（流式时各分片共用一个，编号接着往下排）
 * @param {Set<string>} [seen] 已经收过的网址（和 out 一起共用）
 * @returns {object[]} out
 */
export function extractAnnotations(json, out = [], seen = new Set()) {
	const push = item => pushCitation(item, out, seen);
	const collect = list => {
		if (Array.isArray(list)) for (const item of list) push(item);
	};
	const collectOutput = output => {
		if (!Array.isArray(output)) return;
		for (const item of output) if (Array.isArray(item?.content)) for (const part of item.content) collect(part?.annotations);
	};

	const choice = json?.choices?.[0];
	collect(choice?.message?.annotations);
	collect(choice?.delta?.annotations);
	collectOutput(json?.output);
	if (json?.type === "response.output_text.annotation.added") push(json.annotation);
	if (json?.type === "response.completed") collectOutput(json.response?.output);
	if (Array.isArray(json?.content)) {
		for (const block of json.content) {
			collect(block?.citations);
			if (block?.type === "web_search_tool_result") collect(block?.content);
		}
	}
	if (json?.type === "content_block_delta" && json.delta?.type === "citations_delta") push(json.delta.citation);
	const chunks = json?.candidates?.[0]?.groundingMetadata?.groundingChunks;
	if (Array.isArray(chunks)) for (const chunk of chunks) if (chunk?.web) push({ url: chunk.web.uri, title: chunk.web.title });
	collect(json?.citations);
	return out;
}

/**
 * 从 Gemini 原生 :generateContent 的返回里取出回答文本、函数调用与多轮回传所需的原始 parts（跳过 thought 思考片段，但带工具调用时原样保留 parts 含 thoughtSignature）。
 * @param {object} json 解析后的响应
 * @returns {{text:string,toolCalls:{id:string,nativeId?:string,name:string,arguments:object,thoughtSignature?:string}[],geminiParts?:object[]}} 回答文本与工具调用
 */
function extractGemini(json) {
	const candidate = json.candidates?.[0];
	const parts = Array.isArray(candidate?.content?.parts) ? candidate.content.parts : [];
	const text = parts
		.filter(part => !part?.thought && typeof part?.text === "string")
		.map(part => part.text)
		.join("");
	const toolCalls = parts
		.filter(part => part?.functionCall && typeof part.functionCall.name === "string" && part.functionCall.name.trim())
		.map((part, index) => {
			const fc = part.functionCall;
			const nativeId = typeof fc.id === "string" && fc.id.trim() ? fc.id.trim() : undefined;
			const thoughtSignature = part.thoughtSignature ?? part.thought_signature;
			return {
				id: callId(nativeId, index),
				...(nativeId && { nativeId }),
				name: fc.name.trim(),
				arguments: toolArguments(fc.args),
				...(thoughtSignature !== undefined && thoughtSignature !== null && { thoughtSignature }),
			};
		});
	if (!text && toolCalls.length === 0) {
		const blocked = json.promptFeedback?.blockReason;
		if (blocked) throw new UpstreamError(`上游拦截了这条请求（${blocked}）。`);
		const reason = candidate?.finishReason;
		if (reason && !["STOP", "MAX_TOKENS", "MALFORMED_FUNCTION_CALL"].includes(reason)) throw new UpstreamError(`上游没有返回内容（${reason}）。`);
	}
	const usage = extractUsage(json);
	const hasReasoning = parts.some(part => part?.thought === true || Boolean(part?.thoughtSignature ?? part?.thought_signature));
	return attachMeta(
		{ text, toolCalls, ...(toolCalls.length > 0 && { geminiParts: parts }) },
		{
			format: "gemini",
			finishReason: typeof candidate?.finishReason === "string" && candidate.finishReason ? candidate.finishReason : null,
			contentType: contentShape(parts),
			toolCallsCount: toolCalls.length,
			hasReasoning,
			hasRefusal: false,
			...(usage && { usage }),
		},
	);
}

/**
 * 从一个 JSON 对象里取出回答和工具调用（OpenAI / OpenAI Responses / Anthropic / Gemini 四种格式，含流式分片）。
 * @param {object} json 解析后的响应
 * @returns {{text:string,toolCalls:{id:string,name:string,arguments:object}[]}} 回答文本与工具调用
 */
function extractAnswer(json) {
	if (json.type === "error" || json.error) throw new UpstreamError(`上游报错：${errorMessage(JSON.stringify(json))}`);
	// Gemini 原生：candidates 数组（或 promptFeedback 拦截）
	if (Array.isArray(json.candidates) || json.promptFeedback) return extractGemini(json);
	// OpenAI Responses：整段返回的是 output 数组；流式分片的事件名都以 response. 开头，只有 output_text.delta 里有文字
	if (json.type === "response.output_text.delta") return { text: String(json.delta ?? ""), toolCalls: [] };
	if (json.type === "response.failed") throw new UpstreamError(`上游报错：${errorMessage(JSON.stringify(json.response?.error ?? json))}`);
	if (Array.isArray(json.output)) return extractResponses(json);
	if (typeof json.type === "string" && json.type.startsWith("response.")) return { text: "", toolCalls: [] };
	// Anthropic：content 是 block 数组；流式分片是 content_block_delta
	if (json.type === "content_block_delta") return { text: json.delta?.type === "text_delta" ? json.delta.text : "", toolCalls: [] };
	if (Array.isArray(json.content)) {
		const toolCalls = json.content
			.filter(block => block?.type === "tool_use" && typeof block.name === "string" && block.name.trim())
			.map((block, index) => ({ id: callId(block.id, index), name: block.name, arguments: toolArguments(block.input) }));
		const thinkingBlocks = toolCalls.length > 0 ? json.content.filter(block => block?.type === "thinking" || block?.type === "redacted_thinking") : [];
		const usage = extractUsage(json);
		return attachMeta(
			{
				text: json.content
					.filter(block => block?.type === "text")
					.map(block => block.text ?? "")
					.join(""),
				toolCalls,
				...(thinkingBlocks.length > 0 && { thinkingBlocks }),
			},
			{
				format: "anthropic",
				finishReason: typeof json.stop_reason === "string" && json.stop_reason ? json.stop_reason : null,
				contentType: contentShape(json.content),
				toolCallsCount: toolCalls.length,
				hasReasoning: json.content.some(block => block?.type === "thinking" || block?.type === "redacted_thinking"),
				hasRefusal: false,
				...(usage && { usage }),
			},
		);
	}
	// OpenAI / Gemini：message.content 可能是字符串、分段数组或 null；流式分片是 delta.content；content 为空时退回 refusal
	const choice = json.choices?.[0];
	const message = choice?.message;
	const delta = choice?.delta;
	const fromMsg = textFromOpenAIContent(message?.content);
	const fromDelta = !fromMsg.text ? textFromOpenAIContent(delta?.content) : { text: "", refusal: "", hasThought: false };
	const refusal =
		fromMsg.refusal ||
		fromDelta.refusal ||
		(typeof message?.refusal === "string" ? message.refusal : "") ||
		(typeof delta?.refusal === "string" ? delta.refusal : "");
	const visibleText = fromMsg.text.trim() ? fromMsg.text : fromDelta.text.trim() ? fromDelta.text : "";
	const text = visibleText || refusal || fromMsg.text || fromDelta.text;
	const toolCalls = (message?.tool_calls ?? [])
		.filter(call => typeof call?.function?.name === "string" && call.function.name.trim())
		.map((call, index) => {
			const rawArgs = call.function?.arguments;
			return {
				id: callId(call.id, index),
				name: call.function.name,
				arguments: toolArguments(rawArgs),
				...(typeof rawArgs === "string" && { rawArguments: rawArgs }),
				...(call.extra_content !== undefined && call.extra_content !== null && { extraContent: call.extra_content }),
				...(call.thought_signature !== undefined && call.thought_signature !== null && { thoughtSignature: call.thought_signature }),
			};
		});
	const usage = extractUsage(json);
	const hasReasoning = Boolean(
		(typeof message?.reasoning_content === "string" && message.reasoning_content.trim()) ||
			(typeof message?.reasoning === "string" && message.reasoning.trim()) ||
			(typeof delta?.reasoning_content === "string" && delta.reasoning_content.trim()) ||
			fromMsg.hasThought ||
			fromDelta.hasThought,
	);
	return attachMeta(
		{
			text,
			toolCalls,
			...(toolCalls.length > 0 && typeof message?.reasoning_content === "string" && { reasoningContent: message.reasoning_content }),
			...(toolCalls.length > 0 && message?.extra_content !== undefined && message?.extra_content !== null && { extraContent: message.extra_content }),
			...(toolCalls.length > 0 && message?.thought_signature !== undefined && message?.thought_signature !== null && { thoughtSignature: message.thought_signature }),
		},
		{
			format: "openai",
			finishReason: typeof choice?.finish_reason === "string" && choice.finish_reason ? choice.finish_reason : null,
			...(typeof choice?.native_finish_reason === "string" && choice.native_finish_reason && choice.native_finish_reason !== choice.finish_reason && { nativeFinishReason: choice.native_finish_reason }),
			choicesCount: Array.isArray(json.choices) ? json.choices.length : 0,
			contentType: contentShape(message ? message.content : delta?.content),
			toolCallsCount: toolCalls.length,
			hasReasoning,
			hasRefusal: Boolean(refusal),
			...(usage && { usage }),
		},
	);
}

/**
 * 回答和工具调用之外，再带上网址引用（没有引用就不带 annotations）。
 * @param {object} json 解析后的响应
 * @returns {{text:string,toolCalls:{name:string,arguments:object}[],annotations?:object[]}} 回答、工具调用和引用
 */
function extractReply(json) {
	const reply = extractAnswer(json);
	const annotations = extractAnnotations(json);
	return annotations.length > 0 ? attachMeta({ ...reply, annotations }, reply.meta) : reply;
}

/**
 * 解析模型返回的内容。个别中转站无视 stream:false 仍返回 SSE，这里一并兼容（这种情况下拿不到工具调用）。
 * @param {number} status HTTP 状态码
 * @param {string} body 响应体文本
 * @param {string} [contentType] 响应的 Content-Type（只用在「内容是空的」的报错里）
 * @returns {{text:string,toolCalls:{name:string,arguments:object}[],annotations?:object[]}} 回答文本、工具调用和网址引用
 * @throws {UpstreamError} 状态码不是 2xx、内容不是 JSON、或上游返回了错误信息时
 */
export function parseResponse(status, body, contentType) {
	if (status < 200 || status >= 300) throw new UpstreamError(`上游返回 ${status}：${errorMessage(body)}`, status);
	const reply = parseReplyBody(body, status, contentType);
	const stripped = stripThinking(reply.text);
	const meta = reply.meta ? { ...reply.meta, ...(reply.text.trim() && !stripped.trim() && { strippedThinkingOnly: true }) } : undefined;
	return attachMeta({ ...reply, text: stripped }, meta);
}

/**
 * 把响应体解析成回答、工具调用和网址引用（还没去掉思考过程）。
 * @param {string} body 响应体文本
 * @param {number} status HTTP 状态码
 * @param {string} [contentType] 响应的 Content-Type
 * @returns {{text:string,toolCalls:{name:string,arguments:object}[],annotations?:object[]}} 回答文本、工具调用和网址引用
 */
function parseReplyBody(body, status, contentType) {
	if (/^\s*(data|event):/.test(body)) {
		const annotations = [];
		const seen = new Set();
		let finishReason = null;
		let usage;
		let hasReasoning = false;
		const text = body
			.split(/\r?\n\r?\n/)
			.flatMap(block => block.split(/\r?\n/).filter(line => line.startsWith("data:")))
			.map(line => line.slice(5).trim())
			.filter(data => data && data !== "[DONE]")
			.map(data => {
				const chunk = JSON.parse(data);
				extractAnnotations(chunk, annotations, seen);
				const part = extractAnswer(chunk);
				if (part.meta?.finishReason) finishReason = part.meta.finishReason;
				else if (typeof chunk.delta?.stop_reason === "string" && chunk.delta.stop_reason) finishReason = chunk.delta.stop_reason;
				else if (typeof chunk.response?.incomplete_details?.reason === "string" && chunk.response.incomplete_details.reason) finishReason = chunk.response.incomplete_details.reason;
				else if (typeof chunk.response?.status === "string" && chunk.response.status) finishReason = chunk.response.status;
				const chunkUsage = part.meta?.usage ?? extractUsage(chunk);
				if (chunkUsage) usage = chunkUsage;
				if (part.meta?.hasReasoning || chunk.delta?.type === "thinking_delta") hasReasoning = true;
				return part.text;
			})
			.join("");
		return attachMeta(
			{ text, toolCalls: [], ...(annotations.length > 0 && { annotations }) },
			{ format: "sse", finishReason, toolCallsCount: 0, hasReasoning, ...(usage && { usage }) },
		);
	}
	let json;
	try {
		json = JSON.parse(body);
	} catch {
		throw notJsonError(status, body, contentType);
	}
	return extractReply(json);
}

/** 回答开头一整段思考：<think>…</think>（也认 thinking、thought、reasoning），前后的空白一起去掉 */
const THINK_BLOCK = /^\s*<(think|thinking|thought|reasoning)>[\s\S]*?<\/\1>\s*/i;

/**
 * 去掉回答开头的思考过程。有的模型（或中转）把推理写在正文开头的 <think>…</think> 里，不去掉的话 Siri 会把它念出来。
 * 只认开头：正文里讲到 <think> 标签的句子不动；开头的标签没有收尾（被截断了）时也不动，免得把内容吞掉。
 * @param {string} text 模型的回答
 * @returns {string} 去掉开头思考之后的回答
 */
export function stripThinking(text) {
	let rest = text;
	while (THINK_BLOCK.test(rest)) rest = rest.replace(THINK_BLOCK, "");
	return rest;
}

/** 统计消息数组里的图片张数（不含本地生成图引用 image_ref） */
const countMessageImages = messages => (Array.isArray(messages) ? messages.reduce((sum, m) => sum + (Array.isArray(m?.parts) ? m.parts.filter(p => p?.type === "image").length : 0), 0) : 0);

/**
 * 调用模型并返回完整回答。连接被对方断开、CFNetwork 310 代理断连、或上游回 503（太忙）且时间够用时，会自动重发一次（见 fetchWithRetry）。
 * @param {object} cfg resolveConfig 的成功结果
 * @param {object[]} messages 内部消息
 * @param {{maxTokens?:number,timeout?:number,tools?:object[],serverTools?:object[],toolChoice?:"none"|"auto",now?:Date,system?:string}} [options] 覆盖 cfg 里的 maxTokens / timeout（秒）、系统提示词（默认用 cfg.system，写作工具用自己的），可调用的工具、服务商自己执行的工具（见 buildRequest），toolChoice，以及写进系统提示词的「当前时间」（默认取现在，测试时可以传入）
 * @returns {Promise<{text:string,toolCalls:{id:string,name:string,arguments:object}[],annotations?:object[]}>} 回答文本、工具调用和网址引用
 * @throws {UpstreamError} 网络失败、非 2xx、上游报错时，message 是可直接给用户看的中文
 */
export async function callModel(cfg, messages, { maxTokens, timeout = cfg.timeout, tools, serverTools, toolChoice, now = new Date(), system = cfg.system } = {}) {
	// 每次请求都在系统提示词最后附上手机上的当前时间（见 src/now.mjs）
	const request = buildRequest(cfg, `${system}\n\n${describeNow(now)}`, messages, { ...(maxTokens !== undefined && { maxTokens }), tools, serverTools, toolChoice });
	const bodyBytes = utf8ByteLength(request.body);
	const imageCount = countMessageImages(messages);
	if (imageCount > 0) log.info(`请求模型：body ${formatBytes(bodyBytes)}（${bodyBytes} B），图片 ${imageCount} 张`);
	let response;
	try {
		response = await fetchWithRetry({ url: request.url, method: "POST", headers: request.headers, body: request.body, timeout, ...(cfg.policy && { policy: cfg.policy }) });
	} catch (error) {
		const reason = failureText(error);
		log.warn(`请求模型失败（body ${formatBytes(bodyBytes)} / ${bodyBytes} B，图片 ${imageCount} 张）：${reason}`);
		throw new UpstreamError(`连不上模型服务：${reason}`);
	}
	return parseResponse(response.status, typeof response.body === "string" ? response.body : "", headerOf(response.headers, "content-type"));
}
