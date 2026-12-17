import { USER_AGENT } from "./constants.mjs";
import { fetch } from "./deps.mjs";
import { headerOf } from "./headers.mjs";
import { errorMessage, failureText, notJsonError } from "./llm.mjs";
import { log } from "./log.mjs";

/** Tavily 搜索接口地址（官方文档推荐通过 Authorization: Bearer 传密钥） */
export const TAVILY_ENDPOINT = "https://api.tavily.com/search";
/** 单次 Tavily 搜索的超时上限（秒） */
export const TAVILY_TIMEOUT = 15;
/** 单条搜索结果正文截断长度（字符），避免上下文过长拖慢二轮总结 */
export const TAVILY_MAX_SNIPPET = 600;
/** 默认和允许的返回条数范围 */
export const TAVILY_DEFAULT_RESULTS = 5;
export const TAVILY_MIN_RESULTS = 1;
export const TAVILY_MAX_RESULTS = 5;
/** 内置 Tavily 工具名称 */
export const TAVILY_TOOL_NAME = "tavily_search";

/**
 * 裁剪单条正文：合并多余空白，超出长度截断并补省略号。
 * @param {unknown} raw 原始正文
 * @param {number} [max] 最大字符数
 * @returns {string} 截断后的文本
 */
function clipSnippet(raw, max = TAVILY_MAX_SNIPPET) {
	const text = typeof raw === "string" ? raw.replace(/\s+/g, " ").trim() : "";
	if (!text) return "";
	return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

/**
 * 整理 max_results 参数，限制在 1..5 之间，默认 5。
 * @param {unknown} value 模型传入的条数
 * @returns {number} 合法条数
 */
function clampResults(value) {
	const parsed = Number.parseInt(String(value ?? ""), 10);
	if (!Number.isFinite(parsed)) return TAVILY_DEFAULT_RESULTS;
	return Math.min(TAVILY_MAX_RESULTS, Math.max(TAVILY_MIN_RESULTS, parsed));
}

/**
 * 调用 Tavily Search API 并整理为模型可读文本与来源引用。
 * 注意：绝不把密钥写进日志或报错文本。
 * @param {string} apiKey Tavily API Key
 * @param {{query?:string,topic?:string,max_results?:number}} args 搜索参数
 * @param {{timeout?:number,policy?:string}} [options] timeout 单位秒（上限 15 秒）；policy 为代理策略名
 * @returns {Promise<{content:string,citations:{title:string,url:string}[],answer:string,count:number}>} 整理后的结果与引用
 */
export async function searchTavily(apiKey, args, { timeout = TAVILY_TIMEOUT, policy } = {}) {
	const key = String(apiKey ?? "")
		.replace(/^Bearer\s+/i, "")
		.trim();
	if (!key) throw new Error("Tavily 密钥未配置。");
	const query = String(args?.query ?? "").trim();
	if (!query) throw new Error("搜索关键词不能为空。");
	const topic = args?.topic === "news" ? "news" : "general";
	const maxResults = clampResults(args?.max_results);
	const limit = Math.max(1, Math.min(TAVILY_TIMEOUT, Math.floor(Number(timeout) || TAVILY_TIMEOUT)));

	let response;
	try {
		response = await fetch({
			url: TAVILY_ENDPOINT,
			method: "POST",
			headers: {
				"Content-Type": "application/json",
				Accept: "application/json",
				"User-Agent": USER_AGENT,
				Authorization: `Bearer ${key}`,
			},
			body: JSON.stringify({
				query,
				topic,
				search_depth: "basic",
				max_results: maxResults,
				include_answer: true,
			}),
			timeout: limit,
			...(policy && { policy }),
		});
	} catch (error) {
		throw new Error(`连不上 Tavily 搜索服务：${failureText(error)}`);
	}

	const rawBody = typeof response.body === "string" ? response.body : "";
	if (response.status < 200 || response.status >= 300) {
		throw new Error(`Tavily 返回 ${response.status}：${errorMessage(rawBody)}`);
	}
	let json;
	try {
		json = JSON.parse(rawBody);
	} catch {
		throw new Error(notJsonError(response.status, rawBody, headerOf(response.headers, "content-type")).message);
	}

	const answer = clipSnippet(json?.answer, TAVILY_MAX_SNIPPET);
	const items = Array.isArray(json?.results) ? json.results.slice(0, maxResults) : [];
	const citations = [];
	const sections = [];
	if (answer) sections.push(`摘要：${answer}`);

	for (const [index, item] of items.entries()) {
		const url = typeof item?.url === "string" ? item.url.trim() : "";
		const title = typeof item?.title === "string" ? item.title.replace(/\s+/g, " ").trim() : "";
		const snippet = clipSnippet(item?.content);
		if (/^https?:\/\/\S+$/i.test(url)) citations.push({ title: title || url, url });
		const lines = [`[${index + 1}] ${title || url || "无标题"}`];
		if (url) lines.push(`链接：${url}`);
		if (snippet) lines.push(`内容：${snippet}`);
		sections.push(lines.join("\n"));
	}

	const content = sections.length > 0 ? sections.join("\n\n") : "未找到相关搜索结果。";
	return { content, citations, answer, count: items.length };
}

/**
 * 构造 Tavily 搜索工具定义，挂载到工具注册表即可供模型调用。
 * @param {string} apiKey Tavily API Key
 * @returns {{name:string,description:string,parameters:object,execute:(args:object,ctx:{left?:()=>number,policy?:string})=>Promise<{content:string,citations:{title:string,url:string}[]}>}} 工具定义
 */
export function createTavilyTool(apiKey) {
	return {
		name: TAVILY_TOOL_NAME,
		description: "搜索互联网获取最新实时信息、新闻资讯、事实或网页资料。涉及近期事件、实时数据、天气、价格、版本发布或不确定的现实时调用。",
		parameters: {
			type: "object",
			properties: {
				query: { type: "string", description: "搜索关键词，尽量简洁明确。" },
				topic: { type: "string", enum: ["general", "news"], description: "搜索类别：general（通用，默认）或 news（新闻资讯）。" },
				max_results: { type: "integer", minimum: TAVILY_MIN_RESULTS, maximum: TAVILY_MAX_RESULTS, description: "返回结果条数（1 到 5，默认 5）。" },
			},
			required: ["query"],
		},
		async execute(args, ctx = {}) {
			const remaining = typeof ctx.left === "function" ? ctx.left() : TAVILY_TIMEOUT;
			// 为后续模型总结预留少量时间，但不低于 1 秒
			const timeout = Math.max(1, Math.min(TAVILY_TIMEOUT, remaining));
			const result = await searchTavily(apiKey, args, { timeout, policy: ctx.policy });
			log.info(`工具 ${TAVILY_TOOL_NAME} 完成：返回 ${result.count} 条结果`);
			return { content: result.content, citations: result.citations };
		},
	};
}

/**
 * 只保留交给模型声明用的工具 schema（不含 execute 实现）。
 * @param {{name:string,description:string,parameters:object}} tool 工具定义
 * @returns {{name:string,description:string,parameters:object}} 工具声明
 */
export const toolSchema = ({ name, description, parameters }) => ({ name, description, parameters });

/**
 * 创建可扩展工具注册表。后续接入其他 HTTP 工具（如中继给 Orca 发消息）时，只需按 { name, description, parameters, execute } 传入即可。
 * @param {{name:string,description:string,parameters:object,execute:(args:object,ctx:object)=>Promise<{content:string,citations?:object[],isError?:boolean}|string>}[]} [definitions] 工具列表
 * @returns {{list:object[],schemas:object[],has:(name:string)=>boolean,get:(name:string)=>object|undefined,execute:(call:{name:string,arguments?:object},ctx?:object)=>Promise<{content:string,citations:{title:string,url:string}[],isError:boolean}>}} 注册表
 */
export function createToolRegistry(definitions = []) {
	const map = new Map();
	for (const tool of definitions) {
		if (tool?.name && typeof tool.execute === "function") map.set(tool.name, tool);
	}
	const list = [...map.values()];
	return {
		list,
		schemas: list.map(toolSchema),
		has: name => map.has(name),
		get: name => map.get(name),
		async execute(call, ctx = {}) {
			const name = String(call?.name ?? "");
			const tool = map.get(name);
			if (!tool) return { content: `未知工具：${name || "未命名"}`, citations: [], isError: true };
			try {
				const out = await tool.execute(call.arguments ?? {}, ctx);
				if (typeof out === "string") return { content: out, citations: [], isError: false };
				return {
					content: typeof out?.content === "string" ? out.content : JSON.stringify(out?.content ?? ""),
					citations: Array.isArray(out?.citations) ? out.citations : [],
					isError: out?.isError === true,
				};
			} catch (error) {
				const reason = failureText(error);
				log.warn(`工具 ${name} 调用失败：${reason}`);
				return { content: `工具调用失败：${reason}`, citations: [], isError: true };
			}
		},
	};
}

/**
 * 按当前配置组装可用的客户端工具注册表（不含画图拦截工具 IMAGE_TOOL）。
 * @param {{tavily?:{ok:boolean,key?:string}|null}} cfg resolveConfig 的成功结果
 * @param {object[]} [extraTools] 可选扩展工具定义
 * @returns {ReturnType<typeof createToolRegistry>} 工具注册表
 */
export function resolveTools(cfg, extraTools = []) {
	const tools = [];
	if (cfg?.tavily?.ok && cfg.tavily.key) tools.push(createTavilyTool(cfg.tavily.key));
	for (const tool of extraTools) tools.push(tool);
	return createToolRegistry(tools);
}
