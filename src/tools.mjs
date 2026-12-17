import { USER_AGENT } from "./constants.mjs";
import { fetch } from "./deps.mjs";
import { headerOf } from "./headers.mjs";
import { errorMessage, failureText, notJsonError } from "./llm.mjs";
import { log } from "./log.mjs";

/** Tavily 搜索接口地址（官方文档推荐通过 Authorization: Bearer 传密钥） */
export const TAVILY_ENDPOINT = "https://api.tavily.com/search";
/** 单次 Tavily 搜索的超时上限（秒） */
export const TAVILY_TIMEOUT = 15;
/** 单条搜索结果正文截断长度（字符），兼顾信息密度、多轮稳定性与二轮总结速度 */
export const TAVILY_MAX_SNIPPET = 1000;
/** 单次 Tavily 搜索返回给模型的总字符上限（避免多轮叠加过长触发空回包或思考耗尽） */
export const TAVILY_MAX_TOTAL = 8000;
/** 默认和允许的返回条数范围 */
export const TAVILY_DEFAULT_RESULTS = 7;
export const TAVILY_MIN_RESULTS = 1;
export const TAVILY_MAX_RESULTS = 10;
/** 支持的搜索类别、检索深度与时间范围 */
export const TAVILY_TOPICS = ["general", "news", "finance"];
export const TAVILY_DEPTHS = ["basic", "advanced"];
export const TAVILY_TIME_RANGES = ["day", "week", "month", "year"];
/** 内置 Tavily 工具名称 */
export const TAVILY_TOOL_NAME = "tavily_search";

/**
 * 规范化空白字符（合并连续空白并去首尾空格）。
 * @param {unknown} raw 原始文本
 * @returns {string} 清理后的文本
 */
function normalizeText(raw) {
	return typeof raw === "string" ? raw.replace(/\s+/g, " ").trim() : "";
}

/**
 * 裁剪单条正文：合并多余空白，超出长度截断并补省略号。
 * @param {unknown} raw 原始正文
 * @param {number} [max] 最大字符数
 * @returns {string} 截断后的文本
 */
function clipSnippet(raw, max = TAVILY_MAX_SNIPPET) {
	const text = normalizeText(raw);
	if (!text || max <= 0) return "";
	if (text.length <= max) return text;
	return max === 1 ? "…" : `${text.slice(0, max - 1)}…`;
}

/**
 * 整理 max_results 参数，限制在 1..10 之间，默认 7。
 * @param {unknown} value 模型传入的条数
 * @returns {number} 合法条数
 */
function clampResults(value) {
	const parsed = Number.parseInt(String(value ?? ""), 10);
	if (!Number.isFinite(parsed)) return TAVILY_DEFAULT_RESULTS;
	return Math.min(TAVILY_MAX_RESULTS, Math.max(TAVILY_MIN_RESULTS, parsed));
}

/**
 * 校验可选枚举值，不合法时返回回退值。
 * @param {unknown} value 原始值
 * @param {readonly string[]} allowed 允许列表
 * @param {string|undefined} fallback 回退值
 * @returns {string|undefined} 合法值
 */
function pickEnum(value, allowed, fallback) {
	return typeof value === "string" && allowed.includes(value) ? value : fallback;
}

/**
 * 调用 Tavily Search API 并整理为模型可读文本与来源引用。
 * 注意：绝不把密钥写进日志或报错文本。
 * @param {string} apiKey Tavily API Key
 * @param {{query?:string,topic?:string,search_depth?:string,time_range?:string,max_results?:number}} args 搜索参数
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
	const topic = pickEnum(args?.topic, TAVILY_TOPICS, "general");
	const searchDepth = pickEnum(args?.search_depth, TAVILY_DEPTHS, "basic");
	const timeRange = pickEnum(args?.time_range, TAVILY_TIME_RANGES, undefined);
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
				search_depth: searchDepth,
				max_results: maxResults,
				include_answer: "advanced",
				...(timeRange && { time_range: timeRange }),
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

	const answer = normalizeText(json?.answer);
	const items = Array.isArray(json?.results) ? json.results.slice(0, maxResults) : [];
	const citations = [];
	const sections = [];
	let used = 0;

	if (answer) {
		const top = clipSnippet(`摘要：${answer}`, TAVILY_MAX_TOTAL);
		sections.push(top);
		used = top.length;
	}

	let budgetExhausted = used >= TAVILY_MAX_TOTAL;
	for (const [index, item] of items.entries()) {
		const url = typeof item?.url === "string" ? item.url.trim() : "";
		const title = normalizeText(item?.title);
		const publishedDate = normalizeText(item?.published_date);
		const score = typeof item?.score === "number" && Number.isFinite(item.score) ? item.score.toFixed(2) : "";
		const snippet = clipSnippet(item?.content, TAVILY_MAX_SNIPPET);
		if (/^https?:\/\/\S+$/i.test(url)) citations.push({ title: title || url, url });

		if (budgetExhausted) continue;
		const headerLines = [`[${index + 1}] ${title || url || "无标题"}`];
		if (url) headerLines.push(`链接：${url}`);
		if (publishedDate) headerLines.push(`时间：${publishedDate}`);
		if (score) headerLines.push(`相关度：${score}`);
		const header = headerLines.join("\n");
		const fullSection = snippet ? `${header}\n内容：${snippet}` : header;

		const sepLen = sections.length > 0 ? 2 : 0;
		const remaining = TAVILY_MAX_TOTAL - used - sepLen;
		if (fullSection.length <= remaining) {
			sections.push(fullSection);
			used += sepLen + fullSection.length;
			continue;
		}
		if (snippet && remaining > header.length + 5) {
			const clipped = clipSnippet(snippet, remaining - header.length - 4);
			if (clipped) {
				const partial = `${header}\n内容：${clipped}`;
				sections.push(partial);
				used += sepLen + partial.length;
			}
		} else if (!snippet && header.length <= remaining) {
			sections.push(header);
			used += sepLen + header.length;
		}
		budgetExhausted = true;
	}

	const fallbackBullets = [];
	for (const item of items) {
		if (fallbackBullets.length >= 3) break;
		const title = normalizeText(item?.title);
		const snippet = clipSnippet(item?.content, 180);
		if (title && snippet) fallbackBullets.push(`${fallbackBullets.length + 1}. ${title}：${snippet}`);
		else if (snippet) fallbackBullets.push(`${fallbackBullets.length + 1}. ${snippet}`);
		else if (title) fallbackBullets.push(`${fallbackBullets.length + 1}. ${title}`);
	}
	const fallback = answer || fallbackBullets.join("\n");

	const content = sections.length > 0 ? sections.join("\n\n") : "未找到相关搜索结果。";
	return { content, citations, answer, fallback, count: items.length };
}

/**
 * 构造 Tavily 搜索工具定义，挂载到工具注册表即可供模型调用。
 * @param {string} apiKey Tavily API Key
 * @returns {{name:string,description:string,parameters:object,execute:(args:object,ctx:{left?:()=>number,policy?:string})=>Promise<{content:string,citations:{title:string,url:string}[],fallback?:string}>}} 工具定义
 */
export function createTavilyTool(apiKey) {
	return {
		name: TAVILY_TOOL_NAME,
		description: "搜索互联网获取最新实时信息、新闻资讯、金融动态、事实或网页资料。涉及近期事件、实时数据、天气、价格、版本发布或不确定的现实时调用；需要深入调研、详细资料或复杂对比时可将 search_depth 设为 advanced。",
		parameters: {
			type: "object",
			properties: {
				query: { type: "string", description: "搜索关键词，尽量简洁明确。" },
				topic: { type: "string", enum: TAVILY_TOPICS, description: "搜索类别：general（通用，默认）、news（新闻资讯）或 finance（财经金融）。" },
				search_depth: { type: "string", enum: TAVILY_DEPTHS, description: "检索深度：basic（默认，响应更快）或 advanced（更深入、返回更详尽内容，适合深度调研与复杂问题）。" },
				time_range: { type: "string", enum: TAVILY_TIME_RANGES, description: "可选时间范围过滤：day（最近一天）、week（最近一周）、month（最近一月）或 year（最近一年）。" },
				max_results: { type: "integer", minimum: TAVILY_MIN_RESULTS, maximum: TAVILY_MAX_RESULTS, description: `返回结果条数（${TAVILY_MIN_RESULTS} 到 ${TAVILY_MAX_RESULTS}，默认 ${TAVILY_DEFAULT_RESULTS}）。` },
			},
			required: ["query"],
		},
		async execute(args, ctx = {}) {
			const remaining = typeof ctx.left === "function" ? ctx.left() : TAVILY_TIMEOUT;
			// 为后续模型总结预留少量时间，但不低于 1 秒
			const timeout = Math.max(1, Math.min(TAVILY_TIMEOUT, remaining));
			const result = await searchTavily(apiKey, args, { timeout, policy: ctx.policy });
			log.info(`工具 ${TAVILY_TOOL_NAME} 完成：返回 ${result.count} 条结果`);
			return { content: result.content, citations: result.citations, ...(result.fallback && { fallback: result.fallback }) };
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
 * @param {{name:string,description:string,parameters:object,execute:(args:object,ctx:object)=>Promise<{content:string,citations?:object[],isError?:boolean,fallback?:string}|string>}[]} [definitions] 工具列表
 * @returns {{list:object[],schemas:object[],has:(name:string)=>boolean,get:(name:string)=>object|undefined,execute:(call:{name:string,arguments?:object},ctx?:object)=>Promise<{content:string,citations:{title:string,url:string}[],isError:boolean,fallback?:string}>}} 注册表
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
				const fallback = typeof out?.fallback === "string" ? out.fallback.trim() : "";
				return {
					content: typeof out?.content === "string" ? out.content : JSON.stringify(out?.content ?? ""),
					citations: Array.isArray(out?.citations) ? out.citations : [],
					isError: out?.isError === true,
					...(fallback && { fallback }),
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
