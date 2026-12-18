import { secondsLeft } from "./budget.mjs";
import { BLANK_REFINEMENTS, composeSystem, splitCompose } from "./compose.mjs";
import { CHAT_IMAGE_LIMITS, EDIT_IMAGE_LIMITS, compressImages, compressMessages } from "./compress.mjs";
import { defaultSystemPrompt, resolveConfig } from "./config.mjs";
import { FEATURE_NAMES, identifyFeature, isEnabled } from "./features.mjs";
import { headerOf } from "./headers.mjs";
import { IMAGE_TOOL, canEditImages, generateImage, publishImage, sourceImages } from "./image.mjs";
import { UpstreamError, callModel, describeReplyMeta, imageRejected, isProxyFailure, mergeAnnotations, toolsRejected } from "./llm.mjs";
import { complete, log, setLogLevel } from "./log.mjs";
import { notify } from "./notify.mjs";
import { APP, FIX_HINT, PARAMS } from "./platform.mjs";
import { recallConversation, rememberConversation } from "./session.mjs";
import { loadArgs } from "./settings.mjs";
import { IMAGE_GONE, SIRI_VISION_MODEL_ID, buildComposeBody, buildSiriBody, buildSiriImageBody, deriveSummary, describeShape, detectRequest, newSessionId, parseSiriRequest, sessionIdOf, stripImages, userText } from "./siri.mjs";
import { recordPass, recordRequest } from "./state.mjs";
import { resolveTools } from "./tools.mjs";
import { noVisionText, visionSummary } from "./vision.mjs";

const SSE_HEADERS = { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache" };
/** 配置有问题、拿不到服务商网址时，continue_url 用千问官网 */
const FALLBACK_SITE = "https://m.qianwen.com/";
/** 总共允许的时间用掉大半之后，剩下不足这么多秒就不再发起新的请求（画图、重试），直接说明原因 */
const MIN_SECONDS = 5;
/** 发起下一轮客户端工具调用前至少需要留出的秒数（要给工具请求与后续模型总结留足预算） */
const MIN_TOOL_SECONDS = 8;
/** 单次对话最多允许的工具调用轮次 */
export const MAX_TOOL_ROUNDS = 2;
/** 无工具收口重试时，汇总进纯文本提示的工具资料最大字符数 */
const SYNTHESIS_MAX_CHARS = 8000;

const isLengthFinish = reason => /^(?:length|max_tokens|max_output_tokens)$/i.test(String(reason ?? ""));

/**
 * 在日志里记录模型返回空文本时的诊断元数据（不含密钥或正文），方便排查 finish_reason / reasoning 耗尽 / tool_choice 等问题。
 * @param {string} label 日志前缀说明
 * @param {object|undefined} reply parseResponse 的结果
 */
function logEmptyReply(label, reply) {
	const diag = describeReplyMeta(reply);
	log.warn(`${label}${diag ? `（${diag}）` : ""}`);
}

/**
 * 把已经拿到的工具查询资料压进原始对话消息里，构造一份不带 tools、tool_choice、tool_calls 与 role:"tool" 历史的纯消息列表，
 * 用于多轮收口失败、Gemini/中转对 tool_choice:"none" 或 tool_result 返回空回包时的兜底重试。
 * 若最后一条本就是 user 消息则并入其文本片段，确保 Anthropic 等协议依然满足 user/assistant 交替要求。
 * @param {object[]} input 进入工具循环前的原始消息
 * @param {{name:string,query:string,content:string,fallback:string}[]} evidence 已执行的非出错工具资料
 * @returns {object[]} 可直接交给普通 callModel 的纯消息数组
 */
function buildSynthesisMessages(input, evidence) {
	let note;
	if (evidence.length > 0) {
		const perEntry = Math.max(1200, Math.floor(SYNTHESIS_MAX_CHARS / evidence.length));
		const blocks = evidence.map((item, idx) => {
			const heading = item.query ? `[搜索 ${idx + 1}：${item.query}]` : `[工具结果 ${idx + 1}：${item.name}]`;
			const body = item.content.length > perEntry ? `${item.content.slice(0, perEntry - 1)}…` : item.content;
			return `${heading}\n${body}`;
		});
		note = `以下是已获取的工具查询资料。工具调用已全部结束，请直接根据这些资料用简洁自然的语言给出最终回答，不要再调用任何工具：\n\n${blocks.join("\n\n")}`;
	} else {
		note = "工具调用已结束且未返回可用资料，请直接根据你已有的知识简洁回答上述问题，不要再调用任何工具。";
	}
	const next = input.map(message => ({ ...message, parts: [...message.parts] }));
	const last = next.at(-1);
	if (last?.role === "user") last.parts.push({ type: "text", text: note });
	else next.push({ role: "user", parts: [{ type: "text", text: note }] });
	return next;
}

/**
 * 当模型在多轮搜索后依然返回空文本（含重试后仍为空或剩余时间不足）时，从已拿到的 Tavily / 工具资料中提炼可读要点作为兜底回答。
 * @param {{fallback:string}[]} evidence 已执行的非出错工具资料
 * @returns {string} 兜底文本；没有可用要点时返回空字符串
 */
function buildToolFallback(evidence) {
	const seen = new Set();
	const parts = [];
	for (const item of evidence) {
		const text = String(item.fallback ?? "").trim();
		if (!text || seen.has(text)) continue;
		seen.add(text);
		parts.push(text);
	}
	return parts.length > 0 ? `以下是搜索到的参考要点：\n${parts.join("\n\n")}` : "";
}

const reasonOf = error => error?.message ?? String(error);
/** 把几行字拼成一段，空的行去掉 */
const lines = (...parts) => parts.filter(Boolean).join("\n");
/** 请求失败时显示给用户的回答（显示在 Siri 的回答里，或写作工具的正文里）。hint 是原因后面补充的一行建议 */
const failure = (cfg, reason, hint = "") => ({ ok: false, kind: "text", text: lines("请求失败", `服务商：${cfg.label} · ${cfg.model}`, `原因：${reason}`, hint), error: reason });
/** 服务商说图片有问题时，提醒用户这个模型可能不能识图 */
const imageHint = error => (imageRejected(error) ? "提示：这个模型可能不能识图，请换一个能识图的模型。" : "");
/** iOS CFNetwork 310（HTTPS 代理连接失败）时给出可操作的中文排查提示 */
const proxyHint = error => (isProxyFailure(error) ? "提示：代理连接失败（CFNetwork 310）。请清空设置面板中的 Policy，确认节点为美/日/新/台等稳定线路，并检查小火箭已开启 HTTPS 解密与 HTTP/2 MITM。" : "");
const errorHint = error => lines(imageHint(error), proxyHint(error));
/** 日志里怎么称呼这一类请求 */
const ACTION = { chat: "对话", compose: "创作", vision: "视觉" };

/**
 * 通知里能写的出错原因。通知可能显示在锁屏上，所以不写请求的内容：
 * JSON 解析错误的说明里会带上一段原文，只说「数据格式有误」；其余的截短。
 * @param {unknown} error 捕获到的错误
 * @returns {string} 一句话
 */
const safeReason = error => (error instanceof SyntaxError ? "数据格式有误" : reasonOf(error).slice(0, 80));

/**
 * 这条请求没有用上你的模型、原样交给了千问：弹一条通知告诉你。
 * @param {string} subtitle 一句话说明发生了什么
 * @param {string} body 补充说明
 */
const notifyPassThrough = (subtitle, body) => notify("Siri 大模型", subtitle, body);

/**
 * 读出请求里的消息，并判断是 Siri 对话还是写作工具里的「撰写」（见 detectRequest）。
 * @param {string|object|undefined} raw `$request.body`
 * @param {Record<string, string>|undefined} headers `$request.headers`（里面的 User-Agent 用来认是哪一类功能，见 features.mjs）
 * @returns {{messages:{role:string,parts:object[]}[],mode:"chat"|"compose",contentKey:string,feature:"chat"|"compose"|"vision"}|null} 消息和请求种类；不是预期的格式时返回 null
 */
function readRequest(raw, headers) {
	try {
		const body = typeof raw === "string" ? JSON.parse(raw) : raw;
		log.debug("Siri 请求结构：", JSON.stringify(describeShape(body)));
		const format = { ...detectRequest(body), feature: identifyFeature(headerOf(headers, "user-agent"), body) };
		// 只有 Siri 的话是语音转写出来的，才需要去掉「问千问」这类唤起说法；写作工具里是打字输入的要求，视觉智能是照片
		const messages = parseSiriRequest(body, { clean: format.feature === "chat" });
		return messages.length ? { messages, ...format } : null;
	} catch {
		return null;
	}
}

/**
 * 请求模型。首轮上游不接受工具时一级一级去掉再试：画图/工具和联网都带着的话，先只去掉联网工具，还不行再全去掉。
 * 进入多轮工具闭环后（allowStrip 为 false），不再把 tools 整组删掉（Anthropic 要求带 tool_use 历史时保留 tools）；若上游不认 tool_choice 则去掉 tool_choice 重试。
 * @param {object} cfg resolveConfig 的成功结果（有 serverTools 的话一并带上）
 * @param {object[]} input 内部消息
 * @param {object[]|undefined} tools 可以让模型调用的工具
 * @param {() => number} left 还剩多少秒
 * @param {{toolChoice?:"none"|"auto",allowStrip?:boolean}} [options] toolChoice 用于收口禁调工具；allowStrip 为 false 时保留 tools
 * @returns {Promise<{text:string,toolCalls:object[],annotations?:object[]}>} 模型的回答
 */
async function askModel(cfg, input, { tools, serverTools, system, toolChoice, allowStrip = true } = {}, left) {
	const steps = [];
	if (toolChoice) {
		steps.push({ tools, serverTools, toolChoice });
		steps.push({ tools, serverTools });
	} else {
		steps.push({ tools, serverTools });
		if (allowStrip && tools && serverTools) steps.push({ tools });
		if (allowStrip && (tools || serverTools)) steps.push({});
	}
	for (const [index, step] of steps.entries()) {
		try {
			return await callModel(cfg, input, { ...step, ...(system !== undefined && { system }), timeout: left() });
		} catch (error) {
			if (index === steps.length - 1 || !toolsRejected(error) || left() < MIN_SECONDS) throw error;
			log.warn(step.toolChoice ? "上游不接受 tool_choice，去掉它重试" : steps[index + 1].tools ? "上游不接受联网搜索工具，这次不联网（画图照常）" : "模型或中转不支持工具调用，改用普通对话（不能画图，也不能联网搜索）");
		}
	}
}

/**
 * 模型决定要画图或改图后：请求画图接口，把图片存到本地，拿到给 Siri 的图片地址。
 * @param {object} cfg resolveConfig 的成功结果
 * @param {object[]} messages 内部消息（取不到画图描述时用用户说的话；改图时从里取出参考照片）
 * @param {{arguments:{prompt?:string,caption?:string,use_input_images?:boolean}}} call 模型的工具调用
 * @param {string} replyText 模型同时说的话（可能为空）
 * @param {() => number} left 还剩多少秒
 * @returns {Promise<object>} 本次结果
 */
async function drawImage(cfg, messages, call, replyText, left) {
	const prompt = String(call.arguments?.prompt ?? "").trim() || userText(messages);
	const caption = String(call.arguments?.caption ?? "").trim() || replyText.trim() || prompt;
	const fail = (reason, hint = "") => ({ ok: false, kind: "image", text: lines("画图失败", `绘图：${cfg.image.label} · ${cfg.image.model}`, `原因：${reason}`, hint), error: reason });
	if (!prompt) return fail("模型没有给出画图的描述。");
	if (left() < MIN_SECONDS) return fail(`等待时间不够了，请在${PARAMS}里把 Timeout 调大一些。`);
	const hasLatestPhoto = Boolean(messages.at(-1)?.parts.some(part => part.type === "image"));
	const hasPrevGenerated = Boolean(messages.at(-2)?.role === "assistant" && messages.at(-2)?.parts.some(part => part.type === "image_ref"));
	const useInput = call.arguments?.use_input_images === true || (call.arguments?.use_input_images !== false && (hasLatestPhoto || hasPrevGenerated) && canEditImages(cfg.image));
	let images = useInput ? await compressImages(sourceImages(messages), EDIT_IMAGE_LIMITS) : [];
	if (images.length) log.info(`改图：附带原图 ${images.length} 张`);
	try {
		// 发出请求后即释放本地引用，避免旧图 base64 与新图解码/落盘重叠占满代理扩展内存
		const pending = generateImage(cfg.image, prompt, { timeout: left(), policy: cfg.policy, images });
		images = null;
		const bytes = await pending;
		return { ok: true, kind: "image", text: caption, image: { ...publishImage(bytes), prompt } };
	} catch (error) {
		return fail(reasonOf(error), proxyHint(error));
	}
}

/**
 * 处理写作工具里的「撰写」：只请求模型写文字（不画图），回答按约定的格式拆成正文和三条修改建议。
 * @param {object} cfg resolveConfig 的成功结果
 * @param {object[]} messages 内部消息
 * @param {number} started 开始时间（毫秒），用来算还剩多少时间
 * @returns {Promise<{ok:boolean,kind:"text",text:string,refinements:string[],error?:string}>} 本次结果；失败时 text 是给用户看的说明
 */
async function compose(cfg, messages, started) {
	const input = cfg.vision ? await compressMessages(messages, CHAT_IMAGE_LIMITS) : stripImages(messages);
	try {
		const reply = await callModel(cfg, input, { system: composeSystem(cfg.composePrompt), timeout: secondsLeft(started, cfg.timeout) });
		const { body, refinements } = splitCompose(reply.text);
		if (body) return { ok: true, kind: "text", text: body, refinements };
		logEmptyReply("创作模型返回空文本", reply);
		return { ...failure(cfg, "模型没有返回内容。"), refinements: BLANK_REFINEMENTS };
	} catch (error) {
		return { ...failure(cfg, reasonOf(error), proxyHint(error)), refinements: BLANK_REFINEMENTS };
	}
}

/**
 * 处理视觉智能（相机识图）：用户消息里只有一张照片。模型不能识图时直接说明、不去问模型；能识图就用视觉智能提示词，开启联网搜索时附带来源卡片（不画图）。
 * @param {object} cfg resolveConfig 的成功结果
 * @param {object[]} messages 内部消息
 * @param {number} started 开始时间（毫秒），用来算还剩多少时间
 * @returns {Promise<{ok:boolean,kind:"text",text:string,annotations?:object[],error?:string}>} 本次结果；失败时 text 是给用户看的说明
 */
async function see(cfg, messages, started) {
	if (!cfg.vision) return { ok: false, kind: "text", text: noVisionText(cfg), error: "当前模型不支持识图" };
	const left = () => secondsLeft(started, cfg.timeout);
	const input = await compressMessages(messages, CHAT_IMAGE_LIMITS);
	try {
		const reply = await askModel(cfg, input, { serverTools: cfg.serverTools, system: cfg.visionPrompt }, left);
		const text = reply.text.trim();
		if (text) return { ok: true, kind: "text", text, ...(reply.annotations && { annotations: reply.annotations }) };
		logEmptyReply("视觉模型返回空文本", reply);
		return failure(cfg, "模型没有返回内容。");
	} catch (error) {
		return failure(cfg, reasonOf(error), errorHint(error));
	}
}

/** 服务端联网工具与画图工具不能同请求共存时，由模型自主触发联网搜索的轻量路由工具 */
const SEARCH_TOOL = {
	name: "search_web",
	description: "上网搜索最新或实时信息。当用户询问新闻、天气、日期事件、价格、汇率、赛事、近期动态，或任何超出你知识范围、需要联网核实的实时事实时调用，不要靠猜测回答。",
	parameters: {
		type: "object",
		properties: { query: { type: "string", description: "用于联网搜索的关键词" } },
		required: ["query"],
	},
};
const PROMPT_SEARCH = "用户询问最新新闻、天气、价格、汇率、赛事等实时信息或不确定的事实时，调用 search_web 工具上网搜索。";

/**
 * 处理一次问话：支持预算感知的多轮工具调用闭环（如 Tavily 搜索），同时保留画图工具拦截与双工具路由逻辑。
 * - 默认最多执行 MAX_TOOL_ROUNDS（2）轮工具调用；若剩余时间不足则收口让模型直接答复。
 * - 当原生服务端联网与画图互斥且未启用客户端搜索工具时，首轮提供 generate_image + search_web 由模型自主路由。
 * - 模型只调用画图工具时直接走 drawImage；若同轮同时调用了画图与其他工具，优先执行非画图工具并回传全部 tool_result，避免丢结果。
 * - 工具执行失败时把简洁错误作为 tool_result 回传给模型，让模型优雅降级回答。
 * - 若收口或工具后回传时模型返回空文本（或仍返回 toolCalls / 拒绝 tool_result 历史），自动去掉 tools 与 tool 历史，改用纯消息摘要收口重试 1 次；若仍为空且已拿到搜索资料，回退展示搜索要点。
 * @param {object} cfg resolveConfig 的成功结果
 * @param {object[]} messages 内部消息
 * @param {number} started 开始时间（毫秒），用来算还剩多少时间
 * @param {{maxRounds?:number,extraTools?:object[]}} [options] 可选最大轮次与扩展工具（供测试或后续扩展）
 * @returns {Promise<{ok:boolean,kind:"text"|"image",text:string,annotations?:object[],error?:string,image?:object}>} 本次结果；失败时 text 是给用户看的说明；annotations 是联网搜索的来源引用
 */
export async function converse(cfg, messages, started, { maxRounds = MAX_TOOL_ROUNDS, extraTools = [] } = {}) {
	const left = () => secondsLeft(started, cfg.timeout);
	const input = cfg.vision ? await compressMessages(messages, CHAT_IMAGE_LIMITS) : stripImages(messages);
	const fail = reason => failure(cfg, reason);
	const registry = resolveTools(cfg, extraTools);
	const canDraw = cfg.image?.ok === true;
	const split = Boolean(cfg.toolsExclusive && canDraw && cfg.serverTools && registry.schemas.length === 0);
	const isDefaultDrawPrompt = cfg.system === defaultSystemPrompt(true, cfg.tavily?.ok === true);
	const toolSchemas = [...(canDraw ? [IMAGE_TOOL] : []), ...(split ? [SEARCH_TOOL] : []), ...registry.schemas];
	const activeTools = toolSchemas.length ? toolSchemas : undefined;
	const roundServerTools = split ? undefined : cfg.serverTools;
	const roundSystem = split && isDefaultDrawPrompt ? `${cfg.system}\n${PROMPT_SEARCH}` : undefined;

	const conversation = [...input];
	let annotations = [];
	const toolEvidence = [];
	let usedTools = false;
	let reply;
	try {
		reply = await askModel(cfg, conversation, { tools: activeTools, serverTools: roundServerTools, system: roundSystem }, left);
	} catch (error) {
		return failure(cfg, reasonOf(error), errorHint(error));
	}
	annotations = mergeAnnotations(annotations, reply.annotations);

	for (let round = 0; reply.toolCalls.length > 0; round++) {
		if (split && reply.toolCalls.some(item => item.name === SEARCH_TOOL.name)) {
			if (left() < MIN_SECONDS) return reply.text.trim() ? { ok: true, kind: "text", text: reply.text.trim(), ...(annotations.length && { annotations }) } : fail(`等待时间不够了，请在${PARAMS}里把 Timeout 调大一些。`);
			log.info("联网意图：本次改用服务端联网搜索");
			try {
				reply = await askModel(cfg, input, { serverTools: cfg.serverTools, system: isDefaultDrawPrompt ? defaultSystemPrompt(false) : undefined }, left);
			} catch (error) {
				return failure(cfg, reasonOf(error), errorHint(error));
			}
			annotations = mergeAnnotations(annotations, reply.annotations);
			break;
		}
		const imageCall = canDraw ? reply.toolCalls.find(item => item.name === IMAGE_TOOL.name) : undefined;
		const otherCalls = reply.toolCalls.filter(item => item !== imageCall);

		// 只调用了画图工具：保持原有直接画图逻辑
		if (imageCall && otherCalls.length === 0) return drawImage(cfg, messages, imageCall, reply.text, left);

		usedTools = true;
		const canRunTools = round < maxRounds && left() >= MIN_TOOL_SECONDS;
		const toolMessages = [];
		if (canRunTools) {
			const toolLeft = () => Math.max(1, left() - MIN_SECONDS);
			const results = await Promise.all(otherCalls.map(call => registry.execute(call, { cfg, left: toolLeft, policy: cfg.policy })));
			const byCall = new Map(otherCalls.map((call, index) => [call, results[index]]));
			for (const call of reply.toolCalls) {
				if (call === imageCall) {
					toolMessages.push({
						role: "tool",
						callId: call.id,
						...(call.nativeId && { nativeCallId: call.nativeId }),
						name: call.name,
						content: "已优先执行其他工具；如需画图，请结合上述工具结果重新调用 generate_image。",
						isError: false,
					});
				} else {
					const res = byCall.get(call);
					annotations = mergeAnnotations(annotations, res.citations);
					if (!res.isError && res.content.trim()) {
						toolEvidence.push({
							name: call.name,
							query: typeof call.arguments?.query === "string" ? call.arguments.query.trim() : "",
							content: res.content,
							fallback: res.fallback ?? "",
						});
					}
					toolMessages.push({
						role: "tool",
						callId: call.id,
						...(call.nativeId && { nativeCallId: call.nativeId }),
						name: call.name,
						content: res.content,
						isError: res.isError,
					});
				}
			}
		} else {
			if (left() < MIN_SECONDS) {
				const partial = reply.text.trim();
				if (partial) return { ok: true, kind: "text", text: partial, ...(annotations.length && { annotations }) };
				const fallbackText = buildToolFallback(toolEvidence);
				if (fallbackText) {
					log.warn("剩余时间不足，无法继续请求模型，回退展示搜索要点");
					return { ok: true, kind: "text", text: fallbackText, ...(annotations.length && { annotations }) };
				}
				return fail(`等待时间不够了，请在${PARAMS}里把 Timeout 调大一些。`);
			}
			log.info(round >= maxRounds ? `工具调用已达上限（${maxRounds} 轮），请模型直接收口回答` : `剩余时间不足（${left()} 秒），跳过工具执行直接收口回答`);
			const notice = round >= maxRounds ? "工具调用轮次已达上限，请直接根据已有信息给出最终回答，不要再调用工具。" : "剩余时间不足，未能执行本次工具调用，请直接根据已有信息简洁回答。";
			for (const call of reply.toolCalls) {
				toolMessages.push({ role: "tool", callId: call.id, ...(call.nativeId && { nativeCallId: call.nativeId }), name: call.name, content: notice, isError: true });
			}
		}

		conversation.push({
			role: "assistant",
			parts: reply.text ? [{ type: "text", text: reply.text }] : [],
			toolCalls: reply.toolCalls,
			...(reply.reasoningContent !== undefined && { reasoningContent: reply.reasoningContent }),
			...(reply.extraContent !== undefined && { extraContent: reply.extraContent }),
			...(reply.thoughtSignature !== undefined && { thoughtSignature: reply.thoughtSignature }),
			...(reply.thinkingBlocks?.length && { thinkingBlocks: reply.thinkingBlocks }),
			...(reply.reasoningItems?.length && { reasoningItems: reply.reasoningItems }),
			...(reply.geminiParts?.length && { geminiParts: reply.geminiParts }),
		});
		conversation.push(...toolMessages);

		if (left() < MIN_SECONDS) {
			const partial = reply.text.trim();
			if (partial) return { ok: true, kind: "text", text: partial, ...(annotations.length && { annotations }) };
			const fallbackText = buildToolFallback(toolEvidence);
			if (fallbackText) {
				log.warn("工具执行后剩余时间不足，回退展示搜索要点");
				return { ok: true, kind: "text", text: fallbackText, ...(annotations.length && { annotations }) };
			}
			return fail(`等待时间不够了，请在${PARAMS}里把 Timeout 调大一些。`);
		}

		const wrapUp = !canRunTools || round + 1 >= maxRounds || left() < MIN_TOOL_SECONDS;
		try {
			reply = await askModel(cfg, conversation, { tools: activeTools, serverTools: roundServerTools, system: roundSystem, toolChoice: wrapUp ? "none" : undefined, allowStrip: false }, left);
		} catch (error) {
			const toolHistoryRejected = toolsRejected(error) || (error instanceof UpstreamError && [400, 422].includes(error.status));
			if (toolHistoryRejected && left() >= MIN_SECONDS) {
				log.warn(`工具回传被上游拒绝（${reasonOf(error)}），改用无工具摘要消息收口重试`);
				reply = { text: "", toolCalls: [] };
				break;
			}
			const fallbackText = buildToolFallback(toolEvidence);
			if (fallbackText) {
				log.warn(`工具后模型调用失败（${reasonOf(error)}），回退展示搜索要点`);
				return { ok: true, kind: "text", text: fallbackText, ...(annotations.length && { annotations }) };
			}
			return failure(cfg, reasonOf(error), errorHint(error));
		}
		annotations = mergeAnnotations(annotations, reply.annotations);

		if (wrapUp) {
			const finalImage = canDraw ? reply.toolCalls.find(item => item.name === IMAGE_TOOL.name) : undefined;
			if (finalImage && reply.toolCalls.length === 1 && left() >= MIN_SECONDS) return drawImage(cfg, messages, finalImage, reply.text, left);
			break;
		}
	}

	let text = reply.text.trim();
	if (text) return { ok: true, kind: "text", text, ...(annotations.length && { annotations }) };

	logEmptyReply("模型返回空文本", reply);

	// 收口兜底重试：
	// - 多轮工具后返回空文本（如 Gemini 对 tool_choice:none / 二轮 tool_result 空回包，或收口轮仍返回 toolCalls）→ 去掉 tools 与 tool 历史，改用纯消息摘要收口重试 1 次
	// - 首轮带 tools 返回空文本（如 Gemini MALFORMED_FUNCTION_CALL），或思考耗尽用户设定的 MaxTokens → 去掉 tools / 放开 maxTokens 重试 1 次
	const lengthTruncated = isLengthFinish(reply.meta?.finishReason);
	const canRetryEmpty = left() >= MIN_SECONDS && (usedTools || Boolean(activeTools) || (lengthTruncated && Boolean(cfg.maxTokens)));
	if (canRetryEmpty) {
		const retryMessages = usedTools ? buildSynthesisMessages(input, toolEvidence) : input;
		const retryOptions = { timeout: left(), ...(lengthTruncated && cfg.maxTokens && { maxTokens: 0 }) };
		log.info(usedTools ? "工具轮次后模型返回空文本，改用无工具收口提示重试一次" : "模型返回空文本，去掉工具或长度限制重试一次");
		try {
			const retried = await callModel(cfg, retryMessages, retryOptions);
			annotations = mergeAnnotations(annotations, retried.annotations);
			text = retried.text.trim();
			if (text) return { ok: true, kind: "text", text, ...(annotations.length && { annotations }) };
			logEmptyReply("空文本收口重试仍返回空文本", retried);
		} catch (error) {
			log.warn(`空文本收口重试失败：${reasonOf(error)}`);
		}
	}

	const fallbackText = buildToolFallback(toolEvidence);
	if (fallbackText) {
		log.warn("模型未返回文本，回退展示搜索要点");
		return { ok: true, kind: "text", text: fallbackText, ...(annotations.length && { annotations }) };
	}

	return fail("模型没有返回内容。");
}

/**
 * 这条请求属于哪段会话、前文是什么。追问发往 /v1/sessions/<会话号>/responses，请求里只有新的一句话，
 * 前文要从自己存的对话里取回来，接在新的话前面；第一次提问就新开一个会话号。
 * @param {string|undefined} url `$request.url`
 * @param {object[]} asked 请求里的内部消息
 * @returns {{session:{id:string,resumed:boolean},messages:object[]}} 会话，以及要发给模型的完整消息
 */
function openSession(url, asked) {
	const id = sessionIdOf(url);
	if (!id) return { session: { id: newSessionId(), resumed: false }, messages: asked };
	// 请求里已经带着之前的回答，说明发来的就是完整的对话，不用再接
	const before = asked.some(message => message.role === "assistant") ? [] : recallConversation(id);
	const photos = before.flatMap(message => message.parts).filter(part => part.type === "image").length;
	if (before.length) log.info(`追问：带上前文 ${before.length} 条，照片 ${photos} 张`);
	else log.warn("追问：没找到这段对话的前文（已过期或没存下来），只按这一句回答");
	return { session: { id, resumed: true }, messages: [...before, ...asked] };
}

/**
 * 按请求种类把结果包成响应体：写作工具要 {body, refinements}，Siri 要文字或图片回答。
 * @param {{mode:"chat"|"compose",feature:string,contentKey:string,outcome:object,messages:object[],continueUrl:string,session:{id:string,resumed:boolean}}} options mode 是请求种类；contentKey 是请求要求的放正文的键；outcome 是本次结果；messages 用来取标题；session 是这条响应所属的会话
 * @returns {string} 完整的 SSE 文本
 */
function buildBody({ mode, feature, contentKey, outcome, messages, continueUrl, session }) {
	if (mode === "compose") return buildComposeBody({ text: outcome.text, refinements: outcome.refinements ?? BLANK_REFINEMENTS, contentKey, continueUrl, session });
	if (feature === "vision") return buildSiriBody({ text: outcome.text, continueUrl, summary: visionSummary(outcome.text), model: SIRI_VISION_MODEL_ID, session, annotations: outcome.annotations });
	const summary = deriveSummary(messages);
	return outcome.ok && outcome.kind === "image" ? buildSiriImageBody({ ...outcome.image, caption: outcome.text, summary, continueUrl, session }) : buildSiriBody({ text: outcome.text, continueUrl, summary, session, annotations: outcome.annotations });
}

/**
 * http-request 脚本入口：拦下 Siri 发往千问的请求，改调你配置的模型，再按千问的格式把结果交给 Siri。
 * 任何环节出错都保证只调用一次 `$done`：看不懂的请求原样放行（同时弹一条通知），其余错误显示在 Siri 的回答里。
 * @returns {Promise<void>} `$done` 被调用后结束
 */
export async function run() {
	let finished = false;
	const finish = payload => {
		if (finished) return;
		finished = true;
		complete(payload);
	};
	try {
		const args = loadArgs();
		setLogLevel(args.LogLevel);
		const request = readRequest(globalThis.$request?.body, globalThis.$request?.headers);
		if (!request) {
			log.warn("请求体不是预期的 Siri 格式，已原样放行");
			notifyPassThrough("请求格式看不懂，已交给千问", lines("这条请求不是预期的 Siri 对话，没有用你的模型。", "把日志等级调到 DEBUG 再问一次，日志里会有请求的结构。"));
			return finish({});
		}

		const { mode, contentKey, feature } = request;
		if (!isEnabled(args, feature)) {
			log.info(`${FEATURE_NAMES[feature]}已在设置里关闭，原样放行`);
			recordPass(feature);
			return finish({});
		}
		const { session, messages } = openSession(globalThis.$request?.url, request.messages);
		const cfg = resolveConfig(args);
		const started = Date.now();
		const outcome = cfg.ok ? await (mode === "compose" ? compose : feature === "vision" ? see : converse)(cfg, messages, started) : { ok: false, kind: "text", text: lines("还没配置好", `原因：${cfg.error}`, `处理：${FIX_HINT}`), error: cfg.error };
		const ms = Date.now() - started;
		recordRequest({ ok: outcome.ok, kind: outcome.kind, feature, provider: cfg.provider, label: cfg.label, model: cfg.model, ms, chars: outcome.text.length, error: outcome.error });
		log.info(`${outcome.kind === "image" ? "绘图" : ACTION[feature]} ${cfg.label ?? "-"} ${cfg.model ?? "-"} ${outcome.ok ? "成功" : `失败：${outcome.error}`} · ${ms} 毫秒 · ${outcome.text.length} 字`);

		if (outcome.ok) {
			// 模型看不见照片就不存：存了也用不上，还占着本地存储；生成图只存本地引用，供追问连续改图使用
			const talk = cfg.vision ? messages : stripImages(messages, IMAGE_GONE);
			const assistantParts = [{ type: "text", text: outcome.text }];
			if (outcome.kind === "image" && outcome.image?.id) assistantParts.push({ type: "image_ref", id: outcome.image.id, mime: outcome.image.mime });
			rememberConversation(session.id, [...talk, { role: "assistant", parts: assistantParts }]);
		}

		const continueUrl = cfg.site || FALLBACK_SITE;
		const body = buildBody({ mode, feature, contentKey, outcome, messages, continueUrl, session });
		finish({ response: { status: 200, headers: SSE_HEADERS, body } });
	} catch (error) {
		log.error(reasonOf(error));
		// 已经交出响应之后才出的错，请求并没有放行，不用通知
		if (!finished) notifyPassThrough("脚本出错，请求已交给千问", lines(`原因：${safeReason(error)}`, `详细情况看 ${APP} 的日志。`));
		finish({});
	}
}
