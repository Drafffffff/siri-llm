import assert from "node:assert/strict";
import { test } from "node:test";
import { setInput, surge } from "./surge-global.mjs";
import { bytesToBase64 } from "../src/bytes.mjs";
import { defaultSystemPrompt, resolveConfig, resolveTavilyConfig } from "../src/config.mjs";
import { IMAGE_TOOL } from "../src/image.mjs";
import { MAX_CITATIONS, buildRequest, mergeAnnotations, parseResponse } from "../src/llm.mjs";
import { setLogLevel } from "../src/log.mjs";
import { MAX_TOOL_ROUNDS, converse, run } from "../src/main.mjs";
import { renderShadowrocket } from "../src/module.mjs";
import { readSettings } from "../src/settings.mjs";
import {
	TAVILY_DEFAULT_RESULTS,
	TAVILY_ENDPOINT,
	TAVILY_MAX_RESULTS,
	TAVILY_MAX_SNIPPET,
	TAVILY_MAX_TOTAL,
	TAVILY_TIMEOUT,
	TAVILY_TOOL_NAME,
	createTavilyTool,
	createToolRegistry,
	resolveTools,
	searchTavily,
} from "../src/tools.mjs";
import { handleApi } from "../src/web-api.mjs";
import { argString, fakePng, joinDeltas, parseFrames, reply, siriBody, startFakeProvider, startUpstream } from "./helpers.mjs";
import { openPanel } from "./panel-harness.mjs";

const user = text => ({ role: "user", parts: [{ type: "text", text }] });
const custom = (fields = {}, args = {}) =>
	resolveConfig({
		Provider: "custom:t12345",
		CustomIds: "t12345",
		Custom_t12345_URL: "https://r.test/v1",
		Custom_t12345_Model: "m1",
		Custom_t12345_Key: "k1",
		...Object.fromEntries(Object.entries(fields).map(([field, value]) => [`Custom_t12345_${field}`, value])),
		...args,
	});

// ---------- 1. 四种协议的 tool_calls / tool_result 解析与序列化 ----------

test("parseResponse：四种协议提取 toolCalls 时保留 call id，缺省时生成稳定的 call_1 / call_2 回退 id", () => {
	// OpenAI / Azure
	const openai = parseResponse(
		200,
		JSON.stringify({
			choices: [
				{
					message: {
						content: null,
						tool_calls: [
							{ id: "call_oa_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"天气"}' } },
							{ type: "function", function: { name: "tavily_search", arguments: '{"query":"新闻"}' } },
						],
					},
				},
			],
		}),
	);
	assert.deepEqual(openai.toolCalls, [
		{ id: "call_oa_1", name: "tavily_search", arguments: { query: "天气" }, rawArguments: '{"query":"天气"}' },
		{ id: "call_2", name: "tavily_search", arguments: { query: "新闻" }, rawArguments: '{"query":"新闻"}' },
	]);

	// OpenAI Responses
	const responses = parseResponse(
		200,
		JSON.stringify({
			output: [
				{ type: "function_call", call_id: "fc_call_1", id: "fc_item_1", name: "tavily_search", arguments: '{"query":"汇率"}' },
				{ type: "function_call", id: "fc_item_2", name: "tavily_search", arguments: '{"query":"金价"}' },
				{ type: "function_call", name: "tavily_search", arguments: "{}" },
			],
		}),
	);
	assert.deepEqual(responses.toolCalls, [
		{ id: "fc_call_1", name: "tavily_search", arguments: { query: "汇率" }, rawArguments: '{"query":"汇率"}' },
		{ id: "fc_item_2", name: "tavily_search", arguments: { query: "金价" }, rawArguments: '{"query":"金价"}' },
		{ id: "call_3", name: "tavily_search", arguments: {}, rawArguments: "{}" },
	]);

	// Anthropic
	const anthropic = parseResponse(
		200,
		JSON.stringify({
			type: "message",
			content: [
				{ type: "text", text: "我先查一下" },
				{ type: "tool_use", id: "toolu_01", name: "tavily_search", input: { query: "iOS 27", topic: "news" } },
				{ type: "tool_use", name: "tavily_search", input: { query: "fallback" } },
			],
		}),
	);
	assert.equal(anthropic.text, "我先查一下");
	assert.deepEqual(anthropic.toolCalls, [
		{ id: "toolu_01", name: "tavily_search", arguments: { query: "iOS 27", topic: "news" } },
		{ id: "call_2", name: "tavily_search", arguments: { query: "fallback" } },
	]);
});

test("buildRequest：四种协议（openai / azure / responses / anthropic）完整序列化 assistant tool_calls、tool_result 与 toolChoice:none", () => {
	const messages = [
		user("查一下今天苹果和英伟达股价"),
		{
			role: "assistant",
			parts: [{ type: "text", text: "我来查询" }],
			toolCalls: [
				{ id: "tc_1", name: "tavily_search", arguments: { query: "AAPL price" } },
				{ id: "tc_2", name: "tavily_search", arguments: { query: "NVDA price", topic: "news" } },
			],
		},
		{ role: "tool", callId: "tc_1", name: "tavily_search", content: "AAPL 250" },
		{ role: "tool", callId: "tc_2", name: "tavily_search", content: "查询超时", isError: true },
	];
	const tool = { name: "tavily_search", description: "搜索", parameters: { type: "object", properties: { query: { type: "string" } }, required: ["query"] } };

	// OpenAI & Azure
	for (const format of ["openai", "azure"]) {
		const cfg = custom({ Format: format, ...(format === "azure" && { URL: "https://res.openai.azure.com" }) });
		const body = JSON.parse(buildRequest(cfg, "sys", messages, { tools: [tool], toolChoice: "none" }).body);
		assert.equal(body.tool_choice, "none", format);
		assert.deepEqual(body.messages.slice(1), [
			{ role: "user", content: "查一下今天苹果和英伟达股价" },
			{
				role: "assistant",
				content: "我来查询",
				tool_calls: [
					{ id: "tc_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"AAPL price"}' } },
					{ id: "tc_2", type: "function", function: { name: "tavily_search", arguments: '{"query":"NVDA price","topic":"news"}' } },
				],
			},
			{ role: "tool", tool_call_id: "tc_1", content: "AAPL 250" },
			{ role: "tool", tool_call_id: "tc_2", content: "查询超时" },
		]);
	}

	// OpenAI Responses
	const respBody = JSON.parse(buildRequest(custom({ Format: "responses" }), "sys", messages, { tools: [tool], toolChoice: "none" }).body);
	assert.equal(respBody.tool_choice, "none");
	assert.deepEqual(respBody.input, [
		{ role: "user", content: [{ type: "input_text", text: "查一下今天苹果和英伟达股价" }] },
		{ role: "assistant", content: [{ type: "output_text", text: "我来查询" }] },
		{ type: "function_call", call_id: "tc_1", name: "tavily_search", arguments: '{"query":"AAPL price"}' },
		{ type: "function_call", call_id: "tc_2", name: "tavily_search", arguments: '{"query":"NVDA price","topic":"news"}' },
		{ type: "function_call_output", call_id: "tc_1", output: "AAPL 250" },
		{ type: "function_call_output", call_id: "tc_2", output: "查询超时" },
	]);

	// Anthropic（连续 tool_result 合并成一条 user 消息）
	const claudeBody = JSON.parse(buildRequest(custom({ Format: "anthropic" }), "sys", messages, { tools: [tool], toolChoice: "none" }).body);
	assert.deepEqual(claudeBody.tool_choice, { type: "none" });
	assert.deepEqual(claudeBody.messages, [
		{ role: "user", content: [{ type: "text", text: "查一下今天苹果和英伟达股价" }] },
		{
			role: "assistant",
			content: [
				{ type: "text", text: "我来查询" },
				{ type: "tool_use", id: "tc_1", name: "tavily_search", input: { query: "AAPL price" } },
				{ type: "tool_use", id: "tc_2", name: "tavily_search", input: { query: "NVDA price", topic: "news" } },
			],
		},
		{
			role: "user",
			content: [
				{ type: "tool_result", tool_use_id: "tc_1", content: "AAPL 250" },
				{ type: "tool_result", tool_use_id: "tc_2", content: "查询超时", is_error: true },
			],
		},
	]);

	// assistant 没有文字只调工具时：OpenAI content 为 null，Responses 不输出空 assistant message
	const silentAssistant = [{ role: "assistant", parts: [], toolCalls: [{ id: "c1", name: "tavily_search", arguments: { query: "x" } }] }];
	assert.equal(JSON.parse(buildRequest(custom({ Format: "openai" }), "sys", silentAssistant).body).messages[1].content, null);
	assert.equal(JSON.parse(buildRequest(custom({ Format: "responses" }), "sys", silentAssistant).body).input.length, 1);
});

test("mergeAnnotations：合并多来源引用、按网址去重、只收 http(s)、重排 index 并遵守 MAX_CITATIONS", () => {
	const listA = [
		{ title: "  标题 A \n ", url: "https://a.test/1" },
		{ title: "非法协议", url: "javascript:alert(1)" },
	];
	const listB = [
		{ type: "url_citation", url_citation: { index: 99, title: "重复 A", url: "https://a.test/1" } },
		{ title: "", url: "https://b.test/2" },
	];
	const merged = mergeAnnotations(listA, listB);
	assert.deepEqual(merged, [
		{ type: "url_citation", url_citation: { index: 0, title: "标题 A", url: "https://a.test/1" } },
		{ type: "url_citation", url_citation: { index: 1, title: "https://b.test/2", url: "https://b.test/2" } },
	]);
	const overflow = mergeAnnotations(Array.from({ length: MAX_CITATIONS + 8 }, (_, i) => ({ title: `T${i}`, url: `https://example.com/${i}` })));
	assert.equal(overflow.length, MAX_CITATIONS);
	assert.equal(overflow.at(-1).url_citation.index, MAX_CITATIONS - 1);
});

// ---------- 2. 工具层与 Tavily API ----------

test("searchTavily：按官方文档发 Bearer 认证与增强参数，完整保留 answer、展示发布时间与相关度、截断超长单条与总长并提取 citations", async t => {
	const longAnswer = `综合摘要：${"答".repeat(TAVILY_MAX_SNIPPET + 200)}`;
	const longText = "字".repeat(TAVILY_MAX_SNIPPET + 300);
	const up = await startUpstream((_, res) =>
		reply(res, {
			answer: longAnswer,
			results: [
				{ title: "中国天气网", url: "https://weather.example.com/bj", published_date: "Wed, 16 Dec 2026 20:00:00 GMT", score: 0.964, content: longText },
				{ title: "新闻", url: "https://news.example.com/1", score: 0.8, content: "  一行\n\n两行  " },
			],
		}),
	);
	t.after(() => up.close());
	surge.reset();
	surge.route = url => (url === TAVILY_ENDPOINT ? `${up.url}/search` : url);

	const out = await searchTavily("Bearer tvly-test-key-123456", { query: "北京天气", topic: "news", max_results: 99 }, { timeout: 60, policy: "ProxyA" });
	const [req] = up.requests;
	assert.equal(req.url, "/search");
	assert.equal(req.headers.authorization, "Bearer tvly-test-key-123456");
	assert.deepEqual(req.body, { query: "北京天气", topic: "news", search_depth: "basic", max_results: TAVILY_MAX_RESULTS, include_answer: "advanced" });
	assert.equal("time_range" in req.body, false, "未传 time_range 时不带多余字段");
	assert.equal(surge.calls[0].timeout, TAVILY_TIMEOUT, "单次搜索超时不超过 15 秒");
	assert.equal(surge.calls[0].policy, "ProxyA");

	assert.equal(out.answer, longAnswer, "顶部 answer 不受单条正文截断限制，完整保留");
	assert.equal(out.count, 2);
	assert.deepEqual(out.citations, [
		{ title: "中国天气网", url: "https://weather.example.com/bj" },
		{ title: "新闻", url: "https://news.example.com/1" },
	]);
	assert.ok(out.content.startsWith(`摘要：${longAnswer}`));
	assert.ok(out.content.includes("时间：Wed, 16 Dec 2026 20:00:00 GMT"));
	assert.ok(out.content.includes("相关度：0.96"));
	assert.ok(out.content.includes("相关度：0.80"));
	assert.ok(out.content.includes("一行 两行"));
	const clippedLine = out.content.split("\n").find(line => line.startsWith("内容：字"));
	assert.equal(clippedLine.slice(3).length, TAVILY_MAX_SNIPPET);
	assert.ok(clippedLine.endsWith("…"));
});

test("searchTavily / createTavilyTool：支持 default max_results=7、advanced 深度、time_range、finance 与总长度上限截断边界", async t => {
	const schema = createTavilyTool("tvly-k");
	assert.match(schema.description, /advanced/);
	assert.deepEqual(schema.parameters.properties.topic.enum, ["general", "news", "finance"]);
	assert.deepEqual(schema.parameters.properties.search_depth.enum, ["basic", "advanced"]);
	assert.deepEqual(schema.parameters.properties.time_range.enum, ["day", "week", "month", "year"]);
	assert.equal(schema.parameters.properties.max_results.maximum, 10);
	assert.equal(TAVILY_DEFAULT_RESULTS, 7);

	const manyResults = Array.from({ length: 10 }, (_, i) => ({
		title: `深度报告 ${i + 1}`,
		url: `https://report.example.com/${i + 1}`,
		published_date: `2026-12-${String(i + 10).padStart(2, "0")}`,
		score: 0.99 - i * 0.02,
		content: `第${i + 1}条${"详".repeat(TAVILY_MAX_SNIPPET + 100)}`,
	}));
	const up = await startUpstream((_, res) => reply(res, { answer: "宏观总结完整内容。", results: manyResults }));
	t.after(() => up.close());
	surge.reset();
	surge.route = url => (url === TAVILY_ENDPOINT ? `${up.url}/search` : url);

	// 默认参数与非法枚举回退
	await searchTavily("tvly-k", { query: "默认参数", topic: "invalid", search_depth: "ultra", time_range: "century" });
	assert.deepEqual(up.requests[0].body, {
		query: "默认参数",
		topic: "general",
		search_depth: "basic",
		max_results: 7,
		include_answer: "advanced",
	});

	// 高级参数 + 10 条超长结果触发总长度上限 TAVILY_MAX_TOTAL
	const deep = await searchTavily("tvly-k", { query: "英伟达财报", topic: "finance", search_depth: "advanced", time_range: "week", max_results: 10 });
	assert.deepEqual(up.requests[1].body, {
		query: "英伟达财报",
		topic: "finance",
		search_depth: "advanced",
		time_range: "week",
		max_results: 10,
		include_answer: "advanced",
	});
	assert.equal(deep.count, 10);
	assert.equal(deep.citations.length, 10, "即使正文触发总长上限，全部有效来源引用依然保留");
	assert.ok(deep.content.length <= TAVILY_MAX_TOTAL, `总长度 ${deep.content.length} 不超过上限 ${TAVILY_MAX_TOTAL}`);
	assert.ok(deep.content.startsWith("摘要：宏观总结完整内容。"));
	assert.ok(deep.content.includes("[1] 深度报告 1"));
	assert.ok(deep.content.endsWith("…"));
});

test("searchTavily：缺少关键词、HTTP 报错、非 JSON 时给出可读错误且不泄露密钥", async t => {
	const up = await startUpstream((req, res) => (req.body?.query === "badjson" ? res.writeHead(200).end("not-json") : reply(res, { detail: { error: "Invalid API key" } }, 401)));
	t.after(() => up.close());
	surge.reset();
	surge.route = url => (url === TAVILY_ENDPOINT ? `${up.url}/search` : url);

	const secret = "tvly-SUPER-SECRET-999999";
	await assert.rejects(searchTavily(secret, { query: "   " }), /搜索关键词不能为空/);
	await assert.rejects(searchTavily(secret, { query: "x" }), error => {
		assert.match(error.message, /Tavily 返回 401/);
		assert.ok(!error.message.includes(secret), "报错不能包含密钥明文");
		return true;
	});
	await assert.rejects(searchTavily(secret, { query: "badjson" }), /不是 JSON/);
});

test("createToolRegistry / resolveTools：支持注册可扩展自定义 HTTP 工具并优雅捕获异常", async () => {
	const customTool = {
		name: "orca_notify",
		description: "中继给 Orca 发消息",
		parameters: { type: "object", properties: { text: { type: "string" } }, required: ["text"] },
		async execute(args) {
			if (args.fail) throw new Error("连接被拒绝");
			return { content: `已发送：${args.text}` };
		},
	};
	const registry = resolveTools({ tavily: { ok: true, key: "tvly-1" } }, [customTool]);
	assert.deepEqual(
		registry.schemas.map(item => item.name),
		[TAVILY_TOOL_NAME, "orca_notify"],
	);
	assert.deepEqual(await registry.execute({ name: "orca_notify", arguments: { text: "hello" } }), { content: "已发送：hello", citations: [], isError: false });
	const failed = await registry.execute({ name: "orca_notify", arguments: { fail: true } });
	assert.equal(failed.isError, true);
	assert.match(failed.content, /工具调用失败：连接被拒绝/);
	const missing = await registry.execute({ name: "nope", arguments: {} });
	assert.equal(missing.isError, true);
	assert.match(missing.content, /未知工具：nope/);
	assert.equal(createToolRegistry([]).schemas.length, 0);
});

// ---------- 3. 配置优先级与系统提示词 ----------

test("resolveConfig / resolveTavilyConfig：填 TavilyKey 默认启用；显式关掉不启用；开启后优先于原生 serverTools 且不互斥画图；仅启用时提示模型", () => {
	assert.equal(resolveTavilyConfig({}), null);
	assert.equal(resolveTavilyConfig({ TavilySearch: "0", TavilyKey: "tvly-abc" }), null);
	assert.deepEqual(resolveTavilyConfig({ TavilyKey: "Bearer tvly-abc" }), { ok: true, key: "tvly-abc" });
	assert.deepEqual(resolveTavilyConfig({ TavilySearch: "1" }), { ok: false, error: "Tavily 的密钥（TavilyKey）没填。" });

	// DeepSeek + WebSearch=1 + ImageProvider=grok + TavilyKey：Tavily 优先，不带 serverTools，画图照常可用
	const ds = resolveConfig({ Provider: "deepseek", DeepSeekKey: "sk-ds", WebSearch: "1", TavilySearch: "1", TavilyKey: "tvly-abc", ImageProvider: "grok", GrokKey: "xai-g" });
	assert.equal(ds.tavily.ok, true);
	assert.equal(ds.serverTools, undefined, "启用 Tavily 后不再注入冲突的原厂 serverTools");
	assert.equal(ds.image.ok, true, "Tavily 不与画图互斥");
	assert.equal(ds.system, defaultSystemPrompt(true, true));
	assert.match(ds.system, /tavily_search/);

	// 未启用 Tavily 时系统提示词不提 tavily_search
	const off = resolveConfig({ Provider: "grok", GrokKey: "xai-g" });
	assert.equal(off.tavily, null);
	assert.equal(off.system, defaultSystemPrompt(false, false));
	assert.doesNotMatch(off.system, /tavily_search/);
});

// ---------- 4. converse() 多轮工具闭环 ----------

test("converse：四种协议（openai / azure / responses / anthropic）完整走通 Tavily 搜索并合并来源引用", async t => {
	const tavily = await startUpstream((_, res) =>
		reply(res, {
			answer: "2026 年苹果发布了新芯片。",
			results: [{ title: "Apple Newsroom", url: "https://apple.example.com/news", content: "芯片性能提升显著。" }],
		}),
	);
	t.after(() => tavily.close());

	const scenarios = [
		{
			format: "openai",
			first: () => ({ choices: [{ message: { content: null, tool_calls: [{ id: "oa_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"Apple chip"}' } }] } }] }),
			second: () => ({ choices: [{ message: { content: "苹果发布了新芯片。", annotations: [{ type: "url_citation", url_citation: { url: "https://model.example.com/ref", title: "模型来源" } }] } }] }),
			checkSecondReq: body => {
				assert.equal(body.messages.at(-1).role, "tool");
				assert.equal(body.messages.at(-1).tool_call_id, "oa_1");
				assert.ok(body.messages.at(-1).content.includes("芯片性能提升显著"));
			},
		},
		{
			format: "azure",
			first: () => ({ choices: [{ message: { content: null, tool_calls: [{ id: "az_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"Apple chip"}' } }] } }] }),
			second: () => ({ choices: [{ message: { content: "Azure 总结完成。" } }] }),
			checkSecondReq: body => {
				assert.equal(body.messages.at(-1).role, "tool");
				assert.equal(body.messages.at(-1).tool_call_id, "az_1");
			},
		},
		{
			format: "responses",
			first: () => ({ output: [{ type: "function_call", call_id: "resp_1", name: "tavily_search", arguments: '{"query":"Apple chip"}' }] }),
			second: () => ({ output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "Responses 总结完成。" }] }] }),
			checkSecondReq: body => {
				assert.deepEqual(
					body.input.slice(-2).map(item => [item.type, item.call_id]),
					[
						["function_call", "resp_1"],
						["function_call_output", "resp_1"],
					],
				);
			},
		},
		{
			format: "anthropic",
			first: () => ({ type: "message", content: [{ type: "tool_use", id: "ant_1", name: "tavily_search", input: { query: "Apple chip" } }] }),
			second: () => ({ type: "message", content: [{ type: "text", text: "Claude 总结完成。" }] }),
			checkSecondReq: body => {
				assert.equal(body.messages.at(-1).role, "user");
				assert.equal(body.messages.at(-1).content[0].type, "tool_result");
				assert.equal(body.messages.at(-1).content[0].tool_use_id, "ant_1");
			},
		},
	];

	for (const scenario of scenarios) {
		const llm = await startUpstream((_, res) => reply(res, llm.requests.length === 1 ? scenario.first() : scenario.second()));
		t.after(() => llm.close());
		surge.reset();
		surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

		const cfg = custom({ Format: scenario.format, URL: scenario.format === "azure" ? llm.url : `${llm.url}/v1` }, { TavilySearch: "1", TavilyKey: "tvly-key-123456" });
		const outcome = await converse(cfg, [user("最新苹果芯片")], Date.now());
		assert.equal(outcome.ok, true, scenario.format);
		assert.equal(llm.requests.length, 2, scenario.format);
		scenario.checkSecondReq(llm.requests[1].body);
		assert.ok(
			outcome.annotations.some(item => item.url_citation.url === "https://apple.example.com/news"),
			`${scenario.format} 应保留 Tavily 引用`,
		);
		if (scenario.format === "openai") assert.equal(outcome.annotations.length, 2, "合并 Tavily 与模型引用");
	}
});

test("converse：最多执行 MAX_TOOL_ROUNDS（2）轮工具调用，达到上限后用 tool_choice:none 收口并合并两轮引用", async t => {
	let tavilyRound = 0;
	const tavily = await startUpstream((req, res) => {
		tavilyRound++;
		return reply(res, {
			results: [
				{ title: `第${tavilyRound}轮来源`, url: `https://round.example.com/${tavilyRound}`, content: `内容 ${req.body.query}` },
				{ title: "重复来源", url: "https://round.example.com/1", content: "重复" },
			],
		});
	});
	const llm = await startUpstream((_, res) => {
		const n = llm.requests.length;
		if (n <= 2) return reply(res, { choices: [{ message: { content: null, tool_calls: [{ id: `c_${n}`, type: "function", function: { name: "tavily_search", arguments: JSON.stringify({ query: `q${n}` }) } }] } }] });
		return reply(res, { choices: [{ message: { content: "综合两轮搜索的最终答案。" } }] });
	});
	t.after(() => Promise.all([tavily.close(), llm.close()]));
	surge.reset();
	surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

	assert.equal(MAX_TOOL_ROUNDS, 2);
	const cfg = resolveConfig({ Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "m", TavilySearch: "1", TavilyKey: "tvly-k" });
	const outcome = await converse(cfg, [user("查两件事")], Date.now());
	assert.equal(outcome.ok, true);
	assert.equal(outcome.text, "综合两轮搜索的最终答案。");
	assert.equal(tavily.requests.length, 2);
	assert.equal(llm.requests.length, 3);
	assert.equal(llm.requests[1].body.tool_choice, undefined, "第 1 轮后仍允许继续调工具");
	assert.equal(llm.requests[2].body.tool_choice, "none", "满 2 轮后强制收口禁调工具");
	assert.deepEqual(
		outcome.annotations.map(item => item.url_citation.url),
		["https://round.example.com/1", "https://round.example.com/2"],
	);
});

test("converse：剩余时间不足时跳过外部工具执行，直接用 tool_choice:none 收口让模型回答", async t => {
	const tavily = await startUpstream((_, res) => reply(res, { results: [] }));
	const llm = await startUpstream((_, res) => {
		if (llm.requests.length === 1) {
			return reply(res, { choices: [{ message: { content: null, tool_calls: [{ id: "slow_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"x"}' } }] } }] });
		}
		return reply(res, { choices: [{ message: { content: "时间紧张，按已有知识直接答复。" } }] });
	});
	t.after(() => Promise.all([tavily.close(), llm.close()]));
	surge.reset();
	surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

	const cfg = resolveConfig({ Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "m", Timeout: "10", TavilySearch: "1", TavilyKey: "tvly-k" });
	// 已经过去 3.5 秒，仅剩 6 秒（< MIN_TOOL_SECONDS 但 >= MIN_SECONDS），应跳过 Tavily 直接收口
	const outcome = await converse(cfg, [user("查一下")], Date.now() - 3500);
	assert.equal(outcome.ok, true);
	assert.equal(outcome.text, "时间紧张，按已有知识直接答复。");
	assert.equal(tavily.requests.length, 0, "剩余秒数不足时不发 Tavily 请求");
	assert.equal(llm.requests.length, 2);
	assert.equal(llm.requests[1].body.tool_choice, "none");
	assert.match(llm.requests[1].body.messages.at(-1).content, /剩余时间不足/);
});

test("converse：Tavily 调用失败时把简洁错误回传给模型，优雅降级回答而不崩溃", async t => {
	const tavily = await startUpstream((_, res) => reply(res, { error: "rate limit" }, 429));
	const llm = await startUpstream((_, res) => {
		if (llm.requests.length === 1) {
			return reply(res, { choices: [{ message: { content: null, tool_calls: [{ id: "err_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"btc"}' } }] } }] });
		}
		return reply(res, { choices: [{ message: { content: "当前搜索服务暂时不可用，以下是基于已有知识的回答。" } }] });
	});
	t.after(() => Promise.all([tavily.close(), llm.close()]));
	surge.reset();
	surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

	const cfg = resolveConfig({ Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "m", TavilySearch: "1", TavilyKey: "tvly-secret-never-leak" });
	const outcome = await converse(cfg, [user("比特币多少钱")], Date.now());
	assert.equal(outcome.ok, true);
	assert.match(outcome.text, /暂时不可用/);
	const toolMsg = llm.requests[1].body.messages.at(-1);
	assert.equal(toolMsg.role, "tool");
	assert.match(toolMsg.content, /工具调用失败：Tavily 返回 429/);
	assert.ok(!toolMsg.content.includes("tvly-secret-never-leak"));
});

test("converse：与 IMAGE_TOOL 共存——单调画图直走 drawImage；同轮同时调搜索与画图时优先执行搜索且不丢 tool_call_id，二轮可继续画图", async t => {
	const png = fakePng(128, 128);
	const tavily = await startUpstream((_, res) => reply(res, { results: [{ title: "熊猫资料", url: "https://panda.example.com", content: "大熊猫黑白相间。" }] }));
	let chatCount = 0;
	const up = await startFakeProvider({
		chat: () => {
			chatCount++;
			if (chatCount === 1) {
				// 同时调用搜索与画图
				return {
					body: {
						choices: [
							{
								message: {
									content: null,
									tool_calls: [
										{ id: "c_img", type: "function", function: { name: IMAGE_TOOL.name, arguments: '{"prompt":"panda"}' } },
										{ id: "c_search", type: "function", function: { name: "tavily_search", arguments: '{"query":"大熊猫外观"}' } },
									],
								},
							},
						],
					},
				};
			}
			// 第二轮结合搜索结果正式画图
			return { body: { choices: [{ message: { content: null, tool_calls: [{ id: "c_img_2", type: "function", function: { name: IMAGE_TOOL.name, arguments: '{"prompt":"black and white giant panda","caption":"一只大熊猫"}' } }] } }] } };
		},
		image: () => ({ body: { data: [{ b64_json: bytesToBase64(png) }] } }),
	});
	t.after(() => Promise.all([tavily.close(), up.close()]));
	surge.reset();
	surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

	const cfg = resolveConfig({ Provider: "relay", RelayURL: `${up.url}/v1`, RelayModel: "m", ImageProvider: "relay", ImageModel: "img", TavilySearch: "1", TavilyKey: "tvly-k" });
	const outcome = await converse(cfg, [user("查一下大熊猫长什么样并画一张")], Date.now());
	assert.equal(outcome.ok, true);
	assert.equal(outcome.kind, "image");
	assert.equal(outcome.text, "一只大熊猫");
	assert.equal(tavily.requests.length, 1);

	const chatReqs = up.requests.filter(r => r.url.endsWith("/chat/completions"));
	assert.equal(chatReqs.length, 2);
	// 首轮同时注入了画图与 Tavily 两个工具
	assert.deepEqual(
		chatReqs[0].body.tools.map(item => item.function.name),
		["generate_image", "tavily_search"],
	);
	// 第二轮回传了两个 tool_call_id 的结果（画图延后说明 + 搜索结果），未丢任何结果
	const returnedTools = chatReqs[1].body.messages.filter(m => m.role === "tool");
	assert.deepEqual(
		returnedTools.map(m => m.tool_call_id),
		["c_img", "c_search"],
	);
	assert.match(returnedTools[0].content, /重新调用 generate_image/);
	assert.match(returnedTools[1].content, /大熊猫黑白相间/);
});

// ---------- 5. Web 设置面板与 Shadowrocket 集成校验 ----------

test("设置面板（Shadowrocket 模式）：Tavily 卡片支持填 Key 自动开启、密钥掩码、测试搜索、保存与清除，响应与页面不含明文", async t => {
	const tavily = await startUpstream((_, res) => reply(res, { answer: "OK", results: [{ title: "Apple Siri", url: "https://apple.com/siri", content: "Siri info" }] }));
	t.after(() => tavily.close());

	const panel = await openPanel({ args: { Provider: "grok", GrokKey: "xai-abcdefghijkl" }, app: "Shadowrocket" });
	surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

	panel.go("模型");
	assert.ok(panel.titles().includes("Tavily 搜索"));
	assert.equal(panel.isOn("Tavily 搜索"), false);

	const secret = "tvly-shadowrocket-secret-987654";
	panel.type(panel.input("Tavily 搜索", "密钥"), secret);
	assert.equal(panel.isOn("Tavily 搜索"), true, "填写密钥时自动开启开关");
	assert.equal(panel.barCount(), "2 项未保存");

	panel.cardButton("Tavily 搜索", "测试搜索").click();
	await panel.settle();
	assert.equal(panel.calls.at(-1).action, "tavily-test");
	assert.match(panel.section("Tavily 搜索").querySelector(".result").textContent, /成功.*返回 1 条/);

	panel.button("保存").click();
	await panel.settle();
	assert.equal(readSettings().TavilySearch, "1");
	assert.equal(readSettings().TavilyKey, secret);
	assert.equal(panel.input("Tavily 搜索", "密钥").attrs.placeholder, "已填写 tvly…7654");
	assert.ok(!panel.dump().includes("shadowrocket-secret"), "保存后页面不留密钥明文");

	// state 接口返回遮蔽提示，不返回明文
	const view = await handleApi("state", "{}");
	assert.deepEqual(view.secrets.TavilyKey, { hint: "tvly…7654" });
	assert.equal("TavilyKey" in view.values, false);
	assert.equal(view.values.TavilySearch, "1");
	assert.match(view.builtin.plain, /tavily_search/);
	assert.ok(!JSON.stringify(view).includes("shadowrocket-secret"));

	// 清除密钥
	panel.cardButton("Tavily 搜索", "清除密钥").click();
	assert.equal(panel.input("Tavily 搜索", "密钥").attrs.placeholder, "保存后会清除");
	panel.button("保存").click();
	await panel.settle();
	assert.equal(readSettings().TavilyKey, "");
	assert.equal(panel.input("Tavily 搜索", "密钥").attrs.placeholder, "tvly-…");
});

test("Shadowrocket 模块与 run() 完整闭环：无 $argument、从 $persistentStore 读取设置面板保存的 Tavily 配置并输出 Siri 来源卡片", async t => {
	const mod = renderShadowrocket({ version: "1.7.0", date: "2026-12-17 12:00:00", scriptBase: "https://raw.example.com/me/repo/main/dist" });
	assert.ok(!mod.includes("#!arguments") && !mod.includes("argument="), "Shadowrocket 通过 Web 设置面板配置");
	assert.ok(mod.includes("engine=webview"));

	const tavily = await startUpstream((_, res) => reply(res, { results: [{ title: "Shadowrocket Docs", url: "https://docs.example.com/sr", content: "支持 WebView 引擎。" }] }));
	const llm = await startUpstream((_, res) => {
		if (llm.requests.length === 1) {
			return reply(res, { choices: [{ message: { content: null, tool_calls: [{ id: "sr_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"Shadowrocket webview"}' } }] } }] });
		}
		return reply(res, { choices: [{ message: { content: "Shadowrocket 支持 WebView 引擎。" } }] });
	});
	t.after(() => Promise.all([tavily.close(), llm.close()]));
	surge.reset();
	surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

	// 模拟 Shadowrocket：没有模块参数，全靠设置面板写入 $persistentStore
	await handleApi("save", JSON.stringify({ set: { Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "m1", TavilyKey: "tvly-sr-1234567890", TavilySearch: "1" } }));
	setInput({ body: siriBody([{ type: "text", text: "嘿Siri查一下Shadowrocket" }]), argument: "" });
	await run();

	const frames = parseFrames(surge.done[0].response.body);
	assert.equal(joinDeltas(frames).json.content, "Shadowrocket 支持 WebView 引擎。");
	const added = frames.filter(f => f.event.endsWith("text.annotations[].added"));
	assert.equal(added.length, 1);
	assert.deepEqual(added[0].data[added[0].event].annotation.url_citation, { index: 0, title: "Shadowrocket Docs", url: "https://docs.example.com/sr" });
});

test("converse：多轮工具回传完整透传思考模型元数据（Gemini extra_content / thought_signature、DeepSeek reasoning_content、Anthropic thinking、Responses reasoning）", async t => {
	const tavily = await startUpstream((req, res) => reply(res, { results: [{ title: "结果", url: "https://res.example.com/1", content: `查到 ${req.body.query}` }] }));
	t.after(() => tavily.close());

	const cases = [
		{
			name: "Gemini extra_content.google.thought_signature（多工具并发）",
			format: "openai",
			first: {
				choices: [
					{
						message: {
							role: "assistant",
							content: null,
							extra_content: { google: { thought_signature: "msg-sig" } },
							tool_calls: [
								{
									id: "g_1",
									type: "function",
									function: { name: "tavily_search", arguments: '{ "query": "Gemini 4" }' },
									extra_content: { google: { thought_signature: "sig-tool-1" } },
								},
								{
									id: "g_2",
									type: "function",
									function: { name: "tavily_search", arguments: '{"query":"Tavily"}' },
								},
							],
						},
					},
				],
			},
			second: { choices: [{ message: { content: "Gemini 二轮成功。" } }] },
			verify(body) {
				const asst = body.messages.find(m => m.role === "assistant");
				assert.deepEqual(asst.extra_content, { google: { thought_signature: "msg-sig" } });
				assert.deepEqual(asst.tool_calls[0].extra_content, { google: { thought_signature: "sig-tool-1" } });
				assert.equal(asst.tool_calls[0].function.arguments, '{ "query": "Gemini 4" }');
				assert.equal("extra_content" in asst.tool_calls[1], false);
				assert.equal("reasoning_content" in asst, false);
			},
		},
		{
			name: "直接 thought_signature + DeepSeek reasoning_content",
			format: "openai",
			first: {
				choices: [
					{
						message: {
							role: "assistant",
							content: null,
							reasoning_content: "先检索最新动态",
							tool_calls: [
								{
									id: "d_1",
									type: "function",
									thought_signature: "direct-sig-1",
									function: { name: "tavily_search", arguments: '{"query":"DeepSeek"}' },
								},
							],
						},
					},
				],
			},
			second: { choices: [{ message: { content: "DeepSeek 二轮成功。" } }] },
			verify(body) {
				const asst = body.messages.find(m => m.role === "assistant");
				assert.equal(asst.reasoning_content, "先检索最新动态");
				assert.equal(asst.tool_calls[0].thought_signature, "direct-sig-1");
			},
		},
		{
			name: "Anthropic thinking + signature + redacted_thinking",
			format: "anthropic",
			first: {
				type: "message",
				content: [
					{ type: "thinking", thinking: "需要先搜索", signature: "ant-sig-1" },
					{ type: "redacted_thinking", data: "ant-redacted" },
					{ type: "tool_use", id: "a_1", name: "tavily_search", input: { query: "Claude" } },
				],
			},
			second: { type: "message", content: [{ type: "text", text: "Anthropic 二轮成功。" }] },
			verify(body) {
				const asst = body.messages.find(m => m.role === "assistant");
				assert.deepEqual(asst.content, [
					{ type: "thinking", thinking: "需要先搜索", signature: "ant-sig-1" },
					{ type: "redacted_thinking", data: "ant-redacted" },
					{ type: "tool_use", id: "a_1", name: "tavily_search", input: { query: "Claude" } },
				]);
			},
		},
		{
			name: "OpenAI Responses reasoning item（含 encrypted_content / summary / id）",
			format: "responses",
			first: {
				output: [
					{ type: "reasoning", id: "rs_42", summary: [{ type: "summary_text", text: "思考过程" }], encrypted_content: "enc_xyz" },
					{ type: "function_call", call_id: "r_1", name: "tavily_search", arguments: '{ "query": "OpenAI" }' },
				],
			},
			second: { output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "Responses 二轮成功。" }] }] },
			verify(body) {
				assert.deepEqual(body.input.slice(1), [
					{ type: "reasoning", id: "rs_42", summary: [{ type: "summary_text", text: "思考过程" }], encrypted_content: "enc_xyz" },
					{ type: "function_call", call_id: "r_1", name: "tavily_search", arguments: '{ "query": "OpenAI" }' },
					{ type: "function_call_output", call_id: "r_1", output: body.input.at(-1).output },
				]);
			},
		},
		{
			name: "标准 OpenAI 无扩展字段不多加无关字段",
			format: "openai",
			first: {
				choices: [
					{
						message: {
							role: "assistant",
							content: null,
							tool_calls: [{ id: "plain_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"plain"}' } }],
						},
					},
				],
			},
			second: { choices: [{ message: { content: "标准模型二轮成功。" } }] },
			verify(body) {
				const asst = body.messages.find(m => m.role === "assistant");
				assert.deepEqual(Object.keys(asst).sort(), ["content", "role", "tool_calls"]);
				assert.deepEqual(Object.keys(asst.tool_calls[0]).sort(), ["function", "id", "type"]);
			},
		},
	];

	for (const tc of cases) {
		const llm = await startUpstream((_, res) => reply(res, llm.requests.length === 1 ? tc.first : tc.second));
		t.after(() => llm.close());
		surge.reset();
		surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

		const cfg = custom({ Format: tc.format, URL: `${llm.url}/v1` }, { TavilySearch: "1", TavilyKey: "tvly-k" });
		const outcome = await converse(cfg, [user("测试思考模型工具闭环")], Date.now());
		assert.equal(outcome.ok, true, tc.name);
		assert.equal(llm.requests.length, 2, tc.name);
		tc.verify(llm.requests[1].body);
	}
});

// ---------- 6. 空回包收口、重试、降级与诊断 ----------

test("converse：满 MAX_TOOL_ROUNDS 后收口轮返回空文本（或拒收 tool_choice 后仍返回 toolCalls），自动去掉 tools 与 tool 历史用摘要收口重试并成功", async t => {
	let searchIdx = 0;
	const tavily = await startUpstream((req, res) => {
		searchIdx++;
		return reply(res, {
			answer: `第${searchIdx}轮摘要：${req.body.query}`,
			results: [{ title: `来源${searchIdx}`, url: `https://wrap.example.com/${searchIdx}`, content: `内容${searchIdx}` }],
		});
	});
	t.after(() => tavily.close());

	// 场景 A：第 3 次（tool_choice:"none"）模拟 Gemini 返回 content:null + finish_reason:"stop"
	{
		const llm = await startUpstream((_, res) => {
			const n = llm.requests.length;
			if (n <= 2) return reply(res, { choices: [{ finish_reason: "tool_calls", message: { content: null, tool_calls: [{ id: `w_${n}`, type: "function", function: { name: "tavily_search", arguments: JSON.stringify({ query: `事件${n}` }) } }] } }] });
			if (n === 3) return reply(res, { choices: [{ finish_reason: "stop", message: { content: null } }], usage: { prompt_tokens: 900, completion_tokens: 0 } });
			return reply(res, { choices: [{ finish_reason: "stop", message: { content: "无工具收口重试后的最终总结。" } }] });
		});
		t.after(() => llm.close());
		surge.reset();
		surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

		const logs = [];
		const orig = console.log;
		setLogLevel("INFO");
		console.log = (...args) => logs.push(args.join(" "));
		let outcome;
		try {
			const cfg = resolveConfig({ Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "gemini-4-hydrogen", RelayKey: "sk-secret-never-log", TavilySearch: "1", TavilyKey: "tvly-secret-never-log" });
			outcome = await converse(cfg, [user("今天科技新闻")], Date.now());
		} finally {
			console.log = orig;
			setLogLevel("OFF");
		}

		assert.equal(outcome.ok, true);
		assert.equal(outcome.text, "无工具收口重试后的最终总结。");
		assert.equal(llm.requests.length, 4);
		assert.equal(llm.requests[2].body.tool_choice, "none");
		// 第 4 次无工具收口重试：不带 tools / tool_choice，不含 role:"tool" 或 tool_calls，包含已查到的两轮资料
		const retryBody = llm.requests[3].body;
		assert.equal("tools" in retryBody, false, "收口重试不带 tools");
		assert.equal("tool_choice" in retryBody, false, "收口重试不带 tool_choice");
		assert.equal(
			retryBody.messages.some(m => m.role === "tool" || m.tool_calls),
			false,
			"收口重试不含 tool 历史",
		);
		assert.match(retryBody.messages.at(-1).content, /第1轮摘要.*第2轮摘要/s);
		assert.deepEqual(
			outcome.annotations.map(item => item.url_citation.url),
			["https://wrap.example.com/1", "https://wrap.example.com/2"],
		);
		const joinedLogs = logs.join("\n");
		assert.match(joinedLogs, /finish_reason=stop/);
		assert.ok(!joinedLogs.includes("sk-secret-never-log") && !joinedLogs.includes("tvly-secret-never-log"), "诊断日志绝不泄露密钥");
	}

	// 场景 B：满 2 轮后上游拒收 tool_choice:"none"（400），退回带 tools 后模型又吐第 3 轮 tool_calls + 空 content → 绝不报空，走无工具收口重试
	{
		searchIdx = 0;
		const llm = await startUpstream((req, res) => {
			if (req.body.tool_choice === "none") return reply(res, { error: { message: "tool_choice none is not supported" } }, 400);
			if (req.body.tools) {
				const n = llm.requests.length;
				return reply(res, { choices: [{ finish_reason: "tool_calls", message: { content: null, tool_calls: [{ id: `loop_${n}`, type: "function", function: { name: "tavily_search", arguments: JSON.stringify({ query: `循环${n}` }) } }] } }] });
			}
			return reply(res, { choices: [{ finish_reason: "stop", message: { content: "跳过多余 tool_calls 后成功收口。" } }] });
		});
		t.after(() => llm.close());
		surge.reset();
		surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

		const cfg = resolveConfig({ Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "m", TavilySearch: "1", TavilyKey: "tvly-k" });
		const outcome = await converse(cfg, [user("查最新动态")], Date.now());
		assert.equal(outcome.ok, true);
		assert.equal(outcome.text, "跳过多余 tool_calls 后成功收口。");
		assert.equal("tools" in llm.requests.at(-1).body, false);
	}
});

test("converse：Tavily 一轮拿到结果但二轮模型返回空文本（含 length 耗尽思考），自动重试 1 次放开 max_tokens；若重试仍空则回退展示 Tavily 摘要/要点与来源卡片", async t => {
	// 场景 A：二轮因思考耗尽用户设定的 MaxTokens 返回 finish_reason:length + content:null → 自动无工具重试并取消 max_tokens 后成功
	{
		const tavily = await startUpstream((_, res) => reply(res, { answer: "实时汇率 7.18。", results: [{ title: "汇率网", url: "https://fx.example.com/1", content: "美元兑人民币 7.18" }] }));
		const llm = await startUpstream((_, res) => {
			const n = llm.requests.length;
			if (n === 1) return reply(res, { choices: [{ message: { content: null, tool_calls: [{ id: "fx_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"美元汇率"}' } }] } }] });
			if (n === 2) return reply(res, { choices: [{ finish_reason: "length", message: { content: null, reasoning_content: "深度思考耗尽额度" } }], usage: { completion_tokens: 512, completion_tokens_details: { reasoning_tokens: 512 } } });
			return reply(res, { choices: [{ finish_reason: "stop", message: { content: "当前美元兑人民币约 7.18。" } }] });
		});
		t.after(() => Promise.all([tavily.close(), llm.close()]));
		surge.reset();
		surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

		const cfg = resolveConfig({ Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "gemini-4-hydrogen", MaxTokens: "512", TavilySearch: "1", TavilyKey: "tvly-k" });
		const outcome = await converse(cfg, [user("今天美元汇率多少")], Date.now());
		assert.equal(outcome.ok, true);
		assert.equal(outcome.text, "当前美元兑人民币约 7.18。");
		assert.equal(llm.requests.length, 3);
		assert.equal(llm.requests[1].body.max_tokens, 512);
		assert.equal("max_tokens" in llm.requests[2].body, false, "因 length 触发空回包重试时自动放开 max_tokens");
		assert.equal("tools" in llm.requests[2].body, false);
	}

	// 场景 B：二轮及收口重试全部返回空文本 → 回退展示 Tavily answer（有 answer 用 answer，无 answer 用前 3 条要点），保留 citations
	for (const withAnswer of [true, false]) {
		const tavily = await startUpstream((_, res) =>
			reply(res, {
				...(withAnswer && { answer: "2026 年 12 月东京今天晴，最高 12 度。" }),
				results: [
					{ title: "日本气象厅", url: "https://jma.example.com/tokyo", content: "东京今日晴朗，最高气温 12 摄氏度，微风。" },
					{ title: "天气预报", url: "https://wx.example.com/tokyo", content: "早晚偏凉建议加衣。" },
				],
			}),
		);
		const llm = await startUpstream((_, res) => {
			if (llm.requests.length === 1) return reply(res, { choices: [{ message: { content: null, tool_calls: [{ id: "wx_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"东京天气"}' } }] } }] });
			return reply(res, { choices: [{ finish_reason: "stop", message: { content: "" } }] });
		});
		t.after(() => Promise.all([tavily.close(), llm.close()]));
		surge.reset();
		surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

		const cfg = resolveConfig({ Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "gemini-4-hydrogen", TavilySearch: "1", TavilyKey: "tvly-k" });
		const outcome = await converse(cfg, [user("东京今天天气")], Date.now());
		assert.equal(outcome.ok, true, `withAnswer=${withAnswer} 应优雅回退而不报空错`);
		assert.equal(llm.requests.length, 3, "首轮 + 二轮空回包 + 重试 1 次");
		if (withAnswer) assert.match(outcome.text, /东京今天晴，最高 12 度/);
		else assert.match(outcome.text, /1\. 日本气象厅：东京今日晴朗/);
		assert.equal(outcome.annotations.length, 2, "回退时仍保留完整来源引用");
	}
});

test("converse：工具回传被上游 400 拒绝，或首轮带 tools 返回空文本（如 MALFORMED_FUNCTION_CALL），均自动走无工具重试恢复", async t => {
	const tavily = await startUpstream((_, res) => reply(res, { answer: "金价 2700 美元。", results: [{ title: "金价", url: "https://gold.example.com", content: "2700 美元/盎司" }] }));
	t.after(() => tavily.close());

	// 场景 A：二轮回传 tool_calls / role:tool 被上游 400 拒绝 → 改用无工具摘要收口重试成功
	{
		const llm = await startUpstream((req, res) => {
			if (llm.requests.length === 1) return reply(res, { choices: [{ message: { content: null, tool_calls: [{ id: "g_1", type: "function", function: { name: "tavily_search", arguments: '{"query":"金价"}' } }] } }] });
			if (req.body.messages.some(m => m.role === "tool")) return reply(res, { error: { message: "Expected string or list of content parts, got: null" } }, 400);
			return reply(res, { choices: [{ message: { content: "当前国际金价约 2700 美元/盎司。" } }] });
		});
		t.after(() => llm.close());
		surge.reset();
		surge.route = url => (url === TAVILY_ENDPOINT ? `${tavily.url}/search` : url);

		const cfg = resolveConfig({ Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "gemini-4-hydrogen", TavilySearch: "1", TavilyKey: "tvly-k" });
		const outcome = await converse(cfg, [user("今天金价多少")], Date.now());
		assert.equal(outcome.ok, true);
		assert.equal(outcome.text, "当前国际金价约 2700 美元/盎司。");
		assert.equal(outcome.annotations[0].url_citation.url, "https://gold.example.com");
	}

	// 场景 B：首轮带 tools 时模型返回空 content + 无 tool_calls（如 Gemini MALFORMED_FUNCTION_CALL）→ 去掉 tools 重试一次成功
	{
		const llm = await startUpstream((req, res) => {
			if (req.body.tools) return reply(res, { choices: [{ finish_reason: "stop", message: { content: null } }] });
			return reply(res, { choices: [{ finish_reason: "stop", message: { content: "去掉工具后正常回答。" } }] });
		});
		t.after(() => llm.close());
		surge.reset();

		const cfg = resolveConfig({ Provider: "relay", RelayURL: `${llm.url}/v1`, RelayModel: "gemini-4-hydrogen", TavilySearch: "1", TavilyKey: "tvly-k" });
		const outcome = await converse(cfg, [user("讲个冷笑话")], Date.now());
		assert.equal(outcome.ok, true);
		assert.equal(outcome.text, "去掉工具后正常回答。");
		assert.equal(llm.requests.length, 2);
		assert.equal("tools" in llm.requests[1].body, false);
	}
});

test("Tavily 常量：单条正文与总长上限保持信息密度与多轮稳定性平衡", () => {
	assert.equal(TAVILY_MAX_SNIPPET, 1000);
	assert.equal(TAVILY_MAX_TOTAL, 8000);
});
