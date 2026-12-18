import assert from "node:assert/strict";
import { test } from "node:test";
import { CHAT_IMAGE_LIMITS, EDIT_IMAGE_LIMITS, canCompressImages, compressImage, compressImages, compressMessages, estimatedBytes } from "../src/compress.mjs";

/** 生成指定字节数左右的假 base64 字符串 */
const bigBase64 = bytes => "A".repeat(Math.ceil((bytes * 4) / 3));

/** 构造可记录缩放尺寸、质量、清理行为的假 WebView DOM 环境 */
function createMockWebView({ width = 4032, height = 3024, outB64 = "QUJD", failLoad = false, failContext = false, outMime = "image/jpeg" } = {}) {
	const records = { drawn: [], canvases: [], images: [] };
	class FakeImage {
		constructor() {
			this.naturalWidth = width;
			this.naturalHeight = height;
			this.width = width;
			this.height = height;
			this.onload = null;
			this.onerror = null;
			this._src = "";
			records.images.push(this);
		}
		get src() {
			return this._src;
		}
		set src(value) {
			this._src = value;
			if (!value) return;
			queueMicrotask(() => {
				if (failLoad) this.onerror?.(new Error("decode error"));
				else this.onload?.();
			});
		}
	}
	const document = {
		createElement(tag) {
			assert.equal(tag, "canvas");
			const canvas = {
				width: 0,
				height: 0,
				getContext(kind) {
					assert.equal(kind, "2d");
					if (failContext) return null;
					return {
						fillStyle: "",
						fillRect(x, y, w, h) {
							records.drawn.push({ op: "fill", x, y, w, h, fillStyle: this.fillStyle });
						},
						drawImage(_img, x, y, w, h) {
							records.drawn.push({ op: "draw", x, y, w, h, canvasW: canvas.width, canvasH: canvas.height });
						},
					};
				},
				toDataURL(mime, quality) {
					records.drawn.push({ op: "export", mime, quality });
					return `data:${outMime};base64,${outB64}`;
				},
			};
			records.canvases.push(canvas);
			return canvas;
		},
	};
	return { env: { Image: FakeImage, document }, records };
}

test("estimatedBytes / canCompressImages：准确估算体积并检测 WebView 环境", () => {
	assert.equal(estimatedBytes(""), 0);
	assert.equal(estimatedBytes("QUJD"), 3);
	assert.equal(estimatedBytes("QUJDRA=="), 4);
	assert.equal(canCompressImages({}), false);
	assert.equal(canCompressImages(createMockWebView().env), true);
});

test("compressImage：WebView 环境下对超过 400KB 的相册大图按聊天预设（<=1024px / 0.80）与改图预设（<=1536px / 0.85）缩放，并释放 Image/Canvas 内存", async () => {
	const raw = { type: "image", mime: "image/png", data: bigBase64(1_200_000) };

	const chatMock = createMockWebView({ width: 4032, height: 3024, outB64: "SMALLCHAT" });
	const chatOut = await compressImage(raw, { ...CHAT_IMAGE_LIMITS, env: chatMock.env });
	assert.deepEqual(chatOut, { type: "image", mime: "image/jpeg", data: "SMALLCHAT" });
	const chatDraw = chatMock.records.drawn.find(item => item.op === "draw");
	const chatExport = chatMock.records.drawn.find(item => item.op === "export");
	assert.deepEqual([chatDraw.w, chatDraw.h], [1024, 768]);
	assert.deepEqual([chatExport.mime, chatExport.quality], ["image/jpeg", 0.8]);
	// 验证内存引用已释放
	assert.equal(chatMock.records.images[0].src, "");
	assert.equal(chatMock.records.images[0].onload, null);
	assert.equal(chatMock.records.images[0].onerror, null);
	assert.deepEqual([chatMock.records.canvases[0].width, chatMock.records.canvases[0].height], [0, 0]);

	const editMock = createMockWebView({ width: 3024, height: 4032, outB64: "SMALLEDIT" });
	const editOut = await compressImage(raw, { ...EDIT_IMAGE_LIMITS, env: editMock.env });
	assert.deepEqual(editOut, { type: "image", mime: "image/jpeg", data: "SMALLEDIT" });
	const editDraw = editMock.records.drawn.find(item => item.op === "draw");
	const editExport = editMock.records.drawn.find(item => item.op === "export");
	assert.deepEqual([editDraw.w, editDraw.h], [1152, 1536]);
	assert.deepEqual([editExport.mime, editExport.quality], ["image/jpeg", 0.85]);
	assert.deepEqual([editMock.records.canvases[0].width, editMock.records.canvases[0].height], [0, 0]);
});

test("compressImage：非 WebView、小于阈值、加载失败、Canvas 不可用或压缩后反而变大时零报错回退原图", async () => {
	const big = { mime: "image/jpeg", data: bigBase64(600_000) };
	const small = { mime: "image/jpeg", data: bigBase64(100_000) };

	// 非 WebView（Node / JSC）
	assert.strictEqual(await compressImage(big, { env: {} }), big);

	// 小于 400KB 阈值，不触发解码
	const untouched = createMockWebView();
	assert.strictEqual(await compressImage(small, { ...CHAT_IMAGE_LIMITS, env: untouched.env }), small);
	assert.equal(untouched.records.images.length, 0);

	// 图片解码失败
	const failed = createMockWebView({ failLoad: true });
	assert.strictEqual(await compressImage(big, { ...CHAT_IMAGE_LIMITS, env: failed.env }), big);
	assert.equal(failed.records.images[0].src, "", "失败路径同样释放 img.src");

	// Canvas context 获取失败
	const noCtx = createMockWebView({ failContext: true });
	assert.strictEqual(await compressImage(big, { ...CHAT_IMAGE_LIMITS, env: noCtx.env }), big);
	assert.deepEqual([noCtx.records.canvases[0].width, noCtx.records.canvases[0].height], [0, 0]);

	// 导出结果不小于原图
	const larger = createMockWebView({ outB64: `${big.data}EXTRA` });
	assert.strictEqual(await compressImage(big, { ...CHAT_IMAGE_LIMITS, env: larger.env }), big);
});

test("compressMessages / compressImages：串行压缩且不修改原消息，保留 text 与 image_ref", async () => {
	const big = bigBase64(700_000);
	const messages = [
		{ role: "user", parts: [{ type: "image", mime: "image/png", data: big }, { type: "text", text: "帮我修图" }] },
		{ role: "assistant", parts: [{ type: "text", text: "好的" }, { type: "image_ref", id: "abc", mime: "image/jpeg" }] },
	];
	const { env } = createMockWebView({ width: 2048, height: 1024, outB64: "COMPRESSED" });
	const out = await compressMessages(messages, { ...CHAT_IMAGE_LIMITS, env });
	assert.equal(out[0].parts[0].data, "COMPRESSED");
	assert.equal(out[0].parts[0].mime, "image/jpeg");
	assert.deepEqual(out[0].parts[1], { type: "text", text: "帮我修图" });
	assert.deepEqual(out[1].parts[1], { type: "image_ref", id: "abc", mime: "image/jpeg" });
	assert.equal(messages[0].parts[0].data, big, "不修改入参原图");

	const imgs = await compressImages([{ mime: "image/png", data: big }], { ...EDIT_IMAGE_LIMITS, env });
	assert.equal(imgs[0].data, "COMPRESSED");
	assert.strictEqual(await compressMessages(messages, { env: {} }), messages, "非 WebView 零拷贝原样返回");
});
