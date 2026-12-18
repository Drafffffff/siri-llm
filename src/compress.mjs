import { log } from "./log.mjs";

/** 超过此字节数的输入照片才尝试缩放压缩（400 KB）；已经足够小的图片原样透传 */
export const DEFAULT_MIN_IMAGE_BYTES = 400 * 1024;
/** 首轮对话/视觉识图用的压缩预设：缩至长边 <= 1024px 的 JPEG 0.80，将 1–4 MB 压到 ~100–250 KB */
export const CHAT_IMAGE_LIMITS = Object.freeze({ maxSide: 1024, quality: 0.8, minBytes: DEFAULT_MIN_IMAGE_BYTES });
/** 第二轮绘图/改图用的压缩预设：温和缩至长边 <= 1536px 的 JPEG 0.85，兼顾细节与防代理内存溢出 */
export const EDIT_IMAGE_LIMITS = Object.freeze({ maxSide: 1536, quality: 0.85, minBytes: DEFAULT_MIN_IMAGE_BYTES });

/** 等待 WebView 解码单张图片的上限（毫秒），避免损坏图片卡死脚本 */
const LOAD_TIMEOUT_MS = 5000;
const DATA_URL = /^data:([^;,]+);base64,([\s\S]+)$/;

/**
 * 估算 base64 文本对应的原始字节数。
 * @param {string} b64 base64 文本
 * @returns {number} 字节数
 */
export function estimatedBytes(b64) {
	if (typeof b64 !== "string" || !b64) return 0;
	const pad = b64.endsWith("==") ? 2 : b64.endsWith("=") ? 1 : 0;
	return Math.max(0, Math.floor((b64.length * 3) / 4) - pad);
}

/**
 * 当前运行环境是否具备 WebView Canvas 压缩能力（Shadowrocket / Surge engine=webview 下可用，Node / JSC 下为 false）。
 * @param {object} [env] 全局环境（测试时可注入假 DOM）
 * @returns {boolean} 可用返回 true
 */
export const canCompressImages = (env = globalThis) => typeof env?.Image === "function" && typeof env?.document?.createElement === "function";

/**
 * 用 WebView 的 Image + Canvas 缩放并重编码单张 base64 图片为 JPEG。
 * - 非 WebView 环境、未超过阈值、解码失败或压缩后体积没有变小时，零报错原样返回；
 * - 完成后立即清空 img.src 与 canvas 尺寸并断开引用，避免 WKWebView 内存滞留。
 * @param {{mime:string,data:string,type?:string}} image 图片对象
 * @param {{maxSide?:number,quality?:number,minBytes?:number,timeoutMs?:number,env?:object}} [options] 压缩参数
 * @returns {Promise<{mime:string,data:string,type?:string}>} 压缩后的图片或原图
 */
export async function compressImage(image, { maxSide = CHAT_IMAGE_LIMITS.maxSide, quality = CHAT_IMAGE_LIMITS.quality, minBytes = DEFAULT_MIN_IMAGE_BYTES, timeoutMs = LOAD_TIMEOUT_MS, env = globalThis } = {}) {
	if (!image || typeof image.data !== "string" || !image.data) return image;
	const beforeBytes = estimatedBytes(image.data);
	if (beforeBytes <= minBytes || !canCompressImages(env)) return image;

	let img = null;
	let canvas = null;
	let ctx = null;
	let timer = null;
	try {
		img = new env.Image();
		await new Promise((resolve, reject) => {
			let settled = false;
			const finish = (ok, err) => {
				if (settled) return;
				settled = true;
				if (timer !== null) {
					clearTimeout(timer);
					timer = null;
				}
				if (ok) resolve();
				else reject(err);
			};
			img.onload = () => finish(true);
			img.onerror = err => finish(false, err ?? new Error("image load failed"));
			timer = setTimeout(() => finish(false, new Error("image load timeout")), timeoutMs);
			img.src = `data:${image.mime || "image/jpeg"};base64,${image.data}`;
		});

		const width = Number(img.naturalWidth || img.width);
		const height = Number(img.naturalHeight || img.height);
		if (!(width > 0 && height > 0)) return image;

		const longest = Math.max(width, height);
		const scale = longest > maxSide ? maxSide / longest : 1;
		const targetW = Math.max(1, Math.round(width * scale));
		const targetH = Math.max(1, Math.round(height * scale));

		canvas = env.document.createElement("canvas");
		if (!canvas || typeof canvas.getContext !== "function" || typeof canvas.toDataURL !== "function") return image;
		canvas.width = targetW;
		canvas.height = targetH;
		ctx = canvas.getContext("2d");
		if (!ctx || typeof ctx.drawImage !== "function") return image;
		if (typeof ctx.fillRect === "function") {
			ctx.fillStyle = "#ffffff";
			ctx.fillRect(0, 0, targetW, targetH);
		}
		ctx.drawImage(img, 0, 0, targetW, targetH);

		const outUrl = canvas.toDataURL("image/jpeg", quality);
		const match = DATA_URL.exec(typeof outUrl === "string" ? outUrl : "");
		if (!match || match[2].length >= image.data.length) return image;

		const afterBytes = estimatedBytes(match[2]);
		log.info(`压缩输入图片：${Math.round(beforeBytes / 1024)} KB -> ${Math.round(afterBytes / 1024)} KB（${targetW}x${targetH}）`);
		return { ...image, mime: match[1] || "image/jpeg", data: match[2] };
	} catch {
		return image;
	} finally {
		if (timer !== null) clearTimeout(timer);
		if (img) {
			img.onload = null;
			img.onerror = null;
			try {
				img.src = "";
			} catch {
				// 忽略宿主清理异常
			}
			img = null;
		}
		if (canvas) {
			try {
				canvas.width = 0;
				canvas.height = 0;
			} catch {
				// 忽略宿主清理异常
			}
			canvas = null;
		}
		ctx = null;
	}
}

/**
 * 串行压缩一组参考图片（逐张处理，避免多张大图同时解码导致 WKWebView 峰值内存飙升）。
 * @param {{mime:string,data:string}[]} images 参考图片列表
 * @param {object} [options] 压缩参数
 * @returns {Promise<{mime:string,data:string}[]>} 压缩后的图片列表（不修改入参）
 */
export async function compressImages(images, options = {}) {
	if (!Array.isArray(images) || images.length === 0 || !canCompressImages(options.env)) return images;
	const out = [];
	for (const image of images) out.push(await compressImage(image, options));
	return out;
}

/**
 * 串行压缩消息列表中的所有图片片段（不修改入参，跳过 text 与 image_ref）。
 * @param {{role:string,parts:object[]}[]} messages 内部消息
 * @param {object} [options] 压缩参数
 * @returns {Promise<{role:string,parts:object[]}[]>} 新消息数组；非 WebView 环境原样返回
 */
export async function compressMessages(messages, options = {}) {
	if (!Array.isArray(messages) || messages.length === 0 || !canCompressImages(options.env)) return messages;
	const hasImage = messages.some(message => Array.isArray(message.parts) && message.parts.some(part => part?.type === "image"));
	if (!hasImage) return messages;
	const out = [];
	for (const message of messages) {
		const parts = [];
		for (const part of message.parts ?? []) {
			parts.push(part?.type === "image" ? await compressImage(part, options) : part);
		}
		out.push({ ...message, parts });
	}
	return out;
}
