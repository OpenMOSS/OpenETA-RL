import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { contentText, type Message } from "@earendil-works/pi-ai";
import {
	buildSessionProjection,
	convertToLlm,
	estimateTokens,
	serializeConversation,
	sessionEntryToContextMessages,
	type FileOperations,
	type SessionBeforeCompactEvent,
	type SessionEntry,
} from "@earendil-works/pi-coding-agent";

const CONTEXT_FREE_ENTRY_TYPES = new Set(["custom", "label", "session_info", "usage", "thinking_level_change"]);
const MESSAGE_ARRAY_KEYS = ["messages", "input"] as const;
const OUTPUT_LIMIT_KEYS = new Set(["max_tokens", "max_output_tokens", "max_completion_tokens"]);
const PI_PROMPT_CHARS = 1_200;
const COLD_TOOL_RESULT_MAX_CHARS = 6_000;
const COLD_TOOL_ARG_MAX_CHARS = 2_500;
const DEFAULT_CONTEXT_WINDOW_TOKENS = 100_000;

export const COLD_FALLBACK_SYSTEM_PROMPT = `You are a context summarization assistant. Your task is to read a conversation transcript and produce a structured checkpoint summary so another LLM can continue the work seamlessly.

Do NOT continue the conversation. Do NOT respond to any questions or requests in the conversation. Do NOT call any tools. ONLY output the structured Markdown summary.`;

export type Payload = Record<string, unknown>;

export interface CachedPrefix {
	payload: Payload;
	key: string;
}

export function isPlainObject(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function messageArrayKey(payload: Payload): string | undefined {
	return MESSAGE_ARRAY_KEYS.find((key) => Array.isArray(payload[key]));
}

function sameMessage(a: AgentMessage, b: AgentMessage): boolean {
	// Pi stamps a custom message's entry when it saves it, which can be after it was sent.
	if (a.role === "custom" && b.role === "custom") return a.customType === b.customType && JSON.stringify(a.content) === JSON.stringify(b.content);
	if (a.role !== b.role || a.timestamp !== b.timestamp) return false;
	return a.role !== "toolResult" || b.role !== "toolResult" || a.toolCallId === b.toolCallId;
}

function entryMessage(entry: SessionEntry): AgentMessage | undefined {
	if (entry.type === "message") return entry.message;
	if (entry.type === "custom_message") return sessionEntryToContextMessages(entry)[0];
	return undefined;
}

export function trailingMessages(entries: SessionEntry[], transcript: AgentMessage[]): { messages: AgentMessage[] } | { reason: string } {
	const last = transcript.findLast((message) => message.role !== "system");
	const index = !last
		? -1
		: last.role === "custom"
			? entries.findIndex((entry) => entry.type === "custom_message" && Date.parse(entry.timestamp) >= last.timestamp && sameMessage(sessionEntryToContextMessages(entry)[0], last))
			: entries.findLastIndex((entry) => entry.type === "message" && sameMessage(entry.message, last));
	if (index === -1) return { reason: "its last message is no longer on this branch" };
	const messages: AgentMessage[] = [];
	for (const entry of entries.slice(index + 1)) {
		const message = entryMessage(entry);
		if (message) messages.push(message);
		else if (entry.type === "compaction" && transcript.some((message) => message.role === "compactionSummary" && message.timestamp === Date.parse(entry.timestamp))) continue;
		else if (!CONTEXT_FREE_ENTRY_TYPES.has(entry.type)) return { reason: `a ${entry.type} entry came after it` };
	}
	return { messages };
}

function canonical(value: unknown): string {
	// Pi moves the cache breakpoint to the newest message on every request.
	return JSON.stringify(value, (key, field) => (key === "cache_control" ? undefined : field)) ?? "undefined";
}

export interface PrefixMismatch {
	reason: string;
	captured?: string;
	rebuilt?: string;
}

function difference(reason: string, captured: string, rebuilt: string): PrefixMismatch {
	let at = 0;
	while (at < captured.length && captured[at] === rebuilt[at]) at++;
	const from = Math.max(0, at - 40);
	return { reason, captured: captured.slice(from, at + 160), rebuilt: rebuilt.slice(from, at + 160) };
}

function prefixMismatch(captured: Payload, rebuilt: Payload, key: string, cacheNeutral: ReadonlySet<string>): PrefixMismatch | undefined {
	for (const field of new Set([...Object.keys(captured), ...Object.keys(rebuilt)])) {
		if (field === key || OUTPUT_LIMIT_KEYS.has(field) || cacheNeutral.has(field)) continue;
		const [was, now] = [canonical(captured[field]), canonical(rebuilt[field])];
		if (was !== now) return difference(`request field "${field}" differs`, was, now);
	}
	const before = captured[key] as unknown[];
	const after = rebuilt[key];
	if (!Array.isArray(after)) return { reason: `request has no "${key}" array` };
	let end = before.length;
	// The active effort trails the cache breakpoint, and the next request moves it after the new turns.
	while (end > 0 && isTrailingEffort(before[end - 1])) end--;
	if (after.length <= end) return { reason: "request is shorter than the cached one" };
	for (let index = 0; index < end; index++) {
		const [was, now] = [canonical(before[index]), canonical(after[index])];
		if (was !== now) return difference(`message ${index} differs`, was, now);
	}
	return undefined;
}

function isTrailingEffort(item: unknown): boolean {
	return isPlainObject(item) && (item.role === "system" || item.type === "configuration_update");
}

export function withSharedPrefixCache(payload: Payload, cacheKey: string): Payload {
	const input = payload.input;
	if (typeof payload.prompt_cache_key !== "string" || !isPlainObject(payload.prompt_cache_options) || !Array.isArray(input)) return payload;
	const [first, ...rest] = input;
	if (!isPlainObject(first) || first.role !== "developer" || typeof first.content !== "string") return payload;
	const content = [{ type: "input_text", text: first.content, prompt_cache_breakpoint: { mode: "explicit", ttl: "12h" } }];
	return { ...payload, prompt_cache_key: cacheKey, input: [{ ...first, content }, ...rest] };
}

export function withKimiLongCache(payload: Payload): Payload {
	if (payload.prompt_cache_retention !== "24h" || "prompt_cache_options" in payload) return payload;
	return { ...payload, prompt_cache_options: { mode: "implicit", ttl: "1h" } };
}

export function summaryPayload(
	params: unknown,
	prefix: CachedPrefix,
	sharedKey: string | undefined,
	cacheNeutral: ReadonlySet<string>,
): { sharedPrefix: boolean } & ({ payload: Payload } | PrefixMismatch) {
	if (!isPlainObject(params)) return { reason: "the provider payload is not an object", sharedPrefix: false };
	const shared = sharedKey ? withSharedPrefixCache(params, sharedKey) : params;
	const sharedPrefix = shared !== params;
	const missing = Object.keys(prefix.payload).filter((field) => !(field in shared));
	const payload = { ...shared, ...Object.fromEntries(missing.map((field) => [field, prefix.payload[field]])) };
	const mismatch = prefixMismatch(prefix.payload, payload, prefix.key, cacheNeutral);
	return mismatch ? { ...mismatch, sharedPrefix } : { payload, sharedPrefix };
}

function messagePreview(message: Message): string | undefined {
	let text: string | undefined;
	if (message.role === "user") {
		text = contentText(message.content);
	} else if (message.role === "assistant") {
		text = message.content
			.flatMap((block) => (block.type === "text" ? [block.text] : block.type === "toolCall" ? [`[tool call: ${block.name} ${JSON.stringify(block.arguments)}]`] : []))
			.join("\n");
	}
	text = text?.trim();
	if (!text) return undefined;
	return text.length > 400 ? `${text.slice(0, 400)}…` : text;
}

export interface KeptStart {
	text: string;
	fromEnd: number;
	count: number;
}

export function keptStart(entries: SessionEntry[], firstKeptEntryId: string, conversation: AgentMessage[]): KeptStart | undefined {
	const projected = buildSessionProjection(entries).entries;
	const start = projected.findIndex((entry) => entry.sourceEntry.id === firstKeptEntryId);
	if (start === -1) return undefined;
	const sent = conversation.filter((message) => convertToLlm([message]).length > 0);
	let at = -1;
	for (const message of projected.slice(start).flatMap((entry) => entry.messages)) {
		at = sent.findLastIndex((candidate) => sameMessage(candidate, message));
		if (at !== -1) break;
	}
	if (at === -1) return undefined;
	const previews = convertToLlm(sent.slice(at)).map(messagePreview);
	const text = previews[0];
	return text ? { text, fromEnd: previews.filter((preview) => preview === text).length, count: previews.length } : undefined;
}

export function summaryInstruction(kept: KeptStart, customInstructions: string | undefined): string {
	const repeated = kept.fromEnd > 1 ? ` Several kept messages begin with this text: it is number ${kept.fromEnd} of them, counting back from the end.` : "";
	const toolCalls = kept.text.includes("[tool call: ") ? " Tool calls are written as [tool call: name arguments]." : "";
	const focus = customInstructions?.trim() ? `\n\nAdditional focus: ${customInstructions.trim()}` : "";
	return `Stop working on the task and do not call any tools. Write a structured context checkpoint summary of the earlier part of the conversation above. Another LLM will continue the work from your summary, followed by the last ${kept.count} messages of the conversation, which stay in context verbatim.

The kept messages start with the message that begins with the text below.${repeated}${toolCalls}

<kept-start>
${kept.text}
</kept-start>

Summarize only the messages before it, as if the conversation ended right there. Done lists only work finished before it. Whatever happens from that message on, including its tool calls, their results, and later replies, has not happened as far as your summary knows: leave it out, or list it under Next Steps if it was already planned.

If the conversation starts with an earlier summary, fold it into the new one: keep its facts, move finished items to Done, and update Next Steps.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages. Reply with the summary only, and stop it right before the message that begins with the <kept-start> text.${focus}

CRITICAL: Do NOT call any tools. Do NOT emit any tool call or function call at the end of your response — output ONLY the Markdown summary text above and end your message immediately.`;
}

// Pi's chars/4 estimate is scaled by how the provider counted the summary request's messages.
export function piCompactionInput(
	{ messagesToSummarize, turnPrefixMessages, isSplitTurn, previousSummary }: SessionBeforeCompactEvent["preparation"],
	sent: AgentMessage[],
	sentTokens: number,
): number {
	const requestChars = (messages: AgentMessage[]) => serializeConversation(convertToLlm(messages)).length + PI_PROMPT_CHARS;
	const splitTurn = isSplitTurn && turnPrefixMessages.length > 0;
	let chars = splitTurn ? requestChars(turnPrefixMessages) : 0;
	if (!splitTurn || messagesToSummarize.length > 0) chars += requestChars(messagesToSummarize) + (previousSummary?.length ?? 0);
	const estimated = sent.reduce((sum, message) => sum + estimateTokens(message), 0);
	return Math.ceil((chars / 4) * (sentTokens / estimated));
}

// Pi carries file lists forward only from its own compactions, so this merges the previous `details`.
export function checkpointSummary(text: string, fileOps: FileOperations, previousDetails: unknown): { summary: string; readFiles: string[]; modifiedFiles: string[] } {
	const read = new Set(fileOps.read);
	const modified = new Set([...fileOps.written, ...fileOps.edited]);
	if (isPlainObject(previousDetails)) {
		const { readFiles, modifiedFiles } = previousDetails;
		if (Array.isArray(readFiles)) for (const file of readFiles) if (typeof file === "string") read.add(file);
		if (Array.isArray(modifiedFiles)) for (const file of modifiedFiles) if (typeof file === "string") modified.add(file);
	}
	const readFiles = [...read].filter((file) => !modified.has(file)).sort();
	const modifiedFiles = [...modified].sort();
	const sections = [
		text.replace(/<(read-files|modified-files)>[\s\S]*?<\/\1>/g, "").trim(),
		readFiles.length > 0 ? `<read-files>\n${readFiles.join("\n")}\n</read-files>` : "",
		modifiedFiles.length > 0 ? `<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>` : "",
	];
	return { summary: sections.filter(Boolean).join("\n\n"), readFiles, modifiedFiles };
}

function sliceSafeHead(text: string, maxChars: number): string {
	if (maxChars <= 0) return "";
	if (text.length <= maxChars) return text;
	let end = maxChars;
	const code = text.charCodeAt(end - 1);
	if (code >= 0xd800 && code <= 0xdbff) end--;
	return text.slice(0, end);
}

function sliceSafeTail(text: string, maxChars: number): string {
	if (maxChars <= 0) return "";
	if (text.length <= maxChars) return text;
	let start = text.length - maxChars;
	const code = text.charCodeAt(start);
	if (code >= 0xdc00 && code <= 0xdfff) start++;
	return text.slice(start);
}

export function truncateHeadTail(text: string, maxChars: number): string {
	if (text.length <= maxChars) return text;
	if (maxChars <= 0) return "";
	const sampleMarker = `\n\n[... ${text.length} chars truncated ...]\n\n`;
	if (maxChars < sampleMarker.length + 40) return sliceSafeHead(text, maxChars);
	const usable = maxChars - sampleMarker.length;
	const headBudget = Math.ceil(usable * 0.55);
	const tailBudget = usable - headBudget;
	const head = sliceSafeHead(text, headBudget);
	const tail = sliceSafeTail(text, tailBudget);
	const omitted = Math.max(0, text.length - head.length - tail.length);
	return `${head}\n\n[... ${omitted} chars truncated ...]${tail ? `\n\n${tail}` : ""}`;
}

function formatMessageTextWithImages(content: string | Array<{ type: string; text?: string }>): string {
	if (typeof content === "string") return content;
	const text = contentText(content as Parameters<typeof contentText>[0], "\n");
	const imageCount = content.filter((block) => block.type === "image").length;
	if (imageCount === 0) return text;
	const tag = imageCount === 1 ? "[image]" : `[${imageCount} images]`;
	return text ? `${text}\n${tag}` : tag;
}

function formatToolCallArgs(args: Record<string, unknown>, maxArgChars: number): string {
	return Object.entries(args)
		.map(([k, v]) => {
			if (typeof v === "string" && v.length > maxArgChars) {
				return `${k}=${JSON.stringify(truncateHeadTail(v, maxArgChars))}`;
			}
			const serialized = JSON.stringify(v);
			if (serialized !== undefined && serialized.length > maxArgChars) {
				return `${k}=${truncateHeadTail(serialized, maxArgChars)}`;
			}
			return `${k}=${serialized}`;
		})
		.join(", ");
}

function serializeColdParts(messages: AgentMessage[], maxToolResultChars: number, maxToolArgChars: number): { role: string; text: string }[] {
	const llmMessages = convertToLlm(messages);
	const parts: { role: string; text: string }[] = [];
	for (const msg of llmMessages) {
		if (msg.role === "user") {
			const content = formatMessageTextWithImages(msg.content as string | Array<{ type: string; text?: string }>).trim();
			if (content) parts.push({ role: "user", text: `[User]: ${content}` });
		} else if (msg.role === "assistant") {
			const text = contentText(msg.content, "\n").trim();
			const toolCalls: string[] = [];
			for (const block of msg.content) {
				if (block.type === "toolCall") {
					const args = isPlainObject(block.arguments) ? block.arguments : {};
					toolCalls.push(`${block.name}(${formatToolCallArgs(args, maxToolArgChars)})`);
				}
			}
			const blocks = [];
			if (text) blocks.push(`[Assistant]: ${text}`);
			if (toolCalls.length) blocks.push(`[Assistant tool calls]: ${toolCalls.join("; ")}`);
			if (blocks.length) parts.push({ role: "assistant", text: blocks.join("\n\n") });
		} else if (msg.role === "toolResult") {
			const raw = formatMessageTextWithImages(msg.content as string | Array<{ type: string; text?: string }>).trim();
			if (raw) {
				const toolName = "toolName" in msg && typeof msg.toolName === "string" && msg.toolName ? ` (${msg.toolName})` : "";
				const isError = "isError" in msg && msg.isError ? " [ERROR]" : "";
				parts.push({ role: "toolResult", text: `[Tool result${toolName}${isError}]: ${truncateHeadTail(raw, maxToolResultChars)}` });
			}
		}
	}
	return parts;
}

export interface SerializeColdOptions {
	maxToolResultChars?: number;
	maxToolArgChars?: number;
	maxTotalChars?: number;
}

export function serializeColdConversation(messages: AgentMessage[], options: SerializeColdOptions = {}): string {
	const maxToolResultChars = options.maxToolResultChars ?? COLD_TOOL_RESULT_MAX_CHARS;
	const maxToolArgChars = options.maxToolArgChars ?? COLD_TOOL_ARG_MAX_CHARS;
	const maxTotalChars = options.maxTotalChars;

	let parts = serializeColdParts(messages, maxToolResultChars, maxToolArgChars);
	let joined = parts.map((p) => p.text).join("\n\n");
	if (maxTotalChars === undefined || joined.length <= maxTotalChars) return joined;

	if (maxToolResultChars > 2_000 || maxToolArgChars > 1_000) {
		parts = serializeColdParts(messages, Math.min(maxToolResultChars, 2_000), Math.min(maxToolArgChars, 1_000));
		joined = parts.map((p) => p.text).join("\n\n");
		if (joined.length <= maxTotalChars) return joined;
	}

	if (parts.length === 0) return "";
	if (maxTotalChars < 200) return truncateHeadTail(joined, maxTotalChars);

	// Pin the opening task, tool call and observation before selecting the recent tail.
	const head = parts[0].role === "user" ? parts.slice(0, 3).map((p) => p.text) : [];
	const headIndex = head.length;
	const headCap = Math.floor(maxTotalChars * 0.25);
	let headBlock = head.join("\n\n");
	if (headBlock.length > headCap) {
		let remaining = headCap - 2 * (headIndex - 1);
		headBlock = head.map((text, i) => {
			const kept = truncateHeadTail(text, Math.floor(remaining / (headIndex - i)));
			remaining -= kept.length;
			return kept;
		}).join("\n\n");
	}
	const gapReserve = 96;
	let remaining = maxTotalChars - headBlock.length - (headBlock ? gapReserve : 0);

	const keptTail: string[] = [];
	let tailStart = parts.length;
	for (let i = parts.length - 1; i >= headIndex; i--) {
		const item = parts[i].text;
		const sep = keptTail.length > 0 ? 2 : 0;
		if (item.length + sep <= remaining) {
			keptTail.unshift(item);
			remaining -= item.length + sep;
			tailStart = i;
		} else {
			if (keptTail.length === 0 && remaining > 160) {
				keptTail.unshift(truncateHeadTail(item, remaining));
				tailStart = i;
			}
			break;
		}
	}

	const omittedCount = Math.max(0, tailStart - headIndex);
	const segments: string[] = [];
	if (headBlock) segments.push(headBlock);
	if (omittedCount > 0) segments.push(`[... ${omittedCount} earlier conversation item(s) omitted to fit context budget ...]`);
	if (keptTail.length > 0) segments.push(...keptTail);

	const result = segments.join("\n\n");
	return result.length <= maxTotalChars ? result : truncateHeadTail(result, maxTotalChars);
}

export function coldFallbackBudgetChars(contextWindow: number | undefined, maxTokens: number): number {
	const windowTokens = contextWindow && contextWindow > 0 ? contextWindow : DEFAULT_CONTEXT_WINDOW_TOKENS;
	// 0.60 * 2.5 chars/token = 1.5 * contextWindow: fits ~55-65% of contextWindow even for dense JSON/paths.
	const nominal = Math.min(120_000, Math.floor(windowTokens * 1.5));
	const headroomCap = windowTokens > maxTokens ? Math.max(2_000, Math.floor((windowTokens - maxTokens) * 2.0) - 4_000) : nominal;
	return Math.max(2_000, Math.min(nominal, headroomCap));
}

export function coldFallbackPrompt(
	preparation: SessionBeforeCompactEvent["preparation"],
	customInstructions: string | undefined,
	maxPromptChars: number,
): string {
	const previous = preparation.previousSummary?.trim();
	const previousBlock = previous ? truncateHeadTail(previous, Math.max(500, Math.floor(maxPromptChars * 0.25))) : undefined;
	const fileList = [
		...preparation.fileOps.read,
		...preparation.fileOps.written,
		...preparation.fileOps.edited,
	];
	const uniqueFiles = [...new Set(fileList)].sort();
	const filesNote = uniqueFiles.length > 0 ? `\n\n<tracked-files>\n${uniqueFiles.slice(0, 100).join("\n")}\n</tracked-files>` : "";
	const focus = customInstructions?.trim() ? `\n\nAdditional focus: ${customInstructions.trim()}` : "";

	const instructions = `The messages above are the conversation history to summarize. Create a structured context checkpoint summary so another LLM can continue the work seamlessly.${
		previousBlock ? "\n\nAn earlier checkpoint summary is also provided in <previous-summary> tags. Fold all enduring facts from it into the new summary, move finished items to Done, and update Next Steps." : ""
	}

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, coordinates, measurements, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, coordinates, measurements, and error messages. Do NOT write "No prior history." when conversation messages or a previous summary are present above. Do NOT call any tools — output ONLY the structured Markdown summary.${focus}`;

	const wrapperOverhead = 128 + (previousBlock ? previousBlock.length + 40 : 0) + filesNote.length + instructions.length;
	const conversationBudget = Math.max(1_000, maxPromptChars - wrapperOverhead);
	const allMessages = [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages];
	const conversationText = serializeColdConversation(allMessages, {
		maxToolResultChars: COLD_TOOL_RESULT_MAX_CHARS,
		maxToolArgChars: COLD_TOOL_ARG_MAX_CHARS,
		maxTotalChars: conversationBudget,
	});

	const parts = [`<conversation>\n${conversationText || "(no earlier conversation messages)"}\n</conversation>`];
	if (previousBlock) parts.push(`<previous-summary>\n${previousBlock}\n</previous-summary>`);
	if (filesNote) parts.push(filesNote.trim());
	parts.push(instructions);
	return parts.join("\n\n");
}

const STRUCTURED_SUMMARY_REQUIRED_SECTIONS = [
	/^## Goal\b/m,
	/^## (?:Progress|Next Steps|Critical Context)\b/m,
] as const;

const MIN_STRUCTURED_TOOL_USE_SUMMARY_CHARS = 200;

/**
 * When cached compaction runs on chat-completions without `tool_choice: "none"`,
 * models often emit a complete structured summary and append a trailing tool call.
 * Salvage the structured summary directly so we keep the cached prefix and avoid
 * spawning an extra cold-summarization RL chain.
 */
export function extractStructuredSummaryFromToolUse(rawText: string): string | undefined {
	const trimmed = rawText.trim();
	if (!trimmed) return undefined;
	const goalMatch = /^## Goal\b/m.exec(trimmed);
	if (!goalMatch) return undefined;
	const candidate = trimmed.slice(goalMatch.index).split(/\n## Goal\b/, 1)[0]
		.replace(/(?:<\/(?:parameter>|tool_call>|function>|think>)?\s*)+$/, "").trimEnd();
	if (candidate.length < MIN_STRUCTURED_TOOL_USE_SUMMARY_CHARS) return undefined;
	if (!STRUCTURED_SUMMARY_REQUIRED_SECTIONS.every((re) => re.test(candidate))) return undefined;
	return candidate;
}
