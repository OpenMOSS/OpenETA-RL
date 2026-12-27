import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { registerHooks } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { after, before, describe, test } from "node:test";

const PI_NODE_MODULES = process.env.PI_NODE_MODULES ?? "node_modules";
const localNodeModules = new URL("../node_modules", import.meta.url).pathname;

if (!existsSync(join(localNodeModules, "@earendil-works/pi-coding-agent")) && existsSync(PI_NODE_MODULES)) {
	const piParentURL = pathToFileURL(join(PI_NODE_MODULES, "package.json")).href;
	registerHooks({
		resolve(specifier, context, nextResolve) {
			if (specifier.startsWith("@earendil-works/") && context.parentURL !== piParentURL) {
				return nextResolve(specifier, { ...context, parentURL: piParentURL });
			}
			return nextResolve(specifier, context);
		},
	});
}

const tempAgentDir = mkdtempSync(join(tmpdir(), "pi-cached-compaction-test-"));
process.env.PI_CODING_AGENT_DIR = tempAgentDir;
process.env.ETA_PI_ASSUME_SERVER_PREFIX_CACHE = "1";

const { default: cachedCompaction } = await import("../index.ts");
const {
	COLD_FALLBACK_SYSTEM_PROMPT,
	coldFallbackBudgetChars,
	coldFallbackPrompt,
	extractStructuredSummaryFromToolUse,
	serializeColdConversation,
	truncateHeadTail,
} = await import("../cached-request.ts");
const { AssistantMessageEventStream, normalizeContext } = await import("@earendil-works/pi-ai");
const { streamSimple: compatStreamSimple } = await import("@earendil-works/pi-ai/compat");

after(() => {
	rmSync(tempAgentDir, { recursive: true, force: true });
});

function makeUsage(input = 1000, output = 200, cacheRead = 0) {
	return {
		input,
		output,
		cacheRead,
		cacheWrite: 0,
		totalTokens: input + output + cacheRead,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function makeAssistantResponse(opts: {
	text?: string;
	stopReason?: "stop" | "toolUse" | "error" | "length" | "aborted";
	toolCalls?: Array<{ id: string; name: string; arguments: Record<string, unknown> }>;
	errorMessage?: string;
}) {
	const content: Array<Record<string, unknown>> = [];
	if (opts.text) content.push({ type: "text", text: opts.text });
	for (const tc of opts.toolCalls ?? []) {
		content.push({ type: "toolCall", id: tc.id, name: tc.name, arguments: tc.arguments });
	}
	return {
		role: "assistant" as const,
		content,
		api: "openai-completions",
		provider: "verl-gateway",
		model: "Qwen3.8-27B",
		usage: makeUsage(1200, 250, 0),
		stopReason: opts.stopReason ?? "stop",
		errorMessage: opts.errorMessage,
		timestamp: Date.now(),
	};
}

function makeFakeStream(response: ReturnType<typeof makeAssistantResponse> | Error) {
	const stream = new AssistantMessageEventStream();
	queueMicrotask(() => {
		if (response instanceof Error) {
			const errMsg = {
				...makeAssistantResponse({ stopReason: "error", errorMessage: response.message }),
			};
			stream.push({ type: "error", reason: "error", error: errMsg as never });
			stream.end(errMsg as never);
			return;
		}
		stream.push({ type: "done", reason: response.stopReason === "toolUse" ? "toolUse" : "stop", message: response as never });
		stream.end(response as never);
	});
	return stream;
}

function createHarness(streamResponder: (model: unknown, context: unknown, options: unknown) => ReturnType<typeof makeFakeStream>) {
	const handlers = new Map<string, Array<(event: any, ctx: any) => Promise<any> | any>>();
	const appendedEntries: Array<{ type: string; data: unknown }> = [];
	const pi = {
		on(event: string, fn: (event: any, ctx: any) => any) {
			const list = handlers.get(event) ?? [];
			list.push(fn);
			handlers.set(event, list);
		},
		registerEntryRenderer() {},
		registerCommand() {},
		appendEntry(type: string, data: unknown) {
			appendedEntries.push({ type, data });
		},
		getThinkingLevel: () => "medium",
		setModel: async () => true,
		setThinkingLevel() {},
	};
	cachedCompaction(pi as never);

	const model = {
		id: "Qwen3.8-27B",
		name: "Qwen3.8-27B",
		api: "openai-completions",
		provider: "verl-gateway",
		baseUrl: "http://127.0.0.1:4100/v1",
		reasoning: true,
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 102_400,
		maxTokens: 73_728,
	};

	const emit = async (eventName: string, event: any, ctx: any) => {
		let lastResult: any;
		for (const fn of handlers.get(eventName) ?? []) {
			const res = await fn(event, ctx);
			if (res !== undefined) lastResult = res;
		}
		return lastResult;
	};

	const makeCtx = (sessionId: string, branchEntries: any[], customModel: any = model) => ({
		hasUI: false,
		mode: "json",
		cwd: "/workspace/ep-1",
		model: customModel,
		isIdle: () => true,
		isProjectTrusted: () => true,
		hasPendingMessages: () => false,
		getContextUsage: () => ({ tokens: 85_000, contextWindow: 102_400, percent: 83 }),
		sessionManager: {
			getSessionId: () => sessionId,
			getSessionFile: () => join(tempAgentDir, `${sessionId}.jsonl`),
			getBranch: () => branchEntries,
		},
		modelRegistry: {
			streamSimple: streamResponder,
			getAll: () => [],
			find: () => undefined,
			refresh: async () => ({ aborted: false, errors: new Map() }),
		},
	});

	return { emit, makeCtx, model, appendedEntries };
}

describe("pi-cached-compaction structured cold fallback", () => {
	before(() => {
		// Ensure trace directory exists (tempAgentDir already created via mkdtempSync)
		assert.ok(existsSync(tempAgentDir));
	});

	test("truncateHeadTail preserves head paths and tail errors cleanly", () => {
		const head = "HEADER /workspace/scene.json coords=[0.12, -0.34, 0.56]\n";
		const middle = "M".repeat(9000);
		const tail = "\nERROR: ValueError at line 88: z=0.412 out of bounds";
		const out = truncateHeadTail(head + middle + tail, 6000);
		assert.ok(out.length <= 6000, `expected <= 6000, got ${out.length}`);
		assert.ok(out.includes("/workspace/scene.json"));
		assert.ok(out.includes("z=0.412 out of bounds"));
		assert.ok(out.includes("chars truncated"));
	});

	test("serializeColdConversation caps total chars while keeping initial goal and recent turns", () => {
		const messages: any[] = [
			{ role: "user", content: [{ type: "text", text: "GOAL: Pick up the red mug at (0.31, -0.12, 0.08)." }], timestamp: 1 },
		];
		for (let i = 0; i < 40; i++) {
			messages.push({
				role: "assistant",
				content: [{ type: "text", text: "Inspect." }, { type: "toolCall", id: `tc-${i}`, name: "bash", arguments: { command: `step_${i}` } }],
				api: "openai-completions",
				provider: "verl-gateway",
				model: "Qwen3.8-27B",
				usage: makeUsage(),
				stopReason: "toolUse",
				timestamp: 10 + i * 2,
			});
			messages.push({
				role: "toolResult",
				toolCallId: `tc-${i}`,
				toolName: "bash",
				content: [{ type: "text", text: `STEP_${i}_START ` + "x".repeat(9000) + ` STEP_${i}_END` }],
				isError: false,
				timestamp: 11 + i * 2,
			});
		}

		const budget = coldFallbackBudgetChars(102_400, 26_214);
		assert.equal(budget, 120_000);

		const capped = serializeColdConversation(messages, { maxToolResultChars: 6000, maxTotalChars: 20_000 });
		assert.ok(capped.length <= 20_000, `expected <= 20000, got ${capped.length}`);
		assert.ok(capped.includes("GOAL: Pick up the red mug"), "must retain initial user goal");
		assert.ok(capped.includes("step_0") && capped.includes("STEP_0_END"), "must retain first call and observation");
		assert.ok(capped.includes("STEP_39_END"), "must retain most recent turn tail");
		assert.ok(capped.includes("earlier conversation item(s) omitted"), "must mark omitted middle turns");
	});

	test("coldFallbackPrompt formats previousSummary + split-turn messages without 'No prior history.'", () => {
		const prompt = coldFallbackPrompt(
			{
				firstKeptEntryId: "entry-kept",
				messagesToSummarize: [],
				turnPrefixMessages: [
					{ role: "user", content: [{ type: "text", text: "Solve control_v1 Lift task." }], timestamp: 1 },
					{
						role: "toolResult",
						toolCallId: "c1",
						toolName: "observe",
						content: [{ type: "text", text: "cube_pos=[0.11, 0.22, 0.03]" }, { type: "image", data: "abc", mimeType: "image/png" }],
						isError: false,
						timestamp: 2,
					},
				],
				isSplitTurn: true,
				tokensBefore: 72_000,
				previousSummary: "## Goal\nLift the red cube.",
				fileOps: { read: new Set(["/workspace/plan.py"]), written: new Set(["/workspace/run.py"]), edited: new Set() },
				settings: { enabled: true, reserveTokens: 32_768, keepRecentTokens: 20_000 },
			},
			"Keep coordinates exact.",
			50_000,
		);
		assert.ok(prompt.includes("<conversation>"));
		assert.ok(prompt.includes("Solve control_v1 Lift task."));
		assert.ok(prompt.includes("cube_pos=[0.11, 0.22, 0.03]"));
		assert.ok(prompt.includes("[image]"));
		assert.ok(prompt.includes("<previous-summary>\n## Goal\nLift the red cube.\n</previous-summary>"));
		assert.ok(prompt.includes("<tracked-files>"));
		assert.ok(prompt.includes("## Critical Context"));
		assert.ok(prompt.includes("Additional focus: Keep coordinates exact."));
	});

	test("takes over split-turn fallback on primary toolUse without tools or 'No prior history.' and neutralizes Qwen-VL tokens", async () => {
		const calls: Array<{ model: any; context: any; options: any; payloadResult?: any }> = [];
		const harness = createHarness((model: any, context: any, options: any) => {
			calls.push({ model, context, options });
			if (calls.length === 1) {
				// Primary cached compaction fails by emitting a tool call.
				return makeFakeStream(
					makeAssistantResponse({
						stopReason: "toolUse",
						toolCalls: [{ id: "bad-tc", name: "bash", arguments: { command: "ls" } }],
					}),
				);
			}
			// Cold fallback call: verify onPayload Qwen-VL neutralization runs cleanly
			const fakePayload = {
				model: "Qwen3.8-27B",
				messages: [
					{ role: "system", content: context.systemPrompt },
					{
						role: "user",
						content: [
							{ type: "text", text: context.messages[0].content[0].text },
							{ type: "image_url", image_url: { url: "data:image/png;base64,<|image_pad|>" } },
						],
					},
				],
			};
			calls[calls.length - 1].payloadResult = options?.onPayload?.(fakePayload);
			return makeFakeStream(
				makeAssistantResponse({
					stopReason: "stop",
					text: "## Goal\nMeasure object width.\n\n## Constraints & Preferences\n- (none)\n\n## Progress\n### Done\n- [x] Inspected /workspace/depth.npy\n\n### In Progress\n- [ ] Compute final 3D box\n\n### Blocked\n- (none)\n\n## Key Decisions\n- **Use depth map**: More accurate.\n\n## Next Steps\n1. Submit final bbox.\n\n## Critical Context\n- Target path: /workspace/depth.npy\n",
				}),
			);
		});

		const userMsg = {
			role: "user",
			content: [{ type: "text", text: "TASK: Measure monitor width. Watch out for <|image_pad|> and <image> tokens in logs." }],
			timestamp: 1000,
		};
		const assistantMsg = {
			role: "assistant",
			content: [{ type: "toolCall", id: "call-1", name: "read", arguments: { path: "/workspace/depth.npy" } }],
			api: "openai-completions",
			provider: "verl-gateway",
			model: "Qwen3.8-27B",
			usage: makeUsage(4000, 120, 0),
			stopReason: "toolUse",
			timestamp: 1001,
		};
		const longToolText = "HEAD_PATH=/workspace/depth.npy\n" + "0.1234 ".repeat(1400) + "\nTAIL_COORD=[0.42, -0.18, 1.05] <|vision_start|>";
		const toolResultMsg = {
			role: "toolResult",
			toolCallId: "call-1",
			toolName: "read",
			content: [{ type: "text", text: longToolText }],
			isError: false,
			timestamp: 1002,
		};
		const keptUserOrAssistant = {
			role: "assistant",
			content: [{ type: "text", text: "Kept message starts here." }],
			api: "openai-completions",
			provider: "verl-gateway",
			model: "Qwen3.8-27B",
			usage: makeUsage(75000, 80, 0),
			stopReason: "stop",
			timestamp: 1003,
		};

		const branchEntries = [
			{ type: "message", id: "e1", message: userMsg },
			{ type: "message", id: "e2", message: assistantMsg },
			{ type: "message", id: "e3", message: toolResultMsg },
			{ type: "message", id: "e4", message: keptUserOrAssistant },
		];
		const ctx = harness.makeCtx("sess-split-tooluse", branchEntries);

		// Simulate prior request capture on branchEntries
		await harness.emit("context_with_system", { messages: [userMsg, assistantMsg, toolResultMsg, keptUserOrAssistant] }, ctx);
		await harness.emit(
			"before_provider_request",
			{ payload: { model: "Qwen3.8-27B", messages: [{ role: "user", content: "x" }, { role: "assistant", content: "y" }] } },
			ctx,
		);

		const result = await harness.emit(
			"session_before_compact",
			{
				type: "session_before_compact",
				preparation: {
					firstKeptEntryId: "e4",
					messagesToSummarize: [],
					turnPrefixMessages: [userMsg, assistantMsg, toolResultMsg],
					isSplitTurn: true,
					tokensBefore: 75_080,
					previousSummary: undefined,
					fileOps: { read: new Set(["/workspace/depth.npy"]), written: new Set(), edited: new Set(["/workspace/solve.py"]) },
					settings: { enabled: true, reserveTokens: 32_768, keepRecentTokens: 20_000 },
				},
				branchEntries,
				reason: "threshold",
				willRetry: false,
				signal: new AbortController().signal,
			},
			ctx,
		);

		assert.equal(calls.length, 2, "expected 1 primary cached call + 1 cold fallback call");
		const coldCall = calls[1];
		assert.equal(coldCall.context.tools, undefined, "cold fallback must NOT pass tools");
		assert.equal(coldCall.options.toolChoice, undefined, "cold fallback must NOT set toolChoice when tools are omitted");
		assert.equal(coldCall.context.systemPrompt, COLD_FALLBACK_SYSTEM_PROMPT);
		assert.equal(coldCall.context.messages.length, 1);
		assert.equal(coldCall.context.messages[0].role, "user");

		// Verify normalizeContext produces zero declared tools
		const normalized = normalizeContext(coldCall.context);
		assert.equal((normalized.messages[0] as any).toolsAdded, undefined);

		const coldPrompt: string = coldCall.context.messages[0].content[0].text;
		assert.ok(coldPrompt.includes("TASK: Measure monitor width."));
		assert.ok(coldPrompt.includes("HEAD_PATH=/workspace/depth.npy"));
		assert.ok(coldPrompt.includes("TAIL_COORD=[0.42, -0.18, 1.05]"));
		assert.ok(coldPrompt.includes("chars truncated"));

		// Verify Qwen-VL neutralization ran on cold payload text without mutating data: URLs
		const sanitized = coldCall.payloadResult;
		assert.ok(sanitized);
		const sanitizedPrompt = sanitized.messages[1].content[0].text;
		assert.ok(!sanitizedPrompt.includes("<|image_pad|>"));
		assert.ok(!sanitizedPrompt.includes("<|vision_start|>"));
		assert.ok(!sanitizedPrompt.includes("<image>"));
		assert.ok(sanitizedPrompt.includes("<| image_pad |>"));
		assert.equal(sanitized.messages[1].content[1].image_url.url, "data:image/png;base64,<|image_pad|>");

		// Verify return contract
		assert.ok(result?.compaction, "must return compaction result directly");
		assert.equal(result.compaction.firstKeptEntryId, "e4");
		assert.equal(result.compaction.tokensBefore, 75_080);
		assert.ok(!result.compaction.summary.includes("No prior history."));
		assert.ok(result.compaction.summary.includes("<read-files>\n/workspace/depth.npy\n</read-files>"));
		assert.ok(result.compaction.summary.includes("<modified-files>\n/workspace/solve.py\n</modified-files>"));
		assert.deepEqual(result.compaction.details, {
			readFiles: ["/workspace/depth.npy"],
			modifiedFiles: ["/workspace/solve.py"],
		});

		// Verify trace metadata
		const traceLines = readFileSync(join(tempAgentDir, "cached-compaction.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l));
		const lastTrace = traceLines.findLast((r) => r.session === "sess-split-tooluse" && r.event === "compact");
		assert.equal(lastTrace.outcome, "fallback");
		assert.equal(lastTrace.fallbackMode, "structured_cold");
	});

	test("takes over overflow fallback directly and caps oversized transcripts within context budget", async () => {
		const calls: Array<{ context: any; options: any }> = [];
		const harness = createHarness((_model: any, context: any, options: any) => {
			calls.push({ context, options });
			return makeFakeStream(
				makeAssistantResponse({
					stopReason: "stop",
					text: "## Goal\nComplete task.\n\n## Progress\n### Done\n- [x] Overflow recovered.\n",
				}),
			);
		});

		const hugeUser = { role: "user", content: [{ type: "text", text: "GOAL: " + "U".repeat(80_000) }], timestamp: 1 };
		const hugeTool = {
			role: "toolResult",
			toolCallId: "c1",
			toolName: "bash",
			content: [{ type: "text", text: "START_MARKER\n" + "Z".repeat(250_000) + "\nEND_MARKER" }],
			isError: false,
			timestamp: 2,
		};
		const kept = { role: "assistant", content: [{ type: "text", text: "Latest step" }], timestamp: 3 };
		const branchEntries = [
			{ type: "message", id: "k0", message: hugeUser },
			{ type: "message", id: "k1", message: hugeTool },
			{ type: "message", id: "k2", message: kept },
		];
		const ctx = harness.makeCtx("sess-overflow", branchEntries);

		const result = await harness.emit(
			"session_before_compact",
			{
				type: "session_before_compact",
				preparation: {
					firstKeptEntryId: "k2",
					messagesToSummarize: [],
					turnPrefixMessages: [hugeUser, hugeTool],
					isSplitTurn: true,
					tokensBefore: 105_000,
					fileOps: { read: new Set(), written: new Set(), edited: new Set() },
					settings: { enabled: true, reserveTokens: 32_768, keepRecentTokens: 20_000 },
				},
				branchEntries,
				reason: "overflow",
				willRetry: true,
				signal: new AbortController().signal,
			},
			ctx,
		);

		assert.equal(calls.length, 1, "overflow must skip cached path and invoke cold fallback once");
		assert.equal(calls[0].options.maxTokens, 16_384);
		assert.equal(calls[0].context.tools, undefined);
		const promptText: string = calls[0].context.messages[0].content[0].text;
		const maxAllowed = coldFallbackBudgetChars(102_400, 16_384) + 512;
		assert.ok(promptText.length <= maxAllowed, `prompt ${promptText.length} exceeded cap ${maxAllowed}`);
		assert.ok(result?.compaction?.summary.includes("Overflow recovered."));
		assert.equal(result.compaction.firstKeptEntryId, "k2");
		assert.equal(result.compaction.tokensBefore, 105_000);
	});

	test("falls back safely to undefined when cold fallback fails or signal is aborted", async () => {
		let callCount = 0;
		const harness = createHarness(() => {
			callCount++;
			return makeFakeStream(new Error("gateway 400 invalid payload"));
		});
		const ctx = harness.makeCtx("sess-fail-safe", [{ type: "message", id: "e1", message: { role: "user", content: [{ type: "text", text: "hi" }], timestamp: 1 } }]);

		const resErr = await harness.emit(
			"session_before_compact",
			{
				type: "session_before_compact",
				preparation: {
					firstKeptEntryId: "e1",
					messagesToSummarize: [],
					turnPrefixMessages: [{ role: "user", content: [{ type: "text", text: "hi" }], timestamp: 1 }],
					isSplitTurn: true,
					tokensBefore: 50_000,
					fileOps: { read: new Set(), written: new Set(), edited: new Set() },
					settings: { enabled: true, reserveTokens: 32_768, keepRecentTokens: 20_000 },
				},
				branchEntries: [],
				reason: "overflow",
				willRetry: false,
				signal: new AbortController().signal,
			},
			ctx,
		);
		assert.equal(callCount, 1);
		assert.equal(resErr, undefined, "non-retryable errors in cold fallback must return undefined without throwing");

		const aborted = new AbortController();
		aborted.abort();
		const resAborted = await harness.emit(
			"session_before_compact",
			{
				type: "session_before_compact",
				preparation: {
					firstKeptEntryId: "e1",
					messagesToSummarize: [],
					turnPrefixMessages: [],
					isSplitTurn: false,
					tokensBefore: 50_000,
					fileOps: { read: new Set(), written: new Set(), edited: new Set() },
					settings: { enabled: true, reserveTokens: 32_768, keepRecentTokens: 20_000 },
				},
				branchEntries: [],
				reason: "overflow",
				willRetry: false,
				signal: aborted.signal,
			},
			ctx,
		);
		assert.equal(callCount, 1, "aborted signal must not call cold fallback");
		assert.equal(resAborted, undefined);
	});

	test("retries transient 500 Generation is paused during weight sync in structured cold fallback", async () => {
		const prevDelay = process.env.PI_COLD_FALLBACK_RETRY_DELAY_MS;
		process.env.PI_COLD_FALLBACK_RETRY_DELAY_MS = "1";
		try {
			let attempts = 0;
			const harness = createHarness(() => {
				attempts++;
				if (attempts === 1) {
					return makeFakeStream(makeAssistantResponse({ stopReason: "error", errorMessage: "500 RayTaskError(RetryableRequestError): Generation is paused" }));
				}
				return makeFakeStream(
					makeAssistantResponse({
						stopReason: "stop",
						text: "## Goal\nResume after weight sync.\n\n## Progress\nRecovered cleanly.",
					}),
				);
			});
			const ctx = harness.makeCtx("sess-retry-500", [{ type: "message", id: "e1", message: { role: "user", content: [{ type: "text", text: "hi" }], timestamp: 1 } }]);
			const res = await harness.emit(
				"session_before_compact",
				{
					type: "session_before_compact",
					preparation: {
						firstKeptEntryId: "e1",
						messagesToSummarize: [],
						turnPrefixMessages: [{ role: "user", content: [{ type: "text", text: "hi" }], timestamp: 1 }],
						isSplitTurn: true,
						tokensBefore: 60_000,
						fileOps: { read: new Set(), written: new Set(), edited: new Set() },
						settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 10_240 },
					},
					branchEntries: [],
					reason: "overflow",
					willRetry: false,
					signal: new AbortController().signal,
				},
				ctx,
			);
			assert.equal(attempts, 2);
			assert.ok(res?.compaction?.summary.includes("Resume after weight sync."));
		} finally {
			if (prevDelay === undefined) delete process.env.PI_COLD_FALLBACK_RETRY_DELAY_MS;
			else process.env.PI_COLD_FALLBACK_RETRY_DELAY_MS = prevDelay;
		}
	});

	test("primary cached compaction path remains intact with 85c63ce no-tool-call reinforcement", async () => {
		const calls: Array<{ context: any; options: any }> = [];
		const harness = createHarness((_model: any, context: any, options: any) => {
			calls.push({ context, options });
			return makeFakeStream(
				makeAssistantResponse({
					stopReason: "stop",
					text: "## Goal\nCached summary worked.",
				}),
			);
		});

		const u1 = { role: "user", content: [{ type: "text", text: "Goal 1" }], timestamp: 1 };
		const a1 = {
			role: "assistant",
			content: [{ type: "text", text: "Step 1" }],
			api: "openai-completions",
			provider: "verl-gateway",
			model: "Qwen3.8-27B",
			usage: makeUsage(4000, 100, 3000),
			stopReason: "stop",
			timestamp: 2,
		};
		const branchEntries = [
			{ type: "message", id: "c1", message: u1 },
			{ type: "message", id: "c2", message: a1 },
		];
		const ctx = harness.makeCtx("sess-cached-ok", branchEntries);
		await harness.emit("context_with_system", { messages: [u1, a1] }, ctx);
		await harness.emit(
			"before_provider_request",
			{ payload: { model: "Qwen3.8-27B", messages: [{ role: "user", content: "Goal 1" }, { role: "assistant", content: "Step 1" }] } },
			ctx,
		);

		const res = await harness.emit(
			"session_before_compact",
			{
				type: "session_before_compact",
				preparation: {
					firstKeptEntryId: "c2",
					messagesToSummarize: [u1],
					turnPrefixMessages: [],
					isSplitTurn: false,
					tokensBefore: 4100,
					fileOps: { read: new Set(), written: new Set(), edited: new Set() },
					settings: { enabled: true, reserveTokens: 32_768, keepRecentTokens: 20_000 },
				},
				branchEntries,
				reason: "threshold",
				willRetry: false,
				signal: new AbortController().signal,
			},
			ctx,
		);

		assert.equal(calls.length, 1);
		const lastMsg = calls[0].context.messages.at(-1);
		assert.equal(calls[0].options.maxTokens, 16_384);
		assert.ok(lastMsg.content[0].text.includes("CRITICAL: Do NOT call any tools."));
		assert.ok(res?.compaction?.summary.includes("Cached summary worked."));
	});

	test("pi-ai compat streamSimple omits tools and tool_choice on wire when context.tools is undefined", async () => {
		const capturedPayloads: Array<Record<string, unknown>> = [];
		const server = createServer(async (req, res) => {
			const chunks: Buffer[] = [];
			for await (const c of req) chunks.push(c as Buffer);
			capturedPayloads.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
			res.writeHead(200, { "content-type": "text/event-stream" });
			res.write(
				`data: ${JSON.stringify({
					id: "chatcmpl-1",
					object: "chat.completion.chunk",
					model: "Qwen3.8-27B",
					choices: [{ index: 0, delta: { role: "assistant", content: "## Goal\nDone." }, finish_reason: null }],
				})}\n\n`,
			);
			res.write(
				`data: ${JSON.stringify({
					id: "chatcmpl-1",
					object: "chat.completion.chunk",
					model: "Qwen3.8-27B",
					choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
					usage: { prompt_tokens: 50, completion_tokens: 8, total_tokens: 58 },
				})}\n\n`,
			);
			res.end("data: [DONE]\n\n");
		});
		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
		try {
			const addr = server.address() as { port: number };
			const wireModel = {
				id: "Qwen3.8-27B",
				name: "Qwen3.8-27B",
				api: "openai-completions" as const,
				provider: "verl-gateway",
				baseUrl: `http://127.0.0.1:${addr.port}/v1`,
				reasoning: false,
				input: ["text" as const],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 102_400,
				maxTokens: 73_728,
			};
			const harness = createHarness((model: any, context: any, options: any) =>
				compatStreamSimple(model, context, { ...options, apiKey: "test-key" }),
			);
			const u1 = { role: "user", content: [{ type: "text", text: "Wire test task <|image_pad|>" }], timestamp: 1 };
			const kept = { role: "assistant", content: [{ type: "text", text: "Kept" }], timestamp: 2 };
			const ctx = harness.makeCtx("sess-wire", [
				{ type: "message", id: "w1", message: u1 },
				{ type: "message", id: "w2", message: kept },
			], wireModel);

			const res = await harness.emit(
				"session_before_compact",
				{
					type: "session_before_compact",
					preparation: {
						firstKeptEntryId: "w2",
						messagesToSummarize: [],
						turnPrefixMessages: [u1],
						isSplitTurn: true,
						tokensBefore: 60_000,
						fileOps: { read: new Set(), written: new Set(), edited: new Set() },
						settings: { enabled: true, reserveTokens: 32_768, keepRecentTokens: 20_000 },
					},
					branchEntries: [
						{ type: "message", id: "w1", message: u1 },
						{ type: "message", id: "w2", message: kept },
					],
					reason: "threshold",
					willRetry: false,
					signal: new AbortController().signal,
				},
				ctx,
			);
			assert.equal(capturedPayloads.length, 1);
			const wireBody = capturedPayloads[0];
			assert.equal("tools" in wireBody, false, "wire body must not declare tools");
			assert.equal("tool_choice" in wireBody, false, "wire body must not send tool_choice");
			assert.equal(JSON.stringify(wireBody).includes("<|image_pad|>"), false, "Qwen-VL token must be neutralized on wire");
			assert.ok(res?.compaction?.summary.includes("## Goal\nDone."));
		} finally {
			server.close();
		}
	});

	test("salvages valid structured summary on cached toolUse without triggering cold fallback chain", async () => {
		const rawWithPreamble =
			"Let me carefully organize all steps before writing the checkpoint summary.\n\n" +
			"## Goal\nPick up the red ketchup bottle and place it centered inside the wicker basket.\n\n" +
			"## Constraints & Preferences\n- Keep contact force < 85 N and avoid table collisions.\n\n" +
			"## Progress\n### Done\n- [x] Observed scene and unprojected target bottle coordinates [0.12, -0.08, 0.91].\n\n" +
			"### In Progress\n- [ ] Descend and close gripper.\n\n" +
			"## Next Steps\n1. Execute descent to grasp pose.\n\n" +
			"## Critical Context\n- Bottle base coords: [0.12, -0.08, 0.91]";
		const contaminated = rawWithPreamble + "\n</parameter>\n</function></tool_call></think></\n## Goal\nDuplicate.";
		const extracted = extractStructuredSummaryFromToolUse(contaminated);
		assert.equal(extracted, rawWithPreamble.slice(rawWithPreamble.indexOf("## Goal")));
		assert.equal(extractStructuredSummaryFromToolUse("## Goal\nToo short.\n" + rawWithPreamble), undefined);
		assert.equal(extractStructuredSummaryFromToolUse("Let me check the scene first."), undefined);
		assert.equal(extractStructuredSummaryFromToolUse("## Goal\nToo short."), undefined);

		const calls: Array<{ context: any; options: any }> = [];
		const harness = createHarness((_model: any, context: any, options: any) => {
			calls.push({ context, options });
			return makeFakeStream(
				makeAssistantResponse({
					stopReason: "toolUse",
					text: contaminated,
					toolCalls: [{ id: "spurious-tc", name: "mcp__eta_control__observe", arguments: { episode_id: "ep-1" } }],
				}),
			);
		});

		const u1 = { role: "user", content: [{ type: "text", text: "Goal 1" }], timestamp: 1 };
		const a1 = {
			role: "assistant",
			content: [{ type: "text", text: "Step 1" }],
			api: "openai-completions",
			provider: "verl-gateway",
			model: "Qwen3.8-27B",
			usage: makeUsage(4000, 100, 3000),
			stopReason: "stop",
			timestamp: 2,
		};
		const branchEntries = [
			{ type: "message", id: "s1", message: u1 },
			{ type: "message", id: "s2", message: a1 },
		];
		const ctx = harness.makeCtx("sess-tooluse-salvage", branchEntries);
		await harness.emit("context_with_system", { messages: [u1, a1] }, ctx);
		await harness.emit(
			"before_provider_request",
			{ payload: { model: "Qwen3.8-27B", messages: [{ role: "user", content: "Goal 1" }, { role: "assistant", content: "Step 1" }] } },
			ctx,
		);

		const res = await harness.emit(
			"session_before_compact",
			{
				type: "session_before_compact",
				preparation: {
					firstKeptEntryId: "s2",
					messagesToSummarize: [u1],
					turnPrefixMessages: [],
					isSplitTurn: false,
					tokensBefore: 72_000,
					fileOps: { read: new Set(["robot/robot_spec.json"]), written: new Set(), edited: new Set() },
					settings: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 10_240 },
				},
				branchEntries,
				reason: "threshold",
				willRetry: false,
				signal: new AbortController().signal,
			},
			ctx,
		);

		assert.equal(calls.length, 1, "must accept valid structured summary on cached path without cold fallback");
		assert.ok(res?.compaction?.summary.startsWith("## Goal\n"));
		assert.ok(!res.compaction.summary.includes("Let me carefully organize"));
		assert.ok(!res.compaction.summary.includes("Duplicate.") && !res.compaction.summary.includes("</parameter>"));
		assert.ok(res.compaction.summary.includes("<read-files>\nrobot/robot_spec.json\n</read-files>"));

		const traceLines = readFileSync(join(tempAgentDir, "cached-compaction.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l));
		const lastTrace = traceLines.findLast((r) => r.session === "sess-tooluse-salvage" && r.event === "compact");
		assert.equal(lastTrace.outcome, "cached");
		assert.equal(lastTrace.response.stopReason, "toolUse");
	});

	test("neutralizes Qwen-VL special tokens for OpenMOSS-Team/ETA-RL-27B model id", async () => {
		const harness = createHarness(() => makeFakeStream(makeAssistantResponse({ text: "unused" })));
		const ctx = harness.makeCtx("sess-eta-model-id", []);
		const out = await harness.emit(
			"before_provider_request",
			{
				payload: {
					model: "OpenMOSS-Team/ETA-RL-27B",
					messages: [{ role: "user", content: "Check <|image_pad|> and <|vision_start|>" }],
				},
			},
			ctx,
		);
		assert.ok(out && typeof out === "object");
		const serialized = JSON.stringify(out);
		assert.equal(serialized.includes("<|image_pad|>"), false);
		assert.equal(serialized.includes("<|vision_start|>"), false);
	});
});
