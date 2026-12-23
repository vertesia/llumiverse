import {
    type CompletionChunkObject,
    type CompletionResult,
    type CompletionStream,
    type DriverCompletionStream,
    type DriverOptions,
    type ExecutionOptions,
    type ExecutionResponse,
    type ExecutionTokenUsage,
    isCutOffFinishReason,
    LlumiverseError,
    type ToolUse,
} from '@llumiverse/common';
import { stripAudioFromCompletion, stripAudioPayloads } from './conversation-utils.js';
import type { AbstractDriver } from './Driver.js';
import { DEFAULT_DRIVER_REQUEST_TIMEOUT_MS } from './http-agent.js';

type StreamingToolUse = ToolUse<unknown> & { _actual_id?: string };

export class MalformedStreamingToolArgumentsError extends LlumiverseError {
    constructor(
        tool: StreamingToolUse,
        finishReason: string | undefined,
        context: { provider: string; model: string },
        originalError: unknown,
    ) {
        const argumentChars = typeof tool.tool_input === 'string' ? tool.tool_input.length : 0;
        super(
            `[${context.provider}] Received malformed JSON arguments for streamed tool "${tool.tool_name || 'unknown'}" ` +
                `(finish_reason=${finishReason ?? 'unknown'}, argument_chars=${argumentChars})`,
            false,
            { ...context, operation: 'stream' },
            originalError,
            undefined,
            'MalformedStreamingToolArgumentsError',
        );
    }
}

export const DEFAULT_COMPLETION_STREAM_START_TIMEOUT_MS = DEFAULT_DRIVER_REQUEST_TIMEOUT_MS;

class CompletionStreamLease {
    private cancelled = false;
    private expired = false;
    private started = false;
    private readonly timer: ReturnType<typeof setTimeout>;

    constructor(
        private readonly releaseOperation: () => void,
        private readonly startTimeoutMs: number,
        expire: () => Promise<void>,
    ) {
        this.timer = setTimeout(() => {
            this.expired = true;
            void expire().finally(this.releaseOperation);
        }, startTimeoutMs);
        this.timer.unref?.();
    }

    start(): void {
        this.started = true;
        clearTimeout(this.timer);
        if (this.expired) {
            throw new Error(`Completion stream was not consumed within ${this.startTimeoutMs}ms`);
        }
        if (this.cancelled) {
            throw new Error('Completion stream was cancelled before consumption');
        }
    }

    release(): void {
        clearTimeout(this.timer);
        this.releaseOperation();
    }

    cancelPending(): boolean {
        if (this.started) return false;
        this.cancelled = true;
        clearTimeout(this.timer);
        return true;
    }
}

abstract class ManagedCompletionStream<PromptT> implements CompletionStream<PromptT> {
    completion: ExecutionResponse<PromptT> | undefined;
    protected readonly abortSignal: AbortSignal;
    private readonly abortController = new AbortController();
    private activeIterator?: AsyncGenerator<string, void, unknown>;
    private iteratorCreated = false;
    protected constructor() {
        this.abortSignal = this.abortController.signal;
    }

    [Symbol.asyncIterator](): AsyncIterator<string> {
        if (this.iteratorCreated) {
            throw new Error('Completion stream can only be consumed once');
        }
        this.iteratorCreated = true;
        const iterator = this.iterateWithCleanup();
        this.activeIterator = iterator;
        return {
            next: () => iterator.next(),
            return: async () => {
                await this.cancel();
                return { done: true, value: undefined };
            },
            throw: async (error?: unknown) => {
                await this.cancel();
                throw error;
            },
        };
    }

    async cancel(): Promise<void> {
        this.abortController.abort();
        await this.activeIterator?.return?.();
    }

    protected abstract iterate(): AsyncGenerator<string, void, unknown>;

    private async *iterateWithCleanup(): AsyncGenerator<string, void, unknown> {
        try {
            yield* this.iterate();
        } finally {
            this.activeIterator = undefined;
        }
    }
}

class LeasedCompletionStream<PromptT> implements CompletionStream<PromptT> {
    private activeIterator?: AsyncIterator<string>;
    private iteratorCreated = false;
    private readonly lease: CompletionStreamLease;
    private abort?: () => void;
    private cancellation?: Promise<void>;

    constructor(
        private readonly stream: CompletionStream<PromptT>,
        releaseOperation: () => void,
        streamStartTimeoutMs: number,
        private readonly signal?: AbortSignal,
    ) {
        this.lease = new CompletionStreamLease(releaseOperation, streamStartTimeoutMs, async () => {
            try {
                await this.cancel();
            } catch {
                /* stream cleanup best-effort */
            }
        });
        if (this.signal) {
            this.abort = () => {
                void this.cancel().catch(() => {
                    /* signal-driven cleanup best-effort */
                });
            };
            if (this.signal.aborted) this.abort();
            else this.signal.addEventListener('abort', this.abort, { once: true });
        }
    }

    get completion(): ExecutionResponse<PromptT> | undefined {
        return this.stream.completion;
    }

    [Symbol.asyncIterator](): AsyncIterator<string> {
        if (this.iteratorCreated) {
            throw new Error('Completion stream can only be consumed once');
        }
        this.iteratorCreated = true;
        let iterator: AsyncIterator<string>;
        try {
            iterator = this.stream[Symbol.asyncIterator]();
        } catch (error: unknown) {
            void this.cancel().catch(() => {
                /* iterator-creation cleanup best-effort */
            });
            throw error;
        }
        this.activeIterator = iterator;
        let started = false;
        return {
            next: async () => {
                if (!started) {
                    this.lease.start();
                    started = true;
                }
                try {
                    const result = await iterator.next();
                    if (result.done) this.releaseLease();
                    return result;
                } catch (error: unknown) {
                    this.releaseLease();
                    throw error;
                }
            },
            return: async () => {
                await this.cancel();
                return { done: true, value: undefined };
            },
            throw: async (error?: unknown) => {
                await this.cancel();
                throw error;
            },
        };
    }

    cancel(): Promise<void> {
        if (!this.cancellation) {
            this.cancellation = this.cancelInternal();
        }
        return this.cancellation;
    }

    private async cancelInternal(): Promise<void> {
        const pending = this.lease.cancelPending();
        try {
            await this.stream.cancel();
            if (!pending) await this.activeIterator?.return?.();
        } finally {
            this.activeIterator = undefined;
            this.releaseLease();
        }
    }

    private releaseLease(): void {
        this.removeAbortListener();
        this.lease.release();
    }

    private removeAbortListener(): void {
        if (this.abort) this.signal?.removeEventListener('abort', this.abort);
        this.abort = undefined;
    }
}

export function leaseCompletionStream<PromptT>(
    stream: CompletionStream<PromptT>,
    releaseOperation: () => void,
    streamStartTimeoutMs = DEFAULT_COMPLETION_STREAM_START_TIMEOUT_MS,
    signal?: AbortSignal,
): CompletionStream<PromptT> {
    return new LeasedCompletionStream(stream, releaseOperation, streamStartTimeoutMs, signal);
}

export function finalizeStreamingToolUse(
    toolUseArray: StreamingToolUse[] | undefined,
    finishReason: string | undefined,
    context: { provider: string; model: string },
): ToolUse<unknown>[] | undefined {
    if (!toolUseArray) return undefined;
    const cutOff = isCutOffFinishReason(finishReason);
    // Calls stream one after another, so only the last one can have been cut off.
    const lastTool = toolUseArray.at(-1);

    const malformedToolIds = new Set<string>();
    let parseError: unknown;
    for (const tool of toolUseArray) {
        if (tool._actual_id) {
            tool.id = tool._actual_id;
            delete tool._actual_id;
        }
        if (typeof tool.tool_input === 'string') {
            // Claude streams a call with no arguments as a single empty `partial_json`, so the
            // accumulated buffer is empty rather than "{}". That is a complete, valid call, unless
            // the response stopped before the last call's first argument fragment arrived.
            if (tool.tool_input.trim() === '') {
                if (cutOff && tool === lastTool) {
                    malformedToolIds.add(tool.id);
                } else {
                    tool.tool_input = {};
                }
                continue;
            }
            try {
                tool.tool_input = JSON.parse(tool.tool_input);
            } catch (error: unknown) {
                malformedToolIds.add(tool.id);
                parseError ??= error;
            }
        }
        // Some OpenAI-compatible gateways answer a call cut off before its arguments with `{}`. On a cut-off
        // response, an empty last call is treated as cut off, as when its buffer is empty.
        if (cutOff && tool === lastTool && !malformedToolIds.has(tool.id) && isEmptyObject(tool.tool_input)) {
            malformedToolIds.add(tool.id);
        }
    }

    if (malformedToolIds.size === 0) return toolUseArray;

    // The response stopped mid-call. The partial call must not be returned, but other complete calls
    // from the same response remain usable.
    if (cutOff) {
        const completeTools = toolUseArray.filter((tool) => !malformedToolIds.has(tool.id));
        return completeTools.length > 0 ? completeTools : undefined;
    }

    // Without an explicit length stop, malformed arguments indicate model/provider output that
    // must be regenerated with feedback. Never coerce them to {}, because that can execute a tool
    // with invented arguments, and never let Temporal retry the identical opaque activity. The
    // conversation controller owns one bounded corrective turn with this stable error identity.
    const malformedTool = toolUseArray.find((tool) => malformedToolIds.has(tool.id));
    if (!malformedTool) return toolUseArray;
    throw new MalformedStreamingToolArgumentsError(malformedTool, finishReason, context, parseError);
}

/**
 * Merge a single streamed `tool_use` fragment into the accumulator map keyed by tool id.
 *
 * Providers stream a tool call across several chunks. Different fields arrive in
 * different chunks and must be reassembled:
 * - `tool_input` arrives as string pieces (concatenated) or partial objects (merged).
 * - `tool_name` and the provider's real id (`_actual_id`) may only appear in a later chunk.
 * - `thought_signature` (Gemini 2.5+/3.x thinking models) is an opaque base64 byte string
 *   that must be passed back verbatim with the assistant turn on the next request.
 *
 * Before this helper existed, the inline accumulator merged `tool_input`/`tool_name`/`_actual_id`
 * but silently dropped `thought_signature` for any chunk after the first for a given tool id.
 * When a provider delivers the signature in pieces (large high-effort signatures are split
 * across chunks) or only on a later chunk, the accumulated signature was left truncated or
 * absent — producing an invalid base64 byte value that the provider rejects with a
 * "Base64 decoding failed" (TYPE_BYTES) error when the assistant turn is threaded back.
 *
 * The signature is therefore reassembled by concatenating fragments in arrival order, exactly
 * like `tool_input` string pieces. When the whole signature arrives in a single chunk there is
 * only one fragment, so concatenation is a no-op and the value round-trips byte-identically.
 *
 * Exported for unit testing the round-trip in isolation (no network / no full driver).
 */
export function accumulateToolUseChunk(
    accumulatedToolUse: Map<string, StreamingToolUse>,
    tool: StreamingToolUse,
): void {
    const existing = accumulatedToolUse.get(tool.id);
    if (!existing) {
        // New tool call
        accumulatedToolUse.set(tool.id, { ...tool });
        return;
    }
    // Merge tool input (for streaming where arguments come as string pieces)
    if (tool.tool_input !== null && tool.tool_input !== undefined) {
        const existingInput = existing.tool_input;
        const newInput = tool.tool_input;
        if (typeof existingInput === 'string' && typeof newInput === 'string') {
            // Concatenate string arguments
            existing.tool_input = existingInput + newInput;
        } else if (existingInput && typeof existingInput === 'object' && newInput && typeof newInput === 'object') {
            // Merge objects
            existing.tool_input = {
                ...existingInput,
                ...newInput,
            };
        } else if (
            (typeof existingInput === 'string' && isEmptyObject(newInput)) ||
            (typeof newInput === 'string' && newInput.length === 0)
        ) {
            // Some OpenAI-compatible providers emit an empty placeholder between argument
            // string fragments. It carries no information and must not erase prior bytes.
        } else {
            existing.tool_input = tool.tool_input;
        }
    }
    // Update tool name if provided (might come in later chunk)
    if (tool.tool_name) {
        existing.tool_name = tool.tool_name;
    }
    // Reassemble the thought signature: concatenate fragments in arrival order so a
    // signature split across chunks is restored byte-for-byte instead of being truncated.
    if (tool.thought_signature) {
        existing.thought_signature = (existing.thought_signature ?? '') + tool.thought_signature;
    }
    // Update actual ID if provided (OpenAI sends id only in first chunk)
    if (tool._actual_id) {
        existing._actual_id = tool._actual_id;
    }
}

/**
 * The stream ended without an error, but its protocol promises a terminal stop event that never arrived, so the output
 * may be cut short. Warn-only for now: production telemetry from 2026-11-27 to 2026-12-12 shows no successful stream
 * without a finish reason, so this log measures whether gateways or providers ever truncate silently before a
 * retryable error is justified.
 */
function warnMissingFinishSignal(
    driver: Pick<AbstractDriver<DriverOptions, unknown>, 'logger' | 'provider'>,
    model: string,
    details: {
        finish_reason: string | undefined;
        chunks: number;
        result_tokens: number | undefined;
        output_chars: number;
        tool_calls: number;
    },
): void {
    driver.logger.warn(
        { provider: driver.provider, model, ...details },
        `[${driver.provider}] Completion stream ended without a finish signal; the output may be truncated`,
    );
}

function completionOutputChars(results: readonly CompletionResult[]): number {
    let chars = 0;
    for (const result of results) {
        if (result.type === 'text' || result.type === 'thoughts') chars += String(result.value).length;
    }
    return chars;
}

function isEmptyObject(value: unknown): boolean {
    return Boolean(value && typeof value === 'object' && !Array.isArray(value) && Object.keys(value).length === 0);
}

export class DefaultCompletionStream<PromptT = unknown> extends ManagedCompletionStream<PromptT> {
    chunks: number; // Counter for number of chunks instead of storing strings

    constructor(
        protected readonly driver: AbstractDriver<DriverOptions, PromptT>,
        protected readonly prompt: PromptT,
        protected readonly options: ExecutionOptions,
    ) {
        super();
        this.chunks = 0;
    }

    protected async *iterate() {
        // reset state
        this.completion = undefined;
        this.chunks = 0;
        const accumulatedResults: CompletionResult[] = []; // Accumulate CompletionResult[] from chunks
        const accumulatedToolUse: Map<string, StreamingToolUse> = new Map(); // Accumulate tool_use by id

        this.driver.logger.debug(`[${this.driver.provider}] Streaming Execution of ${this.options.model} with prompt`);

        const start = Date.now();
        let finish_reason: string | undefined;
        let serviceTier: string | undefined;
        let promptTokens: number = 0;
        let resultTokens: number | undefined;
        let promptCachedTokens: number | undefined;
        let promptCacheWriteTokens: number | undefined;
        let promptNewTokens: number | undefined;
        let promptCacheWrite1hTokens: number | undefined;
        let promptCacheWrite12hTokens: number | undefined;
        let toolUsage: ExecutionTokenUsage['tool_usage'];
        let providerCostUsd: number | undefined;
        let resultImageTokens: number | undefined;
        /** Merge a chunk's usage, which includes the stream's earlier parts, into the running counts. */
        const mergeUsage = (usage: ExecutionTokenUsage | undefined): void => {
            // Usage that carries only hosted tool usage reports no token counts; do not invent zeros.
            const toolUsageOnly = usage != null && Object.keys(usage).every((key) => key === 'tool_usage');
            if (usage && !toolUsageOnly) {
                //Tokens returned include prior parts of stream,
                //so overwrite rather than accumulate
                //Math.max used as some models report final token count at beginning of stream
                promptTokens = Math.max(promptTokens, usage.prompt ?? 0);
                resultTokens = Math.max(resultTokens ?? 0, usage.result ?? 0);
                if (usage.prompt_cached != null) promptCachedTokens = usage.prompt_cached;
                if (usage.prompt_cache_write != null) promptCacheWriteTokens = usage.prompt_cache_write;
                if (usage.prompt_new != null) promptNewTokens = usage.prompt_new;
                if (usage.prompt_cache_write_1h != null) promptCacheWrite1hTokens = usage.prompt_cache_write_1h;
                if (usage.prompt_cache_write_12h != null) promptCacheWrite12hTokens = usage.prompt_cache_write_12h;
                if (usage.result_image != null) resultImageTokens = usage.result_image;
                // The provider reports the call's cost once, with the final usage.
                if (usage.provider_cost_usd != null) providerCostUsd = usage.provider_cost_usd;
            }
            // Reported whole with the final usage, with or without the model's token counts.
            if (usage?.tool_usage != null) toolUsage = usage.tool_usage;
        };
        // Undefined until the provider reports token data. resultTokens === 0 is valid (e.g. empty output with stop).
        // Hosted tool usage is billed apart from the model's tokens, so it is kept even without token counts.
        const accumulatedUsage = (): ExecutionTokenUsage | undefined =>
            resultTokens === undefined
                ? toolUsage != null
                    ? { tool_usage: toolUsage }
                    : undefined
                : {
                      prompt: promptTokens,
                      result: resultTokens,
                      total: resultTokens + promptTokens,
                      ...(promptCachedTokens != null && { prompt_cached: promptCachedTokens }),
                      ...(promptCacheWriteTokens != null && { prompt_cache_write: promptCacheWriteTokens }),
                      ...(promptNewTokens != null && { prompt_new: promptNewTokens }),
                      ...(promptCacheWrite1hTokens != null && { prompt_cache_write_1h: promptCacheWrite1hTokens }),
                      ...(promptCacheWrite12hTokens != null && { prompt_cache_write_12h: promptCacheWrite12hTokens }),
                      ...(toolUsage != null && { tool_usage: toolUsage }),
                      ...(providerCostUsd != null && { provider_cost_usd: providerCostUsd }),
                      ...(resultImageTokens != null && { result_image: resultImageTokens }),
                  };
        const httpScope = this.driver.createExecutionHttpAgentScope(this.options);
        let sourceIterator: AsyncIterator<CompletionChunkObject> | undefined;
        let stream: DriverCompletionStream | undefined;
        let streamCompleted = false;
        let previousStreamedResultType: CompletionResult['type'] | undefined;

        try {
            stream = await httpScope.run(() =>
                this.driver.requestTextCompletionStream(this.prompt, this.options, this.abortSignal),
            );
            if (this.abortSignal.aborted) {
                return;
            }
            const iterator = stream[Symbol.asyncIterator]();
            sourceIterator = iterator;
            while (true) {
                const next = await httpScope.run(() => iterator.next());
                if (next.done) {
                    streamCompleted = true;
                    break;
                }
                const chunk = next.value;
                if (chunk) {
                    if (typeof chunk === 'string') {
                        this.chunks++;
                        yield chunk;
                    } else {
                        if (chunk.finish_reason) {
                            //Do not replace non-null values with null values
                            finish_reason = chunk.finish_reason; //Used to skip empty finish_reason chunks coming after "stop" or "length"
                        }
                        if (chunk.service_tier) {
                            serviceTier = chunk.service_tier;
                        }
                        mergeUsage(chunk.token_usage);
                        // Accumulate tool_use from chunks
                        // Note: During streaming, tool_input comes as string chunks that need concatenation
                        if (chunk.tool_use && chunk.tool_use.length > 0) {
                            for (const tool of chunk.tool_use) {
                                accumulateToolUseChunk(accumulatedToolUse, tool);
                            }
                        }
                        if (Array.isArray(chunk.result) && chunk.result.length > 0) {
                            // Process each result in the chunk, combining consecutive text/JSON
                            for (const result of chunk.result) {
                                // Check if we can combine with the last accumulated result
                                const lastResult = accumulatedResults[accumulatedResults.length - 1];

                                if (lastResult?.type === result.type) {
                                    switch (result.type) {
                                        case 'text':
                                        case 'thoughts':
                                            lastResult.value = String(lastResult.value) + result.value;
                                            break;
                                        case 'json':
                                            // For JSON, combine the parsed objects directly
                                            try {
                                                const lastParsed = lastResult.value;
                                                const currentParsed = result.value;
                                                if (
                                                    lastParsed !== null &&
                                                    typeof lastParsed === 'object' &&
                                                    currentParsed !== null &&
                                                    typeof currentParsed === 'object'
                                                ) {
                                                    const combined = { ...lastParsed, ...currentParsed };
                                                    lastResult.value = combined;
                                                } else {
                                                    // If not objects, convert to string and concatenate
                                                    const lastStr =
                                                        typeof lastParsed === 'string'
                                                            ? lastParsed
                                                            : JSON.stringify(lastParsed);
                                                    const currentStr =
                                                        typeof currentParsed === 'string'
                                                            ? currentParsed
                                                            : JSON.stringify(currentParsed);
                                                    lastResult.value = lastStr + currentStr;
                                                }
                                            } catch {
                                                // If anything fails, just concatenate string representations
                                                lastResult.value = String(lastResult.value) + String(result.value);
                                            }
                                            break;
                                        case 'image':
                                        case 'audio':
                                        case 'video':
                                            // Media outputs are discrete results and must retain their original boundaries.
                                            accumulatedResults.push(result);
                                            break;
                                    }
                                } else {
                                    // Add as new result
                                    accumulatedResults.push(result);
                                }
                            }

                            // The async iterator is intentionally a flattened live-preview stream. It includes both
                            // thoughts and answer content so long reasoning phases remain visibly active instead of
                            // looking like a network stall. Canonical consumers must use `completion.result`, where
                            // thoughts remain separately typed and are never merged into answer or structured output.
                            const resultText = chunk.result
                                .map((r) => {
                                    const prefix =
                                        previousStreamedResultType === 'thoughts' && r.type !== 'thoughts' ? '\n' : '';
                                    previousStreamedResultType = r.type;
                                    switch (r.type) {
                                        case 'text':
                                            return prefix + r.value;
                                        case 'thoughts':
                                            return r.value;
                                        case 'json':
                                            return JSON.stringify(r.value);
                                        case 'image': {
                                            const truncatedValue =
                                                typeof r.value === 'string'
                                                    ? r.value.slice(0, 10)
                                                    : String(r.value).slice(0, 10);
                                            return `\n[Image: ${truncatedValue}...]\n`;
                                        }
                                        case 'audio':
                                        case 'video':
                                            return `\n[${r.type === 'audio' ? 'Audio' : 'Video'}: ${r.value}]\n`;
                                        default: {
                                            const _exhaustive: never = r;
                                            return String(_exhaustive);
                                        }
                                    }
                                })
                                .join('');

                            if (resultText) {
                                this.chunks++;
                                yield resultText;
                            }
                        }
                    }
                }
            }
        } catch (error: unknown) {
            if (this.abortSignal.aborted) return;
            // Some transports report final usage immediately before a terminal error. Preserve
            // that partial completion so server-side failed-call telemetry records the tokens
            // that were actually billed even though no canonical conversation can be finalized.
            const discarding = outputDiscardingError(error);
            // Its usage, when it carries one, is the final count the stream did not get to report.
            mergeUsage(discarding?.token_usage);
            if (resultTokens !== undefined) {
                this.completion = stripAudioFromCompletion({
                    // An error that marks the output as discarded keeps only the usage.
                    result: discarding ? [] : accumulatedResults,
                    prompt: this.driver.formatDebugPrompt(this.prompt),
                    execution_time: Date.now() - start,
                    token_usage: accumulatedUsage(),
                    service_tier: serviceTier,
                    finish_reason,
                    chunks: this.chunks,
                });
            }
            // Don't wrap if already a LlumiverseError
            if (LlumiverseError.isLlumiverseError(error)) {
                throw error;
            }
            throw this.driver.toLlumiverseError(error, {
                provider: this.driver.provider,
                model: this.options.model,
                operation: 'stream',
            });
        } finally {
            if (!streamCompleted && sourceIterator?.return) {
                const returnIterator = sourceIterator.return.bind(sourceIterator);
                try {
                    await httpScope.run(() => returnIterator());
                } catch {
                    /* stream cleanup best-effort */
                }
            }
            await httpScope.close();
        }

        const tokens = accumulatedUsage();

        // A caller's cancellation can end a provider iterator without an error; that is not a truncation.
        if (!this.abortSignal.aborted && stream?.finishSignalReceived && !stream.finishSignalReceived()) {
            warnMissingFinishSignal(this.driver, this.options.model, {
                finish_reason,
                chunks: this.chunks,
                result_tokens: resultTokens,
                output_chars: completionOutputChars(accumulatedResults),
                tool_calls: accumulatedToolUse.size,
            });
        }

        const toolUseArray = finalizeStreamingToolUse(
            accumulatedToolUse.size > 0 ? Array.from(accumulatedToolUse.values()) : undefined,
            finish_reason,
            { provider: this.driver.provider, model: this.options.model },
        );

        this.completion = stripAudioFromCompletion({
            result: accumulatedResults, // Return the accumulated CompletionResult[] instead of text
            prompt: this.driver.formatDebugPrompt(this.prompt),
            execution_time: Date.now() - start,
            token_usage: tokens,
            service_tier: serviceTier,
            finish_reason: finish_reason,
            chunks: this.chunks,
            tool_use: toolUseArray,
            prompt_cache_diagnostic: stream?.finalizePromptCacheDiagnostic?.(),
        });

        // Build conversation context for multi-turn support
        let conversation: unknown;
        try {
            conversation = stream?.finalizeConversation
                ? await stream.finalizeConversation()
                : this.driver.buildStreamingConversation(this.prompt, accumulatedResults, toolUseArray, this.options);
        } catch (error: unknown) {
            if (LlumiverseError.isLlumiverseError(error)) throw error;
            throw this.driver.toLlumiverseError(error, {
                provider: this.driver.provider,
                model: this.options.model,
                operation: 'stream',
            });
        }
        if (conversation !== undefined) {
            this.completion.conversation = stripAudioPayloads(conversation);
        }

        try {
            if (this.completion) {
                this.driver.validateResult(this.completion, this.options);
            }
        } catch (error: unknown) {
            // Don't wrap if already a LlumiverseError
            if (LlumiverseError.isLlumiverseError(error)) {
                throw error;
            }
            throw this.driver.toLlumiverseError(error, {
                provider: this.driver.provider,
                model: this.options.model,
                operation: 'stream',
            });
        }
    }
}

export class FallbackCompletionStream<PromptT = unknown> extends ManagedCompletionStream<PromptT> {
    constructor(
        protected readonly driver: AbstractDriver<DriverOptions, PromptT>,
        protected readonly prompt: PromptT,
        protected readonly options: ExecutionOptions,
        private readonly execute?: (signal: AbortSignal) => Promise<ExecutionResponse<PromptT>>,
    ) {
        super();
    }

    protected async *iterate() {
        // reset state
        this.completion = undefined;
        this.driver.logger.debug(
            `[${this.driver.provider}] Streaming is not supported, falling back to blocking execution`,
        );
        try {
            const completion = this.execute
                ? await this.execute(this.abortSignal)
                : await this.driver._execute(this.prompt, this.options, this.abortSignal);
            // For fallback streaming, yield the text content but keep the original completion
            let previousResultType: CompletionResult['type'] | undefined;
            const content = completion.result
                .map((r) => {
                    const prefix = previousResultType === 'thoughts' && r.type !== 'thoughts' ? '\n' : '';
                    previousResultType = r.type;
                    switch (r.type) {
                        case 'text':
                            return prefix + r.value;
                        case 'thoughts':
                            return r.value;
                        case 'json':
                            return JSON.stringify(r.value);
                        case 'image': {
                            const truncatedValue =
                                typeof r.value === 'string' ? r.value.slice(0, 10) : String(r.value).slice(0, 10);
                            return `[Image: ${truncatedValue}...]`;
                        }
                        case 'audio':
                        case 'video':
                            return `[${r.type === 'audio' ? 'Audio' : 'Video'}: ${r.value}]`;
                        default: {
                            const _exhaustive: never = r;
                            return String(_exhaustive);
                        }
                    }
                })
                .join('');
            yield content;
            this.completion = stripAudioFromCompletion(completion); // Return the original completion with untouched CompletionResult[]
        } catch (error: unknown) {
            if (this.abortSignal.aborted) return;
            // Don't wrap if already a LlumiverseError
            if (LlumiverseError.isLlumiverseError(error)) {
                throw error;
            }
            throw this.driver.toLlumiverseError(error, {
                provider: this.driver.provider,
                model: this.options.model,
                operation: 'stream',
            });
        }
    }
}

/**
 * An error that says the stream's output must not be used. It can carry the usage of the event it was raised at,
 * merged like a chunk's.
 */
interface OutputDiscardingError {
    discardOutput: true;
    token_usage?: ExecutionTokenUsage;
}

/**
 * The error, or an error it wraps, that says the stream's output must not be used, such as a response the provider
 * reported as failing its schema. The partial completion kept for usage telemetry then carries no result.
 */
function outputDiscardingError(error: unknown): OutputDiscardingError | undefined {
    // The driver may already have wrapped it in a LlumiverseError, which keeps it as its original error.
    for (let current = error, depth = 0; current && typeof current === 'object' && depth < 5; depth++) {
        const candidate = current as { discardOutput?: unknown; originalError?: unknown; cause?: unknown };
        if (candidate.discardOutput === true) return candidate as OutputDiscardingError;
        current = candidate.originalError ?? candidate.cause;
    }
    return undefined;
}
