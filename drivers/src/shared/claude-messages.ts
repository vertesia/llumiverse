/**
 * Shared utilities for Anthropic SDK-based drivers.
 *
 * Used by the native Anthropic driver, Vertex AI Claude, Foundry, and Bedrock Mantle
 * Claude pathways. All use the same Anthropic Messages API surface; only the
 * client and authentication wiring differ.
 */

import { AnthropicError, APIError } from '@anthropic-ai/sdk/error';
import type {
    AnthropicBeta,
    BetaCompactionConfig,
    BetaContextManagementConfig,
    BetaMessage,
    BetaMessageThreadParam,
    BetaRawMessageDeltaEvent,
} from '@anthropic-ai/sdk/resources/beta.js';
import type {
    ContentBlock,
    ContentBlockParam,
    DocumentBlockParam,
    ImageBlockParam,
    Message,
    MessageParam,
    TextBlockParam,
    ToolResultBlockParam,
} from '@anthropic-ai/sdk/resources/index.js';
import type { MessageStreamParams } from '@anthropic-ai/sdk/resources/index.mjs';
import type { MessageCreateParamsBase, RawMessageStreamEvent, Tool } from '@anthropic-ai/sdk/resources/messages.js';
import type { ErrorResponse, ErrorType, InvalidRequestErrorObject } from '@anthropic-ai/sdk/resources/shared.js';
import {
    AGENT_PROMPT_CACHE_KEY_PREFIX,
    getClaudeMaxTokensLimit,
    isTextAttachmentMimeType,
    JSON_SCHEMA_INSTRUCTION_PREFIX,
    normalizeAttachmentMimeType,
    TOOL_AWARE_JSON_SCHEMA_INSTRUCTION_PREFIX,
} from '@llumiverse/common';
import {
    type Completion,
    type CompletionChunkObject,
    type CompletionResult,
    type DriverCompletionStream,
    type ExecutionOptions,
    type ExecutionTokenUsage,
    getClaudeFastModeStatus,
    getConversationMeta,
    incrementConversationTurn,
    isClaudeVersionGTE,
    type JSONObject,
    keepsClaudePriorTurnThinking,
    LlumiverseError,
    type LlumiverseErrorContext,
    type Logger,
    PromptRole,
    type PromptSegment,
    readStreamAsBase64,
    readStreamAsString,
    type StatelessExecutionOptions,
    stripBase64ImagesFromConversation,
    stripHeartbeatsFromConversation,
    supportsClaudeForcedToolChoice,
    type ToolUse,
    truncateLargeTextInConversation,
} from '@llumiverse/core';
import { asyncMap } from '@llumiverse/core/async';
import {
    CLAUDE_COMPACTION_BETA,
    CLAUDE_ON_DEMAND_COMPACTION_BETA,
    ClaudeCompactionDeltas,
    claudeCompactionContextManagement,
    claudeCompactionResults,
    claudeCompactionUsage,
    claudeOnDemandCompaction,
    isClaudeCompactionBlock,
    trimClaudeConversationToCompaction,
} from './claude-compaction.js';
import {
    CLAUDE_CUT_OFF_STOP_REASONS,
    claudeFinishReason,
    logClaudeRefusal,
    logClaudeTruncation,
} from './claude-stop-reason.js';
import {
    CLAUDE_NATIVE_RESULT_SCHEMA_PROVIDERS,
    endsWithClaudePrefill,
    usesClaudeNativeResultSchema,
} from './claude-structured-output.js';
import { type ClaudeThinkingInput, logClaudeInputTransformations, resolveClaudeThinking } from './claude-thinking.js';
import { type ClaudeThreadAttempt, ClaudeThreadRequest, usesClaudeThreads } from './claude-threads.js';
import {
    applyClaudeToolChanges,
    type ClaudeConversationMeta,
    canUseClaudeInlineTools,
    claudeContinueTurn,
    claudeToolChangeName,
    clearClaudeToolState,
    containsClaudeToolChanges,
    getClaudeToolState,
    INLINE_TOOLS_BETA,
    isClaudeToolChangeBlock,
    isClaudeToolDefinitionBlock,
    MID_CONVERSATION_TOOL_CHANGES_BETA,
    needsClaudeInlineToolsBeta,
    referenceInlineToolChanges,
    renderClaudeTools,
    stripClaudeToolChanges,
    tracksClaudeToolChanges,
    usesClaudeInlineTools,
} from './claude-tool-changes.js';
import { truncateBinaryForDebug } from './debug-prompt.js';
import { logModelOptionException } from './model-option-exceptions.js';
import { createToolChoiceConfigurationError } from './tool-choice-error.js';
import { splitToolResultFiles, withAttachmentNotes } from './tool-result-attachments.js';

// ============================================================================
// Types
// ============================================================================

// Conversation text-trim policy (applied only when the caller requests text
// trimming via stripTextMaxTokens). Keep the last N messages fully intact (the
// active working set) and cap large text in older messages at the token ceiling
// below — so long agent conversations don't balloon context.
const KEEP_RECENT_MESSAGES = 12;
const OLD_MESSAGE_TEXT_MAX_TOKENS = 2000;
const CLAUDE_FAST_MODE_BETA = 'fast-mode-2026-02-01';
const RESULT_SCHEMA_INSTRUCTION_PREFIXES = [
    TOOL_AWARE_JSON_SCHEMA_INSTRUCTION_PREFIX,
    JSON_SCHEMA_INSTRUCTION_PREFIX,
] as const;

export function isClaudePromptCacheEnabled(options: ExecutionOptions): boolean {
    const modelOptions = options.model_options as ClaudeBaseOptions | undefined;
    return options.prompt_cache_key !== undefined || modelOptions?.cache_enabled === true;
}

function isAgentPromptCacheKey(promptCacheKey: string | undefined): boolean {
    return promptCacheKey?.startsWith(AGENT_PROMPT_CACHE_KEY_PREFIX) === true;
}

function isResultSchemaSystemBlock(block: TextBlockParam): boolean {
    return block.type === 'text' && RESULT_SCHEMA_INSTRUCTION_PREFIXES.some((prefix) => block.text.startsWith(prefix));
}

function mergeClaudeSystemBlocks(base: TextBlockParam[], additions: TextBlockParam[]): TextBlockParam[] {
    if (!additions.some(isResultSchemaSystemBlock)) return base.concat(additions);

    // Agent tool continuations carry result_schema on every request. Replacing
    // the prior generated schema block keeps the system prefix byte-stable and
    // also repairs conversations persisted by older workers, which accumulated
    // one identical ~3.5 KB schema block per tool iteration.
    const combined = base.concat(additions);
    const latestSchemaIndex = combined.findLastIndex(isResultSchemaSystemBlock);
    return combined.filter((block, index) => !isResultSchemaSystemBlock(block) || index === latestSchemaIndex);
}

type ClaudeCacheControl = { type: 'ephemeral'; ttl?: '5m' | '1h' };

/** The cache_control of this request's breakpoints, or undefined when prompt caching is off. */
function claudeCacheControl(options: ExecutionOptions): ClaudeCacheControl | undefined {
    if (!isClaudePromptCacheEnabled(options)) return undefined;
    const cacheTtl = (options.model_options as ClaudeBaseOptions | undefined)?.cache_ttl as '5m' | '1h' | undefined;
    return { type: 'ephemeral', ...(cacheTtl && { ttl: cacheTtl }) };
}

/**
 * Exception to preserving supplied options: with prompt caching on, `stripHeartbeatsAfterTurns` is ignored, as
 * `stripTextMaxTokens` is. Stripping rewrites an earlier user turn on the next request, so the cached prefix
 * stops matching from that point. Heartbeats are short status messages, so cached conversations keep them.
 */
export function claudeHeartbeatKeepTurns(options: ExecutionOptions): number {
    return isClaudePromptCacheEnabled(options) ? Infinity : (options.stripHeartbeatsAfterTurns ?? 1);
}

/**
 * A system message that only changes tools. Its `tool_addition` / `tool_removal` blocks accept cache_control; other
 * system messages, such as a turn-scoped one (`clear_at`), may not.
 */
function isToolChangeMessage(message: MessageParam): boolean {
    return (
        message.role === 'system' &&
        Array.isArray(message.content) &&
        message.content.length > 0 &&
        message.content.every(isClaudeToolChangeBlock) &&
        (message as { clear_at?: unknown }).clear_at == null
    );
}

/**
 * Whether content blocks carry a marker where Claude reads one: on a block, on a block nested in its `content` (a
 * tool_result's blocks), or on an inline tool definition. Schemas and tool inputs are not searched: a field named
 * `cache_control` there is data.
 */
function blocksHaveCacheControl(blocks: unknown): boolean {
    if (!Array.isArray(blocks)) return false;
    return blocks.some((block) => {
        if (block === null || typeof block !== 'object') return false;
        const { cache_control, content, tool } = block as {
            cache_control?: unknown;
            content?: unknown;
            tool?: { definition?: { cache_control?: unknown } };
        };
        return cache_control != null || tool?.definition?.cache_control != null || blocksHaveCacheControl(content);
    });
}

/** Whether a tool-change message defines a tool by value with `defer_loading`, which cannot sit under a marker. */
function hasDeferredInlineDefinition(message: MessageParam): boolean {
    return (
        message.role === 'system' &&
        Array.isArray(message.content) &&
        message.content.some(
            (block) =>
                (block as { tool?: { definition?: { defer_loading?: unknown } } }).tool?.definition?.defer_loading ===
                true,
        )
    );
}

/**
 * The last block of a message that can carry cache_control: thinking and empty text blocks cannot. A tool-change
 * system message qualifies only with `markToolChanges`.
 */
function lastCacheableBlock(message: MessageParam, markToolChanges = false): { cache_control?: unknown } | undefined {
    if (
        !Array.isArray(message.content) ||
        (message.role === 'system' && !(markToolChanges && isToolChangeMessage(message)))
    ) {
        return undefined;
    }
    const block = message.content.findLast(
        (block) =>
            block.type !== 'thinking' && block.type !== 'redacted_thinking' && !(block.type === 'text' && !block.text),
    );
    return block as { cache_control?: unknown } | undefined;
}

function isPlainUserTurn(message: MessageParam): boolean {
    return (
        message.role === 'user' &&
        !(Array.isArray(message.content) && message.content.some((block) => block.type === 'tool_result'))
    );
}

/**
 * Agent conversations only append between checkpoints, so each request is the previous request plus one tool
 * iteration. Breakpoints:
 * - the static prefix: the last system block, or the last tool loaded up front when there is no system prompt;
 * - the tail: the last block of the conversation. It moves every request; the provider's lookback (about 20
 *   blocks, a run of tool_use or tool_result blocks counting as one) finds the previous request's entry. When a
 *   request ends with a tool-change system message (a skill unlocking tools), the tail is its last block: the
 *   provider renders a deferred tool's definition where its `tool_addition` block sits, so a marker on the turn
 *   before it would leave every unlocked definition unwritten, and the next request would write them again. The
 *   turn before the change is marked too: a change of many tools can put the tail more than 20 blocks past the
 *   previous request's entry. For models with user-turn markers, it takes the place of the second one;
 * - other system messages, such as turn-scoped ones, are never marked, and neither are tool changes in a conversation
 *   that holds markers or deferred inline definitions the caller stored;
 * - with `markUserTurns`, for models whose earlier-turn thinking is pruned (see pruneClaudeThinking), the two latest
 *   plain user turns before the tail. Pruning rewrites history at turn boundaries: an answer drops the finished tool
 *   loop's thinking, and the first response to the next user turn drops that answer's. Everything up to the user
 *   turn before the rewritten span stays readable through these markers. The latest one is also marked once its
 *   prefix is final, so the next turn has an entry to read there.
 *
 * Provider behaviour, measured live with this layout. Check usage with these in mind before changing it:
 * - A breakpoint may move between requests on every provider, Vertex AI and Bedrock included. An earlier layout kept
 *   markers on fixed blocks on the belief that Vertex requires it; that stopped the cached prefix growing.
 * - Vertex's global endpoint takes a few requests to settle after a conversation starts or a large new prefix is
 *   written: a request may read nothing, not even an unchanged system prompt, or read an entry from two requests
 *   earlier. After that every request reads the previous one. It happens with byte-identical prefixes, so don't
 *   chase it in the request layout; misses that continue after the first few requests point at a real prefix change.
 * - Models without mid-conversation tool changes (see tracksClaudeToolChanges) resend the whole tool list when a
 *   tool is added, which invalidates the cache from the tools onward. Expect one full write per tool unlock there.
 * - Bedrock reads reliably on the 5.5 models. On some earlier models served through cross-region inference profiles
 *   a request can read an older entry, or none, even when the prefix is unchanged; that is provider-side too.
 * - Cache hits are never guaranteed. Judge a change by `prompt_cached` against the previous request's `prompt`
 *   over a whole conversation, not one request.
 */
function addAgentCacheBreakpoints(
    system: TextBlockParam[] | undefined,
    tools: ClaudeTool[] | undefined,
    messages: MessageParam[],
    cacheControl: ClaudeCacheControl,
    markUserTurns: boolean,
): void {
    // Markers the caller left in the stored tools or messages (top-level ones are stripped before this) count
    // toward the four-breakpoint limit and may carry another TTL, and a deferred inline definition cannot sit under a
    // marker. Such a conversation keeps its markers off tool-change messages, as before they were marked. Called
    // before any marker of this request is placed.
    const markToolChanges =
        !blocksHaveCacheControl(tools) &&
        !messages.some((message) => blocksHaveCacheControl(message.content)) &&
        !messages.some(hasDeferredInlineDefinition);

    // Deferred tools cannot carry cache_control.
    const prefixBlock: { cache_control?: unknown } | undefined =
        system?.at(-1) ?? tools?.findLast((tool) => !(tool as { defer_loading?: boolean }).defer_loading);
    if (prefixBlock) prefixBlock.cache_control = cacheControl;

    const markLast = (from: number, skipSystem: boolean): number => {
        for (let index = from; index >= 0; index--) {
            if (skipSystem && messages[index].role === 'system') continue;
            const block = lastCacheableBlock(messages[index], markToolChanges);
            if (block) {
                block.cache_control = cacheControl;
                return index;
            }
        }
        return -1;
    };
    const tailIndex = markLast(messages.length - 1, false);
    // Four breakpoints at most: the prefix, the tail, and two more.
    let markersLeft = 2;
    if (tailIndex >= 0 && isToolChangeMessage(messages[tailIndex])) {
        const beforeChange = markLast(tailIndex - 1, true);
        // A plain user turn marked here is counted below as a user-turn marker.
        if (beforeChange >= 0 && !isPlainUserTurn(messages[beforeChange])) markersLeft--;
    }

    if (!markUserTurns) return;
    let userTurnMarkers = 0;
    for (let index = tailIndex - 1; index >= 0 && userTurnMarkers < markersLeft; index--) {
        const block = isPlainUserTurn(messages[index]) ? lastCacheableBlock(messages[index]) : undefined;
        if (block) {
            block.cache_control = cacheControl;
            userTurnMarkers++;
        }
    }
}

interface WarnLogger {
    warn: (data: Record<string, unknown>, message: string) => void;
}

export interface ClaudePrompt {
    messages: MessageParam[];
    system?: TextBlockParam[];
    /** Conversation metadata; `claude_tools` keeps the declared tools for append-only tool changes. */
    _llumiverse_meta?: ClaudeConversationMeta;
}

function formatClaudeContentBlockForDebug(block: ContentBlockParam): ContentBlockParam {
    if (block.type === 'image' && block.source.type === 'base64') {
        return {
            ...block,
            source: {
                ...block.source,
                data: truncateBinaryForDebug(block.source.data),
            },
        };
    }
    if (block.type === 'document' && block.source.type === 'base64') {
        return {
            ...block,
            source: {
                ...block.source,
                data: truncateBinaryForDebug(block.source.data),
            },
        };
    }
    return block;
}

export function formatClaudeDebugPrompt(prompt: ClaudePrompt): ClaudePrompt {
    return {
        ...prompt,
        messages: prompt.messages.map((message) =>
            Array.isArray(message.content)
                ? withClaudeMessageContent(message, message.content.map(formatClaudeContentBlockForDebug))
                : message,
        ),
    };
}

/**
 * Copy a message with new content blocks. Anthropic SDK v1 types `MessageParam` as one type per role; these
 * helpers transform blocks of any role (filtering, stripping cache control, tool blocks to text) without changing
 * which kinds of blocks a message holds, so the copy stays valid for its role.
 */
export function withClaudeMessageContent(message: MessageParam, content: ContentBlockParam[]): MessageParam {
    return { ...message, content } as MessageParam;
}

/**
 * Sampling parameters, which API version 2023-06-01 (pinned in claude-api-version.ts) still accepts but Anthropic
 * SDK v1 no longer declares.
 */
export type ClaudeMessageCreateParams = MessageCreateParamsBase & {
    temperature?: number;
    top_p?: number;
    top_k?: number;
    /** Beta: server-side compaction (see claude-compaction.ts), sent with its beta header. */
    context_management?: BetaContextManagementConfig;
    /** Beta: on-demand compaction (see claude-compaction.ts), sent with its beta header. */
    compaction?: BetaCompactionConfig;
    /** Beta: message threads (see claude-threads.ts), sent with its beta header. */
    thread?: BetaMessageThreadParam;
};

export interface AnthropicUsageLike {
    input_tokens: number;
    output_tokens: number;
    cache_read_input_tokens?: number | null;
    cache_creation_input_tokens?: number | null;
    cache_creation?: { ephemeral_1h_input_tokens?: number | null } | null;
    service_tier?: string | null;
    /** `fast` when the request ran in fast mode. */
    speed?: string | null;
    /** Per-iteration usage (beta); `compaction` entries are not counted in the fields above. */
    iterations?: Parameters<typeof claudeCompactionUsage>[0];
}

/**
 * Duck-typed options interface accepted by the shared Claude utilities.
 * Both `AnthropicClaudeOptions` and `VertexAIClaudeOptions` satisfy this structurally.
 */
export interface ClaudeBaseOptions {
    _option_id?: string;
    max_tokens?: number;
    temperature?: number;
    top_p?: number;
    top_k?: number;
    stop_sequence?: string[];
    effort?: string;
    thinking_budget_tokens?: number;
    thinking_mode?: ClaudeThinkingInput['thinking_mode'];
    include_thoughts?: boolean;
    cache_enabled?: boolean;
    cache_ttl?: string;
    /** `fast` runs the request in fast mode, where the platform takes the `speed` field. */
    speed?: 'standard' | 'fast';
    tool_choice?: 'auto' | 'none' | 'any' | 'required';
    /** Internal execution hint supplied after public model-option validation. */
    required_tool_name?: string;
    /** Internal execution hint used with a required named tool. */
    parallel_tool_calls?: boolean;
}

type ClaudeTool = NonNullable<MessageCreateParamsBase['tools']>[number];

interface RequestOptions {
    headers?: Record<string, string>;
    signal?: AbortSignal;
    timeout?: number;
}

type ClaudeMessageStream = AsyncIterable<RawMessageStreamEvent> & {
    abort(): void;
    finalMessage(): Promise<Message>;
};
// Platform SDKs can depend on different Anthropic SDK versions. Only require the
// request options and stream results used here, not version-specific SDK internals.
type ClaudeMessagesClient = {
    messages: {
        stream(payload: MessageStreamParams, options?: RequestOptions): ClaudeMessageStream;
    };
};

/** Combine payload request options with the driver's transport options, keeping headers from both. */
function mergeRequestOptions(
    requestOptions: RequestOptions | undefined,
    transportOptions: RequestOptions | undefined,
): RequestOptions | undefined {
    if (!transportOptions) return requestOptions;
    const headers =
        requestOptions?.headers || transportOptions.headers
            ? { ...requestOptions?.headers, ...transportOptions.headers }
            : undefined;
    return { ...requestOptions, ...transportOptions, ...(headers && { headers }) };
}

/**
 * A client-side failure while reading a response stream that had started (e.g. a dropped connection or an event
 * the SDK could not decode). The request reached the provider, so it can be retried.
 */
export class ClaudeStreamError extends AnthropicError {
    constructor(cause: AnthropicError) {
        super(cause.message, { cause });
        this.name = 'ClaudeStreamError';
    }
}

/**
 * A message stream's events, then its outcome. The SDK's iterator drops an error that arrives while no read is
 * pending (the consumer is busy with the previous chunk) and only `finalMessage()` rejects with it, so await it
 * here for the error to surface during iteration, where the driver formats it.
 *
 * A client-side SDK error after the first event is a stream fault (API errors carry their own status and type);
 * before it, the same error type means a configuration problem such as a missing credential.
 */
async function* eventsThenOutcome({
    stream,
    iterator,
    peeked,
}: OpenedClaudeStream): AsyncGenerator<RawMessageStreamEvent> {
    let started = false;
    let finished = false;
    try {
        for (let next = peeked ?? (await iterator.next()); !next.done; next = await iterator.next()) {
            started = true;
            yield next.value;
        }
        finished = true;
        await stream.finalMessage();
    } catch (error) {
        finished = true;
        throw started && isAnthropicSdkError(error) && !isAnthropicApiError(error)
            ? new ClaudeStreamError(error)
            : error;
    } finally {
        // A consumer that stops early ends the stream, as `for await` does.
        if (!finished) await iterator.return?.();
    }
}

/** A message stream with its iterator, and the first event when the stream was opened with `peek`. */
interface OpenedClaudeStream {
    stream: ClaudeMessageStream;
    iterator: AsyncIterator<RawMessageStreamEvent>;
    peeked?: IteratorResult<RawMessageStreamEvent>;
}

/**
 * Open a message stream. The SDK sends the request when the stream is first read, so a request error surfaces only
 * then: `peek` reads the first event here, so that a rejected request fails this call (see ClaudeThreadRequest.send).
 */
async function openClaudeStream(
    client: ClaudeMessagesClient,
    payload: MessageStreamParams,
    requestOptions: RequestOptions | undefined,
    peek = false,
): Promise<OpenedClaudeStream> {
    // Promise.resolve: some platform clients return the stream through a promise.
    const stream = await Promise.resolve(client.messages.stream(payload, requestOptions));
    const iterator = stream[Symbol.asyncIterator]();
    if (!peek) return { stream, iterator };
    const peeked = await iterator.next();
    // A stream that ends without an event failed: its error is only on the outcome.
    if (peeked.done) await stream.finalMessage();
    return { stream, iterator, peeked };
}

/** The request's message thread (see claude-threads.ts), inactive when the request does not use one. */
function claudeThreadRequest(
    client: ClaudeMessagesClient,
    payload: ClaudeMessageCreateParams,
    requestOptions: RequestOptions | undefined,
    options: ExecutionOptions,
    provider: string,
    logger: Logger | undefined,
): ClaudeThreadRequest<ClaudeMessageCreateParams> {
    const baseURL = (client as { baseURL?: unknown }).baseURL;
    return new ClaudeThreadRequest(payload, requestOptions, {
        options,
        provider,
        baseURL: typeof baseURL === 'string' ? baseURL : undefined,
        cacheControl: claudeCacheControl(options),
        logger,
    });
}

function openClaudeThreadAttempt(
    client: ClaudeMessagesClient,
    attempt: ClaudeThreadAttempt<ClaudeMessageCreateParams>,
): Promise<OpenedClaudeStream> {
    // A threaded attempt is peeked, so a thread error can fall back before the caller reads the stream.
    return openClaudeStream(
        client,
        attempt.payload as MessageStreamParams,
        attempt.requestOptions,
        attempt.kind !== 'unthreaded',
    );
}

// ============================================================================
// Token usage
// ============================================================================

/**
 * The processing tier a response reports: `fast` for fast mode, else its service tier. Fast mode is priced on
 * its own and cannot run under a Priority Tier commitment, so one value describes both.
 */
export function claudeServiceTier(usage: Pick<AnthropicUsageLike, 'service_tier' | 'speed'>): string | undefined {
    if (usage.speed === 'fast') return 'fast';
    return usage.service_tier ?? undefined;
}

export function anthropicUsageToTokenUsage(usage: AnthropicUsageLike): ExecutionTokenUsage {
    // A compaction runs as its own billed iteration that the top-level fields leave out; count it with the request.
    const compaction = claudeCompactionUsage(usage.iterations);
    const inputTokens = usage.input_tokens + compaction.input;
    const outputTokens = usage.output_tokens + compaction.output;
    const cacheRead = (usage.cache_read_input_tokens ?? 0) + compaction.cacheRead;
    const cacheWrite = (usage.cache_creation_input_tokens ?? 0) + compaction.cacheWrite;
    const cacheWrite1h = (usage.cache_creation?.ephemeral_1h_input_tokens ?? 0) + compaction.cacheWrite1h;
    const compacted = compaction.count > 0;
    return {
        prompt_new: inputTokens,
        prompt: inputTokens + cacheRead + cacheWrite,
        result: outputTokens,
        total: inputTokens + outputTokens + cacheRead + cacheWrite,
        prompt_cached: compacted ? cacheRead : (usage.cache_read_input_tokens ?? undefined),
        prompt_cache_write: compacted ? cacheWrite : (usage.cache_creation_input_tokens ?? undefined),
        prompt_cache_write_1h: cacheWrite1h || undefined,
    };
}

// ============================================================================
// Content extraction
// ============================================================================

export function collectClaudeTools(content: ContentBlock[]): ToolUse[] | undefined {
    const out: ToolUse[] = [];
    for (const block of content) {
        if (block.type === 'tool_use') {
            out.push({
                id: block.id,
                tool_name: block.name,
                tool_input: block.input as JSONObject,
            });
        }
    }
    return out.length > 0 ? out : undefined;
}

export function collectClaudeResults(content: ContentBlock[], includeThoughts = false): CompletionResult[] {
    const results: CompletionResult[] = [];
    for (const block of content) {
        if (block.type === 'thinking' && block.thinking && includeThoughts) {
            results.push({ type: 'thoughts', value: block.thinking });
        } else if (block.type === 'text' && block.text) {
            results.push({ type: 'text', value: block.text });
        }
    }
    return results;
}

// ============================================================================
// Max tokens
// ============================================================================

export function claudeMaxTokens(option: StatelessExecutionOptions): number {
    const modelOptions = option.model_options as ClaudeBaseOptions | undefined;
    if (modelOptions && typeof modelOptions.max_tokens === 'number') {
        return modelOptions.max_tokens;
    }
    let maxSupportedTokens = getClaudeMaxTokensLimit(option.model);
    // Claude 3.7 supports up to 128k with a beta header; default to 64k when no budget is set.
    if (option.model.includes('claude-3-7-sonnet') && (modelOptions?.thinking_budget_tokens ?? 0) < 48000) {
        maxSupportedTokens = 64000;
    }
    return maxSupportedTokens;
}

// ============================================================================
// File / multimodal block helpers
// ============================================================================

const CLAUDE_IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/gif', 'image/webp'] as const;
type ClaudeImageType = (typeof CLAUDE_IMAGE_TYPES)[number];

function isClaudeImageType(mimeType: string): mimeType is ClaudeImageType {
    return (CLAUDE_IMAGE_TYPES as readonly string[]).includes(mimeType);
}

async function collectFileBlocks(
    segment: PromptSegment,
    logger?: WarnLogger,
): Promise<Array<TextBlockParam | ImageBlockParam | DocumentBlockParam>> {
    const contentBlocks: Array<TextBlockParam | ImageBlockParam | DocumentBlockParam> = [];

    for (const file of segment.files || []) {
        // Lower-cased and trimmed, with image/jpg mapped to image/jpeg.
        const mimeType = normalizeAttachmentMimeType(file.mime_type);
        if (mimeType.startsWith('image/')) {
            if (!isClaudeImageType(mimeType)) {
                throw new ClaudeInvalidRequestError(`Unsupported image type: ${file.mime_type}`);
            }
            contentBlocks.push({
                type: 'image',
                source: {
                    type: 'base64',
                    data: await readStreamAsBase64(await file.getStream()),
                    media_type: mimeType,
                },
            } satisfies ImageBlockParam);
        } else if (mimeType.startsWith('audio/')) {
            throw new ClaudeInvalidRequestError('Claude does not support audio input; supply a transcript instead');
        } else if (mimeType.startsWith('video/')) {
            logger?.warn(
                {
                    file_name: file.name,
                    mime_type: file.mime_type,
                },
                '[Claude] Skipping unsupported video attachment',
            );
        } else if (mimeType === 'application/pdf') {
            contentBlocks.push({
                title: file.name,
                type: 'document',
                source: {
                    type: 'base64',
                    data: await readStreamAsBase64(await file.getStream()),
                    media_type: 'application/pdf',
                },
            } satisfies DocumentBlockParam);
        } else if (isTextAttachmentMimeType(mimeType)) {
            contentBlocks.push({
                title: file.name,
                type: 'document',
                source: {
                    type: 'text',
                    data: await readStreamAsString(await file.getStream()),
                    media_type: 'text/plain',
                },
            } satisfies DocumentBlockParam);
        } else {
            logger?.warn(
                {
                    file_name: file.name,
                    mime_type: file.mime_type,
                },
                '[Claude] Skipping unsupported attachment',
            );
        }
    }

    return contentBlocks;
}

// ============================================================================
// Prompt formatting (PromptSegment[] → ClaudePrompt)
// ============================================================================

/** The prompt text that asks Claude for JSON matching the result schema. */
function claudeSchemaInstructions(options: Pick<ExecutionOptions, 'result_schema' | 'tools'>): string {
    return options.tools && options.tools.length > 0
        ? `${TOOL_AWARE_JSON_SCHEMA_INSTRUCTION_PREFIX}\n${JSON.stringify(options.result_schema)}`
        : `${JSON_SCHEMA_INSTRUCTION_PREFIX}\n${JSON.stringify(options.result_schema)}`;
}

/**
 * Whether a text block of the system prompt or of a turn already carries the instructions for this request's schema.
 * An earlier turn of a continuation may carry the instructions of another schema, which do not count.
 */
function hasClaudeSchemaInstructions(
    options: Pick<ExecutionOptions, 'result_schema'>,
    system: TextBlockParam[] | undefined,
    messages: MessageParam[],
): boolean {
    const schemaText = JSON.stringify(options.result_schema);
    const instructions = [JSON_SCHEMA_INSTRUCTION_PREFIX, TOOL_AWARE_JSON_SCHEMA_INSTRUCTION_PREFIX].map(
        (prefix) => `${prefix}\n${schemaText}`,
    );
    const carries = (text: string) => instructions.some((instruction) => text.includes(instruction));
    if (system?.some((block) => carries(block.text))) return true;
    return messages.some((message) =>
        typeof message.content === 'string'
            ? carries(message.content)
            : message.content.some((block) => block.type === 'text' && carries(block.text)),
    );
}

/** How a Claude request may send its result schema. */
export interface ClaudeResultSchemaOptions {
    /**
     * False sends the schema as prompt instructions even when the request qualifies for `output_config.format`,
     * for instance after the provider refused structured outputs for the model.
     */
    allowNativeResultSchema?: boolean;
}

export async function formatClaudePrompt(
    segments: PromptSegment[],
    options: ExecutionOptions,
    logger?: WarnLogger,
    { nativeResultSchema = false }: { nativeResultSchema?: boolean } = {},
): Promise<ClaudePrompt> {
    let system: TextBlockParam[] | undefined = segments
        .filter((s) => s.role === PromptRole.system)
        .map((s) => ({ text: s.content, type: 'text' as const }));

    let schemaText: string | undefined;
    // A schema the provider enforces natively (output_config.format) needs no prompt instructions.
    if (options.result_schema && !nativeResultSchema) {
        schemaText = claudeSchemaInstructions(options);
        if (options.prompt_cache_key === undefined) {
            system.push({ text: schemaText, type: 'text' as const });
        }
    }

    let messages: MessageParam[] = [];
    const safetyMessages: MessageParam[] = [];

    for (const segment of segments) {
        if (segment.role === PromptRole.system) continue;

        if (segment.role === PromptRole.tool) {
            if (!segment.tool_use_id) {
                throw new ClaudeInvalidRequestError('Tool prompt segment must have a tool use ID');
            }
            // A stored tool result is replayed on every later turn: an attachment Claude rejects (audio, bmp, …)
            // becomes a note instead of failing the request.
            const { files, notes } = splitToolResultFiles(segment.files, 'claude', options.model, { logger });
            const text = withAttachmentNotes(segment.content, notes);
            const contentBlocks: Array<TextBlockParam | ImageBlockParam | DocumentBlockParam> = [];
            if (text) {
                contentBlocks.push({ type: 'text', text } satisfies TextBlockParam);
            }
            contentBlocks.push(...(await collectFileBlocks({ ...segment, files }, logger)));
            messages.push({
                role: 'user',
                content: [
                    {
                        type: 'tool_result',
                        tool_use_id: segment.tool_use_id,
                        content: contentBlocks,
                    } satisfies ToolResultBlockParam,
                ],
            });
        } else {
            const contentBlocks: ContentBlockParam[] = [];
            if (segment.content) {
                contentBlocks.push({ type: 'text', text: segment.content } satisfies TextBlockParam);
            }
            contentBlocks.push(...(await collectFileBlocks(segment, logger)));
            if (segment.role === PromptRole.assistant && segment.tool_use && segment.tool_use.length > 0) {
                for (const [idx, tu] of segment.tool_use.entries()) {
                    let input: Record<string, unknown> = {};
                    if (typeof tu.tool_input === 'string') {
                        try {
                            const parsed = JSON.parse(tu.tool_input);
                            if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
                                input = parsed as Record<string, unknown>;
                            }
                        } catch {
                            input = {};
                        }
                    } else if (tu.tool_input && typeof tu.tool_input === 'object' && !Array.isArray(tu.tool_input)) {
                        input = tu.tool_input as Record<string, unknown>;
                    }
                    contentBlocks.push({
                        type: 'tool_use',
                        id: tu.id || `toolu_${idx}`,
                        name: tu.tool_name,
                        input,
                    });
                }
            }
            if (contentBlocks.length === 0) continue;

            const messageParam: MessageParam = {
                role: segment.role === PromptRole.assistant ? 'assistant' : 'user',
                content: contentBlocks,
            };

            if (segment.role === PromptRole.safety) {
                safetyMessages.push(messageParam);
            } else {
                messages.push(messageParam);
            }
        }
    }

    if (schemaText && options.prompt_cache_key !== undefined) {
        if (isAgentPromptCacheKey(options.prompt_cache_key)) {
            // Agent result schemas are stable for the whole tool loop. Keep one
            // generated system block rather than appending the same schema to
            // every persisted continuation prompt. Routed one-shot prompts keep
            // the schema on their dynamic task block below.
            system.push({ text: schemaText, type: 'text' as const });
        } else {
            const taskMessage = messages[messages.length - 1];
            const taskBlock = Array.isArray(taskMessage?.content)
                ? taskMessage.content[taskMessage.content.length - 1]
                : undefined;
            if (taskBlock?.type === 'text') {
                taskBlock.text = `${taskBlock.text}\n\n${schemaText}`;
            } else {
                system.push({ text: schemaText, type: 'text' as const });
            }
        }
    }

    messages = messages.concat(safetyMessages);
    if (system && system.length === 0) system = undefined;

    return { messages, system };
}

// ============================================================================
// Conversation management
// ============================================================================

export function createPromptFromResponse(response: Message): ClaudePrompt {
    return {
        messages: [{ role: response.role, content: response.content }],
        system: undefined,
    };
}

export function mergeConsecutiveUserMessages(messages: MessageParam[]): MessageParam[] {
    if (messages.length === 0) return [];

    const needsMerging = messages.some(
        (msg, i) =>
            msg.role === 'user' &&
            ((i < messages.length - 1 && messages[i + 1].role === 'user') || hasToolResultAfterOtherContent(msg)),
    );
    if (!needsMerging) return messages;

    const result: MessageParam[] = [];
    let i = 0;
    while (i < messages.length) {
        const current = messages[i];
        if (current.role === 'user') {
            const mergedContent: ContentBlockParam[] = [];
            while (i < messages.length && messages[i].role === 'user') {
                const userMsg = messages[i];
                if (Array.isArray(userMsg.content)) {
                    mergedContent.push(...userMsg.content);
                } else if (typeof userMsg.content === 'string') {
                    mergedContent.push({ type: 'text', text: userMsg.content });
                }
                i++;
            }
            // tool_result blocks must lead a user turn; keep them ahead of text merged in from another message.
            const toolResults = mergedContent.filter((block) => block.type === 'tool_result');
            result.push({
                role: 'user',
                content:
                    toolResults.length > 0
                        ? [...toolResults, ...mergedContent.filter((block) => block.type !== 'tool_result')]
                        : mergedContent,
            });
        } else {
            result.push(current);
            i++;
        }
    }
    return result;
}

function hasToolResultAfterOtherContent(message: MessageParam): boolean {
    if (!Array.isArray(message.content)) return false;
    let seenOther = false;
    for (const block of message.content) {
        if (block.type !== 'tool_result') seenOther = true;
        else if (seenOther) return true;
    }
    return false;
}

export function sanitizeMessages(messages: MessageParam[]): MessageParam[] {
    const result: MessageParam[] = [];
    for (const message of messages) {
        if (typeof message.content === 'string') {
            if (message.content.trim()) result.push(message);
            continue;
        }
        const filteredContent = message.content.filter((block) => {
            if (block.type === 'text') return block.text && block.text.trim().length > 0;
            return true;
        });
        if (filteredContent.length > 0) {
            result.push(withClaudeMessageContent(message, filteredContent));
        }
    }
    return result;
}

export function fixOrphanedToolUse(input: MessageParam[]): MessageParam[] {
    if (input.length < 2) return input;
    // Synthetic results are written into a copy, never into the caller's (stored) conversation.
    const messages = [...input];
    const result: MessageParam[] = [];
    for (let i = 0; i < messages.length; i++) {
        const current = messages[i];
        result.push(current);

        if (current.role === 'assistant' && Array.isArray(current.content)) {
            const toolUseBlocks = current.content.filter(
                (block): block is ContentBlockParam & { type: 'tool_use'; id: string; name: string } =>
                    block.type === 'tool_use',
            );

            if (toolUseBlocks.length > 0) {
                const nextIndex = i + 1;
                const nextMessage = messages[nextIndex];

                if (nextMessage && nextMessage.role === 'user' && Array.isArray(nextMessage.content)) {
                    const toolResultIds = new Set(
                        nextMessage.content
                            .filter((block): block is ToolResultBlockParam => block.type === 'tool_result')
                            .map((block) => block.tool_use_id),
                    );
                    const orphaned = toolUseBlocks.filter((block) => !toolResultIds.has(block.id));
                    if (orphaned.length > 0) {
                        const syntheticResults: ToolResultBlockParam[] = orphaned.map((block) => ({
                            type: 'tool_result',
                            tool_use_id: block.id,
                            content: `[Tool interrupted: The user stopped the operation before "${block.name}" could execute.]`,
                        }));
                        messages[nextIndex] = {
                            ...nextMessage,
                            content: [...syntheticResults, ...nextMessage.content],
                        };
                    }
                } else if (nextMessage && nextMessage.role === 'user') {
                    const syntheticResults: ToolResultBlockParam[] = toolUseBlocks.map((block) => ({
                        type: 'tool_result',
                        tool_use_id: block.id,
                        content: `[Tool interrupted: The user stopped the operation before "${block.name}" could execute.]`,
                    }));
                    const textContent: TextBlockParam =
                        typeof nextMessage.content === 'string'
                            ? { type: 'text', text: nextMessage.content }
                            : { type: 'text', text: '' };
                    messages[nextIndex] = { role: 'user', content: [...syntheticResults, textContent] };
                }
            }
        }
    }
    return result;
}

/**
 * Drop tool_result blocks whose tool_use_id has no matching tool_use in the
 * immediately preceding assistant message. This is the mirror of
 * {@link fixOrphanedToolUse}: that function synthesizes results for tool_uses
 * left unanswered (e.g. a cancelled run); this one removes results left dangling
 * after their tool_use was dropped (e.g. by conversation compaction/trimming, or
 * a parallel tool batch whose results were split across messages that cannot be
 * re-paired).
 *
 * Without this, the Anthropic / Vertex-Anthropic API rejects the request with a
 * non-retryable 400: "unexpected `tool_use_id` found in `tool_result` blocks ...
 * Each `tool_result` block must have a corresponding `tool_use` block in the
 * previous message." — which terminates the conversation.
 *
 * Must run AFTER mergeConsecutiveUserMessages so that parallel tool results which
 * were split across separate user messages are first combined into the single
 * user turn that follows the assistant tool_use message (otherwise valid results
 * whose "previous message" is another user message would be wrongly dropped).
 */
export function fixOrphanedToolResults(messages: MessageParam[]): MessageParam[] {
    if (messages.length === 0) return messages;
    const result: MessageParam[] = [];
    for (let i = 0; i < messages.length; i++) {
        const message = messages[i];
        if (message.role !== 'user' || !Array.isArray(message.content)) {
            result.push(message);
            continue;
        }
        const hasToolResult = message.content.some((block) => block.type === 'tool_result');
        if (!hasToolResult) {
            result.push(message);
            continue;
        }
        // Collect the tool_use ids declared by the immediately preceding assistant message.
        const prev = messages[i - 1];
        const allowedIds = new Set<string>();
        if (prev && prev.role === 'assistant' && Array.isArray(prev.content)) {
            for (const block of prev.content) {
                if (block.type === 'tool_use') allowedIds.add(block.id);
            }
        }
        const filtered = message.content.filter((block) =>
            block.type === 'tool_result' ? allowedIds.has(block.tool_use_id) : true,
        );
        // If every block was an orphaned tool_result, drop the message rather than
        // emit an empty (and invalid) content array.
        if (filtered.length === 0) continue;
        result.push(filtered.length === message.content.length ? message : { ...message, content: filtered });
    }
    return result;
}

export function updateClaudeConversation(
    conversation: ClaudePrompt | undefined | null,
    prompt: ClaudePrompt,
): ClaudePrompt {
    const baseSystemMessages = conversation?.system || [];
    const baseMessages = conversation?.messages || [];
    const system = mergeClaudeSystemBlocks(baseSystemMessages, prompt.system || []);
    const combined = sanitizeMessages(baseMessages.concat(prompt.messages || []));
    const mergedMessages = mergeConsecutiveUserMessages(combined);
    const toolState = getClaudeToolState(conversation);
    return {
        messages: mergedMessages,
        system: system.length > 0 ? system : undefined,
        // Only the declared tools are carried forward; the turn number restarts as it always has here.
        ...(toolState && { _llumiverse_meta: { turnNumber: 0, claude_tools: toolState } }),
    };
}

export function claudeMessagesContainToolBlocks(messages: MessageParam[]): boolean {
    for (const msg of messages) {
        if (!Array.isArray(msg.content)) continue;
        for (const block of msg.content) {
            if (typeof block === 'object' && block !== null && 'type' in block) {
                if (block.type === 'tool_use' || block.type === 'tool_result') return true;
            }
        }
    }
    return false;
}

export function convertClaudeToolBlocksToText(messages: MessageParam[]): MessageParam[] {
    return messages.map((msg) => {
        if (!Array.isArray(msg.content)) return msg;
        let hasToolBlocks = false;
        for (const block of msg.content) {
            if (
                typeof block === 'object' &&
                block !== null &&
                'type' in block &&
                (block.type === 'tool_use' || block.type === 'tool_result')
            ) {
                hasToolBlocks = true;
                break;
            }
        }
        if (!hasToolBlocks) return msg;

        const newContent: ContentBlockParam[] = [];
        for (const block of msg.content) {
            if (typeof block === 'string') {
                newContent.push(block);
                continue;
            }
            if (block.type === 'tool_use') {
                const inputStr = block.input ? JSON.stringify(block.input) : '';
                const truncated = inputStr.length > 500 ? `${inputStr.substring(0, 500)}...` : inputStr;
                (newContent as Array<{ type: 'text'; text: string }>).push({
                    type: 'text',
                    text: `[Tool call: ${block.name}(${truncated})]`,
                });
            } else if (block.type === 'tool_result') {
                let resultStr = 'No content';
                if (typeof block.content === 'string') {
                    resultStr = block.content.length > 500 ? `${block.content.substring(0, 500)}...` : block.content;
                } else if (Array.isArray(block.content)) {
                    const texts = block.content
                        .filter((c): c is { type: 'text'; text: string } => c.type === 'text')
                        .map((c) => (c.text.length > 500 ? `${c.text.substring(0, 500)}...` : c.text));
                    resultStr = texts.join('\n') || 'No text content';
                }
                (newContent as Array<{ type: 'text'; text: string }>).push({
                    type: 'text',
                    text: `[Tool result: ${resultStr}]`,
                });
            } else {
                newContent.push(block as ContentBlockParam);
            }
        }
        return withClaudeMessageContent(msg, newContent);
    });
}

// ============================================================================
// Cache control stripping
// ============================================================================

/** Always a copy: cache breakpoints are written onto the returned blocks, never onto the caller's conversation. */
function stripClaudeCacheControlFromBlock<T extends ContentBlockParam>(block: T): T {
    if (typeof block !== 'object' || block === null) return block;
    const { cache_control: _cc, ...rest } = block as T & { cache_control?: unknown };
    return rest as T;
}

function stripClaudeCacheControlFromMessages(messages: MessageParam[]): MessageParam[] {
    return messages.map((msg) => {
        if (!Array.isArray(msg.content)) return msg;
        return withClaudeMessageContent(msg, msg.content.map(stripClaudeCacheControlFromBlock));
    });
}

function stripClaudeCacheControlFromSystem(system?: TextBlockParam[]): TextBlockParam[] | undefined {
    if (!system) return undefined;
    return system.map(stripClaudeCacheControlFromBlock);
}

function stripClaudeCacheControlFromTools(
    tools?: MessageCreateParamsBase['tools'],
): MessageCreateParamsBase['tools'] | undefined {
    if (!tools) return undefined;
    return tools.map((tool) => {
        const { cache_control: _cc, ...rest } = tool as ClaudeTool & { cache_control?: unknown };
        return rest as ClaudeTool;
    });
}

// ============================================================================
// Payload builder
// ============================================================================

export function getClaudePayload(
    options: ExecutionOptions,
    prompt: ClaudePrompt,
    provider = 'anthropic',
    operation: 'execute' | 'stream' = 'stream',
    logger?: Logger,
    { allowNativeResultSchema = true }: ClaudeResultSchemaOptions = {},
): { payload: ClaudeMessageCreateParams; requestOptions: RequestOptions | undefined } {
    const modelName = options.model;
    const model_options = options.model_options as ClaudeBaseOptions | undefined;

    const betas: AnthropicBeta[] = [];
    if (
        modelName.includes('claude-3-7-sonnet') &&
        ((model_options?.max_tokens ?? 0) > 64000 || (model_options?.thinking_budget_tokens ?? 0) > 64000)
    ) {
        betas.push('output-128k-2025-02-19');
    }
    const fastMode = model_options?.speed === 'fast';
    // Generally available fast mode takes `speed` alone. The research preview needs the beta, and so does any
    // model not known to have left it, which keeps the header on unrecognised model IDs.
    if (fastMode && getClaudeFastModeStatus(modelName) !== 'available') betas.push(CLAUDE_FAST_MODE_BETA);

    // Append-only tool changes (see claude-tool-changes.ts). Where they are not supported, send this request's
    // tools the old way and leave out any tool-change blocks recorded while the conversation ran elsewhere.
    // Where tools cannot be defined by value, tool definitions stored by an inline-tools request go in `tools`.
    const toolState = tracksClaudeToolChanges(modelName, provider, prompt) ? getClaudeToolState(prompt) : undefined;
    const inlineTools = usesClaudeInlineTools(modelName, provider, prompt);
    const promptMessages = !toolState
        ? stripClaudeToolChanges(prompt.messages)
        : inlineTools
          ? prompt.messages
          : referenceInlineToolChanges(prompt.messages, toolState);

    // Merge first so parallel tool results split across user messages are recombined
    // into the single user turn after their assistant tool_use message; then fix both
    // orphan directions (tool_use without result, and result without tool_use) so the
    // request can never trip Anthropic/Vertex's tool_use/tool_result pairing validation.
    // Tool-change messages are placed first, so user turns they separated are merged before orphan repair.
    const mergedMessages = mergeConsecutiveUserMessages(placeSystemMessagesAfterUserTurns(promptMessages));
    const fixedMessages = fixOrphanedToolResults(fixOrphanedToolUse(mergedMessages));
    let sanitizedMessages = sanitizeMessages(fixedMessages);

    if (options.tools) {
        for (const tool of options.tools) {
            if (tool.input_schema.type !== 'object') {
                throw new ClaudeInvalidRequestError(
                    `Tool "${tool.name}" has invalid input_schema.type: expected "object", got "${tool.input_schema.type}"`,
                );
            }
        }
    }

    const hasRequestedTools = !!options.tools && options.tools.length > 0;
    // Compatibility exception: a conversation with declared tools keeps sending them, even on a request with
    // no tools (a final answer turn, a summary), so earlier thinking and the prompt cache stay valid. The model
    // cannot call them: tool_choice is set to none below.
    const hasTools = hasRequestedTools || toolState !== undefined;
    if (toolState && !hasRequestedTools && model_options?.tool_choice !== 'none') {
        logModelOptionException(logger, modelName, model_options, ['tool_choice'], 'claude_declared_tools');
    }
    const changesTools =
        toolState !== undefined &&
        (toolState.declared.some((tool) => tool.deferred) || containsClaudeToolChanges(sanitizedMessages));
    // The set of betas is fixed for a message thread, so a threaded conversation that tracks tool changes sends its
    // tool-change beta from the first request on, rather than from the first change, which would start a new thread.
    const sendsToolChangeBeta = changesTools || (toolState !== undefined && usesClaudeThreads(options, provider));
    // A conversation that defines tools by value replays every tool change under the inline-tools beta: a change may
    // name a tool defined only in the messages. A compaction block's `tool_changes` needs it whatever it holds, on
    // any target: the signed block cannot be rewritten, so the request carries the beta it requires and the platform
    // decides. The beta also covers changes by reference, so the by-reference beta is not sent with it.
    if (needsClaudeInlineToolsBeta(sanitizedMessages) || (inlineTools && sendsToolChangeBeta)) {
        betas.push(INLINE_TOOLS_BETA);
        if (!canUseClaudeInlineTools(modelName, provider)) {
            logger?.warn(
                { model: modelName, provider },
                '[Claude] Sending the inline-tools beta that a stored compaction block requires to a platform or model not documented to support it',
            );
        }
    } else if (sendsToolChangeBeta) {
        betas.push(MID_CONVERSATION_TOOL_CHANGES_BETA);
    }
    if (!hasTools && claudeMessagesContainToolBlocks(sanitizedMessages)) {
        sanitizedMessages = convertClaudeToolBlocksToText(sanitizedMessages);
    }

    // Claude 4.6+ rejects requests whose conversation ends with an assistant
    // message ("does not support assistant message prefill"). A trailing
    // assistant turn can emerge from upstream retry edges — e.g. a re-sent
    // resume whose tool results were stripped as orphans above, leaving the
    // previous attempt's reply last. Appending a minimal user turn converts a
    // guaranteed 400 into a graceful continue — the same behavior pre-4.6
    // models applied implicitly by treating the trailing turn as prefill.
    // Older models are left untouched: prefill there can be intentional.
    if (isClaudeVersionGTE(modelName, 4, 6)) {
        const lastMessage = sanitizedMessages[sanitizedMessages.length - 1];
        if (lastMessage?.role === 'assistant') {
            // Repair again: a trailing tool_use now has a user turn to carry its interrupted result.
            sanitizedMessages = fixOrphanedToolUse([...sanitizedMessages, claudeContinueTurn()]);
        }
    }
    sanitizedMessages = mergeConsecutiveUserMessages(placeSystemMessagesAfterUserTurns(sanitizedMessages));

    sanitizedMessages = stripClaudeCacheControlFromMessages(sanitizedMessages);
    let sanitizedSystem = stripClaudeCacheControlFromSystem(prompt.system);
    // Bedrock and Vertex AI enforce the result schema for recent Claude models; formatClaudePrompt left it out of the
    // prompt. A request that ends with a prefill, or whose provider refused structured outputs, keeps the prompt path:
    // when formatClaudePrompt left the instructions out for it, add them to the system prompt, ahead of the cache
    // breakpoints.
    const qualifiesForNativeFormat =
        CLAUDE_NATIVE_RESULT_SCHEMA_PROVIDERS.has(provider) &&
        options.result_schema !== undefined &&
        usesClaudeNativeResultSchema(options);
    const nativeFormat =
        qualifiesForNativeFormat && allowNativeResultSchema && !endsWithClaudePrefill(sanitizedMessages)
            ? { format: { type: 'json_schema' as const, schema: options.result_schema as Record<string, unknown> } }
            : undefined;
    if (
        qualifiesForNativeFormat &&
        !nativeFormat &&
        !hasClaudeSchemaInstructions(options, sanitizedSystem, sanitizedMessages)
    ) {
        sanitizedSystem = [...(sanitizedSystem ?? []), { type: 'text', text: claudeSchemaInstructions(options) }];
    }
    const sanitizedTools = toolState
        ? renderClaudeTools(toolState, inlineTools)
        : hasTools
          ? stripClaudeCacheControlFromTools(options.tools as MessageCreateParamsBase['tools'])
          : undefined;

    const cacheControl = claudeCacheControl(options);
    if (cacheControl) {
        const isAgentLayout = isAgentPromptCacheKey(options.prompt_cache_key);
        if (isAgentLayout) {
            addAgentCacheBreakpoints(
                sanitizedSystem,
                sanitizedTools as ClaudeTool[] | undefined,
                sanitizedMessages,
                cacheControl,
                !keepsClaudePriorTurnThinking(modelName),
            );
        }

        if (!isAgentLayout && sanitizedSystem && sanitizedSystem.length > 0) {
            const lastBlock = sanitizedSystem[sanitizedSystem.length - 1] as TextBlockParam & {
                cache_control?: unknown;
            };
            lastBlock.cache_control = cacheControl;
        }
        // Deferred tools cannot carry cache_control, so mark the last tool loaded up front.
        const lastLoadedTool = sanitizedTools?.findLast((tool) => !(tool as { defer_loading?: boolean }).defer_loading);
        if (!isAgentLayout && lastLoadedTool) {
            (lastLoadedTool as ClaudeTool & { cache_control?: unknown }).cache_control = cacheControl;
        }
        // Breakpoints below go on conversation turns, not on a trailing tool-change system message.
        const turns = sanitizedMessages.filter((message) => message.role !== 'system');
        if (!isAgentLayout && options.prompt_cache_key !== undefined) {
            const lastMessage = turns[turns.length - 1];
            if (lastMessage && Array.isArray(lastMessage.content) && lastMessage.content.length >= 2) {
                const stablePrefixBlock = lastMessage.content[lastMessage.content.length - 2];
                if (
                    typeof stablePrefixBlock === 'object' &&
                    stablePrefixBlock !== null &&
                    'type' in stablePrefixBlock &&
                    stablePrefixBlock.type !== 'thinking' &&
                    stablePrefixBlock.type !== 'redacted_thinking'
                ) {
                    stablePrefixBlock.cache_control = cacheControl;
                }
            }
        } else if (!isAgentLayout && turns.length >= 4) {
            const pivotMsg = turns[turns.length - 2];
            if (Array.isArray(pivotMsg.content) && pivotMsg.content.length > 0) {
                const lastBlock = pivotMsg.content[pivotMsg.content.length - 1];
                if (
                    typeof lastBlock === 'object' &&
                    lastBlock !== null &&
                    'type' in lastBlock &&
                    lastBlock.type !== 'thinking' &&
                    lastBlock.type !== 'redacted_thinking'
                ) {
                    (lastBlock as TextBlockParam).cache_control = cacheControl;
                }
            }
        }
    }

    const {
        thinking,
        betas: thinkingBetas,
        outputConfig,
        hasSamplingRestriction,
    } = resolveClaudeThinking(modelName, model_options as Parameters<typeof resolveClaudeThinking>[1], logger);
    betas.push(...thinkingBetas);
    const forcedToolChoice = model_options?.required_tool_name
        ? ({ type: 'tool', name: model_options.required_tool_name } as const)
        : model_options?.tool_choice === 'required' || model_options?.tool_choice === 'any'
          ? ({ type: 'any' } as const)
          : undefined;
    if (forcedToolChoice && !hasRequestedTools) {
        throw createToolChoiceConfigurationError('A forced Claude tool turn requires at least one tool definition.', {
            provider,
            model: modelName,
            operation,
        });
    }
    if (forcedToolChoice && modelName.toLowerCase().includes('claude-mythos-preview')) {
        throw createToolChoiceConfigurationError(
            `Claude preview model ${modelName} does not support forced tool choice.`,
            { provider, model: modelName, operation },
        );
    }
    // Compatibility exception: models that reject a forced tool choice get automatic tool choice instead; the
    // caller's required-tool check stays authoritative.
    const supportedForcedToolChoice =
        forcedToolChoice && supportsClaudeForcedToolChoice(modelName) ? forcedToolChoice : undefined;
    if (forcedToolChoice && !supportedForcedToolChoice) {
        logModelOptionException(
            logger,
            modelName,
            model_options,
            ['tool_choice', 'required_tool_name'],
            'claude_forced_tool_choice',
        );
    }
    const disableManualThinkingForForcedTool = supportedForcedToolChoice !== undefined && thinking?.type === 'enabled';
    const toolChoice = !hasTools
        ? undefined
        : forcedToolChoice
          ? {
                ...(supportedForcedToolChoice ?? ({ type: 'auto' } as const)),
                disable_parallel_tool_use: model_options?.parallel_tool_calls === false,
            }
          : model_options?.tool_choice === 'none' || !hasRequestedTools
            ? ({ type: 'none' } as const)
            : model_options?.tool_choice === 'auto'
              ? ({ type: 'auto' } as const)
              : undefined;

    // Compatibility exception: preserve existing Claude sampling omissions and temperature-over-top_p precedence.
    logModelOptionException(
        logger,
        modelName,
        model_options,
        hasSamplingRestriction
            ? ['temperature', 'top_p', 'top_k']
            : model_options?.temperature != null
              ? ['top_p']
              : [],
        hasSamplingRestriction ? 'claude_sampling_restriction' : 'claude_sampling_precedence',
    );
    const payload: ClaudeMessageCreateParams = {
        messages: sanitizedMessages,
        system: sanitizedSystem,
        tools: sanitizedTools,
        tool_choice: toolChoice,
        temperature: hasSamplingRestriction ? undefined : model_options?.temperature,
        model: modelName,
        max_tokens: claudeMaxTokens(options),
        top_p: hasSamplingRestriction
            ? undefined
            : model_options?.temperature != null
              ? undefined
              : model_options?.top_p,
        top_k: hasSamplingRestriction ? undefined : model_options?.top_k,
        stop_sequences: model_options?.stop_sequence,
        // The beta config adds block_binding (sent with its beta header); the wire field is the same.
        thinking: disableManualThinkingForForcedTool
            ? { type: 'disabled' }
            : (thinking as MessageCreateParamsBase['thinking']),
        stream: true,
        ...(!disableManualThinkingForForcedTool &&
            (outputConfig || nativeFormat) && { output_config: { ...outputConfig, ...nativeFormat } }),
        // Compatibility exception: `standard` is the provider default and is left out rather than sent, because
        // the research-preview models reject any `speed` value without the fast mode beta.
        ...(fastMode && { speed: 'fast' as const }),
    };

    if (options.compact_conversation) {
        payload.compaction = claudeOnDemandCompaction(options.compact_conversation);
        betas.push(CLAUDE_ON_DEMAND_COMPACTION_BETA);
        // Compatibility exception: the API rejects `context_management` alongside an on-demand compaction, so the
        // explicit request to compact now wins over the threshold settings, which apply again on the next request.
        logModelOptionException(logger, modelName, options, ['compaction'], 'claude_on_demand_compaction');
    } else {
        const contextManagement = claudeCompactionContextManagement(options.compaction);
        if (contextManagement) {
            payload.context_management = contextManagement;
            betas.push(CLAUDE_COMPACTION_BETA);
        }
    }

    // One comma-separated header: Google Cloud reads only the first anthropic-beta header.
    const requestOptions: RequestOptions | undefined =
        betas.length > 0 ? { headers: { 'anthropic-beta': betas.join(',') } } : undefined;

    return { payload, requestOptions };
}

/**
 * Keep each tool-change system message between a user turn and the next assistant turn, as the API requires.
 * Orphan repair can drop the user turn a stored change followed, and an empty reply can leave a change before the
 * next user turn. Well-formed histories pass through unchanged.
 */
function placeSystemMessagesAfterUserTurns(messages: MessageParam[]): MessageParam[] {
    if (!messages.some((message) => message.role === 'system')) return messages;
    const result: MessageParam[] = [];
    let pending: MessageParam[] = [];
    const flush = () => {
        const merged = pending.length === 1 ? pending[0] : mergeToolChangeMessages(pending);
        pending = [];
        // Changes that cancel out leave nothing to announce.
        if (!merged || (Array.isArray(merged.content) && merged.content.length === 0)) return;
        if (result[result.length - 1]?.role !== 'user') result.push(claudeContinueTurn());
        result.push(merged);
    };
    for (const message of messages) {
        if (message.role === 'system') {
            pending.push(message);
        } else if (message.role === 'user') {
            result.push(message);
        } else {
            flush();
            result.push(message);
        }
    }
    flush();
    return result;
}

/**
 * One system message for several pending ones. Each stored change by reference was a real change when it was
 * made, so those changes to one tool alternate between addition and removal: an even number cancels out, an odd
 * number leaves the last one. A tool defined by value keeps its last definition, which may also redefine a tool
 * the model can already call, and a removal that follows it.
 */
function mergeToolChangeMessages(messages: MessageParam[]): MessageParam {
    const blocks = messages.flatMap((message) => (Array.isArray(message.content) ? message.content : []));
    const changes = new Map<string, { count: number; last: unknown; lastDefinition?: unknown }>();
    for (const block of blocks) {
        const name = claudeToolChangeName(block);
        if (!name) continue;
        const previous = changes.get(name);
        changes.set(name, {
            count: (previous?.count ?? 0) + 1,
            last: block,
            lastDefinition: isClaudeToolDefinitionBlock(block) ? block : previous?.lastDefinition,
        });
    }
    const kept = new Set<unknown>();
    for (const change of changes.values()) {
        if (change.lastDefinition) {
            kept.add(change.lastDefinition);
            kept.add(change.last);
        } else if (change.count % 2 === 1) {
            kept.add(change.last);
        }
    }
    const content = blocks.filter((block) => !isClaudeToolChangeBlock(block) || kept.has(block));
    return { role: 'system', content } as MessageParam;
}

// ============================================================================
// Streaming conversation builder (called after stream completes)
// ============================================================================

export function buildClaudeStreamingConversation(
    prompt: ClaudePrompt,
    result: unknown[],
    toolUse: unknown[] | undefined,
    options: ExecutionOptions,
    provider: string,
): ClaudePrompt {
    const completionResults = result as CompletionResult[];
    const text = completionResults
        .filter((r) => r.type === 'text')
        .map((r) => r.value as string)
        .join('');

    let conversation = prepareClaudeConversation(options, prompt, provider);

    if (text) {
        const assistantMsg: MessageParam = { role: 'assistant', content: text };
        conversation = updateClaudeConversation(conversation, { messages: [assistantMsg] });
    }

    if (toolUse && toolUse.length > 0) {
        const toolBlocks: ContentBlockParam[] = (toolUse as ToolUse[]).map((t) => ({
            type: 'tool_use' as const,
            id: t.id,
            name: t.tool_name,
            input: t.tool_input ?? {},
        }));
        const assistantToolMsg: MessageParam = { role: 'assistant', content: toolBlocks };
        conversation = updateClaudeConversation(conversation, { messages: [assistantToolMsg] });
    }

    conversation = incrementConversationTurn(conversation) as ClaudePrompt;
    const currentTurn = getConversationMeta(conversation).turnNumber;
    // When text trimming is requested, keep the agent's active working set (the
    // most recent messages — the file it just read/wrote, latest diagnostics)
    // fully intact, and aggressively shrink large text only in OLDER messages.
    // Clamp the effective cap so a lax caller value (e.g. 10000) still bites on
    // stale blocks; long agent conversations otherwise balloon context and
    // trigger frequent expensive checkpoints.
    const requestedTextMax = options.stripTextMaxTokens;
    // Sliding-window truncation rewrites one previously sent message whenever it
    // falls out of the recent-message window. That defeats Anthropic's exact
    // prefix cache and turns the growing conversation into a cache write on every
    // agent iteration. Cached Claude conversations are append-only between
    // semantic checkpoints; their model-facing tool results are already bounded
    // and artifact-backed at the Studio execution boundary.
    const preserveCachedTextPrefix = isClaudePromptCacheEnabled(options);
    const stripOptions = {
        keepForTurns: options.stripImagesAfterTurns ?? Infinity,
        currentTurn,
        textMaxTokens:
            requestedTextMax && !preserveCachedTextPrefix
                ? Math.min(requestedTextMax, OLD_MESSAGE_TEXT_MAX_TOKENS)
                : undefined,
        keepRecentMessages: requestedTextMax && !preserveCachedTextPrefix ? KEEP_RECENT_MESSAGES : undefined,
    };
    let processed = stripBase64ImagesFromConversation(conversation, stripOptions);
    processed = truncateLargeTextInConversation(processed, stripOptions);
    processed = stripHeartbeatsFromConversation(processed, {
        keepForTurns: claudeHeartbeatKeepTurns(options),
        currentTurn,
    });
    return processed as ClaudePrompt;
}

function finalizeClaudeConversation(
    conversation: ClaudePrompt,
    result: Message,
    options: ExecutionOptions,
    thread: ClaudeThreadRequest<ClaudeMessageCreateParams>,
): ClaudePrompt {
    const reply = createPromptFromResponse(result);
    // The reply as the next request sends it, recorded before the history rewrites below.
    const sentReply = sanitizeMessages(reply.messages);
    let completedConversation = updateClaudeConversation(conversation, reply);
    completedConversation = trimClaudeConversationToCompaction(completedConversation);
    completedConversation = incrementConversationTurn(completedConversation) as ClaudePrompt;
    // Models that keep earlier turns' thinking get it back unchanged, as Anthropic recommends; removing it rewrites
    // the history after the first removed block. Earlier models strip it themselves on the next plain user turn,
    // invalidating the cache from the first stripped block, so pruning it here confines that to the latest loop.
    if (!keepsClaudePriorTurnThinking(options.model)) {
        completedConversation = pruneClaudeThinking(completedConversation);
    }
    const currentTurn = getConversationMeta(completedConversation).turnNumber;
    const activeTurnStart = findClaudeActiveTurnStart(completedConversation);
    const protectedMessages = new Set(
        activeTurnStart >= 0 ? completedConversation.messages.slice(activeTurnStart) : [],
    );
    const preserveSubtree = (value: unknown): boolean => {
        if (!value || typeof value !== 'object') return false;
        if (protectedMessages.has(value as MessageParam)) return true;
        const type = (value as { type?: unknown }).type;
        // Compaction blocks go back verbatim: the API checks their summary and opaque fields.
        return type === 'thinking' || type === 'redacted_thinking' || isClaudeCompactionBlock(value);
    };
    const stripOpts = {
        keepForTurns: options.stripImagesAfterTurns ?? Infinity,
        currentTurn,
        // See buildClaudeStreamingConversation: cached histories must remain
        // byte-stable between checkpoints, so do not age-rewrite text blocks.
        textMaxTokens: isClaudePromptCacheEnabled(options) ? undefined : options.stripTextMaxTokens,
        preserveSubtree,
    };
    let processedConversation = stripBase64ImagesFromConversation(completedConversation, stripOpts);
    processedConversation = truncateLargeTextInConversation(processedConversation, stripOpts);
    processedConversation = stripHeartbeatsFromConversation(processedConversation, {
        keepForTurns: claudeHeartbeatKeepTurns(options),
        currentTurn,
        preserveSubtree,
    });
    return thread.record(processedConversation as ClaudePrompt, result, sentReply);
}

export function pruneClaudeThinking(conversation: ClaudePrompt): ClaudePrompt {
    const activeTurnStart = findClaudeActiveTurnStart(conversation);
    let latestAssistantIndex = -1;
    for (let index = conversation.messages.length - 1; index >= 0; index--) {
        const message = conversation.messages[index];
        if (message.role === 'assistant') {
            latestAssistantIndex = index;
            break;
        }
    }
    const preserveFrom = activeTurnStart >= 0 ? activeTurnStart : latestAssistantIndex;

    const messages = conversation.messages.map((message, index): MessageParam => {
        if (
            (latestAssistantIndex >= 0 && index >= preserveFrom && index <= latestAssistantIndex) ||
            message.role !== 'assistant' ||
            !Array.isArray(message.content)
        ) {
            return message;
        }
        const content = message.content.filter(
            (block) => block.type !== 'thinking' && block.type !== 'redacted_thinking',
        );
        return content.length === message.content.length ? message : { ...message, content };
    });
    return { ...conversation, messages };
}

export function findClaudeActiveTurnStart(conversation: ClaudePrompt): number {
    let activeAssistantIndex = -1;
    for (let index = conversation.messages.length - 1; index >= 0; index--) {
        const message = conversation.messages[index];
        if (message.role !== 'assistant') continue;
        if (Array.isArray(message.content) && message.content.some((block) => block.type === 'tool_use')) {
            activeAssistantIndex = index;
        }
        break;
    }
    if (activeAssistantIndex < 0) return -1;

    for (let index = activeAssistantIndex - 1; index >= 0; index--) {
        const message = conversation.messages[index];
        if (message.role !== 'user') continue;
        const isToolResult =
            Array.isArray(message.content) && message.content.some((block) => block.type === 'tool_result');
        if (!isToolResult) return index + 1;
    }
    return 0;
}

// ============================================================================
// Execution helpers (standalone, take a client parameter)
// ============================================================================

/** Append this turn's prompt and record its tool set (append-only tool changes, where supported). */
function prepareClaudeConversation(options: ExecutionOptions, prompt: ClaudePrompt, provider: string): ClaudePrompt {
    let conversation = updateClaudeConversation(options.conversation as ClaudePrompt | undefined, prompt);
    // Store the continuation turn getClaudePayload would add for a resumed run that ends with an assistant turn,
    // so the next request replays what this one sent and the reply's thinking stays valid.
    const lastTurn = conversation.messages.findLast((message) => message.role !== 'system');
    if (isClaudeVersionGTE(options.model, 4, 6) && lastTurn?.role === 'assistant') {
        conversation = { ...conversation, messages: [...conversation.messages, claudeContinueTurn()] };
    }
    return tracksClaudeToolChanges(options.model, provider, conversation)
        ? applyClaudeToolChanges(
              conversation,
              options.tools as Tool[] | undefined,
              usesClaudeInlineTools(options.model, provider, conversation),
              options.standby_tools as Tool[] | undefined,
          )
        : clearClaudeToolState(conversation);
}

type InputTransformations = BetaMessage['input_transformations'];

/**
 * Track the final `input_transformations` (only typed on beta events; present when the binding beta was sent).
 * `message_start` carries it, and the final `message_delta` replaces it after a server-side model fallback,
 * which the stable SDK accumulator drops, so both paths read it from the raw events.
 */
function trackInputTransformations(current: InputTransformations, event: RawMessageStreamEvent): InputTransformations {
    switch (event.type) {
        case 'message_start':
            return (event.message as Partial<Pick<BetaMessage, 'input_transformations'>>).input_transformations;
        case 'message_delta':
            return (
                (event as Partial<Pick<BetaRawMessageDeltaEvent, 'input_transformations'>>).input_transformations ??
                current
            );
        default:
            return current;
    }
}

/**
 * Execute a non-streaming Claude completion.
 * Works with the Anthropic, Vertex AI, Foundry, and Bedrock Mantle SDK clients.
 */
export async function executeClaudeCompletion(
    client: ClaudeMessagesClient,
    prompt: ClaudePrompt,
    options: ExecutionOptions,
    logger?: Logger,
    provider = 'anthropic',
    transportOptions?: Pick<RequestOptions, 'signal' | 'timeout' | 'headers'>,
    requestModel?: string,
    resultSchemaOptions?: ClaudeResultSchemaOptions,
): Promise<Completion> {
    const model_options = options.model_options as ClaudeBaseOptions | undefined;

    const conversation = prepareClaudeConversation(options, prompt, provider);

    const { payload, requestOptions } = getClaudePayload(
        options,
        conversation,
        provider,
        'execute',
        logger,
        resultSchemaOptions,
    );

    const thread = claudeThreadRequest(
        client,
        { ...payload, model: requestModel ?? payload.model },
        mergeRequestOptions(requestOptions, transportOptions),
        options,
        provider,
        logger,
    );
    // Thread errors are returned before the response starts, so a failed attempt is replaced as a whole.
    const { result, transformations } = await thread.send(async (attempt) => {
        const opened = await openClaudeStream(client, attempt.payload as MessageStreamParams, attempt.requestOptions);
        let transformations: InputTransformations;
        const compactionDeltas = new ClaudeCompactionDeltas();
        let responseId: string | undefined;
        for await (const event of eventsThenOutcome(opened)) {
            transformations = trackInputTransformations(transformations, event);
            compactionDeltas.track(event);
            if (event.type === 'message_start') responseId = event.message.id;
            // Checked on the event, so a stream that ends before message_stop still reports this failure.
            if (event.type === 'message_delta') {
                throwOnClaudeSchemaEnforcementFailure(logger, event.delta.stop_reason, {
                    provider,
                    model: options.model,
                    streaming: false,
                    response_id: responseId,
                });
            }
        }
        return { result: compactionDeltas.apply(await opened.stream.finalMessage()), transformations };
    });
    logClaudeTruncation(logger, result.stop_reason, { provider, model: options.model });
    logClaudeRefusal(logger, result.stop_reason, {
        provider,
        model: options.model,
        streaming: false,
        response_id: result.id,
        details: result.stop_details,
    });
    logClaudeInputTransformations(logger, transformations, { provider, model: options.model });

    const includeThoughts = model_options?.include_thoughts ?? false;
    // An on-demand compaction answers with its summary alone.
    const completionResults = options.compact_conversation
        ? claudeCompactionResults(result.content)
        : collectClaudeResults(result.content, includeThoughts);
    // A token limit or refusal can stop the response inside its last tool call, and the SDK still parses that call's
    // partial input into an object. Leave the trailing call out, as the streaming path does; the conversation keeps it.
    const lastBlock = result.content.at(-1);
    const toolBlocks =
        lastBlock?.type === 'tool_use' && CLAUDE_CUT_OFF_STOP_REASONS.has(result.stop_reason ?? '')
            ? result.content.slice(0, -1)
            : result.content;
    const tool_use = collectClaudeTools(toolBlocks);

    const processedConversation = finalizeClaudeConversation(conversation, result, options, thread);

    return {
        result: completionResults.length > 0 ? completionResults : [{ type: 'text', value: '' }],
        tool_use,
        token_usage: anthropicUsageToTokenUsage(result.usage),
        service_tier: claudeServiceTier(result.usage as AnthropicUsageLike),
        // Report Claude's own stop, as the streaming path does: a refusal or token limit can arrive after tool
        // calls have started, and callers must not mistake those calls for a completed `tool_use` turn.
        finish_reason: claudeFinishReason(result.stop_reason ?? undefined),
        conversation: processedConversation,
        ...(options.include_original_response ? { original_response: result } : {}),
    };
}

/**
 * Execute a streaming Claude completion.
 * Works with the Anthropic, Vertex AI, Foundry, and Bedrock Mantle SDK clients.
 */
export async function streamClaudeCompletion(
    client: ClaudeMessagesClient,
    prompt: ClaudePrompt,
    options: ExecutionOptions,
    logger?: Logger,
    provider = 'anthropic',
    transportOptions?: Pick<RequestOptions, 'signal' | 'timeout' | 'headers'>,
    requestModel?: string,
    resultSchemaOptions?: ClaudeResultSchemaOptions,
): Promise<DriverCompletionStream> {
    const model_options = options.model_options as ClaudeBaseOptions | undefined;
    const conversation = prepareClaudeConversation(options, prompt, provider);

    const { payload, requestOptions } = getClaudePayload(
        options,
        conversation,
        provider,
        'stream',
        logger,
        resultSchemaOptions,
    );
    const thread = claudeThreadRequest(
        client,
        { ...payload, model: requestModel ?? payload.model, stream: true },
        mergeRequestOptions(requestOptions, transportOptions),
        options,
        provider,
        logger,
    );
    const opened = await thread.send((attempt) => openClaudeThreadAttempt(client, attempt));
    const response_stream = opened.stream;

    let currentToolUse: { id: string; name: string; inputJson: string } | null = null;
    let pendingSpacing = false;
    let responseId: string | undefined;
    let transformations: InputTransformations;
    let startUsage: AnthropicUsageLike | undefined;
    let stopReasonReceived = false;
    const compactionDeltas = new ClaudeCompactionDeltas();

    const stream = asyncMap(eventsThenOutcome(opened), async (streamEvent: RawMessageStreamEvent) => {
        transformations = trackInputTransformations(transformations, streamEvent);
        compactionDeltas.track(streamEvent);
        switch (streamEvent.type) {
            case 'message_start':
                responseId = streamEvent.message.id;
                startUsage = streamEvent.message.usage as AnthropicUsageLike;
                return {
                    result: [{ type: 'text', value: '' }],
                    token_usage: anthropicUsageToTokenUsage(streamEvent.message.usage as AnthropicUsageLike),
                    service_tier: claudeServiceTier(streamEvent.message.usage as AnthropicUsageLike),
                } satisfies CompletionChunkObject;
            case 'message_delta':
                // Thrown at the stop reason, before the stream ends, so an interrupted stream cannot keep the output.
                throwOnClaudeSchemaEnforcementFailure(
                    logger,
                    streamEvent.delta.stop_reason,
                    { provider, model: options.model, streaming: true, response_id: responseId },
                    streamedClaudeUsage(startUsage, streamEvent.usage),
                );
                if (streamEvent.delta.stop_reason) stopReasonReceived = true;
                logClaudeTruncation(logger, streamEvent.delta.stop_reason, { provider, model: options.model });
                logClaudeRefusal(logger, streamEvent.delta.stop_reason, {
                    provider,
                    model: options.model,
                    streaming: true,
                    response_id: responseId,
                    details: streamEvent.delta.stop_details,
                });
                logClaudeInputTransformations(logger, transformations, { provider, model: options.model });
                return {
                    result: [{ type: 'text', value: '' }],
                    token_usage: streamedClaudeUsage(startUsage, streamEvent.usage),
                    finish_reason: claudeFinishReason(streamEvent.delta.stop_reason ?? undefined),
                } satisfies CompletionChunkObject;
            case 'content_block_start':
                // An on-demand compaction streams its block whole, here, and answers with its summary alone.
                if (options.compact_conversation && isClaudeCompactionBlock(streamEvent.content_block)) {
                    return {
                        result: claudeCompactionResults([streamEvent.content_block]),
                    } satisfies CompletionChunkObject;
                }
                if (streamEvent.content_block.type === 'tool_use') {
                    currentToolUse = {
                        id: streamEvent.content_block.id,
                        name: streamEvent.content_block.name,
                        inputJson: '',
                    };
                    return {
                        result: [],
                        tool_use: [
                            {
                                id: streamEvent.content_block.id,
                                tool_name: streamEvent.content_block.name,
                                tool_input: '',
                            },
                        ],
                    } satisfies CompletionChunkObject;
                }
                break;
            case 'content_block_delta':
                switch (streamEvent.delta.type) {
                    case 'text_delta': {
                        const prefix = pendingSpacing ? '\n\n' : '';
                        pendingSpacing = false;
                        return {
                            result: streamEvent.delta.text
                                ? [{ type: 'text', value: prefix + streamEvent.delta.text }]
                                : [],
                        } satisfies CompletionChunkObject;
                    }
                    case 'input_json_delta':
                        if (currentToolUse && streamEvent.delta.partial_json) {
                            return {
                                result: [],
                                tool_use: [
                                    {
                                        id: currentToolUse.id,
                                        tool_name: '',
                                        tool_input: streamEvent.delta.partial_json,
                                    },
                                ],
                            } satisfies CompletionChunkObject;
                        }
                        break;
                    case 'thinking_delta':
                        if (model_options?.include_thoughts) {
                            return {
                                result: streamEvent.delta.thinking
                                    ? [{ type: 'thoughts', value: streamEvent.delta.thinking }]
                                    : [],
                            } satisfies CompletionChunkObject;
                        }
                        break;
                    case 'signature_delta':
                        break;
                }
                break;
            case 'content_block_stop':
                if (currentToolUse) {
                    currentToolUse = null;
                    pendingSpacing = false;
                }
                break;
        }

        return { result: [] } satisfies CompletionChunkObject;
    });

    return {
        [Symbol.asyncIterator]: () => stream[Symbol.asyncIterator](),
        finalizeConversation: async () => {
            const finalMessage = compactionDeltas.apply(await response_stream.finalMessage());
            return finalizeClaudeConversation(conversation, finalMessage, options, thread);
        },
        // The Messages protocol reports the stop reason on the final `message_delta`, before `message_stop`.
        finishSignalReceived: () => stopReasonReceived,
    };
}

/**
 * Usage reported by the final `message_delta`: its output tokens, plus the request's full usage when it ran a
 * compaction, whose tokens the earlier `message_start` usage could not include. Stream usage is merged by taking
 * the largest prompt and result counts, so the full figures replace the earlier ones.
 */
function streamedClaudeUsage(
    startUsage: AnthropicUsageLike | undefined,
    deltaUsage: { output_tokens: number },
): ExecutionTokenUsage {
    const iterations = (deltaUsage as Pick<AnthropicUsageLike, 'iterations'>).iterations ?? startUsage?.iterations;
    if (!startUsage || claudeCompactionUsage(iterations).count === 0) return { result: deltaUsage.output_tokens };
    return anthropicUsageToTokenUsage({ ...startUsage, output_tokens: deltaUsage.output_tokens, iterations });
}

// ============================================================================
// Error handling
// ============================================================================

/**
 * Class names along an error's prototype chain. The platform SDKs (Bedrock, Vertex AI, Foundry) can resolve their
 * own copy of the Anthropic SDK, so its error classes are matched by name: `instanceof` fails across copies.
 */
function errorClassNames(error: unknown): Set<string> {
    const names = new Set<string>();
    let prototype = error && typeof error === 'object' ? Object.getPrototypeOf(error) : null;
    while (prototype && prototype !== Object.prototype) {
        const name = (prototype.constructor as { name?: unknown } | undefined)?.name;
        if (typeof name === 'string') names.add(name);
        prototype = Object.getPrototypeOf(prototype);
    }
    return names;
}

/**
 * A request the Messages API cannot express, such as audio, which no `ContentBlockParam` carries. It is raised while
 * the request is built, so it is never sent, and carries the answer the API gives such a request: a 400
 * `invalid_request_error`. {@link formatAnthropicLlumiverseError} classifies it as it would that response.
 */
export class ClaudeInvalidRequestError extends AnthropicError {
    readonly status = 400;
    readonly error: ErrorResponse & { error: InvalidRequestErrorObject };

    constructor(message: string) {
        super(message);
        this.name = 'ClaudeInvalidRequestError';
        this.error = { type: 'error', request_id: null, error: { type: 'invalid_request_error', message } };
    }
}

/**
 * A Claude response that stopped with `schema_enforcement_failed`: its output under structured outputs or strict tool
 * use did not match the schema. Anthropic's recovery steps are to discard the response, run none of its tool calls,
 * keep it out of the conversation and send the request again, so the driver returns no completion and raises this
 * instead, as a retryable error. On a message thread the next attempt has to start a new thread.
 * https://platform.claude.com/docs/en/build-with-claude/structured-outputs/output-that-never-matches
 */
export class ClaudeSchemaEnforcementError extends AnthropicError {
    readonly responseId: string | undefined;
    /** Read by the completion stream: the partial completion it keeps for usage gets no result. */
    readonly discardOutput = true;
    /** The response's final usage, from the event that carried the stop reason, for that partial completion. */
    readonly token_usage: ExecutionTokenUsage | undefined;

    constructor(responseId?: string, tokenUsage?: ExecutionTokenUsage) {
        super(
            `The output did not match its schema (stop reason schema_enforcement_failed${
                responseId ? `, response ${responseId}` : ''
            }); the response was discarded, send the request again`,
        );
        this.name = 'ClaudeSchemaEnforcementError';
        this.responseId = responseId;
        this.token_usage = tokenUsage;
    }
}

/**
 * Throw {@link ClaudeSchemaEnforcementError} when a stop reason says the response failed its schema, after logging
 * it: a schema the input can never satisfy fails every retry, and the log shows the repeats.
 */
function throwOnClaudeSchemaEnforcementFailure(
    logger: Logger | undefined,
    stopReason: string | null | undefined,
    context: { provider: string; model: string; streaming: boolean; response_id?: string },
    tokenUsage?: ExecutionTokenUsage,
): void {
    if (stopReason !== 'schema_enforcement_failed') return;
    logger?.warn(
        { ...context, finish_reason: stopReason },
        '[Claude] Output did not match its schema; the response is discarded and a retryable error raised',
    );
    throw new ClaudeSchemaEnforcementError(context.response_id, tokenUsage);
}

/** Whether an error comes from any copy of the Anthropic SDK. */
export function isAnthropicSdkError(error: unknown): error is AnthropicError {
    return error instanceof AnthropicError || errorClassNames(error).has('AnthropicError');
}

/** Whether an error is an Anthropic SDK API error (HTTP, connection, abort), from any copy of the SDK. */
export function isAnthropicApiError(error: unknown): error is APIError {
    if (error instanceof APIError) return true;
    const classes = errorClassNames(error);
    return classes.has('APIError') && classes.has('AnthropicError');
}

export function formatAnthropicLlumiverseError(error: unknown, context: LlumiverseErrorContext): LlumiverseError {
    if (error instanceof ClaudeStreamError) {
        return new LlumiverseError(
            `[${context.provider}] ${error.message}`,
            true,
            context,
            error,
            undefined,
            error.name,
        );
    }
    if (error instanceof ClaudeSchemaEnforcementError) {
        return new LlumiverseError(
            `[${context.provider}] ${error.message}`,
            true,
            context,
            error,
            undefined,
            error.name,
        );
    }
    if (error instanceof ClaudeInvalidRequestError) {
        const errorType = error.error.error.type;
        return new LlumiverseError(
            `[${context.provider}] ${errorType}: [${error.status}] ${error.message}`,
            isClaudeErrorRetryable(error, error.status, errorType),
            context,
            error,
            error.status,
            error.name,
        );
    }
    if (isAnthropicSdkError(error) && !isAnthropicApiError(error)) {
        // Client-side SDK error (e.g. "Streaming is required for operations that may take longer than 10 minutes").
        // These are structural/configuration errors that never succeed on retry, except the SDK's RetryableError,
        // which opts into one.
        const errorName = error.constructor?.name || 'AnthropicError';
        return new LlumiverseError(
            `[${context.provider}] ${error.message}`,
            isClaudeErrorRetryable(error, undefined, undefined) ?? false,
            context,
            error,
            undefined,
            errorName,
        );
    }
    if (!isAnthropicApiError(error)) {
        // Not an Anthropic error — rethrow for default handling
        throw error;
    }

    const apiError = error as APIError;
    const httpStatusCode = apiError.status;
    let message = apiError.message || String(error);
    let errorType: string | undefined;

    if (apiError.error && typeof apiError.error === 'object') {
        const nested = apiError.error as Record<string, unknown>;
        if (nested.error && typeof nested.error === 'object') {
            const innerError = nested.error as Record<string, unknown>;
            errorType = innerError.type as string | undefined;
            if (typeof innerError.message === 'string') {
                message = innerError.message;
            }
        }
    }

    let userMessage = message;
    if (httpStatusCode) userMessage = `[${httpStatusCode}] ${userMessage}`;
    if (errorType && errorType !== 'error') userMessage = `${errorType}: ${userMessage}`;
    if (apiError.requestID) userMessage += ` (Request ID: ${apiError.requestID})`;

    const retryable = isClaudeErrorRetryable(error, httpStatusCode, errorType, apiError.headers ?? undefined);
    const errorName = error.constructor?.name || 'AnthropicError';

    return new LlumiverseError(
        `[${context.provider}] ${userMessage}`,
        retryable,
        context,
        error,
        httpStatusCode,
        errorName,
    );
}

/**
 * Retryability of each error `type` the API documents, for an error event raised mid-stream, which carries no HTTP
 * status. Each follows the status the API sends that type with, and the SDK's retry rule for that status. The memory
 * tool's precondition and path errors depend on state the caller controls, so they stay unclassified.
 */
const claudeErrorTypeRetryable: Record<ErrorType, boolean | undefined> = {
    invalid_request_error: false, // 400
    authentication_error: false, // 401
    billing_error: false, // 402
    permission_error: false, // 403
    not_found_error: false, // 404
    conflict_error: true, // 409, which the SDK retries (lock timeouts)
    rate_limit_error: true, // 429
    api_error: true, // 500
    timeout_error: true, // 504
    overloaded_error: true, // 529
    memory_precondition_failed_error: undefined,
    memory_path_conflict_error: undefined,
};

export function isClaudeErrorRetryable(
    error: unknown,
    httpStatusCode: number | undefined,
    errorType: string | undefined,
    headers?: Headers | undefined,
): boolean | undefined {
    // Honour the server's explicit retry directive first (mirrors SDK shouldRetry logic).
    const shouldRetryHeader = headers?.get('x-should-retry');
    if (shouldRetryHeader === 'true') return true;
    if (shouldRetryHeader === 'false') return false;

    // Class names only count for Anthropic SDK errors; other SDKs reuse names such as APIError.
    const names = errorClassNames(error);
    const classes = names.has('AnthropicError') ? names : new Set<string>();

    if (classes.has('RetryableError')) return true;
    if (classes.has('APIUserAbortError')) return false;
    if (classes.has('RateLimitError')) return true;
    if (classes.has('InternalServerError')) return true;
    if (classes.has('APIConnectionTimeoutError')) return true;
    if (classes.has('BadRequestError')) return false;
    if (classes.has('AuthenticationError')) return false;
    if (classes.has('PermissionDeniedError')) return false;
    if (classes.has('NotFoundError')) return false;
    if (classes.has('ConflictError')) return true; // SDK retries 409 (lock timeouts)
    if (classes.has('UnprocessableEntityError')) return false;
    if (errorType === 'invalid_request_error') return false;
    // A mid-stream error event has a type but no HTTP status.
    if (httpStatusCode === undefined && errorType && Object.hasOwn(claudeErrorTypeRetryable, errorType)) {
        return claudeErrorTypeRetryable[errorType as ErrorType];
    }
    if (httpStatusCode !== undefined) {
        if (httpStatusCode === 429 || httpStatusCode === 408 || httpStatusCode === 529) return true;
        if (httpStatusCode >= 500 && httpStatusCode < 600) return true;
        if (httpStatusCode >= 400 && httpStatusCode < 500) return false;
    }
    if (classes.has('APIConnectionError') && !classes.has('APIConnectionTimeoutError')) return true;
    return undefined;
}
