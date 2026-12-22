import {
    type AIModel,
    type Completion,
    type CompletionChunkObject,
    type CompletionResult,
    type CompletionStream,
    type DriverCompletionStream,
    type EmbeddingResultItem,
    type EmbeddingsOptions,
    type EmbeddingsResult,
    type ExecutionOptions,
    type ExecutionResponse,
    formatOmittedAttachmentNote,
    getConversationMeta,
    incrementConversationTurn,
    isCompleteCutOffToolArguments,
    isCutOffFinishReason,
    isDedicatedInferenceModel,
    isDeepSeekVersionGte,
    isEmbeddingModel,
    isToolResultAttachmentSupported,
    type JSONObject,
    type JSONSchema,
    type Logger,
    ModelType,
    normalizeAttachmentMimeType,
    normalizeEmbeddingsOptions,
    OPENAI_DEFAULT_EMBEDDING_MODEL,
    type PromptOptions,
    PromptRole,
    type PromptSegment,
    Providers,
    ReplayedToolNames,
    readStreamAsBase64,
    setConversationMeta,
    stripBase64ImagesFromConversation,
    stripHeartbeatsFromConversation,
    type TextFallbackOptions,
    type ToolDefinition,
    type ToolUse,
    truncateLargeTextInConversation,
} from '@llumiverse/core';
import { transformSSEStream } from '@llumiverse/core/async';
import { FallbackCompletionStream } from '@llumiverse/core/driver';
import OpenAI from 'openai';
import type { OpenAIChatCompletionsDriverOptions, OpenAIChatCompletionsProtocolOptions } from '../driver-options.js';
import { assertChatCompletionsConversation } from '../shared/conversation-shape.js';
import { resolveModelListingMetadata } from '../shared/model-listing.js';
import { resolveOpenAIEffort } from '../shared/model-option-exceptions.js';
import {
    isOpenRouterEndpoint,
    resolveOpenRouterPromptCacheKey,
    resolveOpenRouterSessionId,
    toOpenRouterCacheControl,
} from '../shared/openrouter-cache.js';
import { logModelRefusal } from '../shared/refusal-log.js';
import {
    buildResultSchemaInstruction,
    isResultSchemaInstruction,
    mergeResultSchemaInstructions,
} from '../shared/result-schema-instruction.js';
import { createToolChoiceConfigurationError } from '../shared/tool-choice-error.js';
import { splitToolResultFiles, withAttachmentNotes } from '../shared/tool-result-attachments.js';
import { executeOpenAIAudioRequest, openAIAudioTask, openAIInputAudioPart } from './audio.js';
import { getOpenAIExtraBody, mergeOpenAIExtraBody } from './extra_body.js';
import { NON_OPENAI_ACCOUNT_OPTIONS, OpenAICompatibleDriverBase } from './openai_compatible.js';
import { formatOpenAISchema, limitedSchemaFormat } from './schema.js';
import { type ChatCompletionsUsage, mapOpenAIChatCompletionsUsage } from './usage.js';

export type { OpenAIChatCompletionsDriverOptions, OpenAIChatCompletionsProtocolOptions } from '../driver-options.js';

type OpenAIChatServiceTier = OpenAI.Chat.ChatCompletionCreateParams['service_tier'];

function asOpenAIChatServiceTier(serviceTier?: string): OpenAIChatServiceTier {
    // The public option deliberately accepts future provider values that may predate the installed SDK union.
    return serviceTier as OpenAIChatServiceTier;
}

export type OpenAIChatCompletionsTextPart = OpenAI.Chat.ChatCompletionContentPartText;
export type OpenAIChatCompletionsImageUrlPart = OpenAI.Chat.ChatCompletionContentPartImage;
export type OpenAIChatCompletionsContentPart =
    | OpenAIChatCompletionsTextPart
    | OpenAIChatCompletionsImageUrlPart
    | OpenAI.Chat.ChatCompletionContentPartInputAudio;
export type OpenAIChatCompletionsToolCall = OpenAI.Chat.ChatCompletionMessageFunctionToolCall;
export type OpenAIChatCompletionsToolDefinition = OpenAI.Chat.ChatCompletionTool;

export type OpenAIChatCompletionsMessage = {
    role: string;
    content?: string | null | OpenAIChatCompletionsContentPart[];
    /**
     * Required for tool role messages - references the tool_call.id from the assistant's message.
     * Per OpenAI API spec: https://platform.openai.com/docs/api-reference/chat/messages#message-role
     */
    tool_call_id?: string;
    /**
     * Tool calls from assistant messages - stored and sent back with tool results.
     */
    tool_calls?: OpenAIChatCompletionsToolCall[];
    /** Provider-native reasoning fields used by OpenAI-compatible APIs for replay. */
    reasoning_content?: string | null;
    reasoning?: string | null;
    /** Structured reasoning blocks (e.g. OpenRouter Anthropic thinking signatures / Gemini thought signatures). */
    reasoning_details?: unknown[];
    /**
     * Set on a user message that holds a tool result with images, written when a turn without tools turns tool
     * messages into text, so its images are still judged as tool-result attachments. Stored only: the request never
     * carries it.
     */
    tool_result_call_id?: string;
};

export type OpenAIChatCompletionsRequestMessage = {
    role: string;
    content?: string | null | OpenAIChatCompletionsContentPart[];
    tool_call_id?: string;
    tool_calls?: OpenAIChatCompletionsToolCall[];
    reasoning_content?: string | null;
    reasoning?: string | null;
    reasoning_details?: unknown[];
};

export type OpenAIChatCompletionsPayload = Omit<
    OpenAI.Chat.ChatCompletionCreateParams,
    'model' | 'messages' | 'stream' | 'tools'
> & {
    model: string;
    messages: OpenAIChatCompletionsRequestMessage[];
    stream: boolean;
    tools?: OpenAIChatCompletionsToolDefinition[];
    extra_body?: Record<string, unknown>;
};

type OpenAIChatCompletionsUsage = ChatCompletionsUsage;
type OpenAIChatCompletionsResponseMessage = Omit<
    Partial<OpenAI.Chat.ChatCompletionMessage>,
    'content' | 'tool_calls'
> & {
    role?: string;
    content?: string | null | OpenAIChatCompletionsContentPart[];
    reasoning_content?: string | null;
    reasoning?: string | null;
    reasoning_details?: unknown[];
    tool_calls?: OpenAI.Chat.ChatCompletionMessageToolCall[];
};
type OpenAIChatCompletionsResponseChoice = Omit<
    OpenAI.Chat.ChatCompletion.Choice,
    'message' | 'finish_reason' | 'logprobs'
> & {
    message: OpenAIChatCompletionsResponseMessage;
    finish_reason?: string | null;
    logprobs?: unknown;
};

export type OpenAIChatCompletionsResponse = Omit<OpenAI.Chat.ChatCompletion, 'choices' | 'usage'> & {
    choices: OpenAIChatCompletionsResponseChoice[];
    usage?: OpenAIChatCompletionsUsage;
};

type OpenAIChatCompletionsStreamChoiceDelta = {
    role?: string;
    content?: string | null | OpenAIChatCompletionsContentPart[];
    refusal?: OpenAI.Chat.ChatCompletionChunk.Choice.Delta['refusal'];
    reasoning_content?: string | null;
    reasoning?: string | null;
    reasoning_details?: unknown[];
    tool_calls?: Array<{
        index?: number;
        id?: string;
        type?: string;
        function?: {
            name?: string;
            arguments?: string;
        };
    }>;
};

type OpenAIChatCompletionsStreamChoice = Omit<
    OpenAI.Chat.ChatCompletionChunk.Choice,
    'delta' | 'finish_reason' | 'logprobs'
> & {
    delta: OpenAIChatCompletionsStreamChoiceDelta;
    finish_reason?: string | null;
    logprobs?: unknown;
};

export type OpenAIChatCompletionsStreamResponse = Omit<OpenAI.Chat.ChatCompletionChunk, 'choices' | 'usage'> & {
    choices: OpenAIChatCompletionsStreamChoice[];
    usage?: OpenAIChatCompletionsUsage | null;
};

export interface OpenAIChatCompletionsPrompt {
    messages: OpenAIChatCompletionsMessage[];
    /** Discriminator for drivers that share a `messages` array with other provider prompts. */
    _is_openai_chat_completions?: true;
}

const originalResponseSymbol = Symbol('openai-compatible-original-response');

type OpenAIChatCompletionsResponseWithOriginal = OpenAIChatCompletionsResponse & {
    [originalResponseSymbol]?: unknown;
};

export function preserveOpenAIChatCompletionsOriginalResponse(
    response: OpenAIChatCompletionsResponse,
    originalResponse: unknown,
): OpenAIChatCompletionsResponse {
    Object.defineProperty(response, originalResponseSymbol, { value: originalResponse });
    return response;
}

export function normalizeOpenAIChatCompletionsResponse(
    response: OpenAI.Chat.ChatCompletion,
): OpenAIChatCompletionsResponse {
    return {
        id: response.id,
        object: response.object,
        created: response.created,
        model: response.model,
        service_tier: response.service_tier,
        system_fingerprint: response.system_fingerprint,
        choices: response.choices.map((choice) => ({
            index: choice.index,
            finish_reason: choice.finish_reason,
            logprobs: choice.logprobs,
            message: {
                role: choice.message.role,
                content: choice.message.content,
                refusal: choice.message.refusal,
                reasoning_content: getOptionalString(choice.message, 'reasoning_content'),
                reasoning: getOptionalString(choice.message, 'reasoning'),
                reasoning_details: getOptionalArray(choice.message, 'reasoning_details'),
                tool_calls: choice.message.tool_calls?.flatMap((toolCall) =>
                    toolCall.type === 'function' ? [toolCall] : [],
                ),
            },
        })),
        usage: response.usage ?? undefined,
    };
}

export async function* normalizeOpenAIChatCompletionsStream(
    stream: AsyncIterable<OpenAI.Chat.ChatCompletionChunk>,
): AsyncIterable<OpenAIChatCompletionsStreamResponse> {
    for await (const chunk of stream) {
        yield {
            id: chunk.id,
            object: chunk.object,
            created: chunk.created,
            model: chunk.model,
            service_tier: chunk.service_tier,
            system_fingerprint: chunk.system_fingerprint,
            choices: chunk.choices.map((choice) => ({
                index: choice.index,
                finish_reason: choice.finish_reason,
                logprobs: choice.logprobs,
                delta: {
                    role: choice.delta.role,
                    content: choice.delta.content,
                    refusal: choice.delta.refusal,
                    reasoning_content: getOptionalString(choice.delta, 'reasoning_content'),
                    reasoning: getOptionalString(choice.delta, 'reasoning'),
                    reasoning_details: getOptionalArray(choice.delta, 'reasoning_details'),
                    tool_calls: choice.delta.tool_calls?.map((toolCall) => ({
                        index: toolCall.index,
                        id: toolCall.id,
                        type: toolCall.type,
                        function: toolCall.function,
                    })),
                },
            })),
            usage: chunk.usage ?? undefined,
        };
    }
}

function getOptionalString(value: object, key: string): string | null | undefined {
    if (!(key in value)) return undefined;
    const candidate = (value as Record<string, unknown>)[key];
    return typeof candidate === 'string' || candidate === null ? candidate : undefined;
}

function getOptionalArray(value: object, key: string): unknown[] | undefined {
    if (!(key in value)) return undefined;
    const candidate = (value as Record<string, unknown>)[key];
    return Array.isArray(candidate) && candidate.length > 0 ? candidate : undefined;
}

/**
 * Merge streaming `reasoning_details` deltas into a replayable assistant message array.
 * OpenRouter streams `reasoning.text` and `reasoning.summary` blocks incrementally by `index` (and optional `id`),
 * while `reasoning.encrypted` blocks carry opaque payloads that must never be string-concatenated.
 */
function mergeStreamingReasoningDetails(target: unknown[], incoming: unknown[]): void {
    for (const raw of incoming) {
        if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
            target.push(raw);
            continue;
        }
        const item = raw as Record<string, unknown>;
        const type = item.type;
        const index = typeof item.index === 'number' ? item.index : undefined;
        const id = typeof item.id === 'string' ? item.id : undefined;

        if (type === 'reasoning.text' || type === 'reasoning.summary') {
            const match = target.find((entry): entry is Record<string, unknown> => {
                if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) return false;
                const candidate = entry as Record<string, unknown>;
                if (candidate.type !== type) return false;
                if (index !== undefined && candidate.index !== index) return false;
                if (id !== undefined && typeof candidate.id === 'string' && candidate.id !== id) return false;
                return index !== undefined || (id !== undefined && candidate.id === id);
            });
            if (match) {
                if (type === 'reasoning.text') {
                    if (typeof item.text === 'string') {
                        match.text = typeof match.text === 'string' ? match.text + item.text : item.text;
                    }
                    if (typeof item.signature === 'string' && item.signature) {
                        if (!match.signature) {
                            match.signature = item.signature;
                        } else if (match.signature !== item.signature) {
                            match.signature = `${String(match.signature)}${item.signature}`;
                        }
                    }
                } else if (typeof item.summary === 'string') {
                    match.summary = typeof match.summary === 'string' ? match.summary + item.summary : item.summary;
                }
                if (id !== undefined && !match.id) match.id = id;
                if (item.format !== undefined && match.format == null) match.format = item.format;
                continue;
            }
        } else if (type === 'reasoning.encrypted') {
            const duplicate = target.some((entry) => {
                if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) return false;
                const candidate = entry as Record<string, unknown>;
                return (
                    candidate.type === 'reasoning.encrypted' &&
                    candidate.index === item.index &&
                    candidate.id === item.id &&
                    candidate.data === item.data
                );
            });
            if (duplicate) continue;
        }
        target.push({ ...item });
    }
}

type StreamChunk = string | Uint8Array;
type ReadableAsyncStream = AsyncIterable<StreamChunk>;
type StreamingOpenAIToolUse = ToolUse<unknown> & { _actual_id?: string };

async function streamToString(stream: ReadableAsyncStream): Promise<string> {
    const chunks: Buffer[] = [];
    for await (const chunk of stream) {
        chunks.push(Buffer.from(chunk));
    }
    return Buffer.concat(chunks).toString('utf-8');
}

export function updateOpenAIChatCompletionsConversation(
    conversation: OpenAIChatCompletionsPrompt | OpenAIChatCompletionsMessage[] | undefined | null,
    prompt: OpenAIChatCompletionsPrompt,
): OpenAIChatCompletionsPrompt {
    return {
        _is_openai_chat_completions: true,
        messages: [...storedOpenAIChatCompletionsMessages(conversation), ...(prompt.messages || [])],
    };
}

function storedOpenAIChatCompletionsMessages(
    conversation: OpenAIChatCompletionsPrompt | OpenAIChatCompletionsMessage[] | undefined | null,
): OpenAIChatCompletionsMessage[] {
    // TODO: Remove legacy array-shaped conversation compatibility after 2026-08-14,
    // once all resumable conversations written before the native container migration have expired.
    return Array.isArray(conversation) ? conversation : (conversation?.messages ?? []);
}

/** The schema copy a Chat Completions prompt carries as a system message, if this message is one. */
function chatResultSchemaInstructionText(message: OpenAIChatCompletionsMessage): string | undefined {
    return message.role === 'system' && isResultSchemaInstruction(message.content) ? message.content : undefined;
}

/**
 * Merges a new prompt into the stored conversation for a request. Unlike
 * {@link updateOpenAIChatCompletionsConversation}, a schema copy is not stored again on every turn.
 */
function mergeOpenAIChatCompletionsPrompt(
    conversation: OpenAIChatCompletionsPrompt | OpenAIChatCompletionsMessage[] | undefined | null,
    prompt: OpenAIChatCompletionsPrompt,
    logger?: Logger,
): OpenAIChatCompletionsPrompt {
    return {
        _is_openai_chat_completions: true,
        messages: mergeResultSchemaInstructions(
            storedOpenAIChatCompletionsMessages(conversation),
            prompt.messages || [],
            chatResultSchemaInstructionText,
            logger,
        ),
    };
}

export function prepareOpenAIChatCompletionsConversation(
    conversation: OpenAIChatCompletionsPrompt,
    options: Pick<ExecutionOptions, 'tools'> & Partial<Pick<ExecutionOptions, 'model'>>,
): OpenAIChatCompletionsPrompt {
    let messages = fixOrphanedOpenAIChatCompletionsToolResults(
        fixOrphanedOpenAIChatCompletionsToolUse(conversation.messages),
    );
    messages = prepareOpenAIChatCompletionsReasoning(messages, options.model);
    if (!options.tools || options.tools.length === 0) {
        messages = convertOpenAIChatCompletionsToolMessagesToText(messages);
    }
    return { ...conversation, messages };
}

type OpenAIChatReasoningReplayPolicy = 'none' | 'omit' | 'active_tool_turn' | 'full_tool_history';

function getOpenAIChatReasoningReplayPolicy(model: string | undefined): OpenAIChatReasoningReplayPolicy {
    const modelId = model?.toLowerCase() ?? '';
    if (/deepseek-(?:r1|reasoner)|deepseek\.r1/.test(modelId)) return 'omit';
    if (isDeepSeekVersionGte(modelId, 4, 0)) return 'full_tool_history';
    if (/deepseek-v3\.2(?:-|$)/.test(modelId)) return 'active_tool_turn';
    return 'none';
}

function withoutOpenAIChatReasoning(message: OpenAIChatCompletionsMessage): OpenAIChatCompletionsMessage {
    if (
        message.reasoning_content === undefined &&
        message.reasoning === undefined &&
        message.reasoning_details === undefined
    ) {
        return message;
    }
    const {
        reasoning_content: _reasoningContent,
        reasoning: _reasoning,
        reasoning_details: _reasoningDetails,
        ...rest
    } = message;
    return rest;
}

function prepareOpenAIChatCompletionsReasoning(
    messages: OpenAIChatCompletionsMessage[],
    model: string | undefined,
): OpenAIChatCompletionsMessage[] {
    const policy = getOpenAIChatReasoningReplayPolicy(model);
    if (policy === 'omit') return messages.map(withoutOpenAIChatReasoning);
    if (policy !== 'active_tool_turn') return messages;

    let currentTurnStart = -1;
    for (let index = messages.length - 1; index >= 0; index--) {
        if (messages[index].role === 'user') {
            currentTurnStart = index;
            break;
        }
    }
    if (currentTurnStart <= 0) return messages;
    return messages.map((message, index) => (index < currentTurnStart ? withoutOpenAIChatReasoning(message) : message));
}

export function parseOpenAIChatCompletionsToolCalls(
    toolCalls: OpenAIChatCompletionsResponseChoice['message']['tool_calls'],
): ToolUse[] | undefined {
    if (!toolCalls || toolCalls.length === 0) {
        return undefined;
    }
    const functionCalls = toolCalls.filter(
        (toolCall): toolCall is OpenAI.Chat.ChatCompletionMessageFunctionToolCall => toolCall.type === 'function',
    );
    if (functionCalls.length === 0) {
        return undefined;
    }
    return functionCalls.map((tc) => ({
        id: tc.id ?? '',
        tool_name: tc.function?.name ?? '',
        tool_input: safeJsonParse(tc.function?.arguments),
    }));
}

function safeJsonParse(value: string | undefined): JSONObject {
    if (typeof value !== 'string') {
        return {};
    }
    try {
        const parsed = JSON.parse(value) as unknown;
        return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as JSONObject) : {};
    } catch {
        return {};
    }
}

function normalizeOpenAIChatCompletionsFinishReason(
    reason: string | null | undefined,
    hasToolUse: boolean = false,
): string | undefined {
    // A provider may include a partial tool-call delta on the token-limit or content-filter chunk. Preserve
    // the stop so core drops the incomplete call instead of classifying it as malformed JSON.
    if (reason === 'length' || reason === 'content_filter') return reason;
    if (hasToolUse || reason === 'tool_calls' || reason === 'function_call') {
        return 'tool_use';
    }
    return reason || undefined;
}

function toolCallInterruptedMessage(id: string, toolName: string): OpenAIChatCompletionsMessage {
    return {
        role: 'tool',
        tool_call_id: id,
        content: `[Tool interrupted: The user stopped the operation before "${toolName}" could execute.]`,
    };
}

/**
 * Chat Completions requires every assistant tool call to be followed by a tool
 * response. If a run is stopped mid-tool-execution, synthesize a result so the
 * next request can continue instead of failing provider-side validation.
 */
export function fixOrphanedOpenAIChatCompletionsToolUse(
    messages: OpenAIChatCompletionsMessage[],
): OpenAIChatCompletionsMessage[] {
    if (messages.length < 2) return messages;

    const toolResultIds = new Set<string>();
    for (const message of messages) {
        if (message.role === 'tool' && message.tool_call_id) {
            toolResultIds.add(message.tool_call_id);
        }
    }

    const result: OpenAIChatCompletionsMessage[] = [];
    const pendingCalls = new Map<string, string>();

    for (const message of messages) {
        if (message.tool_calls && message.tool_calls.length > 0) {
            for (const toolCall of message.tool_calls) {
                if (toolCall.id && !toolResultIds.has(toolCall.id)) {
                    pendingCalls.set(toolCall.id, toolCall.function?.name ?? 'unknown');
                }
            }
            result.push(message);
            continue;
        }

        if (message.role === 'tool') {
            result.push(message);
            continue;
        }

        if (pendingCalls.size > 0) {
            for (const [callId, toolName] of pendingCalls) {
                result.push(toolCallInterruptedMessage(callId, toolName));
            }
            pendingCalls.clear();
        }
        result.push(message);
    }

    if (pendingCalls.size > 0) {
        for (const [callId, toolName] of pendingCalls) {
            result.push(toolCallInterruptedMessage(callId, toolName));
        }
    }

    return result;
}

/**
 * Drop tool result messages whose matching assistant tool call is no longer in
 * the conversation, usually after compaction/trimming removed the tool-call turn.
 */
export function fixOrphanedOpenAIChatCompletionsToolResults(
    messages: OpenAIChatCompletionsMessage[],
): OpenAIChatCompletionsMessage[] {
    if (messages.length === 0) return messages;

    const toolCallIds = new Set<string>();
    for (const message of messages) {
        for (const toolCall of message.tool_calls ?? []) {
            if (toolCall.id) {
                toolCallIds.add(toolCall.id);
            }
        }
    }

    return messages.filter((message) => {
        if (message.role !== 'tool') return true;
        return !!message.tool_call_id && toolCallIds.has(message.tool_call_id);
    });
}

export function convertOpenAIChatCompletionsToolMessagesToText(
    messages: OpenAIChatCompletionsMessage[],
): OpenAIChatCompletionsMessage[] {
    const hasToolMessages = messages.some((message) => message.role === 'tool' || !!message.tool_calls?.length);
    if (!hasToolMessages) return messages;

    return messages.map((message) => {
        if (message.tool_calls && message.tool_calls.length > 0) {
            const textParts: string[] = [];
            const contentText = extractOpenAIChatCompletionsContentText(message.content);
            if (contentText.trim()) {
                textParts.push(contentText);
            }
            for (const toolCall of message.tool_calls) {
                const args = toolCall.function?.arguments ?? '';
                textParts.push(`[Tool call: ${toolCall.function?.name ?? 'unknown'}(${truncateToolText(args)})]`);
            }
            return { role: message.role, content: textParts.join('\n') || null };
        }

        if (message.role === 'tool') {
            if (Array.isArray(message.content) && message.content.some((part) => part.type === 'image_url')) {
                return {
                    role: 'user',
                    content: [{ type: 'text', text: `Tool result ${message.tool_call_id}:` }, ...message.content],
                    tool_result_call_id: message.tool_call_id,
                };
            }
            const output = extractOpenAIChatCompletionsContentText(message.content) || 'No output';
            return { role: 'user', content: `[Tool result: ${truncateToolText(output)}]` };
        }

        return message;
    });
}

function truncateToolText(value: string): string {
    return value.length > 500 ? `${value.substring(0, 500)}...` : value;
}

export function stripOpenAIChatCompletionsThinkBlocks(value: string): string {
    return value.replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, '').trim();
}

export function extractOpenAIChatCompletionsResults(
    source:
        | Pick<OpenAIChatCompletionsResponseChoice['message'], 'content' | 'reasoning_content' | 'reasoning'>
        | Pick<OpenAIChatCompletionsStreamChoiceDelta, 'content' | 'reasoning_content' | 'reasoning'>
        | undefined,
    includeThoughts = true,
): CompletionResult[] {
    if (!source) return [];

    const results = splitOpenAIChatCompletionsThinkBlocks(
        extractOpenAIChatCompletionsContentText(source.content),
        includeThoughts,
    );
    const reasoning = extractOpenAIChatCompletionsReasoningText(source);
    if (includeThoughts && reasoning) {
        results.unshift({ type: 'thoughts', value: reasoning });
    }
    return results;
}

export function splitOpenAIChatCompletionsThinkBlocks(value: string, includeThoughts = true): CompletionResult[] {
    const results: CompletionResult[] = [];
    const pattern = /<think\b[^>]*>([\s\S]*?)(?:<\/think>|$)/gi;
    let offset = 0;
    for (const match of value.matchAll(pattern)) {
        const index = match.index ?? 0;
        if (index > offset) {
            const text = value.slice(offset, index).trim();
            if (text) results.push({ type: 'text', value: text });
        }
        if (includeThoughts && match[1]) {
            results.push({ type: 'thoughts', value: match[1] });
        }
        offset = index + match[0].length;
    }
    if (offset < value.length) {
        const text = value.slice(offset).trim();
        if (text) results.push({ type: 'text', value: text });
    }
    return results;
}

/**
 * Splits streamed Chat Completions content into `text` and `thoughts` results, moving `<think>...</think>` blocks that
 * a model writes inline into `thoughts`.
 *
 * Whitespace rules. They are deliberate, each one fixes a provider quirk, and changing one can break another, so read
 * all of them and run the streaming tests in `openai_chat_completions.test.ts` before touching them:
 *
 * 1. Whitespace before the answer starts is dropped. Models emit `"\n"`, `"\n\n"` or `" "` deltas before the first
 *    word, or before an inline `<think>` block; dropping them keeps the answer from starting with blank lines and
 *    keeps whitespace-only `text` results out of the stream.
 * 2. Text right before an inline `<think>` loses its trailing whitespace (`trimEnd()` in {@link push}), and the first
 *    text after `</think>` loses its leading whitespace (`trimNextTextStart`). Models separate the block from the answer
 *    with newlines that are not part of the answer.
 * 3. Once text has been emitted, a whitespace-only delta is kept. Some servers (seen with a local server running a
 *    GGUF model) stream the space before a number as a delta of its own: `" returned"`, `" "`, `"100"`. Dropping it
 *    produced `"returned100"`. Do not reintroduce a blanket `!value.trim()` check.
 * 4. `thoughts` are never trimmed: reasoning text is passed through exactly as streamed.
 *
 * Known gaps, left as they are because no provider has needed them yet:
 * - Rule 1 drops only deltas that are entirely whitespace. A first delta such as `"\nHello"` keeps its leading
 *   newline.
 * - Trailing whitespace at the end of the answer is kept, while the non-streaming path
 *   ({@link splitOpenAIChatCompletionsThinkBlocks}) trims every text segment. A streamed and a non-streamed answer
 *   to the same prompt can therefore differ in surrounding whitespace.
 */
class OpenAIThinkStreamProjector {
    private buffer = '';
    private inThoughts = false;
    private trimNextTextStart = false;
    private emittedText = false;

    push(value: string, final = false): CompletionResult[] {
        this.buffer += value;
        const results: CompletionResult[] = [];

        while (this.buffer) {
            if (this.inThoughts) {
                const closeIndex = this.buffer.toLowerCase().indexOf('</think>');
                if (closeIndex >= 0) {
                    this.append(results, 'thoughts', this.buffer.slice(0, closeIndex));
                    this.buffer = this.buffer.slice(closeIndex + '</think>'.length);
                    this.inThoughts = false;
                    this.trimNextTextStart = true;
                    continue;
                }
                if (final) {
                    this.append(results, 'thoughts', this.buffer);
                    this.buffer = '';
                    break;
                }
                const retained = this.partialTagSuffixLength('</think>');
                this.append(results, 'thoughts', this.buffer.slice(0, this.buffer.length - retained));
                this.buffer = this.buffer.slice(this.buffer.length - retained);
                break;
            }

            const open = /<think\b[^>]*>/i.exec(this.buffer);
            if (open?.index !== undefined) {
                this.append(results, 'text', this.buffer.slice(0, open.index).trimEnd());
                this.buffer = this.buffer.slice(open.index + open[0].length);
                this.inThoughts = true;
                continue;
            }
            if (final) {
                this.append(results, 'text', this.buffer);
                this.buffer = '';
                break;
            }

            const lower = this.buffer.toLowerCase();
            const lastOpen = lower.lastIndexOf('<');
            const candidate = lastOpen >= 0 ? lower.slice(lastOpen) : '';
            const retainCandidate =
                candidate.length > 0 &&
                ('<think'.startsWith(candidate) || (candidate.startsWith('<think') && !candidate.includes('>')));
            const retained = retainCandidate ? candidate.length : 0;
            this.append(results, 'text', this.buffer.slice(0, this.buffer.length - retained));
            this.buffer = this.buffer.slice(this.buffer.length - retained);
            break;
        }

        return results;
    }

    private partialTagSuffixLength(tag: string): number {
        const lower = this.buffer.toLowerCase();
        for (let length = Math.min(lower.length, tag.length - 1); length > 0; length--) {
            if (tag.startsWith(lower.slice(-length))) return length;
        }
        return 0;
    }

    private append(results: CompletionResult[], type: 'text' | 'thoughts', value: string): void {
        if (type === 'text' && this.trimNextTextStart) {
            value = value.trimStart();
            if (value) this.trimNextTextStart = false;
        }
        // Rules 1 and 3 in the class comment: whitespace-only text is dropped only until the answer has started.
        if (type === 'text' && !this.emittedText && !value.trim()) return;
        if (!value) return;
        results.push({ type, value });
        if (type === 'text') this.emittedText = true;
    }
}

export function extractOpenAIChatCompletionsReasoningText(
    source:
        | Pick<OpenAIChatCompletionsResponseChoice['message'], 'reasoning_content' | 'reasoning'>
        | Pick<OpenAIChatCompletionsStreamChoiceDelta, 'reasoning_content' | 'reasoning'>
        | undefined,
): string {
    if (!source) return '';
    const value = source.reasoning_content ?? source.reasoning;
    return typeof value === 'string' ? value : '';
}

export function extractOpenAIChatCompletionsContentText(
    content: string | null | OpenAIChatCompletionsContentPart[] | undefined,
): string {
    if (typeof content === 'string') return content;
    if (!Array.isArray(content)) return '';

    return content
        .filter((part): part is OpenAIChatCompletionsTextPart => part.type === 'text' && typeof part.text === 'string')
        .map((part) => part.text)
        .join('\n');
}

export function convertToolsToOpenAIChatCompletionsFormat(
    tools: ToolDefinition[] | undefined,
    mode: OpenAIChatCompletionsProtocolOptions['toolSchemaMode'] = 'openai_strict',
): OpenAIChatCompletionsToolDefinition[] | undefined {
    if (!tools || tools.length === 0) {
        return undefined;
    }

    return tools.map((tool) => {
        let parameters: JSONSchema | undefined;
        let strict: boolean | undefined;
        if (tool.input_schema) {
            if (mode === 'compatible') {
                parameters = limitedSchemaFormat(tool.input_schema as JSONSchema);
            } else {
                // Reuse the same schema normalization as the OpenAI Responses path:
                // strict mode when possible, limited non-strict schema otherwise.
                const formattedSchema = formatOpenAISchema(tool.input_schema as JSONSchema);
                parameters = formattedSchema.schema;
                strict = formattedSchema.strict;
            }
        }

        return {
            type: 'function',
            function: {
                name: tool.name,
                description: tool.description,
                parameters: parameters ?? {},
                ...(strict !== undefined ? { strict } : {}),
            },
        };
    });
}

/**
 * Give every replayed assistant tool call a name Chat Completions accepts (`[a-zA-Z0-9_-]{1,64}`), without
 * touching the caller's messages. Tool results pair by tool_call_id and carry no name.
 */
export function sanitizeChatCompletionsToolCallNames<T extends { tool_calls?: OpenAIChatCompletionsToolCall[] }>(
    messages: T[],
    names: ReplayedToolNames,
): T[] {
    return messages.map((message) => {
        if (!message.tool_calls?.length) return message;
        return {
            ...message,
            tool_calls: message.tool_calls.map((call) => {
                const name = names.safe(call.function?.name);
                return name === call.function?.name ? call : { ...call, function: { ...call.function, name } };
            }),
        };
    });
}

/**
 * The messages as the request sends them.
 *
 * Compatibility exception: a replayed call to an undeclared tool whose name the provider rejects (empty,
 * `multi_tool_use.parallel`, dotted) would fail every later turn with a 400, such as
 * `Invalid 'messages[4].tool_calls[1].function.name': empty string`, so the request carries a safe name.
 * The stored conversation keeps the emitted name.
 */
function replayableChatMessages(
    messages: OpenAIChatCompletionsMessage[],
    options: ExecutionOptions,
    provider: string,
    logger: Logger | undefined,
    attachmentModel: string = options.model,
): OpenAIChatCompletionsRequestMessage[] {
    const names = new ReplayedToolNames(options.tools);
    const stored = new Set(storedOpenAIChatCompletionsMessages(options.conversation as OpenAIChatCompletionsPrompt));
    const readable = omitUnreadableToolImages(messages, stored, attachmentModel, provider, logger);
    const converted = sanitizeChatCompletionsToolCallNames(convertToOpenAIChatCompletionsMessages(readable), names);
    names.logRewrites(logger, { provider, model: options.model });
    return converted;
}

/**
 * A copy of `messages` in which each tool-result image keeps its place only if the model can read it, with a note in
 * place of each other one. A tool-result image is an image part of a tool message, or of the user message a turn
 * without tools wrote in its place ({@link OpenAIChatCompletionsMessage.tool_result_call_id}): the origin is recorded,
 * never read from a caption, so a user's own image is never taken for one. New
 * tool results are filtered when the prompt is built; this covers the stored conversation, whose tool results were
 * filtered for the model of the turn that added them, so switching a conversation to a text-only model (gpt-oss, for
 * example) would otherwise replay its images on every turn. Only the request copy changes. Exception to "preserve
 * supplied input", logged with the type only.
 */
function omitUnreadableToolImages(
    messages: OpenAIChatCompletionsMessage[],
    stored: ReadonlySet<OpenAIChatCompletionsMessage>,
    model: string,
    provider: string,
    logger: Logger | undefined,
): OpenAIChatCompletionsMessage[] {
    let omitted = 0;
    const result = messages.map((message, index) => {
        const fromTool =
            message.role === 'tool' ||
            message.tool_result_call_id !== undefined ||
            (stored.has(message) && isUnmarkedFlattenedToolResult(messages, index));
        if (!fromTool || !Array.isArray(message.content)) return message;
        let changed = false;
        const content = message.content.map((part): OpenAIChatCompletionsContentPart => {
            if (part.type !== 'image_url') return part;
            const mimeType = /^data:([^;,]*)/i.exec(part.image_url.url)?.[1];
            if (mimeType === undefined || isToolResultAttachmentSupported('openai_chat', mimeType, model, provider)) {
                return part;
            }
            changed = true;
            omitted++;
            return { type: 'text', text: formatOmittedAttachmentNote({ name: 'image', mime_type: mimeType }, model) };
        });
        return changed ? { ...message, content } : message;
    });
    if (omitted > 0) {
        logger?.warn(
            { model, provider, omitted_images: omitted },
            '[llumiverse] Replayed tool result images the model cannot read were replaced with a note',
        );
    }
    return result;
}

/** The caption a turn without tools puts before the parts of a tool result with images. */
const FLATTENED_TOOL_RESULT_CAPTION = /^Tool result \S+:$/;

/**
 * A turn without tools wrote each tool call as `[Tool call: name(args)]`, one after another on new lines after the
 * message's own text, with the arguments as the model sent them: newlines kept, malformed JSON included, cut to 500
 * characters plus `...`.
 */
const FLATTENED_TOOL_CALL_START = '[Tool call: ';
const FLATTENED_TOOL_CALL_END = ')]';

/**
 * A tool result with images that a turn without tools turned into a user message before
 * {@link OpenAIChatCompletionsMessage.tool_result_call_id} was recorded. Such a history keeps no other trace of its
 * origin, so the whole shape that turn wrote is required, not a caption alone: the message starts with the
 * `Tool result <id>:` caption, and goes back, over the other tool results of its call, to an assistant message that
 * ends with its tool calls written as `[Tool call: name(args)]`, each starting a line. Callers apply it to stored
 * messages only: that shape is never written any more, so a message of the new prompt (a user's upload) is never one.
 */
function isUnmarkedFlattenedToolResult(messages: OpenAIChatCompletionsMessage[], index: number): boolean {
    if (!isFlattenedToolResultWithImages(messages[index])) return false;
    for (let i = index - 1; i >= 0; i--) {
        const previous = messages[i];
        if (previous.role === 'assistant') {
            return (
                !previous.tool_calls?.length &&
                typeof previous.content === 'string' &&
                endsWithFlattenedToolCalls(previous.content)
            );
        }
        const textResult = typeof previous.content === 'string' && previous.content.startsWith('[Tool result: ');
        if (previous.role !== 'user' || !(textResult || isFlattenedToolResultWithImages(previous))) return false;
    }
    return false;
}

/** Text that, from the first line starting with `[Tool call: ` to its end, holds only tool calls written as text. */
function endsWithFlattenedToolCalls(text: string): boolean {
    if (text.startsWith(FLATTENED_TOOL_CALL_START)) return isFlattenedToolCallSequence(text, 0);
    const line = text.indexOf(`\n${FLATTENED_TOOL_CALL_START}`);
    return line >= 0 && isFlattenedToolCallSequence(text, line + 1);
}

/**
 * Whether `text` holds, from `position` to its end, only `[Tool call: name(args)]` entries joined by newlines. A call
 * ends at the first `)]` after its name, so the arguments can be anything but that, malformed JSON and newlines
 * included; what follows must be the next call or the end. Prose after a quoted call is neither, so it never passes.
 * Arguments that contain `)]` are not recognised, and their images are sent as before.
 */
function isFlattenedToolCallSequence(text: string, position: number): boolean {
    let cursor = position;
    while (true) {
        if (!text.startsWith(FLATTENED_TOOL_CALL_START, cursor)) return false;
        const open = text.indexOf('(', cursor + FLATTENED_TOOL_CALL_START.length);
        if (open < 0 || text.slice(cursor, open).includes('\n')) return false;
        const end = text.indexOf(FLATTENED_TOOL_CALL_END, open + 1);
        if (end < 0) return false;
        const next = end + FLATTENED_TOOL_CALL_END.length;
        if (next === text.length) return true;
        if (text[next] !== '\n') return false;
        cursor = next + 1;
    }
}

function isFlattenedToolResultWithImages(message: OpenAIChatCompletionsMessage): boolean {
    if (message.role !== 'user' || !Array.isArray(message.content)) return false;
    const [caption, ...parts] = message.content;
    return (
        caption?.type === 'text' &&
        FLATTENED_TOOL_RESULT_CAPTION.test(caption.text) &&
        parts.some((part) => part.type === 'image_url')
    );
}

export function convertToOpenAIChatCompletionsMessages(
    messages: OpenAIChatCompletionsMessage[],
): OpenAIChatCompletionsRequestMessage[] {
    const converted: OpenAIChatCompletionsRequestMessage[] = [];
    let attachments: OpenAIChatCompletionsContentPart[] = [];
    const flushAttachments = () => {
        if (attachments.length === 0) return;
        converted.push({ role: 'user', content: attachments });
        attachments = [];
    };
    for (const msg of messages) {
        // Complete all parallel tool results before adding ordinary user content.
        if (msg.role !== 'tool') flushAttachments();
        const result: OpenAIChatCompletionsRequestMessage = {
            role: msg.role,
        };

        if (msg.tool_calls && msg.tool_calls.length > 0) {
            result.tool_calls = msg.tool_calls;
        }
        if (msg.reasoning_content !== undefined) {
            result.reasoning_content = msg.reasoning_content;
        }
        if (msg.reasoning !== undefined) {
            result.reasoning = msg.reasoning;
        }
        if (msg.reasoning_details?.length) {
            result.reasoning_details = msg.reasoning_details;
        }

        if (msg.content === null) {
            result.content = null;
        } else if (typeof msg.content === 'string') {
            // Empty string is rejected by several OpenAI-compatible servers; normalize to null.
            result.content = msg.content || null;
        } else if (msg.content === undefined) {
            result.content = null;
        }

        if (Array.isArray(msg.content)) {
            // Preserve interleaved captions and images, including on replay. Tool messages
            // only support text in the SDK/API, so retain an indexed reference at each image's
            // original position and carry its bytes in a following user message.
            let imageIndex = 0;
            const content = msg.content.map((part): OpenAIChatCompletionsContentPart => {
                if (msg.role !== 'tool' || part.type !== 'image_url') return part;
                imageIndex++;
                const label = `Image ${imageIndex} from tool result ${msg.tool_call_id}:`;
                attachments.push({ type: 'text', text: label }, part);
                return { type: 'text', text: `[Image ${imageIndex} attached below]` };
            });

            if (content.length > 0 && content.every((part) => part.type === 'text')) {
                result.content = content.map((part) => part.text).join('\n');
            } else if (content.length > 0) {
                result.content = content;
            }
        }

        if (msg.tool_call_id) {
            result.tool_call_id = msg.tool_call_id;
        }

        converted.push(result);
    }
    flushAttachments();
    return converted;
}

export function buildOpenAIChatCompletionsStreamingConversation(
    prompt: OpenAIChatCompletionsPrompt,
    result: unknown[],
    toolUse: unknown[] | undefined,
    options: ExecutionOptions,
): OpenAIChatCompletionsPrompt {
    const completionResults = result as CompletionResult[];
    const textContent = completionResults
        .map((r) => {
            switch (r.type) {
                case 'text':
                    return r.value;
                case 'json':
                    return typeof r.value === 'string' ? r.value : JSON.stringify(r.value);
                default:
                    return '';
            }
        })
        .join('');

    const assistantMessage: OpenAIChatCompletionsMessage = { role: 'assistant' };
    if (textContent) {
        assistantMessage.content = stripOpenAIChatCompletionsThinkBlocks(textContent);
    } else if (toolUse && toolUse.length > 0) {
        assistantMessage.content = null;
    } else {
        assistantMessage.content = '';
    }

    if (toolUse && toolUse.length > 0) {
        assistantMessage.tool_calls = (toolUse as ToolUse[]).map((t) => ({
            id: t.id,
            type: 'function',
            function: {
                name: t.tool_name,
                arguments: typeof t.tool_input === 'string' ? t.tool_input : JSON.stringify(t.tool_input ?? {}),
            },
        }));
    }

    const conversation: OpenAIChatCompletionsPrompt = {
        _is_openai_chat_completions: true,
        messages: [
            ...prepareOpenAIChatCompletionsConversation(
                mergeOpenAIChatCompletionsPrompt(
                    options.conversation as OpenAIChatCompletionsPrompt | undefined,
                    prompt,
                ),
                options,
            ).messages,
            assistantMessage,
        ],
    };

    return finalizeOpenAIChatCompletionsConversation(conversation, options);
}

/**
 * The messages of the request the model is still working on: from the last user message that is not the images of a
 * tool result, when the conversation ends in a tool call. Empty once the model has answered. Images stay in these
 * messages, as in the Claude drivers.
 */
function openAIChatActiveTurn(messages: OpenAIChatCompletionsPrompt['messages']): Set<unknown> {
    const last = messages.at(-1);
    if (last?.role !== 'assistant' || !last.tool_calls?.length) return new Set();
    const start = messages.findLastIndex(
        (message, index) => message.role === 'user' && messages[index - 1]?.role !== 'tool',
    );
    return new Set(start >= 0 ? messages.slice(start) : []);
}

function finalizeOpenAIChatCompletionsConversation(
    conversation: OpenAIChatCompletionsPrompt,
    options: ExecutionOptions,
): OpenAIChatCompletionsPrompt {
    // Count from the turn the stored conversation reached: the conversation is rebuilt without its metadata.
    conversation = incrementConversationTurn(
        setConversationMeta(conversation, getConversationMeta(options.conversation)),
    ) as OpenAIChatCompletionsPrompt;
    const reasoningPolicy = getOpenAIChatReasoningReplayPolicy(options.model);
    if (reasoningPolicy === 'omit') {
        conversation = { ...conversation, messages: conversation.messages.map(withoutOpenAIChatReasoning) };
    }

    const latestAssistant = conversation.messages.findLast((message) => message.role === 'assistant');
    const hasActiveReasoningToolTurn =
        reasoningPolicy === 'active_tool_turn' &&
        !!latestAssistant?.tool_calls?.length &&
        (latestAssistant.reasoning_content != null ||
            latestAssistant.reasoning != null ||
            !!latestAssistant.reasoning_details?.length);
    const hasReasoningToolHistory =
        reasoningPolicy === 'full_tool_history' &&
        conversation.messages.some(
            (message) =>
                !!message.tool_calls?.length &&
                (message.reasoning_content != null || message.reasoning != null || !!message.reasoning_details?.length),
        );
    if (hasActiveReasoningToolTurn || hasReasoningToolHistory) {
        return conversation;
    }

    if (reasoningPolicy === 'active_tool_turn') {
        conversation = { ...conversation, messages: conversation.messages.map(withoutOpenAIChatReasoning) };
    }
    const currentTurn = getConversationMeta(conversation).turnNumber;
    const stripOptions = {
        keepForTurns: options.stripImagesAfterTurns ?? Infinity,
        currentTurn,
        textMaxTokens: options.stripTextMaxTokens,
    };
    const activeTurn = openAIChatActiveTurn(conversation.messages);
    let processedConversation = stripBase64ImagesFromConversation(conversation, {
        ...stripOptions,
        preserveSubtree: (value) => activeTurn.has(value),
    }) as OpenAIChatCompletionsPrompt;
    processedConversation = truncateLargeTextInConversation(
        processedConversation,
        stripOptions,
    ) as OpenAIChatCompletionsPrompt;
    processedConversation = stripHeartbeatsFromConversation(processedConversation, {
        keepForTurns: options.stripHeartbeatsAfterTurns ?? 1,
        currentTurn,
    }) as OpenAIChatCompletionsPrompt;

    return processedConversation;
}

function getOpenAIChatDriverLogger(driver: unknown): Logger | undefined {
    return (driver as { logger?: Logger } | undefined)?.logger;
}

/**
 * The model the tool-result attachment rules judge: what the driver's `getAttachmentModel` returns (the source model of
 * a deployment name, for example), else the requested model.
 */
function getOpenAIChatDriverAttachmentModel(driver: unknown, model: string): string {
    const resolve = (driver as { getAttachmentModel?: unknown } | undefined)?.getAttachmentModel;
    return typeof resolve === 'function' ? (resolve as (model: string) => string).call(driver, model) : model;
}

function getOpenAIChatDriverProvider(driver: unknown): string {
    if (typeof driver !== 'object' || driver === null || !('provider' in driver)) {
        return Providers.openai_compatible;
    }
    return typeof driver.provider === 'string' ? driver.provider : Providers.openai_compatible;
}

/** The driver's logger, when the protocol runs on a driver that has one. */
function providerOf(driver: unknown): string | undefined {
    if (typeof driver !== 'object' || driver === null || !('provider' in driver)) return undefined;
    const provider = (driver as { provider?: unknown }).provider;
    return typeof provider === 'string' ? provider : undefined;
}

function loggerOf(driver: unknown): Pick<Logger, 'warn'> | undefined {
    if (typeof driver !== 'object' || driver === null || !('logger' in driver)) return undefined;
    const logger = (driver as { logger?: Pick<Logger, 'warn'> }).logger;
    return typeof logger?.warn === 'function' ? logger : undefined;
}

export abstract class OpenAIChatCompletionsProtocol<DriverT> {
    protected readonly options: OpenAIChatCompletionsProtocolOptions;

    constructor(options: OpenAIChatCompletionsProtocolOptions) {
        this.options = options;
    }

    async createPrompt(
        driver: DriverT,
        segments: PromptSegment[],
        _options: PromptOptions,
    ): Promise<OpenAIChatCompletionsPrompt> {
        const messages: OpenAIChatCompletionsMessage[] = [];

        let systemContent = '';
        for (const segment of segments) {
            if (segment.role === PromptRole.system && segment.content) {
                systemContent += `${segment.content}\n`;
            }
        }

        if (systemContent.trim()) {
            messages.push({ role: 'system', content: systemContent.trim() });
        }

        const resultSchemaInstruction = _options.result_schema
            ? buildResultSchemaInstruction(_options.result_schema)
            : undefined;
        if (
            (this.options.resultSchemaMode === 'prompt' ||
                this.options.includeResultSchemaInPrompt ||
                this.options.includeResultSchemaInPromptForModel?.(_options.model) ||
                // The native schema can be left out on tool turns, so the prompt must carry it.
                this.options.omitResultSchemaFormatWithToolsForModel?.(_options.model)) &&
            resultSchemaInstruction
        ) {
            messages.push({
                role: 'system',
                content: resultSchemaInstruction,
            });
        }

        for (const segment of segments) {
            if (segment.role === PromptRole.system) {
                continue;
            }

            if (segment.role === PromptRole.tool) {
                if (!segment.tool_use_id) {
                    throw new Error('Tool prompt segment must have a tool_use_id to reference the original tool call');
                }

                const content: OpenAIChatCompletionsContentPart[] = [];
                // A stored tool result is replayed on every later turn: an attachment the API cannot take (audio,
                // bmp, …) becomes a note in the tool output instead of failing or vanishing.
                const { files, notes } = splitToolResultFiles(segment.files, 'openai_chat', _options.model, {
                    logger: loggerOf(driver),
                    provider: providerOf(driver),
                });
                content.push({ type: 'text', text: withAttachmentNotes(segment.content, notes) });

                if (files.length > 0) {
                    for (const file of files) {
                        // The same normalised type the filter judged, so a kept `IMAGE/PNG` is not dropped here.
                        const mimeType = normalizeAttachmentMimeType(file.mime_type);
                        if (mimeType.startsWith('image/')) {
                            const stream = await file.getStream();
                            const data = await readStreamAsBase64(stream);
                            content.push({
                                type: 'image_url',
                                image_url: {
                                    url: `data:${mimeType};base64,${data}`,
                                    detail: 'auto',
                                },
                            });
                        } else if (mimeType.startsWith('text/')) {
                            const fileStream = await file.getStream();
                            const fileContent = await streamToString(fileStream);
                            content.push({ type: 'text', text: `\n\nFile content:\n${fileContent}` });
                        }
                    }
                }

                const toolMessage: OpenAIChatCompletionsMessage = {
                    role: 'tool',
                    tool_call_id: segment.tool_use_id,
                    content: content.length === 1 && content[0]?.type === 'text' ? content[0].text : content,
                };
                messages.push(toolMessage);
            } else {
                let content: string | OpenAIChatCompletionsContentPart[] = segment.content || '';

                if (segment.files && segment.files.length > 0) {
                    const parts: OpenAIChatCompletionsContentPart[] = [];

                    if (content && typeof content === 'string' && content.trim()) {
                        parts.push({ type: 'text', text: content });
                    }

                    for (const file of segment.files) {
                        if (file.mime_type?.startsWith('image/')) {
                            const stream = await file.getStream();
                            const data = await readStreamAsBase64(stream);
                            parts.push({
                                type: 'image_url',
                                image_url: {
                                    url: `data:${file.mime_type};base64,${data}`,
                                    detail: 'auto',
                                },
                            });
                        } else if (file.mime_type?.startsWith('audio/')) {
                            parts.push(await openAIInputAudioPart(file));
                        } else if (file.mime_type?.startsWith('text/')) {
                            const fileStream = await file.getStream();
                            const fileContent = await streamToString(fileStream);
                            parts.push({ type: 'text', text: `\n\nFile content:\n${fileContent}` });
                        }
                    }

                    if (parts.length > 0) {
                        content = parts;
                    }
                }

                const role = segment.role === PromptRole.assistant ? 'assistant' : 'user';
                if (role === 'assistant' && segment.tool_use && segment.tool_use.length > 0) {
                    const tool_calls = segment.tool_use.map((tu, idx) => ({
                        id: tu.id || `call_${idx}`,
                        type: 'function' as const,
                        function: {
                            name: tu.tool_name,
                            arguments:
                                typeof tu.tool_input === 'string' ? tu.tool_input : JSON.stringify(tu.tool_input ?? {}),
                        },
                    }));
                    messages.push({
                        role: 'assistant',
                        content: typeof content === 'string' && !content ? null : content,
                        tool_calls,
                    });
                } else {
                    messages.push({
                        role,
                        content,
                    });
                }
            }
        }

        return {
            _is_openai_chat_completions: true,
            messages,
        };
    }

    async requestTextCompletion(
        driver: DriverT,
        prompt: OpenAIChatCompletionsPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        assertChatCompletionsConversation(options.conversation, {
            provider: getOpenAIChatDriverProvider(driver),
            model: options.model,
            operation: 'execute',
        });
        let conversation = mergeOpenAIChatCompletionsPrompt(
            options.conversation as OpenAIChatCompletionsPrompt,
            prompt,
            getOpenAIChatDriverLogger(driver),
        );
        conversation = prepareOpenAIChatCompletionsConversation(conversation, options);
        const includeThoughts =
            (options.model_options as TextFallbackOptions & { include_thoughts?: boolean })?.include_thoughts !== false;
        const provider = getOpenAIChatDriverProvider(driver);
        const logger = getOpenAIChatDriverLogger(driver);
        const payload = this.buildPayload(
            conversation,
            options,
            false,
            provider,
            logger,
            getOpenAIChatDriverAttachmentModel(driver, options.model),
        );
        const result = await this.postChatCompletion(driver, payload, options, signal);

        const choice = result?.choices?.[0];
        const message = choice?.message;
        const completionResults = extractOpenAIChatCompletionsResults(message, includeThoughts);
        // A cut-off stop may have ended inside the last tool call. Leave that call out when its arguments are not
        // complete JSON or are an empty object, rather than return it with invented empty input; earlier calls had
        // finished. The streaming path does the same.
        const cutOff = isCutOffFinishReason(choice?.finish_reason);
        const lastCall = cutOff ? message?.tool_calls?.at(-1) : undefined;
        const tool_use = parseOpenAIChatCompletionsToolCalls(
            lastCall?.type === 'function' && !isCompleteCutOffToolArguments(lastCall.function?.arguments)
                ? message?.tool_calls?.slice(0, -1)
                : message?.tool_calls,
        );
        const finish_reason = normalizeOpenAIChatCompletionsFinishReason(choice?.finish_reason, !!tool_use?.length);
        if (message?.refusal || choice?.finish_reason === 'content_filter') {
            logModelRefusal(logger, {
                provider,
                model: options.model,
                streaming: false,
                finish_reason,
                provider_finish_reason: choice?.finish_reason ?? undefined,
                response_id: result.id,
                details: { refusal: message?.refusal ?? null } satisfies Pick<
                    OpenAI.Chat.ChatCompletionMessage,
                    'refusal'
                >,
            });
        }
        // A cut-off stop with nothing left to return is still a valid result: the stop is what the caller needs.
        if (
            !message ||
            (completionResults.length === 0 &&
                !extractOpenAIChatCompletionsReasoningText(message) &&
                !tool_use?.length &&
                !cutOff)
        ) {
            throw new Error('Chat Completions response is not valid: no data');
        }

        const assistantMessage: OpenAIChatCompletionsMessage = {
            role: 'assistant',
            content: message.content ?? null,
            reasoning_content: message.reasoning_content,
            reasoning: message.reasoning,
            ...(message.reasoning_details?.length ? { reasoning_details: message.reasoning_details } : {}),
        };

        if (tool_use && tool_use.length > 0 && message.tool_calls) {
            assistantMessage.tool_calls = message.tool_calls.filter(
                (toolCall): toolCall is OpenAI.Chat.ChatCompletionMessageFunctionToolCall =>
                    toolCall.type === 'function',
            );
        }

        conversation = updateOpenAIChatCompletionsConversation(conversation, {
            messages: [assistantMessage],
        });
        conversation = finalizeOpenAIChatCompletionsConversation(conversation, options);

        return {
            result: completionResults,
            tool_use,
            token_usage: mapOpenAIChatCompletionsUsage(result.usage),
            service_tier: result.service_tier ?? undefined,
            finish_reason,
            original_response: options.include_original_response
                ? ((result as OpenAIChatCompletionsResponseWithOriginal)[originalResponseSymbol] ?? result)
                : undefined,
            conversation,
        };
    }

    async requestTextCompletionStream(
        driver: DriverT,
        prompt: OpenAIChatCompletionsPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<DriverCompletionStream> {
        assertChatCompletionsConversation(options.conversation, {
            provider: getOpenAIChatDriverProvider(driver),
            model: options.model,
            operation: 'stream',
        });
        let conversation = mergeOpenAIChatCompletionsPrompt(
            options.conversation as OpenAIChatCompletionsPrompt,
            prompt,
            getOpenAIChatDriverLogger(driver),
        );
        conversation = prepareOpenAIChatCompletionsConversation(conversation, options);
        const includeThoughts =
            (options.model_options as TextFallbackOptions & { include_thoughts?: boolean })?.include_thoughts !== false;
        const provider = getOpenAIChatDriverProvider(driver);
        const logger = getOpenAIChatDriverLogger(driver);
        const payload = this.buildPayload(
            conversation,
            options,
            true,
            provider,
            logger,
            getOpenAIChatDriverAttachmentModel(driver, options.model),
        );
        const responseStream = await this.postChatCompletionStream(driver, payload, options, signal);

        const projector = new OpenAIThinkStreamProjector();
        let refusal = '';
        let refusalLogged = false;
        let nativeContent = '';
        let nativeReasoningContent: string | undefined;
        let nativeReasoning: string | undefined;
        const nativeReasoningDetails: unknown[] = [];
        const nativeToolCalls = new Map<
            number,
            { id: string; type: 'function'; function: { name: string; arguments: string } }
        >();

        const stream = transformSSEStream(responseStream, (data: string) => {
            const json = JSON.parse(data) as OpenAIChatCompletionsStreamResponse;
            const choice = json.choices?.[0];
            const delta = choice?.delta;
            if (delta?.refusal) refusal += delta.refusal;
            const chunkResults: CompletionResult[] = [];
            const content = extractOpenAIChatCompletionsContentText(delta?.content);
            if (content) {
                nativeContent += content;
                chunkResults.push(...projector.push(content, !!choice?.finish_reason));
            } else if (choice?.finish_reason) {
                chunkResults.push(...projector.push('', true));
            }

            if (typeof delta?.reasoning_content === 'string') {
                nativeReasoningContent = (nativeReasoningContent ?? '') + delta.reasoning_content;
                if (includeThoughts && delta.reasoning_content) {
                    chunkResults.unshift({ type: 'thoughts', value: delta.reasoning_content });
                }
            } else if (typeof delta?.reasoning === 'string') {
                nativeReasoning = (nativeReasoning ?? '') + delta.reasoning;
                if (includeThoughts && delta.reasoning) {
                    chunkResults.unshift({ type: 'thoughts', value: delta.reasoning });
                }
            }
            if (delta?.reasoning_details?.length) {
                mergeStreamingReasoningDetails(nativeReasoningDetails, delta.reasoning_details);
            }

            let toolUseChunks: StreamingOpenAIToolUse[] | undefined;
            if (delta?.tool_calls && delta.tool_calls.length > 0) {
                toolUseChunks = delta.tool_calls.map((tc) => {
                    const index = tc.index ?? 0;
                    const native = nativeToolCalls.get(index) ?? {
                        id: '',
                        type: 'function' as const,
                        function: { name: '', arguments: '' },
                    };
                    if (tc.id) native.id = tc.id;
                    if (tc.function?.name) native.function.name += tc.function.name;
                    if (tc.function?.arguments) native.function.arguments += tc.function.arguments;
                    nativeToolCalls.set(index, native);
                    const toolUse: StreamingOpenAIToolUse = {
                        id: `tool_${index}`,
                        tool_name: tc.function?.name ?? '',
                        // Empty deltas are zero-byte string fragments, not parsed empty objects.
                        // Keeping one representation prevents a placeholder from replacing prior JSON bytes.
                        tool_input: typeof tc.function?.arguments === 'string' ? tc.function.arguments : '',
                    };
                    if (tc.id) {
                        toolUse._actual_id = tc.id;
                    }
                    return toolUse;
                });
            }
            const finish_reason = normalizeOpenAIChatCompletionsFinishReason(
                choice?.finish_reason,
                !!toolUseChunks?.length,
            );
            if (!refusalLogged && choice?.finish_reason && (refusal || choice.finish_reason === 'content_filter')) {
                // Some providers repeat finish_reason on a trailing usage chunk; log the refusal once.
                refusalLogged = true;
                logModelRefusal(logger, {
                    provider,
                    model: options.model,
                    streaming: true,
                    finish_reason,
                    provider_finish_reason: choice.finish_reason,
                    response_id: json.id,
                    details: { refusal: refusal || null } satisfies Pick<
                        OpenAI.Chat.ChatCompletionChunk.Choice.Delta,
                        'refusal'
                    >,
                });
            }
            return {
                result: includeThoughts ? chunkResults : chunkResults.filter((result) => result.type !== 'thoughts'),
                tool_use: toolUseChunks,
                finish_reason,
                token_usage: mapOpenAIChatCompletionsUsage(json.usage),
                service_tier: json.service_tier ?? undefined,
            } satisfies CompletionChunkObject;
        });

        return Object.assign(stream, {
            finalizeConversation: () => {
                const assistantMessage: OpenAIChatCompletionsMessage = {
                    role: 'assistant',
                    content: nativeContent || null,
                    ...(nativeReasoningContent !== undefined && { reasoning_content: nativeReasoningContent }),
                    ...(nativeReasoning !== undefined && { reasoning: nativeReasoning }),
                    ...(nativeReasoningDetails.length > 0 && { reasoning_details: nativeReasoningDetails }),
                    ...(nativeToolCalls.size > 0 && {
                        tool_calls: [...nativeToolCalls.entries()]
                            .sort(([left], [right]) => left - right)
                            .map(([, toolCall]) => toolCall),
                    }),
                };
                return finalizeOpenAIChatCompletionsConversation(
                    updateOpenAIChatCompletionsConversation(conversation, { messages: [assistantMessage] }),
                    options,
                );
            },
        });
    }

    protected buildPayload(
        conversation: OpenAIChatCompletionsPrompt,
        options: ExecutionOptions,
        stream: boolean,
        provider: string = Providers.openai_compatible,
        logger?: Logger,
        attachmentModel: string = options.model,
    ): OpenAIChatCompletionsPayload {
        const modelOptions = options.model_options as TextFallbackOptions & {
            effort?: 'none' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max';
            reasoning_effort?: 'none' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max';
            seed?: number;
            service_tier?: string;
            tool_choice?: 'auto' | 'none' | 'any' | 'required';
            /** Internal execution hint supplied after public model-option validation. */
            required_tool_name?: string;
            /** Internal execution hint used with a required named tool. */
            parallel_tool_calls?: boolean;
        };
        const payload: OpenAIChatCompletionsPayload = {
            model: this.getModelName(options),
            messages: replayableChatMessages(conversation.messages, options, provider, logger, attachmentModel),
            // Compatibility exception: some OpenAI-compatible providers return empty/truncated completions unless a
            // documented or runtime-validated token budget is supplied. Caller options still win.
            max_tokens: modelOptions?.max_tokens ?? this.options.defaultMaxTokens,
            temperature: modelOptions?.temperature,
            top_p: modelOptions?.top_p,
            presence_penalty: modelOptions?.presence_penalty,
            frequency_penalty: modelOptions?.frequency_penalty,
            // Compatibility exception: the completion interface consumes one generated choice.
            n: 1,
            stop: modelOptions?.stop_sequence,
            seed: modelOptions?.seed,
            reasoning_effort: resolveOpenAIEffort(modelOptions, logger, options.model),
            service_tier: asOpenAIChatServiceTier(modelOptions?.service_tier),
            stream,
        };

        const executionExtraBody = getOpenAIExtraBody(modelOptions);
        if (this.options.extraBody || executionExtraBody) {
            payload.extra_body = { ...this.options.extraBody, ...executionExtraBody };
        }

        const toolsPayload = convertToolsToOpenAIChatCompletionsFormat(options.tools, this.options.toolSchemaMode);
        const forcedToolChoice =
            typeof modelOptions?.required_tool_name === 'string' ||
            modelOptions?.tool_choice === 'required' ||
            modelOptions?.tool_choice === 'any';
        if (forcedToolChoice && (!toolsPayload || toolsPayload.length === 0)) {
            throw createToolChoiceConfigurationError(
                '[OpenAI Chat Completions API] A required tool choice was requested, but no tools are available.',
                { provider, model: options.model, operation: stream ? 'stream' : 'execute' },
            );
        }
        if (toolsPayload && toolsPayload.length > 0) {
            payload.tools = toolsPayload;
            payload.tool_choice = modelOptions?.required_tool_name
                ? { type: 'function', function: { name: modelOptions.required_tool_name } }
                : modelOptions?.tool_choice === 'any'
                  ? 'required'
                  : modelOptions?.tool_choice;
            payload.parallel_tool_calls = modelOptions?.parallel_tool_calls;
        }

        if (
            options.result_schema &&
            payload.tools?.length &&
            this.options.omitResultSchemaFormatWithToolsForModel?.(options.model)
        ) {
            // Compatibility exception: the model's constrained decoding would block the tool calls this request
            // offers. The schema stays in the prompt, and the returned JSON is still validated. Expected on every tool
            // turn of these models, so it is a debug diagnostic rather than a warning.
            logger?.debug(
                { model: options.model, option_names: ['result_schema'], reason: 'result_schema_format_with_tools' },
                'Native result schema left out on a request that offers tools',
            );
        } else if (options.result_schema && this.options.resultSchemaMode !== 'prompt') {
            const formattedSchema = formatOpenAISchema(options.result_schema as JSONSchema);
            payload.response_format = {
                type: 'json_schema',
                json_schema: { name: 'output', strict: formattedSchema.strict, schema: formattedSchema.schema },
            };
        }

        return payload;
    }

    protected getModelName(options: ExecutionOptions): string {
        return this.options.modelName ?? options.model;
    }

    protected abstract postChatCompletion(
        driver: DriverT,
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<OpenAIChatCompletionsResponse>;

    protected abstract postChatCompletionStream(
        driver: DriverT,
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<ReadableStream>;
}

interface OpenAIChatCompletionsTransportDriver {
    _postChatCompletion(
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<OpenAIChatCompletionsResponse>;
    _postChatCompletionStream(
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<ReadableStream>;
}

export interface OpenAISDKChatCompletionsDriver {
    service: OpenAI;
    logger?: Logger;
}

export function openAIChatCompletionsStreamToSSE(
    stream: AsyncIterable<OpenAIChatCompletionsStreamResponse>,
    abortSource?: () => void,
): ReadableStream {
    const iterator = stream[Symbol.asyncIterator]();
    let cancelled = false;

    return new ReadableStream({
        async start(controller) {
            try {
                while (!cancelled) {
                    const { done, value: chunk } = await iterator.next();
                    if (done || cancelled) {
                        break;
                    }
                    controller.enqueue({ type: 'event', data: JSON.stringify(chunk) });
                }
                if (!cancelled) {
                    controller.close();
                }
            } catch (error) {
                if (!cancelled) {
                    controller.error(error);
                }
            }
        },
        async cancel() {
            cancelled = true;
            abortSource?.();
            await iterator.return?.();
        },
    });
}

class DriverChatCompletionsProtocol extends OpenAIChatCompletionsProtocol<OpenAIChatCompletionsTransportDriver> {
    protected async postChatCompletion(
        driver: OpenAIChatCompletionsTransportDriver,
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<OpenAIChatCompletionsResponse> {
        return driver._postChatCompletion(payload, options, signal);
    }

    protected async postChatCompletionStream(
        driver: OpenAIChatCompletionsTransportDriver,
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<ReadableStream> {
        return driver._postChatCompletionStream(payload, options, signal);
    }
}

function toOpenAISDKMessage(message: OpenAIChatCompletionsRequestMessage): OpenAI.Chat.ChatCompletionMessageParam {
    const textParts = Array.isArray(message.content)
        ? message.content.filter((part): part is OpenAIChatCompletionsTextPart => part.type === 'text')
        : undefined;

    switch (message.role) {
        case 'assistant':
            return {
                role: 'assistant',
                content: typeof message.content === 'string' || message.content === null ? message.content : textParts,
                tool_calls: message.tool_calls,
                reasoning_content: message.reasoning_content,
                reasoning: message.reasoning,
                ...(message.reasoning_details?.length ? { reasoning_details: message.reasoning_details } : {}),
            } as OpenAI.Chat.ChatCompletionAssistantMessageParam;
        case 'developer':
        case 'system':
            return {
                role: message.role,
                content: typeof message.content === 'string' ? message.content : (textParts ?? []),
            };
        case 'tool':
            if (!message.tool_call_id) {
                throw new TypeError('OpenAI tool messages require tool_call_id');
            }
            return {
                role: 'tool',
                content: typeof message.content === 'string' ? message.content : (textParts ?? []),
                tool_call_id: message.tool_call_id,
            };
        case 'user':
            if (message.content === null || message.content === undefined) {
                throw new TypeError('OpenAI user messages require content');
            }
            return { role: 'user', content: message.content };
        default:
            throw new TypeError(`Unsupported OpenAI message role: ${message.role}`);
    }
}

export function toOpenAINonStreamingPayload(
    payload: OpenAIChatCompletionsPayload,
    logger?: Logger,
): OpenAI.Chat.ChatCompletionCreateParamsNonStreaming {
    const { messages, stream: _stream, extra_body, ...body } = payload;
    const request = mergeOpenAIExtraBody(
        {
            ...body,
            messages: messages.map(toOpenAISDKMessage),
            stream: false,
        } satisfies OpenAI.Chat.ChatCompletionCreateParamsNonStreaming,
        extra_body,
        logger,
        payload.model,
    );
    return request;
}

export function toOpenAIStreamingPayload(
    payload: OpenAIChatCompletionsPayload,
    logger?: Logger,
): OpenAI.Chat.ChatCompletionCreateParamsStreaming {
    const { messages, stream: _stream, extra_body, ...body } = payload;
    const request = mergeOpenAIExtraBody(
        {
            ...body,
            messages: messages.map(toOpenAISDKMessage),
            stream: true,
            stream_options: { include_usage: true },
        } satisfies OpenAI.Chat.ChatCompletionCreateParamsStreaming,
        extra_body,
        logger,
        payload.model,
    );
    return request;
}

export class OpenAISDKChatCompletionsProtocol extends OpenAIChatCompletionsProtocol<OpenAISDKChatCompletionsDriver> {
    protected async postChatCompletion(
        driver: OpenAISDKChatCompletionsDriver,
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
    ): Promise<OpenAIChatCompletionsResponse> {
        const request = toOpenAINonStreamingPayload(payload, driver.logger);
        const requestOptions = this.options.resolveRequestOptions?.(options);
        const response = requestOptions
            ? await driver.service.chat.completions.create(request, requestOptions)
            : await driver.service.chat.completions.create(request);
        return preserveOpenAIChatCompletionsOriginalResponse(
            normalizeOpenAIChatCompletionsResponse(response),
            response,
        );
    }

    protected async postChatCompletionStream(
        driver: OpenAISDKChatCompletionsDriver,
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<ReadableStream> {
        const request = toOpenAIStreamingPayload(payload, driver.logger);
        const requestOptions =
            this.options.resolveRequestOptions?.(options, signal) ?? (signal ? { signal } : undefined);
        const stream = requestOptions
            ? await driver.service.chat.completions.create(request, requestOptions)
            : await driver.service.chat.completions.create(request);
        return openAIChatCompletionsStreamToSSE(normalizeOpenAIChatCompletionsStream(stream), () =>
            stream.controller.abort(),
        );
    }
}

export abstract class OpenAIChatCompletionsDriverBase<
    OptionsT extends OpenAIChatCompletionsDriverOptions = OpenAIChatCompletionsDriverOptions,
> extends OpenAICompatibleDriverBase<OptionsT, OpenAIChatCompletionsPrompt> {
    private readonly chatCompletionsProtocol: DriverChatCompletionsProtocol;

    constructor(options: OptionsT) {
        super(options);
        this.chatCompletionsProtocol = new DriverChatCompletionsProtocol({
            defaultMaxTokens: options.defaultMaxTokens,
            extraBody: options.extraBody,
            resultSchemaMode: options.resultSchemaMode,
            includeResultSchemaInPrompt: options.includeResultSchemaInPrompt,
            includeResultSchemaInPromptForModel: options.includeResultSchemaInPromptForModel,
            toolSchemaMode: options.toolSchemaMode,
        });
    }

    /** @internal Provider SDK transport boundary. */
    abstract _postChatCompletion(
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
    ): Promise<OpenAIChatCompletionsResponse>;

    /** @internal Provider SDK streaming transport boundary. */
    abstract _postChatCompletionStream(
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
    ): Promise<ReadableStream>;

    protected async formatPrompt(
        segments: PromptSegment[],
        options: ExecutionOptions,
    ): Promise<OpenAIChatCompletionsPrompt> {
        return this.chatCompletionsProtocol.createPrompt(this, segments, options);
    }

    requestTextCompletion(
        prompt: OpenAIChatCompletionsPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        return this.chatCompletionsProtocol.requestTextCompletion(this, prompt, options, signal);
    }

    requestTextCompletionStream(
        prompt: OpenAIChatCompletionsPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<DriverCompletionStream> {
        return this.chatCompletionsProtocol.requestTextCompletionStream(this, prompt, options, signal);
    }

    buildStreamingConversation(
        prompt: OpenAIChatCompletionsPrompt,
        result: unknown[],
        toolUse: unknown[] | undefined,
        options: ExecutionOptions,
    ): OpenAIChatCompletionsPrompt {
        return buildOpenAIChatCompletionsStreamingConversation(prompt, result, toolUse, options);
    }
}

export interface OpenAIChatCompletionsDriverConfig extends OpenAIChatCompletionsDriverOptions {
    apiKey: string;
    endpoint: string;
    default_headers?: Record<string, string>;
}

/** Chat Completions through the OpenAI SDK client in `service`, for services that implement the OpenAI protocol. */
export abstract class OpenAISDKChatCompletionsDriverBase<
    OptionsT extends OpenAIChatCompletionsDriverOptions = OpenAIChatCompletionsDriverOptions,
> extends OpenAIChatCompletionsDriverBase<OptionsT> {
    abstract service: OpenAI;

    async _postChatCompletion(
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<OpenAIChatCompletionsResponse> {
        const request = toOpenAINonStreamingPayload(payload, this.logger);
        const requestOptions = this.getDriverRequestOptions(options, signal);
        const response = requestOptions
            ? await this.service.chat.completions.create(request, requestOptions)
            : await this.service.chat.completions.create(request);
        return preserveOpenAIChatCompletionsOriginalResponse(
            normalizeOpenAIChatCompletionsResponse(response),
            response,
        );
    }

    async _postChatCompletionStream(
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<ReadableStream> {
        const request = toOpenAIStreamingPayload(payload, this.logger);
        const requestOptions = this.getDriverRequestOptions(options, signal);
        const stream = requestOptions
            ? await this.service.chat.completions.create(request, requestOptions)
            : await this.service.chat.completions.create(request);
        return openAIChatCompletionsStreamToSSE(normalizeOpenAIChatCompletionsStream(stream), () =>
            stream.controller.abort(),
        );
    }
}

/** Generic driver for services implementing the OpenAI Chat Completions protocol. */
export class OpenAIChatCompletionsDriver extends OpenAISDKChatCompletionsDriverBase<OpenAIChatCompletionsDriverConfig> {
    readonly provider = Providers.openai_compatible;
    service: OpenAI;
    private readonly isOpenRouterTarget: boolean;

    override async _postChatCompletion(
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<OpenAIChatCompletionsResponse> {
        return super._postChatCompletion(this.withOpenRouterCompatibilityFields(payload, options), options, signal);
    }

    override async _postChatCompletionStream(
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<ReadableStream> {
        return super._postChatCompletionStream(
            this.withOpenRouterCompatibilityFields(payload, options),
            options,
            signal,
        );
    }

    private withOpenRouterCompatibilityFields(
        payload: OpenAIChatCompletionsPayload,
        options: ExecutionOptions,
    ): OpenAIChatCompletionsPayload {
        if (!this.isOpenRouterTarget) return payload;
        const promptCacheKey = resolveOpenRouterPromptCacheKey(options);
        const sessionId = resolveOpenRouterSessionId(options);
        const cacheControl = toOpenRouterCacheControl(payload.model, options);
        if (!promptCacheKey && !sessionId && !cacheControl) return payload;
        return {
            ...payload,
            extra_body: {
                ...(promptCacheKey ? { prompt_cache_key: promptCacheKey } : {}),
                ...(sessionId ? { session_id: sessionId } : {}),
                ...(cacheControl ? { cache_control: cacheControl } : {}),
                ...payload.extra_body,
            },
        };
    }

    override async execute(
        segments: PromptSegment[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<ExecutionResponse<OpenAIChatCompletionsPrompt>> {
        if (!openAIAudioTask(options.model)) return super.execute(segments, options, signal);
        return executeOpenAIAudioRequest(
            this,
            this.service,
            segments,
            options,
            { _is_openai_chat_completions: true, messages: [] },
            signal,
            options.model,
            this.getDriverRequestOptions(options, signal),
        );
    }

    override async stream(
        segments: PromptSegment[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<CompletionStream<OpenAIChatCompletionsPrompt>> {
        if (!openAIAudioTask(options.model)) return super.stream(segments, options, signal);
        return new FallbackCompletionStream(
            this,
            { _is_openai_chat_completions: true, messages: [] },
            options,
            (streamSignal) =>
                this.execute(segments, options, signal ? AbortSignal.any([signal, streamSignal]) : streamSignal),
        );
    }

    constructor(options: OpenAIChatCompletionsDriverConfig) {
        super(options);
        this.isOpenRouterTarget = isOpenRouterEndpoint(options.endpoint);
        if (this.isOpenRouterTarget) {
            this.logger.info(
                { endpoint: options.endpoint },
                '[OpenAIChatCompletions] OpenRouter endpoint configured via openai_compatible; consider migrating to the native openrouter provider for routing preferences and full catalog metadata',
            );
        }
        this.service = new OpenAI({
            apiKey: options.apiKey,
            ...NON_OPENAI_ACCOUNT_OPTIONS,
            baseURL: options.endpoint,
            defaultHeaders: options.default_headers,
            fetch: this.getDriverFetch(),
            maxRetries: 0,
            timeout: this.getDriverRequestTimeoutMs(),
        });
    }

    async listModels(): Promise<AIModel[]> {
        return (await this.service.models.list()).data
            .filter(
                (model) =>
                    !isEmbeddingModel({ id: model.id }, this.provider) &&
                    (!isDedicatedInferenceModel(model.id, this.provider) || !!openAIAudioTask(model.id)),
            )
            .map((model) => {
                const modelMetadata = resolveModelListingMetadata(model.id, this.provider, {
                    retirement_date: model.shutdown_date,
                });
                return {
                    id: model.id,
                    name: model.id,
                    owner: model.owned_by,
                    provider: this.provider,
                    type: openAIAudioTask(model.id) ? ModelType.Audio : ModelType.Text,
                    ...modelMetadata,
                } satisfies AIModel;
            });
    }

    async validateConnection(): Promise<boolean> {
        try {
            await this.service.models.list();
            return true;
        } catch {
            return false;
        }
    }

    async generateEmbeddings(options: EmbeddingsOptions): Promise<EmbeddingsResult> {
        const normalized = normalizeEmbeddingsOptions(options);
        const model = normalized.model ?? OPENAI_DEFAULT_EMBEDDING_MODEL;
        const input = normalized.inputs.map((item) => {
            if (item.type !== 'text') {
                throw new Error(`Provider '${this.provider}' supports only text embeddings.`);
            }
            return item.text;
        });
        const response = await this.service.embeddings.create({
            input,
            model,
            ...(normalized.dimensions ? { dimensions: normalized.dimensions } : {}),
            encoding_format: 'float',
        });
        const results = [...response.data]
            .sort((a, b) => a.index - b.index)
            .map((entry): EmbeddingResultItem => ({ outputs: [{ values: entry.embedding, modality: 'text' }] }));
        return {
            model,
            results,
            usage: response.usage
                ? {
                      input_tokens: response.usage.prompt_tokens,
                      input_text_tokens: response.usage.prompt_tokens,
                  }
                : undefined,
        };
    }
}
