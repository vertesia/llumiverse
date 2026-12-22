import { AnthropicBedrock } from '@anthropic-ai/bedrock-sdk';
import type { AnthropicError } from '@anthropic-ai/sdk/error';
import type { AnthropicBeta } from '@anthropic-ai/sdk/resources/beta.js';
import {
    Bedrock,
    CreateModelCustomizationJobCommand,
    type CustomModelSummary,
    type FoundationModelSummary,
    GetModelCustomizationJobCommand,
    type GetModelCustomizationJobCommandOutput,
    type InferenceProfileSummary,
    InferenceProfileType,
    ModelCustomizationJobStatus,
    StopModelCustomizationJobCommand,
} from '@aws-sdk/client-bedrock';
import {
    BedrockRuntime,
    type ContentBlock,
    type ConverseCommandOutput,
    type ConverseRequest,
    type ConverseResponse,
    type ConverseStreamOutput,
    type InferenceConfiguration,
    type InvokeModelCommandOutput,
    type Message,
    type MessageStopEvent,
    type ServiceTierType,
    StopReason,
    type TokenUsage,
    type Tool,
    type ToolResultContentBlock,
} from '@aws-sdk/client-bedrock-runtime';
import { S3Client } from '@aws-sdk/client-s3';
import {
    type AIModel,
    type AvailableAIModel,
    type BedrockClaudeOptions,
    type BedrockConverseOptions,
    type BedrockGptOssOptions,
    type BedrockNovaOptions,
    type BedrockPalmyraOptions,
    type Completion,
    type CompletionChunkObject,
    type CompletionResult,
    type DataSource,
    type DriverCompletionStream,
    deserializeBinaryFromStorage,
    type EmbeddingsOptions,
    type EmbeddingsResult,
    type ExecutionOptions,
    type ExecutionTokenUsage,
    getConversationMeta,
    getMaxTokensLimitBedrock,
    type HttpTimeoutOptions,
    incrementConversationTurn,
    isBedrockApplicationInferenceProfile,
    isBedrockErgoModel,
    isEmbeddingModel,
    isOpenAIGptVersionGTE,
    type JSONObject,
    LlumiverseError,
    type LlumiverseErrorContext,
    type Logger,
    type ModelOptions,
    type NovaCanvasOptions,
    normalizeBedrockModelId,
    type PromptSegment,
    Providers,
    parseClaudeVersion,
    ReplayedToolNames,
    type StatelessExecutionOptions,
    setConversationMeta,
    stripBinaryFromConversation,
    stripHeartbeatsFromConversation,
    type TextFallbackOptions,
    type ToolDefinition,
    type ToolUse,
    type TrainingJob,
    TrainingJobStatus,
    type TrainingOptions,
    truncateLargeTextInConversation,
} from '@llumiverse/core';
import { transformAsyncIterator } from '@llumiverse/core/async';
import { AbstractDriver } from '@llumiverse/core/driver';
import { formatNovaPrompt, type NovaMessagesPrompt } from '@llumiverse/core/formatters';
import { mergeDriverHttpTimeoutOptions, resolveDriverHttpTimeouts } from '@llumiverse/core/http-agent';
import { LRUCache } from 'lru-cache';
import type { BedrockDriverOptions } from '../driver-options.js';
import { CLAUDE_BEDROCK_API_VERSION, claudeApiVersionHeaders } from '../shared/claude-api-version.js';
import {
    buildClaudeStreamingConversation,
    type ClaudePrompt,
    executeClaudeCompletion,
    formatAnthropicLlumiverseError,
    formatClaudeDebugPrompt,
    formatClaudePrompt,
    isAnthropicSdkError,
    streamClaudeCompletion,
} from '../shared/claude-messages.js';
import { logClaudeTruncation } from '../shared/claude-stop-reason.js';
import { usesClaudeNativeResultSchema } from '../shared/claude-structured-output.js';
import { resolveClaudeThinking } from '../shared/claude-thinking.js';
import { truncateBinaryForDebug, uint8ArrayToBase64ForDebug } from '../shared/debug-prompt.js';
import { resolveModelListingMetadata } from '../shared/model-listing.js';
import { logModelOptionException, resolveOpenAIEffort } from '../shared/model-option-exceptions.js';
import { logModelRefusal } from '../shared/refusal-log.js';
import { createToolChoiceConfigurationError } from '../shared/tool-choice-error.js';
import {
    converseConcatMessages,
    converseJSONprefill,
    converseSystemToMessages,
    formatConversePrompt,
    isConverseConversation,
    isMessagesApiConversation,
    relocateConverseToolImages,
    sanitizeConverseMessages,
    sanitizeConverseToolUseNames,
    shouldIncludeSchemaInConversePrompt,
    supportsConverseOutputConfig,
} from './converse.js';
import {
    DeepSeekToolCallMarkerFilter,
    leaksDeepSeekToolCallMarker,
    stripDeepSeekToolCallMarker,
    stripDeepSeekToolCallMarkers,
} from './deepseek-tool-marker.js';
import { generateBedrockEmbeddings } from './embeddings.js';
import { formatNovaImageGenerationPayload, NovaImageGenerationTaskType } from './nova-image-payload.js';
import { forceUploadFile } from './s3.js';
import {
    formatTwelvelabsPegasusPrompt,
    pegasusFinishReason,
    pegasusTokenUsage,
    type TwelvelabsPegasusRequest,
    type TwelvelabsPegasusResponse,
} from './twelvelabs.js';

export type { BedrockDriverOptions } from '../driver-options.js';

const supportStreamingCache = new LRUCache<string, boolean>({ max: 4096 });
const baseModelCache = new LRUCache<string, string>({ max: 4096 });

type AwsSdkError = {
    name?: string;
    message?: string;
    $metadata?: {
        httpStatusCode?: number;
        requestId?: string;
    };
    $fault?: string;
};
type BedrockRuntimeExecutorScope = {
    executor: BedrockRuntime;
    close(): void;
};

type BedrockServiceTierOptions = {
    service_tier?: string;
};

function getBedrockServiceTier(modelOptions?: ModelOptions): ServiceTierType | undefined {
    // The public option deliberately accepts future provider values that may predate the installed SDK union.
    return (modelOptions as BedrockServiceTierOptions | undefined)?.service_tier as ServiceTierType | undefined;
}

enum BedrockModelType {
    FoundationModel = 'foundation-model',
    InferenceProfile = 'inference-profile',
    CustomModel = 'custom-model',
    Unknown = 'unknown',
}

/** Of the cache-write tokens, those written with a one-hour lifetime (the rest used the five-minute default). */
function oneHourCacheWriteTokens(usage: TokenUsage | undefined): number | undefined {
    const tokens = usage?.cacheDetails
        ?.filter((detail) => detail.ttl === '1h')
        .reduce((sum, detail) => sum + (detail.inputTokens ?? 0), 0);
    return tokens || undefined;
}

/**
 * Converse usage as token usage. `inputTokens` already excludes cache reads and writes, so it is the new prompt
 * tokens; `prompt` is the total, cache reads and writes included, consistent with the Vertex Claude driver.
 */
function converseTokenUsage(usage: TokenUsage | undefined): ExecutionTokenUsage | undefined {
    if (!usage) return undefined;
    return {
        prompt_new: usage.inputTokens,
        prompt: (usage.inputTokens ?? 0) + (usage.cacheReadInputTokens ?? 0) + (usage.cacheWriteInputTokens ?? 0),
        result: usage.outputTokens,
        total: usage.totalTokens,
        prompt_cached: usage.cacheReadInputTokens ?? undefined,
        prompt_cache_write: usage.cacheWriteInputTokens ?? undefined,
        prompt_cache_write_1h: oneHourCacheWriteTokens(usage),
    };
}

function converseFinishReason(reason: string | undefined) {
    //Possible values:
    //end_turn | tool_use | max_tokens | stop_sequence | guardrail_intervened | content_filtered
    if (!reason) return undefined;
    switch (reason) {
        case 'end_turn':
            return 'stop';
        case 'max_tokens':
        case 'model_context_window_exceeded':
            return 'length';
        default:
            return reason;
    }
}

/** Converse stop reasons that mean the provider refused or filtered the response. */
const CONVERSE_REFUSAL_STOP_REASONS = new Set<string>([StopReason.CONTENT_FILTERED, StopReason.GUARDRAIL_INTERVENED]);

export function excludesBedrockReasoningReplay(model: string): boolean {
    return /^deepseek\.r1-v1(?::\d+)?$/.test(normalizeBedrockModelId(model));
}

function isBedrockReasoningBlock(value: unknown): boolean {
    return typeof value === 'object' && value !== null && 'reasoningContent' in value;
}

function hasBedrockReasoningSignature(conversation: ConverseRequest): boolean {
    return !!conversation.messages?.some((message) =>
        message.content?.some(
            (block) =>
                block.reasoningContent?.reasoningText?.signature !== undefined &&
                block.reasoningContent.reasoningText.signature.length > 0,
        ),
    );
}

/**
 * A `preserveSubtree` predicate that keeps the messages of the request the model is still working on, and anything
 * `also` matches. Those messages run from the last user message that is not a tool result, when the conversation ends
 * in a tool call; none once the model has answered. As in the Claude drivers, a model in the middle of a tool loop
 * keeps seeing what its tools returned. The predicate matches the conversation's own message objects, so build it
 * again after a pass that copies them.
 */
function preserveBedrockActiveTurn(
    conversation: unknown,
    also: (value: unknown) => boolean = () => false,
): (value: unknown) => boolean {
    const messages = (conversation as ConverseRequest).messages ?? [];
    const last = messages.at(-1);
    const looping = last?.role === 'assistant' && last.content?.some((block) => 'toolUse' in block);
    const start = looping
        ? messages.findLastIndex(
              (message) => message.role === 'user' && !message.content?.some((block) => 'toolResult' in block),
          )
        : -1;
    const active = new Set<unknown>(start >= 0 ? messages.slice(start) : []);
    return (value) => active.has(value) || also(value);
}

function finalizeBedrockConversation(
    conversation: ConverseRequest,
    assistantMessage: Message,
    options: ExecutionOptions,
): ConverseRequest {
    const replayMessage = excludesBedrockReasoningReplay(options.model)
        ? {
              ...assistantMessage,
              content: assistantMessage.content?.filter((block) => !('reasoningContent' in block)),
          }
        : assistantMessage;
    let completed = updateConversation(conversation, {
        messages: [replayMessage],
        modelId: conversation.modelId,
    });
    // Count from the turn the stored conversation reached: updateConversation drops the metadata.
    completed = incrementConversationTurn(
        setConversationMeta(completed, getConversationMeta(options.conversation)),
    ) as ConverseRequest;
    const currentTurn = getConversationMeta(completed).turnNumber;

    // Bedrock signatures hash every prior message. Applying any caller cleanup to a signed
    // chain makes the next Converse request fail, so only storage-safe serialization is valid.
    if (hasBedrockReasoningSignature(completed)) {
        return stripBinaryFromConversation(completed, {
            keepForTurns: Infinity,
            currentTurn,
        }) as ConverseRequest;
    }

    const stripOptions = {
        keepForTurns: options.stripImagesAfterTurns ?? Infinity,
        currentTurn,
        textMaxTokens: options.stripTextMaxTokens,
        preserveSubtree: preserveBedrockActiveTurn(completed, isBedrockReasoningBlock),
    };
    let processed = stripBinaryFromConversation(completed, stripOptions);
    // Serialization copies every message; the passes below return the ones they keep as they are.
    const preserveSubtree = preserveBedrockActiveTurn(processed, isBedrockReasoningBlock);
    processed = truncateLargeTextInConversation(processed, { ...stripOptions, preserveSubtree });
    processed = stripHeartbeatsFromConversation(processed, {
        keepForTurns: options.stripHeartbeatsAfterTurns ?? 1,
        currentTurn,
        preserveSubtree,
    });
    return processed as ConverseRequest;
}

function appendBytes(left: Uint8Array | undefined, right: Uint8Array): Uint8Array {
    if (!left?.length) return new Uint8Array(right);
    const combined = new Uint8Array(left.length + right.length);
    combined.set(left);
    combined.set(right, left.length);
    return combined;
}

function collectBedrockNativeStreamBlock(blocks: Map<number, ContentBlock>, event: ConverseStreamOutput): void {
    const start = event.contentBlockStart;
    if (start?.start?.toolUse) {
        blocks.set(start.contentBlockIndex ?? -1, {
            toolUse: {
                toolUseId: start.start.toolUse.toolUseId,
                name: start.start.toolUse.name,
                input: '' as unknown as JSONObject,
            },
        });
    } else if (start?.start) {
        const reasoningStart = start.start as unknown as {
            reasoningContent?: { redactedContent?: Uint8Array };
        };
        if (reasoningStart.reasoningContent?.redactedContent) {
            blocks.set(start.contentBlockIndex ?? -1, {
                reasoningContent: { redactedContent: new Uint8Array(reasoningStart.reasoningContent.redactedContent) },
            });
        }
    }

    const blockDelta = event.contentBlockDelta;
    const delta = blockDelta?.delta;
    if (!delta) return;
    const index = blockDelta.contentBlockIndex ?? -1;
    if (delta.text !== undefined) {
        const current = blocks.get(index);
        const existingText = current && 'text' in current ? (current.text ?? '') : '';
        blocks.set(index, { text: existingText + delta.text });
    } else if (delta.toolUse?.input !== undefined) {
        const current = blocks.get(index);
        if (current && 'toolUse' in current && current.toolUse) {
            current.toolUse.input =
                `${String(current.toolUse.input ?? '')}${delta.toolUse.input}` as unknown as JSONObject;
        }
    } else if (delta.reasoningContent) {
        const reasoning = delta.reasoningContent;
        const current = blocks.get(index);
        const existing =
            current && 'reasoningContent' in current
                ? (current.reasoningContent as {
                      reasoningText?: { text: string; signature?: string };
                      redactedContent?: Uint8Array;
                  })
                : undefined;
        if (reasoning.redactedContent) {
            blocks.set(index, {
                reasoningContent: {
                    redactedContent: appendBytes(existing?.redactedContent, reasoning.redactedContent),
                },
            });
        } else {
            const reasoningText = existing?.reasoningText ?? { text: '' };
            if (reasoning.text) reasoningText.text += reasoning.text;
            if (reasoning.signature) reasoningText.signature = (reasoningText.signature ?? '') + reasoning.signature;
            blocks.set(index, { reasoningContent: { reasoningText } });
        }
    }
}

function finalizeBedrockNativeBlocks(blocks: Map<number, ContentBlock>): ContentBlock[] {
    return [...blocks.entries()]
        .sort(([left], [right]) => left - right)
        .flatMap(([, block]) => {
            if ('toolUse' in block && block.toolUse && typeof block.toolUse.input === 'string') {
                try {
                    return [{ toolUse: { ...block.toolUse, input: JSON.parse(block.toolUse.input) as JSONObject } }];
                } catch {
                    // Invalid streamed JSON is not a complete tool call. Do not put it in native
                    // replay, where it would require a tool_result the workflow cannot produce.
                    return [];
                }
            }
            return [block];
        });
}

/**
 * Compatibility exception for DeepSeek on Converse: Bedrock returns the tool call as a toolUse block but leaves the
 * model's opening tool-call token at the end of the text before it. Removing it keeps the token out of the replayed
 * conversation, where the model would otherwise see it next to Bedrock's own rendering of the same call. A marker
 * with no toolUse beside it is a call Bedrock could not parse, so that case is logged.
 */
function stripLeakedDeepSeekToolCallMarkers(content: ContentBlock[], model: string, logger: Logger): ContentBlock[] {
    if (!leaksDeepSeekToolCallMarker(model)) return content;
    const stripped = stripDeepSeekToolCallMarkers(content);
    if (stripped !== content && !content.some((block) => block.toolUse)) {
        logger.warn({ model }, '[Bedrock] DeepSeek wrote a tool-call marker without a parsed tool call');
    }
    return stripped;
}

function withBedrockRuntimeScope<T>(iterable: AsyncIterable<T>, scope: BedrockRuntimeExecutorScope): AsyncIterable<T> {
    return {
        async *[Symbol.asyncIterator]() {
            try {
                yield* iterable;
            } finally {
                scope.close();
            }
        },
    };
}

export interface BedrockModelCapabilities {
    name: string;
    canStream: boolean;
}

//Used to get a max_token value when not specified in the model options. Claude requires it to be set.
function maxTokenFallbackClaude(option: StatelessExecutionOptions): number {
    const modelOptions = option.model_options as BedrockClaudeOptions | undefined;
    if (modelOptions && typeof modelOptions.max_tokens === 'number') {
        // Clamp stored/user-provided values to the model's output limit: configs
        // written for a larger-output model (or provider) otherwise pass through
        // verbatim and Bedrock rejects the whole request with a ValidationException.
        const limit = getMaxTokensLimitBedrock(option.model);
        return limit ? Math.min(modelOptions.max_tokens, limit) : modelOptions.max_tokens;
    } else {
        let maxSupportedTokens = getMaxTokensLimitBedrock(option.model) ?? 8192; // Should always return a number for claude, 8192 is to satisfy the TypeScript type checker;
        // Fallback to the default max tokens limit for the model
        if (option.model.includes('claude-3-7-sonnet') && (modelOptions?.thinking_budget_tokens ?? 0) < 48000) {
            maxSupportedTokens = 64000; // Claude 3.7 can go up to 128k with a beta header, but when no max tokens is specified, we default to 64k.
        }
        return maxSupportedTokens;
    }
}

/**
 * User-facing Bedrock error text, shared by the Converse and Messages routes:
 * `[provider] Name: [status] message (Request ID: id)`. A generic name (`Error`, `UnknownError`) is left out.
 */
function formatBedrockErrorMessage(
    provider: string,
    errorName: string | undefined,
    httpStatusCode: number | undefined,
    message: string,
    requestId: string | undefined,
): string {
    let text = httpStatusCode ? `[${httpStatusCode}] ${message}` : message;
    if (errorName && errorName !== 'Error' && errorName !== 'UnknownError') text = `${errorName}: ${text}`;
    if (requestId) text += ` (Request ID: ${requestId})`;
    return `[${provider}] ${text}`;
}

/**
 * The Bedrock exception behind an Anthropic SDK error: the `x-amzn-errortype` response header for HTTP errors
 * (`Name:namespace`), or the camel-cased error type of an exception raised mid-stream (`throttlingException`).
 */
function bedrockExceptionName(error: AnthropicError): string | undefined {
    const headers = (error as { headers?: Headers | null }).headers;
    const fromHeader = headers?.get('x-amzn-errortype')?.split(':')[0];
    if (fromHeader) return fromHeader;
    const type = ((error as { error?: unknown }).error as { error?: { type?: unknown } } | undefined)?.error?.type;
    if (typeof type !== 'string' || !type.endsWith('Exception')) return undefined;
    return type.charAt(0).toUpperCase() + type.slice(1);
}

/**
 * Reports the service tier Bedrock applied, which InvokeModel returns in a response header rather than in the
 * message usage. Wraps the client the shared Claude helpers call, setting `usage.service_tier` from the header.
 */
function withBedrockServiceTier(client: AnthropicBedrock) {
    type StreamArgs = Parameters<AnthropicBedrock['messages']['stream']>;
    type BedrockMessage = Awaited<ReturnType<ReturnType<AnthropicBedrock['messages']['stream']>['finalMessage']>>;
    const applyTier = <T extends { usage: object }>(message: T, tier: string | undefined): T =>
        tier ? { ...message, usage: { ...message.usage, service_tier: tier } } : message;
    return {
        messages: {
            stream(payload: StreamArgs[0], options?: StreamArgs[1]) {
                const stream = client.messages.stream(payload, options);
                const tier = stream.withResponse().then(
                    ({ response }) => response.headers.get('x-amzn-bedrock-service-tier') ?? undefined,
                    () => undefined,
                );
                return {
                    abort: () => stream.abort(),
                    finalMessage: async (): Promise<BedrockMessage> =>
                        applyTier(await stream.finalMessage(), await tier),
                    async *[Symbol.asyncIterator]() {
                        for await (const event of stream) {
                            yield event.type === 'message_start'
                                ? { ...event, message: applyTier(event.message, await tier) }
                                : event;
                        }
                    },
                };
            },
        },
    };
}

/** A Claude prompt for the Messages API, tagged by `formatPrompt` so later steps follow its routing decision. */
export type BedrockClaudePrompt = ClaudePrompt & { _is_claude_messages: true };

export type BedrockPrompt = NovaMessagesPrompt | ConverseRequest | TwelvelabsPegasusRequest | BedrockClaudePrompt;

function isBedrockClaudeModel(model: string): boolean {
    return model.toLowerCase().includes('claude');
}

/**
 * The model a Bedrock identifier names without a lookup: a foundation-model ID or ARN, or a system inference
 * profile (`us.anthropic.claude-…`), whose names AWS defines. Undefined for application inference profiles, custom
 * models and provisioned throughput, whose ARNs carry caller-chosen names.
 */
/** The largest page both listings accept. */
const LISTING_PAGE_SIZE = 1000;

/** Every page of a paginated Bedrock listing: one call returns at most one page and a token for the next. */
async function listAllPages<T>(
    listPage: (nextToken: string | undefined) => Promise<{ items?: T[]; nextToken?: string }>,
): Promise<T[]> {
    const items: T[] = [];
    let nextToken: string | undefined;
    do {
        const page = await listPage(nextToken);
        items.push(...(page.items ?? []));
        nextToken = page.nextToken;
    } while (nextToken);
    return items;
}

function listAllCustomModels(service: Bedrock): Promise<CustomModelSummary[]> {
    return listAllPages(async (nextToken) => {
        const page = await service.listCustomModels({ maxResults: LISTING_PAGE_SIZE, nextToken });
        return { items: page.modelSummaries, nextToken: page.nextToken };
    });
}

/**
 * System-defined and application inference profiles. Each type is requested explicitly because the API does not
 * document which types an unfiltered call returns, and application profiles carry their backing model.
 */
async function listAllInferenceProfiles(service: Bedrock): Promise<InferenceProfileSummary[]> {
    const types = [InferenceProfileType.SYSTEM_DEFINED, InferenceProfileType.APPLICATION];
    const pages = await Promise.all(
        types.map((typeEquals) =>
            listAllPages(async (nextToken) => {
                const page = await service.listInferenceProfiles({
                    typeEquals,
                    maxResults: LISTING_PAGE_SIZE,
                    nextToken,
                });
                return { items: page.inferenceProfileSummaries, nextToken: page.nextToken };
            }),
        ),
    );
    return pages.flat();
}

function namedBedrockModel(model: string): string | undefined {
    if (!model.startsWith('arn:')) return model;
    for (const resource of [':foundation-model/', ':inference-profile/']) {
        const index = model.indexOf(resource);
        if (index >= 0) return model.slice(index + resource.length) || undefined;
    }
    return undefined;
}

/**
 * Claude runs on the Anthropic Messages API over InvokeModel. Conversations started on the Converse API (before
 * this change) continue there, because their stored turns are Converse-shaped.
 */
function usesClaudeMessagesApi(options: Pick<ExecutionOptions, 'model' | 'conversation'>): boolean {
    return isBedrockClaudeModel(options.model) && !isConverseConversation(options.conversation);
}

function isClaudeMessagesPrompt(prompt: BedrockPrompt): prompt is BedrockClaudePrompt {
    return '_is_claude_messages' in prompt && prompt._is_claude_messages === true;
}

type BedrockSystemBlock = NonNullable<ConverseRequest['system']>[number];
type BedrockToolEntry = NonNullable<NonNullable<ConverseRequest['toolConfig']>['tools']>[number];

function formatBedrockBytes(bytes: Uint8Array | string | undefined): string | undefined {
    if (bytes instanceof Uint8Array) {
        return truncateBinaryForDebug(uint8ArrayToBase64ForDebug(bytes));
    }
    if (typeof bytes === 'string') {
        return truncateBinaryForDebug(bytes);
    }
    return bytes;
}

function formatBedrockBytesForDebug(bytes: Uint8Array | string | undefined): Uint8Array {
    // AWS SDK prompt types require Uint8Array here, but the debug prompt returned to
    // Studio must be JSON-safe. Keep the mismatch contained to this conversion.
    return formatBedrockBytes(bytes) as unknown as Uint8Array;
}

function formatBedrockContentBlockForDebug(block: ContentBlock): ContentBlock {
    if (block.image?.source?.bytes) {
        return {
            ...block,
            image: {
                ...block.image,
                source: {
                    ...block.image.source,
                    bytes: formatBedrockBytesForDebug(block.image.source.bytes),
                },
            },
        };
    }
    if (block.document?.source?.bytes) {
        return {
            ...block,
            document: {
                ...block.document,
                source: {
                    ...block.document.source,
                    bytes: formatBedrockBytesForDebug(block.document.source.bytes),
                },
            },
        };
    }
    if (block.video?.source?.bytes) {
        return {
            ...block,
            video: {
                ...block.video,
                source: {
                    ...block.video.source,
                    bytes: formatBedrockBytesForDebug(block.video.source.bytes),
                },
            },
        };
    }
    if (block.toolResult?.content) {
        return {
            ...block,
            toolResult: {
                ...block.toolResult,
                content: block.toolResult.content.map(formatBedrockToolResultContentBlockForDebug),
            },
        };
    }
    return block;
}

function formatBedrockToolResultContentBlockForDebug(block: ToolResultContentBlock): ToolResultContentBlock {
    if (block.image?.source?.bytes) {
        return {
            ...block,
            image: {
                ...block.image,
                source: {
                    ...block.image.source,
                    bytes: formatBedrockBytesForDebug(block.image.source.bytes),
                },
            },
        };
    }
    if (block.document?.source?.bytes) {
        return {
            ...block,
            document: {
                ...block.document,
                source: {
                    ...block.document.source,
                    bytes: formatBedrockBytesForDebug(block.document.source.bytes),
                },
            },
        };
    }
    if (block.video?.source?.bytes) {
        return {
            ...block,
            video: {
                ...block.video,
                source: {
                    ...block.video.source,
                    bytes: formatBedrockBytesForDebug(block.video.source.bytes),
                },
            },
        };
    }
    return block;
}

function formatConversePromptForDebug(prompt: ConverseRequest): ConverseRequest {
    return {
        ...prompt,
        messages: prompt.messages?.map((message) => ({
            ...message,
            content: message.content?.map(formatBedrockContentBlockForDebug),
        })),
    };
}

function formatNovaPromptForDebug(prompt: NovaMessagesPrompt): NovaMessagesPrompt {
    return {
        ...prompt,
        messages: prompt.messages.map((message) => ({
            ...message,
            content: message.content.map((part) => {
                if (!part.image?.source.bytes && !part.video?.source.bytes) {
                    return part;
                }
                return {
                    ...part,
                    image: part.image
                        ? {
                              ...part.image,
                              source: {
                                  ...part.image.source,
                                  bytes: truncateBinaryForDebug(part.image.source.bytes),
                              },
                          }
                        : undefined,
                    video: part.video
                        ? {
                              ...part.video,
                              source: {
                                  ...part.video.source,
                                  bytes: part.video.source.bytes
                                      ? truncateBinaryForDebug(part.video.source.bytes)
                                      : undefined,
                              },
                          }
                        : undefined,
                };
            }),
        })),
    };
}

function formatTwelvelabsPromptForDebug(prompt: TwelvelabsPegasusRequest): TwelvelabsPegasusRequest {
    if (!prompt.mediaSource.base64String) {
        return prompt;
    }
    return {
        ...prompt,
        mediaSource: {
            ...prompt.mediaSource,
            base64String: truncateBinaryForDebug(prompt.mediaSource.base64String),
        },
    };
}

export class BedrockDriver extends AbstractDriver<BedrockDriverOptions, BedrockPrompt> {
    static readonly PROVIDER = Providers.bedrock;

    provider = BedrockDriver.PROVIDER;

    private _executor?: BedrockRuntime;
    private _anthropicService?: AnthropicBedrock;
    private _service?: Bedrock;
    private _service_region?: string;
    constructor(options: BedrockDriverOptions) {
        super(options);
        if (!options.region) {
            throw new Error("No region found. Set the region in the environment's endpoint URL.");
        }
    }

    /**
     * Build a Smithy `requestHandler` config from the driver's
     * `httpTimeout` so AWS SDK calls have a bounded safety timeout instead of
     * using the AWS default (no request timeout).
     * Returns a partial config the SDK merges into its default handler.
     */
    private getBedrockRequestHandlerConfig(httpTimeout?: HttpTimeoutOptions) {
        const timeouts = resolveDriverHttpTimeouts(
            mergeDriverHttpTimeoutOptions(this.options.httpTimeout, httpTimeout),
        );
        return {
            requestTimeout: timeouts.headersTimeout,
            throwOnRequestTimeout: true,
            connectionTimeout: timeouts.connectTimeout,
            socketTimeout: timeouts.bodyTimeout,
        };
    }

    private createExecutor(httpTimeout?: HttpTimeoutOptions) {
        return new BedrockRuntime({
            region: this.options.region,
            credentials: this.options.credentials,
            ...this.authSchemeOptions(),
            requestHandler: this.getBedrockRequestHandlerConfig(httpTimeout),
        });
    }

    /**
     * Configured credentials sign every request, as on the Claude Messages route; otherwise the AWS SDK would
     * prefer an AWS_BEARER_TOKEN_BEDROCK environment token.
     */
    private authSchemeOptions(): { authSchemePreference?: string[] } {
        return this.options.credentials ? { authSchemePreference: ['sigv4'] } : {};
    }

    getExecutor(httpTimeout?: HttpTimeoutOptions) {
        if (httpTimeout) {
            return this.createExecutor(httpTimeout);
        }
        if (!this._executor) {
            this._executor = this.createExecutor();
        }
        return this._executor;
    }

    private getScopedExecutor(options: Pick<ExecutionOptions, 'httpTimeout'>): BedrockRuntimeExecutorScope {
        if (!options.httpTimeout) {
            return {
                executor: this.getExecutor(),
                close: () => undefined,
            };
        }

        const executor = this.getExecutor(options.httpTimeout);
        return {
            executor,
            close: () => executor.destroy(),
        };
    }

    /** Anthropic SDK client for Claude on the Messages API (InvokeModel). */
    private getAnthropicService(): AnthropicBedrock {
        if (!this._anthropicService) {
            const credentials = this.options.credentials;
            const base = {
                awsRegion: this.options.region,
                fetch: this.getDriverFetch(),
                timeout: this.getDriverRequestTimeoutMs(),
                defaultHeaders: claudeApiVersionHeaders(CLAUDE_BEDROCK_API_VERSION),
                // Configured credentials must win over an AWS_BEARER_TOKEN_BEDROCK environment token, which the
                // SDK would otherwise prefer. `null` clears the key, so the client signs with SigV4.
                ...(credentials && { apiKey: null }),
            };
            // Separate calls: the constructor's overloads take static keys or a provider resolver, not a union.
            if (credentials && typeof credentials !== 'function') {
                this._anthropicService = new AnthropicBedrock({
                    ...base,
                    awsAccessKey: credentials.accessKeyId,
                    awsSecretKey: credentials.secretAccessKey,
                    awsSessionToken: credentials.sessionToken,
                });
            } else {
                // Reuse the AWS SDK client's credential provider (the configured one or the default chain), which
                // caches resolved credentials. Captured once, so a released driver never builds a new AWS SDK
                // client while signing.
                const credentialProvider = this.getExecutor().config.credentials;
                this._anthropicService = new AnthropicBedrock({
                    ...base,
                    providerChainResolver: async () => credentialProvider,
                });
            }
        }
        return this._anthropicService;
    }

    /**
     * The stored conversation for a Converse request. A Claude conversation stored by the Messages API cannot
     * continue on a Converse model (switching models mid-conversation is not supported); fail clearly instead of
     * sending a malformed request.
     */
    private converseConversation(options: ExecutionOptions, operation: 'execute' | 'stream'): ConverseRequest {
        if (isMessagesApiConversation(options.conversation)) {
            const message = `The stored conversation is not in Converse format, so it cannot continue on ${options.model}. Start a new conversation.`;
            const cause = new Error(message);
            cause.name = 'ConversationFormatError';
            throw new LlumiverseError(
                message,
                false,
                { provider: this.provider, model: options.model, operation },
                cause,
                400,
                cause.name,
            );
        }
        return deserializeBinaryFromStorage(options.conversation) as ConverseRequest;
    }

    /**
     * The foundation model behind a model identifier. Application inference profiles, custom models and provisioned
     * throughput are addressed by ARNs with caller-chosen names, so their model is read from Bedrock (and cached)
     * rather than inferred from the name. Falls back to the identifier when the lookup fails.
     */
    private async resolveBaseModel(model: string, signal?: AbortSignal): Promise<string> {
        const named = namedBedrockModel(model);
        if (named) return named;
        const region = this.extractRegion(model, this.options.region);
        const cacheKey = `${region}:${model}`;
        const cached = baseModelCache.get(cacheKey);
        if (cached) return cached;
        const service = this.getService(region);
        const requestOptions = signal ? { abortSignal: signal } : undefined;
        try {
            const underlying = model.includes(':application-inference-profile/')
                ? (await service.getInferenceProfile({ inferenceProfileIdentifier: model }, requestOptions)).models?.[0]
                      ?.modelArn
                : model.includes(':custom-model/')
                  ? (await service.getCustomModel({ modelIdentifier: model }, requestOptions)).baseModelArn
                  : model.includes(':provisioned-model/')
                    ? (await service.getProvisionedModelThroughput({ provisionedModelId: model }, requestOptions))
                          .modelArn
                    : undefined;
            const resolved =
                underlying && underlying !== model ? await this.resolveBaseModel(underlying, signal) : model;
            baseModelCache.set(cacheKey, resolved);
            return resolved;
        } catch (error) {
            signal?.throwIfAborted();
            this.logger.warn(
                { err: error, model, region },
                'Could not resolve the Bedrock base model; using its identifier',
            );
            return model;
        }
    }

    /**
     * The model that identifies the family on the Converse route. Only GLM effort reads the backing model there, so the
     * lookup runs only when an effort is supplied. When the backing model of an opaque ARN cannot be resolved, the
     * effort cannot be attributed to GLM and is not sent; that is logged without the option values.
     */
    private async converseBaseModel(options: ExecutionOptions, signal?: AbortSignal): Promise<string> {
        const modelOptions = options.model_options as BedrockConverseOptions | undefined;
        if (modelOptions?.effort === undefined && modelOptions?.reasoning_effort === undefined) return options.model;
        const baseModel = await this.resolveBaseModel(options.model, signal);
        if (baseModel === options.model && namedBedrockModel(options.model) === undefined) {
            logModelOptionException(
                this.logger,
                options.model,
                modelOptions,
                ['effort', 'reasoning_effort'],
                'bedrock_base_model_unresolved',
            );
        }
        return baseModel;
    }

    /**
     * Execution options for the Claude Messages route: the resolved base model for Claude's model checks (the request
     * still names the caller's identifier), with the Bedrock output-limit clamp applied.
     */
    private async claudeMessagesOptions(options: ExecutionOptions, signal?: AbortSignal): Promise<ExecutionOptions> {
        const resolved = { ...options, model: await this.resolveBaseModel(options.model, signal) };
        const modelOptions = options.model_options as BedrockClaudeOptions | undefined;
        const maxTokens = this.clampedClaudeMaxTokens(resolved);
        return { ...resolved, model_options: { ...modelOptions, max_tokens: maxTokens } as ModelOptions };
    }

    /**
     * Compatibility exception: retain the existing Claude output-limit clamp (see maxTokenFallbackClaude),
     * logging when it changes the caller's value.
     */
    private clampedClaudeMaxTokens(options: StatelessExecutionOptions): number {
        const modelOptions = options.model_options as BedrockClaudeOptions | undefined;
        const maxTokens = maxTokenFallbackClaude(options);
        if (modelOptions?.max_tokens !== undefined && modelOptions.max_tokens !== maxTokens) {
            logModelOptionException(this.logger, options.model, modelOptions, ['max_tokens'], 'claude_output_limit');
        }
        return maxTokens;
    }

    /** Transport options for the Claude Messages route; the service tier is an InvokeModel header. */
    private claudeTransportOptions(options: ExecutionOptions, signal?: AbortSignal) {
        const serviceTier = getBedrockServiceTier(options.model_options);
        return {
            ...this.getDriverRequestOptions(options, signal),
            ...(serviceTier && { headers: { 'X-Amzn-Bedrock-Service-Tier': serviceTier } }),
        };
    }

    getService(region: string = this.options.region) {
        if (!this._service || this._service_region !== region) {
            this._service = new Bedrock({
                region: region,
                credentials: this.options.credentials,
                ...this.authSchemeOptions(),
                requestHandler: this.getBedrockRequestHandlerConfig(),
            });
            this._service_region = region;
        }
        return this._service;
    }

    protected async formatPrompt(segments: PromptSegment[], opts: ExecutionOptions): Promise<BedrockPrompt> {
        if (opts.model.includes('canvas')) {
            return await formatNovaPrompt(segments, opts.result_schema);
        }
        if (opts.model.includes('twelvelabs.pegasus')) {
            return await formatTwelvelabsPegasusPrompt(segments, opts);
        }
        const baseModel = await this.resolveBaseModel(opts.model);
        if (usesClaudeMessagesApi({ ...opts, model: baseModel })) {
            const claudeOptions = { ...opts, model: baseModel };
            const claudePrompt = await formatClaudePrompt(segments, claudeOptions, this.logger, {
                nativeResultSchema: usesClaudeNativeResultSchema(claudeOptions),
            });
            return { ...claudePrompt, _is_claude_messages: true };
        }
        return await formatConversePrompt(segments, opts);
    }

    public formatDebugPrompt(prompt: BedrockPrompt): BedrockPrompt {
        if ('mediaSource' in prompt) {
            return formatTwelvelabsPromptForDebug(prompt);
        }
        if ('modelId' in prompt) {
            return formatConversePromptForDebug(prompt);
        }
        if (isClaudeMessagesPrompt(prompt)) {
            return { ...formatClaudeDebugPrompt(prompt), _is_claude_messages: true };
        }
        return formatNovaPromptForDebug(prompt);
    }

    /**
     * Format AWS Bedrock errors into LlumiverseError with proper status codes and retryability.
     *
     * AWS SDK errors provide:
     * - error.name: The exception type (e.g., "ThrottlingException")
     * - error.$metadata.httpStatusCode: The HTTP status code
     * - error.$metadata.requestId: The AWS request ID for tracking
     * - error.$fault: "client" or "server" indicating error category
     *
     * @param error - The AWS SDK error
     * @param context - Context about where the error occurred
     * @returns A standardized LlumiverseError
     */
    public formatLlumiverseError(error: unknown, context: LlumiverseErrorContext): LlumiverseError {
        // Claude on the Messages API fails with Anthropic SDK errors.
        if (isAnthropicSdkError(error)) {
            return this.formatClaudeMessagesError(error, context);
        }
        // Check if it's an AWS SDK error with $metadata
        const awsError = error as AwsSdkError;
        const hasMetadata = awsError?.$metadata !== undefined;

        if (!hasMetadata) {
            // Not an AWS SDK error, use default handling
            return super.formatLlumiverseError(error, context);
        }

        // Extract AWS-specific fields
        const errorName = awsError.name || 'UnknownError';
        const httpStatusCode = awsError.$metadata?.httpStatusCode;
        const requestId = awsError.$metadata?.requestId;
        const fault = awsError.$fault; // "client" or "server"

        // Extract error message - handle both Error instances and plain objects
        let message: string;
        if (error instanceof Error) {
            message = error.message;
        } else if (typeof awsError.message === 'string') {
            message = awsError.message;
        } else {
            message = String(error);
        }

        // Determine retryability based on AWS error types
        const retryable = this.isBedrockErrorRetryable(errorName, httpStatusCode, fault);

        return new LlumiverseError(
            formatBedrockErrorMessage(this.provider, errorName, httpStatusCode, message, requestId),
            retryable,
            context,
            error,
            httpStatusCode, // Only set code if we have numeric status code
            errorName, // Preserve AWS error name
        );
    }

    /**
     * Format an Anthropic SDK error from the Messages API route, applying the Bedrock retry rules when Bedrock
     * names the exception (e.g. ServiceQuotaExceededException arrives as an HTTP 400).
     */
    private formatClaudeMessagesError(error: AnthropicError, context: LlumiverseErrorContext): LlumiverseError {
        const formatted = formatAnthropicLlumiverseError(error, context);
        const apiError = error as { status?: number; error?: unknown; headers?: Headers | null };
        const exceptionName = bedrockExceptionName(error);
        const requestId = apiError.headers?.get('x-amzn-requestid') ?? undefined;
        if (!exceptionName) {
            let message = formatted.message;
            // A connection error wraps the real failure, e.g. a credential provider that could not assume its role.
            const cause = error.cause instanceof Error ? error.cause : undefined;
            if (cause && !message.includes(cause.message)) message = `${message}: ${cause.message}`;
            if (requestId && !message.includes(requestId)) message = `${message} (Request ID: ${requestId})`;
            // An AWS SDK failure (e.g. STS AccessDenied) is classified as on the Converse route, not as a connection
            // error, so a misconfigured role fails fast.
            const aws = (cause as AwsSdkError | undefined)?.$metadata
                ? this.formatLlumiverseError(cause, context)
                : undefined;
            return new LlumiverseError(
                message,
                aws ? aws.retryable : formatted.retryable,
                context,
                error,
                aws?.code ?? formatted.code,
                aws?.name ?? formatted.name,
            );
        }
        // Exceptions raised mid-stream (no HTTP status) that the Bedrock rules do not list are client faults,
        // non-retryable as on the Converse route.
        const retryable =
            this.isBedrockErrorRetryable(exceptionName, undefined, undefined) ??
            (apiError.status === undefined ? false : formatted.retryable);
        // HTTP errors carry { message }; exceptions raised mid-stream carry { error: { type, message } }.
        const body = apiError.error as { message?: unknown; error?: { message?: unknown } } | undefined;
        const bodyMessage = body?.message ?? body?.error?.message;
        const message = formatBedrockErrorMessage(
            this.provider,
            exceptionName,
            apiError.status,
            typeof bodyMessage === 'string' ? bodyMessage : error.message,
            requestId,
        );
        return new LlumiverseError(message, retryable, context, error, formatted.code, exceptionName);
    }

    /**
     * Determine if a Bedrock error is retryable based on error type and status.
     *
     * Retryable errors:
     * - ThrottlingException: Rate limit exceeded, retry with backoff
     * - ServiceUnavailableException: Service temporarily down
     * - InternalServerException: Server-side error
     * - ServiceQuotaExceededException: Quota exhausted, may recover
     * - 5xx status codes: Server errors
     * - 429, 408 status codes: Rate limit, timeout
     *
     * Non-retryable errors:
     * - ValidationException: Invalid request parameters
     * - AccessDeniedException: Authentication/authorization failure
     * - ResourceNotFoundException: Resource doesn't exist
     * - ConflictException: Resource state conflict
     * - ResourceInUseException: Resource locked by another operation
     * - 4xx status codes (except 429, 408): Client errors
     *
     * @param errorName - The AWS error name (e.g., "ThrottlingException")
     * @param httpStatusCode - The HTTP status code if available
     * @param fault - The fault type ("client" or "server")
     * @returns True if retryable, false if not retryable, undefined if unknown
     */
    private isBedrockErrorRetryable(
        errorName: string,
        httpStatusCode: number | undefined,
        fault: string | undefined,
    ): boolean | undefined {
        // Check specific AWS error types first
        switch (errorName) {
            // Retryable errors
            case 'ThrottlingException':
            case 'ServiceUnavailableException':
            case 'InternalServerException':
            case 'ServiceQuotaExceededException':
                return true;

            // Non-retryable errors
            case 'ValidationException':
            case 'AccessDeniedException':
            case 'ResourceNotFoundException':
            case 'ConflictException':
            case 'ResourceInUseException':
            case 'TooManyTagsException':
                return false;
        }

        // If we have HTTP status code, use it
        if (httpStatusCode !== undefined) {
            if (httpStatusCode === 429 || httpStatusCode === 408) return true; // Rate limit, timeout
            if (httpStatusCode === 529) return true; // Overloaded
            if (httpStatusCode >= 500 && httpStatusCode < 600) return true; // Server errors
            if (httpStatusCode >= 400 && httpStatusCode < 500) return false; // Client errors
        }

        // Fall back to fault type
        if (fault === 'server') return true;
        if (fault === 'client') return false;

        // Unknown error type - let consumer decide retry strategy
        return undefined;
    }

    getExtractedExecution(
        result: ConverseResponse & Partial<Pick<ConverseCommandOutput, '$metadata'>>,
        _prompt?: BedrockPrompt,
        options?: ExecutionOptions,
    ): CompletionChunkObject {
        let resultText = '';
        let reasoning = '';

        if (options?.model.toLowerCase().includes('claude')) {
            logClaudeTruncation(this.logger, result.stopReason, { provider: this.provider, model: options.model });
        }
        if (options && result.stopReason && CONVERSE_REFUSAL_STOP_REASONS.has(result.stopReason)) {
            logModelRefusal(this.logger, {
                provider: this.provider,
                model: options.model,
                streaming: false,
                finish_reason: converseFinishReason(result.stopReason),
                provider_finish_reason: result.stopReason,
                response_id: result.$metadata?.requestId,
                details: {
                    additionalModelResponseFields: result.additionalModelResponseFields,
                } satisfies Pick<ConverseResponse, 'additionalModelResponseFields'>,
            });
        }

        if (result.output?.message?.content) {
            for (const content of result.output.message.content) {
                // Get text output
                if (content.text) {
                    // DeepSeek compatibility exception: see stripLeakedDeepSeekToolCallMarkers.
                    resultText +=
                        options && leaksDeepSeekToolCallMarker(options.model)
                            ? stripDeepSeekToolCallMarker(content.text)
                            : content.text;
                } else if (content.reasoningContent) {
                    // Encrypted redactedContent belongs only in native conversation replay, never visible output.
                    // Extract reasoning content if include_thoughts is true, or if it's a
                    // reasoning-only model (e.g. DeepSeek R1) that returns no text blocks
                    const claudeOptions = options?.model_options as BedrockClaudeOptions;
                    const isReasoningModel = options?.model?.includes('deepseek') && options?.model?.includes('r1');
                    if (claudeOptions?.include_thoughts || isReasoningModel) {
                        if (content.reasoningContent.reasoningText) {
                            reasoning += content.reasoningContent.reasoningText.text;
                        }
                    } else {
                        this.logger.info('[Bedrock] Not outputting reasoning content as include_thoughts is false');
                    }
                } else {
                    // Get content block type
                    const type = Object.keys(content).find(
                        (key) => key !== '$unknown' && content[key as keyof typeof content] !== undefined,
                    );
                    this.logger.info({ type }, '[Bedrock] Unsupported content response type:');
                }
            }

            // Add spacing if we have reasoning content
            if (reasoning) {
                reasoning += '\n\n';
            }
        }

        const completionResult: CompletionChunkObject = {
            result: reasoning + resultText ? [{ type: 'text', value: reasoning + resultText }] : [],
            token_usage: converseTokenUsage(result.usage) ?? {},
            service_tier: result.serviceTier?.type,
            finish_reason: converseFinishReason(result.stopReason),
        };

        return completionResult;
    }

    getExtractedStream(
        result: ConverseStreamOutput,
        _prompt?: BedrockPrompt,
        options?: ExecutionOptions,
        streamingToolBlocks?: Map<number, { id: string; name: string }>,
        requestId?: string,
        markerFilter?: DeepSeekToolCallMarkerFilter,
    ): CompletionChunkObject {
        let output: string = '';
        let reasoning: string = '';
        let stop_reason = '';
        let token_usage: ExecutionTokenUsage | undefined;
        let tool_use: ToolUse<unknown>[] | undefined;

        // Check if we should include thoughts (always true for reasoning-only models like DeepSeek R1)
        const isReasoningModel = options?.model?.includes('deepseek') && options?.model?.includes('r1');
        const shouldIncludeThoughts =
            isReasoningModel || (options && (options.model_options as BedrockClaudeOptions)?.include_thoughts);

        // Handle content block start events (for reasoning blocks and tool use)
        if (result.contentBlockStart) {
            if (
                result.contentBlockStart.start &&
                'toolUse' in result.contentBlockStart.start &&
                result.contentBlockStart.start.toolUse
            ) {
                // Register new tool call block and emit an initial chunk so the accumulator can track it by id
                const toolUseStart = result.contentBlockStart.start.toolUse;
                const blockIndex = result.contentBlockStart.contentBlockIndex ?? -1;
                const id = toolUseStart.toolUseId ?? '';
                const name = toolUseStart.name ?? '';
                streamingToolBlocks?.set(blockIndex, { id, name });
                tool_use = [{ id, tool_name: name, tool_input: '' }];
            }
        }

        // Handle content block deltas (text, reasoning, and tool use)
        if (result.contentBlockDelta) {
            const delta = result.contentBlockDelta.delta;
            if (delta?.toolUse) {
                // Emit tool input chunk; the accumulator in DefaultCompletionStream concatenates these strings
                const blockIndex = result.contentBlockDelta.contentBlockIndex ?? -1;
                const toolBlock = streamingToolBlocks?.get(blockIndex);
                if (toolBlock && delta.toolUse.input !== undefined) {
                    tool_use = [{ id: toolBlock.id, tool_name: '', tool_input: delta.toolUse.input }];
                }
            } else if (delta?.text) {
                output = markerFilter
                    ? markerFilter.push(result.contentBlockDelta.contentBlockIndex ?? -1, delta.text)
                    : delta.text;
            } else if (delta?.reasoningContent && shouldIncludeThoughts) {
                if (delta.reasoningContent.text) {
                    reasoning = delta.reasoningContent.text;
                } else if (delta.reasoningContent.signature) {
                    // Handle signature updates for reasoning content - end of thinking
                    reasoning = '\n\n';
                    // Putting logging here so it only triggers once.
                    this.logger.info('[Bedrock] Not outputting reasoning content as include_thoughts is false');
                }
            } else if (delta) {
                // Get content block type
                const type = Object.keys(delta).find(
                    (key) => key !== '$unknown' && (delta as unknown as Record<string, unknown>)[key] !== undefined,
                );
                this.logger.info({ type }, '[Bedrock] Unsupported content response type:');
            }
        }

        // Handle content block stop events
        if (result.contentBlockStop) {
            // Clean up tool block tracking entry
            const blockIndex = result.contentBlockStop.contentBlockIndex ?? -1;
            streamingToolBlocks?.delete(blockIndex);
            if (markerFilter) output = markerFilter.stop(blockIndex);
            // Add minimal spacing for reasoning blocks if not already present
            if (reasoning && !reasoning.endsWith('\n\n') && shouldIncludeThoughts) {
                reasoning += '\n\n';
            }
        }

        if (result.messageStop) {
            stop_reason = result.messageStop.stopReason ?? '';
            if (markerFilter) output += markerFilter.flush();
            if (options?.model.toLowerCase().includes('claude')) {
                logClaudeTruncation(this.logger, stop_reason, { provider: this.provider, model: options.model });
            }
            if (options && CONVERSE_REFUSAL_STOP_REASONS.has(stop_reason)) {
                logModelRefusal(this.logger, {
                    provider: this.provider,
                    model: options.model,
                    streaming: true,
                    finish_reason: converseFinishReason(stop_reason),
                    provider_finish_reason: stop_reason,
                    response_id: requestId,
                    details: {
                        additionalModelResponseFields: result.messageStop.additionalModelResponseFields,
                    } satisfies Pick<MessageStopEvent, 'additionalModelResponseFields'>,
                });
            }
        }

        if (result.metadata) {
            token_usage = converseTokenUsage(result.metadata.usage) ?? {};
        }

        const completionResult: CompletionChunkObject = {
            result: reasoning + output ? [{ type: 'text', value: reasoning + output }] : [],
            token_usage: token_usage,
            service_tier: result.metadata?.serviceTier?.type,
            finish_reason: converseFinishReason(stop_reason),
            tool_use,
        };

        return completionResult;
    }

    extractRegion(modelString: string, defaultRegion: string): string {
        // Match region in full ARN pattern
        const arnMatch = modelString.match(/arn:aws[^:]*:bedrock:([^:]+):/);
        if (arnMatch) {
            return arnMatch[1];
        }

        // Match common AWS regions directly in string
        const regionMatch = modelString.match(
            /(?:us|eu|ap|sa|ca|me|af)[-](east|west|central|south|north|southeast|southwest|northeast|northwest)[-][1-9]/,
        );
        if (regionMatch) {
            return regionMatch[0];
        }

        return defaultRegion;
    }

    private async getCanStream(model: string, type: BedrockModelType, signal?: AbortSignal): Promise<boolean> {
        let canStream: boolean = false;
        let error: unknown = null;
        const region = this.extractRegion(model, this.options.region);
        const requestOptions = signal ? { abortSignal: signal } : undefined;
        if (type === BedrockModelType.FoundationModel || type === BedrockModelType.Unknown) {
            try {
                // Regionless foundation-model references are portable catalog IDs, but AWS's
                // discovery endpoint requires a regional ARN or the bare foundation-model ID.
                const modelIdentifier = model.replace(/^arn:aws[^:]*:bedrock:::foundation-model\//, '');
                const response = await this.getService(region).getFoundationModel({ modelIdentifier }, requestOptions);
                canStream = response.modelDetails?.responseStreamingSupported ?? false;
                return canStream;
            } catch (e) {
                signal?.throwIfAborted();
                error = e;
            }
        }
        if (type === BedrockModelType.InferenceProfile || type === BedrockModelType.Unknown) {
            try {
                const response = await this.getService(region).getInferenceProfile(
                    { inferenceProfileIdentifier: model },
                    requestOptions,
                );
                canStream = await this.getCanStream(
                    response.models?.[0].modelArn ?? '',
                    BedrockModelType.FoundationModel,
                    signal,
                );
                return canStream;
            } catch (e) {
                signal?.throwIfAborted();
                error = e;
            }
        }
        if (type === BedrockModelType.CustomModel || type === BedrockModelType.Unknown) {
            try {
                const response = await this.getService(region).getCustomModel(
                    { modelIdentifier: model },
                    requestOptions,
                );
                canStream = await this.getCanStream(
                    response.baseModelArn ?? '',
                    BedrockModelType.FoundationModel,
                    signal,
                );
                return canStream;
            } catch (e) {
                signal?.throwIfAborted();
                error = e;
            }
        }
        if (error) {
            // The caller's model ARN or access is the usual cause; streaming is simply not used.
            this.logger.warn({ err: error, model, region }, 'Error on canStream check; not streaming');
        }
        return canStream;
    }

    protected async canStream(options: ExecutionOptions, signal?: AbortSignal): Promise<boolean> {
        // // TwelveLabs Pegasus supports streaming according to the documentation
        // if (options.model.includes("twelvelabs.pegasus")) {
        //     return true;
        // }

        const cacheKey = `${this.extractRegion(options.model, this.options.region)}:${options.model}`;
        let canStream = supportStreamingCache.get(cacheKey);
        if (canStream == null) {
            let type = BedrockModelType.Unknown;
            if (options.model.includes('foundation-model')) {
                type = BedrockModelType.FoundationModel;
            } else if (options.model.includes('inference-profile')) {
                type = BedrockModelType.InferenceProfile;
            } else if (options.model.includes('custom-model')) {
                type = BedrockModelType.CustomModel;
            }
            canStream = await this.getCanStream(options.model, type, signal);
            signal?.throwIfAborted();
            supportStreamingCache.set(cacheKey, canStream);
        }
        return canStream;
    }

    /**
     * Build conversation context after streaming completion.
     * Reconstructs the assistant message from accumulated results and applies stripping.
     */
    buildStreamingConversation(
        prompt: BedrockPrompt,
        result: unknown[],
        toolUse: unknown[] | undefined,
        options: ExecutionOptions,
    ): ConverseRequest | ClaudePrompt | undefined {
        if (isClaudeMessagesPrompt(prompt)) {
            return buildClaudeStreamingConversation(prompt, result, toolUse, options, this.provider);
        }
        // Only handle ConverseRequest prompts (not NovaMessagesPrompt or TwelvelabsPegasusRequest)
        if (options.model.includes('canvas') || options.model.includes('twelvelabs.pegasus')) {
            return undefined;
        }

        const conversePrompt = prompt as ConverseRequest;
        const completionResults = result as CompletionResult[];

        // Convert accumulated results to text content for assistant message
        const textContent = completionResults
            .map((r) => {
                switch (r.type) {
                    case 'text':
                        return r.value;
                    case 'thoughts':
                        return '';
                    case 'json':
                        return typeof r.value === 'string' ? r.value : JSON.stringify(r.value);
                    case 'image':
                        // Skip images in conversation - they're in the result
                        return '';
                    case 'audio':
                    case 'video':
                        return '';
                    default: {
                        const _exhaustive: never = r;
                        return String(_exhaustive);
                    }
                }
            })
            .join('');

        // Deserialize any base64-encoded binary data back to Uint8Array
        const incomingConversation = deserializeBinaryFromStorage(options.conversation) as ConverseRequest;

        // Start with the conversation from options combined with the prompt
        let conversation = updateConversation(incomingConversation, conversePrompt);

        // Build assistant message content
        const messageContent: ContentBlock[] = [];
        if (textContent) {
            messageContent.push({ text: textContent });
        }
        // Add tool use blocks if present
        if (toolUse && toolUse.length > 0) {
            for (const tool of toolUse as ToolUse[]) {
                messageContent.push({
                    toolUse: {
                        toolUseId: tool.id,
                        name: tool.tool_name,
                        input: tool.tool_input,
                    },
                });
            }
        }

        // Add assistant message
        const assistantMessage: ConverseRequest = {
            messages: [
                // An empty turn is dropped by updateConversation: Converse rejects blank content.
                { content: messageContent, role: 'assistant' },
            ],
            modelId: conversePrompt.modelId,
        };
        conversation = updateConversation(conversation, assistantMessage);

        // Increment turn counter, from the turn the stored conversation reached
        conversation = incrementConversationTurn(
            setConversationMeta(conversation, getConversationMeta(options.conversation)),
        ) as ConverseRequest;

        // Apply stripping based on options
        const currentTurn = getConversationMeta(conversation).turnNumber;
        const stripOptions = {
            keepForTurns: options.stripImagesAfterTurns ?? Infinity,
            currentTurn,
            textMaxTokens: options.stripTextMaxTokens,
            // The latest request keeps its images, text and heartbeats while the model works on it.
            preserveSubtree: preserveBedrockActiveTurn(conversation),
        };
        let processedConversation = stripBinaryFromConversation(conversation, stripOptions);
        const preserveSubtree = preserveBedrockActiveTurn(processedConversation);
        processedConversation = truncateLargeTextInConversation(processedConversation, {
            ...stripOptions,
            preserveSubtree,
        });
        processedConversation = stripHeartbeatsFromConversation(processedConversation, {
            keepForTurns: options.stripHeartbeatsAfterTurns ?? 1,
            currentTurn,
            preserveSubtree,
        });

        return processedConversation as ConverseRequest;
    }

    async requestTextCompletion(
        prompt: BedrockPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        // Handle Twelvelabs Pegasus models
        if (options.model.includes('twelvelabs.pegasus')) {
            return this.requestTwelvelabsPegasusCompletion(prompt as TwelvelabsPegasusRequest, options, signal);
        }
        if (isClaudeMessagesPrompt(prompt)) {
            return executeClaudeCompletion(
                withBedrockServiceTier(this.getAnthropicService()),
                prompt,
                await this.claudeMessagesOptions(options, signal),
                this.logger,
                this.provider,
                this.claudeTransportOptions(options, signal),
                options.model,
            );
        }

        // Handle other Bedrock models that use Converse API
        const conversePrompt = prompt as ConverseRequest;

        // Deserialize any base64-encoded binary data back to Uint8Array before API call
        const incomingConversation = this.converseConversation(options, 'execute');
        const conversation = updateConversation(incomingConversation, conversePrompt);

        const payload = this.preparePayload(conversation, options, await this.converseBaseModel(options, signal));
        const executorScope = this.getScopedExecutor(options);

        let res: ConverseResponse;
        try {
            res = signal
                ? await executorScope.executor.converse({ ...payload }, { abortSignal: signal })
                : await executorScope.executor.converse({ ...payload });
        } finally {
            executorScope.close();
        }

        const responseMsg = res.output?.message ?? { content: [], role: 'assistant' };
        const assistantMsg = {
            ...responseMsg,
            content: stripLeakedDeepSeekToolCallMarkers(responseMsg.content ?? [], options.model, this.logger),
        };
        const processedConversation = finalizeBedrockConversation(conversation, assistantMsg, options);

        let tool_use: ToolUse<unknown>[] | undefined;
        //Get tool requests, we check tool use regardless of finish reason, as you can hit length and still get a valid response.
        tool_use = res.output?.message?.content?.reduce((tools: ToolUse<unknown>[], c) => {
            if (c.toolUse) {
                tools.push({
                    tool_name: c.toolUse.name ?? '',
                    tool_input: c.toolUse.input,
                    id: c.toolUse.toolUseId ?? '',
                } satisfies ToolUse<unknown>);
            }
            return tools;
        }, []);
        //If no tools were used, set to undefined
        if (tool_use && tool_use.length === 0) {
            tool_use = undefined;
        }

        const completion = {
            ...this.getExtractedExecution(res, conversePrompt, options),
            original_response: options.include_original_response ? res : undefined,
            conversation: processedConversation,
            tool_use: tool_use,
        };

        return completion;
    }

    private async requestTwelvelabsPegasusCompletion(
        prompt: TwelvelabsPegasusRequest,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        const executorScope = this.getScopedExecutor(options);

        let res: InvokeModelCommandOutput;
        try {
            const request = {
                modelId: options.model,
                contentType: 'application/json',
                accept: 'application/json',
                body: JSON.stringify(prompt),
                serviceTier: getBedrockServiceTier(options.model_options),
            };
            res = signal
                ? await executorScope.executor.invokeModel(request, { abortSignal: signal })
                : await executorScope.executor.invokeModel(request);
        } finally {
            executorScope.close();
        }

        const decoder = new TextDecoder();
        const body = decoder.decode(res.body);
        const result = JSON.parse(body) as TwelvelabsPegasusResponse;

        return {
            result: result.message ? [{ type: 'text' as const, value: result.message }] : [],
            service_tier: res.serviceTier,
            finish_reason: pegasusFinishReason(result),
            token_usage: pegasusTokenUsage(result),
            original_response: options.include_original_response ? result : undefined,
        };
    }

    private async requestTwelvelabsPegasusCompletionStream(
        prompt: TwelvelabsPegasusRequest,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<DriverCompletionStream> {
        const executorScope = this.getScopedExecutor(options);
        try {
            const request = {
                modelId: options.model,
                contentType: 'application/json',
                accept: 'application/json',
                body: JSON.stringify(prompt),
                serviceTier: getBedrockServiceTier(options.model_options),
            };
            const res = signal
                ? await executorScope.executor.invokeModelWithResponseStream(request, {
                      abortSignal: signal,
                  })
                : await executorScope.executor.invokeModelWithResponseStream(request);

            if (!res.body) {
                throw new Error('[Bedrock] Stream not found in response');
            }

            const stream = transformAsyncIterator(res.body, (chunk) => {
                if (chunk.chunk?.bytes) {
                    const decoder = new TextDecoder();
                    const body = decoder.decode(chunk.chunk.bytes);

                    try {
                        const result = JSON.parse(body) as TwelvelabsPegasusResponse & { delta?: string };

                        return {
                            result:
                                result.delta || result.message
                                    ? [{ type: 'text' as const, value: result.delta || result.message || '' }]
                                    : [],
                            finish_reason: pegasusFinishReason(result),
                            service_tier: res.serviceTier,
                        } satisfies CompletionChunkObject;
                    } catch {
                        // If JSON parsing fails, return empty chunk
                        return {
                            result: [],
                            service_tier: res.serviceTier,
                        } satisfies CompletionChunkObject;
                    }
                }

                return {
                    result: [],
                    service_tier: res.serviceTier,
                } satisfies CompletionChunkObject;
            });
            return withBedrockRuntimeScope(stream, executorScope);
        } catch (err) {
            executorScope.close();
            throw err;
        }
    }

    async requestTextCompletionStream(
        prompt: BedrockPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<DriverCompletionStream> {
        // Handle Twelvelabs Pegasus models
        if (options.model.includes('twelvelabs.pegasus')) {
            return this.requestTwelvelabsPegasusCompletionStream(prompt as TwelvelabsPegasusRequest, options, signal);
        }
        if (isClaudeMessagesPrompt(prompt)) {
            return streamClaudeCompletion(
                withBedrockServiceTier(this.getAnthropicService()),
                prompt,
                await this.claudeMessagesOptions(options, signal),
                this.logger,
                this.provider,
                this.claudeTransportOptions(options, signal),
                options.model,
            );
        }

        // Handle other Bedrock models that use Converse API
        const conversePrompt = prompt as ConverseRequest;

        // Include conversation history (same as non-streaming)
        // Deserialize any base64-encoded binary data back to Uint8Array before API call
        const incomingConversation = this.converseConversation(options, 'stream');
        const conversation = updateConversation(incomingConversation, conversePrompt);

        const payload = this.preparePayload(conversation, options, await this.converseBaseModel(options, signal));
        const executorScope = this.getScopedExecutor(options);
        const response = signal
            ? executorScope.executor.converseStream({ ...payload }, { abortSignal: signal })
            : executorScope.executor.converseStream({ ...payload });
        return response
            .then((res) => {
                const stream = res.stream;

                if (!stream) {
                    throw new Error('[Bedrock] Stream not found in response');
                }

                const streamingToolBlocks = new Map<number, { id: string; name: string }>();
                const nativeBlocks = new Map<number, ContentBlock>();
                // DeepSeek compatibility exception: see stripLeakedDeepSeekToolCallMarkers.
                const markerFilter = leaksDeepSeekToolCallMarker(options.model)
                    ? new DeepSeekToolCallMarkerFilter()
                    : undefined;
                // A complete Converse stream always sends `messageStop`, which carries the stop reason.
                let messageStopReceived = false;
                const transformedStream = transformAsyncIterator(stream, (streamSegment: ConverseStreamOutput) => {
                    if (streamSegment.messageStop) messageStopReceived = true;
                    collectBedrockNativeStreamBlock(nativeBlocks, streamSegment);
                    return this.getExtractedStream(
                        streamSegment,
                        conversePrompt,
                        options,
                        streamingToolBlocks,
                        res.$metadata?.requestId,
                        markerFilter,
                    );
                });
                const scoped = withBedrockRuntimeScope(transformedStream, executorScope);
                return Object.assign(scoped, {
                    finishSignalReceived: () => messageStopReceived,
                    finalizeConversation: () =>
                        finalizeBedrockConversation(
                            conversation,
                            {
                                role: 'assistant',
                                content: stripLeakedDeepSeekToolCallMarkers(
                                    finalizeBedrockNativeBlocks(nativeBlocks),
                                    options.model,
                                    this.logger,
                                ),
                            },
                            options,
                        ),
                });
            })
            .catch((err) => {
                executorScope.close();
                this.logger.error({ error: err }, '[Bedrock] Failed to stream');
                throw err;
            });
    }

    /**
     * @param baseModel The foundation model behind `options.model` (see resolveBaseModel). The request still names
     * `options.model`; the base model only identifies the family where an opaque ARN cannot.
     */
    preparePayload(prompt: ConverseRequest, options: ExecutionOptions, baseModel: string = options.model) {
        const model_options: TextFallbackOptions = (options.model_options as TextFallbackOptions) ?? {
            _option_id: 'text-fallback',
        };
        const privateToolOptions = model_options as typeof model_options & {
            tool_choice?: 'auto' | 'none' | 'any' | 'required';
            required_tool_name?: string;
        };
        const forcedToolRequested =
            privateToolOptions.required_tool_name !== undefined ||
            privateToolOptions.tool_choice === 'required' ||
            privateToolOptions.tool_choice === 'any';
        const tool_defs = getToolDefinitions(options.tools);
        if (forcedToolRequested && !tool_defs?.length) {
            throw createToolChoiceConfigurationError(
                'A forced Bedrock tool turn requires at least one tool definition.',
                { provider: this.provider, model: options.model, operation: 'stream' },
            );
        }

        let additionalField: Record<string, unknown> = {};
        let supportsJSONPrefill = false;

        // Resolve thinking, effort, and sampling restrictions using shared Claude helper
        const claudeThinking = resolveClaudeThinking(
            options.model,
            options.model_options as BedrockClaudeOptions | undefined,
            options.model.includes('claude') ? this.logger : undefined,
        );
        const claudeVersion = parseClaudeVersion(options.model);
        const onlySupportsAdaptiveThinking = claudeVersion?.variant === 'fable' || claudeVersion?.variant === 'mythos';
        const useAutomaticToolChoiceForAdaptiveClaude =
            options.model.includes('claude') && forcedToolRequested && onlySupportsAdaptiveThinking;
        // Bedrock only permits auto/none tool choice while thinking is active. Disable thinking
        // for the constrained turn on models that support the disabled form. Adaptive-only
        // families keep thinking and use automatic tool choice; the caller's required-tool
        // validator remains authoritative and triggers the bounded recovery path if the model
        // does not call the requested tool.
        const disableClaudeThinkingForForcedTool =
            options.model.includes('claude') &&
            forcedToolRequested &&
            claudeThinking.supportsThinking &&
            !useAutomaticToolChoiceForAdaptiveClaude;
        const isGpt = isOpenAIGptVersionGTE(options.model, 5, 0);
        // Option metadata describes known support; it must not discard explicit caller effort on other Nova versions.
        const novaEffort = options.model.includes('nova')
            ? (options.model_options as BedrockNovaOptions | undefined)?.effort
            : undefined;
        const hasSamplingRestriction = claudeThinking.hasSamplingRestriction;

        if (baseModel.includes('zai.glm-')) {
            // GLM on Bedrock reads effort from `reasoning_effort` in additionalModelRequestFields. A supplied effort is
            // sent on every GLM version so Bedrock validates it; omission keeps the provider default. The backing
            // model identifies GLM, so an application inference profile (an opaque ARN) keeps the caller's effort.
            // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-zai-glm-5-4.html
            const effort = resolveOpenAIEffort(
                options.model_options as BedrockConverseOptions | undefined,
                this.logger,
                options.model,
            );
            additionalField = { ...(effort !== undefined && { reasoning_effort: effort }) };
        } else if (isBedrockErgoModel(options.model)) {
            // Ergo uses native structured output (outputConfig), never JSON prefill. AWS documents effort only for
            // its OpenAI-compatible APIs. Verified live: Converse validates `reasoning.effort` (as for GPT and Grok)
            // and ignores `reasoning_effort` and `reasoningConfig`. Omission keeps the provider default.
            // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0-coding-tools.html
            const effort = resolveOpenAIEffort(
                options.model_options as BedrockConverseOptions | undefined,
                this.logger,
                options.model,
            );
            additionalField = { ...(effort !== undefined && { reasoning: { effort } }) };
        } else if (options.model.includes('amazon')) {
            supportsJSONPrefill = novaEffort === undefined || novaEffort === 'none';
            //Titan models also exists but does not support any additional options
            if (options.model.includes('nova')) {
                additionalField = {
                    inferenceConfig: { topK: model_options.top_k },
                    ...(novaEffort !== undefined && {
                        reasoningConfig:
                            novaEffort === 'none'
                                ? { type: 'disabled' }
                                : { type: 'enabled', maxReasoningEffort: novaEffort },
                    }),
                };
            }
        } else if (options.model.includes('claude')) {
            const claude_options = model_options as ModelOptions as BedrockClaudeOptions;
            if (disableClaudeThinkingForForcedTool) {
                additionalField = { ...additionalField, reasoning_config: { type: 'disabled' } };
            }
            // Claude never uses JSON prefill: newer models (4.6+) reject assistant
            // message prefill outright, and every supported Claude follows the
            // schema instruction injected into the prompt — so the model-version
            // gate this used to need is gone. Titan/Nova (above) keep prefill as
            // they have no native JSON adherence.

            // Claude 3.7+ supports thinking — use shared helper for reasoning_config
            if (claudeThinking.supportsThinking && !disableClaudeThinkingForForcedTool) {
                if (claudeThinking.thinking) {
                    additionalField = {
                        ...additionalField,
                        reasoning_config: claudeThinking.thinking,
                    };
                }
                // Betas go in the body on Bedrock, not in a header.
                const anthropicBeta: AnthropicBeta[] = [...claudeThinking.betas];
                // For Claude 3.7 with extended thinking + high output, add the 128k output beta
                if (
                    claudeThinking.thinking?.type === 'enabled' &&
                    options.model.includes('claude-3-7-sonnet') &&
                    ((claude_options.max_tokens ?? 0) > 64000 || (claude_options.thinking_budget_tokens ?? 0) > 64000)
                ) {
                    anthropicBeta.push('output-128k-2025-02-19');
                }
                if (anthropicBeta.length > 0) {
                    additionalField = {
                        ...additionalField,
                        anthropic_beta: anthropicBeta,
                    };
                }
            }
            // Add effort parameter via output_config (Opus 4.5+, Sonnet 4.6+, all 4.7+)
            if (claudeThinking.outputConfig && !disableClaudeThinkingForForcedTool) {
                additionalField = {
                    ...additionalField,
                    output_config: claudeThinking.outputConfig,
                };
            }
            // Needs max_tokens to be set — and caller-provided values clamped to
            // the model's output limit (both handled by maxTokenFallbackClaude).
            model_options.max_tokens = this.clampedClaudeMaxTokens(options);
            // Only models without sampling restrictions support top_k
            if (!hasSamplingRestriction) {
                additionalField = { ...additionalField, top_k: model_options.top_k };
            }
        } else if (options.model.includes('meta')) {
            //LLaMA models support no additional options
        } else if (options.model.includes('mistral')) {
            //7B instruct and 8x7B instruct
            if (options.model.includes('7b')) {
                additionalField = { top_k: model_options.top_k };
                //Does not support system messages
                if (prompt.system && prompt.system?.length !== 0) {
                    prompt.messages?.push(converseSystemToMessages(prompt.system));
                    prompt.system = undefined;
                    prompt.messages = converseConcatMessages(prompt.messages);
                }
            } else {
                //Other models such as Mistral Small,Large and Large 2
                //Support no additional fields.
            }
        } else if (options.model.includes('ai21')) {
            // Jurassic uses nested penalty scales; Jamba accepts the numeric fields directly.
            if (options.model.includes('j2')) {
                additionalField = {
                    presencePenalty: { scale: model_options.presence_penalty },
                    frequencyPenalty: { scale: model_options.frequency_penalty },
                };
                //Does not support system messages
                if (prompt.system && prompt.system?.length !== 0) {
                    prompt.messages?.push(converseSystemToMessages(prompt.system));
                    prompt.system = undefined;
                    prompt.messages = converseConcatMessages(prompt.messages);
                }
            } else if (options.model.includes('jamba')) {
                additionalField = {
                    presence_penalty: model_options.presence_penalty,
                    frequency_penalty: model_options.frequency_penalty,
                };
            }
        } else if (options.model.includes('cohere.command')) {
            // If last message is "```json", remove it.
            //Command R and R plus
            if (options.model.includes('cohere.command-r')) {
                additionalField = {
                    k: model_options.top_k,
                    frequency_penalty: model_options.frequency_penalty,
                    presence_penalty: model_options.presence_penalty,
                };
            } else {
                // Command non-R
                additionalField = { k: model_options.top_k };
                //Does not support system messages
                if (prompt.system && prompt.system?.length !== 0) {
                    prompt.messages?.push(converseSystemToMessages(prompt.system));
                    prompt.system = undefined;
                    prompt.messages = converseConcatMessages(prompt.messages);
                }
            }
        } else if (options.model.includes('palmyra')) {
            const palmyraOptions = model_options as ModelOptions as BedrockPalmyraOptions;
            additionalField = {
                seed: palmyraOptions?.seed,
                presence_penalty: palmyraOptions?.presence_penalty,
                frequency_penalty: palmyraOptions?.frequency_penalty,
                min_tokens: palmyraOptions?.min_tokens,
            };
        } else if (options.model.includes('deepseek')) {
            // Compatibility exception: preserve existing DeepSeek stop/sampling omissions.
            logModelOptionException(
                this.logger,
                options.model,
                model_options,
                ['stop_sequence', 'top_p'],
                'deepseek_converse_options',
            );
            model_options.stop_sequence = undefined;
            model_options.top_p = undefined;
        } else if (isGpt) {
            const gptOptions = options.model_options as BedrockConverseOptions | undefined;
            const effort = resolveOpenAIEffort(gptOptions, this.logger, options.model);
            additionalField = {
                ...(effort !== undefined && { reasoning: { effort } }),
                text: {
                    verbosity: gptOptions?.verbosity,
                    // Bedrock's OpenAI Converse adapter requires strict in addition to outputConfig.
                    ...(options.result_schema && { format: { strict: true } }),
                },
            };
        } else if (options.model.includes('xai.grok-')) {
            // Grok on Bedrock reads effort from the same reasoning field as GPT; omission keeps the provider default.
            // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-xai-grok-4-7.html
            const effort = resolveOpenAIEffort(
                options.model_options as BedrockConverseOptions | undefined,
                this.logger,
                options.model,
            );
            additionalField = { ...(effort !== undefined && { reasoning: { effort } }) };
        } else if (options.model.includes('gpt-oss')) {
            const gptOssOptions = model_options as ModelOptions as BedrockGptOssOptions;
            additionalField = {
                reasoning_effort: gptOssOptions?.reasoning_effort,
            };
        }

        //If last message is "```json", add corresponding ``` as a stop sequence.
        if (prompt.messages && prompt.messages.length > 0) {
            if (prompt.messages[prompt.messages.length - 1].content?.[0]?.text === '```json') {
                const stopSeq = model_options.stop_sequence;
                if (!stopSeq) {
                    model_options.stop_sequence = ['```'];
                } else if (!stopSeq.includes('```')) {
                    // Compatibility exception: existing JSON-prefill handling augments supplied stop sequences.
                    logModelOptionException(
                        this.logger,
                        options.model,
                        model_options,
                        ['stop_sequence'],
                        'json_prefill_stop_sequence',
                    );
                    stopSeq.push('```');
                    model_options.stop_sequence = stopSeq;
                }
            }
        }

        // Use prefill when there is a schema and tools are not being used
        if (
            supportsJSONPrefill &&
            options.result_schema &&
            !tool_defs &&
            shouldIncludeSchemaInConversePrompt(options.model)
        ) {
            prompt.messages = converseJSONprefill(prompt.messages);
        }

        // Clean undefined values from additionalField since AWS Bedrock requires valid JSON
        // and will throw an exception for unrecognized parameters
        const cleanedAdditionalFields = removeUndefinedValues(additionalField);
        // Compatibility exception: retain existing Claude sampling omissions and non-GPT temperature-over-top_p precedence.
        logModelOptionException(
            this.logger,
            options.model,
            model_options,
            hasSamplingRestriction
                ? ['temperature', 'top_p', ...(options.model.includes('claude') ? ['top_k'] : [])]
                : !isGpt && model_options.temperature != null
                  ? ['top_p']
                  : [],
            hasSamplingRestriction ? 'converse_sampling_restriction' : 'converse_sampling_precedence',
        );
        const cleanedModelOptions = removeUndefinedValues({
            maxTokens: model_options.max_tokens,
            ...(hasSamplingRestriction
                ? {}
                : {
                      temperature: model_options.temperature,
                      topP: isGpt || model_options.temperature == null ? model_options.top_p : undefined,
                  }),
            stopSequences: model_options.stop_sequence,
        } satisfies InferenceConfiguration);

        //Construct the final request payload
        // We only add fields that are defined to avoid AWS errors
        const request: ConverseRequest = {
            modelId: options.model,
        };

        const serviceTier = getBedrockServiceTier(options.model_options);
        if (serviceTier) {
            request.serviceTier = { type: serviceTier };
        }

        if (prompt.messages) {
            request.messages = relocateConverseToolImages(prompt.messages, options.model);
            // Compatibility exception: a replayed call to an undeclared tool whose name Converse rejects (empty,
            // dotted) would fail every later turn with a 400, so the request carries a safe name. Only structured
            // toolUse blocks need it: without tools they become text below, which keeps the emitted name. The
            // stored conversation keeps the emitted name.
            if (tool_defs?.length) {
                const replayedToolNames = new ReplayedToolNames(options.tools);
                request.messages = sanitizeConverseToolUseNames(request.messages, replayedToolNames);
                replayedToolNames.logRewrites(this.logger, { provider: this.provider, model: options.model });
            }
        }

        if (prompt.system) {
            request.system = prompt.system;
        }

        if (Object.keys(cleanedModelOptions).length > 0) {
            request.inferenceConfig = cleanedModelOptions;
        }

        if (Object.keys(cleanedAdditionalFields).length > 0) {
            request.additionalModelRequestFields =
                cleanedAdditionalFields as unknown as ConverseRequest['additionalModelRequestFields'];
        }

        if (options.result_schema && supportsConverseOutputConfig(options.model)) {
            request.outputConfig = {
                textFormat: {
                    type: 'json_schema',
                    structure: {
                        jsonSchema: {
                            name: 'output',
                            schema: JSON.stringify(options.result_schema),
                        },
                    },
                },
            };
        }

        const supportsForcedToolChoice = options.model.includes('claude') || options.model.includes('amazon.nova');
        if (forcedToolRequested && !supportsForcedToolChoice) {
            throw createToolChoiceConfigurationError(
                `Bedrock model ${options.model} cannot enforce the requested tool choice; use a tool-choice-capable model.`,
                { provider: this.provider, model: options.model, operation: 'stream' },
            );
        }
        if (tool_defs?.length) {
            request.toolConfig = {
                tools: tool_defs,
                ...(supportsForcedToolChoice &&
                !useAutomaticToolChoiceForAdaptiveClaude &&
                privateToolOptions.required_tool_name
                    ? { toolChoice: { tool: { name: privateToolOptions.required_tool_name } } }
                    : supportsForcedToolChoice &&
                        !useAutomaticToolChoiceForAdaptiveClaude &&
                        (privateToolOptions.tool_choice === 'required' || privateToolOptions.tool_choice === 'any')
                      ? { toolChoice: { any: {} } }
                      : {}),
            };
        } else if (request.messages && messagesContainToolBlocks(request.messages)) {
            // Bedrock requires toolConfig when conversation contains toolUse/toolResult blocks.
            // When no tools are provided (e.g. checkpoint summary calls), convert tool blocks
            // to text representations so the conversation data is preserved while satisfying
            // Bedrock's API requirements without making tools callable.
            request.messages = convertToolBlocksToText(request.messages);
        }

        // Prompt caching: use three breakpoints so stable system blocks, tool definitions,
        // and the conversation history prefix can all be reused across Claude turns.
        if (options.model.includes('claude')) {
            // Always strip stale markers from prior turns
            if (request.messages) {
                request.messages = stripClaudeCachePoints(request.messages);
            }
            request.system = stripClaudeCachePointsFromSystem(request.system);
            if (request.toolConfig?.tools) {
                request.toolConfig = {
                    ...request.toolConfig,
                    tools: stripClaudeCachePointsFromTools(request.toolConfig.tools),
                };
            }

            const claudeOptions = model_options as unknown as BedrockClaudeOptions;
            const cacheEnabled = options.prompt_cache_key !== undefined || claudeOptions?.cache_enabled === true;
            if (cacheEnabled) {
                const cacheTtl = claudeOptions?.cache_ttl;
                const cachePointBlock = { type: 'default' as const, ...(cacheTtl && { ttl: cacheTtl }) };

                if (request.system && request.system.length > 0) {
                    request.system = [...request.system, { cachePoint: cachePointBlock } satisfies BedrockSystemBlock];
                }

                if (request.toolConfig?.tools && request.toolConfig.tools.length > 0) {
                    request.toolConfig.tools = [
                        ...request.toolConfig.tools,
                        { cachePoint: cachePointBlock } satisfies BedrockToolEntry,
                    ];
                }

                if (options.prompt_cache_key !== undefined && request.messages && request.messages.length > 0) {
                    const lastMessage = request.messages[request.messages.length - 1];
                    if (lastMessage.content && lastMessage.content.length >= 2) {
                        lastMessage.content = [
                            ...lastMessage.content.slice(0, -1),
                            { cachePoint: cachePointBlock },
                            lastMessage.content[lastMessage.content.length - 1],
                        ];
                    }
                } else if (request.messages && request.messages.length >= 4) {
                    const pivotMsg = request.messages[request.messages.length - 2];
                    if (pivotMsg.content && Array.isArray(pivotMsg.content) && pivotMsg.content.length > 0) {
                        pivotMsg.content = [...pivotMsg.content, { cachePoint: cachePointBlock }];
                    }
                }
            }
        } else if (isConverseGptPromptCacheModel(options.model)) {
            configureConverseGptPromptCaching(request, options);
        }

        return request;
    }

    protected isImageModel(model: string): boolean {
        // This execution path serializes the Nova Canvas wire schema. Other image families need their own request path.
        return model.includes('nova-canvas');
    }

    async requestImageGeneration(
        prompt: NovaMessagesPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        if (
            options.model_options?._option_id !== undefined &&
            options.model_options?._option_id !== 'bedrock-nova-canvas'
        ) {
            this.logger.debug({ options: options.model_options }, 'Unexpected option id');
        }
        const model_options = options.model_options as NovaCanvasOptions;

        const taskType = model_options.taskType ?? NovaImageGenerationTaskType.TEXT_IMAGE;

        this.logger.info(`Task type: ${taskType}`);

        if (typeof prompt === 'string') {
            throw new Error('Bad prompt format');
        }

        const payload = await formatNovaImageGenerationPayload(taskType, prompt, options);
        const executorScope = this.getScopedExecutor(options);

        let res: InvokeModelCommandOutput;
        try {
            const requestTimeout = this.getDriverRequestTimeoutMs(options.httpTimeout);
            res = await executorScope.executor.invokeModel(
                {
                    modelId: options.model,
                    contentType: 'application/json',
                    accept: 'application/json',
                    body: JSON.stringify(payload),
                },
                {
                    abortSignal: signal,
                    requestTimeout,
                },
            );
        } finally {
            executorScope.close();
        }

        const decoder = new TextDecoder();
        const body = decoder.decode(res.body);
        const bedrockResult = JSON.parse(body);
        const images: string[] = (bedrockResult.images ?? []).filter(
            (image: unknown): image is string => typeof image === 'string' && !!image.trim(),
        );

        return {
            error: bedrockResult.error
                ? { code: 'content_policy_violation', message: bedrockResult.error }
                : !images.length
                  ? { code: 'validation_error', message: 'No images returned by Nova Canvas' }
                  : undefined,
            result: images.map((image) => ({
                type: 'image' as const,
                value: `data:image/png;base64,${image}`,
            })),
        };
    }

    async startTraining(dataset: DataSource, options: TrainingOptions): Promise<TrainingJob> {
        //convert options.params to Record<string, string>
        const params: Record<string, string> = {};
        for (const [key, value] of Object.entries(options.params || {})) {
            params[key] = String(value);
        }

        if (!this.options.training_bucket) {
            throw new Error(
                "Training cannot nbe used since the 'training_bucket' property was not specified in driver options",
            );
        }

        const s3 = new S3Client({ region: this.options.region, credentials: this.options.credentials });
        const stream = await dataset.getStream();
        const upload = await forceUploadFile(s3, stream, this.options.training_bucket, dataset.name);

        const service = this.getService();
        const response = await service.send(
            new CreateModelCustomizationJobCommand({
                jobName: `${options.name}-job`,
                customModelName: options.name,
                roleArn: this.options.training_role_arn || undefined,
                baseModelIdentifier: options.model,
                clientRequestToken: `llumiverse-${Date.now()}`,
                trainingDataConfig: {
                    s3Uri: `s3://${upload.Bucket}/${upload.Key}`,
                },
                outputDataConfig: undefined,
                hyperParameters: params,
                //TODO not supported?
                //customizationType: "FINE_TUNING",
            }),
        );

        const job = await service.send(
            new GetModelCustomizationJobCommand({
                jobIdentifier: response.jobArn,
            }),
        );

        // biome-ignore lint/style/noNonNullAssertion: jobArn is always returned by a successful CreateModelCustomizationJob response; AWS SDK types it optional
        return jobInfo(job, response.jobArn!);
    }

    async cancelTraining(jobId: string): Promise<TrainingJob> {
        const service = this.getService();
        await service.send(
            new StopModelCustomizationJobCommand({
                jobIdentifier: jobId,
            }),
        );
        const job = await service.send(
            new GetModelCustomizationJobCommand({
                jobIdentifier: jobId,
            }),
        );

        return jobInfo(job, jobId);
    }

    async getTrainingJob(jobId: string): Promise<TrainingJob> {
        const service = this.getService();
        const job = await service.send(
            new GetModelCustomizationJobCommand({
                jobIdentifier: jobId,
            }),
        );

        return jobInfo(job, jobId);
    }

    // ===================== management API ==================

    async validateConnection(): Promise<boolean> {
        const service = this.getService();
        this.logger.debug('[Bedrock] validating connection', service.config.credentials.name);
        //return true as if the client has been initialized, it means the connection is valid
        return true;
    }

    async listTrainableModels(): Promise<AIModel[]> {
        this.logger.debug('[Bedrock] listing trainable models');
        const models = await this._listModels((m) =>
            m.customizationsSupported ? m.customizationsSupported.includes('FINE_TUNING') : false,
        );
        return models.map(({ base_model_id: _baseModelId, ...model }) => model);
    }

    async listModels(): Promise<AvailableAIModel[]> {
        this.logger.debug('[Bedrock] listing models');
        // exclude trainable models since they are not executable
        // exclude embedding models, not to be used for typical completions.
        const filter = (m: FoundationModelSummary) =>
            (m.inferenceTypesSupported?.includes('ON_DEMAND') && !m.outputModalities?.includes('EMBEDDING')) ?? false;
        return this._listModels(filter);
    }

    async _listModels(foundationFilter?: (m: FoundationModelSummary) => boolean): Promise<AvailableAIModel[]> {
        const service = this.getService();
        // The foundation model listing is required, so its failure is kept and rethrown below: it carries the
        // provider's status and reason (rejected credentials, missing permission), which callers map to a status.
        let foundationModelsError: unknown;
        const [foundationModelsList, customModelsList, inferenceProfilesList] = await Promise.all([
            service.listFoundationModels({}).catch((error: unknown) => {
                foundationModelsError = error;
                return undefined;
            }),
            listAllCustomModels(service).catch(() => {
                this.logger.warn("[Bedrock] Can't list custom models. Check if the user has the right permissions.");
                return undefined;
            }),
            listAllInferenceProfiles(service).catch(() => {
                this.logger.warn(
                    "[Bedrock] Can't list inference profiles. Check if the user has the right permissions.",
                );
                return undefined;
            }),
        ]);

        if (foundationModelsError !== undefined) {
            throw this.formatLlumiverseError(foundationModelsError, {
                provider: this.provider,
                model: '',
                operation: 'execute',
            });
        }
        if (!foundationModelsList?.modelSummaries) {
            throw new Error('Foundation models not found');
        }

        let foundationModels = foundationModelsList.modelSummaries || [];
        if (foundationFilter) {
            foundationModels = foundationModels.filter(foundationFilter);
        }

        // Intentional allow-list: Bedrock spans several incompatible invocation schemas. Future versions from these
        // known Converse-compatible publishers remain visible, but do not add a new publisher until its request path
        // is verified. Per-model exclusions below are deterministic endpoint/schema incompatibilities, not guesses.
        const supportedPublishers = [
            'amazon',
            'anthropic',
            'cohere',
            'ai21',
            'mistral',
            'meta',
            'deepseek',
            'writer',
            'openai',
            'twelvelabs',
            'qwen',
            'google',
            'minimax',
            'moonshot',
            'moonshotai',
            'nvidia',
            'zai',
            'xai',
        ];
        const unsupportedModelsByPublisher = {
            // Sonic is a bidirectional speech-to-speech stream (every generation, e.g. `nova-2-sonic`), not Converse.
            amazon: ['nova-reel', 'sonic', 'titan-image-generator', 'rerank'],
            anthropic: [],
            cohere: ['rerank', 'embed'],
            ai21: [],
            mistral: [],
            meta: [],
            deepseek: [],
            writer: [],
            openai: [],
            twelvelabs: ['marengo'],
            qwen: [],
            google: [],
            minimax: [],
            moonshot: [],
            moonshotai: [],
            nvidia: [],
            zai: [],
            xai: [],
        };

        // Normalize punctuation so publisher display names such as "Z.AI" match the stable "zai" key.
        const getPublisherKey = (providerName: string): string | undefined => {
            const normalizedProvider = providerName.toLowerCase().replace(/[^a-z0-9]/g, '');
            return supportedPublishers.find((provider) => normalizedProvider.includes(provider));
        };

        // Helper function to check if model should be filtered out
        const shouldIncludeModel = (modelId?: string, providerName?: string): boolean => {
            if (!modelId || !providerName) return false;
            const publisherKey = getPublisherKey(providerName);
            if (!publisherKey) return false;
            const unsupportedModels =
                unsupportedModelsByPublisher[publisherKey as keyof typeof unsupportedModelsByPublisher] || [];
            return !unsupportedModels.some((unsupported) => modelId.toLowerCase().includes(unsupported));
        };

        // Inference profiles carry no publisher name, so reuse the foundation catalog's display name (e.g. "Z.ai",
        // "Moonshot AI") to keep profiles grouped with the publisher's other models instead of under the match key.
        const publisherDisplayNames = new Map<string, string>();
        for (const m of foundationModelsList.modelSummaries) {
            const publisherKey = m.providerName ? getPublisherKey(m.providerName) : undefined;
            if (publisherKey && m.providerName && !publisherDisplayNames.has(publisherKey)) {
                publisherDisplayNames.set(publisherKey, m.providerName);
            }
        }

        foundationModels = foundationModels.filter((m) => shouldIncludeModel(m.modelId, m.providerName));

        // Bedrock lifecycle dates differ by region, and this listing is for one region. Custom models and
        // single-region inference profiles report no lifecycle, so they take their base model's dates from it.
        const lifecycleByModelId = new Map<string, BedrockLifecycleDates>();
        for (const m of foundationModelsList.modelSummaries) {
            if (!m.modelId || !m.modelLifecycle) continue;
            lifecycleByModelId.set(m.modelId.toLowerCase(), {
                deprecation_date: m.modelLifecycle.legacyTime,
                retirement_date: m.modelLifecycle.endOfLifeTime,
            });
        }
        const baseModelLifecycle = (modelIds: (string | undefined)[]): BedrockLifecycleDates => {
            for (const modelId of modelIds) {
                const lifecycle = modelId ? lifecycleByModelId.get(normalizeBedrockModelId(modelId)) : undefined;
                if (lifecycle) return lifecycle;
            }
            return {};
        };

        const aiModels: AvailableAIModel[] = foundationModels.map((m) => {
            if (!m.modelId) {
                throw new Error('modelId not found');
            }

            const modelMetadata = resolveModelListingMetadata(m.modelArn ?? m.modelId, this.provider, {
                input_modalities: m.inputModalities,
                output_modalities: m.outputModalities,
                // Bedrock reports when a model entered Legacy and its end of life; for legacy models only.
                deprecation_date: m.modelLifecycle?.legacyTime,
                retirement_date: m.modelLifecycle?.endOfLifeTime,
            });

            const model: AIModel = {
                id: m.modelArn ?? m.modelId,
                name: m.modelName ?? m.modelId,
                provider: this.provider,
                owner: m.providerName,
                can_stream: m.responseStreamingSupported ?? false,
                ...modelMetadata,
            };

            return model;
        });

        //add custom models
        if (customModelsList) {
            customModelsList.forEach((m) => {
                if (!m.modelArn) {
                    throw new Error('Model ID not found');
                }

                const capabilityModelId = m.baseModelArn ?? m.baseModelName ?? m.modelArn;
                if (isEmbeddingModel({ id: capabilityModelId }, this.provider)) return;
                const modelMetadata = resolveModelListingMetadata(
                    capabilityModelId,
                    this.provider,
                    baseModelLifecycle([m.baseModelArn]),
                );

                const model: AvailableAIModel = {
                    id: m.modelArn,
                    ...(m.baseModelArn ? { base_model_id: m.baseModelArn } : {}),
                    name: m.modelName ?? m.modelArn,
                    provider: this.provider,
                    owner: 'custom',
                    description: `Custom model from ${m.baseModelName}`,
                    is_custom: true,
                    ...modelMetadata,
                };

                aiModels.push(model);
            });
        }

        //add inference profiles
        if (inferenceProfilesList) {
            inferenceProfilesList.forEach((p) => {
                if (!p.inferenceProfileArn) {
                    throw new Error('Profile ARN not found');
                }

                // Apply the same filtering logic to inference profiles based on their name
                const profileId = p.inferenceProfileId || '';
                const profileName = p.inferenceProfileName || '';
                const profileModelArns = (p.models ?? []).map((model) => model.modelArn);
                const baseModelArn = isBedrockApplicationInferenceProfile(p.inferenceProfileArn)
                    ? profileModelArns.find((arn) => arn?.includes(':foundation-model/'))
                    : undefined;
                const baseModelId = baseModelArn ? normalizeBedrockModelId(baseModelArn) : undefined;

                const providerName =
                    (baseModelId ? getPublisherKey(baseModelId.split('.')[0]) : undefined) ??
                    supportedPublishers.find(
                        (provider) =>
                            profileName.toLowerCase().includes(provider) || profileId.toLowerCase().includes(provider),
                    );

                // A cross-region profile routes to regions whose dates this listing does not know, so it gets a date
                // only when every model it routes to is in this region.
                const singleRegion =
                    profileModelArns.length > 0 &&
                    profileModelArns.every((arn) => arn?.includes(`:${this.options.region}:`));
                const modelMetadata = resolveModelListingMetadata(
                    baseModelArn ?? p.inferenceProfileArn,
                    this.provider,
                    singleRegion ? baseModelLifecycle(profileModelArns) : {},
                );

                if (
                    providerName &&
                    shouldIncludeModel(baseModelId ?? profileId, providerName) &&
                    !isEmbeddingModel(
                        {
                            id: baseModelArn ?? p.inferenceProfileArn,
                            input_modalities: modelMetadata.input_modalities,
                            output_modalities: modelMetadata.output_modalities,
                        },
                        this.provider,
                    )
                ) {
                    const model: AvailableAIModel = {
                        id: p.inferenceProfileArn,
                        ...(baseModelArn ? { base_model_id: baseModelArn } : {}),
                        name: p.inferenceProfileName ?? p.inferenceProfileArn,
                        provider: this.provider,
                        owner: publisherDisplayNames.get(providerName) ?? providerName,
                        ...modelMetadata,
                    };

                    aiModels.push(model);
                }
            });
        }

        return aiModels;
    }

    async generateEmbeddings(options: EmbeddingsOptions): Promise<EmbeddingsResult> {
        return generateBedrockEmbeddings(this, options);
    }

    /**
     * Cleanup AWS SDK clients after the evicted driver has no active executions.
     */
    protected override destroyProviderResources(): void {
        this._executor?.destroy();
        this._service?.destroy();
        this._executor = undefined;
        this._service = undefined;
        // Its credential resolver and fetch belong to the resources released above.
        this._anthropicService = undefined;
    }
}

type BedrockLifecycleDates = { deprecation_date?: Date; retirement_date?: Date };

function jobInfo(job: GetModelCustomizationJobCommandOutput, jobId: string): TrainingJob {
    const jobStatus = job.status;
    let status = TrainingJobStatus.running;
    let details: string | undefined;
    if (jobStatus === ModelCustomizationJobStatus.COMPLETED) {
        status = TrainingJobStatus.succeeded;
    } else if (jobStatus === ModelCustomizationJobStatus.FAILED) {
        status = TrainingJobStatus.failed;
        details = job.failureMessage || 'error';
    } else if (jobStatus === ModelCustomizationJobStatus.STOPPED) {
        status = TrainingJobStatus.cancelled;
    } else {
        status = TrainingJobStatus.running;
        details = jobStatus;
    }
    return {
        id: jobId,
        model: job.outputModelArn,
        status,
        details,
    };
}

function getToolDefinitions(tools?: ToolDefinition[]): Tool[] | undefined {
    return tools ? tools.map(getToolDefinition) : undefined;
}

function getToolDefinition(tool: ToolDefinition): Tool.ToolSpecMember {
    return {
        toolSpec: {
            name: tool.name,
            description: tool.description,
            inputSchema: {
                json: tool.input_schema,
            } as NonNullable<NonNullable<Tool.ToolSpecMember['toolSpec']>['inputSchema']>,
        },
    };
}

/**
 * Checks whether any message contains toolUse or toolResult content blocks.
 */
export function messagesContainToolBlocks(messages: Message[]): boolean {
    for (const msg of messages) {
        if (!msg.content) continue;
        for (const block of msg.content) {
            if ((block as ContentBlock.ToolUseMember).toolUse || (block as ContentBlock.ToolResultMember).toolResult) {
                return true;
            }
        }
    }
    return false;
}

/**
 * Converts toolUse and toolResult content blocks to text representations.
 * This preserves the tool call information in the conversation while removing
 * the structured tool blocks that require Bedrock's toolConfig to be set.
 *
 * Used when no tools are provided (e.g. checkpoint summary calls) but the
 * conversation history contains tool interactions from prior turns.
 */
export function convertToolBlocksToText(messages: Message[]): Message[] {
    return messages.map((msg) => {
        if (!msg.content) return msg;
        let hasToolBlocks = false;
        for (const block of msg.content) {
            if ((block as ContentBlock.ToolUseMember).toolUse || (block as ContentBlock.ToolResultMember).toolResult) {
                hasToolBlocks = true;
                break;
            }
        }
        if (!hasToolBlocks) return msg;

        const newContent: ContentBlock[] = [];
        for (const block of msg.content) {
            const toolUse = (block as ContentBlock.ToolUseMember).toolUse;
            const toolResult = (block as ContentBlock.ToolResultMember).toolResult;
            if (toolUse) {
                const inputStr = toolUse.input ? JSON.stringify(toolUse.input) : '';
                const truncatedInput = inputStr.length > 500 ? `${inputStr.substring(0, 500)}...` : inputStr;
                newContent.push({
                    text: `[Tool call: ${toolUse.name}(${truncatedInput})]`,
                } as ContentBlock.TextMember);
            } else if (toolResult) {
                const resultTexts: string[] = [];
                if (toolResult.content) {
                    for (const c of toolResult.content) {
                        if ('text' in c && typeof c.text === 'string') {
                            const text = c.text;
                            resultTexts.push(text.length > 500 ? `${text.substring(0, 500)}...` : text);
                        }
                    }
                }
                const resultStr = resultTexts.length > 0 ? resultTexts.join('\n') : 'No text content';
                newContent.push({
                    text: `[Tool result: ${resultStr}]`,
                } as ContentBlock.TextMember);
            } else {
                newContent.push(block);
            }
        }
        return { ...msg, content: newContent };
    });
}

/**
 * Recursively removes undefined values from an object.
 * AWS Bedrock's additionalModelRequestFields must be valid JSON, and undefined is not valid JSON.
 * Any unrecognized parameters will cause an exception.
 */
function removeUndefinedValues(obj: Record<string, unknown>): Record<string, unknown> {
    if (obj === null || typeof obj !== 'object' || Array.isArray(obj)) {
        return obj;
    }

    const cleaned: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(obj)) {
        if (value !== undefined) {
            if (value !== null && typeof value === 'object' && !Array.isArray(value)) {
                const cleanedNested = removeUndefinedValues(value as Record<string, unknown>);
                // Only include nested objects if they have properties after cleaning
                if (Object.keys(cleanedNested).length > 0) {
                    cleaned[key] = cleanedNested;
                }
            } else {
                cleaned[key] = value;
            }
        }
    }
    return cleaned;
}

/**
 * Update the conversation messages
 * @param prompt
 * @param response
 * @returns
 */
function updateConversation(conversation: ConverseRequest, prompt: ConverseRequest): ConverseRequest {
    const combinedMessages = [...(conversation?.messages || []), ...(prompt.messages || [])];
    const combinedSystem = prompt.system || conversation?.system;

    // Fix both orphan directions before returning: a toolUse with no result
    // (interrupted run) gets a synthetic result; a toolResult with no matching
    // toolUse in the previous message (e.g. compaction-trimmed) is dropped. Either
    // would otherwise trip the Converse API's toolUse/toolResult pairing check.
    // Both repairs compare adjacent messages, so an empty turn (e.g. one already stored) is removed
    // first; otherwise it would separate a toolUse from its result. The final pass merges anything
    // the repairs leave adjacent or empty.
    const fixedMessages = sanitizeConverseMessages(
        fixOrphanedToolResults(fixOrphanedToolUse(sanitizeConverseMessages(combinedMessages))),
    );

    return {
        modelId: prompt?.modelId || conversation?.modelId,
        messages: fixedMessages.length > 0 ? fixedMessages : [],
        system: combinedSystem && combinedSystem.length > 0 ? combinedSystem : undefined,
    };
}

/**
 * GPT-5.6 or later named by the model itself: a plain ID, or a foundation-model or inference-profile ARN. The layout
 * reads no backing model: an application inference profile, custom model or provisioned-throughput ARN has a
 * caller-chosen name and keeps the provider default, so the layout adds no control-plane call to a request.
 */
function isConverseGptPromptCacheModel(model: string): boolean {
    const name = namedBedrockModel(model);
    return name !== undefined && isOpenAIGptVersionGTE(name, 5, 6);
}

/** A request without a cache key or a conversation: the GPT single-prompt cache layout may apply to it. */
function isSinglePromptCacheCandidate(options: ExecutionOptions): boolean {
    return options.prompt_cache_key === undefined && options.conversation == null;
}

function hasConverseCachePoint(request: ConverseRequest): boolean {
    const isCachePoint = (block: object) => 'cachePoint' in block;
    return (
        (request.system?.some(isCachePoint) ?? false) ||
        (request.toolConfig?.tools?.some(isCachePoint) ?? false) ||
        (request.messages?.some((message) => message.content?.some(isCachePoint)) ?? false)
    );
}

/**
 * Prompt caching for GPT-5.6 and later on Converse, with the single-prompt layout the OpenAI Responses driver uses
 * (`configureOpenAIPromptCaching` in `openai/index.ts`). By default GPT writes the whole prompt to the cache and bills
 * it at the cache-write rate, so a prompt sent once pays that rate on every token without a later read.
 *
 * Exception to provider defaults: a single prompt without `prompt_cache_key` gets explicit mode with a cache point
 * after the system block, so only the instructions shared by every call of an interaction are written. Verified live on
 * `global.openai.gpt-6.1-terra` (2026-12-21): the default wrote 3,347 of 3,349 prompt tokens; explicit mode with the
 * system cache point wrote the 2,433-token system block, which the next call read. GPT-5.6 Luna, Terra and Sol
 * (`global.` and `us.` profiles) accept the system cache point too and behaved the same, although the Bedrock
 * prompt-caching page lists no explicit caching for them on Converse. Conversations and keyed prompts
 * keep the default mode, whose cache follows the growing history.
 */
function configureConverseGptPromptCaching(request: ConverseRequest, options: ExecutionOptions): void {
    if (!isSinglePromptCacheCandidate(options)) return;
    if (request.messages?.some((message) => message.role === 'assistant')) return;
    // A request from a custom formatter (`ExecutionOptions.format`) that already places cache points keeps them as sent.
    if (hasConverseCachePoint(request)) return;
    request.additionalModelRequestFields = {
        ...(request.additionalModelRequestFields as Record<string, unknown> | undefined),
        prompt_cache_options: { mode: 'explicit' },
    } as unknown as ConverseRequest['additionalModelRequestFields'];
    if (request.system && request.system.length > 0) {
        request.system = [...request.system, { cachePoint: { type: 'default' } } satisfies BedrockSystemBlock];
    }
}

function stripClaudeCachePoints(messages: Message[]): Message[] {
    return messages.map((message) => ({
        ...message,
        content: message.content?.filter((block) => !('cachePoint' in block)),
    }));
}

function stripClaudeCachePointsFromSystem(system?: ConverseRequest['system']): ConverseRequest['system'] | undefined {
    return (system?.filter((block) => !('cachePoint' in (block as object))) ?? undefined) as
        | ConverseRequest['system']
        | undefined;
}

function stripClaudeCachePointsFromTools(
    tools?: NonNullable<NonNullable<ConverseRequest['toolConfig']>['tools']>,
): NonNullable<NonNullable<ConverseRequest['toolConfig']>['tools']> | undefined {
    return (tools?.filter((tool) => !('cachePoint' in (tool as object))) ?? undefined) as
        | NonNullable<NonNullable<ConverseRequest['toolConfig']>['tools']>
        | undefined;
}

/**
 * Fix orphaned toolUse blocks in the conversation.
 *
 * When an agent is stopped mid-tool-execution, the assistant message contains toolUse blocks
 * but no corresponding toolResult was added. The AWS Converse API requires that every toolUse
 * must be followed by a toolResult in the next user message.
 *
 * This function detects such cases and injects synthetic toolResult blocks indicating
 * the tools were interrupted, allowing the conversation to continue.
 */
export function fixOrphanedToolUse(messages: Message[]): Message[] {
    if (messages.length < 2) return messages;

    const result: Message[] = [];

    for (let i = 0; i < messages.length; i++) {
        const current = messages[i];
        result.push(current);

        // Check if this is an assistant message with toolUse blocks
        if (current.role === 'assistant' && current.content) {
            // Extract toolUse blocks using simple property check (same pattern as existing Bedrock code)
            const toolUseBlocks: Array<{ toolUseId: string; name: string }> = [];
            for (const block of current.content) {
                if (block.toolUse?.toolUseId) {
                    toolUseBlocks.push({
                        toolUseId: block.toolUse.toolUseId,
                        name: block.toolUse.name ?? 'unknown',
                    });
                }
            }

            if (toolUseBlocks.length > 0) {
                // Check if the next message is a user message with matching toolResults
                const nextMessage = messages[i + 1];

                if (nextMessage && nextMessage.role === 'user' && nextMessage.content) {
                    // Get toolResult IDs from the next message using simple property check
                    const toolResultIds = new Set<string>();
                    for (const block of nextMessage.content) {
                        if (block.toolResult?.toolUseId) {
                            toolResultIds.add(block.toolResult.toolUseId);
                        }
                    }

                    // Find orphaned toolUse blocks (no matching toolResult)
                    const orphanedToolUse = toolUseBlocks.filter((tu) => !toolResultIds.has(tu.toolUseId));

                    if (orphanedToolUse.length > 0) {
                        // Inject synthetic toolResults for orphaned toolUse
                        const syntheticResults: ContentBlock[] = orphanedToolUse.map((tu) => ({
                            toolResult: {
                                toolUseId: tu.toolUseId,
                                content: [
                                    {
                                        text: `[Tool interrupted: The user stopped the operation before "${tu.name}" could execute.]`,
                                    },
                                ],
                            },
                        }));

                        // Prepend synthetic results to the next user message
                        const updatedNextMessage: Message = {
                            ...nextMessage,
                            content: [...syntheticResults, ...nextMessage.content],
                        };

                        // Replace the next message in our iteration
                        messages[i + 1] = updatedNextMessage;
                    }
                } else if (nextMessage && nextMessage.role === 'user' && !nextMessage.content) {
                    // Next message is a user message but has no content
                    // We need to add toolResults
                    const syntheticResults: ContentBlock[] = toolUseBlocks.map((tu) => ({
                        toolResult: {
                            toolUseId: tu.toolUseId,
                            content: [
                                {
                                    text: `[Tool interrupted: The user stopped the operation before "${tu.name}" could execute.]`,
                                },
                            ],
                        },
                    }));

                    const updatedNextMessage: Message = {
                        role: 'user',
                        content: syntheticResults,
                    };

                    messages[i + 1] = updatedNextMessage;
                }
                // Note: If there's no nextMessage, we leave the conversation as-is.
                // The toolUse blocks are expected to be there - the next turn will provide toolResults.
            }
        }
    }

    return result;
}

/**
 * Drop toolResult blocks whose toolUseId has no matching toolUse in the
 * immediately-preceding assistant message. Mirror of {@link fixOrphanedToolUse}:
 * that function synthesizes results for an unanswered toolUse (e.g. a cancelled
 * run); this one removes results left dangling after their toolUse was dropped
 * (e.g. by conversation compaction/trimming).
 *
 * Without this, the AWS Converse API rejects the request because every
 * toolResult must correspond to a toolUse in the previous message. Bedrock
 * conversations are already role-alternating, so a compaction that drops an
 * assistant toolUse turn leaves an orphaned toolResult (and a user/user
 * adjacency); dropping the orphan — and the now-empty message — repairs both.
 */
export function fixOrphanedToolResults(messages: Message[]): Message[] {
    if (messages.length === 0) return messages;
    const result: Message[] = [];
    for (let i = 0; i < messages.length; i++) {
        const message = messages[i];
        if (message.role !== 'user' || !message.content) {
            result.push(message);
            continue;
        }
        const hasToolResult = message.content.some((block) => block.toolResult);
        if (!hasToolResult) {
            result.push(message);
            continue;
        }
        const prev = messages[i - 1];
        const allowedIds = new Set<string>();
        if (prev && prev.role === 'assistant' && prev.content) {
            for (const block of prev.content) {
                if (block.toolUse?.toolUseId) allowedIds.add(block.toolUse.toolUseId);
            }
        }
        const filtered = message.content.filter((block) =>
            block.toolResult ? allowedIds.has(block.toolResult.toolUseId ?? '') : true,
        );
        // Drop the message if every block was an orphaned toolResult.
        if (filtered.length === 0) continue;
        result.push(filtered.length === message.content.length ? message : { ...message, content: filtered });
    }
    return result;
}
