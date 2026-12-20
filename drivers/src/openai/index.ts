import { AGENT_PROMPT_CACHE_KEY_PREFIX } from '@llumiverse/common';
import {
    type AIModel,
    type Completion,
    type CompletionChunkObject,
    type CompletionResult,
    type CompletionStream,
    type DecisionsOptions,
    type DecisionsResult,
    type DriverCompletionStream,
    type DriverOptions,
    type EmbeddingResultItem,
    type EmbeddingsOptions,
    type EmbeddingsResult,
    type ExecutionOptions,
    type ExecutionResponse,
    getConversationMeta,
    getModelCapabilities,
    getOpenAIPromptCacheTtls,
    incrementConversationTurn,
    isCompleteCutOffToolArguments,
    isCutOffFinishReason,
    isDedicatedInferenceModel,
    isJSONObjectText,
    isOpenAIGptVersionGTE,
    isOpenAIImageVersionGTE,
    type JSONSchema,
    LlumiverseError,
    type LlumiverseErrorContext,
    type Logger,
    ModelType,
    normalizeEmbeddingsOptions,
    OPENAI_DEFAULT_EMBEDDING_MODEL,
    type OpenAIPromptCacheTtl,
    type OpenAiDalleOptions,
    type OpenAiGptImageOptions,
    type OpenAiImageGenerationOptions,
    type OpenAiTextOptions,
    type PromptOptions,
    type PromptSegment,
    Providers,
    ReplayedToolNames,
    resolveModelProfile,
    setConversationMeta,
    stripBase64ImagesFromConversation,
    stripHeartbeatsFromConversation,
    supportsToolUse,
    type TextFallbackOptions,
    type ToolDefinition,
    type ToolUse,
    type TrainingPromptOptions,
    truncateLargeTextInConversation,
    unwrapConversationArray,
} from '@llumiverse/core';
import { FallbackCompletionStream } from '@llumiverse/core/driver';
import type OpenAI from 'openai';
import type { AzureOpenAI } from 'openai';
import { APIError } from 'openai/error';
import { assertConversationArray } from '../shared/conversation-shape.js';
import { resolveModelListingMetadata } from '../shared/model-listing.js';
import { logModelOptionException, resolveOpenAIEffort } from '../shared/model-option-exceptions.js';
import { logModelRefusal, type RefusalLogContext } from '../shared/refusal-log.js';
import { isResultSchemaInstruction, mergeResultSchemaInstructions } from '../shared/result-schema-instruction.js';
import { createToolChoiceConfigurationError } from '../shared/tool-choice-error.js';
import { executeOpenAIAudioRequest, openAIAudioTask } from './audio.js';
import { buildOpenAIDecisionRequest, fromOpenAIDecision } from './decisions.js';
import { mergeOpenAIExtraBody, type OpenAIExtraBody } from './extra_body.js';
import { canStreamImage, imageDataUrl, imageRequest } from './images.js';
import { logOpenAIInputTransformations } from './input-transformations.js';
import { OpenAICompatibleDriverBase } from './openai_compatible.js';
import {
    formatOpenAIDebugPrompt,
    formatOpenAILikeMultimodalPrompt,
    getImageMasks,
    omitUnreadableToolOutputParts,
} from './openai_format.js';
import { openAIResponsesContextManagement, trimOpenAIConversationToCompaction } from './responses-compaction.js';
import { formatOpenAISchema } from './schema.js';
import {
    applyOpenAIToolChanges,
    getOpenAIToolState,
    isOpenAIAdditionalToolsItem,
    type OpenAIConversationMeta,
    type OpenAIToolChanges,
    openAIToolChoiceForAllowed,
    supportsOpenAIToolChanges,
} from './tool-changes.js';
import { mapOpenAIImageStreamUsage, mapOpenAIImageUsage, mapOpenAIResponsesUsage } from './usage.js';

// Response API types
type ResponseInputItem = OpenAI.Responses.ResponseInputItem;
type EasyInputMessage = OpenAI.Responses.EasyInputMessage;
type OpenAIResponseServiceTier = OpenAI.Responses.ResponseCreateParams['service_tier'];
type OpenAIRequestOptions = Partial<TextFallbackOptions> & {
    seed?: OpenAiTextOptions['seed'];
    image_generation?: OpenAiImageGenerationOptions;
    image_detail?: 'low' | 'high' | 'auto';
    effort?: string;
    reasoning_effort?: string;
    reasoning_context?: 'auto' | 'current_turn' | 'all_turns';
    verbosity?: 'low' | 'medium' | 'high';
    prompt_cache_key?: string;
    cache_ttl?: OpenAIPromptCacheTtl;
    service_tier?: string;
    extra_body?: OpenAIExtraBody;
    /** Internal execution hint supplied after public model-option validation. */
    required_tool_name?: string;
    /** Internal execution hint used with a required named tool. */
    parallel_tool_calls?: boolean;
};

function getOpenAIResponseToolChoice(
    modelOptions: OpenAIRequestOptions | undefined,
): OpenAI.Responses.ResponseCreateParams['tool_choice'] {
    if (modelOptions?.required_tool_name) {
        return { type: 'function', name: modelOptions.required_tool_name };
    }
    return modelOptions?.tool_choice === 'any' ? 'required' : modelOptions?.tool_choice;
}

function assertOpenAIResponseToolChoiceAvailable(
    modelOptions: OpenAIRequestOptions | undefined,
    useTools: boolean,
    model: string,
    provider: string,
    operation: 'execute' | 'stream',
): void {
    const forced =
        typeof modelOptions?.required_tool_name === 'string' ||
        modelOptions?.tool_choice === 'required' ||
        modelOptions?.tool_choice === 'any';
    if (forced && !useTools) {
        throw createToolChoiceConfigurationError(
            '[OpenAI Responses API] A required tool choice was requested, but no tools are available.',
            { provider, model, operation },
        );
    }
}

function asOpenAIResponseServiceTier(serviceTier?: string): OpenAIResponseServiceTier {
    // The public option deliberately accepts future provider values that may predate the installed SDK union.
    return serviceTier as OpenAIResponseServiceTier;
}

type OpenAIErrorWithStatus = Error & { status?: unknown };
type MutableRoleItem = { role: 'user' | 'developer' | 'system' | 'assistant' };
type MutableInputImagePart = { type: string; detail?: string };
type OpenAIFunctionItem = ResponseInputItem & {
    type?: string;
    name?: string;
    arguments?: string;
    output?: string;
};
type OpenAIPromptCacheConfig = {
    input: ResponseInputItem[];
    options?: OpenAI.Responses.ResponseCreateParams['prompt_cache_options'];
};

// Helper function to convert string to CompletionResult[]
function textToCompletionResult(text: string): CompletionResult[] {
    return text ? [{ type: 'text', value: text }] : [];
}

function hasNumericStatus(error: unknown): boolean {
    return error instanceof Error && typeof (error as OpenAIErrorWithStatus).status === 'number';
}

function isOpenAIReasoningModel(model: string): boolean {
    const normalized = model.toLowerCase();
    return /(?:^|[/:.])o(?:1|3|4)(?:-|$)/.test(normalized) || isOpenAIGptVersionGTE(model, 5, 0);
}

function openAIReasoning(
    effort: string | undefined,
    isReasoningModel: boolean,
    context: OpenAIRequestOptions['reasoning_context'],
    model: string,
    policy: OpenAIResponsesPolicy | undefined,
): OpenAI.Responses.ResponseCreateParams['reasoning'] {
    if (!effort && !isReasoningModel && context === undefined) return undefined;
    return {
        effort,
        // Compatibility exception: retain reasoning summaries for the existing completion projection, unless the
        // driver's policy says its endpoint does not offer them.
        ...((policy?.requestsReasoningSummary?.(model) ?? true) && { summary: 'auto' }),
        ...(context && { context }),
    } as OpenAI.Responses.ResponseCreateParams['reasoning'];
}

function hasExplicitPromptCacheBreakpoint(item: ResponseInputItem): boolean {
    if (!('content' in item) || !Array.isArray(item.content)) {
        return false;
    }
    return item.content.some(
        (content) => 'prompt_cache_breakpoint' in content && content.prompt_cache_breakpoint?.mode === 'explicit',
    );
}

/**
 * Providers whose GPT-5.6 and later Responses endpoints accept `prompt_cache_options` and content-block breakpoints:
 * documented by OpenAI and Azure, and verified on Bedrock Mantle. Other OpenAI-compatible endpoints keep the
 * provider's default.
 */
const OPENAI_PROMPT_CACHE_LAYOUT_PROVIDERS: ReadonlySet<Providers> = new Set([
    Providers.openai,
    Providers.azure_openai,
    Providers.azure_foundry,
    Providers.bedrock_mantle,
]);

/** Whether the input continues a conversation (prior output, tool calls or tool results) rather than a single prompt. */
function isOpenAIConversationInput(input: ResponseInputItem[]): boolean {
    return input.some((item) => !('role' in item) || item.role === 'assistant');
}

/** A copy of an input message whose last content part ends an explicit cache breakpoint. */
function withOpenAIPromptCacheBreakpoint(item: EasyInputMessage): EasyInputMessage | undefined {
    const content =
        typeof item.content === 'string'
            ? [{ type: 'input_text' as const, text: item.content }]
            : item.content.map((part) => ({ ...part }));
    const lastContent = content.at(-1);
    if (!lastContent) return undefined;
    lastContent.prompt_cache_breakpoint = { mode: 'explicit' };
    return { ...item, content };
}

/**
 * The user message that holds the source a keyed prompt reuses across calls: the last one carrying an image, a file
 * or audio before the final message, else the first one after the instructions.
 */
function openAIPromptCacheSourceIndex(input: ResponseInputItem[], instructionsEnd: number): number {
    for (let index = input.length - 2; index > instructionsEnd; index--) {
        const item = input[index];
        if (
            'role' in item &&
            item.role === 'user' &&
            'content' in item &&
            Array.isArray(item.content) &&
            item.content.some(
                (part) => part.type === 'input_image' || part.type === 'input_file' || part.type === 'input_audio',
            )
        ) {
            return index;
        }
    }
    return instructionsEnd + 1;
}

/**
 * Chooses the prompt-cache layout for GPT-5.6 and later, following OpenAI's guidance
 * (https://developers.openai.com/api/docs/guides/prompt-caching):
 *
 * - Agent runs and conversations keep the provider's default implicit mode, whose breakpoint follows the latest
 *   message or tool output. Explicit mode would only look up the breakpoints of the current request and stop caching
 *   the growing history.
 * - A single prompt writes only what a later request can reuse: explicit mode with a breakpoint after the leading
 *   system/developer block (instructions and tools shared by every call of an interaction), and, when the caller sets
 *   `prompt_cache_key` to reuse a source across calls, after the source: the last user message with an image, a
 *   file or audio before the final message, else the first user message, which precedes the task that changes between those
 *   calls. Implicit mode would write the single-use suffix of every call at the cache-write rate. A keyed prompt with
 *   no separate source keeps implicit mode, so an identical request reads the whole prompt.
 *
 * Exception to provider defaults: the single-prompt layout replaces implicit mode, because Llumiverse knows the request
 * is not a conversation and implicit mode then bills each prompt's cache write without a later read. Breakpoints the
 * caller already placed are kept, and select explicit mode for a single prompt.
 */
function configureOpenAIPromptCaching(
    input: ResponseInputItem[],
    model: string,
    provider: Providers,
    promptCacheKey: string | undefined,
    cacheTtl: OpenAIPromptCacheTtl | undefined,
): OpenAIPromptCacheConfig {
    if (!OPENAI_PROMPT_CACHE_LAYOUT_PROVIDERS.has(provider) || !isOpenAIGptVersionGTE(model, 5, 6)) {
        return { input };
    }
    if (promptCacheKey?.startsWith(AGENT_PROMPT_CACHE_KEY_PREFIX) || isOpenAIConversationInput(input)) {
        return { input };
    }
    if (input.some(hasExplicitPromptCacheBreakpoint)) {
        return { input, options: { mode: 'explicit' } };
    }

    let instructionsEnd = -1;
    while (
        instructionsEnd + 1 < input.length &&
        'role' in input[instructionsEnd + 1] &&
        (input[instructionsEnd + 1] as MutableRoleItem).role !== 'user'
    ) {
        instructionsEnd++;
    }
    const markedInput = [...input];
    const mark = (index: number): boolean => {
        // The last item is the part that changes between calls; a breakpoint there would only write it.
        if (index < 0 || index >= input.length - 1) return false;
        const marked = withOpenAIPromptCacheBreakpoint(input[index] as EasyInputMessage);
        if (marked) markedInput[index] = marked;
        return marked !== undefined;
    };
    const instructionsMarked = mark(instructionsEnd);
    const sourceMarked = promptCacheKey !== undefined && mark(openAIPromptCacheSourceIndex(input, instructionsEnd));
    if (sourceMarked) {
        return { input: markedInput, options: { mode: 'explicit' } };
    }
    // A caller who asked for caching (a key or a lifetime) without a separate source keeps the default mode, which
    // also writes the whole prompt for an identical request to read.
    if (promptCacheKey || cacheTtl) {
        return { input: markedInput };
    }
    // Otherwise only the instructions are written; explicit mode without any breakpoint turns caching off, so the
    // prompt is not billed at the cache-write rate.
    return { input: instructionsMarked ? markedInput : input, options: { mode: 'explicit' } };
}

/**
 * Applies the caller's prompt-cache lifetime in the parameter the model takes: `prompt_cache_options.ttl` on GPT-5.6
 * and later, the legacy `prompt_cache_retention` on earlier models. A lifetime the model does not accept is dropped
 * with a warning instead of failing the request with a 400.
 */
function getPromptCacheRequestOptions(
    model: string,
    provider: Providers,
    cacheTtl: OpenAIPromptCacheTtl | undefined,
    options: OpenAIPromptCacheConfig['options'],
    logger?: Logger,
): Pick<OpenAI.Responses.ResponseCreateParams, 'prompt_cache_retention' | 'prompt_cache_options'> {
    if (!cacheTtl) return { prompt_cache_options: options };
    if (!getOpenAIPromptCacheTtls(model, provider).includes(cacheTtl)) {
        logModelOptionException(logger, model, { cache_ttl: cacheTtl }, ['cache_ttl'], 'openai_cache_ttl_unsupported');
        return { prompt_cache_options: options };
    }
    if (cacheTtl === '30m' || cacheTtl === '12h') {
        return { prompt_cache_options: { ...options, ttl: cacheTtl } };
    }
    return { prompt_cache_options: options, prompt_cache_retention: cacheTtl };
}

export interface OpenAIResponsesDriverBaseOptions extends DriverOptions {}

/**
 * Where a provider's Responses endpoint differs from OpenAI's. Each hook is optional, and an omitted one keeps
 * OpenAI's behaviour, so a driver states only its own differences.
 */
export interface OpenAIResponsesPolicy {
    /**
     * Whether a model takes a native result schema; undefined keeps the default (its tool support). Realtime models
     * never take one, whatever this returns.
     */
    supportsSchema?(model: string): boolean | undefined;
    /** Whether a model also gets the result schema in the prompt, next to the native format. Default: no. */
    supplementsSchemaInPrompt?(model: string): boolean;
    /** Whether reasoning requests ask for reasoning summaries (`summary: 'auto'`). Default: yes. */
    requestsReasoningSummary?(model: string): boolean;
    /** Headers for a request, such as the image-generation deployment Azure needs. */
    requestHeaders?(options: ExecutionOptions): Record<string, string> | undefined;
    /**
     * Provider fields for a request body, such as OpenRouter's routing preferences. They go under the caller's
     * `extra_body` and the fields the driver sets.
     */
    requestBody?(options: ExecutionOptions): OpenAIExtraBody | undefined;
    /** Request fields the endpoint documents as unsupported, left out of every request. */
    readonly omittedRequestFields?: readonly (keyof OpenAI.Responses.ResponseCreateParams)[];
}

/** A Responses request with the driver policy's body fields and omissions applied. */
function buildPolicyResponsesRequest<RequestT extends OpenAI.Responses.ResponseCreateParams>(
    driver: OpenAIResponsesContext,
    options: ExecutionOptions,
    request: RequestT,
    extraBody: OpenAIExtraBody | undefined,
): RequestT {
    const policy = driver.responsesPolicy;
    const policyBody = policy?.requestBody?.(options);
    const merged = mergeOpenAIExtraBody(
        request,
        policyBody ? { ...policyBody, ...extraBody } : extraBody,
        driver.logger,
        options.model,
    );
    if (!policy?.omittedRequestFields?.length) return merged;
    const omitted = policy.omittedRequestFields.filter((field) => merged[field] !== undefined);
    if (omitted.length === 0) return merged;
    driver.logger.debug(
        { model: options.model, provider: driver.provider, fields: omitted },
        'Responses request fields the endpoint does not support were left out',
    );
    const result = { ...merged };
    for (const field of omitted) delete result[field];
    return result;
}

/** What the shared Responses protocol needs from the driver it runs for: transport, model mapping and policy. */
export interface OpenAIResponsesContext {
    readonly provider: Providers;
    readonly logger: Logger;
    readonly responsesPolicy?: OpenAIResponsesPolicy;
    getResponsesService(options: ExecutionOptions): OpenAI;
    /** The model ID the endpoint takes for a llumiverse model ID. */
    getResponsesRequestModel(model: string): string;
    /** The model whose prompt-cache support applies, such as the source model of a deployment alias. */
    getPromptCacheSourceModel(model: string): string;
}

/** Reusable Responses text protocol shared by OpenAI-compatible transports. */
export class OpenAIResponsesProtocol {
    constructor(
        private readonly resolveRequestOptions: (
            options: Pick<ExecutionOptions, 'httpTimeout'>,
            signal?: AbortSignal,
        ) => { signal?: AbortSignal; timeout?: number } | undefined,
    ) {}

    private getRequestOptions(
        driver: OpenAIResponsesContext,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): OpenAI.RequestOptions | undefined {
        const base = this.resolveRequestOptions(options, signal);
        const headers = driver.responsesPolicy?.requestHeaders?.(options);
        return headers ? { ...base, headers } : base;
    }

    async requestTextCompletionStream(
        driver: OpenAIResponsesContext,
        prompt: ResponseInputItem[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<DriverCompletionStream> {
        if (options.compact_conversation) {
            const completion = await this.compactConversation(driver, prompt, options, 'stream', signal);
            return {
                async *[Symbol.asyncIterator]() {
                    yield {
                        result: completion.result,
                        token_usage: completion.token_usage,
                        finish_reason: completion.finish_reason,
                    };
                },
                finalizeConversation: () => completion.conversation,
            };
        }
        if (
            options.model_options?._option_id !== undefined &&
            options.model_options?._option_id !== 'openai-text' &&
            options.model_options?._option_id !== 'openai-thinking' &&
            options.model_options?._option_id !== 'bedrock-mantle-responses' &&
            options.model_options?._option_id !== 'text-fallback'
        ) {
            driver.logger.debug({ options: options.model_options }, 'Unexpected option id');
        }

        // Include conversation history (same as non-streaming)
        assertConversationArray(options.conversation, {
            provider: driver.provider,
            model: options.model,
            operation: 'stream',
        });
        // Fix orphaned function_call items (can occur when agent is stopped mid-tool-execution)
        let conversation = fixOrphanedToolResults(
            fixOrphanedToolUse(mergeResponsesPrompt(options.conversation, prompt, driver.logger)),
        );

        const toolDefs = getToolDefinitions(options.tools);
        const useTools = Boolean(toolDefs?.length && supportsToolUse(options.model, driver.provider, true));
        const tracked = trackOpenAIToolChanges(driver, options, conversation, useTools ? toolDefs : undefined);
        conversation = tracked.conversation;

        // When no tools are provided but conversation contains function_call/function_call_output
        // items (e.g. checkpoint summary calls), convert them to text to avoid API errors
        if (!useTools && !tracked.changes) {
            conversation = convertOpenAIFunctionItemsToText(conversation);
        }

        convertRoles(prompt, options.model);

        const model_options = options.model_options as OpenAIRequestOptions | undefined;
        assertOpenAIResponseToolChoiceAvailable(model_options, useTools, options.model, driver.provider, 'stream');
        insert_image_detail(prompt, model_options?.image_detail ?? 'auto');

        let parsedSchema: JSONSchema | undefined;
        let strictMode = false;
        if (
            options.result_schema &&
            supportsSchema(options.model, driver) &&
            options.prompt_cache_schema_suffix !== true
        ) {
            const formattedSchema = formatOpenAISchema(options.result_schema);
            parsedSchema = formattedSchema.schema;
            strictMode = formattedSchema.strict;
        }

        const requestedEffort = resolveOpenAIEffort(model_options, driver.logger, options.model);
        const isReasoningModel = isOpenAIReasoningModel(options.model);
        const reasoningContext = model_options?.reasoning_context;
        const reasoning = openAIReasoning(
            requestedEffort,
            isReasoningModel,
            reasoningContext,
            options.model,
            driver.responsesPolicy,
        );
        const includeThoughts = model_options?.include_thoughts !== false;
        const promptCacheKey = model_options?.prompt_cache_key ?? options.prompt_cache_key;

        // Prompt-cache support follows the source model, not a deployment alias that names another version.
        const promptCacheModel = driver.getPromptCacheSourceModel(options.model);
        const promptCache = configureOpenAIPromptCaching(
            replayableResponsesInput(conversation, options, driver),
            promptCacheModel,
            driver.provider,
            promptCacheKey,
            model_options?.cache_ttl,
        );
        const toolChoice = getOpenAIResponseToolChoice(model_options);
        const promptCacheRequestOptions = getPromptCacheRequestOptions(
            promptCacheModel,
            driver.provider,
            model_options?.cache_ttl,
            promptCache.options,
            driver.logger,
        );
        const request = buildPolicyResponsesRequest<OpenAI.Responses.ResponseCreateParamsStreaming>(
            driver,
            options,
            {
                stream: true,
                model: driver.getResponsesRequestModel(options.model),
                prompt_cache_key: promptCacheKey,
                ...promptCacheRequestOptions,
                input: promptCache.input,
                reasoning,
                include: reasoning ? ['reasoning.encrypted_content'] : undefined,
                temperature: isReasoningModel ? undefined : model_options?.temperature,
                top_p: isReasoningModel ? undefined : model_options?.top_p,
                max_output_tokens: model_options?.max_tokens,
                // Preserve supplied compatible options even when the Responses SDK does not declare them.
                ...(model_options?.seed !== undefined && { seed: model_options.seed }),
                service_tier: asOpenAIResponseServiceTier(model_options?.service_tier),
                tools: responseTools(
                    prompt,
                    model_options?.image_generation,
                    requestFunctionTools(tracked, useTools, toolDefs),
                ),
                tool_choice: model_options?.image_generation?.force
                    ? { type: 'image_generation' }
                    : requestToolChoice(tracked, useTools, toolChoice, !!model_options?.image_generation),
                parallel_tool_calls: useTools ? model_options?.parallel_tool_calls : undefined,
                text: buildResponseTextConfig(
                    parsedSchema,
                    strictMode,
                    model_options?.verbosity,
                    options.prompt_cache_schema_suffix === true && !!options.result_schema,
                ),
                context_management: openAIResponsesContextManagement(options.compaction, driver.logger, options.model),
            },
            model_options?.extra_body,
        );
        // Compatibility exception: retain historical omissions so saved Chat options do not break Responses callers.
        // Revisit only after reviewing these warnings and agreeing a migration with callers.
        logModelOptionException(
            driver.logger,
            options.model,
            model_options,
            ['stop_sequence', 'presence_penalty', 'frequency_penalty'],
            'openai_responses_chat_options',
        );
        // Compatibility exception: existing Responses reasoning requests omit sampling controls.
        if (isReasoningModel) {
            logModelOptionException(
                driver.logger,
                options.model,
                model_options,
                ['temperature', 'top_p'],
                'openai_reasoning_sampling',
            );
        }
        const requestOptions = this.getRequestOptions(driver, options, signal);
        const stream = requestOptions
            ? await driver.getResponsesService(options).responses.create(request, requestOptions)
            : await driver.getResponsesService(options).responses.create(request);

        return mapResponseStream(
            stream,
            includeThoughts,
            (response) =>
                finalizeOpenAIResponsesConversation(conversation, response.output, options, false, tracked.meta),
            model_options?.image_generation?.output_format,
            { logger: driver.logger, provider: driver.provider, model: options.model },
        );
    }

    async requestTextCompletion(
        driver: OpenAIResponsesContext,
        prompt: ResponseInputItem[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        if (options.compact_conversation) {
            return this.compactConversation(driver, prompt, options, 'execute', signal);
        }
        if (
            options.model_options?._option_id !== undefined &&
            options.model_options?._option_id !== 'openai-text' &&
            options.model_options?._option_id !== 'openai-thinking' &&
            options.model_options?._option_id !== 'bedrock-mantle-responses' &&
            options.model_options?._option_id !== 'text-fallback'
        ) {
            driver.logger.debug({ options: options.model_options }, 'Unexpected option id');
        }

        convertRoles(prompt, options.model);

        const model_options = options.model_options as OpenAIRequestOptions | undefined;
        insert_image_detail(prompt, model_options?.image_detail ?? 'auto');

        const toolDefs = getToolDefinitions(options.tools);
        const useTools = Boolean(toolDefs?.length && supportsToolUse(options.model, driver.provider));
        assertOpenAIResponseToolChoiceAvailable(model_options, useTools, options.model, driver.provider, 'execute');

        assertConversationArray(options.conversation, {
            provider: driver.provider,
            model: options.model,
            operation: 'execute',
        });
        // Fix orphaned function_call items (can occur when agent is stopped mid-tool-execution)
        let conversation = fixOrphanedToolResults(
            fixOrphanedToolUse(mergeResponsesPrompt(options.conversation, prompt, driver.logger)),
        );
        const tracked = trackOpenAIToolChanges(driver, options, conversation, useTools ? toolDefs : undefined);
        conversation = tracked.conversation;

        // When no tools are provided but conversation contains function_call/function_call_output
        // items (e.g. checkpoint summary calls), convert them to text to avoid API errors
        if (!useTools && !tracked.changes) {
            conversation = convertOpenAIFunctionItemsToText(conversation);
        }

        let parsedSchema: JSONSchema | undefined;
        let strictMode = false;
        if (
            options.result_schema &&
            supportsSchema(options.model, driver) &&
            options.prompt_cache_schema_suffix !== true
        ) {
            const formattedSchema = formatOpenAISchema(options.result_schema);
            parsedSchema = formattedSchema.schema;
            strictMode = formattedSchema.strict;
        }

        const requestedEffort = resolveOpenAIEffort(model_options, driver.logger, options.model);
        const isReasoningModel = isOpenAIReasoningModel(options.model);
        const reasoningContext = model_options?.reasoning_context;
        const reasoning = openAIReasoning(
            requestedEffort,
            isReasoningModel,
            reasoningContext,
            options.model,
            driver.responsesPolicy,
        );
        const promptCacheKey = model_options?.prompt_cache_key ?? options.prompt_cache_key;

        // Prompt-cache support follows the source model, not a deployment alias that names another version.
        const promptCacheModel = driver.getPromptCacheSourceModel(options.model);
        const promptCache = configureOpenAIPromptCaching(
            replayableResponsesInput(conversation, options, driver),
            promptCacheModel,
            driver.provider,
            promptCacheKey,
            model_options?.cache_ttl,
        );
        const toolChoice = getOpenAIResponseToolChoice(model_options);
        const promptCacheRequestOptions = getPromptCacheRequestOptions(
            promptCacheModel,
            driver.provider,
            model_options?.cache_ttl,
            promptCache.options,
            driver.logger,
        );
        const request = buildPolicyResponsesRequest<OpenAI.Responses.ResponseCreateParamsNonStreaming>(
            driver,
            options,
            {
                stream: false,
                model: driver.getResponsesRequestModel(options.model),
                prompt_cache_key: promptCacheKey,
                ...promptCacheRequestOptions,
                input: promptCache.input,
                reasoning,
                include: reasoning ? ['reasoning.encrypted_content'] : undefined,
                temperature: isReasoningModel ? undefined : model_options?.temperature,
                top_p: isReasoningModel ? undefined : model_options?.top_p,
                max_output_tokens: model_options?.max_tokens,
                // Preserve supplied compatible options even when the Responses SDK does not declare them.
                ...(model_options?.seed !== undefined && { seed: model_options.seed }),
                service_tier: asOpenAIResponseServiceTier(model_options?.service_tier),
                tools: responseTools(
                    prompt,
                    model_options?.image_generation,
                    requestFunctionTools(tracked, useTools, toolDefs),
                ),
                tool_choice: model_options?.image_generation?.force
                    ? { type: 'image_generation' }
                    : requestToolChoice(tracked, useTools, toolChoice, !!model_options?.image_generation),
                parallel_tool_calls: useTools ? model_options?.parallel_tool_calls : undefined,
                text: buildResponseTextConfig(
                    parsedSchema,
                    strictMode,
                    model_options?.verbosity,
                    options.prompt_cache_schema_suffix === true && !!options.result_schema,
                ),
                context_management: openAIResponsesContextManagement(options.compaction, driver.logger, options.model),
            },
            model_options?.extra_body,
        );
        // Compatibility exception: retain historical omissions so saved Chat options do not break Responses callers.
        // Revisit only after reviewing these warnings and agreeing a migration with callers.
        logModelOptionException(
            driver.logger,
            options.model,
            model_options,
            ['stop_sequence', 'presence_penalty', 'frequency_penalty'],
            'openai_responses_chat_options',
        );
        // Compatibility exception: existing Responses reasoning requests omit sampling controls.
        if (isReasoningModel) {
            logModelOptionException(
                driver.logger,
                options.model,
                model_options,
                ['temperature', 'top_p'],
                'openai_reasoning_sampling',
            );
        }
        const requestOptions = this.getRequestOptions(driver, options, signal);
        const res = requestOptions
            ? await driver.getResponsesService(options).responses.create(request, requestOptions)
            : await driver.getResponsesService(options).responses.create(request);

        const completion = extractOpenAIResponsesCompletion(driver, options, res);
        if (options.include_original_response) {
            completion.original_response = res;
        }

        completion.conversation = res.output.length
            ? finalizeOpenAIResponsesConversation(conversation, res.output, options, false, tracked.meta)
            : (incrementConversationTurn(
                  withOpenAIConversationMeta(
                      updateConversation(conversation, createAssistantMessageFromCompletion(completion)),
                      tracked.meta,
                  ),
              ) as ResponseInputItem[]);

        return completion;
    }

    /**
     * On-demand compaction (`POST /responses/compact`). The compacted output (the user messages, then one opaque
     * compaction item) replaces the conversation, and there is no answer: the summary is encrypted.
     */
    private async compactConversation(
        driver: OpenAIResponsesContext,
        prompt: ResponseInputItem[],
        options: ExecutionOptions,
        operation: 'execute' | 'stream',
        signal?: AbortSignal,
    ): Promise<Completion> {
        assertConversationArray(options.conversation, { provider: driver.provider, model: options.model, operation });
        convertRoles(prompt, options.model);
        const conversation = fixOrphanedToolResults(
            fixOrphanedToolUse(mergeResponsesPrompt(options.conversation, prompt, driver.logger)),
        );
        const model_options = options.model_options as OpenAIRequestOptions | undefined;
        // Compatibility exception: the compact endpoint has no summarization prompt to carry `instructions`, and the
        // threshold `compaction` settings belong to response requests, so both are left out of this one.
        logModelOptionException(
            driver.logger,
            options.model,
            options.compact_conversation,
            ['instructions'],
            'openai_compaction_instructions',
        );
        logModelOptionException(driver.logger, options.model, options, ['compaction'], 'openai_on_demand_compaction');
        const request: OpenAI.Responses.ResponseCompactParams = {
            model: driver.getResponsesRequestModel(options.model),
            // The compact endpoint takes no `tools`: the tools an `additional_tools` item added are declared again by
            // the next request, which starts from the compacted conversation (see trackOpenAIToolChanges).
            input: replayableResponsesInput(
                conversation.filter((item) => !isOpenAIAdditionalToolsItem(item)),
                options,
                driver,
            ),
            prompt_cache_key: model_options?.prompt_cache_key ?? options.prompt_cache_key,
        };
        const requestOptions = this.getRequestOptions(driver, options, signal);
        const res = requestOptions
            ? await driver.getResponsesService(options).responses.compact(request, requestOptions)
            : await driver.getResponsesService(options).responses.compact(request);

        return {
            result: [],
            token_usage: mapOpenAIResponsesUsage(res.usage),
            finish_reason: 'compaction',
            conversation: finalizeOpenAIResponsesConversation(
                [],
                res.output,
                options,
                true,
                withoutOpenAIToolState(getConversationMeta(options.conversation)),
            ),
            ...(options.include_original_response ? { original_response: res } : {}),
        };
    }
}

export abstract class OpenAIResponsesDriverBase extends OpenAICompatibleDriverBase<
    OpenAIResponsesDriverBaseOptions,
    ResponseInputItem[]
> {
    abstract provider:
        | Providers.openai
        | Providers.azure_openai
        | Providers.xai
        | Providers.azure_foundry
        | Providers.openai_compatible
        | Providers.openrouter
        | Providers.groq
        | Providers.togetherai;
    abstract service: OpenAI | AzureOpenAI;
    private readonly responsesProtocol: OpenAIResponsesProtocol;

    /** The prompt with inline image, file and audio data truncated, safe to log or keep with a failed completion. */
    override formatDebugPrompt(prompt: ResponseInputItem[]): ResponseInputItem[] {
        return formatOpenAIDebugPrompt(prompt);
    }

    protected isFileAudioModel(model: string): boolean {
        return (
            [Providers.openai, Providers.azure_foundry, Providers.openai_compatible].includes(this.provider) &&
            !!openAIAudioTask(model)
        );
    }

    override async execute(
        segments: PromptSegment[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<ExecutionResponse<OpenAI.Responses.ResponseInputItem[]>> {
        if (!this.isFileAudioModel(options.model)) return super.execute(segments, options, signal);
        return this.executeFileAudio(segments, options, signal);
    }

    protected async executeFileAudio(
        segments: PromptSegment[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<ExecutionResponse<OpenAI.Responses.ResponseInputItem[]>> {
        return executeOpenAIAudioRequest(
            this,
            this.service,
            segments,
            options,
            [],
            signal,
            this.getResponsesRequestModel(options.model),
            this.getDriverRequestOptions(options, signal),
        );
    }

    override async stream(
        segments: PromptSegment[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<CompletionStream<OpenAI.Responses.ResponseInputItem[]>> {
        if (!this.isFileAudioModel(options.model)) return super.stream(segments, options, signal);
        signal?.throwIfAborted();
        return new FallbackCompletionStream(this, [], options, (streamSignal) =>
            this.executeFileAudio(segments, options, signal ? AbortSignal.any([signal, streamSignal]) : streamSignal),
        );
    }

    constructor(opts: OpenAIResponsesDriverBaseOptions) {
        super(opts);
        this.responsesProtocol = new OpenAIResponsesProtocol((options, signal) =>
            this.getDriverRequestOptions(options, signal),
        );
    }

    protected async formatPrompt(
        segments: PromptSegment[],
        options: PromptOptions,
        signal?: AbortSignal,
    ): Promise<ResponseInputItem[]> {
        if (this.isImageModel(options.model)) {
            return formatOpenAILikeMultimodalPrompt(segments, {
                ...options,
                imageGeneration: true,
                result_schema: undefined,
            });
        }
        return formatOpenAIResponsesPrompt(this, segments, options, signal);
    }

    /** @internal Resolve the model identifier sent to the Responses transport. */
    getResponsesRequestModel(model: string): string {
        return model;
    }

    extractDataFromResponse(options: ExecutionOptions, result: OpenAI.Responses.Response): Completion {
        return extractOpenAIResponsesCompletion(this, options, result);
    }

    /** Per-driver differences from OpenAI's Responses endpoint; none by default. */
    readonly responsesPolicy?: OpenAIResponsesPolicy;

    requestTextCompletionStream(
        prompt: ResponseInputItem[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<DriverCompletionStream> {
        if (this.isImageModel(options.model)) return this.requestImageStream(prompt, options, signal);
        return this.responsesProtocol.requestTextCompletionStream(this, prompt, options, signal);
    }

    requestTextCompletion(
        prompt: ResponseInputItem[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        if (this.isImageModel(options.model)) return this.requestImageGeneration(prompt, options, signal);
        return this.responsesProtocol.requestTextCompletion(this, prompt, options, signal);
    }

    protected canStream(_options: ExecutionOptions): Promise<boolean> {
        if (this.isImageModel(_options.model)) {
            return Promise.resolve(canStreamImage(this.getImageSourceModel(_options.model), _options.model_options));
        }

        if (_options.model.includes('o1') && !(_options.model.includes('mini') || _options.model.includes('preview'))) {
            //o1 full does not support streaming
            //TODO: Update when OpenAI adds support for streaming, last check 16/02/2025
            return Promise.resolve(false);
        }
        return Promise.resolve(true);
    }

    /**
     * Build conversation context after streaming completion.
     * Reconstructs the assistant message from accumulated results and applies stripping.
     */
    buildStreamingConversation(
        prompt: ResponseInputItem[],
        result: unknown[],
        toolUse: unknown[] | undefined,
        options: ExecutionOptions,
    ): ResponseInputItem[] | undefined {
        return buildOpenAIResponsesStreamingConversation(this.provider, prompt, result, toolUse, options);
    }

    createTrainingPrompt(options: TrainingPromptOptions): Promise<string> {
        if (options.model.includes('gpt')) {
            return super.createTrainingPrompt(options);
        } else {
            // babbage, davinci not yet implemented
            throw new Error(`Unsupported model for training: ${options.model}`);
        }
    }

    // ========= management API =============

    async validateConnection(): Promise<boolean> {
        try {
            await this.service.models.list();
            return true;
        } catch {
            return false;
        }
    }

    async listModels(): Promise<AIModel[]> {
        return this._listModels();
    }

    async _listModels(filter?: (m: OpenAI.Models.Model) => boolean): Promise<AIModel[]> {
        let result = (await this.service.models.list()).data;

        // Intentional deny-list: OpenAI listing metadata does not describe execution capabilities. Exclude only
        // deterministic dedicated/legacy endpoint families; unknown future IDs remain visible for normal inference.
        const unsupportedEndpointPattern =
            /(?:^|[-_.:/])(?:embed|embeddings?|whisper|transcribe|audio|moderation|tts|realtime|babbage|davinci|computer[-_.:]use|sora)(?:[-_.:/]|$)/;

        //OpenAI has very little information, filtering based on name.
        result = result.filter((m) => {
            if (this.isFileAudioModel(m.id)) return true;
            return (
                !unsupportedEndpointPattern.test(m.id.toLowerCase()) &&
                !m.id.toLowerCase().includes('dall-e') &&
                (this.isImageModel(m.id) || !isDedicatedInferenceModel(m.id, this.provider))
            );
        });

        const models = filter ? result.filter(filter) : result;
        const aiModels = models
            .map((m) => {
                const modelMetadata = resolveModelListingMetadata(m.id, this.provider, {
                    retirement_date: m.shutdown_date,
                });
                let owner = m.owned_by;
                if (owner === 'system') {
                    owner = 'openai';
                }

                // Determine model type based on capabilities
                let modelType = this.isFileAudioModel(m.id) ? ModelType.Audio : ModelType.Text;
                if (this.isImageModel(m.id)) {
                    modelType = ModelType.Image;
                }

                return {
                    id: m.id,
                    name: m.id,
                    provider: this.provider,
                    owner: owner,
                    type: modelType,
                    ...modelMetadata,
                } satisfies AIModel;
            })
            .sort((a, b) => a.id.localeCompare(b.id));

        return aiModels;
    }

    async generateEmbeddings(options: EmbeddingsOptions): Promise<EmbeddingsResult> {
        return generateOpenAIEmbeddings(this.service, options, this.provider, (error, context) =>
            this.formatLlumiverseError(error, context),
        );
    }

    /**
     * `POST /v1/decisions`. Sent for any model, so the provider answers for models and deployments llumiverse does
     * not know yet; `supportsDecisions()` describes the known ones. Inputs the endpoint cannot carry (PDF, audio,
     * video) fail before the request with a `DecisionInputNotSupported` error.
     */
    override async decide(options: DecisionsOptions, signal?: AbortSignal): Promise<DecisionsResult> {
        const request = await buildOpenAIDecisionRequest(options, this.provider);
        try {
            const decision = await this.service.decisions.create(
                request,
                this.getDriverRequestOptions(options, signal),
            );
            return fromOpenAIDecision(decision, options.questions);
        } catch (error) {
            if (LlumiverseError.isLlumiverseError(error)) throw error;
            if (error instanceof Error && !hasNumericStatus(error)) throw error;
            throw this.formatLlumiverseError(error, {
                provider: this.provider,
                model: options.model,
                operation: 'execute',
            });
        }
    }

    isImageModel(model: string): boolean {
        return resolveModelProfile(this.getImageSourceModel(model), this.provider).family === 'image';
    }

    /**
     * Request image generation from standalone Images API
     * Reference images select the edit operation; text-only prompts select generation.
     */
    async requestImageGeneration(
        prompt: ResponseInputItem[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        const requestOptions = this.getDriverRequestOptions(options, signal);
        const request = await imageRequest(
            this.getImageService(),
            prompt,
            this.getResponsesRequestModel(options.model),
            options.model_options as OpenAiGptImageOptions | OpenAiDalleOptions | undefined,
            this.getImageSourceModel(options.model),
            { ...requestOptions, timeout: this.getDriverRequestTimeoutMs(options.httpTimeout) },
            this.getDriverFetch(),
        );
        const response = request.edit
            ? await this.getImageService().images.edit(request.edit, requestOptions)
            : await this.getImageService().images.generate(request.generate, requestOptions);
        if (!response.data?.some((image) => image.b64_json || image.url)) {
            throw new Error('Image response did not contain a completed image');
        }
        const requested = (options.model_options as OpenAiGptImageOptions | undefined)?.output_format;
        return {
            result: (response.data ?? []).flatMap((image): CompletionResult[] =>
                image.b64_json
                    ? [{ type: 'image', value: imageDataUrl(image.b64_json, response.output_format, requested) }]
                    : image.url
                      ? [{ type: 'image', value: image.url }]
                      : [],
            ),
            token_usage: mapOpenAIImageUsage(response.usage, response.svg_usage),
            original_response: options.include_original_response ? response : undefined,
        };
    }

    getImageSourceModel(model: string): string {
        return model;
    }

    /**
     * @internal The model whose prompt-cache support applies: the source model of a composite `<deployment>::<model>`
     * ID or of a configured deployment, rather than the deployment name.
     */
    getPromptCacheSourceModel(model: string): string {
        return promptCacheSourceModel(this.getImageSourceModel(model));
    }

    getImageService(): OpenAI {
        return this.service;
    }

    getResponsesService(_options: ExecutionOptions): OpenAI {
        return this.service;
    }

    async requestImageStream(
        prompt: ResponseInputItem[],
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<DriverCompletionStream> {
        // GIF and SVG outputs cannot stream, so direct stream calls return the whole image as one chunk.
        if (!canStreamImage(this.getImageSourceModel(options.model), options.model_options)) {
            const { result, token_usage } = await this.requestImageGeneration(prompt, options, signal);
            return {
                async *[Symbol.asyncIterator]() {
                    yield { result, token_usage } satisfies CompletionChunkObject;
                },
            };
        }
        const requestOptions = this.getDriverRequestOptions(options, signal);
        const request = await imageRequest(
            this.getImageService(),
            prompt,
            this.getResponsesRequestModel(options.model),
            options.model_options as OpenAiGptImageOptions | undefined,
            this.getImageSourceModel(options.model),
            { ...requestOptions, timeout: this.getDriverRequestTimeoutMs(options.httpTimeout) },
            this.getDriverFetch(),
        );
        const requestedFormat = (options.model_options as OpenAiGptImageOptions | undefined)?.output_format;
        const stream = request.edit
            ? await this.getImageService().images.edit({ ...request.edit, stream: true }, requestOptions)
            : await this.getImageService().images.generate({ ...request.generate, stream: true }, requestOptions);
        return {
            async *[Symbol.asyncIterator]() {
                let completed = false;
                for await (const event of stream) {
                    if (event.type !== 'image_generation.completed' && event.type !== 'image_edit.completed') continue;
                    completed = true;
                    yield {
                        result: [
                            {
                                type: 'image',
                                value: imageDataUrl(event.b64_json, event.output_format, requestedFormat),
                            },
                        ],
                        token_usage: mapOpenAIImageStreamUsage(event.usage),
                    } satisfies CompletionChunkObject;
                }
                if (!completed) throw new Error('Image stream ended without a completed image');
            },
        };
    }
}

/** Text embeddings through an OpenAI SDK client's `POST /embeddings`, in input order. */
export async function generateOpenAIEmbeddings(
    service: OpenAI,
    options: EmbeddingsOptions,
    provider: Providers,
    formatError: (error: unknown, context: LlumiverseErrorContext) => LlumiverseError,
): Promise<EmbeddingsResult> {
    const normalized = normalizeEmbeddingsOptions(options);
    const model = normalized.model ?? OPENAI_DEFAULT_EMBEDDING_MODEL;

    const texts: string[] = normalized.inputs.map((input) => {
        if (input.type !== 'text') {
            throw new Error(
                `Provider '${provider}' does not support '${input.type}' embeddings; only 'text' is supported.`,
            );
        }
        return input.text;
    });

    try {
        const res = await service.embeddings.create({
            input: texts,
            model,
            ...(normalized.dimensions ? { dimensions: normalized.dimensions } : {}),
            encoding_format: 'float',
        });

        // OpenAI does not guarantee data is returned in the same order as the input,
        // but does return a stable `index` per item. Sort by index to align with inputs.
        const ordered = [...res.data].sort((a, b) => a.index - b.index);
        const items = ordered.map((entry): EmbeddingResultItem => {
            if (!entry.embedding || entry.embedding.length === 0) {
                throw new Error(`OpenAI embedding empty for input index ${entry.index}`);
            }
            return { outputs: [{ values: entry.embedding, modality: 'text' }] };
        });

        const usage = res.usage
            ? { input_tokens: res.usage.prompt_tokens, input_text_tokens: res.usage.prompt_tokens }
            : undefined;

        return { model, results: items, usage };
    } catch (error) {
        if (LlumiverseError.isLlumiverseError(error)) throw error;
        if (error instanceof Error && !hasNumericStatus(error)) throw error;
        throw formatError(error, {
            provider,
            model,
            operation: 'execute',
        });
    }
}

/** The conversation after a streamed Responses request: the prompt, then the streamed answer and tool calls. */
export function buildOpenAIResponsesStreamingConversation(
    provider: Providers,
    prompt: ResponseInputItem[],
    result: unknown[],
    toolUse: unknown[] | undefined,
    options: ExecutionOptions,
): ResponseInputItem[] | undefined {
    // Build assistant message from accumulated CompletionResult[]
    const completionResults = result as CompletionResult[];

    const textContent = completionResultsToText(completionResults);

    assertConversationArray(options.conversation, {
        provider,
        model: options.model,
        operation: 'stream',
    });
    // Start with the conversation from options or the prompt
    let conversation = mergeResponsesPrompt(options.conversation, prompt);

    // Add assistant message as EasyInputMessage
    if (textContent) {
        const assistantMessage: EasyInputMessage = {
            type: 'message',
            role: 'assistant',
            content: textContent,
        };
        conversation = updateConversation(conversation, [assistantMessage]);
    }

    // Add function calls as separate items (Response API format)
    if (toolUse && toolUse.length > 0) {
        const functionCalls: OpenAI.Responses.ResponseFunctionToolCall[] = (toolUse as ToolUse[]).map((t) => ({
            type: 'function_call' as const,
            call_id: t.id,
            name: t.tool_name,
            arguments: typeof t.tool_input === 'string' ? t.tool_input : JSON.stringify(t.tool_input ?? {}),
        }));
        conversation = updateConversation(conversation, functionCalls);
    }

    // Increment turn counter, from the turn the stored conversation reached
    conversation = incrementConversationTurn(
        withOpenAIConversationMeta(conversation, getConversationMeta(options.conversation)),
    ) as ResponseInputItem[];

    // Apply stripping based on options
    const currentTurn = getConversationMeta(conversation).turnNumber;
    const stripOptions = {
        keepForTurns: options.stripImagesAfterTurns ?? Infinity,
        currentTurn,
        textMaxTokens: options.stripTextMaxTokens,
    };
    // As in finalizeOpenAIResponsesConversation, images stay while the agent works on the latest request.
    const items = unwrapConversationArray<ResponseInputItem>(conversation) ?? conversation;
    const activeTurnStart = openAIActiveTurnStart(items);
    const activeTurn = new Set<unknown>(activeTurnStart >= 0 ? items.slice(activeTurnStart) : []);
    let processedConversation = stripBase64ImagesFromConversation(conversation, {
        ...stripOptions,
        preserveSubtree: (value) => activeTurn.has(value),
    });
    processedConversation = truncateLargeTextInConversation(processedConversation, stripOptions);
    processedConversation = stripHeartbeatsFromConversation(processedConversation, {
        keepForTurns: options.stripHeartbeatsAfterTurns ?? 1,
        currentTurn,
    });

    return processedConversation as ResponseInputItem[];
}

/** The source model of a composite `<deployment>::<model>` ID, whose prompt-cache support applies; others as is. */
export function promptCacheSourceModel(model: string): string {
    return model.split('::').pop() ?? model;
}

/** The completion of a non-streamed Responses request: results, tool calls, usage and finish reason. */
function extractOpenAIResponsesCompletion(
    context: Pick<OpenAIResponsesContext, 'provider' | 'logger'>,
    options: ExecutionOptions,
    result: OpenAI.Responses.Response,
): Completion {
    assertOpenAIResponseSucceeded(result);
    const tokenInfo = mapOpenAIResponsesUsage(result.usage, result.tool_usage);
    logOpenAIInputTransformations(context.logger, result.input_transformations, {
        provider: context.provider,
        model: options.model,
    });

    // An incomplete response may have stopped inside its last function call. Leave that call out when its arguments
    // are not complete JSON or are an empty object, rather than return it with invented empty input; earlier calls
    // had finished. The streaming path does the same.
    const lastCall =
        result.status === 'incomplete'
            ? result.output.filter((item) => item.type === 'function_call').at(-1)
            : undefined;
    const tools = collectTools(
        lastCall && !isCompleteCutOffToolArguments(lastCall.arguments)
            ? result.output.filter((item) => item !== lastCall)
            : result.output,
    );
    const finish_reason = responseFinishReason(result, tools);
    const refusalDetails = responseRefusalDetails(result);
    if (refusalDetails) {
        logModelRefusal(context.logger, {
            provider: context.provider,
            model: options.model,
            streaming: false,
            finish_reason,
            provider_finish_reason: result.incomplete_details?.reason ?? result.status,
            response_id: result.id,
            details: refusalDetails,
        });
    }
    // Collect all parts in order (text and images)
    const includeThoughts = (options.model_options as OpenAIRequestOptions | undefined)?.include_thoughts !== false;
    const allResults = extractCompletionResults(
        result.output,
        includeThoughts,
        (options.model_options as OpenAIRequestOptions | undefined)?.image_generation?.output_format,
    );

    // A cut-off stop with nothing left to return is still a valid result: the stop is what the caller needs.
    if (allResults.length === 0 && !tools && !isCutOffFinishReason(finish_reason)) {
        context.logger.error({ result }, '[OpenAI] Response is not valid');
        throw new Error('Response is not valid: no data');
    }

    return {
        result: allResults,
        token_usage: tokenInfo,
        service_tier: result.service_tier ?? undefined,
        finish_reason,
        tool_use: tools,
    };
}

/** The prompt for a Responses text request: the prompt copy of the result schema only where it is needed. */
export function formatOpenAIResponsesPrompt(
    context: Pick<OpenAIResponsesContext, 'provider' | 'responsesPolicy'> &
        Partial<Pick<OpenAIResponsesContext, 'logger'>>,
    segments: PromptSegment[],
    options: PromptOptions,
    signal?: AbortSignal,
): Promise<ResponseInputItem[]> {
    const schemaSuffix = options.prompt_cache_schema_suffix === true && !!options.result_schema;
    const nativeSchemaOnly =
        supportsSchema(options.model, context) &&
        !(context.responsesPolicy?.supplementsSchemaInPrompt?.(options.model) ?? false);
    const resultSchema = nativeSchemaOnly && !schemaSuffix ? undefined : options.result_schema;
    return formatOpenAILikeMultimodalPrompt(segments, {
        ...options,
        logger: context.logger,
        provider: context.provider,
        result_schema: resultSchema,
        resultSchemaPosition: schemaSuffix ? 'suffix' : undefined,
        signal,
    });
}

function completionResultsToText(completionResults: CompletionResult[] | undefined): string {
    if (!completionResults) {
        return '';
    }
    return completionResults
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
}

function buildResponseTextConfig(
    schema: JSONSchema | undefined,
    strict: boolean,
    verbosity: OpenAIRequestOptions['verbosity'] | undefined,
    jsonObject: boolean = false,
): OpenAI.Responses.ResponseTextConfig | undefined {
    if (!schema && !verbosity && !jsonObject) {
        return undefined;
    }
    return {
        ...(schema
            ? {
                  format: {
                      type: 'json_schema' as const,
                      name: 'format_output',
                      schema,
                      strict,
                  },
              }
            : jsonObject
              ? { format: { type: 'json_object' as const } }
              : {}),
        ...(verbosity ? { verbosity } : {}),
    };
}

function createAssistantMessageFromCompletion(completion: Completion): ResponseInputItem[] {
    const textContent = completionResultsToText(completion.result);
    const result: ResponseInputItem[] = [];

    // Add assistant text message if present
    if (textContent) {
        const assistantMessage: EasyInputMessage = {
            type: 'message',
            role: 'assistant',
            content: textContent,
        };
        result.push(assistantMessage);
    }

    // Add function calls as separate items (Response API format)
    if (completion.tool_use && completion.tool_use.length > 0) {
        for (const t of completion.tool_use) {
            const functionCall: OpenAI.Responses.ResponseFunctionToolCall = {
                type: 'function_call',
                call_id: t.id,
                name: t.tool_name,
                arguments: typeof t.tool_input === 'string' ? t.tool_input : JSON.stringify(t.tool_input ?? {}),
            };
            result.push(functionCall);
        }
    }

    return result;
}

export function mapResponseStream(
    stream: AsyncIterable<OpenAI.Responses.ResponseStreamEvent>,
    includeThoughts = false,
    finalize?: (response: OpenAI.Responses.Response) => unknown | Promise<unknown>,
    requestedFormat?: string,
    refusalLog?: { logger: Logger; provider: string; model: string },
): DriverCompletionStream {
    const logRefusal = (context: Omit<RefusalLogContext, 'provider' | 'model' | 'streaming'>) => {
        if (refusalLog) {
            logModelRefusal(refusalLog.logger, {
                provider: refusalLog.provider,
                model: refusalLog.model,
                streaming: true,
                ...context,
            });
        }
    };
    const toolCallMetadata = new Map<string, { syntheticId: string; callId?: string; name?: string }>();
    // Synthetic ids of the calls whose arguments were already yielded, from deltas or a completed event.
    const callsWithArguments = new Set<string>();
    const announcedCalls = new Set<string>();
    // The synthetic id under which each call reached the caller. An endpoint may use the same string as one call's item
    // id and another call's `call_id`, so the two are kept apart.
    const syntheticIdByCallId = new Map<string, string>();
    const syntheticIdByItemId = new Map<string, string>();
    let finalResponse: OpenAI.Responses.Response | undefined;

    const rememberSyntheticId = (item: OpenAI.Responses.ResponseFunctionToolCall, outputIndex: number) => {
        const syntheticId = `tool_${outputIndex}`;
        if (item.call_id && !syntheticIdByCallId.has(item.call_id)) syntheticIdByCallId.set(item.call_id, syntheticId);
        if (item.id && !syntheticIdByItemId.has(item.id)) syntheticIdByItemId.set(item.id, syntheticId);
    };

    /**
     * The synthetic id of each item in the terminal response. Some Responses-compatible endpoints number that output
     * differently from their stream events, and a call read by position would then reach the caller a second time. That
     * takes a position at which no call was streamed, so only then are the provider's ids used, and only when they lead
     * every call to a different streamed call. Otherwise every item keeps its position.
     */
    const terminalSyntheticIds = (output: OpenAI.Responses.ResponseOutputItem[]): string[] => {
        const byPosition = output.map((_item, index) => `tool_${index}`);
        const wasStreamed = (syntheticId: string) =>
            announcedCalls.has(syntheticId) || callsWithArguments.has(syntheticId);
        if (output.every((item, index) => item.type !== 'function_call' || wasStreamed(byPosition[index]))) {
            return byPosition;
        }
        const byProviderId = new Map<number, string>();
        for (const [index, item] of output.entries()) {
            if (item.type !== 'function_call') continue;
            const byCallId = syntheticIdByCallId.get(item.call_id);
            const byItemId = syntheticIdByItemId.get(item.id ?? '');
            const syntheticId = byCallId ?? byItemId;
            if (!syntheticId || (byItemId && byItemId !== syntheticId)) return byPosition;
            byProviderId.set(index, syntheticId);
        }
        if (new Set(byProviderId.values()).size < byProviderId.size) return byPosition;
        return byPosition.map((syntheticId, index) => byProviderId.get(index) ?? syntheticId);
    };

    /**
     * The arguments of a completed call, unless they were already yielded for that call. Only a complete JSON object is
     * taken: a response cut off inside its last call must still leave that call without arguments, so it is dropped.
     */
    const completedCallArguments = (
        syntheticId: string,
        callId: string,
        name: string,
        args: string | undefined,
    ): (ToolUse<unknown> & { _actual_id?: string }) | undefined => {
        if (!args || callsWithArguments.has(syntheticId) || !isJSONObjectText(args)) return undefined;
        callsWithArguments.add(syntheticId);
        return { id: syntheticId, _actual_id: callId, tool_name: name, tool_input: args };
    };

    return {
        async *[Symbol.asyncIterator]() {
            let hasTextDeltas = false;
            let refusalText = '';
            let responseId: string | undefined;
            const emittedImages = new Set<string>();
            for await (const event of stream) {
                if (event.type === 'response.created') {
                    responseId = event.response.id;
                }
                if (event.type === 'response.output_item.added' && event.item.type === 'function_call') {
                    rememberSyntheticId(event.item, event.output_index);
                    const syntheticId = `tool_${event.output_index}`;
                    announcedCalls.add(syntheticId);
                    const callId = event.item.call_id ?? event.item.id;
                    const metadata = { syntheticId, callId, name: event.item.name };
                    if (event.item.id) {
                        toolCallMetadata.set(event.item.id, metadata);
                    }
                    if (event.item.call_id) {
                        toolCallMetadata.set(event.item.call_id, metadata);
                    }
                    const toolUse: ToolUse<unknown> & { _actual_id?: string } = {
                        id: syntheticId,
                        _actual_id: callId,
                        tool_name: event.item.name,
                        tool_input: '',
                    };
                    yield {
                        result: [],
                        tool_use: [toolUse],
                    } satisfies CompletionChunkObject;
                } else if (event.type === 'response.function_call_arguments.delta') {
                    const metadata = toolCallMetadata.get(event.item_id);
                    const syntheticId = metadata?.syntheticId ?? `tool_${event.output_index}`;
                    const callId = metadata?.callId ?? event.item_id;
                    if (event.delta) {
                        callsWithArguments.add(syntheticId);
                    }
                    const toolUse: ToolUse<unknown> & { _actual_id?: string } = {
                        id: syntheticId,
                        _actual_id: callId,
                        tool_name: metadata?.name ?? '',
                        tool_input: event.delta,
                    };
                    yield {
                        result: [],
                        tool_use: [toolUse],
                    } satisfies CompletionChunkObject;
                } else if (event.type === 'response.function_call_arguments.done') {
                    // Some Responses-compatible endpoints send a call's arguments only in its completed events,
                    // without deltas. Without this, every such call would reach the caller with empty input.
                    const metadata = toolCallMetadata.get(event.item_id);
                    const syntheticId = metadata?.syntheticId ?? `tool_${event.output_index}`;
                    const toolUse = completedCallArguments(
                        syntheticId,
                        metadata?.callId ?? event.item_id,
                        metadata?.name ?? '',
                        event.arguments,
                    );
                    if (toolUse) {
                        yield { result: [], tool_use: [toolUse] } satisfies CompletionChunkObject;
                    }
                } else if (event.type === 'response.output_item.done' && event.item.type === 'function_call') {
                    const syntheticId = `tool_${event.output_index}`;
                    const toolUse = completedCallArguments(
                        syntheticId,
                        event.item.call_id ?? event.item.id ?? syntheticId,
                        event.item.name,
                        event.item.arguments,
                    );
                    if (announcedCalls.has(syntheticId) || toolUse) {
                        rememberSyntheticId(event.item, event.output_index);
                    }
                    if (toolUse) {
                        yield { result: [], tool_use: [toolUse] } satisfies CompletionChunkObject;
                    }
                } else if (event.type === 'response.output_item.done' && event.item.type === 'image_generation_call') {
                    const results = extractCompletionResults([event.item], false, requestedFormat);
                    if (results.length && !emittedImages.has(event.item.id)) {
                        emittedImages.add(event.item.id);
                        yield { result: results } satisfies CompletionChunkObject;
                    }
                } else if (event.type === 'response.output_text.delta') {
                    hasTextDeltas = true;
                    yield {
                        result: textToCompletionResult(event.delta),
                    } satisfies CompletionChunkObject;
                } else if (event.type === 'response.output_text.done') {
                    // Fallback: some models (e.g. gpt-5 with json_schema structured output) buffer
                    // the entire output and never emit delta events — only the done event with the
                    // full text. Emit it here only when no deltas arrived to avoid duplication.
                    if (!hasTextDeltas && event.text) {
                        yield {
                            result: textToCompletionResult(event.text),
                        } satisfies CompletionChunkObject;
                    }
                } else if (
                    event.type === 'response.reasoning_summary_text.delta' ||
                    event.type === 'response.reasoning_text.delta'
                ) {
                    if (includeThoughts && event.delta) {
                        yield { result: [{ type: 'thoughts', value: event.delta }] } satisfies CompletionChunkObject;
                    }
                } else if (event.type === 'response.refusal.delta') {
                    refusalText += event.delta;
                } else if (event.type === 'response.refusal.done') {
                    logRefusal({
                        response_id: responseId,
                        details: {
                            type: 'refusal',
                            refusal: event.refusal || refusalText,
                        } satisfies OpenAI.Responses.ResponseOutputRefusal,
                    });
                    throw new Error(`[OpenAI] Model refused: ${event.refusal || refusalText}`);
                } else if (event.type === 'error' || (event as { type: string }).type === 'response.error') {
                    // Retain the legacy event alias for compatible endpoints; OpenAI emits `error`.
                    const errEvent = event as OpenAI.Responses.ResponseErrorEvent;
                    throw new APIError(undefined, errEvent, errEvent.message, undefined);
                } else if (
                    event.type === 'response.completed' ||
                    event.type === 'response.incomplete' ||
                    event.type === 'response.failed'
                ) {
                    finalResponse = event.response;
                    if (refusalLog) {
                        logOpenAIInputTransformations(refusalLog.logger, event.response.input_transformations, {
                            provider: refusalLog.provider,
                            model: refusalLog.model,
                        });
                    }
                    const syntheticIds = terminalSyntheticIds(event.response.output);
                    const missedArguments = event.response.output.flatMap((item, index) => {
                        if (item.type !== 'function_call') return [];
                        const toolUse = completedCallArguments(
                            syntheticIds[index],
                            item.call_id ?? item.id ?? syntheticIds[index],
                            item.name,
                            item.arguments,
                        );
                        return toolUse ? [toolUse] : [];
                    });
                    if (missedArguments.length > 0) {
                        yield { result: [], tool_use: missedArguments } satisfies CompletionChunkObject;
                    }
                    const finalTools = collectTools(event.response.output);
                    const finish_reason = responseFinishReason(event.response, finalTools);
                    const refusalDetails = responseRefusalDetails(event.response);
                    if (refusalDetails) {
                        logRefusal({
                            finish_reason,
                            provider_finish_reason: event.response.incomplete_details?.reason ?? event.response.status,
                            response_id: event.response.id,
                            details: refusalDetails,
                        });
                    }
                    yield {
                        result: event.response.output.flatMap((item): CompletionResult[] => {
                            if (item.type !== 'image_generation_call' || emittedImages.has(item.id)) return [];
                            const results = extractCompletionResults([item], false, requestedFormat);
                            if (results.length) emittedImages.add(item.id);
                            return results;
                        }),
                        finish_reason,
                        token_usage: mapOpenAIResponsesUsage(event.response.usage, event.response.tool_usage),
                        service_tier: event.response.service_tier ?? undefined,
                    } satisfies CompletionChunkObject;
                    // Preserve provider usage even when the terminal response is failed/incomplete;
                    // the next iterator step surfaces the provider error to the caller.
                    assertOpenAIResponseSucceeded(event.response);
                }
            }
        },
        finalizeConversation: finalize
            ? () => {
                  if (!finalResponse) throw new Error('OpenAI Responses stream ended without a final response');
                  return finalize(finalResponse);
              }
            : undefined,
    };
}

function insert_image_detail(items: ResponseInputItem[], detail_level: string): ResponseInputItem[] {
    if (detail_level === 'auto' || detail_level === 'low' || detail_level === 'high') {
        for (const item of items) {
            // Check if it's an EasyInputMessage or Message with content array
            if ('role' in item && 'content' in item && item.role !== 'assistant') {
                const content = (item as EasyInputMessage).content;
                if (Array.isArray(content)) {
                    for (const part of content) {
                        if (typeof part === 'object' && part.type === 'input_image') {
                            (part as MutableInputImagePart).detail = detail_level;
                        }
                    }
                }
            }
        }
    }
    return items;
}

function convertRoles(items: ResponseInputItem[], model: string): ResponseInputItem[] {
    //New openai models use developer role instead of system
    if (model.includes('o1') || model.includes('o3')) {
        if (model.includes('o1-mini') || model.includes('o1-preview')) {
            //o1-mini and o1-preview support neither system nor developer
            for (const item of items) {
                if ('role' in item && (item as EasyInputMessage).role === 'system') {
                    (item as MutableRoleItem).role = 'user';
                }
            }
        } else {
            //Models newer than o1 use developer role
            for (const item of items) {
                if ('role' in item && (item as EasyInputMessage).role === 'system') {
                    (item as MutableRoleItem).role = 'developer';
                }
            }
        }
    }
    return items;
}

// Native structured output is sent only for models the directory knows to take tools, which typically also take a
// JSON schema; unknown models get no native schema. Realtime models take tools but not structured output.
function supportsSchema(model: string, context: Pick<OpenAIResponsesContext, 'provider' | 'responsesPolicy'>): boolean {
    const realtimeModel = model.includes('realtime');
    if (realtimeModel) {
        return false;
    }
    const policy = context.responsesPolicy?.supportsSchema?.(model);
    if (policy !== undefined) return policy;
    return getModelCapabilities(model, context.provider).tool_support === true;
}

/**
 * Converts function_call and function_call_output items to text messages in OpenAI conversation.
 * Preserves tool call information while removing structured items that require
 * tools to be defined in the API request.
 */
/**
 * Give every replayed function_call item a name the Responses API accepts (`[a-zA-Z0-9_-]{1,64}`), without
 * touching the caller's items. function_call_output items pair by call_id and carry no name.
 */
export function sanitizeResponsesToolCallNames(
    items: ResponseInputItem[],
    names: ReplayedToolNames,
): ResponseInputItem[] {
    return items.map((item) => {
        if (item.type !== 'function_call') return item;
        const name = names.safe(item.name);
        return name === item.name ? item : { ...item, name };
    });
}

/**
 * The conversation as the request sends it.
 *
 * Compatibility exception: a replayed call to an undeclared tool whose name the provider rejects (empty,
 * `multi_tool_use.parallel`, dotted) would fail every later turn with a 400, so the request carries a safe
 * name. The stored conversation keeps the emitted name.
 */
const RESPONSES_ASSISTANT_OUTPUT_TYPES = new Set([
    'reasoning',
    'function_call',
    'image_generation_call',
    'item_reference',
    'web_search_call',
    'file_search_call',
    'code_interpreter_call',
    'computer_call',
    'local_shell_call',
    'shell_call',
    'mcp_call',
    'mcp_list_tools',
    'mcp_approval_request',
    'custom_tool_call',
    'apply_patch_call',
    'tool_search_call',
]);

function isResponsesAssistantItem(item: ResponseInputItem): boolean {
    const type = (item as { type?: unknown }).type;
    if (typeof type === 'string' && RESPONSES_ASSISTANT_OUTPUT_TYPES.has(type)) return true;
    return 'role' in item && item.role === 'assistant';
}

function isResponsesReasoningFollower(item: ResponseInputItem): boolean {
    const type = (item as { type?: unknown }).type;
    if (type === 'reasoning') return false;
    return isResponsesAssistantItem(item);
}

/**
 * Enforce OpenAI Responses API reasoning/function_call pairing on the request input without mutating caller items:
 * - A `function_call` carrying a server item `id` (`fc_...`) without a preceding `reasoning` item in its assistant
 *   turn causes OpenAI to reject the request with 400 ("Item 'fc_...' of type 'function_call' was provided without
 *   its required 'reasoning' item: 'rs_...'"). Stripping only the optional server `id` preserves `call_id` (and its
 *   `function_call_output` symmetry), `name`, and `arguments` while allowing stateless replay.
 * - A `reasoning` item (`rs_...`) with no following assistant output item in its turn causes OpenAI to reject with
 *   400 ("Item 'rs_...' of type 'reasoning' was provided without its required following item"). Dropping the dangling
 *   reasoning item avoids that failure.
 *
 * Valid `[reasoning, function_call, ...]` turns are returned untouched so prompt caching and encrypted reasoning
 * replay are completely unaffected.
 */
export function sanitizeResponsesReasoningPairing(
    items: ResponseInputItem[],
    options?: {
        logger?: Logger;
        provider?: string;
        model?: string;
        isReasoningModel?: boolean;
    },
): ResponseInputItem[] {
    let hasReasoningInBlock = false;
    let sawAnyReasoning = false;
    let strippedFunctionCallIds = 0;
    let firstStrippedId: string | undefined;
    let droppedReasoningCount = 0;
    let firstDroppedReasoningId: string | undefined;
    let changed = false;

    const result: ResponseInputItem[] = [];
    for (let i = 0; i < items.length; i++) {
        const item = items[i];
        if (!isResponsesAssistantItem(item)) {
            hasReasoningInBlock = false;
            result.push(item);
            continue;
        }

        if (item.type === 'reasoning') {
            sawAnyReasoning = true;
            let hasFollower = false;
            for (let j = i + 1; j < items.length; j++) {
                const candidate = items[j];
                if (!isResponsesAssistantItem(candidate)) break;
                if (isResponsesReasoningFollower(candidate)) {
                    hasFollower = true;
                    break;
                }
            }
            if (!hasFollower) {
                droppedReasoningCount++;
                if (!firstDroppedReasoningId && typeof item.id === 'string') {
                    firstDroppedReasoningId = item.id;
                }
                changed = true;
                continue;
            }
            hasReasoningInBlock = true;
            result.push(item);
            continue;
        }

        if (
            item.type === 'function_call' &&
            !hasReasoningInBlock &&
            typeof item.id === 'string' &&
            item.id.length > 0
        ) {
            const { id, ...withoutId } = item;
            strippedFunctionCallIds++;
            if (!firstStrippedId) firstStrippedId = id;
            changed = true;
            result.push(withoutId);
            continue;
        }

        result.push(item);
    }

    if (options?.logger) {
        if (droppedReasoningCount > 0) {
            options.logger.warn(
                {
                    provider: options.provider,
                    model: options.model,
                    dropped_reasoning_count: droppedReasoningCount,
                    first_reasoning_id: firstDroppedReasoningId,
                },
                '[OpenAI] Dropped dangling reasoning items without a following assistant output item',
            );
        }
        if (strippedFunctionCallIds > 0 && (options.isReasoningModel || sawAnyReasoning)) {
            options.logger.warn(
                {
                    provider: options.provider,
                    model: options.model,
                    stripped_function_call_id_count: strippedFunctionCallIds,
                    first_function_call_id: firstStrippedId,
                },
                '[OpenAI] Stripped server item id from orphaned function_call items missing their paired reasoning item',
            );
        }
    }

    return changed ? result : items;
}

/**
 * The request input for a conversation. Only the request copy changes; the conversation returned to the caller keeps
 * what it holds, so a later turn on another model still has every attachment:
 * - tool calls get names the endpoint accepts;
 * - orphaned function_call server IDs and dangling reasoning items are sanitized for replay
 *   ({@link sanitizeResponsesReasoningPairing});
 * - tool outputs keep only the attachments the model can read, judged on the source model of a deployment alias
 *   ({@link omitUnreadableToolOutputParts}).
 */
function replayableResponsesInput(
    conversation: ResponseInputItem[],
    options: ExecutionOptions,
    driver: Pick<OpenAIResponsesContext, 'logger' | 'provider' | 'getPromptCacheSourceModel'>,
): ResponseInputItem[] {
    const names = new ReplayedToolNames(options.tools);
    const named = sanitizeResponsesToolCallNames(conversation, names);
    names.logRewrites(driver.logger, { provider: driver.provider, model: options.model });
    const sourceModel = driver.getPromptCacheSourceModel(options.model);
    const paired = sanitizeResponsesReasoningPairing(named, {
        logger: driver.logger,
        provider: driver.provider,
        model: options.model,
        isReasoningModel: isOpenAIReasoningModel(sourceModel),
    });
    return omitUnreadableToolOutputParts(paired, 'openai_responses', sourceModel, {
        provider: driver.provider,
        logger: driver.logger,
    });
}

export function convertOpenAIFunctionItemsToText(items: ResponseInputItem[]): ResponseInputItem[] {
    const hasFunctionItems = items.some((item) => {
        const type = (item as OpenAIFunctionItem).type;
        return type === 'function_call' || type === 'function_call_output';
    });
    if (!hasFunctionItems) return items;

    const result: ResponseInputItem[] = [];
    for (let i = 0; i < items.length; i++) {
        const item = items[i];
        const typed = item as OpenAIFunctionItem;
        if (typed.type === 'reasoning') {
            // Drop reasoning items whose only paired followers in this assistant block are function_call items
            // being converted to plain text so no `rs_*` item is left orphaned before a synthetic text message.
            let hasSurvivingNonFunctionFollower = false;
            let hasConvertedFunctionCallFollower = false;
            for (let j = i + 1; j < items.length; j++) {
                const candidate = items[j];
                if (!isResponsesAssistantItem(candidate)) break;
                if (candidate.type === 'reasoning') continue;
                if (candidate.type === 'function_call') {
                    hasConvertedFunctionCallFollower = true;
                } else {
                    hasSurvivingNonFunctionFollower = true;
                }
            }
            if (hasConvertedFunctionCallFollower && !hasSurvivingNonFunctionFollower) {
                continue;
            }
            result.push(item);
            continue;
        }
        if (typed.type === 'function_call') {
            const argsStr = typed.arguments || '';
            const truncated = argsStr.length > 500 ? `${argsStr.substring(0, 500)}...` : argsStr;
            result.push({
                role: 'assistant' as const,
                content: `[Tool call: ${typed.name}(${truncated})]`,
            });
            continue;
        }
        if (typed.type === 'function_call_output') {
            const output = typed.output || 'No output';
            const truncated = output.length > 500 ? `${output.substring(0, 500)}...` : output;
            result.push({
                role: 'user' as const,
                content: `[Tool result: ${truncated}]`,
            });
            continue;
        }
        result.push(item);
    }
    return result;
}

function getToolDefinitions(tools: ToolDefinition[] | undefined | null): OpenAI.Responses.FunctionTool[] | undefined {
    return tools ? tools.map(getToolDefinition) : undefined;
}
function getToolDefinition(toolDef: ToolDefinition): OpenAI.Responses.FunctionTool {
    let parsedSchema: JSONSchema | undefined;
    let strictMode = false;
    if (toolDef.input_schema) {
        // TODO: type assertion here is not safe, does not work with satisfies.
        const formattedSchema = formatOpenAISchema(toolDef.input_schema as JSONSchema);
        parsedSchema = formattedSchema.schema;
        strictMode = formattedSchema.strict;
    }

    return {
        type: 'function',
        name: toolDef.name,
        description: toolDef.description,
        parameters: parsedSchema ?? null,
        strict: strictMode,
    };
}

/** The schema copy a Responses prompt carries as a system or developer message, if this item is one. */
function responsesResultSchemaInstructionText(item: ResponseInputItem): string | undefined {
    if (!('role' in item) || item.role === 'user' || !('content' in item)) return undefined;
    const content = item.content;
    if (typeof content === 'string') return isResultSchemaInstruction(content) ? content : undefined;
    if (!Array.isArray(content) || content.length !== 1) return undefined;
    const part = content[0] as { type?: string; text?: unknown };
    return part.type === 'input_text' && isResultSchemaInstruction(part.text) ? part.text : undefined;
}

/**
 * Merges a new prompt into the stored conversation for a request without storing a schema copy again on every
 * turn. Suffix copies (`prompt_cache_schema_suffix`) are user messages and are left alone.
 */
function mergeResponsesPrompt(conversation: unknown, items: ResponseInputItem[], logger?: Logger): ResponseInputItem[] {
    const history = conversation
        ? (unwrapConversationArray<ResponseInputItem>(conversation) ?? (conversation as ResponseInputItem[]))
        : [];
    return mergeResultSchemaInstructions(history, items ?? [], responsesResultSchemaInstructionText, logger);
}

/** A conversation with the metadata (turn number, tool state) it carries between turns. */
function withOpenAIConversationMeta(
    conversation: ResponseInputItem[],
    meta: OpenAIConversationMeta,
): ResponseInputItem[] {
    return setConversationMeta(conversation, meta) as ResponseInputItem[];
}

function withoutOpenAIToolState(meta: OpenAIConversationMeta): OpenAIConversationMeta {
    const { openai_tools: _tools, ...rest } = meta;
    return rest;
}

interface TrackedOpenAIToolChanges {
    conversation: ResponseInputItem[];
    /** The tools to send and the state to store, when the conversation tracks tool changes. */
    changes?: OpenAIToolChanges;
    /** The metadata to store with the conversation after this request. */
    meta: OpenAIConversationMeta;
}

/**
 * Keep `tools` as the conversation first declared them on a model that takes tool changes (see tool-changes.ts).
 * Elsewhere the tools are sent as requested, and the `additional_tools` items and tool state an earlier model stored
 * are dropped, since the request declares every tool it offers.
 */
function trackOpenAIToolChanges(
    driver: Pick<OpenAIResponsesContext, 'provider' | 'getPromptCacheSourceModel'>,
    options: ExecutionOptions,
    conversation: ResponseInputItem[],
    requested: OpenAI.Responses.FunctionTool[] | undefined,
): TrackedOpenAIToolChanges {
    const meta: OpenAIConversationMeta = getConversationMeta(options.conversation);
    if (supportsOpenAIToolChanges(driver.getPromptCacheSourceModel(options.model), driver.provider)) {
        const changes = applyOpenAIToolChanges(conversation, getOpenAIToolState(options.conversation), requested);
        if (changes) return { conversation: changes.input, changes, meta: { ...meta, openai_tools: changes.state } };
    }
    return {
        conversation: conversation.some(isOpenAIAdditionalToolsItem)
            ? conversation.filter((item) => !isOpenAIAdditionalToolsItem(item))
            : conversation,
        meta: withoutOpenAIToolState(meta),
    };
}

function requestFunctionTools(
    tracked: TrackedOpenAIToolChanges,
    useTools: boolean,
    toolDefs: OpenAI.Responses.FunctionTool[] | undefined,
): OpenAI.Responses.Tool[] {
    if (tracked.changes) return tracked.changes.tools;
    return useTools ? (toolDefs ?? []) : [];
}

function requestToolChoice(
    tracked: TrackedOpenAIToolChanges,
    useTools: boolean,
    toolChoice: OpenAI.Responses.ResponseCreateParams['tool_choice'],
    imageGeneration: boolean,
): OpenAI.Responses.ResponseCreateParams['tool_choice'] {
    if (tracked.changes) {
        return openAIToolChoiceForAllowed(
            useTools ? toolChoice : undefined,
            tracked.changes.allowed,
            imageGeneration ? [{ type: 'image_generation' }] : [],
        );
    }
    return useTools ? toolChoice : undefined;
}

function updateConversation(conversation: unknown, items: ResponseInputItem[]): ResponseInputItem[] {
    if (!items) {
        // Unwrap array if wrapped, otherwise treat as array
        const unwrapped = unwrapConversationArray<ResponseInputItem>(conversation);
        return unwrapped ?? ((conversation as ResponseInputItem[]) || []);
    }
    if (!conversation) {
        return items;
    }
    // Unwrap array if wrapped, otherwise treat as array
    const unwrapped = unwrapConversationArray<ResponseInputItem>(conversation);
    const convArray = unwrapped ?? (conversation as ResponseInputItem[]);
    return [...convArray, ...items];
}

/**
 * The index of the latest request the agent is still working on: the last user message, when the conversation ends
 * in a tool call. -1 once the model has answered.
 */
function openAIActiveTurnStart(items: ResponseInputItem[]): number {
    const last = items.findLast((item) => item.type !== 'reasoning');
    if (last?.type !== 'function_call') return -1;
    return items.findLastIndex((item) => 'role' in item && item.role === 'user');
}

function finalizeOpenAIResponsesConversation(
    conversation: ResponseInputItem[],
    output: OpenAI.Responses.ResponseOutputItem[],
    options: ExecutionOptions,
    compacted = false,
    meta: OpenAIConversationMeta = getConversationMeta(options.conversation),
): ResponseInputItem[] {
    // The output of an on-demand compaction replaces the conversation as is: its user messages come before the
    // compaction item and must be kept.
    const updated = updateConversation(conversation, output as ResponseInputItem[]);
    const trimmed = compacted ? (output as ResponseInputItem[]) : trimOpenAIConversationToCompaction(updated);
    // A new compaction item supersedes the `additional_tools` items before it, so the next request declares its tools
    // again (the compaction already restarts the cache).
    const items =
        trimmed.length === updated.length || compacted
            ? trimmed
            : trimmed.filter((i) => !isOpenAIAdditionalToolsItem(i));
    let completed = withOpenAIConversationMeta(
        items,
        trimmed.length === updated.length && !compacted ? meta : withoutOpenAIToolState(meta),
    );
    // Images stay while the agent is still working on the latest request, as in the Claude drivers: only the turns
    // it has answered lose them once the conversation reaches stripImagesAfterTurns.
    const activeTurnStart = openAIActiveTurnStart(items);
    const activeTurn = new Set<unknown>(activeTurnStart >= 0 ? items.slice(activeTurnStart) : []);
    completed = incrementConversationTurn(completed) as ResponseInputItem[];
    const currentTurn = getConversationMeta(completed).turnNumber;
    const preserveSubtree = (value: unknown): boolean => {
        if (!value || typeof value !== 'object') return false;
        if ('type' in value && (value.type === 'image_generation_call' || value.type === 'additional_tools'))
            return true;
        const encryptedContent = (value as { encrypted_content?: unknown }).encrypted_content;
        return typeof encryptedContent === 'string' && encryptedContent.length > 0;
    };
    const stripOptions = {
        keepForTurns: options.stripImagesAfterTurns ?? Infinity,
        currentTurn,
        textMaxTokens: options.stripTextMaxTokens,
        preserveSubtree,
    };
    if (currentTurn >= (options.stripImagesAfterTurns ?? Infinity)) {
        const items = unwrapConversationArray<ResponseInputItem>(completed) ?? completed;
        completed = setConversationMeta(
            items.map((item) =>
                'type' in item && item.type === 'image_generation_call' && item.id
                    ? { type: 'item_reference', id: item.id }
                    : item,
            ),
            getConversationMeta(completed),
        ) as ResponseInputItem[];
    }
    let processed = stripBase64ImagesFromConversation(completed, {
        ...stripOptions,
        preserveSubtree: (value) => activeTurn.has(value) || preserveSubtree(value),
    });
    processed = truncateLargeTextInConversation(processed, {
        ...stripOptions,
        preserveSubtree: (value) =>
            preserveSubtree(value) ||
            (!!value && typeof value === 'object' && 'type' in value && value.type === 'input_image'),
    });
    processed = stripHeartbeatsFromConversation(processed, {
        keepForTurns: options.stripHeartbeatsAfterTurns ?? 1,
        currentTurn,
        preserveSubtree,
    });
    return processed as ResponseInputItem[];
}

export function collectTools(output?: OpenAI.Responses.ResponseOutputItem[]): ToolUse<unknown>[] | undefined {
    if (!output) {
        return undefined;
    }

    const tools: ToolUse<unknown>[] = [];
    for (const item of output) {
        if (item.type === 'function_call') {
            const id = item.call_id || item.id;
            if (!id) {
                continue;
            }
            tools.push({
                id,
                tool_name: item.name ?? '',
                tool_input: safeJsonParse(item.arguments),
            });
        }
    }
    return tools.length > 0 ? tools : undefined;
}

/**
 * Collect all parts (text and images) from response output in order.
 * This preserves the original ordering of text and image parts.
 */
function extractCompletionResults(
    output?: OpenAI.Responses.ResponseOutputItem[],
    includeThoughts = true,
    requestedFormat?: string,
): CompletionResult[] {
    if (!output) {
        return [];
    }

    const results: CompletionResult[] = [];
    for (const item of output) {
        if (item.type === 'reasoning' && includeThoughts) {
            for (const summary of item.summary ?? []) {
                if (summary.type === 'summary_text' && summary.text)
                    results.push({ type: 'thoughts', value: summary.text });
            }
        }
        if (item.type === 'message') {
            // Extract text from message content
            for (const part of item.content) {
                if (part.type === 'output_text' && part.text) {
                    results.push({
                        type: 'text',
                        value: part.text,
                    });
                }
            }
        } else if (item.type === 'image_generation_call' && item.status === 'completed' && item.result) {
            // GPT-image models return base64 encoded images in result field
            const base64Data = item.result;
            // Format as data URL for consistency with other image outputs
            const imageUrl = imageDataUrl(base64Data, item.output_format, requestedFormat);
            results.push({
                type: 'image',
                value: imageUrl,
            });
        }
    }
    return results;
}

/** Refusal parts and content-filter details from a Responses API response. */
type ResponseRefusalDetails = {
    refusals?: OpenAI.Responses.ResponseOutputRefusal[];
    incomplete_details?: OpenAI.Responses.Response['incomplete_details'];
};

function responseRefusalDetails(response: OpenAI.Responses.Response): ResponseRefusalDetails | undefined {
    const refusals = response.output.flatMap((item) =>
        item.type === 'message'
            ? item.content.filter((part): part is OpenAI.Responses.ResponseOutputRefusal => part.type === 'refusal')
            : [],
    );
    const contentFiltered = response.incomplete_details?.reason === 'content_filter';
    if (!refusals.length && !contentFiltered) return undefined;
    return {
        ...(refusals.length ? { refusals } : {}),
        ...(contentFiltered ? { incomplete_details: response.incomplete_details } : {}),
    };
}

function responseFinishReason(
    response: OpenAI.Responses.Response,
    tools?: ToolUse<unknown>[] | undefined,
): string | undefined {
    // An incomplete response can stop after a function call has started, so its stop is reported even when calls
    // are present: callers must not mistake those calls for a completed `tool_use` turn.
    if (response.status === 'incomplete') {
        if (response.incomplete_details?.reason === 'max_output_tokens') {
            return 'length';
        }
        return response.incomplete_details?.reason ?? 'incomplete';
    }
    if (tools && tools.length > 0) {
        return 'tool_use';
    }
    if (response.status && response.status !== 'completed') {
        return response.status;
    }
    return 'stop';
}

type OpenAIResponseFailure = Error & {
    code: string;
    status: number;
};

function responseErrorStatus(code: string): number {
    if (code === 'rate_limit_exceeded') return 429;
    if (code === 'server_error') return 500;
    if (code === 'vector_store_timeout') return 408;
    if (code === 'image_file_not_found') return 404;
    // Known policy, prompt, residency, and image-validation failures are request errors.
    if (
        code === 'invalid_prompt' ||
        code === 'data_residency_mismatch' ||
        code === 'bio_policy' ||
        code.startsWith('invalid_image') ||
        code === 'image_too_large' ||
        code === 'image_too_small' ||
        code === 'image_parse_error' ||
        code === 'image_content_policy_violation' ||
        code === 'unsupported_image_media_type' ||
        code === 'empty_image_file' ||
        code === 'image_file_too_large'
    ) {
        return 400;
    }
    // Unknown failed-response codes are not evidence of a transient provider failure. Treat them
    // as non-retryable request errors so one billed failure cannot fan out into a retry storm.
    return 400;
}

function openAIResponseFailure(response: OpenAI.Responses.Response): OpenAIResponseFailure {
    const code = response.error?.code ?? 'response_failed';
    const detail = response.error?.message ?? 'The provider returned a failed response without error details.';
    const responseId = response.id ? ` [response ${response.id}]` : '';
    const error = new Error(`[OpenAI Responses API] ${detail} (${code})${responseId}`) as OpenAIResponseFailure;
    error.name = 'OpenAIResponseError';
    error.code = code;
    error.status = responseErrorStatus(code);
    return error;
}

function assertOpenAIResponseSucceeded(response: OpenAI.Responses.Response): void {
    if (response.status === 'failed') {
        throw openAIResponseFailure(response);
    }
}

/**
 * Fix orphaned function_call items in the OpenAI Responses API conversation.
 *
 * When an agent is stopped mid-tool-execution, the conversation may contain
 * function_call items without matching function_call_output items. The OpenAI
 * Responses API requires every function_call to have a matching function_call_output.
 *
 * This function detects such cases and injects synthetic function_call_output items
 * indicating the tools were interrupted, allowing the conversation to continue.
 */
export function fixOrphanedToolUse(items: ResponseInputItem[]): ResponseInputItem[] {
    if (items.length < 2) return items;

    // First pass: collect all function_call_output call_ids
    const outputCallIds = new Set<string>();
    for (const item of items) {
        if ('type' in item && item.type === 'function_call_output' && item.call_id != null) {
            outputCallIds.add(item.call_id);
        }
    }

    // Second pass: build result, injecting synthetic outputs for orphaned function_calls
    const result: ResponseInputItem[] = [];
    const pendingCalls = new Map<string, string>(); // call_id -> tool name

    for (const item of items) {
        if ('type' in item && item.type === 'function_call') {
            const fc = item as OpenAI.Responses.ResponseFunctionToolCall;
            // Only track if there's no matching output anywhere in the conversation
            if (!outputCallIds.has(fc.call_id)) {
                pendingCalls.set(fc.call_id, fc.name ?? 'unknown');
            }
            result.push(item);
        } else if ('type' in item && item.type === 'function_call_output') {
            result.push(item);
        } else {
            // Before any non-function item, flush pending orphaned calls
            if (pendingCalls.size > 0) {
                for (const [callId, toolName] of pendingCalls) {
                    result.push({
                        type: 'function_call_output',
                        call_id: callId,
                        output: `[Tool interrupted: The user stopped the operation before "${toolName}" could execute.]`,
                    });
                }
                pendingCalls.clear();
            }
            result.push(item);
        }
    }

    // Handle trailing orphans at the end of the conversation
    if (pendingCalls.size > 0) {
        for (const [callId, toolName] of pendingCalls) {
            result.push({
                type: 'function_call_output',
                call_id: callId,
                output: `[Tool interrupted: The user stopped the operation before "${toolName}" could execute.]`,
            });
        }
    }

    return result;
}

/**
 * Drop function_call_output items whose call_id has no matching function_call
 * item anywhere in the input. Mirror of {@link fixOrphanedToolUse}: that
 * synthesizes outputs for calls left unanswered (e.g. a cancelled run); this
 * removes outputs left dangling after their function_call was dropped (e.g. by
 * conversation compaction/trimming). The OpenAI Responses API requires every
 * function_call_output to reference a prior function_call's call_id.
 */
export function fixOrphanedToolResults(items: ResponseInputItem[]): ResponseInputItem[] {
    if (items.length === 0) return items;
    const callIds = new Set<string>();
    for (const item of items) {
        if ('type' in item && item.type === 'function_call') {
            callIds.add(item.call_id);
        }
    }
    return items.filter((item) => {
        if ('type' in item && item.type === 'function_call_output') {
            return item.call_id != null && callIds.has(item.call_id);
        }
        return true;
    });
}

function safeJsonParse(value: unknown): unknown {
    if (typeof value !== 'string') {
        return value;
    }
    try {
        return JSON.parse(value);
    } catch {
        return value;
    }
}

function responseTools(
    prompt: ResponseInputItem[],
    config: OpenAiImageGenerationOptions | undefined,
    functions: OpenAI.Responses.Tool[],
): OpenAI.Responses.Tool[] | undefined {
    if (!config) return functions.length ? functions : undefined;
    if (!config.model) throw new Error('Image generation tool requires an image model');
    const { force: _force, ...settings } = config;
    const masks = getImageMasks(prompt);
    if (masks.length > 1 || (masks.length && settings.input_image_mask))
        throw new Error('Only one image mask is supported');
    const mask = masks[0];
    const model = settings.model.split('::').pop() ?? settings.model;
    return [
        ...functions,
        {
            ...settings,
            model,
            type: 'image_generation',
            input_fidelity:
                isOpenAIImageVersionGTE(model, 2) && !isOpenAIImageVersionGTE(model, 2, 5)
                    ? undefined
                    : settings.input_fidelity,
            input_image_mask: mask
                ? { image_url: mask.image_url ?? undefined, file_id: mask.file_id ?? undefined }
                : settings.input_image_mask,
        },
    ];
}
