import { randomUUID } from 'node:crypto';
import type { ApiError } from '@google/genai';
import {
    type Background,
    type Candidate,
    type Content,
    FinishReason,
    FunctionCallingConfigMode,
    type FunctionDeclaration,
    type FunctionResponsePart,
    type GenerateContentConfig,
    type GenerateContentParameters,
    type GenerateContentResponse,
    type GenerateContentResponsePromptFeedback,
    type GenerateContentResponseUsageMetadata,
    HarmBlockThreshold,
    HarmCategory,
    ImageReferenceType,
    type ImageTask,
    MediaModality,
    MediaResolution,
    Modality,
    type Part,
    PartMediaResolutionLevel,
    ProminentPeople,
    type SafetyRating,
    type SafetySetting,
    type ThinkingConfig,
    ThinkingLevel,
    type Tool,
} from '@google/genai';
import {
    type AIModel,
    type Completion,
    type CompletionResult,
    type DataSource,
    type DriverCompletionStream,
    type ExecutionOptions,
    type ExecutionTokenUsage,
    formatOmittedAttachmentNote,
    GEMINI_TOOL_NAME_RULES,
    getConversationMeta,
    type HttpTimeoutOptions,
    hasGeminiSamplingRestriction,
    incrementConversationTurn,
    isGeminiModelVersionGte,
    isNanoBananaVersionGte,
    isPermanentAuthErrorMessage,
    isToolResultAttachmentSupported,
    type JSONObject,
    LlumiverseError,
    type LlumiverseErrorContext,
    type Logger,
    ModelType,
    type PromptOptions,
    PromptRole,
    type PromptSegment,
    ReplayedToolNames,
    readStreamAsBase64,
    type StatelessExecutionOptions,
    setConversationMeta,
    stripBase64ImagesFromConversation,
    stripHeartbeatsFromConversation,
    type ToolDefinition,
    type ToolUse,
    truncateLargeTextInConversation,
    unwrapConversationArray,
    type VertexAIGeminiOptions,
} from '@llumiverse/core';
import { asyncMap } from '@llumiverse/core/async';
import { boundedAudioStream, storeAudioResult } from '../../shared/audio.js';
import { assertConversationArray } from '../../shared/conversation-shape.js';
import { truncateBinaryForDebug } from '../../shared/debug-prompt.js';
import { logModelOptionException } from '../../shared/model-option-exceptions.js';
import { logModelRefusal } from '../../shared/refusal-log.js';
import { createToolChoiceConfigurationError } from '../../shared/tool-choice-error.js';
import { splitToolResultFiles, withAttachmentNotes } from '../../shared/tool-result-attachments.js';
import type { GenerateContentPrompt, VertexAIDriver } from '../index.js';
import type { ModelDefinition } from '../models.js';
import { generateWithGeminiContextCache } from './gemini-context-cache.js';

type GoogleApiErrorLike = Pick<ApiError, 'status' | 'message'>;
type GeminiFinishReasonHandling = { message: string; retryable: boolean };

const geminiFinishReasonHandling: Partial<Record<FinishReason, GeminiFinishReasonHandling>> = {
    [FinishReason.SAFETY]: {
        message: 'Gemini blocked the response because it may violate safety policies.',
        retryable: false,
    },
    [FinishReason.RECITATION]: {
        message: 'Gemini blocked the response because it may reproduce protected source material.',
        retryable: false,
    },
    [FinishReason.LANGUAGE]: {
        message: 'Gemini stopped because the response used an unsupported language.',
        retryable: false,
    },
    [FinishReason.BLOCKLIST]: {
        message: 'Gemini blocked the response because it contains a forbidden term.',
        retryable: false,
    },
    [FinishReason.PROHIBITED_CONTENT]: {
        message: 'Gemini blocked the response because it may contain prohibited content.',
        retryable: false,
    },
    [FinishReason.SPII]: {
        message: 'Gemini blocked the response because it may contain sensitive personal information.',
        retryable: false,
    },
    [FinishReason.IMAGE_SAFETY]: {
        message: 'Gemini blocked the generated image because it may violate safety policies.',
        retryable: false,
    },
    [FinishReason.IMAGE_PROHIBITED_CONTENT]: {
        message: 'Gemini blocked the generated image because it may contain prohibited content.',
        retryable: false,
    },
    [FinishReason.IMAGE_RECITATION]: {
        message: 'Gemini blocked the generated image because it may reproduce protected source material.',
        retryable: false,
    },
    // Model Armor, escalation rules and Prohibited Use Policy limits are policy decisions; retrying does not help.
    [FinishReason.MODEL_ARMOR]: {
        message: 'Gemini blocked the response through a Model Armor policy.',
        retryable: false,
    },
    [FinishReason.ESCALATION]: {
        message: 'Gemini filtered the request through an escalation rule.',
        retryable: false,
    },
    [FinishReason.PUP_LIMITED_DISABLED]: {
        message: 'Gemini stopped because the account is limited or disabled for Prohibited Use Policy violations.',
        retryable: false,
    },
    // The request itself lacks a thought signature, so resending it unchanged fails the same way.
    [FinishReason.MISSING_THOUGHT_SIGNATURE]: {
        message: 'Gemini rejected the request because a thought signature is missing from the conversation.',
        retryable: false,
    },
    [FinishReason.MALFORMED_FUNCTION_CALL]: {
        message: 'Gemini generated an invalid function call.',
        retryable: true,
    },
    // A malformed generation, like a malformed function call, may succeed on another attempt.
    [FinishReason.MALFORMED_RESPONSE]: {
        message: 'Gemini generated a malformed response.',
        retryable: true,
    },
    [FinishReason.NO_IMAGE]: { message: 'Gemini did not generate the requested image.', retryable: true },
    [FinishReason.IMAGE_OTHER]: {
        message: 'Gemini stopped image generation for an unspecified reason.',
        retryable: true,
    },
    [FinishReason.OTHER]: { message: 'Gemini stopped generation for an unspecified reason.', retryable: true },
};

/**
 * Media too large to send inline. The caller's input is at fault, so it is reported as a non-retryable 413 rather
 * than as an unclassified failure, which callers would attribute to the provider.
 */
export class GeminiInlineMediaLimitError extends Error {
    readonly status = 413;

    constructor(message: string) {
        super(message);
        this.name = 'GeminiInlineMediaLimitError';
    }
}

class GeminiFinishReasonError extends Error {
    readonly retryable: boolean | undefined;

    constructor(
        readonly finishReason: FinishReason,
        readonly finishMessage?: string,
        readonly safetyRatings?: SafetyRating[],
    ) {
        super(formatGeminiFinishReasonErrorMessage(finishReason, finishMessage, safetyRatings));
        this.name = 'GeminiFinishReasonError';
        this.retryable = geminiFinishReasonHandling[finishReason]?.retryable;
    }
}

function formatGeminiFinishReasonErrorMessage(
    finishReason: FinishReason,
    finishMessage?: string,
    safetyRatings?: SafetyRating[],
): string {
    const summary =
        geminiFinishReasonHandling[finishReason]?.message ??
        'Gemini stopped generation with an unsupported finish reason.';

    const details = [`${summary} Finish reason: ${finishReason}.`];
    if (finishMessage) details.push(`Finish message: ${finishMessage}.`);
    if (safetyRatings?.length) details.push(`Safety ratings: ${JSON.stringify(safetyRatings)}.`);
    return details.join(' ');
}

function supportsStructuredOutput(options: PromptOptions): boolean {
    // Gemini 1.0 Ultra does not support JSON output, 1.0 Pro does.
    return !!options.result_schema && !options.model.includes('ultra');
}

export function resolveVertexAIServiceTier(modelOptions?: VertexAIGeminiOptions): string | undefined {
    return modelOptions?.service_tier ?? (modelOptions?.flex ? 'flex' : undefined);
}

export function normalizeVertexAIResolvedServiceTier(trafficType?: string): string | undefined {
    switch (trafficType) {
        case 'ON_DEMAND':
            return 'default';
        case 'ON_DEMAND_PRIORITY':
            return 'priority';
        case 'ON_DEMAND_FLEX':
            return 'flex';
        case 'PROVISIONED_THROUGHPUT':
            return 'provisioned';
        default:
            return undefined;
    }
}

const geminiSafetySettings: SafetySetting[] = [
    {
        category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold: HarmBlockThreshold.BLOCK_ONLY_HIGH,
    },
    {
        category: HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold: HarmBlockThreshold.BLOCK_ONLY_HIGH,
    },
    {
        category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold: HarmBlockThreshold.BLOCK_ONLY_HIGH,
    },
    {
        category: HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold: HarmBlockThreshold.BLOCK_ONLY_HIGH,
    },
    {
        category: HarmCategory.HARM_CATEGORY_UNSPECIFIED,
        threshold: HarmBlockThreshold.BLOCK_ONLY_HIGH,
    },
    {
        category: HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
        threshold: HarmBlockThreshold.BLOCK_ONLY_HIGH,
    },
];

function formatGeminiContentForDebug(content: Content): Content {
    return {
        ...content,
        parts: content.parts?.map((part) => {
            if (!part.inlineData?.data) {
                return part;
            }
            return {
                ...part,
                inlineData: {
                    ...part.inlineData,
                    data: truncateBinaryForDebug(part.inlineData.data),
                },
            } satisfies Part;
        }),
    };
}

export function formatGeminiDebugPrompt(prompt: GenerateContentPrompt): GenerateContentPrompt {
    return {
        ...prompt,
        contents: prompt.contents.map(formatGeminiContentForDebug),
        system: prompt.system ? formatGeminiContentForDebug(prompt.system) : undefined,
    };
}

// We do the mapping here rather than in common to avoid bringing the SDK into the common package.
function getProminentPeopleOption(
    prominentPeople?: 'PROMINENT_PEOPLE_UNSPECIFIED' | 'ALLOW_PROMINENT_PEOPLE' | 'BLOCK_PROMINENT_PEOPLE',
) {
    switch (prominentPeople) {
        case 'ALLOW_PROMINENT_PEOPLE':
            return ProminentPeople.ALLOW_PROMINENT_PEOPLE;
        case 'BLOCK_PROMINENT_PEOPLE':
            return ProminentPeople.BLOCK_PROMINENT_PEOPLE;
        case 'PROMINENT_PEOPLE_UNSPECIFIED':
            return ProminentPeople.PROMINENT_PEOPLE_UNSPECIFIED;
        default:
            return undefined;
    }
}

/** Vertex returns at most this many tokens per streamed request; a larger maxOutputTokens continues across requests. */
const GEMINI_STREAM_REQUEST_MAX_OUTPUT_TOKENS = 65_536;
/** Vertex bounds each streamed long-decode request at 20 minutes; leave a minute for transport overhead. */
const GEMINI_LONG_DECODE_STREAM_TIMEOUT_MS = 21 * 60_000;

function hasResponseTimeout(httpTimeout: HttpTimeoutOptions | undefined): boolean {
    return httpTimeout?.headersTimeout !== undefined || httpTimeout?.bodyTimeout !== undefined;
}

/**
 * Exception for streamed long decodes: the SDK applies its timeout to each continuation request, and Vertex allows a
 * streamed one up to 20 minutes, longer than the built-in driver deadline. Unary continuation requests are bounded at
 * 10 minutes and need no change. A response timeout supplied in the driver options or for this call is caller input
 * and stays as given.
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-4-argon
 */
export function applyGeminiLongDecodeStreamTimeout(
    driver: Pick<VertexAIDriver, 'options' | 'getRequestTimeoutMs'>,
    options: Pick<ExecutionOptions, 'httpTimeout'>,
    payload: GenerateContentParameters,
): void {
    const maxOutputTokens = payload.config?.maxOutputTokens;
    if (!maxOutputTokens || maxOutputTokens <= GEMINI_STREAM_REQUEST_MAX_OUTPUT_TOKENS) return;
    if (hasResponseTimeout(driver.options.httpTimeout) || hasResponseTimeout(options.httpTimeout)) return;
    // The built-in default is shorter today; never lower it if that changes.
    if (driver.getRequestTimeoutMs() >= GEMINI_LONG_DECODE_STREAM_TIMEOUT_MS) return;
    payload.config = {
        ...payload.config,
        httpOptions: { ...payload.config?.httpOptions, timeout: GEMINI_LONG_DECODE_STREAM_TIMEOUT_MS },
    };
}

export function getGeminiPayload(
    options: ExecutionOptions,
    prompt: GenerateContentPrompt,
    operation: LlumiverseErrorContext['operation'] = 'execute',
    logger?: Logger,
): GenerateContentParameters {
    const model_options = options.model_options as
        | (VertexAIGeminiOptions & {
              tool_choice?: 'auto' | 'none' | 'any' | 'required';
              required_tool_name?: string;
          })
        | undefined;
    const tools = getToolDefinitions(options.tools);
    const forcedToolRequested =
        model_options?.required_tool_name !== undefined ||
        model_options?.tool_choice === 'required' ||
        model_options?.tool_choice === 'any';
    if (forcedToolRequested && !tools) {
        throw createToolChoiceConfigurationError(
            '[Vertex AI Gemini] A required tool choice was requested, but no tools are available.',
            { provider: 'vertexai', model: options.model, operation },
        );
    }

    // When no tools are provided but conversation contains functionCall/functionResponse parts
    // (e.g. checkpoint summary calls), convert them to text to avoid API errors.
    // Use a local variable to avoid mutating the caller's conversation object.
    let payloadContents = mergeFunctionResponseContents(prompt.contents ?? []);
    if (!tools && payloadContents) {
        const hasToolParts = payloadContents.some((c) => c.parts?.some((p) => p.functionCall || p.functionResponse));
        if (hasToolParts) {
            payloadContents = convertGeminiFunctionPartsToText(payloadContents);
        }
    }
    // Drop functionResponse parts whose functionCall was lost (e.g. compaction),
    // which would otherwise trip Gemini's functionCall/functionResponse pairing.
    if (payloadContents) {
        // Compatibility exception: a replayed call to an undeclared tool whose name Gemini rejects (empty, or
        // with a character such as `/`) would fail every later turn, so the request carries a safe name. The stored conversation keeps
        // the emitted name.
        const replayedToolNames = new ReplayedToolNames(options.tools, GEMINI_TOOL_NAME_RULES);
        payloadContents = stripGeneratedFunctionCallIds(
            sanitizeGeminiFunctionNames(
                alignFunctionResponsesWithCalls(fixOrphanedToolResults(payloadContents), logger, options.model),
                replayedToolNames,
            ),
        );
        // A tool result stored by an earlier turn may hold an attachment this model cannot read (an older release, or
        // a switch to another model): it would fail or be misread on every turn, so it is replaced with a note.
        payloadContents = omitUnreadableFunctionResponseParts(payloadContents, options.model, logger);
        replayedToolNames.logRewrites(logger, { provider: 'vertexai', model: options.model });
    }

    const useStructuredOutput = supportsStructuredOutput(options) && !tools;

    const isNanoBanana = options.model.toLowerCase().includes('gemini-nano-banana');
    const isImageModel = options.model.toLowerCase().includes('image') || isNanoBanana;
    // Compatibility exception: existing image requests omit these generation controls.
    if (isImageModel) {
        logModelOptionException(
            logger,
            options.model,
            model_options,
            ['top_k', 'seed', 'presence_penalty', 'frequency_penalty'],
            'gemini_image_generation_options',
        );
    }
    // Compatibility exception: existing Nano Banana requests omit sampling controls.
    if (isNanoBanana) {
        logModelOptionException(logger, options.model, model_options, ['temperature', 'top_p'], 'nano_banana_sampling');
    }
    if (model_options?.image_task === 'UPSCALE') assertUpscaleInput(payloadContents);
    const thinkingConfig = geminiThinkingConfig(options, logger);
    const mediaResolution = geminiRequestMediaResolution(model_options?.media_resolution);
    if (model_options?.media_resolution === 'ultra_high') {
        payloadContents = withUltraHighImageResolution(payloadContents);
    }
    const configNanoBanana: GenerateContentConfig = {
        systemInstruction: prompt.system,
        safetySettings: geminiSafetySettings,
        responseModalities: [Modality.TEXT, Modality.IMAGE], // This is an error if only Text, and Only Image just gets blank responses.
        candidateCount: 1,
        //Model options
        // Nano Banana 2.1 does not accept sampling parameters.
        temperature: isNanoBanana ? undefined : model_options?.temperature,
        topP: isNanoBanana ? undefined : model_options?.top_p,
        maxOutputTokens: model_options?.max_tokens,
        stopSequences: model_options?.stop_sequence,
        thinkingConfig,
        mediaResolution,
        labels: options.labels,
        imageConfig: {
            imageSize: isImageModel ? geminiImageSize(model_options) : undefined,
            aspectRatio: model_options?.image_aspect_ratio,
            background: model_options?.image_background as Background | undefined,
            task: model_options?.image_task as ImageTask | undefined,
            personGeneration: model_options?.person_generation,
            prominentPeople: getProminentPeopleOption(model_options?.prominent_people),
            outputMimeType: model_options?.output_mime_type,
            outputCompressionQuality: model_options?.output_compression_quality,
        },
        // The host's storage prefix, never a caller option: the provider writes with the request's credentials.
        ...(options.output_storage_uri !== undefined && {
            generationOutputConfig: { outputUriPrefix: options.output_storage_uri },
        }),
    };

    // Restrict only our generated candidate count; explicit sampling options pass through for provider validation.
    const restrictSampling = hasGeminiSamplingRestriction(options.model);
    const config: GenerateContentConfig = {
        systemInstruction: prompt.system,
        safetySettings: geminiSafetySettings,
        tools: tools ? [tools] : undefined,
        toolConfig: tools
            ? {
                  functionCallingConfig: {
                      mode:
                          model_options?.tool_choice === 'none'
                              ? FunctionCallingConfigMode.NONE
                              : model_options?.tool_choice === 'required' || model_options?.tool_choice === 'any'
                                ? FunctionCallingConfigMode.ANY
                                : FunctionCallingConfigMode.AUTO,
                      ...(model_options?.required_tool_name
                          ? { allowedFunctionNames: [model_options.required_tool_name] }
                          : {}),
                  },
              }
            : undefined,
        // Compatibility exception: retain the single-candidate contract on models that accept it.
        candidateCount: restrictSampling ? undefined : 1,
        //JSON/Structured output
        responseMimeType: useStructuredOutput ? 'application/json' : undefined,
        responseJsonSchema: useStructuredOutput ? options.result_schema : undefined,
        //Model options
        temperature: model_options?.temperature,
        topP: model_options?.top_p,
        topK: model_options?.top_k,
        maxOutputTokens: model_options?.max_tokens,
        stopSequences: model_options?.stop_sequence,
        presencePenalty: model_options?.presence_penalty,
        frequencyPenalty: model_options?.frequency_penalty,
        seed: model_options?.seed,
        thinkingConfig,
        mediaResolution,
        labels: options.labels,
    };

    return {
        model: options.model,
        contents: payloadContents,
        config: isImageModel ? configNanoBanana : config,
    };
}

/**
 * Collect all parts (text and images) from content in order.
 * This preserves the original ordering of text and image parts.
 */
function extractCompletionResults(content: Content, includeThoughts = true): CompletionResult[] {
    const results: CompletionResult[] = [];
    const parts = content.parts;
    if (parts) {
        for (const part of parts) {
            if (part.text) {
                if (part.thought) {
                    if (includeThoughts) results.push({ type: 'thoughts', value: part.text });
                } else {
                    results.push({ type: 'text', value: part.text });
                }
            } else if (part.thought) {
                // Interim images a model draws while thinking (Gemini 3 Pro Image) are not part of the answer.
            } else if (part.inlineData) {
                if (part.inlineData.mimeType?.startsWith('audio/'))
                    throw new Error('Audio output requires a file speech model');
                const base64ImageBytes: string = part.inlineData.data ?? '';
                const mimeType = part.inlineData.mimeType ?? 'image/png';
                const imageUrl = `data:${mimeType};base64,${base64ImageBytes}`;
                results.push({
                    type: 'image',
                    value: imageUrl,
                });
            } else if (part.fileData?.fileUri && part.fileData.mimeType?.startsWith('image/')) {
                // Images written under `output_storage_uri` come back as an object URI.
                results.push({ type: 'image', value: part.fileData.fileUri });
            }
        }
    }
    return results;
}

/**
 * The contents of the request the model is still working on: from the last user turn that is not a tool result, when
 * the conversation ends in a function call. Empty once the model has answered. Images stay in these contents, as in
 * the Claude drivers, so a model in the middle of a tool loop keeps seeing what its tools returned.
 */
export function geminiActiveTurn(contents: Content[]): Set<unknown> {
    const last = contents.at(-1);
    if (last?.role !== 'model' || !last.parts?.some((part) => part.functionCall)) return new Set();
    const start = contents.findLastIndex(
        (content) => content.role === 'user' && !content.parts?.some((part) => part.functionResponse),
    );
    return new Set(start >= 0 ? contents.slice(start) : []);
}

function finalizeGeminiConversation(
    conversation: Content[],
    assistantContent: Content | undefined,
    system: Content | undefined,
    options: ExecutionOptions,
): GenerateContentPrompt['contents'] {
    let completed = assistantContent ? updateConversation(conversation, [assistantContent]) : conversation;
    // Count from the turn the stored conversation reached: the history is read as a plain array, without its metadata.
    completed = incrementConversationTurn(
        setConversationMeta(completed, getConversationMeta(options.conversation)),
    ) as Content[];
    const currentTurn = getConversationMeta(completed).turnNumber;
    const preserveSubtree = (value: unknown): boolean => {
        if (!value || typeof value !== 'object') return false;
        const thoughtSignature = (value as { thoughtSignature?: unknown }).thoughtSignature;
        return typeof thoughtSignature === 'string' && thoughtSignature.length > 0;
    };
    const stripOptions = {
        keepForTurns: options.stripImagesAfterTurns ?? Infinity,
        currentTurn,
        textMaxTokens: options.stripTextMaxTokens,
        preserveSubtree,
    };
    const items = unwrapConversationArray<Content>(completed) ?? completed;
    const activeTurn = geminiActiveTurn(items);
    let processed = stripBase64ImagesFromConversation(completed, {
        ...stripOptions,
        preserveSubtree: (value) => activeTurn.has(value) || preserveSubtree(value),
    });
    processed = truncateLargeTextInConversation(processed, stripOptions);
    processed = stripHeartbeatsFromConversation(processed, {
        keepForTurns: options.stripHeartbeatsAfterTurns ?? 1,
        currentTurn,
        preserveSubtree,
    });
    return storeSystemInConversation(processed, system) as Content[];
}

function appendGeminiStreamParts(target: Part[], incoming: Part[]): void {
    for (const part of incoming) {
        const previous = target.at(-1);
        const canMergeText =
            typeof part.text === 'string' &&
            part.text.length > 0 &&
            typeof previous?.text === 'string' &&
            !previous.thoughtSignature &&
            !part.thoughtSignature &&
            !!previous.thought === !!part.thought;
        if (canMergeText && previous) {
            previous.text = (previous.text ?? '') + part.text;
        } else {
            target.push(structuredClone(part));
        }
    }
}

/**
 * Prefix of the function-call ids llumiverse generates when Vertex returns a call without one.
 * Vertex never sees these: {@link stripGeneratedFunctionCallIds} removes them from each request.
 */
export const GEMINI_GENERATED_CALL_ID_PREFIX = 'llumiverse_call_';

/** Function-call ids already present in a Gemini conversation. */
function collectFunctionCallIds(contents: Content[]): Set<string> {
    const ids = new Set<string>();
    for (const content of contents) {
        for (const part of content.parts ?? []) {
            if (part.functionCall?.id) ids.add(part.functionCall.id);
        }
    }
    return ids;
}

/**
 * Give every functionCall part an id that is unique within the conversation, in place.
 *
 * The id is what the driver returns as `ToolUse.id`, and it stays on the stored functionCall part,
 * so a tool result can be paired with its call later (see {@link resolveFunctionResponseTarget}).
 * Vertex's own call id is kept when it has not been used before. A call without one, or with one
 * that repeats an earlier call's id, gets a generated id instead. Name-based ids would collide when
 * the model calls one tool more than once in a turn.
 */
function assignFunctionCallIds(parts: Part[] | undefined, usedIds: Set<string>): void {
    for (const part of parts ?? []) {
        const call = part.functionCall;
        if (!call) continue;
        if (!call.id || usedIds.has(call.id)) {
            call.id = `${GEMINI_GENERATED_CALL_ID_PREFIX}${randomUUID()}`;
        }
        usedIds.add(call.id);
    }
}

/** Build the ToolUse list for a model turn whose functionCall parts already carry their ids. */
function collectToolUseParts(content: Content): ToolUse[] | undefined {
    const out: ToolUse[] = [];
    const parts = content.parts ?? [];
    for (const part of parts) {
        if (part.functionCall) {
            const toolUse: ToolUse = {
                id: part.functionCall.id ?? part.functionCall.name ?? '',
                tool_name: part.functionCall.name ?? '',
                tool_input: part.functionCall.args as JSONObject,
            };
            // Capture thought_signature for Gemini thinking models (2.5+/3.0+)
            // This must be passed back with the function response
            if (part.thoughtSignature) {
                toolUse.thought_signature = part.thoughtSignature;
            }
            out.push(toolUse);
        }
    }
    return out.length > 0 ? out : undefined;
}

/**
 * Find the call a tool result answers: the function name it must be sent under, and the call id
 * to echo when the call has one.
 *
 * Conversations stored before tool-use ids were unique used the function name as the id and carry
 * no matching call id, so an unmatched `tool_use_id` is still sent as the name.
 */
function resolveFunctionResponseTarget(
    toolUseId: string,
    callsById: ReadonlyMap<string, string>,
): { id?: string; name: string } {
    const name = callsById.get(toolUseId);
    return name === undefined ? { name: toolUseId } : { id: toolUseId, name };
}

/** Map every functionCall id in the conversation to its function name. */
function functionCallNamesById(contents: Content[]): Map<string, string> {
    const names = new Map<string, string>();
    for (const content of contents) {
        for (const part of content.parts ?? []) {
            const call = part.functionCall;
            // `name` is optional on a Vertex FunctionCall. An empty or omitted name is still the call's name: its
            // result must pair with it, not fall back to the id.
            if (call?.id) names.set(call.id, call.name ?? '');
        }
    }
    return names;
}

function isGeneratedFunctionCallId(id: string | undefined): boolean {
    return !!id && id.startsWith(GEMINI_GENERATED_CALL_ID_PREFIX);
}

/**
 * Remove generated call ids from the contents sent to Vertex, without touching the stored ones.
 * Vertex only ever receives call ids it issued; parts that had none pair by name and position as
 * they always have.
 */
export function stripGeneratedFunctionCallIds(contents: Content[]): Content[] {
    return contents.map((content) => {
        const hasGeneratedId = content.parts?.some(
            (part) =>
                isGeneratedFunctionCallId(part.functionCall?.id) ||
                isGeneratedFunctionCallId(part.functionResponse?.id),
        );
        if (!hasGeneratedId) return content;
        return {
            ...content,
            parts: content.parts?.map((part) => {
                if (isGeneratedFunctionCallId(part.functionCall?.id)) {
                    const { id: _generated, ...functionCall } = part.functionCall ?? {};
                    return { ...part, functionCall };
                }
                if (isGeneratedFunctionCallId(part.functionResponse?.id)) {
                    const { id: _generated, ...functionResponse } = part.functionResponse ?? {};
                    return { ...part, functionResponse };
                }
                return part;
            }),
        };
    });
}

/**
 * Give every replayed functionCall and functionResponse part a name Gemini accepts, without touching the
 * caller's contents. Gemini pairs a response with its call by name, so both get the same rewrite; a response
 * without a name is given its call's name, which Vertex requires. Run it before
 * {@link stripGeneratedFunctionCallIds}, while every response still has the id it pairs by.
 */
export function sanitizeGeminiFunctionNames(contents: Content[], names: ReplayedToolNames): Content[] {
    const callNames = functionCallNamesById(contents);
    return contents.map((content) => {
        if (!content.parts?.some((part) => part.functionCall || part.functionResponse)) return content;
        return {
            ...content,
            parts: content.parts.map((part) => {
                if (part.functionCall) {
                    const name = names.safe(part.functionCall.name);
                    return name === part.functionCall.name
                        ? part
                        : { ...part, functionCall: { ...part.functionCall, name } };
                }
                const response = part.functionResponse;
                if (response) {
                    // A response without a name answers a call without one: by id, or (with no id) because
                    // fixOrphanedToolResults kept it as a match for an empty name. Either way it goes out as the
                    // call does.
                    const emitted = response.name ?? (response.id ? callNames.get(response.id) : undefined) ?? '';
                    const name = names.safe(emitted);
                    return name === response.name ? part : { ...part, functionResponse: { ...response, name } };
                }
                return part;
            }),
        };
    });
}

/** True when `content` is a user turn holding nothing but functionResponse parts. */
function isFunctionResponseOnlyContent(content: Content): boolean {
    return content.role === 'user' && !!content.parts?.length && content.parts.every((part) => part.functionResponse);
}

/**
 * Recombine runs of consecutive user contents that hold nothing but functionResponse parts into a
 * single user turn. The prompt builder emits one content per tool-result segment, but Gemini
 * requires every response to a model function-call turn to arrive in ONE user turn whose
 * functionResponse count equals the call count — split parallel results are rejected with 400
 * INVALID_ARGUMENT ("Please ensure that the number of function response parts is equal to the
 * number of function call parts of the function call turn"). Only function-response contents are
 * merged: text segments keep their boundaries, which are explicit-cache breakpoints
 * (see gemini-context-cache.ts) — and a cached prefix only ever holds static text parts, so this
 * merge can never move the prefix boundary.
 */
export function mergeFunctionResponseContents(contents: Content[]): Content[] {
    const result: Content[] = [];
    for (const content of contents) {
        const previous = result.at(-1);
        if (previous && isFunctionResponseOnlyContent(previous) && isFunctionResponseOnlyContent(content)) {
            result[result.length - 1] = {
                ...previous,
                parts: [...(previous.parts ?? []), ...(content.parts ?? [])],
            };
        } else {
            result.push(content);
        }
    }
    return result;
}

/**
 * Drop functionResponse parts that have no matching functionCall in the immediately-preceding
 * `model` content. A response that carries a call id must match a call with that id; one without
 * an id (conversations stored before tool-use ids were unique) matches by function name. A response
 * left dangling after its call was dropped (e.g. by conversation compaction/trimming, or an
 * unmergeable parallel batch) causes the API to reject the request. Mirrors the same guard added to
 * the Claude, Bedrock, and OpenAI drivers.
 *
 * The matching model call set remains active across a run of user function-response contents, so
 * split parallel tool results are not mistaken for orphans even when this runs on contents that
 * have not been through mergeFunctionResponseContents.
 */
export function fixOrphanedToolResults(contents: Content[]): Content[] {
    if (contents.length === 0) return contents;
    const result: Content[] = [];
    let allowedNames = new Set<string>();
    let allowedIds = new Set<string>();
    const isAnswerToPrecedingCall = (part: Part): boolean => {
        const response = part.functionResponse;
        if (!response) return true;
        return response.id ? allowedIds.has(response.id) : allowedNames.has(response.name ?? '');
    };
    for (const content of contents) {
        if (content.role === 'model') {
            const calls = (content.parts ?? []).flatMap((part) => (part.functionCall ? [part.functionCall] : []));
            allowedNames = new Set(calls.map((call) => call.name ?? ''));
            allowedIds = new Set(calls.flatMap((call) => (call.id ? [call.id] : [])));
            result.push(content);
            continue;
        }
        if (content.role !== 'user' || !content.parts) {
            allowedNames = new Set();
            allowedIds = new Set();
            result.push(content);
            continue;
        }
        const hasFunctionResponse = content.parts.some((part) => part.functionResponse);
        if (!hasFunctionResponse) {
            allowedNames = new Set();
            allowedIds = new Set();
            result.push(content);
            continue;
        }
        const filtered = content.parts.filter(isAnswerToPrecedingCall);
        // Drop the content if every part was an orphaned functionResponse.
        if (filtered.length === 0) continue;
        result.push(filtered.length === content.parts.length ? content : { ...content, parts: filtered });
    }
    return result;
}

/**
 * Put the function responses that answer a model function-call turn in the order of its calls, and keep thought
 * signatures on the functionCall parts, without touching the caller's contents.
 *
 * Vertex documents that parallel responses go back in one user content, "in the exact same order as the
 * functionCall parts", and that a thought signature is returned "inside its original Part" — the first functionCall
 * part of the turn. A response is matched to its call by id, then by name in sequence (how Vertex pairs responses
 * without ids). Unmatched responses keep their place after the matched ones.
 *
 * Compatibility exception: conversations stored by earlier releases copy the signature onto a functionResponse
 * part. It is removed from that part; when no call of the turn carries a signature, it is put back on the call the
 * response answers, where Gemini emitted it. Run it after {@link mergeFunctionResponseContents} and
 * {@link fixOrphanedToolResults}, and before {@link stripGeneratedFunctionCallIds}, while responses still carry the
 * ids they pair by.
 */
export function alignFunctionResponsesWithCalls(contents: Content[], logger?: Logger, model?: string): Content[] {
    let reordered = 0;
    let movedSignatures = 0;
    let droppedSignatures = 0;
    const result = [...contents];
    for (let index = 1; index < result.length; index++) {
        const responseContent = result[index];
        const callContent = result[index - 1];
        if (callContent.role !== 'model' || !isFunctionResponseOnlyContent(responseContent)) continue;
        const callParts = callContent.parts ?? [];
        const callIndexes = callParts.flatMap((part, partIndex) => (part.functionCall ? [partIndex] : []));
        if (callIndexes.length === 0) continue;

        // Pair each response with a call: by id first, then by name among the calls still unanswered.
        const responses = responseContent.parts ?? [];
        const answered = new Map<number, number>(); // call part index -> response index
        const callOfResponse = new Map<number, number>(); // response index -> call part index
        responses.forEach((part, responseIndex) => {
            const id = part.functionResponse?.id;
            if (!id) return;
            const callIndex = callIndexes.find((i) => callParts[i].functionCall?.id === id && !answered.has(i));
            if (callIndex === undefined) return;
            answered.set(callIndex, responseIndex);
            callOfResponse.set(responseIndex, callIndex);
        });
        responses.forEach((part, responseIndex) => {
            if (callOfResponse.has(responseIndex) || part.functionResponse?.id) return;
            const name = part.functionResponse?.name ?? '';
            const callIndex = callIndexes.find(
                (i) => (callParts[i].functionCall?.name ?? '') === name && !answered.has(i),
            );
            if (callIndex === undefined) return;
            answered.set(callIndex, responseIndex);
            callOfResponse.set(responseIndex, callIndex);
        });

        const ordered = [
            ...callIndexes.flatMap((callIndex) => {
                const responseIndex = answered.get(callIndex);
                return responseIndex === undefined ? [] : [responseIndex];
            }),
            ...responses.flatMap((_part, responseIndex) => (callOfResponse.has(responseIndex) ? [] : [responseIndex])),
        ];
        if (ordered.some((responseIndex, position) => responseIndex !== position)) reordered++;

        let newCallParts: Part[] | undefined;
        const turnHasSignature = callIndexes.some((i) => !!callParts[i].thoughtSignature);
        const newResponses = ordered.map((responseIndex) => {
            const part = responses[responseIndex];
            if (!part.thoughtSignature) return part;
            const { thoughtSignature, ...withoutSignature } = part;
            const callIndex = callOfResponse.get(responseIndex);
            if (!turnHasSignature && callIndex !== undefined && !newCallParts?.some((p) => p.thoughtSignature)) {
                newCallParts ??= [...callParts];
                newCallParts[callIndex] = { ...callParts[callIndex], thoughtSignature };
                movedSignatures++;
            } else {
                droppedSignatures++;
            }
            return withoutSignature;
        });
        const changed = newResponses.some((part, position) => part !== responses[position]);
        if (changed) result[index] = { ...responseContent, parts: newResponses };
        if (newCallParts) result[index - 1] = { ...callContent, parts: newCallParts };
    }
    if (reordered + movedSignatures + droppedSignatures > 0) {
        logger?.info(
            {
                model,
                reordered_response_turns: reordered,
                signatures_moved_to_calls: movedSignatures,
                signatures_dropped_from_responses: droppedSignatures,
            },
            '[VertexAI] Gemini function responses were aligned with their calls',
        );
    }
    return result;
}

const supportedFinishReasons: FinishReason[] = [
    FinishReason.MAX_TOKENS,
    // The SDK continues long decodes itself; a CONTINUATION left on the final response means it could not resume.
    FinishReason.CONTINUATION,
    FinishReason.STOP,
    FinishReason.FINISH_REASON_UNSPECIFIED,
];

// Finish reasons that indicate tool call issues but should be recovered gracefully
// instead of throwing an error. The tool_use is still extracted and returned
// so the workflow can generate a proper toolError response.
const recoverableToolCallReasons = [FinishReason.UNEXPECTED_TOOL_CALL];

function isRecoverableGeminiFinishReason(finishReason: FinishReason | undefined): boolean {
    return finishReason !== undefined && recoverableToolCallReasons.includes(finishReason);
}

function assertSupportedGeminiFinishReason(candidate: {
    finishReason?: FinishReason;
    finishMessage?: string;
    safetyRatings?: SafetyRating[];
}): boolean {
    const isRecoverableToolCall = isRecoverableGeminiFinishReason(candidate.finishReason);
    if (candidate.finishReason && !supportedFinishReasons.includes(candidate.finishReason) && !isRecoverableToolCall) {
        throw new GeminiFinishReasonError(candidate.finishReason, candidate.finishMessage, candidate.safetyRatings);
    }
    return isRecoverableToolCall;
}

/**
 * The request-wide input resolution. The provider has no request-wide ultra high level: it exists on image parts
 * only, and a video or a PDF marked with it fails the request. So `ultra_high` reads everything at high here, and
 * `withUltraHighImageResolution` raises the images.
 */
function geminiRequestMediaResolution(level: VertexAIGeminiOptions['media_resolution']): MediaResolution | undefined {
    switch (level) {
        case 'low':
            return MediaResolution.MEDIA_RESOLUTION_LOW;
        case 'medium':
            return MediaResolution.MEDIA_RESOLUTION_MEDIUM;
        case 'high':
        case 'ultra_high':
            return MediaResolution.MEDIA_RESOLUTION_HIGH;
        default:
            return undefined;
    }
}

/** Ask for the highest input resolution on every image part, without changing the caller's conversation. */
function withUltraHighImageResolution(contents: Content[]): Content[] {
    const mediaResolution = { level: PartMediaResolutionLevel.MEDIA_RESOLUTION_ULTRA_HIGH };
    const isImage = (part: Part) => (part.inlineData ?? part.fileData)?.mimeType?.startsWith('image/');
    return contents.map((content) => ({
        ...content,
        parts: content.parts?.map((part) => (isImage(part) ? { ...part, mediaResolution } : part)),
    }));
}

/**
 * Exception to letting the provider validate: an upscale takes the images of the last message and nothing
 * else, and the provider answers a message that also holds wording, or holds no image, with "Request contains
 * an invalid argument", which does not say what to change. Nothing is dropped or rewritten; the request fails
 * here with the reason instead. Wording in earlier messages is history the upscale does not use, and the provider
 * accepts it, so only the last message is checked.
 * https://docs.cloud.google.com/gemini/platform/models/capabilities/upscale-images
 */
function assertUpscaleInput(contents: Content[] | undefined): void {
    const parts = contents?.at(-1)?.parts ?? [];
    if (parts.some((part) => part.text?.trim())) {
        throw new Error('The UPSCALE image task takes images only: remove the text from the message to upscale');
    }
    if (!parts.some((part) => (part.inlineData ?? part.fileData)?.mimeType?.startsWith('image/'))) {
        throw new Error('The UPSCALE image task needs at least one image to upscale');
    }
}

/** Custom dimensions travel as `<width>x<height>` in `imageConfig.imageSize`, the field that also takes a size tier. */
function geminiImageSize(model_options: VertexAIGeminiOptions | undefined): string | undefined {
    const { image_size, image_width, image_height } = model_options ?? {};
    if (image_width === undefined && image_height === undefined) return image_size;
    if (image_width === undefined || image_height === undefined) {
        throw new Error('image_width and image_height must be set together');
    }
    if (image_size !== undefined) {
        throw new Error('image_size cannot be combined with image_width and image_height');
    }
    return `${image_width}x${image_height}`;
}

function geminiThinkingLevelForEffort(effort: VertexAIGeminiOptions['effort']): ThinkingLevel | undefined {
    switch (effort) {
        case 'minimal':
            return ThinkingLevel.MINIMAL;
        case 'low':
            return ThinkingLevel.LOW;
        case 'medium':
            return ThinkingLevel.MEDIUM;
        case 'high':
            return ThinkingLevel.HIGH;
        case 'xhigh':
            return ThinkingLevel.XHIGH;
        default:
            return undefined;
    }
}

function geminiBudgetForEffort(model: string, effort: NonNullable<VertexAIGeminiOptions['effort']>): number {
    const isFlashLite = model.includes('flash-lite');
    const isFlash = model.includes('flash') && !isFlashLite;
    const isPro = model.includes('pro');

    if (effort === 'minimal') {
        if (isPro) return 128;
        if (isFlashLite) return 512;
        if (isFlash) return 1;
        return 1024;
    }
    if (effort === 'low') {
        if (isPro) return 128;
        if (isFlashLite) return 512;
        if (isFlash) return 1;
        return 1024;
    }
    if (effort === 'medium') {
        return 8192;
    }
    if (isPro) return 32768;
    if (isFlash || isFlashLite) return 24576;
    return 8192;
}

export function geminiThinkingConfig(option: StatelessExecutionOptions, logger?: Logger): ThinkingConfig | undefined {
    const model_options = option.model_options as VertexAIGeminiOptions | undefined;

    // Compatibility exception: preserve summary output by default when thinking is explicitly configured.
    const include_thoughts = model_options?.include_thoughts !== false;
    // Compatibility exception: native thinking controls take precedence over generic effort.
    if (model_options?.thinking_budget_tokens !== undefined || model_options?.thinking_level) {
        logModelOptionException(logger, option.model, model_options, ['effort'], 'gemini_native_thinking_precedence');
        return {
            // Default summaries off for a zero budget; preserve explicit caller choices for provider validation.
            includeThoughts: model_options.include_thoughts ?? model_options.thinking_budget_tokens !== 0,
            ...(model_options.thinking_budget_tokens !== undefined && {
                thinkingBudget: model_options.thinking_budget_tokens,
            }),
            ...(model_options.thinking_level && { thinkingLevel: model_options.thinking_level }),
        };
    }
    if (model_options?.effort) {
        if (option.model.includes('gemini-nano-banana') || isGeminiModelVersionGte(option.model, '3.0')) {
            return {
                includeThoughts: include_thoughts,
                thinkingLevel: geminiThinkingLevelForEffort(model_options.effort),
            };
        }
        return {
            includeThoughts: include_thoughts,
            thinkingBudget: geminiBudgetForEffort(option.model, model_options.effort),
        };
    }

    // When no thinking control is supplied, preserve the provider's model-specific default.
    if (model_options?.include_thoughts !== undefined) {
        return { includeThoughts: include_thoughts };
    }
}

function isFileAudioModel(model: string): boolean {
    return /(?:tts|transcribe)/.test(model) && !/(?:live|native-audio)/.test(model);
}

/** Finish reasons where Gemini refused or filtered the response on policy grounds. */
const geminiRefusalFinishReasons = new Set<FinishReason>([
    FinishReason.SAFETY,
    FinishReason.RECITATION,
    FinishReason.BLOCKLIST,
    FinishReason.PROHIBITED_CONTENT,
    FinishReason.SPII,
    FinishReason.IMAGE_SAFETY,
    FinishReason.IMAGE_PROHIBITED_CONTENT,
    FinishReason.IMAGE_RECITATION,
]);

type GeminiRefusalLogContext = { logger: Logger; provider: string; model: string; streaming: boolean };

function logGeminiCandidateRefusal(
    context: GeminiRefusalLogContext,
    candidate: Candidate,
    responseId: string | undefined,
): void {
    if (!candidate.finishReason || !geminiRefusalFinishReasons.has(candidate.finishReason)) return;
    // Keep the provider's safety metadata, but not generated output or request-derived grounding data.
    const {
        content: _content,
        groundingMetadata: _grounding,
        logprobsResult: _logprobs,
        urlContextMetadata: _urlContext,
        ...details
    } = candidate;
    const { logger, ...logContext } = context;
    logModelRefusal(logger, {
        ...logContext,
        finish_reason: normalizeGeminiFinishReason(candidate.finishReason),
        provider_finish_reason: candidate.finishReason,
        response_id: responseId,
        details,
    });
}

function logGeminiPromptBlocked(
    context: GeminiRefusalLogContext,
    promptFeedback: GenerateContentResponsePromptFeedback | undefined,
    responseId: string | undefined,
): void {
    if (!promptFeedback?.blockReason) return;
    const { logger, ...logContext } = context;
    logModelRefusal(logger, {
        ...logContext,
        // The stream returns blockReason as its finish reason; execute returns none.
        finish_reason: logContext.streaming ? promptFeedback.blockReason : undefined,
        provider_finish_reason: promptFeedback.blockReason,
        response_id: responseId,
        details: promptFeedback,
    });
}

/** Log refusals for every candidate, or the prompt block when the response has no candidates. */
function logGeminiResponseRefusals(
    context: GeminiRefusalLogContext,
    response: Pick<GenerateContentResponse, 'candidates' | 'promptFeedback' | 'responseId'>,
): void {
    if (!response.candidates?.length) {
        logGeminiPromptBlocked(context, response.promptFeedback, response.responseId);
        return;
    }
    for (const candidate of response.candidates) {
        logGeminiCandidateRefusal(context, candidate, response.responseId);
    }
}

function normalizeGeminiFinishReason(finishReason: FinishReason | undefined): string | undefined {
    switch (finishReason) {
        case FinishReason.MAX_TOKENS:
        case FinishReason.CONTINUATION:
            return 'length';
        case FinishReason.STOP:
            return 'stop';
        default:
            return finishReason;
    }
}

// Gemini 2.5 Flash Image left this rule when it moved from preview to GA with regional endpoints.
function isGlobalOnlyGeminiImageModel(model: string): boolean {
    return model.includes('gemini-nano-banana');
}

/**
 * Gemini models without single-region endpoints: Nano Banana is served only from `global`, and Gemini 4+
 * chat models from `global` and the `us`/`eu` multi-regions. Dedicated speech, transcription, live and image variants
 * keep their own endpoints. Listing and request routing both use this rule.
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-argon
 */
export function isGeminiWithoutRegionalEndpoints(model: string): boolean {
    return (
        isGlobalOnlyGeminiImageModel(model) ||
        (isGeminiModelVersionGte(model, '4.0') && !/(?:tts|transcribe|live|native-audio|image)/.test(model))
    );
}

/** A request without a location goes to `global`; a caller-named Gemini 4 multi-region location is kept. */
export function resolveGeminiRegion(model: string, explicitRegion: string | undefined): string | undefined {
    if (isGlobalOnlyGeminiImageModel(model)) return 'global';
    if (explicitRegion === undefined && isGeminiWithoutRegionalEndpoints(model)) return 'global';
    return explicitRegion;
}

export class GeminiModelDefinition implements ModelDefinition<GenerateContentPrompt> {
    model: AIModel;

    constructor(modelId: string) {
        this.model = {
            id: modelId,
            name: modelId,
            provider: 'vertexai',
            type: isFileAudioModel(modelId) ? ModelType.Audio : ModelType.Text,
            can_stream: !isFileAudioModel(modelId),
        } satisfies AIModel;
    }

    async createPrompt(
        driver: VertexAIDriver,
        segments: PromptSegment[],
        options: ExecutionOptions,
    ): Promise<GenerateContentPrompt> {
        const splits = options.model.split('/');
        const modelName = splits[splits.length - 1];
        options = { ...options, model: modelName };

        if (isFileAudioModel(modelName)) {
            if (options.conversation || options.tools?.length || options.result_schema || options.format) {
                throw new Error(
                    'File audio operations do not accept conversation, tools, result schemas, or custom formatting',
                );
            }
            if (segments.some((segment) => segment.role === PromptRole.tool || segment.role === PromptRole.assistant)) {
                throw new Error('File audio operations accept only user and system input');
            }
            const files = segments.flatMap((segment) => segment.files ?? []);
            if (modelName.includes('tts')) {
                const text = segments
                    .map((segment) => segment.content ?? '')
                    .join('\n')
                    .trim();
                if (files.length || !text || text.length > 4096) {
                    throw new Error('Speech synthesis requires 1–4096 characters and no files');
                }
                if (!options.store_audio) throw new Error('Speech synthesis requires a durable audio storage sink');
            } else if (files.length !== 1 || !files[0].mime_type.startsWith('audio/')) {
                throw new Error('Transcription requires exactly one audio file');
            }
        }

        const schema = options.result_schema;
        let contents: Content[] = [];
        let system: Content | undefined = { role: 'user', parts: [] }; // Single content block for system messages

        const safety: Content[] = [];
        // Media an earlier turn inlined is still in the history sent with this request.
        const inlineBudget: InlineMediaBudget = { bytes: conversationInlineBytes(options.conversation) };
        // Read the history the same way updateConversation does: wrapped, or a plain array.
        const history =
            unwrapConversationArray<Content>(options.conversation) ??
            (Array.isArray(options.conversation) ? (options.conversation as Content[]) : []);
        const callNamesById = functionCallNamesById(history);
        // Binary mask editing: the mask and the image it applies to are tagged parts of one user turn.
        // https://docs.cloud.google.com/gemini/platform/models/capabilities/mask-edit-images
        const supportsBinaryMasks = isNanoBananaVersionGte(modelName, 3, 0);
        const maskParts: Part[] = [];

        for (const msg of segments) {
            // Role specific handling
            if (msg.role === PromptRole.system) {
                // Text only for system messages
                if (msg.files && msg.files.length > 0) {
                    throw new Error(
                        'Gemini does not support files/images etc. in system messages. Only text content is allowed.',
                    );
                }

                if (msg.content) {
                    system.parts?.push({
                        text: msg.content,
                    });
                }
            } else if (msg.role === PromptRole.tool) {
                if (!msg.tool_use_id) {
                    throw new Error('Tool response missing tool_use_id');
                }
                // A tool result can carry attachments - typically an image the tool rendered or
                // promoted into the conversation. Gemini takes those as `FunctionResponse.parts`;
                // sending the JSON response alone drops them and leaves the model unable to see
                // what it just asked for.
                // `parts` takes only inlineData/fileData, and a type the model cannot read fails or is misread on
                // every later turn: such an attachment becomes a note in `response.output` instead.
                const { files, notes } = splitToolResultFiles(msg.files, 'gemini', modelName, {
                    logger: driver?.logger,
                });
                const responseParts: FunctionResponsePart[] = [];
                for (const f of files) {
                    responseParts.push(await fileToMediaPart(f, inlineBudget));
                }
                // Exception to preserving supplied values: `msg.thought_signature` is not sent. Gemini's signature
                // belongs on the functionCall part it was emitted on, which the stored model turn replays as is;
                // a copy on the functionResponse part is not part of the documented request shape.
                const functionResponsePart: Part = {
                    functionResponse: {
                        ...resolveFunctionResponseTarget(msg.tool_use_id, callNamesById),
                        response: withResponseAttachmentNotes(formatFunctionResponse(msg.content || ''), notes),
                        ...(responseParts.length > 0 && { parts: responseParts }),
                    },
                };
                contents.push({
                    role: 'user',
                    parts: [functionResponsePart],
                });
            } else if (msg.role === PromptRole.mask && supportsBinaryMasks) {
                if (msg.content) maskParts.push({ text: msg.content });
                for (const f of msg.files ?? []) {
                    maskParts.push({
                        ...(await fileToMediaPart(f, inlineBudget)),
                        imageMetadata: { referenceType: ImageReferenceType.MASK },
                    });
                }
            } else {
                // PromptRole.user, PromptRole.assistant, PromptRole.safety, and PromptRole.mask without mask editing
                const parts: Part[] = [];
                // Text content handling
                if (msg.content) {
                    parts.push({
                        text: msg.content,
                    });
                }

                // File content handling
                if (msg.files) {
                    for (const f of msg.files) {
                        parts.push(await fileToMediaPart(f, inlineBudget));
                    }
                }

                if (msg.role === PromptRole.assistant && msg.tool_use && msg.tool_use.length > 0) {
                    for (const [idx, tu] of msg.tool_use.entries()) {
                        let args: Record<string, unknown> = {};
                        if (typeof tu.tool_input === 'string') {
                            try {
                                const parsed = JSON.parse(tu.tool_input);
                                if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
                                    args = parsed as Record<string, unknown>;
                                }
                            } catch {
                                args = {};
                            }
                        } else if (
                            tu.tool_input &&
                            typeof tu.tool_input === 'object' &&
                            !Array.isArray(tu.tool_input)
                        ) {
                            args = tu.tool_input as Record<string, unknown>;
                        }
                        const callId = tu.id || `call_${idx}`;
                        callNamesById.set(callId, tu.tool_name);
                        parts.push({
                            functionCall: {
                                id: callId,
                                name: tu.tool_name,
                                args,
                            },
                        });
                    }
                }

                if (parts.length > 0) {
                    if (msg.role === PromptRole.safety) {
                        safety.push({
                            role: 'user',
                            parts,
                        });
                    } else {
                        contents.push({
                            role: msg.role === PromptRole.assistant ? 'model' : 'user',
                            parts,
                        });
                    }
                }
            }
        }

        if (maskParts.length > 0) {
            const isImage = (part: Part) => (part.inlineData ?? part.fileData)?.mimeType?.startsWith('image/');
            // Only the user turns after the last model turn: earlier ones are history carried in the prompt.
            const userTurns = contents
                .slice(contents.findLastIndex((content) => content.role === 'model') + 1)
                .filter((content) => !content.parts?.[0]?.functionResponse);
            // The mask joins the turn that holds the image; without one, the image to edit is in the conversation.
            const turn = userTurns.findLast((content) => content.parts?.some(isImage)) ?? userTurns.at(-1);
            if (turn?.parts) {
                // The first image of the turn is the one to edit; any others stay untagged references.
                const base = maskParts.some((part) => part.imageMetadata) ? turn.parts.find(isImage) : undefined;
                if (base) base.imageMetadata = { referenceType: ImageReferenceType.BASE_IMAGE };
                turn.parts.push(...maskParts);
            } else {
                contents.push({ role: 'user', parts: maskParts });
            }
        }

        // Adding JSON Schema to system message
        if (schema) {
            if (supportsStructuredOutput(options) && !options.tools) {
                // Gemini structured output is unnecessarily sparse. Adding encouragement to fill the fields.
                // Putting JSON in prompt is not recommended by Google, when using structured output.
                system.parts?.push({ text: 'Fill all appropriate fields in the JSON output.' });
            } else {
                // Fallback to putting the schema in the system instructions, if not using structured output.
                if (options.tools) {
                    system.parts?.push({
                        text: `When not calling tools, the output must be a JSON object using the following JSON Schema:\n${JSON.stringify(schema)}`,
                    });
                } else {
                    system.parts?.push({
                        text: `The output must be a JSON object using the following JSON Schema:\n${JSON.stringify(schema)}`,
                    });
                }
            }
        }

        // If no system messages, set system to undefined.
        if (!system.parts || system.parts.length === 0) {
            system = undefined;
        }

        // Add safety messages to the end of contents. They are in effect user messages that come at the end.
        if (safety.length > 0) {
            contents = contents.concat(safety);
        }

        // Preserve PromptSegment boundaries through the provider request. Besides retaining the
        // explicit-cache breakpoint, this avoids changing the caller's conversation turn shape.
        return { contents, system };
    }

    usageMetadataToTokenUsage(
        driver: VertexAIDriver,
        usageMetadata: GenerateContentResponseUsageMetadata | undefined,
    ): ExecutionTokenUsage {
        if (!usageMetadata?.totalTokenCount) {
            return {};
        }
        const tokenUsage: ExecutionTokenUsage = {
            total: usageMetadata.totalTokenCount,
            prompt: usageMetadata.promptTokenCount,
            prompt_cached: usageMetadata.cachedContentTokenCount ?? undefined,
            prompt_new: (usageMetadata.promptTokenCount ?? 0) - (usageMetadata.cachedContentTokenCount ?? 0),
        };

        //Output/Response side
        tokenUsage.result =
            (usageMetadata.candidatesTokenCount ?? 0) +
            (usageMetadata.thoughtsTokenCount ?? 0) +
            (usageMetadata.toolUsePromptTokenCount ?? 0);

        if ((tokenUsage.total ?? 0) !== (tokenUsage.prompt ?? 0) + tokenUsage.result) {
            // Token-accounting mismatch: warn-level diagnostic (the call still
            // returns the best-effort tokenUsage). Use the driver's structured
            // logger so we don't promote stderr writes to ERROR in serverless
            // log aggregators — see the recoverable-tool-call sites below.
            driver.logger.warn(
                { total: tokenUsage.total, prompt: tokenUsage.prompt, result: tokenUsage.result },
                '[VertexAI] Gemini token usage mismatch: total does not equal prompt + result',
            );
        }

        if (!tokenUsage.result) {
            tokenUsage.result = undefined; // If no result, mark as undefined
        }

        // Generated images are part of the candidate tokens, priced at their own rate.
        const imageTokens = usageMetadata.candidatesTokensDetails?.find(
            (detail) => detail.modality === MediaModality.IMAGE,
        )?.tokenCount;
        if (imageTokens) {
            tokenUsage.result_image = imageTokens;
        }

        return tokenUsage;
    }

    async requestTextCompletion(
        driver: VertexAIDriver,
        prompt: GenerateContentPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        assertConversationArray(options.conversation, {
            provider: driver.provider,
            model: options.model,
            operation: 'execute',
        });
        const splits = options.model.split('/');
        let region: string | undefined;
        if (splits[0] === 'locations' && splits.length >= 2) {
            region = splits[1];
        }
        const modelName = splits[splits.length - 1];
        options = { ...options, model: modelName };

        if (isFileAudioModel(modelName)) {
            const modelOptions = options.model_options as VertexAIGeminiOptions | undefined;
            const client = driver.getGoogleGenAIClient(
                region,
                resolveVertexAIServiceTier(modelOptions),
                options.httpTimeout,
            );
            const speech = modelName.includes('tts');
            const config: GenerateContentConfig = speech
                ? {
                      responseModalities: [Modality.AUDIO],
                      speechConfig: {
                          languageCode: modelOptions?.speech_language,
                          voiceConfig: { prebuiltVoiceConfig: { voiceName: modelOptions?.speech_voice ?? 'Kore' } },
                      },
                  }
                : {
                      systemInstruction: prompt.system,
                      audioTranscriptionConfig: {
                          languageCodes: modelOptions?.transcription_language_codes,
                          diarization: modelOptions?.transcription_diarization,
                          wordTimestamp: modelOptions?.transcription_word_timestamps,
                          customVocabulary: modelOptions?.transcription_vocabulary,
                      },
                  };
            config.abortSignal = signal;
            const response = await client.models.generateContent({
                model: modelName,
                contents: speech
                    ? [
                          {
                              role: 'user',
                              parts: [
                                  ...(prompt.system?.parts ?? []),
                                  ...prompt.contents.flatMap((content) => content.parts ?? []),
                              ],
                          },
                      ]
                    : prompt.contents,
                config,
            });
            logGeminiResponseRefusals(
                { logger: driver.logger, provider: driver.provider, model: options.model, streaming: false },
                response,
            );
            const parts = response.candidates?.[0]?.content?.parts ?? [];
            const hasText = parts.some((part) => part.text);
            const results: CompletionResult[] = [];
            for (const part of parts) {
                if (part.text) results.push({ type: 'text', value: part.text });
                if (part.audioTranscription) {
                    if (part.audioTranscription.text && !hasText)
                        results.push({ type: 'text', value: part.audioTranscription.text });
                    const transcription = part.audioTranscription;
                    results.push({
                        type: 'json',
                        value: {
                            text: transcription.text ?? '',
                            language_code: transcription.languageCode ?? null,
                            speaker_label: transcription.speakerLabel ?? null,
                            words:
                                transcription.words?.map((word) => ({
                                    word: word.word ?? '',
                                    start_offset: word.startOffset ?? null,
                                    end_offset: word.endOffset ?? null,
                                })) ?? [],
                        },
                    });
                }
                if (part.inlineData?.mimeType?.startsWith('audio/')) {
                    if (!speech) throw new Error('Unexpected audio output from transcription model');
                    const data = part.inlineData.data ?? '';
                    if (data.length > Math.ceil(50_000_000 / 3) * 4)
                        throw new Error('Audio exceeds the 50000000 byte limit');
                    const bytes = Buffer.from(data, 'base64');
                    results.push(
                        await storeAudioResult(
                            new Blob([bytes]).stream(),
                            {
                                mime_type: part.inlineData.mimeType,
                                container: 'raw',
                                codec: 'pcm',
                                sample_rate: 24000,
                                channels: 1,
                                sample_encoding: 'int16',
                                byte_order: 'little',
                            },
                            options,
                            signal,
                        ),
                    );
                }
            }
            if (!results.length || (speech && !results.some((result) => result.type === 'audio'))) {
                throw new Error('Audio model returned no usable result');
            }
            return {
                result: results,
                finish_reason: normalizeGeminiFinishReason(response.candidates?.[0]?.finishReason),
                token_usage: this.usageMetadataToTokenUsage(driver, response.usageMetadata),
                original_response: options.include_original_response ? response : undefined,
            };
        }

        // Restore system instruction from stored conversation on resume.
        // The stored _llumiverse_system contains the complete system (interaction prompt + schema)
        // from the initial call. Always prefer it over the prompt's system, which on resume only
        // contains the schema instruction (no interaction system segments are present on resume).
        const existingSystem = extractSystemFromConversation(options.conversation);
        if (existingSystem) {
            prompt.system = existingSystem;
        }

        const conversation = updateConversation(options.conversation, prompt.contents);
        prompt.contents = conversation;

        region = resolveGeminiRegion(options.model, region);

        const model_options = options.model_options as VertexAIGeminiOptions | undefined;
        const includeThoughts = model_options?.include_thoughts !== false;
        const client = driver.getGoogleGenAIClient(
            region,
            resolveVertexAIServiceTier(model_options),
            options.httpTimeout,
        );

        const payload = getGeminiPayload(options, prompt, 'execute', driver.logger);
        if (signal) payload.config = { ...payload.config, abortSignal: signal };
        // Routes through an explicit Vertex context cache when this execution carries a
        // prompt_cache_key; sends `payload` untouched otherwise, and on any cache failure.
        const cacheExecution = await generateWithGeminiContextCache(
            driver,
            client,
            options,
            prompt,
            payload,
            (request) => client.models.generateContent(request),
            region ?? driver.getVertexRegion?.() ?? 'global',
        );
        const response = cacheExecution.value;

        const token_usage: ExecutionTokenUsage = this.usageMetadataToTokenUsage(driver, response.usageMetadata);

        let tool_use: ToolUse[] | undefined;
        let finalContent: Content | undefined;
        let finish_reason: string | undefined, result: CompletionResult[] | undefined;
        const candidate = response.candidates?.[0];
        const refusalLogContext = {
            logger: driver.logger,
            provider: driver.provider,
            model: options.model,
            streaming: false,
        };
        logGeminiResponseRefusals(refusalLogContext, response);
        if (candidate) {
            finish_reason = normalizeGeminiFinishReason(candidate.finishReason);
            const content = candidate.content;

            // Provider finish reasons are terminal responses, not transport failures. Classify them
            // explicitly while allowing recoverable tool-call issues to continue through the workflow.
            const isRecoverableToolCall = assertSupportedGeminiFinishReason(candidate);

            if (content) {
                assignFunctionCallIds(content.parts, collectFunctionCallIds(conversation));
                tool_use = collectToolUseParts(content);

                // For recoverable tool call issues, log warning but continue processing
                // The workflow will handle the invalid tool call gracefully.
                // Route through the driver's structured logger instead of `console.warn`
                // so downstream runtimes (e.g. Cloud Run) don't promote stderr writes
                // to ERROR severity for what is, by definition, a recoverable event.
                if (isRecoverableToolCall && tool_use && tool_use.length > 0) {
                    driver.logger.warn(
                        `[Gemini] Recoverable tool call issue (${candidate.finishReason}): ` +
                            `Model tried to call undeclared tool(s): ${tool_use.map((t) => t.tool_name).join(', ')}`,
                    );
                }

                result = extractCompletionResults(content, includeThoughts);
                finalContent = content;
            }
        }

        if (tool_use) {
            finish_reason = 'tool_use';
        }

        const finalConversation = finalizeGeminiConversation(conversation, finalContent, prompt.system, options);

        return {
            result: result && result.length > 0 ? result : [{ type: 'text' as const, value: '' }],
            token_usage: token_usage,
            service_tier: normalizeVertexAIResolvedServiceTier(response.usageMetadata?.trafficType),
            finish_reason: finish_reason,
            original_response: options.include_original_response ? response : undefined,
            conversation: finalConversation,
            tool_use,
            prompt_cache_diagnostic: cacheExecution.diagnostic,
        } satisfies Completion;
    }

    async requestTextCompletionStream(
        driver: VertexAIDriver,
        prompt: GenerateContentPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<DriverCompletionStream> {
        assertConversationArray(options.conversation, {
            provider: driver.provider,
            model: options.model,
            operation: 'stream',
        });
        const splits = options.model.split('/');
        let region: string | undefined;
        if (splits[0] === 'locations' && splits.length >= 2) {
            region = splits[1];
        }
        const modelName = splits[splits.length - 1];
        options = { ...options, model: modelName };

        // Restore system instruction from stored conversation on resume.
        // The stored _llumiverse_system contains the complete system (interaction prompt + schema)
        // from the initial call. Always prefer it over the prompt's system, which on resume only
        // contains the schema instruction (no interaction system segments are present on resume).
        const existingSystem = extractSystemFromConversation(options.conversation);
        if (existingSystem) {
            prompt.system = existingSystem;
        }

        // Include conversation history in prompt contents (same as non-streaming)
        const conversation = updateConversation(options.conversation, prompt.contents);
        prompt.contents = conversation;

        region = resolveGeminiRegion(options.model, region);

        const model_options = options.model_options as VertexAIGeminiOptions | undefined;
        const includeThoughts = model_options?.include_thoughts !== false;
        const client = driver.getGoogleGenAIClient(
            region,
            resolveVertexAIServiceTier(model_options),
            options.httpTimeout,
        );

        const payload = getGeminiPayload(options, prompt, 'stream', driver.logger);
        payload.config = { ...payload.config, abortSignal: signal };
        applyGeminiLongDecodeStreamTimeout(driver, options, payload);
        const cacheExecution = await generateWithGeminiContextCache(
            driver,
            client,
            options,
            prompt,
            payload,
            (request) => client.models.generateContentStream(request),
            region ?? driver.getVertexRegion?.() ?? 'global',
        );
        const response = cacheExecution.value;

        const nativeParts: Part[] = [];
        // A functionCall part always arrives complete in one chunk, so each gets its id on arrival.
        const usedCallIds = collectFunctionCallIds(conversation);
        const refusalLogContext = {
            logger: driver.logger,
            provider: driver.provider,
            model: options.model,
            streaming: true,
        };
        // The last chunk of a complete stream carries the candidate's finishReason. A blocked prompt instead gets one
        // chunk with promptFeedback and no candidates, and its blockReason is optional.
        let finishSignalReceived = false;
        const stream = asyncMap(response, async (item) => {
            const token_usage: ExecutionTokenUsage = this.usageMetadataToTokenUsage(driver, item.usageMetadata);
            logGeminiResponseRefusals(refusalLogContext, item);
            if (
                (item.promptFeedback && !item.candidates?.length) ||
                item.candidates?.some(
                    (candidate) =>
                        candidate.finishReason && candidate.finishReason !== FinishReason.FINISH_REASON_UNSPECIFIED,
                )
            ) {
                finishSignalReceived = true;
            }
            if (item.candidates && item.candidates.length > 0) {
                for (const candidate of item.candidates) {
                    let tool_use: ToolUse[] | undefined;
                    let finish_reason: string | undefined;
                    finish_reason = normalizeGeminiFinishReason(candidate.finishReason);
                    const isRecoverableToolCall = assertSupportedGeminiFinishReason(candidate);
                    if (candidate.content?.role === 'model') {
                        assignFunctionCallIds(candidate.content.parts, usedCallIds);
                        appendGeminiStreamParts(nativeParts, candidate.content.parts ?? []);
                        // Collect all parts in order (text and images)
                        const combinedResults = extractCompletionResults(candidate.content, includeThoughts);
                        tool_use = collectToolUseParts(candidate.content);
                        if (tool_use) {
                            finish_reason = 'tool_use';
                            // Log warning for recoverable tool call issues — see the
                            // matching site in `requestTextCompletion` above for why
                            // we route through the driver's logger instead of
                            // `console.warn`.
                            if (isRecoverableToolCall) {
                                driver.logger.warn(
                                    `[Gemini] Recoverable tool call issue (${candidate.finishReason}): ` +
                                        `Model tried to call undeclared tool(s): ${tool_use.map((t) => t.tool_name).join(', ')}`,
                                );
                            }
                        }
                        return {
                            result: combinedResults.length > 0 ? combinedResults : [],
                            token_usage: token_usage,
                            service_tier: normalizeVertexAIResolvedServiceTier(item.usageMetadata?.trafficType),
                            finish_reason: finish_reason,
                            tool_use,
                        };
                    }
                }
            }
            //No normal output, returning block reason if it exists.
            return {
                result: item.promptFeedback?.blockReasonMessage
                    ? [{ type: 'text' as const, value: item.promptFeedback.blockReasonMessage }]
                    : [],
                finish_reason: item.promptFeedback?.blockReason ?? '',
                token_usage: token_usage,
                service_tier: normalizeVertexAIResolvedServiceTier(item.usageMetadata?.trafficType),
            };
        });

        return Object.assign(stream, {
            finishSignalReceived: () => finishSignalReceived,
            finalizePromptCacheDiagnostic: () => cacheExecution.diagnostic,
            finalizeConversation: () =>
                finalizeGeminiConversation(
                    conversation,
                    nativeParts.length > 0 ? { role: 'model', parts: nativeParts } : undefined,
                    prompt.system,
                    options,
                ),
        });
    }

    /**
     * Format Google API errors into LlumiverseError with proper status codes and retryability.
     *
     * Google API errors follow AIP-193 standard:
     * - ApiError.status: HTTP status code
     * - ApiError.message: Error message
     *
     * Common error codes:
     * - 400 (INVALID_ARGUMENT): Invalid request parameters
     * - 401 (UNAUTHENTICATED): Authentication required
     * - 403 (PERMISSION_DENIED): Insufficient permissions
     * - 404 (NOT_FOUND): Resource not found
     * - 429 (RESOURCE_EXHAUSTED): Rate limit/quota exceeded
     * - 500 (INTERNAL): Internal server error
     * - 503 (UNAVAILABLE): Service temporarily unavailable
     * - 504 (DEADLINE_EXCEEDED): Request timeout
     *
     * @see https://google.aip.dev/193
     * @see https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/api-errors
     */
    formatLlumiverseError(_driver: VertexAIDriver, error: unknown, context: LlumiverseErrorContext): LlumiverseError {
        if (error instanceof GeminiFinishReasonError) {
            return new LlumiverseError(
                `[${context.provider}] ${error.message}`,
                error.retryable,
                context,
                error,
                undefined,
                error.finishReason,
            );
        }

        if (error instanceof GeminiInlineMediaLimitError) {
            return new LlumiverseError(
                `[${context.provider}] ${error.message}`,
                false,
                context,
                error,
                error.status,
                error.name,
            );
        }

        // Check if it's a Google API error with status code
        const isApiError = this.isGoogleApiError(error);

        if (!isApiError) {
            // Not a Google API error, use default handling
            // This will be called by the driver's default formatLlumiverseError
            throw error;
        }

        const apiError = error;
        const httpStatusCode = apiError.status;

        // Extract error message
        const message = apiError.message;

        // Build user-facing message with status code
        let userMessage = message;

        // Include status code in message (for end-user visibility)
        if (httpStatusCode) {
            userMessage = `[${httpStatusCode}] ${userMessage}`;
        }

        // Determine retryability based on Google error codes
        const retryable = this.isGeminiErrorRetryable(httpStatusCode, message);

        // Extract error name/type from message if present
        const errorName = this.extractErrorName(message);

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
     * Type guard to check if error is a Google API error.
     */
    private isGoogleApiError(error: unknown): error is GoogleApiErrorLike {
        return (
            error !== null &&
            typeof error === 'object' &&
            'status' in error &&
            typeof (error as { status?: unknown }).status === 'number' &&
            'message' in error &&
            typeof (error as { message?: unknown }).message === 'string'
        );
    }

    /**
     * Determine if a Google API error is retryable based on HTTP status code.
     *
     * Retryable errors (per Google AIP-194):
     * - 408 (REQUEST_TIMEOUT): Request timeout
     * - 499 (CANCELLED / Client Closed Request): Transport cancellation
     * - 429 (RESOURCE_EXHAUSTED): Rate limit exceeded, quota exhausted
     * - 500 (INTERNAL): Internal server error
     * - 502 (BAD_GATEWAY): Bad gateway
     * - 503 (UNAVAILABLE): Service temporarily unavailable
     * - 504 (DEADLINE_EXCEEDED): Gateway timeout
     *
     * Non-retryable errors:
     * - 400 (INVALID_ARGUMENT): Invalid request parameters
     * - 401 (UNAUTHENTICATED): Authentication required
     * - 403 (PERMISSION_DENIED): Insufficient permissions
     * - 404 (NOT_FOUND): Resource not found
     * - 409 (CONFLICT): Resource conflict
     * - Other 4xx client errors
     *
     * Exception: certain 400s from Vertex AI's inline URL fetcher (used when
     * passing a file by URL to multimodal models) surface as INVALID_ARGUMENT
     * but are actually transient throttling/rate-limit signals on the
     * fetcher, not a bad request. Detect those by message substring and
     * treat them as retryable.
     *
     * @param httpStatusCode - The HTTP status code from the API error
     * @param message - The error message (used to detect transient 400 sub-cases)
     * @returns True if retryable, false if not retryable, undefined if unknown
     */
    private isGeminiErrorRetryable(httpStatusCode: number, message?: string): boolean | undefined {
        if (message && isPermanentAuthErrorMessage(message)) return false;

        // Retryable status codes
        if (httpStatusCode === 408) return true; // Request timeout
        if (httpStatusCode === 429) return true; // Rate limit/quota
        if (httpStatusCode === 499) return true; // Client closed / operation cancelled
        if (httpStatusCode === 502) return true; // Bad gateway
        if (httpStatusCode === 503) return true; // Service unavailable
        if (httpStatusCode === 504) return true; // Gateway timeout
        if (httpStatusCode >= 500 && httpStatusCode < 600) return true; // Other 5xx server errors

        // Vertex AI URL fetcher transient failures, surfaced as 400 INVALID_ARGUMENT
        // but really Google-side throttling, overload or timeouts of the inline-content
        // fetcher. The fetcher rejects with a family of transient statuses that share the
        // THROTTLED / RATE_LIMITED / TOO_MANY_PENDING / NO_RPC_BUFFERS / TIMEOUT markers, e.g.
        //   URL_REJECTED-REJECTED_CLIENT_THROTTLED
        //   URL_REJECTED-REJECTED_PROXY_THROTTLED
        //   URL_REJECTED-REJECTED_RATE_LIMITED
        //   URL_REJECTED-REJECTED_FC_TOO_MANY_PENDING
        //   URL_REJECTED-REJECTED_NO_RPC_BUFFERS
        //   URL_REJECTED-REJECTED_FC_TIMEOUT
        // Match on the marker rather than an exact status so new transient fetcher
        // variants are retried too; permanent URL rejections (robots-denied, unsafe,
        // unsupported content) lack these markers and fall through to non-retryable.
        if (httpStatusCode === 400 && message && message.includes('URL_REJECTED')) {
            if (
                message.includes('THROTTLED') ||
                message.includes('RATE_LIMITED') ||
                message.includes('TOO_MANY_PENDING') ||
                message.includes('NO_RPC_BUFFERS') ||
                message.includes('TIMEOUT')
            ) {
                return true;
            }
        }

        // The fetcher also reports its own timeouts outside the URL_REJECTED family, as
        //   Status: URL_TIMEOUT-TIMEOUT_WEB
        // or without any status: "The request to crawl the page timed out. Please try again later."
        // Both mean the fetcher ran out of time, not that the URL is wrong, so they are retried.
        // Other fetcher failures such as URL_ERROR-ERROR_NOT_FOUND stay non-retryable.
        if (
            httpStatusCode === 400 &&
            message &&
            (message.includes('URL_TIMEOUT') || message.includes('request to crawl the page timed out'))
        ) {
            return true;
        }

        // A transport-level abort/cancel (request-timeout / dropped connection, sometimes reported
        // as 499 client-closed) or a deadline-exceeded is transient and should be retried,
        // even though it carries a 4xx status. Honor it before the 4xx -> non-retryable rule.
        if (message) {
            const lower = message.toLowerCase();
            if (lower.includes('aborted') || lower.includes('cancelled') || lower.includes('deadline')) return true;
        }

        // Non-retryable 4xx client errors
        if (httpStatusCode >= 400 && httpStatusCode < 500) return false;

        // Unknown status codes - let consumer decide retry strategy
        return undefined;
    }

    /**
     * Extract error type name from error message.
     * Google errors often include the error type in the message.
     * Examples: "INVALID_ARGUMENT", "RESOURCE_EXHAUSTED", "PERMISSION_DENIED"
     */
    private extractErrorName(message: string): string | undefined {
        // Common Google error patterns
        const patterns = [
            /^Error code ([a-zA-Z0-9_-]+):/, // "Error code invalid_grant: message"
            /^([A-Z_]+):/, // "ERROR_NAME: message"
            /\[([A-Z_]+)\]/, // "[ERROR_NAME] message"
            /^(\w+Error):/, // "ErrorTypeError: message"
        ];

        for (const pattern of patterns) {
            const match = message.match(pattern);
            if (match) {
                return match[1];
            }
        }

        return undefined;
    }
}

/**
 * Converts functionCall and functionResponse parts to text parts in Gemini Content[].
 * Preserves tool call information while removing structured parts that require
 * tools/toolConfig to be defined in the API request.
 */
export function convertGeminiFunctionPartsToText(contents: Content[]): Content[] {
    return contents.map((content) => {
        if (!content.parts) return content;
        const hasFunctionParts = content.parts.some((p) => p.functionCall || p.functionResponse);
        if (!hasFunctionParts) return content;

        const newParts = content.parts.map((part) => {
            if (part.functionCall) {
                const argsStr = part.functionCall.args ? JSON.stringify(part.functionCall.args) : '';
                const truncated = argsStr.length > 500 ? `${argsStr.substring(0, 500)}...` : argsStr;
                return { text: `[Tool call: ${part.functionCall.name}(${truncated})]` };
            }
            if (part.functionResponse) {
                const respStr = part.functionResponse.response
                    ? JSON.stringify(part.functionResponse.response)
                    : 'No response';
                const truncated = respStr.length > 500 ? `${respStr.substring(0, 500)}...` : respStr;
                return { text: `[Tool result for ${part.functionResponse.name}: ${truncated}]` };
            }
            return part;
        });
        return { ...content, parts: newParts };
    });
}

function getToolDefinitions(tools: ToolDefinition[] | undefined | null): Tool | undefined {
    if (!tools || tools.length === 0) {
        return undefined;
    }
    // VertexAI Gemini only supports one tool at a time.
    // For multiple tools, we have multiple functions in one tool.
    return {
        functionDeclarations: tools.map(getToolFunction),
    };
}

function getToolFunction(tool: ToolDefinition): FunctionDeclaration {
    return {
        name: tool.name,
        description: tool.description,
        // Pass the input_schema directly as a JSON Schema object.
        // parametersJsonSchema accepts standard JSON Schema and is mutually exclusive
        // with the legacy parameters field (which required a proprietary Gemini Schema type).
        parametersJsonSchema: tool.input_schema,
    };
}

/**
 * Update the conversation messages
 * @param prompt
 * @param response
 * @returns
 */
function updateConversation(conversation: unknown, prompt: Content[]): Content[] {
    // Unwrap array if wrapped, otherwise treat as array
    const unwrapped = unwrapConversationArray<Content>(conversation);
    const convArray = unwrapped ?? ((conversation as Content[]) || []);
    return convArray.concat(prompt);
}

const SYSTEM_KEY = '_llumiverse_system';

/**
 * Extract the stored system instruction from a Gemini conversation object.
 * Returns undefined if no system was stored.
 */
function extractSystemFromConversation(conversation: unknown): Content | undefined {
    if (typeof conversation === 'object' && conversation !== null) {
        const c = conversation as Record<string, unknown>;
        if (c[SYSTEM_KEY] && typeof c[SYSTEM_KEY] === 'object') {
            return c[SYSTEM_KEY] as Content;
        }
    }
    return undefined;
}

/**
 * Store the system instruction in the Gemini conversation wrapper object.
 * The conversation is already wrapped by incrementConversationTurn into
 * { _arrayConversation: Content[], _llumiverse_meta: {...} }.
 * We add _llumiverse_system alongside these fields.
 */
function storeSystemInConversation(conversation: unknown, system: Content | undefined): unknown {
    if (!system) return conversation;
    if (typeof conversation === 'object' && conversation !== null) {
        return { ...(conversation as object), [SYSTEM_KEY]: system };
    }
    return conversation;
}

/**
 * Media reference shape shared by `Part` and `FunctionResponsePart`, so the same attachment
 * mapping serves both a user turn and a tool result. Files already in Google Cloud Storage are
 * passed by URI; anything else is inlined as base64.
 */
export type GeminiMediaPart =
    | { fileData: { fileUri: string; mimeType?: string } }
    | { inlineData: { data: string; mimeType?: string } };

/**
 * Largest source read for inline media, matching Gemini's 100 MB inline file limit; anything bigger
 * must be passed as a gs:// URI. An uncapped source is buffered whole and then base64-encoded in the
 * caller's heap: a few-hundred-MB video from a non-GCS bucket exhausted the host process before the
 * request was ever sent.
 */
export const GEMINI_INLINE_MEDIA_MAX_BYTES = 100_000_000;

/**
 * Largest total of inline media read for one request. The per-file cap alone does not bound the heap:
 * every inlined file is held as base64 (4/3 of its size) until the request is sent, and serializing the
 * request copies it again. A handful of files under the per-file cap can pass V8's maximum string length
 * or exhaust the host process, so past this total the remaining files must be gs:// URIs. The total counts
 * the inline media still in the conversation history, which is sent with the request too.
 */
export const GEMINI_INLINE_MEDIA_TOTAL_MAX_BYTES = 150_000_000;

/** Decoded size of the base64 inline media earlier turns left in a conversation's history. */
export function conversationInlineBytes(value: unknown, seen: Set<object> = new Set()): number {
    // Binary buffers hold no base64 parts, and walking one would visit every byte.
    if (!value || typeof value !== 'object' || ArrayBuffer.isView(value) || seen.has(value)) {
        return 0;
    }
    seen.add(value);
    const data = (value as { inlineData?: { data?: unknown } }).inlineData?.data;
    if (typeof data === 'string') {
        return Math.floor((data.length * 3) / 4);
    }
    let bytes = 0;
    for (const child of Array.isArray(value) ? value : Object.values(value)) {
        bytes += conversationInlineBytes(child, seen);
    }
    return bytes;
}

/** Inline bytes read so far for one request. */
export interface InlineMediaBudget {
    bytes: number;
}

/** Stop reading, and cancel the source, as soon as it passes the per-file or per-request inline budget. */
export function boundedInlineStream(
    source: ReadableStream<Uint8Array | string>,
    name: string,
    budget: InlineMediaBudget,
): ReadableStream<Uint8Array | string> {
    let bytes = 0;
    return source.pipeThrough(
        new TransformStream<Uint8Array | string, Uint8Array | string>({
            transform(chunk, controller) {
                const size = typeof chunk === 'string' ? Buffer.byteLength(chunk) : chunk.byteLength;
                bytes += size;
                budget.bytes += size;
                if (bytes > GEMINI_INLINE_MEDIA_MAX_BYTES) {
                    throw new GeminiInlineMediaLimitError(
                        `Media file ${name} exceeds the ${GEMINI_INLINE_MEDIA_MAX_BYTES} byte limit for inline ` +
                            'Gemini input; provide it as a gs:// URI instead',
                    );
                }
                if (budget.bytes > GEMINI_INLINE_MEDIA_TOTAL_MAX_BYTES) {
                    throw new GeminiInlineMediaLimitError(
                        `Inline media for this request exceeds the ${GEMINI_INLINE_MEDIA_TOTAL_MAX_BYTES} byte ` +
                            `limit at ${name}; provide the larger files as gs:// URIs instead`,
                    );
                }
                controller.enqueue(chunk);
            },
        }),
    );
}

const YOUTUBE_HOSTS: ReadonlySet<string> = new Set(['youtube.com', 'www.youtube.com', 'm.youtube.com', 'youtu.be']);

/** A YouTube video page: the provider reads the video from its URL, and the page itself holds no video bytes. */
function isYouTubeVideoUrl(uri: string): boolean {
    if (!URL.canParse(uri)) return false;
    const url = new URL(uri);
    return url.protocol === 'https:' && YOUTUBE_HOSTS.has(url.hostname);
}

/** The media type without parameters, in lower case: `application/pdf; version=1.7` is `application/pdf`. */
export function mediaType(mimeType: string | undefined): string {
    return (mimeType ?? '').split(';')[0].trim().toLowerCase();
}

/**
 * A file as a Gemini media part: a Cloud Storage or YouTube URI by reference, anything else read inline within the
 * per-file, per-request and audio limits. Also used by decisions, so both paths read files the same way.
 */
export async function fileToMediaPart(file: DataSource, budget: InlineMediaBudget): Promise<GeminiMediaPart> {
    const fileUri = await file.getURI();
    if (fileUri.startsWith('gs://') || fileUri.startsWith('https://storage.googleapis.com/')) {
        return { fileData: { fileUri, mimeType: file.mime_type } };
    }
    if (isYouTubeVideoUrl(fileUri)) {
        // The URL has no file extension and its page is HTML, so the source cannot name the type. The provider
        // requires one beside a file URI, and its YouTube examples send video/mp4.
        // https://docs.cloud.google.com/gemini/platform/models/capabilities/video-to-image-generation
        const mimeType = file.mime_type.startsWith('video/') ? file.mime_type : 'video/mp4';
        return { fileData: { fileUri, mimeType } };
    }
    return inlineMediaPart(file, budget);
}

/**
 * A file read inline within the per-file, per-request and audio limits, whatever its URI. The type is read after the
 * stream opens, which can resolve it from a download's Content-Type, so the audio cap applies to the resolved type.
 */
export async function inlineMediaPart(
    file: DataSource,
    budget: InlineMediaBudget,
): Promise<{ inlineData: { data: string; mimeType: string } }> {
    const source = await file.getStream();
    // Audio keeps its tighter per-file cap and still counts toward the request total.
    const data = await readStreamAsBase64(
        boundedInlineStream(
            mediaType(file.mime_type).startsWith('audio/') ? boundedAudioStream(source, 25_000_000) : source,
            file.name,
            budget,
        ),
    );
    return { inlineData: { data, mimeType: file.mime_type } };
}

/**
 *
 * Gemini supports JSON output in the response. so we test if the response is a valid JSON object. otherwise we treat the response as a string.
 *
 * This is an excerpt from googleapis.github.io/python-genai:
 *
 * The function response in JSON object format.
 * Use “output” key to specify function output and “error” key to specify error details (if any).
 * If “output” and “error” keys are not specified, then whole “response” is treated as function output.
 * @see https://googleapis.github.io/python-genai/genai.html#genai.types.FunctionResponse
 */
/**
 * The function response with a note for each omitted attachment appended to its `output`, never to `parts`, which
 * takes only inlineData/fileData. A response without a string `output` is sent as JSON text in `output`, since adding
 * an `output` key beside its fields would change what Gemini reads as the function's output.
 */
function withResponseAttachmentNotes<T extends Record<string, unknown>>(
    response: T,
    notes: string[],
): T | { output: string } {
    if (notes.length === 0) return response;
    if (typeof response.output === 'string') {
        return { ...response, output: withAttachmentNotes(response.output, notes) };
    }
    return { output: withAttachmentNotes(JSON.stringify(response), notes) };
}

/**
 * Replace each functionResponse attachment the model cannot read with a note in the response's `output`, without
 * touching the caller's contents. New tool results are already filtered when the prompt is built; this catches the
 * ones a stored conversation carries.
 */
export function omitUnreadableFunctionResponseParts(contents: Content[], model: string, logger?: Logger): Content[] {
    const omitted: Array<{ file_name?: string; mime_type?: string }> = [];
    const result = contents.map((content) => {
        if (!content.parts?.some((part) => part.functionResponse?.parts?.length)) return content;
        return {
            ...content,
            parts: content.parts.map((part) => {
                const response = part.functionResponse;
                if (!response?.parts?.length) return part;
                const kept: FunctionResponsePart[] = [];
                const notes: string[] = [];
                for (const responsePart of response.parts) {
                    const media = responsePart.inlineData ?? responsePart.fileData;
                    if (media && isToolResultAttachmentSupported('gemini', media.mimeType, model)) {
                        kept.push(responsePart);
                        continue;
                    }
                    const attachment = { name: media?.displayName, mime_type: media?.mimeType };
                    notes.push(formatOmittedAttachmentNote(attachment, model));
                    omitted.push({ file_name: attachment.name, mime_type: attachment.mime_type });
                }
                if (notes.length === 0) return part;
                const { parts: _omitted, ...rest } = response;
                return {
                    ...part,
                    functionResponse: {
                        ...rest,
                        response: withResponseAttachmentNotes(response.response ?? {}, notes),
                        ...(kept.length > 0 && { parts: kept }),
                    },
                };
            }),
        };
    });
    if (omitted.length > 0) {
        logger?.warn(
            { model, omitted_attachments: omitted },
            '[VertexAI] Stored Gemini tool result attachments the model cannot read were replaced with a note',
        );
    }
    return result;
}

function formatFunctionResponse(response: string): JSONObject {
    response = response.trim();
    if (response.startsWith('{') && response.endsWith('}')) {
        try {
            return JSON.parse(response);
        } catch {
            return { output: response };
        }
    } else {
        return { output: response };
    }
}
