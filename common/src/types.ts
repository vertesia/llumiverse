import type { z } from 'zod';
import type {
    ExecutionTokenUsageSchema,
    PromptCacheDiagnosticSchema,
    PromptCacheModeSchema,
    PromptCachePathSchema,
    StatelessExecutionOptionsSchema,
    ToolTokenUsageSchema,
    ToolUsageSchema,
} from './schemas/completion.js';
import type {
    DecisionAnswerSchema,
    DecisionBooleanAnswerSchema,
    DecisionChoiceAnswerSchema,
    DecisionChoiceOptionSchema,
    DecisionQuestionSchema,
    DecisionRefusalAnswerSchema,
    DecisionScoreAnswerSchema,
    DecisionScoreLevelSchema,
    DecisionsResultSchema,
} from './schemas/decisions.js';
import type {
    EmbeddingOutputSchema,
    EmbeddingResultItemSchema,
    EmbeddingsResultSchema,
    EmbeddingsTokenUsageSchema,
    EmbeddingTaskTypeSchema,
} from './schemas/embeddings.js';
import type { HttpTimeoutOptionsSchema } from './schemas/http-timeout.js';
import type { JSONSchema } from './schemas/json-schema.js';
import type { AIModelSchema, AvailableAIModelSchema, ModelSearchPayloadSchema } from './schemas/model.js';
import type { ModelOptionsSchema, ReasoningEffortSchema } from './schemas/model-options.js';

// ============== Provider details ===============

export enum Providers {
    openai = 'openai',
    openai_compatible = 'openai_compatible',
    azure_openai = 'azure_openai',
    azure_foundry = 'azure_foundry',
    huggingface_ie = 'huggingface_ie',
    replicate = 'replicate',
    bedrock = 'bedrock',
    bedrock_mantle = 'bedrock_mantle',
    vertexai = 'vertexai',
    togetherai = 'togetherai',
    mistralai = 'mistralai',
    groq = 'groq',
    watsonx = 'watsonx',
    xai = 'xai',
    anthropic = 'anthropic',
    openrouter = 'openrouter',
}

export interface ProviderParams {
    id: Providers;
    name: string;
    requiresApiKey: boolean;
    requiresEndpointUrl: boolean;
    endpointPlaceholder?: string;
    supportSearch?: boolean;
}

export const ProviderList: Record<Providers, ProviderParams> = {
    openai: {
        id: Providers.openai,
        name: 'OpenAI',
        requiresApiKey: true,
        requiresEndpointUrl: false,
        supportSearch: false,
    },
    azure_openai: {
        id: Providers.azure_openai,
        name: 'Azure OpenAI',
        requiresApiKey: false,
        requiresEndpointUrl: true,
        supportSearch: false,
    },
    azure_foundry: {
        id: Providers.azure_foundry,
        name: 'Microsoft Foundry',
        requiresApiKey: true,
        requiresEndpointUrl: true,
        supportSearch: false,
    },
    huggingface_ie: {
        id: Providers.huggingface_ie,
        name: 'HuggingFace Inference Endpoint',
        requiresApiKey: true,
        requiresEndpointUrl: true,
    },
    replicate: {
        id: Providers.replicate,
        name: 'Replicate',
        requiresApiKey: true,
        requiresEndpointUrl: false,
        supportSearch: true,
    },
    bedrock: {
        id: Providers.bedrock,
        name: 'Amazon Bedrock',
        requiresApiKey: false,
        requiresEndpointUrl: false,
        endpointPlaceholder: 'region name (eg. us-east-1)',
        supportSearch: false,
    },
    bedrock_mantle: {
        id: Providers.bedrock_mantle,
        name: 'Amazon Bedrock Mantle',
        requiresApiKey: false,
        requiresEndpointUrl: true,
        endpointPlaceholder: 'region name (eg. us-west-2)',
        supportSearch: false,
    },
    vertexai: {
        id: Providers.vertexai,
        name: 'Google Agent Platform (Vertex AI)',
        requiresApiKey: false,
        requiresEndpointUrl: false,
        supportSearch: false,
    },
    togetherai: {
        id: Providers.togetherai,
        name: 'Together AI',
        requiresApiKey: true,
        requiresEndpointUrl: false,
        supportSearch: false,
    },
    mistralai: {
        id: Providers.mistralai,
        name: 'Mistral AI',
        requiresApiKey: false,
        requiresEndpointUrl: false,
        supportSearch: false,
    },
    groq: {
        id: Providers.groq,
        name: 'Groq Cloud',
        requiresApiKey: false,
        requiresEndpointUrl: false,
        supportSearch: false,
    },
    watsonx: {
        id: Providers.watsonx,
        name: 'IBM WatsonX',
        requiresApiKey: true,
        requiresEndpointUrl: true,
        supportSearch: false,
    },
    xai: {
        id: Providers.xai,
        name: 'SpaceX AI',
        requiresApiKey: true,
        requiresEndpointUrl: false,
        supportSearch: false,
    },
    openai_compatible: {
        id: Providers.openai_compatible,
        name: 'OpenAI Compatible',
        requiresApiKey: true,
        requiresEndpointUrl: true,
        endpointPlaceholder: 'https://api.example.com/v1',
        supportSearch: false,
    },
    anthropic: {
        id: Providers.anthropic,
        name: 'Anthropic',
        requiresApiKey: true,
        requiresEndpointUrl: false,
        supportSearch: false,
    },
    openrouter: {
        id: Providers.openrouter,
        name: 'OpenRouter',
        requiresApiKey: true,
        requiresEndpointUrl: false,
        supportSearch: false,
    },
};

// ============== Embeddings ===============

// Inferred from `./schemas/embeddings.js`, which carries the description the document publishes.
export type EmbeddingTaskType = z.infer<typeof EmbeddingTaskTypeSchema>;

/**
 * One input to an embedding model. Discriminated by `type`.
 * Drivers consume binary content via DataSource and may pass a provider-native
 * URL (gs://, s3://, https://) when one is available.
 */
export type EmbeddingInput = TextEmbeddingInput | ImageEmbeddingInput | VideoEmbeddingInput | AudioEmbeddingInput;

export interface TextEmbeddingInput {
    type: 'text';
    text: string;
    /** Overrides EmbeddingsOptions.task_type for this input. */
    task_type?: EmbeddingTaskType;
    /** Document title hint — used by Vertex AI for RETRIEVAL_DOCUMENT. */
    title?: string;
}

export interface ImageEmbeddingInput {
    type: 'image';
    source: DataSource;
}

export interface VideoEmbeddingInput {
    type: 'video';
    source: DataSource;
    start_sec?: number;
    length_sec?: number;
    /** Vertex multimodal segment length. */
    interval_sec?: number;
    /** TwelveLabs Marengo. */
    use_fixed_length_sec?: boolean;
    /** TwelveLabs Marengo. */
    min_clip_sec?: number;
    /** TwelveLabs Marengo: which views to extract per segment. */
    embedding_option?: ('visual-text' | 'visual-image' | 'audio')[];
}

export interface AudioEmbeddingInput {
    type: 'audio';
    source: DataSource;
    start_sec?: number;
    length_sec?: number;
}

export interface EmbeddingsOptions {
    inputs: EmbeddingInput[];
    /**
     * Provider model id. When omitted the driver picks a sensible default
     * for the modalities present in `inputs`.
     */
    model?: string;

    /** Default task type applied to text inputs that don't set their own. */
    task_type?: EmbeddingTaskType;
    /** Output dimension truncation (MRL). Vertex/OpenAI where supported. */
    dimensions?: number;
}

// The four result shapes are inferred from `./schemas/embeddings.js` — one definition each, which
// the OpenAPI document publishes and AJV enforces. The per-property documentation moved with them.
export type EmbeddingsResult = z.infer<typeof EmbeddingsResultSchema>;

export type EmbeddingResultItem = z.infer<typeof EmbeddingResultItemSchema>;

export type EmbeddingOutput = z.infer<typeof EmbeddingOutputSchema>;

export type EmbeddingsTokenUsage = z.infer<typeof EmbeddingsTokenUsageSchema>;

// ============== Decisions ===============

// Inferred from `./schemas/decisions.js`, which documents each field.
export type DecisionQuestion = z.infer<typeof DecisionQuestionSchema>;
export type DecisionChoiceOption = z.infer<typeof DecisionChoiceOptionSchema>;
export type DecisionScoreLevel = z.infer<typeof DecisionScoreLevelSchema>;
export type DecisionAnswer = z.infer<typeof DecisionAnswerSchema>;
export type DecisionBooleanAnswer = z.infer<typeof DecisionBooleanAnswerSchema>;
export type DecisionChoiceAnswer = z.infer<typeof DecisionChoiceAnswerSchema>;
export type DecisionScoreAnswer = z.infer<typeof DecisionScoreAnswerSchema>;
export type DecisionRefusalAnswer = z.infer<typeof DecisionRefusalAnswerSchema>;
export type DecisionsResult = z.infer<typeof DecisionsResultSchema>;

/**
 * `LlumiverseError.name` when a decision request is one the provider's decisions endpoint cannot serve: content it
 * cannot carry (for example a PDF on OpenAI) or a location without decisions (any Vertex AI location but global).
 * Nothing was sent to the provider. Callers can route such requests to `execute()` instead.
 */
export const DECISION_INPUT_NOT_SUPPORTED = 'DecisionInputNotSupported';

/**
 * Options for `Driver.decide()`: classification or scoring questions asked about one input.
 */
export interface DecisionsOptions {
    /** Provider model id, for example `gpt-6-luna`. */
    model: string;
    /**
     * The input every question is asked about. Segments carry text, files and conversation history the same way
     * they do for `execute()`; each driver converts the files its provider accepts.
     */
    input: PromptSegment[];
    /** The questions to answer. Names must be unique; answers come back in the same order. */
    questions: DecisionQuestion[];
    /** Overrides the driver's default `DriverOptions.httpTimeout` for this call only, as for `execute()`. */
    httpTimeout?: HttpTimeoutOptions;
}

export interface ResultValidationError {
    code: 'validation_error' | 'json_error' | 'content_policy_violation';
    message: string;
    data?: CompletionResult[];
}

/**
 * Context information for LlumiverseError.
 * Provides details about where and how the error occurred.
 */
export interface LlumiverseErrorContext {
    /** The provider that generated the error (e.g., 'openai', 'bedrock', 'vertexai') */
    provider: string;
    /** The model that was being used when the error occurred */
    model: string;
    /** The operation that failed */
    operation: 'execute' | 'stream';
}

/**
 * Standardized error class for Llumiverse driver errors.
 *
 * Normalizes errors from different LLM providers (OpenAI, Anthropic, Bedrock, VertexAI, etc.)
 * into a consistent format. The primary value is the `retryable` flag, which enables upstream
 * consumers to implement smart retry logic.
 *
 * @example
 * ```typescript
 * try {
 *   const result = await driver.execute(segments, options);
 * } catch (error) {
 *   if (LlumiverseError.isLlumiverseError(error)) {
 *     console.log(`Provider: ${error.context.provider}`);
 *     console.log(`Model: ${error.context.model}`);
 *     console.log(`Retryable: ${error.retryable}`);
 *
 *     if (error.retryable) {
 *       // Implement retry logic with exponential backoff
 *       await retryWithBackoff(() => driver.execute(segments, options));
 *     } else {
 *       // Handle non-retryable error (e.g., invalid API key, malformed request)
 *       logError(error);
 *     }
 *   }
 *   throw error;
 * }
 * ```
 */
export class LlumiverseError extends Error {
    /**
     * HTTP status code (e.g., 429, 500) if available.
     * Undefined if the error doesn't have a numeric status code.
     */
    readonly code?: number;

    /**
     * Provider-specific error name/type (e.g., "ThrottlingException", "ValidationException").
     * Optional - used to preserve the semantic error type from the provider SDK.
     */
    readonly name: string;

    /**
     * Whether this error is retryable.
     * - True: Definitely retryable (rate limits, timeouts, server errors)
     * - False: Definitely not retryable (auth failures, invalid requests, malformed schemas)
     * - Undefined: Unknown retryability - allows consumers to decide default behavior
     *
     * When undefined, consumers can choose their retry strategy:
     * - Conservative: Don't retry unknown errors (avoid spam)
     * - Resilient: Retry unknown errors (prioritize success)
     */
    readonly retryable?: boolean;

    /**
     * Context about where and how the error occurred.
     * Includes provider, model, operation type.
     */
    readonly context: LlumiverseErrorContext;

    /**
     * The original error from the provider SDK.
     * Preserved for debugging and detailed error inspection.
     */
    readonly originalError: unknown;

    constructor(
        message: string,
        retryable: boolean | undefined,
        context: LlumiverseErrorContext,
        originalError: unknown,
        code?: number,
        name?: string,
    ) {
        super(message);
        this.name = name || 'LlumiverseError';
        this.code = code;
        this.retryable = retryable;
        this.context = context;
        this.originalError = originalError;

        // Preserve stack trace from original error if available
        if (originalError instanceof Error && originalError.stack) {
            this.stack = originalError.stack;
        }
    }

    /**
     * Serialize the error to JSON for logging or transmission.
     * Includes all error properties except the original error object itself.
     */
    toJSON(): Record<string, unknown> {
        return {
            name: this.name,
            message: this.message,
            code: this.code,
            retryable: this.retryable,
            context: this.context,
            stack: this.stack,
            // Include original error message if available
            originalErrorMessage:
                this.originalError instanceof Error ? this.originalError.message : String(this.originalError),
        };
    }

    /**
     * Type guard to check if an error is a LlumiverseError.
     * Useful for conditional error handling.
     *
     * @param error - The error to check
     * @returns True if the error is a LlumiverseError
     */
    static isLlumiverseError(error: unknown): error is LlumiverseError {
        return error instanceof LlumiverseError;
    }
}

// ============== Result Types ===============

export interface BaseResult {
    type: 'text' | 'thoughts' | 'json' | 'image' | 'video' | 'audio';
    value: unknown;
}

export interface TextResult extends BaseResult {
    type: 'text';
    value: string;
}

/** A visible projection of model reasoning, separate from the answer text. */
export interface ThoughtsResult extends BaseResult {
    type: 'thoughts';
    value: string;
}

export interface JsonResult extends BaseResult {
    type: 'json';
    value: JSONValue;
}

export interface ImageResult extends BaseResult {
    type: 'image';
    value: string; // base64 data url or real url
}

/** File-based audio. value is a durable object URI, never inline bytes or a signed download URL. */
export interface AudioResult extends BaseResult {
    type: 'audio';
    value: string;
    mime_type: string;
    container?: string;
    codec?: string;
    sample_rate?: number;
    channels?: number;
    sample_encoding?: string;
    byte_order?: 'little' | 'big';
}

export interface VideoResult extends BaseResult {
    type: 'video';
    value: string;
}

/**
 * @discriminator type
 */
export type CompletionResult = TextResult | ThoughtsResult | JsonResult | ImageResult | VideoResult | AudioResult;

//Internal structure used in driver implementation.
export interface CompletionChunkObject {
    result: CompletionResult[];
    token_usage?: ExecutionTokenUsage;
    /** The processing tier the provider actually used for this response. */
    service_tier?: string;
    finish_reason?: 'stop' | 'length' | string;
    /**
     * Tool calls returned by the model during streaming.
     * Each chunk may contain partial tool call information that needs to be aggregated.
     * Typed with `unknown` params because streamed chunks carry partial (often string)
     * tool_input that is only parsed into a JSONObject once fully accumulated.
     */
    tool_use?: ToolUse<unknown>[];
}

/**
 * Internal provider stream contract.
 *
 * Native protocol adapters attach a request-local finalizer when conversation
 * replay requires information that cannot be reconstructed from generic results.
 */
export interface DriverCompletionStream extends AsyncIterable<CompletionChunkObject> {
    finalizeConversation?: () => unknown | Promise<unknown>;
    finalizePromptCacheDiagnostic?: () => PromptCacheDiagnostic | undefined;
    /**
     * Set only by protocols whose stream always ends with a terminal event that carries the stop reason (Claude
     * `message_delta.stop_reason`, Gemini `finishReason`, Bedrock Converse `messageStop`). Returns whether that event
     * arrived. A stream that ends cleanly without it was cut short, for example by a gateway that closed the
     * connection, even though its partial output looks like a normal answer.
     */
    finishSignalReceived?: () => boolean;
}

/**
 * Tool definition for LLM tool use.
 * The input_schema uses a permissive type to support both:
 * - AJV's JSONSchemaType<T> for type-safe schema generation
 * - Plain object schemas for simpler cases
 */
export interface ToolDefinition {
    name: string;
    description?: string;
    input_schema: {
        type?: unknown;
        properties?: Record<string, unknown> | null | undefined;
        required?: readonly string[] | string[];
        additionalProperties?: unknown;
        [k: string]: unknown;
    };
}
/**
 * A tool use instance represents a call to a tool.
 * The id property is used to identify the tool call. Drivers return ids that are unique within a
 * conversation, including when the model calls the same tool more than once in a turn, and a tool
 * result answers the call whose id it carries as `tool_use_id`.
 */
export interface ToolUse<ParamsT = JSONObject> {
    id: string;
    tool_name: string;
    tool_input: ParamsT | null;
    /**
     * Gemini thinking models require thought_signature to be passed back with tool results.
     * This preserves the model's reasoning state during multi-turn tool use.
     */
    thought_signature?: string;
}

export interface Completion {
    // the driver impl must return the result and optionally the token_usage. the execution time is computed by the extended abstract driver
    result: CompletionResult[];
    token_usage?: ExecutionTokenUsage;
    /** The processing tier the provider actually used for this response. */
    service_tier?: string;
    /** Safe diagnostics for the provider-side explicit prompt-cache path used by this completion. */
    prompt_cache_diagnostic?: PromptCacheDiagnostic;
    /**
     * Contains the tools from which the model awaits information.
     */
    tool_use?: ToolUse<unknown>[];
    /**
     * The finish reason as reported by the model: stop | length or other model specific values
     */
    finish_reason?: 'stop' | 'length' | 'tool_use' | string;

    /**
     * Set only if a result validation error occurred, otherwise if the result is valid the error field is undefined
     * This can only be set if the result_schema is set and the result could not be parsed as a json or if the result does not match the schema
     */
    error?: ResultValidationError;

    /**
     * The original response. Only included if the option include_original_response is set to true and the request is made using execute. Not supported when streaming.
     */
    original_response?: unknown;

    /**
     * The conversation context. This is an opaque structure that can be passed to the next request to restore the context.
     */
    conversation?: unknown;
}

export interface ExecutionResponse<PromptT = unknown> extends Completion {
    prompt: PromptT;
    /**
     * The time it took to execute the request in seconds
     */
    execution_time?: number;
    /**
     * The number of chunks for streamed executions
     */
    chunks?: number;
}

/**
 * One typed piece of a completion stream, read with {@link CompletionStream.parts}.
 *
 * - `text` and `reasoning` carry output. Joined in order, their deltas are the text the string iterator yields: the line
 *   break it puts between the reasoning and the answer is the last delta of the reasoning. JSON is `text`, and so are the
 *   placeholders of media results.
 * - `notice` is a diagnostic of a stream that routes between models, such as the model it picked. It is not output.
 * - `reset` says the output received so far was dropped and the stream starts again, for example on another model.
 */
export type CompletionStreamPart =
    | {
          type: 'text' | 'reasoning';
          /** Position of the part, from 0. A new part starts when the type changes; numbering restarts after a `reset`. */
          index: number;
          delta: string;
      }
    | { type: 'notice'; message: string }
    | { type: 'reset' };

export interface CompletionStream<PromptT = unknown> extends AsyncIterable<string> {
    completion: ExecutionResponse<PromptT> | undefined;
    /**
     * Read the stream as typed parts instead of strings. A stream is read once, one way or the other. A stream without it
     * does not tell reasoning from text: read it with `readCompletionStreamParts` of `@llumiverse/core`.
     */
    parts?(): AsyncIterable<CompletionStreamPart>;
    /** Cancel provider work and release the driver lease. */
    cancel(): Promise<void>;
}

/**
 * Minimal logger interface for LLM drivers.
 * Follows pino v10 signature: supports message-only or object-first (never message-first).
 * - Message-only: logger.info("message")
 * - Object-first: logger.info({ data }, "message")
 * - PREVENTS: logger.info("message", { data }) - compile error (objects not allowed in ...args)
 *
 * Additional args must be primitives (string | number | boolean) for string interpolation.
 */
export interface Logger {
    debug(msg: string, ...args: (string | number | boolean)[]): void;
    debug<T>(obj: T, msg?: T extends string ? never : string, ...args: (string | number | boolean)[]): void;
    info(msg: string, ...args: (string | number | boolean)[]): void;
    info<T>(obj: T, msg?: T extends string ? never : string, ...args: (string | number | boolean)[]): void;
    warn(msg: string, ...args: (string | number | boolean)[]): void;
    warn<T>(obj: T, msg?: T extends string ? never : string, ...args: (string | number | boolean)[]): void;
    error(msg: string, ...args: (string | number | boolean)[]): void;
    error<T>(obj: T, msg?: T extends string ? never : string, ...args: (string | number | boolean)[]): void;
}

export type HttpTimeoutOptions = z.infer<typeof HttpTimeoutOptionsSchema>;

export interface DriverOptions {
    logger?: Logger | 'console';
    /**
     * Optional HTTP timeouts applied to the driver's upstream LLM-provider
     * calls. Drivers that don't make HTTP calls (e.g. the in-process test
     * driver) ignore this. See {@link HttpTimeoutOptions} for defaults.
     */
    httpTimeout?: HttpTimeoutOptions;
    /**
     * Maximum time a returned completion stream may remain unconsumed before
     * its driver lease is released. Defaults to 15 minutes. This is a bounded
     * ownership safety net, not the normal request timeout.
     */
    streamStartTimeoutMs?: number;
}

export type JSONSchemaType =
    | string //
    | number
    | boolean
    | JSONSchemaObject
    | JSONSchemaArray
    | null;

export interface JSONSchemaObject {
    [key: string]: JSONSchemaType;
}

export interface JSONSchemaArray extends Array<JSONSchemaType> {}

/**
 * Declared beside their Zod schemas in `./schemas/json-schema.js` and re-exported here so every
 * historical import path keeps working. The schemas are annotated with these interfaces, so the two
 * cannot disagree without a compile error in that file.
 */
export type { JSONSchema, JSONSchemaProperties, JSONSchemaTypeName } from './schemas/json-schema.js';

export type PromptFormatter<T = unknown> = (messages: PromptSegment[], schema?: JSONSchema) => T;

//Options are split into PromptOptions, ModelOptions and ExecutionOptions.
//ExecutionOptions are most often used within llumiverse as they are the most complete.
//The base types are useful for external code that needs to interact with llumiverse.
export interface PromptOptions {
    model: string;
    /**
     * A custom formatter to use for format the final model prompt from the input prompt segments.
     * If no one is specified the driver will choose a formatter compatible with the target model
     */
    format?: PromptFormatter;
    result_schema?: JSONSchema;
    /**
     * Provider-specific opt-in to put the result schema after the cached prompt
     * prefix instead of including it in native structured-output configuration.
     * The returned JSON is still validated against result_schema by Llumiverse.
     */
    prompt_cache_schema_suffix?: boolean;
}

// `format` is NOT on this type, and its absence is deliberate. It lives on `PromptOptions`, which is
// the in-process shape a driver takes; this one is PUBLISHED as an API component, and a
// `PromptFormatter` is a function — the scanner used to emit it as an object with `namedArgs` and
// `returns` that no caller could construct or send. `ExecutionOptions` below re-adds it, so the
// drivers are unaffected.
export type StatelessExecutionOptions = z.infer<typeof StatelessExecutionOptionsSchema>;

/**
 * How a driver may use a provider-side *explicit* prompt cache for one execution.
 * See {@link ExecutionOptionsBase.prompt_cache_mode}.
 */
export type PromptCacheMode = z.infer<typeof PromptCacheModeSchema>;

export type PromptCachePath = z.infer<typeof PromptCachePathSchema>;

export type PromptCacheDiagnostic = z.infer<typeof PromptCacheDiagnosticSchema>;

/** Namespace used by agent conversations that require stable Claude cache layout. */
export const AGENT_PROMPT_CACHE_KEY_PREFIX = 'agent-';

/** Stable prefixes shared by prompt generators and cached-conversation deduplication. */
export const JSON_SCHEMA_INSTRUCTION_PREFIX = 'The answer must be a JSON object using the following JSON Schema:';
export const TOOL_AWARE_JSON_SCHEMA_INSTRUCTION_PREFIX =
    'When not calling tools, the answer must be a JSON object using the following JSON Schema:';

export interface ExecutionOptionsBase extends PromptOptions {
    /**
     * If set to true the original response from the target LLM will be included in the response under the original_response field.
     * This is useful for debugging and for some advanced use cases.
     * It is ignored on streaming requests
     */
    include_original_response?: boolean;
    model_options?: ModelOptions;

    /**
     * Stable identity for prompt caching. Providers with cache routing keys receive the value directly;
     * providers with cache breakpoints use its presence to cache the stable prefix before the final dynamic block.
     * Providers with fully implicit caching still require an identical prompt prefix.
     */
    prompt_cache_key?: string;

    /**
     * Controls provider-side *explicit* caches — cache resources the driver creates and reuses
     * (e.g. Vertex `cachedContents`), as opposed to breakpoints or implicit prefix matching.
     *
     * - `auto` (default): a provider that has an explicit cache API caches the static prefix
     *   whenever `prompt_cache_key` is set. Without a key nothing is created.
     * - `off`: never create or use a provider-side cache resource for this execution. Implicit
     *   caching and cache breakpoints are unaffected, and the provider payload is unchanged.
     * - `required`: use an explicit cache like `auto`, but surface preparation failures instead of
     *   silently sending the request without it. Intended for diagnostics and validation.
     */
    prompt_cache_mode?: PromptCacheMode;

    /**
     * Lifetime, in seconds, of a provider-side cache resource created for this execution.
     * Defaults to 1800 (30 minutes). Ignored by providers without an explicit cache API.
     */
    prompt_cache_ttl_seconds?: number;

    /**
     * Per-call HTTP timeouts for upstream LLM-provider calls. These override
     * the driver's default `DriverOptions.httpTimeout` for this execution only.
     */
    httpTimeout?: HttpTimeoutOptions;

    /**
     * @deprecated This is deprecated. Use CompletionResult.type information instead.
     */
    output_modality?: Modalities;
}

export interface ExecutionOptions extends ExecutionOptionsBase {
    /**
     * Whether the provider may keep the request and its response, to read them back later. Only the Responses API takes
     * it (as `store`), where providers keep them by default. `false` opts out, even against an `extra_body`.
     * It does not change what a provider keeps for other reasons, such as monitoring for abuse.
     */
    store_response?: boolean;
    /**
     * Provider output prefix for generated media. This is prepared internally and is intentionally
     * absent from StatelessExecutionOptions so API callers cannot select an arbitrary bucket.
     * Gemini Omni video requires it. Gemini image models write their images under it when it is set, and
     * return them inline when it is not.
     */
    output_storage_uri?: string;
    /** Runtime-only sink. Must consume the complete file and return a durable object URI before resolving. */
    store_audio?: (
        stream: ReadableStream<Uint8Array>,
        metadata: Omit<AudioResult, 'type' | 'value'>,
        signal?: AbortSignal,
    ) => Promise<string>;
    /**
     * Available tools for the request
     */
    tools?: ToolDefinition[];
    /**
     * Tools the caller may offer later in the conversation (for example the tools a skill unlocks), declared up
     * front so that offering one later does not change the cached prompt prefix. They stay uncallable until a
     * later request lists them in `tools`, whose definition must then be the same to keep the cache.
     *
     * Claude on platforms that change tools by reference (Amazon Bedrock, Vertex AI, Microsoft Foundry): the
     * first request that declares the conversation's tools sends these after `tools` with `defer_loading: true`;
     * later requests replay that declaration from the conversation and ignore this option. Ignored elsewhere.
     */
    standby_tools?: ToolDefinition[];
    /**
     * This is an opaque structure that provides a conversation context
     * Each driver implementation will return a conversation property in the execution response
     * that can be passed here to restore the context when a new prompt is sent to the model.
     */
    conversation?: unknown | null;
    /**
     * Labels for billing attribution and cost tracking.
     * Passed through to provider APIs that support request-level labels (e.g. Vertex AI).
     * Keys and values must be lowercase, max 64 characters, containing only letters, numbers, underscores, and dashes.
     */
    labels?: Record<string, string>;
    /**
     * Number of turns to keep images in conversation history before stripping them.
     * - 0 (default): Strip images immediately after each turn
     * - 1: Keep images for current turn only, strip in next turn
     * - N: Keep images for N turns before stripping
     * - undefined: Same as 0, strip immediately
     *
     * Images are stripped to prevent JSON.stringify corruption (Uint8Array) and reduce storage bloat (base64).
     */
    stripImagesAfterTurns?: number;

    /**
     * Maximum tokens to keep for text content in tool results.
     * Text exceeding this limit will be truncated with a "[Content truncated...]" marker.
     * - undefined/0: No text truncation (default)
     * - N > 0: Truncate text to approximately N tokens (using ~4 chars/token estimate)
     */
    stripTextMaxTokens?: number;

    /**
     * Number of turns to keep heartbeat messages before stripping.
     * - 0: Strip immediately
     * - 1 (default): Keep for 1 turn then strip
     * - undefined: Same as 1, strip after 1 turn
     */
    stripHeartbeatsAfterTurns?: number;

    /**
     * Server-side compaction of a long conversation. Once the request's input reaches the trigger, the provider
     * summarizes the earlier turns into an opaque compaction block, and the returned `conversation` keeps only that
     * block and what follows it. Supported by Claude (Messages API) and the OpenAI Responses API.
     * - undefined (default): no compaction
     * - `{}`: compaction with the provider's own trigger and summarization prompt
     */
    compaction?: ConversationCompactionOptions;
    /**
     * Compact the conversation now instead of answering it (on-demand compaction).
     *
     * The provider summarizes `conversation` plus the prompt, and the returned `conversation` holds only what replaces
     * them: Claude's compaction block, or the OpenAI Responses API's compacted items. Continue from that conversation.
     * `finish_reason` is `compaction`, and Claude's `result` is the summary text (OpenAI's summary is encrypted).
     * Takes precedence over `compaction`, which providers do not accept on the same request.
     */
    compact_conversation?: CompactConversationOptions;
    /**
     * Keep the conversation on the provider between requests (Claude message threads, beta), so a request sends only
     * the turns added since the previous response. This means fewer request bytes and a lower time to first token;
     * pricing and rate limits are unchanged, and the model still reads the whole conversation.
     *
     * The returned `conversation` stays complete and remains the source of truth: when the provider no longer holds
     * the thread (it expires after a few idle minutes) or rejects it, the full conversation is sent instead. Threads
     * are not eligible for zero data retention. Ignored by providers and models without threads, and on requests with
     * `compaction` or `compact_conversation`, which cannot be combined with a thread.
     * - undefined / false (default): every request sends the full conversation
     */
    message_thread?: boolean;
}

/** On-demand conversation compaction. Omitted fields leave the provider's defaults in place. */
export interface CompactConversationOptions {
    /**
     * Summarization prompt that replaces the provider's own. Claude only: the OpenAI Responses API has no
     * equivalent, so the OpenAI drivers leave it out and log a warning.
     */
    instructions?: string;
}

/** Server-side conversation compaction. Omitted fields leave the provider's defaults in place. */
export interface ConversationCompactionOptions {
    /** Input tokens at which the provider compacts the conversation (Claude's default is 150,000). */
    trigger_tokens?: number;
    /**
     * Summarization prompt that replaces the provider's own. Claude only: the OpenAI Responses API has no
     * equivalent, so the OpenAI drivers leave it out and log a warning.
     */
    instructions?: string;
}

//Common names to share between different models
export enum SharedOptions {
    //Text
    max_tokens = 'max_tokens',
    temperature = 'temperature',
    top_p = 'top_p',
    top_k = 'top_k',
    presence_penalty = 'presence_penalty',
    frequency_penalty = 'frequency_penalty',
    stop_sequence = 'stop_sequence',
    effort = 'effort',
    reasoning_context = 'reasoning_context',

    //Image
    seed = 'seed',
    number_of_images = 'number_of_images',
}

export enum OptionType {
    numeric = 'numeric',
    enum = 'enum',
    boolean = 'boolean',
    string_list = 'string_list',
    numeric_list = 'numeric_list',
    json_object = 'json_object',
}

// Derived from the schema, like the option types that use it. Restating the seven values here made
// this the one member of the `ModelOptions` closure still written twice: the schema is what the
// OpenAPI component and the AJV validator come from, so a value added to one and not the other
// would type-check on both sides and disagree at runtime.
export type ReasoningEffort = z.infer<typeof ReasoningEffortSchema>;

// ============== Model Options ===============

// Derived from the schema, which is the single definition of the union — the OpenAPI component, the
// AJV validator and this type are all it. The per-driver unions above (`VertexAIOptions`,
// `BedrockOptions`, …) are groupings over the same schema-derived members and add no shape of their
// own.
//
// No `@discriminator` tag: the scanner short-circuits this alias to the published `ModelOptions`
// component rather than deriving it. Its optional family IDs deliberately use anyOf,
// since untagged options may satisfy more than one provider schema.
export type ModelOptions = z.infer<typeof ModelOptionsSchema>;

// ============== Option Info ===============

export interface ModelOptionsInfo {
    options: ModelOptionInfoItem[];
    // Adding a factory ID requires registering its schema in ModelOptionsSchema first.
    _option_id: NonNullable<ModelOptions['_option_id']>;
}

export type ModelOptionInfoItem =
    | NumericOptionInfo
    | EnumOptionInfo
    | BooleanOptionInfo
    | StringListOptionInfo
    | NumericListOptionInfo
    | JSONObjectOptionInfo;
interface OptionInfoPrototype {
    type: OptionType;
    name: string;
    description?: string;

    //If this is true, whether other options apply is dependent on this option
    //Therefore, if this option is changed, the set of available options should be refreshed.
    refresh?: boolean;
}

export interface NumericOptionInfo extends OptionInfoPrototype {
    type: OptionType.numeric;
    value?: number;
    min?: number;
    max?: number;
    step?: number;
    integer?: boolean;
    default?: number;
}

export interface EnumOptionInfo extends OptionInfoPrototype {
    type: OptionType.enum;
    value?: string;
    enum: Record<string, string>;
    default?: string;
}

export interface BooleanOptionInfo extends OptionInfoPrototype {
    type: OptionType.boolean;
    value?: boolean;
    default?: boolean;
}

export interface StringListOptionInfo extends OptionInfoPrototype {
    type: OptionType.string_list;
    value?: string[];
    default?: string[];
}

export interface NumericListOptionInfo extends OptionInfoPrototype {
    type: OptionType.numeric_list;
    value?: number[];
    default?: number[];
}

export interface JSONObjectOptionInfo extends OptionInfoPrototype {
    type: OptionType.json_object;
    value?: JSONObject;
    default?: JSONObject;
}

// ============== Prompts ===============
export enum PromptRole {
    safety = 'safety',
    system = 'system',
    user = 'user',
    assistant = 'assistant',
    negative = 'negative',
    /**
     * A mask image for image editing. On Gemini models with binary mask editing (Nano Banana 3 and later) the mask
     * applies to the first image of the user message, white marking the area to edit; further images are references.
     * The provider takes one PNG mask per message, with the exact pixel size of a fully opaque base image of about
     * 512x512 to 2K; the result keeps that size, and an output size of 4K or 8K is rejected.
     * https://docs.cloud.google.com/gemini/platform/models/capabilities/mask-edit-images
     */
    mask = 'mask',
    /**
     * Used to send the response of a tool
     */
    tool = 'tool',
}

export interface PromptSegment {
    role: PromptRole;
    content: string;
    /**
     * The tool use id if the segment is a tool response
     */
    tool_use_id?: string;
    /**
     * Structured tool calls requested by the assistant in this segment (used when replaying
     * stateless multi-turn tool histories across providers).
     */
    tool_use?: ToolUse<unknown>[];
    /**
     * Gemini thinking models require thought_signature to be passed back with tool results.
     * This should be copied from the ToolUse.thought_signature when sending tool responses.
     */
    thought_signature?: string;
    files?: DataSource[];
}

export type ExecutionTokenUsage = z.infer<typeof ExecutionTokenUsageSchema>;
/** Usage billed apart from the main model: hosted tools and auxiliary models. */
export type ToolUsage = z.infer<typeof ToolUsageSchema>;
export type ToolTokenUsage = z.infer<typeof ToolTokenUsageSchema>;

/**
 * @deprecated This is deprecated. Use CompletionResult.type information instead.
 */
export enum Modalities {
    text = 'text',
    image = 'image',
}

/**
 * Represents the output and input modalities a model can support
 */
export interface ModelModalities {
    text?: boolean;
    image?: boolean;
    video?: boolean;
    audio?: boolean;
    embed?: boolean; //Only for output
}

export interface ModelCapabilities {
    input: ModelModalities;
    output: ModelModalities;
    tool_support?: boolean; //if the model supports tool use
    tool_support_streaming?: boolean; //if the model supports tool use with streaming
}

// ============== AI MODEL ==============

// Inferred from `./schemas/model.js`. The type parameter it used to carry (`AIModel<ProviderKeys =
// string>`, narrowing `provider`) is gone: every instantiation in and out of this repo passed
// `string`, which is what the published component has always said, and a canonical alias cannot
// carry one. `AIModel` becomes `AIModel`.
export type AIModel = z.infer<typeof AIModelSchema>;
export type AvailableAIModel = z.infer<typeof AvailableAIModelSchema>;

export enum AIModelStatus {
    Available = 'available',
    Pending = 'pending',
    Stopped = 'stopped',
    Unavailable = 'unavailable',
    Unknown = 'unknown',
    Legacy = 'legacy',
}

// The query `GET /environments/:envId/models` takes, inferred from `./schemas/model.js`. It reaches
// the document as four expanded query parameters rather than as a component body, which is why no
// `ModelSearchPayload` schema appears there.
export type ModelSearchPayload = z.infer<typeof ModelSearchPayloadSchema>;

export enum ModelType {
    Classifier = 'classifier',
    Regressor = 'regressor',
    Clustering = 'clustering',
    AnomalyDetection = 'anomaly-detection',
    TimeSeries = 'time-series',
    Text = 'text',
    Image = 'image',
    Audio = 'audio',
    Video = 'video',
    Embedding = 'embedding',
    Chat = 'chat',
    Code = 'code',
    NLP = 'nlp',
    MultiModal = 'multi-modal',
    Test = 'test',
    Other = 'other',
    Unknown = 'unknown',
}

// ============== training =====================

/** Shared across copies of this package, so the guard holds when more than one is loaded. */
const DATA_SOURCE_ERROR_BRAND = Symbol.for('llumiverse.DataSourceError');

export interface DataSourceErrorOptions {
    /**
     * Whether reading the source again can succeed: true for a transient failure of the content host,
     * false for content that is missing or refused. The source decides: nothing downstream can tell.
     */
    retryable: boolean;
    /** The status the source itself answered with (for example the HTTP status of the content host). */
    status?: number;
    cause?: unknown;
}

/**
 * Thrown by a {@link DataSource} that cannot be read.
 *
 * It describes the input, not the model provider: `status` is the source's own status and is never a
 * provider response. A driver never classifies it as one. Where a driver normalizes errors, this error,
 * met directly or in a `cause` chain, becomes a `LlumiverseError` named `DataSourceError` with this
 * error's `retryable`, no `code`, and this error as `originalError`. A call that reads its inputs before
 * that (embedding inputs, a decision request) throws it as it is. `DataSourceError.find` matches both.
 */
export class DataSourceError extends Error {
    readonly [DATA_SOURCE_ERROR_BRAND] = true;

    /** Whether reading the source again can succeed. */
    readonly retryable: boolean;

    /** The source's own status. Never the status of a model provider. */
    readonly status?: number;

    constructor(message: string, options: DataSourceErrorOptions) {
        super(message, options.cause === undefined ? undefined : { cause: options.cause });
        this.name = 'DataSourceError';
        this.retryable = options.retryable;
        this.status = options.status;
    }

    /** Type guard that also recognises an instance created by another copy of this package. */
    static isDataSourceError(error: unknown): error is DataSourceError {
        return (
            typeof error === 'object' &&
            error !== null &&
            (error as { [DATA_SOURCE_ERROR_BRAND]?: unknown })[DATA_SOURCE_ERROR_BRAND] === true
        );
    }

    /**
     * The first DataSourceError in `error` and the errors it wraps (`cause`, and the `originalError` of a
     * `LlumiverseError`), if any.
     */
    static find(error: unknown): DataSourceError | undefined {
        const seen = new Set<unknown>();
        const pending = [error];
        while (pending.length > 0) {
            const current = pending.shift();
            if (typeof current !== 'object' || current === null || seen.has(current)) continue;
            if (DataSourceError.isDataSourceError(current)) return current;
            seen.add(current);
            const wrapper = current as { cause?: unknown; originalError?: unknown };
            pending.push(wrapper.cause, wrapper.originalError);
        }
        return undefined;
    }
}

/**
 * A source of prompt or training content (a file, a URL, an inline payload) that a driver reads while it
 * builds a request.
 *
 * An implementation reports a failed read by throwing a {@link DataSourceError}. Drivers then report it as a
 * failure of the input, with the retryability the source gave, and never classify it as a response of the
 * model provider.
 */
export interface DataSource {
    name: string;
    mime_type: string;
    getStream(): Promise<ReadableStream<Uint8Array | string>>;
    getURL(): Promise<string>;
    getURI(): Promise<string>;
}

export interface TrainingOptions {
    name: string; // the new model name
    model: string; // the model to train
    params?: JSONObject; // the training parameters
}

export interface TrainingPromptOptions {
    segments: PromptSegment[];
    completion: CompletionResult[];
    model: string; // the model to train
    schema?: JSONSchema; // the result schema f any
}

export enum TrainingJobStatus {
    running = 'running',
    succeeded = 'succeeded',
    failed = 'failed',
    cancelled = 'cancelled',
}

export interface TrainingJob {
    id: string; // id of the training job
    status: TrainingJobStatus; // status of the training job - depends on the implementation
    details?: string;
    model?: string; // the name of the fine tuned model which is created
}

export type JSONPrimitive = string | number | boolean | null;
export type JSONArray = JSONValue[];
export type JSONObject = { [key: string]: JSONValue };
export type JSONComposite = JSONArray | JSONObject;
export type JSONValue = JSONPrimitive | JSONComposite;
