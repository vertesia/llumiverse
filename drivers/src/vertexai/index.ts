import { AnthropicVertex } from '@anthropic-ai/vertex-sdk';
import { type Content, GoogleGenAI, type Model } from '@google/genai';
import { PredictionServiceClient, type protos, v1beta1 } from '@google-cloud/aiplatform';
import {
    type AIModel,
    type Completion,
    type CompletionResult,
    type DecisionsOptions,
    type DecisionsResult,
    type DriverCompletionStream,
    type EmbeddingsOptions,
    type EmbeddingsResult,
    type ExecutionOptions,
    getConversationMeta,
    type HttpTimeoutOptions,
    incrementConversationTurn,
    isGeminiModelVersionGte,
    isMetaMuseModel,
    isVertexOpenAIResponsesModel,
    LlumiverseError,
    type LlumiverseErrorContext,
    type ModelSearchPayload,
    type PromptSegment,
    Providers,
    setConversationMeta,
    stripBase64ImagesFromConversation,
    stripHeartbeatsFromConversation,
    type ToolUse,
    truncateLargeTextInConversation,
    unwrapConversationArray,
} from '@llumiverse/core';
import { AbstractDriver } from '@llumiverse/core/driver';
import { runWithDriverHttpAgent } from '@llumiverse/core/http-agent';
import { type FETCH_FN, FetchClient } from '@vertesia/api-fetch-client';
import { type AuthClient, GoogleAuth } from 'google-auth-library';
import OpenAI from 'openai';
import { OpenAIError } from 'openai/error';
import { type GoogleClient, vertex } from 'openai/providers/vertex';
import {
    buildOpenAIChatCompletionsStreamingConversation,
    type OpenAIChatCompletionsPrompt,
} from '../openai/openai_chat_completions.js';
import { formatOpenAIDebugPrompt } from '../openai/openai_format.js';
import {
    type ClaudePrompt,
    claudeHeartbeatKeepTurns,
    findClaudeActiveTurnStart,
    formatClaudeDebugPrompt,
    isClaudePromptCacheEnabled,
} from '../shared/claude-messages.js';
import { resolveModelListingMetadata } from '../shared/model-listing.js';
import {
    buildGeminiDecisionRequest,
    fromGeminiDecision,
    GEMINI_DECISIONS_REGION,
    unsupportedDecisionLocation,
} from './decisions.js';
import { generateVertexAiEmbeddings } from './embeddings/embed.js';

export * from './embeddings/batch.js';

import { selectVertexListingRegions } from './listing-regions.js';
import { getListedVertexMistralModels } from './mistral-models.js';
import { NON_GLOBAL_ANTHROPIC_MODELS, resolveAnthropicVertexRegion } from './models/claude.js';
import { formatGeminiDebugPrompt, geminiActiveTurn, isGeminiWithoutRegionalEndpoints } from './models/gemini.js';
import { type GeminiContextCacheCoordinationKey, GeminiContextCacheManager } from './models/gemini-context-cache.js';
import { formatImagenDebugPrompt, ImagenModelDefinition, type ImagenPrompt } from './models/imagen.js';
import { GEMINI_OMNI_VIDEO_MODELS, isGeminiOmniVideoModel, type OmniVideoPrompt } from './models/omni-video.js';
import type { VertexAIResponsesPrompt } from './models/openai_responses.js';
import { getModelDefinition, trimModelName } from './models.js';
import { getListedVertexOpenMaaSModels } from './open-maas-models.js';

export type {
    GeminiContextCacheCoordinationKey,
    GeminiContextCacheCoordinator,
    GeminiContextCacheEntry,
} from './models/gemini-context-cache.js';

import type { VertexAIDriverOptions } from '../driver-options.js';
import { CLAUDE_VERTEX_API_VERSION, claudeApiVersionHeaders } from '../shared/claude-api-version.js';

export type { VertexAIDriverOptions } from '../driver-options.js';

export interface GenerateContentPrompt {
    contents: Content[];
    system?: Content;
}
type ClaudeStreamingPrompt = { messages: unknown[]; system?: unknown[] };
type ConversationWrapper = { messages?: unknown[]; system?: unknown[] };

function isClaudePrompt(prompt: VertexAIPrompt): prompt is ClaudePrompt {
    return (
        'messages' in prompt &&
        ('system' in prompt || prompt.messages.some((message) => Array.isArray(message.content)))
    );
}

function isClaudeStreamingPrompt(prompt: unknown): prompt is ClaudeStreamingPrompt {
    return (
        prompt !== null &&
        typeof prompt === 'object' &&
        'messages' in prompt &&
        Array.isArray((prompt as ConversationWrapper).messages)
    );
}

//General Prompt type for VertexAI
export type VertexAIPrompt =
    | ImagenPrompt
    | OmniVideoPrompt
    | GenerateContentPrompt
    | ClaudePrompt
    | OpenAIChatCompletionsPrompt
    | VertexAIResponsesPrompt;

export { trimModelName };

export class VertexAIDriver extends AbstractDriver<VertexAIDriverOptions, VertexAIPrompt> {
    static readonly PROVIDER = Providers.vertexai;
    provider = VertexAIDriver.PROVIDER;

    aiplatform: v1beta1.ModelServiceClient | undefined;
    /** One client per Vertex location, since Claude generations are served from different endpoint types. */
    private anthropicClients: Map<string, AnthropicVertex> = new Map();
    fetchClient: FetchClient | undefined;
    private regionOverrideClients: Map<string, FetchClient> = new Map();
    /** OpenAI SDK clients by API root, for Vertex's OpenAI-compatible and publisher endpoints. */
    private vertexOpenAIClients: Map<string, OpenAI> = new Map();
    /** The message of the last Google auth failure behind an OpenAI SDK request; cleared by a success. */
    private lastOpenAIAuthFailure: string | undefined;
    googleGenAI: GoogleGenAI | undefined;
    googleGenAIRegion: string | undefined;
    googleGenAIServiceTier: string | undefined;
    private decisionsClient: GoogleGenAI | undefined;
    modelGarden: v1beta1.ModelGardenServiceClient | undefined;
    imagenClient: PredictionServiceClient | undefined;
    predictionClient: PredictionServiceClient | undefined;

    googleAuth: GoogleAuth<AuthClient>;
    private authClientPromise: Promise<AuthClient> | undefined;
    private geminiContextCacheManager: GeminiContextCacheManager | undefined;

    constructor(options: VertexAIDriverOptions) {
        super(options);

        this.aiplatform = undefined;
        this.fetchClient = undefined;
        this.googleGenAI = undefined;
        this.googleGenAIRegion = undefined;
        this.googleGenAIServiceTier = undefined;
        this.modelGarden = undefined;
        this.imagenClient = undefined;
        this.predictionClient = undefined;

        this.googleAuth = new GoogleAuth(options.googleAuthOptions);
        this.authClientPromise = undefined;
        this.geminiContextCacheManager = undefined;
    }

    /**
     * Local memo and optional host-supplied fleet coordinator for Vertex `cachedContents`, used by
     * the Gemini execution path to find-or-create the cache for an execution's `prompt_cache_key`.
     * Returns `undefined` when the driver-level kill switch is off, which keeps the Gemini payload
     * exactly as it is built today.
     *
     * Llumiverse does not depend on a coordination backend. Studio injects its Redis adapter through
     * the driver options; standalone consumers retain process-local singleflight and Vertex-list
     * recovery.
     */
    public getGeminiContextCacheManager(): GeminiContextCacheManager | undefined {
        if (this.options.geminiContextCache === false) return undefined;
        if (!this.geminiContextCacheManager) {
            this.geminiContextCacheManager = new GeminiContextCacheManager({
                ttlSeconds: this.options.geminiContextCacheTtlSeconds,
                coordinator: this.options.geminiContextCacheCoordinator,
                coordinationScope: this.options.geminiContextCacheScope,
            });
        }
        return this.geminiContextCacheManager;
    }

    public getGeminiContextCacheCoordinationKey(
        location: string,
        model: string,
        contentHash: string,
    ): GeminiContextCacheCoordinationKey {
        return {
            scope: this.options.geminiContextCacheScope,
            project: this.options.project,
            location,
            model,
            contentHash,
        };
    }

    public getVertexRegion(): string {
        return this.options.region;
    }

    /**
     * Cleanup Google Cloud clients when the driver is evicted from the cache.
     * AbstractDriver invokes this hook only after active executions finish.
     */
    protected override destroyProviderResources(): Promise<void> {
        const clients = [this.aiplatform, this.modelGarden, this.imagenClient, this.predictionClient];
        // Dropping the registry only forfeits reuse: the cachedContents resources it names live
        // server-side and expire on their own TTL.
        this.geminiContextCacheManager = undefined;
        this.aiplatform = undefined;
        this.modelGarden = undefined;
        this.imagenClient = undefined;
        this.predictionClient = undefined;
        return Promise.allSettled(clients.map((client) => client?.close())).then((results) => {
            for (const result of results) {
                if (result.status === 'rejected') {
                    this.logger.warn({ error: result.reason }, 'Failed to close Vertex AI client');
                }
            }
        });
    }

    protected override runInHttpContext<T>(operation: () => T): T {
        // GoogleGenAI now receives the driver fetch, but other Google clients the driver uses (such as auth token
        // requests) still go through global fetch, so keep the scoped global dispatcher for them.
        return runWithDriverHttpAgent(this.getHttpAgent(), operation);
    }

    private async getAuthClient(): Promise<AuthClient> {
        if (!this.authClientPromise) {
            this.authClientPromise = this.googleAuth.getClient();
        }
        return this.authClientPromise;
    }

    private getGoogleGenAIHttpOptions(serviceTier?: string, httpTimeout?: HttpTimeoutOptions) {
        return {
            // Pinned because @google/genai 3 lets GOOGLE_GENAI_API_VERSION change the default for Vertex clients too.
            // Gemini long decodes (continuation_token) work only on v1beta1, the SDK's Vertex default.
            // https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-hydrogen
            apiVersion: 'v1beta1',
            timeout: this.getDriverRequestTimeoutMs(httpTimeout),
            // Since @google/genai 2.29, the SDK replaces the undici dispatcher with one that disables header and body
            // timeouts unless a fetch is supplied. Passing the driver fetch keeps the driver's per-call timeouts.
            fetch: this.getDriverFetch(),
            ...(serviceTier && serviceTier !== 'default'
                ? {
                      headers: {
                          'X-Vertex-AI-LLM-Request-Type': 'shared',
                          'X-Vertex-AI-LLM-Shared-Request-Type': serviceTier,
                      },
                  }
                : {}),
        };
    }

    private getAnthropicVertexClientOptions(region: string, authClient: AuthClient, httpTimeout?: HttpTimeoutOptions) {
        return {
            timeout: this.getDriverRequestTimeoutMs(httpTimeout),
            region,
            projectId: this.options.project,
            authClient: authClient,
            fetch: this.getDriverFetch(),
            defaultHeaders: claudeApiVersionHeaders(CLAUDE_VERTEX_API_VERSION),
        };
    }

    public getGoogleGenAIClient(
        region: string = this.options.region,
        serviceTier?: string,
        httpTimeout?: HttpTimeoutOptions,
    ): GoogleGenAI {
        if (httpTimeout) {
            return this.buildGoogleGenAIClient(region, serviceTier, httpTimeout);
        }
        if (this.googleGenAI && this.googleGenAIRegion === region && this.googleGenAIServiceTier === serviceTier) {
            // Return existing client if region and service tier settings match
            return this.googleGenAI;
        }
        this.googleGenAI = this.buildGoogleGenAIClient(region, serviceTier);
        this.googleGenAIRegion = region;
        this.googleGenAIServiceTier = serviceTier;
        return this.googleGenAI;
    }

    /**
     * Decisions are served only at the global location. A client of its own keeps them from replacing the cached
     * regional client that `execute()` uses.
     */
    private getDecisionsClient(): GoogleGenAI {
        this.decisionsClient ??= this.buildGoogleGenAIClient(GEMINI_DECISIONS_REGION);
        return this.decisionsClient;
    }

    private buildGoogleGenAIClient(
        region: string,
        serviceTier?: string,
        httpTimeout?: HttpTimeoutOptions,
    ): GoogleGenAI {
        return new GoogleGenAI({
            project: this.options.project,
            location: region,
            vertexai: true,
            googleAuthOptions: this.options.googleAuthOptions || {
                scopes: ['https://www.googleapis.com/auth/cloud-platform'],
            },
            httpOptions: this.getGoogleGenAIHttpOptions(serviceTier, httpTimeout),
        });
    }

    public getFetchClient(region: string = this.options.region): FetchClient {
        //Lazy initialization
        if (!this.fetchClient) {
            this.fetchClient = createFetchClient({
                region: region,
                project: this.options.project,
                fetchImpl: this.getDriverFetch(),
            }).withAuthCallback(async () => {
                const token = await this.googleAuth.getAccessToken();
                return `Bearer ${token}`;
            });
        }
        return this.fetchClient;
    }

    /**
     * Get a fetch client with an overridden region. Useful when a model only exists
     * in a specific region (e.g., "global" for xAI models).
     */
    public getFetchClientForRegion(region: string, apiVersion = 'v1', endpointRegion?: string): FetchClient {
        const cacheKey = `${region}:${endpointRegion ?? region}:${apiVersion}:${this.options.project}`;
        let client = this.regionOverrideClients.get(cacheKey);
        if (!client) {
            client = createFetchClient({
                region: region,
                project: this.options.project,
                apiVersion,
                endpointRegion,
                fetchImpl: this.getDriverFetch(),
            }).withAuthCallback(async () => {
                const token = await this.googleAuth.getAccessToken();
                return `Bearer ${token}`;
            });
            this.regionOverrideClients.set(cacheKey, client);
        }
        return client;
    }

    /**
     * The driver's Google credentials for the SDK's Vertex provider. The provider replaces an auth failure with a
     * generic error and leaves out its cause, which can carry credential material, so this keeps the failure's message
     * (never the error itself) for `formatLlumiverseError` to report.
     */
    private openAIAuthCredentials(): GoogleClient {
        return {
            getRequestHeaders: async (url) => {
                try {
                    const headers = await this.googleAuth.getRequestHeaders(url);
                    this.lastOpenAIAuthFailure = undefined;
                    return headers;
                } catch (error) {
                    this.lastOpenAIAuthFailure = (error instanceof Error ? error.message : String(error)).slice(0, 500);
                    throw error;
                }
            },
        };
    }

    /** One OpenAI SDK client per Vertex API root, authenticated by the SDK's Vertex provider. */
    private getVertexOpenAIClient(baseURL: string): OpenAI {
        let client = this.vertexOpenAIClients.get(baseURL);
        if (!client) {
            // The provider authenticates every attempt with the driver's Google credentials, and keeps the SDK from
            // reading OpenAI settings such as `OPENAI_ORG_ID` from the environment and sending them to Google.
            client = new OpenAI({
                provider: vertex({ baseURL, credentials: this.openAIAuthCredentials() }),
                fetch: this.getDriverFetch(),
                maxRetries: 0,
                timeout: this.getDriverRequestTimeoutMs(),
            });
            this.vertexOpenAIClients.set(baseURL, client);
        }
        return client;
    }

    /**
     * The OpenAI SDK client for a Vertex location, rooted at `.../projects/{project}/locations/{region}` plus
     * `basePath`: `/endpoints/openapi` for the OpenAI-compatible MaaS endpoint, nothing for publisher model paths.
     */
    public getOpenAIClientForRegion(
        region: string,
        apiVersion = 'v1',
        endpointRegion?: string,
        basePath = '/endpoints/openapi',
    ): OpenAI {
        const host = getVertexApiHost(endpointRegion ?? region);
        return this.getVertexOpenAIClient(
            `https://${host}/${apiVersion}/projects/${this.options.project}/locations/${region}${basePath}`,
        );
    }

    /** The OpenAI SDK client for a publisher's Responses API (`.../publishers/meta/v1/responses`). */
    public getResponsesClient(publisher: string, region: string): OpenAI {
        return this.getOpenAIClientForRegion(region, 'v1', undefined, `/publishers/${publisher}/v1`);
    }

    /** Per-request SDK options (signal, and the timeout of an execution-level `httpTimeout`). */
    public getRequestOptions(
        options: Pick<ExecutionOptions, 'httpTimeout'>,
        signal?: AbortSignal,
    ): { signal?: AbortSignal; timeout?: number } | undefined {
        return this.getDriverRequestOptions(options, signal);
    }

    public getRequestTimeoutMs(httpTimeout?: HttpTimeoutOptions): number {
        return this.getDriverRequestTimeoutMs(httpTimeout);
    }

    public async getAnthropicClient(
        region?: string,
        httpTimeout?: HttpTimeoutOptions,
        model?: string,
    ): Promise<AnthropicVertex> {
        const mappedRegion = resolveAnthropicVertexRegion(region, this.options.region, model);

        // Get auth client to avoid version mismatch with GoogleAuth generic types
        const authClient = await this.getAuthClient();

        if (httpTimeout) {
            return new AnthropicVertex(this.getAnthropicVertexClientOptions(mappedRegion, authClient, httpTimeout));
        }

        let client = this.anthropicClients.get(mappedRegion);
        if (!client) {
            client = new AnthropicVertex(this.getAnthropicVertexClientOptions(mappedRegion, authClient));
            this.anthropicClients.set(mappedRegion, client);
        }
        return client;
    }

    public async getAIPlatformClient(): Promise<v1beta1.ModelServiceClient> {
        //Lazy initialization
        if (!this.aiplatform) {
            const authClient = await this.getAuthClient();
            this.aiplatform = new v1beta1.ModelServiceClient({
                projectId: this.options.project,
                apiEndpoint: `${this.options.region}-${API_BASE_PATH}`,
                authClient,
            });
        }
        return this.aiplatform;
    }

    public async getModelGardenClient(): Promise<v1beta1.ModelGardenServiceClient> {
        //Lazy initialization
        if (!this.modelGarden) {
            const authClient = await this.getAuthClient();
            this.modelGarden = new v1beta1.ModelGardenServiceClient({
                projectId: this.options.project,
                apiEndpoint: `${this.options.region}-${API_BASE_PATH}`,
                authClient,
            });
        }
        return this.modelGarden;
    }

    public async getImagenClient(): Promise<PredictionServiceClient> {
        //Lazy initialization
        if (!this.imagenClient) {
            // TODO: make location configurable, fixed to us-central1 for now
            const authClient = await this.getAuthClient();
            this.imagenClient = new PredictionServiceClient({
                projectId: this.options.project,
                apiEndpoint: `us-central1-${API_BASE_PATH}`,
                authClient,
            });
        }
        return this.imagenClient;
    }

    public async getPredictionServiceClient(): Promise<PredictionServiceClient> {
        //Lazy initialization using the driver's configured region
        if (!this.predictionClient) {
            const authClient = await this.getAuthClient();
            this.predictionClient = new PredictionServiceClient({
                projectId: this.options.project,
                apiEndpoint: `${this.options.region}-${API_BASE_PATH}`,
                authClient,
            });
        }
        return this.predictionClient;
    }

    validateResult(result: Completion, options: ExecutionOptions) {
        // Optionally preprocess the result before validation
        const modelDef = getModelDefinition(options.model);
        if (typeof modelDef.preValidationProcessing === 'function') {
            const processed = modelDef.preValidationProcessing(result, options);
            result = processed.result;
            options = processed.options;
        }

        super.validateResult(result, options);
    }

    protected canStream(options: ExecutionOptions): Promise<boolean> {
        if (this.isImageModel(options.model)) {
            return Promise.resolve(false);
        }
        return Promise.resolve(getModelDefinition(options.model).model.can_stream === true);
    }

    protected isImageModel(model: string): boolean {
        return model.includes('imagen');
    }

    public createPrompt(segments: PromptSegment[], options: ExecutionOptions): Promise<VertexAIPrompt> {
        if (this.isImageModel(options.model)) {
            return new ImagenModelDefinition(options.model).createPrompt(this, segments, options);
        }
        return getModelDefinition(options.model).createPrompt(this, segments, options);
    }

    public formatDebugPrompt(prompt: VertexAIPrompt): VertexAIPrompt {
        if (Array.isArray(prompt)) {
            return formatOpenAIDebugPrompt(prompt);
        }
        if (isClaudePrompt(prompt)) {
            return formatClaudeDebugPrompt(prompt);
        }
        if ('contents' in prompt) {
            return formatGeminiDebugPrompt(prompt);
        }
        if ('messages' in prompt) {
            return prompt;
        }
        if ('text' in prompt && 'media' in prompt) {
            return prompt;
        }
        return formatImagenDebugPrompt(prompt);
    }

    async requestTextCompletion(
        prompt: VertexAIPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        return getModelDefinition(options.model).requestTextCompletion(this, prompt, options, signal);
    }
    async requestTextCompletionStream(
        prompt: VertexAIPrompt,
        options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<DriverCompletionStream> {
        return getModelDefinition(options.model).requestTextCompletionStream(this, prompt, options, signal);
    }

    /**
     * Build conversation context after streaming completion.
     * Reconstructs the assistant message from accumulated results and applies stripping.
     * Handles both Gemini (Content[]) and Claude (ClaudePrompt) formats.
     */
    buildStreamingConversation(
        prompt: VertexAIPrompt,
        result: unknown[],
        toolUse: unknown[] | undefined,
        options: ExecutionOptions,
    ): Content[] | unknown | undefined {
        // Handle OpenAI Chat Completions prompts (xAI Grok, Meta Llama via Vertex AI MaaS)
        // IMPORTANT: check this BEFORE the Claude check — both have a `messages` array
        if ('_is_openai_chat_completions' in prompt && prompt._is_openai_chat_completions) {
            return buildOpenAIChatCompletionsStreamingConversation(
                prompt as unknown as OpenAIChatCompletionsPrompt,
                result,
                toolUse,
                options,
            );
        }

        // Handle Claude-style prompts (has 'messages' array)
        if (isClaudeStreamingPrompt(prompt)) {
            return this.buildClaudeStreamingConversation(prompt, result, toolUse, options);
        }

        // Only handle Gemini-style prompts with contents array
        if (!('contents' in prompt) || !Array.isArray(prompt.contents)) {
            return undefined;
        }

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

        // Build parts array for assistant message
        const parts: unknown[] = [];
        if (textContent) {
            parts.push({ text: textContent });
        }
        // Add function calls if present (Gemini format)
        if (toolUse && toolUse.length > 0) {
            for (const tool of toolUse as ToolUse<unknown>[]) {
                const functionCallPart: Record<string, unknown> = {
                    functionCall: {
                        // The tool-use id is the call id, so a later tool result can find this call.
                        id: tool.id,
                        name: tool.tool_name,
                        args: tool.tool_input,
                    },
                };
                // Include thought_signature for Gemini thinking models (2.5+/3.0+)
                // This must be preserved in the conversation for subsequent API calls
                if (tool.thought_signature) {
                    functionCallPart.thoughtSignature = tool.thought_signature;
                }
                parts.push(functionCallPart);
            }
        }

        // prompt.contents already includes the conversation history
        // (merged in requestTextCompletionStream via updateConversation),
        // so we use it directly — do NOT prepend options.conversation again.
        let conversation: Content[] = [...prompt.contents];

        // Only add assistant message if there's actual content
        // (Empty text parts can cause API errors)
        if (parts.length > 0) {
            conversation.push({
                role: 'model',
                parts: parts as Content['parts'],
            });
        }

        // Increment turn counter, from the turn the stored conversation reached
        conversation = incrementConversationTurn(
            setConversationMeta(conversation, getConversationMeta(options.conversation)),
        ) as Content[];

        // Apply stripping based on options
        const currentTurn = getConversationMeta(conversation).turnNumber;
        const stripOptions = {
            keepForTurns: options.stripImagesAfterTurns ?? Infinity,
            currentTurn,
            textMaxTokens: options.stripTextMaxTokens,
        };
        // Images stay while the model works on the latest request (see geminiActiveTurn).
        const activeTurn = geminiActiveTurn(unwrapConversationArray<Content>(conversation) ?? conversation);
        let processedConversation = stripBase64ImagesFromConversation(conversation, {
            ...stripOptions,
            preserveSubtree: (value) => activeTurn.has(value),
        });
        processedConversation = truncateLargeTextInConversation(processedConversation, stripOptions);
        processedConversation = stripHeartbeatsFromConversation(processedConversation, {
            keepForTurns: options.stripHeartbeatsAfterTurns ?? 1,
            currentTurn,
        });

        // Preserve system instruction in conversation for Gemini multi-turn support.
        // The Gemini API takes system as a separate parameter (not in contents),
        // so we must store it in the conversation wrapper to survive serialization.
        const geminiPrompt = prompt as GenerateContentPrompt;
        if (geminiPrompt.system) {
            if (typeof processedConversation === 'object' && processedConversation !== null) {
                processedConversation = {
                    ...(processedConversation as object),
                    _llumiverse_system: geminiPrompt.system,
                };
            }
        }

        return processedConversation;
    }

    /**
     * Build conversation for Claude streaming.
     * Creates assistant message with tool_use blocks in Claude's ContentBlock format.
     */
    private buildClaudeStreamingConversation(
        prompt: { messages: unknown[]; system?: unknown[] },
        result: unknown[],
        toolUse: unknown[] | undefined,
        options: ExecutionOptions,
    ): unknown {
        const completionResults = result as CompletionResult[];

        // Convert accumulated results to text content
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

        // Build Claude-style ContentBlock array for assistant message
        const content: unknown[] = [];

        // Add text block if there's text content
        if (textContent) {
            content.push({
                type: 'text',
                text: textContent,
            });
        }

        // Add tool_use blocks in Claude format
        if (toolUse && toolUse.length > 0) {
            for (const tool of toolUse as ToolUse<unknown>[]) {
                content.push({
                    type: 'tool_use',
                    id: tool.id,
                    name: tool.tool_name,
                    input: tool.tool_input ?? {},
                });
            }
        }

        // Claude's requestTextCompletionStream does NOT mutate prompt.messages
        // to include history, so we must prepend options.conversation here.
        const existingConversation = options.conversation as ConversationWrapper | undefined;
        const existingMessages = existingConversation?.messages ?? [];
        const existingSystem = existingConversation?.system ?? prompt.system;

        // Build the new messages array
        const newMessages = [...existingMessages, ...prompt.messages];

        // Only add assistant message if there's actual content
        // (Claude API rejects empty text content blocks)
        if (content.length > 0) {
            newMessages.push({
                role: 'assistant',
                content: content,
            });
        }

        // Build the new conversation in ClaudePrompt format
        const conversation = {
            messages: newMessages,
            system: existingSystem,
        };

        // Increment turn counter, from the turn the stored conversation reached
        const withTurn = incrementConversationTurn(
            setConversationMeta(conversation, getConversationMeta(options.conversation)),
        );

        // Apply stripping based on options
        const currentTurn = getConversationMeta(withTurn).turnNumber;
        const stripOptions = {
            keepForTurns: options.stripImagesAfterTurns ?? Infinity,
            currentTurn,
            // Cached Claude histories must remain byte-stable between semantic
            // checkpoints. Studio already bounds and artifact-backs model-facing
            // tool results before they reach this driver.
            textMaxTokens: isClaudePromptCacheEnabled(options) ? undefined : options.stripTextMaxTokens,
        };
        // Images stay while Claude works on the latest request, as in the Claude conversation finalizer.
        const activeTurnStart = findClaudeActiveTurnStart(withTurn as ClaudePrompt);
        const activeTurn = new Set<unknown>(activeTurnStart >= 0 ? newMessages.slice(activeTurnStart) : []);
        let processedConversation = stripBase64ImagesFromConversation(withTurn, {
            ...stripOptions,
            preserveSubtree: (value) => activeTurn.has(value),
        });
        processedConversation = truncateLargeTextInConversation(processedConversation, stripOptions);
        processedConversation = stripHeartbeatsFromConversation(processedConversation, {
            keepForTurns: claudeHeartbeatKeepTurns(options),
            currentTurn,
        });

        return processedConversation;
    }

    async requestImageGeneration(
        _prompt: ImagenPrompt,
        _options: ExecutionOptions,
        signal?: AbortSignal,
    ): Promise<Completion> {
        const splits = _options.model.split('/');
        const modelName = trimModelName(splits[splits.length - 1]);
        return new ImagenModelDefinition(modelName).requestImageGeneration(this, _prompt, _options, signal);
    }

    /**
     * Gemini decisions (`gemini-decision-*`), served at `projects/{project}/locations/global/decisions`. Sent for any model, so
     * the provider answers for models llumiverse does not know yet; `supportsDecisions()` describes the known ones.
     * Inputs the endpoint cannot carry fail before the request with a `DecisionInputNotSupported` error.
     *
     * The call runs in the location the model ID names (`locations/global/gemini-decision-2`), else the driver's
     * region, like any other call. Decisions exist only at `global`, so any other location fails before the request
     * rather than sending the input to a location the caller did not choose.
     */
    override async decide(options: DecisionsOptions, signal?: AbortSignal): Promise<DecisionsResult> {
        const splits = options.model.split('/');
        // A short ID (`locations/{location}/…`) or a full resource name (`projects/{project}/locations/{location}/…`).
        const locationIndex = splits.indexOf('locations');
        const region =
            locationIndex >= 0 && locationIndex + 1 < splits.length ? splits[locationIndex + 1] : this.options.region;
        if (region !== GEMINI_DECISIONS_REGION) throw unsupportedDecisionLocation(options.model, region);
        const request = await buildGeminiDecisionRequest(options);
        const timeoutMs = this.getDriverRequestTimeoutMs(options.httpTimeout);
        // The driver owns the deadline. The SDK skips its own timeout whenever a signal is set, so a signal is always
        // set: the caller's, joined with the deadline when there is one (a timeout of 0 disables it).
        const signals = [signal, timeoutMs > 0 ? AbortSignal.timeout(timeoutMs) : undefined].filter(
            (entry): entry is AbortSignal => entry !== undefined,
        );
        const requestSignal = signals.length > 0 ? AbortSignal.any(signals) : new AbortController().signal;
        // Per-call HTTP timeouts (connect, headers, body) apply through the scoped agent the driver fetch reads, as in
        // execute(); cancellation also destroys that agent's sockets.
        const httpScope = this.createExecutionHttpAgentScope(options, signal !== undefined);
        const abort = () => void httpScope.abort();
        if (signal?.aborted) abort();
        else signal?.addEventListener('abort', abort, { once: true });
        try {
            const response = await httpScope.run(() =>
                this.getDecisionsClient().decisions.create(request, {
                    // A retry would outlast the deadline, and a failed decision is the caller's cue to fall back.
                    retries: { strategy: 'none' },
                    fetch_options: { signal: requestSignal },
                }),
            );
            return fromGeminiDecision(response, options.questions, request.model);
        } catch (error: unknown) {
            if (LlumiverseError.isLlumiverseError(error)) throw error;
            throw this.formatLlumiverseError(error, {
                provider: this.provider,
                model: options.model,
                operation: 'execute',
            });
        } finally {
            signal?.removeEventListener('abort', abort);
            await httpScope.close();
        }
    }

    async getGenAIModelsArray(client: GoogleGenAI): Promise<Model[]> {
        const models: Model[] = [];
        const pager = await client.models.list();
        for await (const item of pager) {
            models.push(item);
        }
        return models;
    }

    async listModels(_params?: ModelSearchPayload): Promise<AIModel[]> {
        // Get clients
        const modelGarden = await this.getModelGardenClient();
        const aiplatform = await this.getAIPlatformClient();
        const globalGenAiClient = this.getGoogleGenAIClient('global');

        let models: AIModel[] = [];

        // Model Garden publisher listings for families that are reliably returned by the API.
        // Open MaaS-only families are appended from VERTEX_OPEN_MAAS_MODELS below to avoid
        // extra listPublisherModels calls for publishers whose MaaS models do not appear there.
        // Intentional allow-list: Vertex Model Garden spans endpoint contracts this driver does not implement. Future
        // versions within these known executable families flow through automatically, but do not broaden this to every
        // publisher merely because it appears in listing metadata; add a publisher only with a compatible request path.
        const publisherConfig = {
            google: {
                families: ['gemini', 'imagen'],
                excluded: [
                    'gemini-pro',
                    'gemini-ultra',
                    'imagen-product-recontext-preview',
                    'embedding',
                    'embed',
                    // Special-purpose Gemini APIs are excluded even when they advertise generateContent.
                    '-live',
                    'live-',
                    'transcribe-live',
                    '-robotics',
                    'native-audio',
                    'robotics',
                    'computer-use-preview',
                ],
                /** Additional models not in the listings, but we want to include.
                 * TODO: Remove once available in listing API. */
                additional: ['imagen-3.0-fast-generate-001', ...GEMINI_OMNI_VIDEO_MODELS],
            },
            anthropic: {
                families: ['claude'],
                excluded: [],
                additional: [],
            },
            xai: {
                families: ['grok'],
                excluded: [],
                additional: [],
            },
            meta: {
                // Only Muse is served by Meta's Responses API; Llama comes from VERTEX_OPEN_MAAS_MODELS. Open-weight
                // Muse entries are left out by isSelfDeployOnlyPublisherModel, not by name.
                families: ['muse-'],
                excluded: [],
                additional: [],
            },
            openai: {
                // GPT models served by OpenAI's Responses API, as routing defines them (isVertexOpenAIResponsesModel).
                // Model Garden lists them only for projects with access, so they appear once access is granted.
                // gpt-oss has no GPT version, and comes from VERTEX_OPEN_MAAS_MODELS.
                families: ['gpt-'],
                excluded: [],
                additional: [],
            },
        } as const;

        type Publisher = keyof typeof publisherConfig;
        const publishers: readonly Publisher[] = Object.keys(publisherConfig) as Publisher[];

        // Start all network requests in parallel
        const aiplatformPromise = aiplatform.listModels({
            parent: `projects/${this.options.project}/locations/${this.options.region}`,
        });
        const publisherPromises = publishers.map(async (publisher) => {
            const [response] = await modelGarden.listPublisherModels({
                parent: `publishers/${publisher}`,
                orderBy: 'name',
                listAllVersions: true,
            });
            return { publisher, response };
        });

        const globalGooglePromise = this.getGenAIModelsArray(globalGenAiClient);
        // Await all network requests
        const [aiplatformResult, globalGoogleResult, ...publisherResults] = await Promise.all([
            aiplatformPromise,
            globalGooglePromise,
            ...publisherPromises,
        ]);

        // OCR offerings (DeepSeek OCR and Mistral OCR) are intentionally skipped as special-purpose models.
        models = models.concat(
            getListedVertexOpenMaaSModels(this.options.region),
            getListedVertexMistralModels(this.options.region),
        );

        // Process aiplatform models, project specific models
        const [response] = aiplatformResult;
        models = models.concat(
            response.map((model) => {
                const id = model.name?.split('/').pop() ?? '';
                return {
                    id,
                    name: model.displayName ?? '',
                    provider: 'vertexai',
                    ...resolveModelListingMetadata(id, Providers.vertexai),
                };
            }),
        );

        // Process global google models from GenAI
        // Exclude embedding, retired and or unsupported models
        const excludedModels = publisherConfig.google.excluded;
        models = models.concat(
            globalGoogleResult
                .filter(
                    (model) =>
                        !excludedModels.some((excludedModel) => (model.name ?? '').includes(excludedModel)) &&
                        isExecutableGoogleModel(model),
                )
                .map((model) => {
                    const modelMetadata = resolveModelListingMetadata(model.name ?? '', Providers.vertexai);
                    return {
                        id: `locations/global/${model.name}`,
                        name: `Global ${model.name?.split('/').pop()}`,
                        provider: 'vertexai',
                        owner: 'google',
                        ...modelMetadata,
                    };
                }),
        );

        // Process publisher models
        for (const result of publisherResults) {
            const { publisher, response } = result as {
                publisher: string;
                response: protos.google.cloud.aiplatform.v1beta1.IPublisherModel[];
            };
            const config = publisherConfig[publisher as Publisher];
            const modelFamily = config.families;
            const excludedModels = config.excluded;

            const listedPublisherModels = response.filter((model) => {
                const modelName = model.name ?? '';
                // Exclude embedding, retired and or unsupported models
                if (excludedModels.some((retiredModel) => modelName.includes(retiredModel))) {
                    return false;
                }
                if ((publisher === 'meta' || publisher === 'openai') && isSelfDeployOnlyPublisherModel(model)) {
                    return false;
                }
                // Only the OpenAI models routing sends to the Responses API; others (images, realtime) have no path.
                if (publisher === 'openai' && !isVertexOpenAIResponsesModel(modelName.split('/').pop() ?? '')) {
                    return false;
                }
                // Check if the model belongs to the supported model families
                return modelFamily.some((family) => modelName.includes(family));
            });
            models = models.concat(
                listedPublisherModels.map((model) => {
                    const rawModelId = model.name ?? '';
                    const isGlobalOnlyPublisher = isGlobalOnlyPublisherModel(publisher, rawModelId);
                    const listedModelId = isGlobalOnlyPublisher ? `locations/global/${rawModelId}` : rawModelId;
                    const modelMetadata = resolveModelListingMetadata(listedModelId, Providers.vertexai);
                    return {
                        id: listedModelId,
                        name: isGlobalOnlyPublisher
                            ? `Global ${rawModelId.split('/').pop()}`
                            : (rawModelId.split('/').pop() ?? ''),
                        provider: 'vertexai',
                        owner: publisher,
                        ...modelMetadata,
                    } satisfies AIModel;
                }),
            );

            // OpenAI GPT models are also served from the US multi-region: list it next to the global entry above.
            if (publisher === 'openai') {
                const regions = selectVertexListingRegions(VERTEX_OPENAI_RESPONSES_REGIONS, this.options.region);
                for (const model of listedPublisherModels) {
                    const modelName = model.name?.split('/').pop() ?? '';
                    for (const region of regions.filter((listingRegion) => listingRegion !== 'global')) {
                        const id = `locations/${region}/${model.name}`;
                        models.push({
                            id,
                            name: modelName,
                            provider: 'vertexai',
                            owner: publisher,
                            ...resolveModelListingMetadata(id, Providers.vertexai),
                        } satisfies AIModel);
                    }
                }
            }

            // Create global google gemini models for Gemini 2.5 and later, if missing from GenAI listing
            if (publisher === 'google') {
                const globalGeminiModels = response
                    .filter((model) => {
                        const modelName = model.name ?? '';
                        if (excludedModels.some((retiredModel) => modelName.includes(retiredModel))) {
                            return false;
                        }
                        if (modelFamily.some((family) => modelName.includes(family))) {
                            if (isGeminiModelVersionGte(modelName, '2.5')) {
                                // Check if already present
                                const shortName = modelName.split('/').pop();
                                const globalName = `Global ${shortName}`;
                                return !models.some((m) => m.name === globalName);
                            }
                            return false;
                        }
                        return false;
                    })
                    .map((model) => {
                        const modelMetadata = resolveModelListingMetadata(model.name ?? '', Providers.vertexai);
                        return {
                            id: `locations/global/${model.name}`,
                            name: `Global ${model.name?.split('/').pop()}`,
                            provider: 'vertexai',
                            owner: publisher,
                            ...modelMetadata,
                        } satisfies AIModel;
                    });

                models = models.concat(globalGeminiModels);
            }

            // Create global anthropic models for those not in NON_GLOBAL_ANTHROPIC_MODELS
            if (publisher === 'anthropic') {
                const globalAnthropicModels = response
                    .filter((model) => {
                        const modelName = model.name ?? '';
                        if (excludedModels.some((retiredModel) => modelName.includes(retiredModel))) {
                            return false;
                        }
                        if (modelFamily.some((family) => modelName.includes(family))) {
                            if (modelName.includes('claude-3-7')) {
                                return true;
                            }
                            return !NON_GLOBAL_ANTHROPIC_MODELS.some((nonGlobalModel) =>
                                modelName.includes(nonGlobalModel),
                            );
                        }
                        return false;
                    })
                    .map((model) => {
                        const modelMetadata = resolveModelListingMetadata(model.name ?? '', Providers.vertexai);
                        return {
                            id: `locations/global/${model.name}`,
                            name: `Global ${model.name?.split('/').pop()}`,
                            provider: 'vertexai',
                            owner: publisher,
                            ...modelMetadata,
                        } satisfies AIModel;
                    });

                models = models.concat(globalAnthropicModels);
            }

            // Add additional models that are not in the listing
            for (const additionalModel of publisherConfig[publisher as Publisher].additional) {
                const rawModelId = `publishers/${publisher}/models/${additionalModel}`;
                const isGlobalOnlyPublisher = isGlobalOnlyPublisherModel(publisher, rawModelId);
                const modelMetadata = resolveModelListingMetadata(additionalModel, Providers.vertexai);
                models.push({
                    id: isGlobalOnlyPublisher ? `locations/global/${rawModelId}` : rawModelId,
                    name: isGlobalOnlyPublisher ? `Global ${additionalModel}` : additionalModel,
                    provider: 'vertexai',
                    owner: publisher,
                    ...modelMetadata,
                } satisfies AIModel);
            }
        }

        //Remove duplicates
        const uniqueModels = Array.from(new Set(models.map((a) => a.id)))
            .map((id) => {
                return models.find((a) => a.id === id) ?? ({} as AIModel);
            })
            .sort((a, b) => a.id.localeCompare(b.id));

        return uniqueModels;
    }

    validateConnection(): Promise<boolean> {
        throw new Error('Method not implemented.');
    }

    async generateEmbeddings(options: EmbeddingsOptions): Promise<EmbeddingsResult> {
        return generateVertexAiEmbeddings(this, options);
    }

    /**
     * Format VertexAI errors by routing to model-specific error handlers.
     * Each model definition (Gemini, Claude, Llama) can provide custom error parsing
     * based on their specific SDK error structures.
     *
     * @param error - The error from the VertexAI/model SDK
     * @param context - Context about where the error occurred
     * @returns A standardized LlumiverseError
     */
    public formatLlumiverseError(error: unknown, context: LlumiverseErrorContext): LlumiverseError {
        // The SDK's Vertex provider reports every auth failure with one generic message; add the cause it left out,
        // which also decides retryability (an `invalid_grant` is never retried).
        const authFailure = this.lastOpenAIAuthFailure;
        if (authFailure && error instanceof OpenAIError && error.message.startsWith('Vertex authentication failed')) {
            const message = `Vertex authentication failed: ${authFailure}`;
            return new LlumiverseError(
                `[${this.provider}] ${message}`,
                this.isRetryableError(undefined, message),
                context,
                error,
                undefined,
                error.name,
            );
        }

        // Get the model definition for this request
        const modelDef = getModelDefinition(context.model);
        let formatted: LlumiverseError | undefined;

        // If the model definition provides custom error handling, use it
        if (modelDef.formatLlumiverseError) {
            try {
                formatted = modelDef.formatLlumiverseError(this, error, context);
            } catch {
                // If model-specific handler throws, fall through to default handling
                // This allows model handlers to explicitly opt out for certain errors
            }
        }

        // Fall back to default AbstractDriver error handling
        formatted ??= super.formatLlumiverseError(error, context);
        if (formatted.code === 403 && /storage\.(objects|buckets)\.|cloud storage|gs:\/\//i.test(formatted.message)) {
            formatted.message +=
                ' Ask your project administrator to verify bucket permissions for the Vertex AI service agent' +
                ' or configured storage principal.';
        }
        return formatted;
    }
}

/**
 * Whether Model Garden offers this publisher model only for deployment to the caller's own endpoint (open weights,
 * such as `muse-glimmer` and `muse-spark-open`), rather than as an API. Those entries answer the publisher's API with
 * 404, so they are not listed. Read from the listing's own call-to-action metadata, so a later API release of the
 * same model family is still listed.
 */
function isSelfDeployOnlyPublisherModel(model: protos.google.cloud.aiplatform.v1beta1.IPublisherModel): boolean {
    const actions = model.supportedActions;
    return Boolean(actions?.deploy || actions?.multiDeployVertex);
}

/** Locations of OpenAI's Responses API on Vertex: global and the US multi-region. */
const VERTEX_OPENAI_RESPONSES_REGIONS = ['global', 'us'] as const;

/** Publisher models listed with a global location ID; a regional variant, where there is one, is listed separately. */
function isGlobalOnlyPublisherModel(publisher: string, modelId: string): boolean {
    const modelName = modelId.split('/').pop() ?? modelId;
    return (
        publisher === 'xai' ||
        (publisher === 'meta' && isMetaMuseModel(modelName)) ||
        (publisher === 'openai' && isVertexOpenAIResponsesModel(modelName)) ||
        (publisher === 'google' && (isGeminiOmniVideoModel(modelName) || isGeminiWithoutRegionalEndpoints(modelName)))
    );
}

function isExecutableGoogleModel(model: Model): boolean {
    const modelName = (model.name ?? '').toLowerCase();
    if (isGeminiOmniVideoModel(modelName.split('/').pop() ?? modelName)) return true;
    // Intentional execution-path allow-list: Vertex uses separate methods for embeddings, Live, music and video.
    // This driver currently implements generateContent and generateImages. Unknown actions are excluded only when
    // Google supplies them; absent action metadata falls back to the known-family/name policy above.
    if (!modelName.includes('gemini') && !modelName.includes('imagen')) return false;

    if (/(?:embedding|embed|live|native-audio|veo|lyria)/.test(modelName)) return false;
    if (model.supportedActions?.length) {
        const actions = model.supportedActions.map((action) => action.toLowerCase().replace(/[^a-z]/g, ''));
        return actions.some((action) => action === 'generatecontent' || action === 'generateimages');
    }

    return !/(?:embedding|embed|live|native-audio|veo|lyria)/.test(modelName);
}

//'us-central1-aiplatform.googleapis.com',
const API_BASE_PATH = 'aiplatform.googleapis.com';
/** The Vertex API hostname of a location. */
export function getVertexApiHost(region: string): string {
    if (region === 'global') return API_BASE_PATH;
    if (region === 'us') return 'aiplatform.us.rep.googleapis.com';
    if (region === 'eu') return 'aiplatform.eu.rep.googleapis.com';
    return `${region}-${API_BASE_PATH}`;
}

export function createFetchClient({
    region,
    project,
    apiEndpoint,
    apiVersion = 'v1',
    endpointRegion,
    fetchImpl,
}: {
    region: string;
    project: string;
    apiEndpoint?: string;
    apiVersion?: string;
    endpointRegion?: string;
    fetchImpl?: FETCH_FN;
}): FetchClient {
    // For the "global" region, use aiplatform.googleapis.com without any prefix.
    // The US and EU multi-regions use the dedicated aiplatform.{us,eu}.rep.googleapis.com hostnames.
    // Regional endpoints use ${region}-aiplatform.googleapis.com (e.g., us-central1-aiplatform.googleapis.com).
    const vertexBaseEndpoint = apiEndpoint ?? getVertexApiHost(endpointRegion ?? region);
    return new FetchClient(
        `https://${vertexBaseEndpoint}/${apiVersion}/projects/${project}/locations/${region}`,
        fetchImpl,
    ).withHeaders({
        'Content-Type': 'application/json',
    });
}
