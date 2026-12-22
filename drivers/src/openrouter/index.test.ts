import { Base64DataSource, type ExecutionOptions, ModelType, PromptRole, Providers } from '@llumiverse/core';
import { RequestTimeoutError } from '@openrouter/sdk/models/errors';
import { describe, expect, it, vi } from 'vitest';
import { OpenRouterDriver } from './index.js';

function setService(driver: OpenRouterDriver, service: unknown): void {
    driver.service = service as OpenRouterDriver['service'];
}

describe('OpenRouterDriver native SDK transport', () => {
    it('requires an API key', () => {
        expect(() => new OpenRouterDriver({ apiKey: '' })).toThrow('apiKey is required');
    });

    it('supplements native structured output only for GLM 5.3 and MiniMax', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const resultSchema = { type: 'object' as const, properties: { answer: { type: 'string' as const } } };
        const segments = [{ role: PromptRole.user, content: 'Answer.' }];
        const hasPromptSchema = async (model: string) => {
            const prompt = await driver.createPrompt(segments, { model, result_schema: resultSchema });
            return prompt.messages.some((message) => JSON.stringify(message).includes('<response_schema>'));
        };

        for (const model of ['z-ai/glm-5.3', 'minimax/minimax-m3', 'minimax/minimax-m2.5', 'minimax/minimax-m4']) {
            expect(await hasPromptSchema(model), model).toBe(true);
        }
        for (const model of ['x-ai/grok-4.6', 'z-ai/glm-5.4', 'openai/gpt-5.5-mini']) {
            expect(await hasPromptSchema(model), model).toBe(false);
        }
    });

    it('keeps native response_format for MiniMax alongside the prompt schema', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const resultSchema = { type: 'object' as const, properties: { answer: { type: 'string' as const } } };
        const options = { model: 'minimax/minimax-m3', result_schema: resultSchema };
        const prompt = await driver.createPrompt([{ role: PromptRole.user, content: 'Answer.' }], options);
        const send = vi.fn(async (_request: unknown, _options?: unknown) => ({
            id: 'generation-1',
            object: 'chat.completion' as const,
            created: 1,
            model: 'minimax/minimax-m3',
            systemFingerprint: null,
            choices: [
                {
                    index: 0,
                    finishReason: 'stop',
                    logprobs: null,
                    message: { role: 'assistant' as const, content: '{"answer":"blue"}' },
                },
            ],
            usage: { promptTokens: 1, completionTokens: 1, totalTokens: 2 },
        }));
        setService(driver, { chat: { send } });

        await driver.requestTextCompletion(prompt, options);

        expect(send.mock.calls[0]?.[0]).toMatchObject({ chatRequest: { responseFormat: { type: 'json_schema' } } });
    });

    it('maps chat, structured output, tools, timeout, and the native response', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const response = {
            id: 'generation-1',
            object: 'chat.completion' as const,
            created: 1,
            model: 'anthropic/claude-sonnet-5',
            serviceTier: 'priority',
            systemFingerprint: null,
            choices: [
                {
                    index: 0,
                    finishReason: 'tool_calls',
                    logprobs: null,
                    message: {
                        role: 'assistant' as const,
                        content: null,
                        reasoning: 'checking',
                        toolCalls: [
                            {
                                id: 'call_1',
                                type: 'function' as const,
                                function: { name: 'lookup', arguments: '{"city":"Paris"}' },
                            },
                        ],
                    },
                },
            ],
            usage: {
                promptTokens: 4,
                completionTokens: 3,
                totalTokens: 7,
                promptTokensDetails: { cachedTokens: 1, cacheWriteTokens: 2 },
                cost: 0.0012,
                isByok: false,
            },
        };
        const send = vi.fn(async (_request: unknown, _options?: unknown) => response);
        setService(driver, { chat: { send } });

        const completion = await driver.requestTextCompletion(
            {
                _is_openai_chat_completions: true,
                messages: [
                    {
                        role: 'user',
                        content: [
                            { type: 'text', text: 'Weather?' },
                            { type: 'image_url', image_url: { url: 'https://example.test/map.png' } },
                        ],
                    },
                ],
            },
            {
                model: response.model,
                httpTimeout: { headersTimeout: 1_200_000, bodyTimeout: 1_800_000 },
                include_original_response: true,
                model_options: {
                    _option_id: 'openrouter-text',
                    max_tokens: 64,
                    effort: 'high',
                    service_tier: 'priority',
                    provider_sort: 'throughput',
                    provider_order: ['google-vertex', 'amazon-bedrock'],
                    provider_allow_fallbacks: false,
                    tool_choice: 'required',
                    required_tool_name: 'lookup',
                    parallel_tool_calls: false,
                } as ExecutionOptions['model_options'] & {
                    required_tool_name: string;
                    parallel_tool_calls: false;
                },
                result_schema: {
                    type: 'object',
                    properties: { answer: { type: 'string' } },
                    required: ['answer'],
                },
                tools: [{ name: 'lookup', description: 'Lookup weather', input_schema: { type: 'object' } }],
            },
        );

        const [request, requestOptions] = send.mock.calls[0];
        expect(request).toMatchObject({
            chatRequest: {
                model: response.model,
                maxTokens: 64,
                reasoningEffort: 'high',
                serviceTier: 'priority',
                stream: false,
                messages: [
                    {
                        role: 'user',
                        content: [
                            { type: 'text', text: 'Weather?' },
                            { type: 'image_url', imageUrl: { url: 'https://example.test/map.png' } },
                        ],
                    },
                ],
                responseFormat: {
                    type: 'json_schema',
                    jsonSchema: expect.objectContaining({ name: 'output', strict: false }),
                },
                provider: {
                    sort: 'throughput',
                    order: ['google-vertex', 'amazon-bedrock'],
                    allowFallbacks: false,
                },
                tools: [
                    {
                        type: 'function',
                        function: expect.objectContaining({ name: 'lookup' }),
                    },
                ],
                toolChoice: { type: 'function', function: { name: 'lookup' } },
                parallelToolCalls: false,
            },
        });
        expect(requestOptions).toEqual({ timeoutMs: 1_800_000 });
        expect(completion).toMatchObject({
            finish_reason: 'tool_use',
            token_usage: {
                prompt: 4,
                prompt_new: 1,
                prompt_cached: 1,
                prompt_cache_write: 2,
                provider_cost_usd: 0.0012,
                result: 3,
                total: 7,
            },
            tool_use: [{ id: 'call_1', tool_name: 'lookup', tool_input: { city: 'Paris' } }],
            original_response: response,
        });
    });

    it('normalizes streaming reasoning, tool calls, usage, and cancellation', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const cancel = vi.fn(async () => undefined);
        const chunks = [
            {
                id: 'chunk-1',
                object: 'chat.completion.chunk' as const,
                created: 1,
                model: 'openai/gpt-5.6-sol',
                choices: [
                    {
                        index: 0,
                        finishReason: null,
                        delta: {
                            role: 'assistant' as const,
                            reasoning: 'thinking',
                            toolCalls: [
                                {
                                    index: 0,
                                    id: 'call_actual',
                                    type: 'function' as const,
                                    function: { name: 'lookup', arguments: '{"city"' },
                                },
                            ],
                        },
                    },
                ],
            },
            {
                id: 'chunk-2',
                object: 'chat.completion.chunk' as const,
                created: 1,
                model: 'openai/gpt-5.6-sol',
                choices: [
                    {
                        index: 0,
                        finishReason: 'tool_calls',
                        delta: {
                            toolCalls: [{ index: 0, function: { name: '', arguments: ':"Paris"}' } }],
                        },
                    },
                ],
                usage: { promptTokens: 2, completionTokens: 1, totalTokens: 3, cost: 0.0004, isByok: true },
            },
        ];
        const nativeStream = {
            cancel,
            async *[Symbol.asyncIterator]() {
                yield* chunks;
            },
        };
        const send = vi.fn(async (_request: unknown, _options?: unknown) => nativeStream);
        setService(driver, { chat: { send } });

        const options: ExecutionOptions = {
            model: 'openai/gpt-5.6-sol',
            result_schema: {
                type: 'object',
                properties: { answer: { type: 'string' } },
                required: ['answer'],
            },
            tools: [{ name: 'lookup', input_schema: { type: 'object' } }],
        };
        const stream = await driver.stream([{ role: PromptRole.user, content: 'Weather?' }], options);
        for await (const _chunk of stream) {
            // Consume all native chunks so the final completion and conversation are assembled.
        }

        expect(send.mock.calls[0][0]).toMatchObject({
            chatRequest: {
                stream: true,
                streamOptions: { includeUsage: true },
                messages: [{ role: 'user', content: 'Weather?' }],
                responseFormat: {
                    type: 'json_schema',
                    jsonSchema: expect.objectContaining({ name: 'output' }),
                },
            },
        });
        expect(stream.completion?.result).toContainEqual({ type: 'thoughts', value: 'thinking' });
        expect(stream.completion?.token_usage).toEqual({ prompt: 2, prompt_new: 2, result: 1, total: 3 });
        expect(stream.completion?.tool_use).toEqual([
            { id: 'call_actual', tool_name: 'lookup', tool_input: { city: 'Paris' } },
        ]);
    });

    it('keeps the billed cost reported with the final streamed usage', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const chunks = [
            {
                id: 'chunk-1',
                object: 'chat.completion.chunk' as const,
                created: 1,
                model: 'openai/gpt-5.6-sol',
                choices: [{ index: 0, finishReason: null, delta: { role: 'assistant' as const, content: 'Blue' } }],
            },
            {
                id: 'chunk-2',
                object: 'chat.completion.chunk' as const,
                created: 1,
                model: 'openai/gpt-5.6-sol',
                choices: [{ index: 0, finishReason: 'stop', delta: {} }],
                usage: {
                    promptTokens: 10,
                    completionTokens: 1,
                    totalTokens: 11,
                    promptTokensDetails: { cachedTokens: 4 },
                    cost: 0.0004,
                    isByok: false,
                },
            },
        ];
        const nativeStream = {
            cancel: vi.fn(async () => undefined),
            async *[Symbol.asyncIterator]() {
                yield* chunks;
            },
        };
        setService(driver, { chat: { send: vi.fn(async () => nativeStream) } });

        const stream = await driver.stream([{ role: PromptRole.user, content: 'Sky color?' }], {
            model: 'openai/gpt-5.6-sol',
        });
        for await (const _chunk of stream) {
            // Consume the stream so the final completion is assembled.
        }

        expect(stream.completion?.token_usage).toEqual({
            prompt: 10,
            prompt_cached: 4,
            prompt_new: 6,
            result: 1,
            total: 11,
            provider_cost_usd: 0.0004,
        });
    });

    it('maps the native model catalog and excludes dedicated inference models', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const models = [
            openRouterModel({
                id: 'future-lab/vision-chat-v1',
                name: 'Vision Chat',
                inputModalities: ['text', 'image'],
                outputModalities: ['text'],
                supportedParameters: ['tools'],
            }),
            openRouterModel({
                id: 'openai/text-embedding-3-small',
                name: 'Embedding',
                inputModalities: ['text'],
                outputModalities: ['embeddings'],
            }),
            openRouterModel({
                id: 'openai/gpt-image-1',
                name: 'Image',
                inputModalities: ['text'],
                outputModalities: ['image'],
            }),
        ];
        const list = vi.fn(async () => ({ result: { data: models } }));
        setService(driver, { models: { list } });

        await expect(driver.listModels()).resolves.toEqual([
            expect.objectContaining({
                id: 'future-lab/vision-chat-v1',
                name: 'Vision Chat',
                owner: 'future-lab',
                provider: Providers.openrouter,
                type: ModelType.Text,
                input_modalities: ['text', 'image'],
                output_modalities: ['text'],
                is_multimodal: true,
                tool_support: true,
            }),
        ]);
        expect(list).toHaveBeenCalledWith({ limit: 1_000 });
    });

    it('reports the expiration date OpenRouter lists as the retirement date', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const models = [
            openRouterModel({
                id: 'openai/gpt-5',
                name: 'GPT-5',
                inputModalities: ['text', 'image'],
                outputModalities: ['text'],
                expirationDate: '2026-12-11',
            }),
            openRouterModel({
                id: 'future-lab/chat-v2',
                name: 'Chat v2',
                inputModalities: ['text'],
                outputModalities: ['text'],
                expirationDate: null,
            }),
        ];
        setService(driver, { models: { list: vi.fn(async () => ({ result: { data: models } })) } });

        const listed = await driver.listModels();
        expect(listed.find((model) => model.id === 'openai/gpt-5')).toMatchObject({ retirement_date: '2026-12-11' });
        expect(listed.find((model) => model.id === 'future-lab/chat-v2')).not.toHaveProperty('retirement_date');
    });

    it('uses the native embeddings transport and preserves input order', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const generate = vi.fn(async () => ({
            object: 'list' as const,
            model: 'openai/text-embedding-3-small',
            data: [
                { object: 'embedding' as const, index: 1, embedding: [0.3, 0.4] },
                { object: 'embedding' as const, index: 0, embedding: [0.1, 0.2] },
                { object: 'embedding' as const, index: 2, embedding: [0.5, 0.6] },
            ],
            usage: {
                promptTokens: 5,
                totalTokens: 5,
                promptTokensDetails: { textTokens: 3, imageTokens: 2 },
            },
        }));
        setService(driver, { embeddings: { generate } });

        const result = await driver.generateEmbeddings({
            model: 'openai/text-embedding-3-small',
            dimensions: 128,
            task_type: 'query',
            inputs: [
                { type: 'text', text: 'first' },
                { type: 'text', text: 'second' },
                { type: 'image', source: new Base64DataSource('pixel.png', 'image/png', 'aW1hZ2U=') },
            ],
        });

        expect(generate).toHaveBeenCalledWith({
            requestBody: {
                model: 'openai/text-embedding-3-small',
                input: [
                    { content: [{ type: 'text', text: 'first' }] },
                    { content: [{ type: 'text', text: 'second' }] },
                    { content: [{ type: 'image_url', imageUrl: { url: 'data:image/png;base64,aW1hZ2U=' } }] },
                ],
                inputType: 'query',
                dimensions: 128,
                encodingFormat: 'float',
            },
        });
        expect(result).toEqual({
            model: 'openai/text-embedding-3-small',
            results: [
                { outputs: [{ values: [0.1, 0.2], modality: 'text' }] },
                { outputs: [{ values: [0.3, 0.4], modality: 'text' }] },
                { outputs: [{ values: [0.5, 0.6], modality: 'image' }] },
            ],
            usage: { input_tokens: 5, input_text_tokens: 3, input_image_tokens: 2 },
        });
    });

    it('forwards prompt_cache_key, sessionId, and Anthropic ephemeral cacheControl on OpenRouter requests', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const send = vi.spyOn(driver.service.chat, 'send').mockResolvedValue({
            id: 'gen-cache',
            model: 'anthropic/claude-haiku-5.5',
            choices: [{ index: 0, finishReason: 'stop', message: { role: 'assistant', content: 'ok' } }],
            usage: { promptTokens: 100, completionTokens: 5, totalTokens: 105 },
        } as never);

        await driver.requestTextCompletion(
            { messages: [{ role: 'user', content: 'hello' }] },
            { model: 'anthropic/claude-haiku-5.5', prompt_cache_key: 'agent-run-123' },
        );

        expect(send.mock.calls[0][0]).toMatchObject({
            chatRequest: {
                promptCacheKey: 'agent-run-123',
                sessionId: 'agent-run-123',
                cacheControl: { type: 'ephemeral' },
            },
        });

        // Non-Anthropic models omit cacheControl unless cache_enabled=true is explicitly set
        await driver.requestTextCompletion(
            { messages: [{ role: 'user', content: 'hello' }] },
            { model: 'qwen/qwen4-max', prompt_cache_key: 'agent-run-123' },
        );
        expect(send.mock.calls[1][0].chatRequest.cacheControl).toBeUndefined();
        expect(send.mock.calls[1][0].chatRequest.promptCacheKey).toBe('agent-run-123');

        // Explicit cache_enabled=false suppresses cacheControl even for Anthropic Claude
        await driver.requestTextCompletion(
            { messages: [{ role: 'user', content: 'hello' }] },
            {
                model: 'anthropic/claude-haiku-5.5',
                prompt_cache_key: 'agent-run-123',
                model_options: { _option_id: 'openrouter-text', cache_enabled: false },
            },
        );
        expect(send.mock.calls[2][0].chatRequest.cacheControl).toBeUndefined();

        // Explicit cache_enabled=true with cache_ttl forwards TTL on any OpenRouter model
        await driver.requestTextCompletion(
            { messages: [{ role: 'user', content: 'hello' }] },
            {
                model: 'anthropic/claude-sonnet-4.6',
                model_options: { _option_id: 'openrouter-text', cache_enabled: true, cache_ttl: '1h' },
            },
        );
        expect(send.mock.calls[3][0].chatRequest.cacheControl).toEqual({ type: 'ephemeral', ttl: '1h' });
    });

    it('preserves and replays reasoning_details across multi-turn non-streaming tool calls', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const reasoningDetails = [
            {
                type: 'reasoning.text' as const,
                text: 'Need weather lookup',
                signature: 'sig_abc123',
                index: 0,
            },
        ];
        const send = vi
            .fn()
            .mockResolvedValueOnce({
                id: 'gen-1',
                object: 'chat.completion' as const,
                created: 1,
                model: 'anthropic/claude-sonnet-4.6',
                choices: [
                    {
                        index: 0,
                        finishReason: 'tool_calls',
                        message: {
                            role: 'assistant' as const,
                            content: null,
                            reasoning: 'Need weather lookup',
                            reasoningDetails,
                            toolCalls: [
                                {
                                    id: 'call_1',
                                    type: 'function' as const,
                                    function: { name: 'lookup', arguments: '{"city":"Paris"}' },
                                },
                            ],
                        },
                    },
                ],
                usage: { promptTokens: 10, completionTokens: 5, totalTokens: 15 },
            })
            .mockResolvedValueOnce({
                id: 'gen-2',
                object: 'chat.completion' as const,
                created: 2,
                model: 'anthropic/claude-sonnet-4.6',
                choices: [
                    {
                        index: 0,
                        finishReason: 'stop',
                        message: { role: 'assistant' as const, content: 'Sunny in Paris' },
                    },
                ],
                usage: { promptTokens: 20, completionTokens: 4, totalTokens: 24 },
            });
        setService(driver, { chat: { send } });

        const tools = [{ name: 'lookup', description: 'Lookup weather', input_schema: { type: 'object' as const } }];
        const turn1 = await driver.execute([{ role: PromptRole.user, content: 'Weather?' }], {
            model: 'anthropic/claude-sonnet-4.6',
            tools,
        });
        await driver.execute([{ role: PromptRole.tool, tool_use_id: 'call_1', content: '{"temp":22}' }], {
            model: 'anthropic/claude-sonnet-4.6',
            tools,
            conversation: turn1.conversation,
        });

        const replayedAssistant = send.mock.calls[1][0].chatRequest.messages.find(
            (msg: { role: string }) => msg.role === 'assistant',
        );
        expect(replayedAssistant).toMatchObject({
            role: 'assistant',
            reasoningDetails,
        });
    });

    it('accumulates streaming reasoning_details deltas and replays them on continuation', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const chunks = [
            {
                id: 'chunk-1',
                object: 'chat.completion.chunk' as const,
                created: 1,
                model: 'anthropic/claude-sonnet-4.6',
                choices: [
                    {
                        index: 0,
                        finishReason: null,
                        delta: {
                            role: 'assistant' as const,
                            reasoning: 'Step 1. ',
                            reasoningDetails: [{ type: 'reasoning.text' as const, text: 'Step 1. ', index: 0 }],
                        },
                    },
                ],
            },
            {
                id: 'chunk-2',
                object: 'chat.completion.chunk' as const,
                created: 1,
                model: 'anthropic/claude-sonnet-4.6',
                choices: [
                    {
                        index: 0,
                        finishReason: null,
                        delta: {
                            reasoning: 'Step 2.',
                            reasoningDetails: [
                                {
                                    type: 'reasoning.text' as const,
                                    text: 'Step 2.',
                                    signature: 'sig_final',
                                    index: 0,
                                },
                                {
                                    type: 'reasoning.encrypted' as const,
                                    data: 'enc_blob_1',
                                    id: 'enc_1',
                                    index: 1,
                                },
                            ],
                            toolCalls: [
                                {
                                    index: 0,
                                    id: 'call_1',
                                    type: 'function' as const,
                                    function: { name: 'lookup', arguments: '{"city":"Paris"}' },
                                },
                            ],
                        },
                    },
                ],
            },
            {
                id: 'chunk-3',
                object: 'chat.completion.chunk' as const,
                created: 1,
                model: 'anthropic/claude-sonnet-4.6',
                choices: [{ index: 0, finishReason: 'tool_calls', delta: {} }],
                usage: { promptTokens: 10, completionTokens: 6, totalTokens: 16 },
            },
        ];
        const nativeStream = {
            cancel: vi.fn(async () => undefined),
            async *[Symbol.asyncIterator]() {
                yield* chunks;
            },
        };
        const send = vi
            .fn()
            .mockResolvedValueOnce(nativeStream)
            .mockResolvedValueOnce({
                id: 'gen-2',
                object: 'chat.completion' as const,
                created: 2,
                model: 'anthropic/claude-sonnet-4.6',
                choices: [{ index: 0, finishReason: 'stop', message: { role: 'assistant' as const, content: 'Done' } }],
                usage: { promptTokens: 20, completionTokens: 2, totalTokens: 22 },
            });
        setService(driver, { chat: { send } });

        const tools = [{ name: 'lookup', input_schema: { type: 'object' as const } }];
        const stream = await driver.stream([{ role: PromptRole.user, content: 'Weather?' }], {
            model: 'anthropic/claude-sonnet-4.6',
            tools,
        });
        for await (const _chunk of stream) {
            // Drain stream
        }

        await driver.execute([{ role: PromptRole.tool, tool_use_id: 'call_1', content: '{"temp":22}' }], {
            model: 'anthropic/claude-sonnet-4.6',
            tools,
            conversation: stream.completion?.conversation,
        });

        const replayedAssistant = send.mock.calls[1][0].chatRequest.messages.find(
            (msg: { role: string }) => msg.role === 'assistant',
        );
        expect(replayedAssistant.reasoningDetails).toEqual([
            { type: 'reasoning.text', text: 'Step 1. Step 2.', signature: 'sig_final', index: 0 },
            { type: 'reasoning.encrypted', data: 'enc_blob_1', id: 'enc_1', index: 1 },
        ]);
    });

    it('validates the API key via /key instead of the public /models catalog', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const getCurrentKeyMetadata = vi.fn().mockResolvedValueOnce({ data: { label: 'valid' } });
        setService(driver, { apiKeys: { getCurrentKeyMetadata } });

        await expect(driver.validateConnection()).resolves.toBe(true);
        expect(getCurrentKeyMetadata).toHaveBeenCalledTimes(1);

        getCurrentKeyMetadata.mockRejectedValueOnce(Object.assign(new Error('Unauthorized'), { statusCode: 401 }));
        await expect(driver.validateConnection()).resolves.toBe(false);
    });

    it('paginates multi-page model listings from the SDK iterator', async () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const page1 = {
            result: {
                data: [
                    openRouterModel({
                        id: 'b-lab/model-b',
                        name: 'Model B',
                        inputModalities: ['text'],
                        outputModalities: ['text'],
                    }),
                ],
            },
        };
        const page2 = {
            result: {
                data: [
                    openRouterModel({
                        id: 'a-lab/model-a',
                        name: 'Model A',
                        inputModalities: ['text'],
                        outputModalities: ['text'],
                    }),
                ],
            },
        };
        const list = vi.fn(async () => ({
            ...page1,
            async *[Symbol.asyncIterator]() {
                yield page1;
                yield page2;
            },
        }));
        setService(driver, { models: { list } });

        const models = await driver.listModels();
        expect(models.map((m) => m.id)).toEqual(['a-lab/model-a', 'b-lab/model-b']);
    });

    it('surfaces upstream provider metadata on OpenRouter errors', () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const upstreamErr = Object.assign(new Error('Provider returned error'), {
            statusCode: 400,
            error: {
                code: 400,
                message: 'Provider returned error',
                metadata: {
                    provider_name: 'Anthropic',
                    raw: '{"error":{"message":"prompt is too long: 210000 tokens > 200000 maximum"}}',
                },
            },
        });
        const formatted = driver.formatLlumiverseError(upstreamErr, {
            provider: driver.provider,
            model: 'anthropic/claude-sonnet-4.6',
            operation: 'execute',
        });

        expect(formatted.retryable).toBe(false);
        expect(formatted.code).toBe(400);
        expect(formatted.message).toContain('upstream: Anthropic');
        expect(formatted.message).toContain('prompt is too long');
    });

    it('classifies native request timeouts as retryable', () => {
        const driver = new OpenRouterDriver({ apiKey: 'test-key' });
        const error = driver.formatLlumiverseError(new RequestTimeoutError('timed out'), {
            provider: driver.provider,
            model: 'openai/gpt-5.6-sol',
            operation: 'execute',
        });

        expect(error).toMatchObject({ name: 'RequestTimeoutError', retryable: true });
    });
});

interface OpenRouterModelFixture {
    id: string;
    name: string;
    inputModalities: string[];
    outputModalities: string[];
    supportedParameters?: string[];
    expirationDate?: string | null;
}

function openRouterModel(fixture: OpenRouterModelFixture): Record<string, unknown> {
    return {
        id: fixture.id,
        name: fixture.name,
        description: `${fixture.name} description`,
        architecture: {
            inputModalities: fixture.inputModalities,
            outputModalities: fixture.outputModalities,
        },
        supportedParameters: fixture.supportedParameters ?? [],
        ...(fixture.expirationDate !== undefined ? { expirationDate: fixture.expirationDate } : {}),
    };
}
