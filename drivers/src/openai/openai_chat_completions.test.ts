import {
    type CompletionChunkObject,
    type DataSource,
    type ExecutionOptions,
    getConversationMeta,
    PromptRole,
    type PromptSegment,
} from '@llumiverse/core';
import type { ServerSentEvent } from '@vertesia/api-fetch-client';
import type OpenAI from 'openai';
import { describe, expect, it, vi } from 'vitest';
import {
    convertToOpenAIChatCompletionsMessages,
    normalizeOpenAIChatCompletionsResponse,
    normalizeOpenAIChatCompletionsStream,
    type OpenAIChatCompletionsPayload,
    type OpenAIChatCompletionsPrompt,
    OpenAIChatCompletionsProtocol,
    type OpenAIChatCompletionsProtocolOptions,
    type OpenAIChatCompletionsResponse,
    openAIChatCompletionsStreamToSSE,
    parseOpenAIChatCompletionsToolCalls,
    prepareOpenAIChatCompletionsConversation,
} from './openai_chat_completions.js';

const streamChunk = {
    id: 'chatcmpl-stream',
    object: 'chat.completion.chunk' as const,
    created: 1,
    model: 'test/model',
    choices: [],
};

describe('openAIChatCompletionsStreamToSSE', () => {
    it('closes after forwarding a normally completed provider stream', async () => {
        async function* providerStream() {
            yield streamChunk;
        }

        const reader = openAIChatCompletionsStreamToSSE(providerStream()).getReader();

        await expect(reader.read()).resolves.toEqual({
            done: false,
            value: { type: 'event', data: JSON.stringify(streamChunk) },
        });
        await expect(reader.read()).resolves.toEqual({ done: true, value: undefined });
    });

    it('propagates provider errors to the consumer', async () => {
        const providerError = new Error('provider stream failed');
        const providerStream = {
            [Symbol.asyncIterator]() {
                return {
                    next: vi.fn().mockRejectedValue(providerError),
                };
            },
        };

        const reader = openAIChatCompletionsStreamToSSE(providerStream).getReader();

        await expect(reader.read()).rejects.toBe(providerError);
    });

    it('aborts a pending provider read when the consumer cancels', async () => {
        const abortController = new AbortController();
        const providerStream = {
            async *[Symbol.asyncIterator]() {
                yield streamChunk;
                await new Promise<never>((_resolve, reject) => {
                    abortController.signal.addEventListener(
                        'abort',
                        () => reject(new DOMException('provider request aborted', 'AbortError')),
                        { once: true },
                    );
                });
            },
        };
        const normalized = normalizeOpenAIChatCompletionsStream(providerStream);
        const reader = openAIChatCompletionsStreamToSSE(normalized, () => abortController.abort()).getReader();

        await expect(reader.read()).resolves.toEqual({
            done: false,
            value: { type: 'event', data: JSON.stringify(streamChunk) },
        });
        await reader.cancel('consumer stopped');

        expect(abortController.signal.aborted).toBe(true);
    });
});

function createSSEStream(events: ServerSentEvent[]): ReadableStream<ServerSentEvent> {
    return new ReadableStream<ServerSentEvent>({
        start(controller) {
            for (const event of events) {
                controller.enqueue(event);
            }
            controller.close();
        },
    });
}

async function collectChunks(stream: AsyncIterable<CompletionChunkObject>): Promise<CompletionChunkObject[]> {
    const chunks: CompletionChunkObject[] = [];
    for await (const chunk of stream) {
        chunks.push(chunk);
    }
    return chunks;
}

class TestOpenAIChatCompletionsProtocol extends OpenAIChatCompletionsProtocol<undefined> {
    payloads: OpenAIChatCompletionsPayload[] = [];

    constructor(
        private readonly response?: OpenAIChatCompletionsResponse,
        private readonly stream?: ReadableStream,
        protocolOptions: Partial<OpenAIChatCompletionsProtocolOptions> = {},
    ) {
        super({ modelName: 'test/model', ...protocolOptions });
    }

    protected async postChatCompletion(
        _driver: undefined,
        payload: OpenAIChatCompletionsPayload,
    ): Promise<OpenAIChatCompletionsResponse> {
        this.payloads.push(payload);
        if (!this.response) {
            throw new Error('Missing test response');
        }
        return this.response;
    }

    protected async postChatCompletionStream(
        _driver: undefined,
        payload: OpenAIChatCompletionsPayload,
    ): Promise<ReadableStream> {
        this.payloads.push(payload);
        if (!this.stream) {
            throw new Error('Missing test stream');
        }
        return this.stream;
    }
}

const prompt: OpenAIChatCompletionsPrompt = {
    _is_openai_chat_completions: true,
    messages: [{ role: 'user', content: 'Hello' }],
};

const options: ExecutionOptions = {
    model: 'test/model',
    model_options: { _option_id: 'text-fallback' },
};

describe('OpenAIChatCompletionsProtocol', () => {
    const cutOffResponse = (reason: string, toolCalls: unknown[]) =>
        ({
            id: 'chatcmpl-cut-off-only',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: null, tool_calls: toolCalls },
                    finish_reason: reason,
                    logprobs: null,
                },
            ],
        }) as unknown as OpenAIChatCompletionsResponse;

    it('reports a cut-off stop instead of failing when the only tool call was cut off', async () => {
        const model = new TestOpenAIChatCompletionsProtocol(
            cutOffResponse('length', [
                { id: 'call_1', type: 'function', function: { name: 'delete_rows', arguments: '{"where":"id=' } },
            ]),
        );

        const completion = await model.requestTextCompletion(undefined, prompt, options);

        expect(completion.finish_reason).toBe('length');
        expect(completion.tool_use).toBeUndefined();
    });

    it('leaves out a last call that a gateway answered with empty-object arguments on a length stop', async () => {
        const model = new TestOpenAIChatCompletionsProtocol(
            cutOffResponse('length', [
                { id: 'call_1', type: 'function', function: { name: 'list_files', arguments: '{}' } },
                { id: 'call_2', type: 'function', function: { name: 'update_prompt', arguments: '{}' } },
            ]),
        );

        const completion = await model.requestTextCompletion(undefined, prompt, options);

        expect(completion.tool_use).toEqual([{ id: 'call_1', tool_name: 'list_files', tool_input: {} }]);
    });

    it('keeps an earlier no-argument call sent with empty arguments: only the last call can be cut off', async () => {
        const model = new TestOpenAIChatCompletionsProtocol(
            cutOffResponse('content_filter', [
                { id: 'call_1', type: 'function', function: { name: 'list_files', arguments: '' } },
                { id: 'call_2', type: 'function', function: { name: 'write', arguments: '{"pa' } },
            ]),
        );

        const completion = await model.requestTextCompletion(undefined, prompt, options);

        expect(completion.tool_use).toEqual([{ id: 'call_1', tool_name: 'list_files', tool_input: {} }]);
    });

    it.each(['content_filter', 'length'])(
        'leaves out a cut-off tool call from a non-streaming %s stop instead of giving it empty input',
        async (reason) => {
            const model = new TestOpenAIChatCompletionsProtocol({
                id: 'chatcmpl-cut-off',
                object: 'chat.completion',
                created: 1,
                model: 'test/model',
                choices: [
                    {
                        index: 0,
                        message: {
                            role: 'assistant',
                            content: null,
                            tool_calls: [
                                {
                                    id: 'call_1',
                                    type: 'function',
                                    function: { name: 'search', arguments: '{"query":"expenses 2025"}' },
                                },
                                {
                                    id: 'call_2',
                                    type: 'function',
                                    function: { name: 'delete_rows', arguments: '{"where":"id=' },
                                },
                            ],
                        },
                        finish_reason: reason,
                        logprobs: null,
                    },
                ],
            } as unknown as OpenAIChatCompletionsResponse);

            const completion = await model.requestTextCompletion(undefined, prompt, options);

            expect(completion.finish_reason).toBe(reason);
            expect(completion.tool_use).toEqual([
                { id: 'call_1', tool_name: 'search', tool_input: { query: 'expenses 2025' } },
            ]);
        },
    );

    it('preserves compatible-provider prompt cache usage', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-cache',
            object: 'chat.completion',
            created: 1,
            model: 'compatible-model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'ok' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
            usage: {
                prompt_tokens: 1_000,
                completion_tokens: 20,
                total_tokens: 1_020,
                prompt_tokens_details: { cached_tokens: 800, audio_tokens: 0 },
                completion_tokens_details: {
                    accepted_prediction_tokens: 0,
                    audio_tokens: 0,
                    reasoning_tokens: 0,
                    rejected_prediction_tokens: 0,
                },
            },
        });

        const completion = await model.requestTextCompletion(undefined, prompt, options);

        expect(completion.token_usage).toMatchObject({
            prompt: 1_000,
            prompt_cached: 800,
            prompt_new: 200,
            result: 20,
            total: 1_020,
        });
    });

    it('preserves compatible reasoning fields at the OpenAI SDK transport boundary', async () => {
        const response = {
            id: 'chatcmpl-1',
            object: 'chat.completion' as const,
            created: 1,
            model: 'compatible-model',
            choices: [
                {
                    index: 0,
                    finish_reason: 'stop' as const,
                    logprobs: null,
                    message: {
                        role: 'assistant' as const,
                        content: null,
                        refusal: null,
                        annotations: [],
                        reasoning_content: 'blocking reasoning',
                    },
                },
            ],
        };
        async function* stream() {
            yield {
                id: 'chatcmpl-1',
                object: 'chat.completion.chunk' as const,
                created: 1,
                model: 'compatible-model',
                choices: [
                    {
                        index: 0,
                        finish_reason: 'stop' as const,
                        logprobs: null,
                        delta: { role: 'assistant' as const, reasoning: 'streaming reasoning' },
                    },
                ],
            };
        }

        expect(normalizeOpenAIChatCompletionsResponse(response).choices[0].message.reasoning_content).toBe(
            'blocking reasoning',
        );
        const chunks = [];
        for await (const chunk of normalizeOpenAIChatCompletionsStream(stream())) chunks.push(chunk);
        expect(chunks[0].choices[0].delta.reasoning).toBe('streaming reasoning');
    });

    it('combines static and per-execution extra body fields for the transport', async () => {
        const model = new TestOpenAIChatCompletionsProtocol(
            {
                id: 'chatcmpl-1',
                object: 'chat.completion',
                created: 1,
                model: 'test/model',
                choices: [
                    {
                        index: 0,
                        message: { role: 'assistant', content: 'ok' },
                        finish_reason: 'stop',
                        logprobs: null,
                    },
                ],
            },
            undefined,
            { defaultMaxTokens: 64, extraBody: { google: { model_safety_settings: { enabled: false } } } },
        );

        await model.requestTextCompletion(undefined, prompt, {
            ...options,
            model_options: {
                _option_id: 'openai-text',
                presence_penalty: 0.1,
                frequency_penalty: 0.2,
                stop_sequence: ['END'],
                extra_body: {
                    provider: { sort: 'latency' },
                    baseten: { performance: 'max' },
                },
            },
        });

        expect(model.payloads[0]).toEqual(
            expect.objectContaining({
                max_tokens: 64,
                presence_penalty: 0.1,
                frequency_penalty: 0.2,
                stop: ['END'],
                extra_body: {
                    google: { model_safety_settings: { enabled: false } },
                    provider: { sort: 'latency' },
                    baseten: { performance: 'max' },
                },
            }),
        );
    });

    it('forwards the Flex service tier to the transport', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-flex',
            object: 'chat.completion',
            created: 1,
            model: 'gpt-5.6-sol',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'ok' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        await model.requestTextCompletion(undefined, prompt, {
            ...options,
            model: 'gpt-5.6-sol',
            model_options: { _option_id: 'openai-thinking', service_tier: 'flex' },
        });

        expect(model.payloads[0].service_tier).toBe('flex');
    });

    it('ignores SDK custom tool calls that are not function tools', () => {
        const customToolCall = {
            id: 'custom-1',
            type: 'custom',
            custom: { name: 'shell', input: 'echo hello' },
        } satisfies OpenAI.Chat.ChatCompletionMessageCustomToolCall;

        expect(parseOpenAIChatCompletionsToolCalls([customToolCall])).toBeUndefined();
    });

    it('keeps the default tool choice implicit', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'ok' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        await model.requestTextCompletion(undefined, prompt, {
            ...options,
            tools: [{ name: 'think', description: 'Think', input_schema: { type: 'object' } }],
        });

        expect(model.payloads[0].tool_choice).toBeUndefined();
    });

    it.each([
        ['required', 'required'],
        ['any', 'required'],
    ] as const)('forwards explicit %s tool choice as %s', async (configured, expected) => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'ok' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        await model.requestTextCompletion(undefined, prompt, {
            ...options,
            model_options: { _option_id: 'text-fallback', tool_choice: configured },
            tools: [{ name: 'think', description: 'Think', input_schema: { type: 'object' } }],
        });

        expect(model.payloads[0].tool_choice).toBe(expected);
    });

    it('forces one named tool without changing the visible tool definitions', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
        });

        await model.requestTextCompletion(undefined, prompt, {
            ...options,
            model_options: {
                _option_id: 'text-fallback',
                tool_choice: 'required',
                required_tool_name: 'write_artifact',
                parallel_tool_calls: false,
            } as ExecutionOptions['model_options'] & { required_tool_name: string; parallel_tool_calls: false },
            tools: [
                { name: 'read_artifact', description: 'Read', input_schema: { type: 'object' } },
                { name: 'write_artifact', description: 'Write', input_schema: { type: 'object' } },
            ],
        });

        expect(model.payloads[0].tools).toHaveLength(2);
        expect(model.payloads[0].tool_choice).toEqual({
            type: 'function',
            function: { name: 'write_artifact' },
        });
        expect(model.payloads[0].parallel_tool_calls).toBe(false);
    });

    it('reads text from non-streaming content arrays', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: [
                            { type: 'text', text: 'first' },
                            { type: 'text', text: 'second' },
                        ],
                        reasoning_content: 'hidden',
                    },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        const completion = await model.requestTextCompletion(undefined, prompt, options);

        expect(completion.result).toEqual([
            { type: 'thoughts', value: 'hidden' },
            { type: 'text', value: 'first\nsecond' },
        ]);
    });

    it('hides thoughts only when explicitly disabled and keeps native replay fields', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-thoughts',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: 'answer',
                        reasoning_content: 'signed-or-native-reasoning',
                    },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        const explicit = await model.requestTextCompletion(undefined, prompt, {
            ...options,
            model_options: { _option_id: 'text-fallback', include_thoughts: true },
        });
        expect(explicit.result).toEqual([
            { type: 'thoughts', value: 'signed-or-native-reasoning' },
            { type: 'text', value: 'answer' },
        ]);

        const hidden = await model.requestTextCompletion(undefined, prompt, {
            ...options,
            model_options: { _option_id: 'text-fallback', include_thoughts: false },
        });
        expect(hidden.result).toEqual([{ type: 'text', value: 'answer' }]);
        expect(hidden.conversation).toMatchObject({
            messages: expect.arrayContaining([
                expect.objectContaining({ reasoning_content: 'signed-or-native-reasoning' }),
            ]),
        });
    });

    it('removes DeepSeek R1 reasoning from replay while still projecting it as thoughts', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-r1',
            object: 'chat.completion',
            created: 1,
            model: 'deepseek-r1-0528-maas',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'answer', reasoning_content: 'visible reasoning' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        const completion = await model.requestTextCompletion(undefined, prompt, {
            ...options,
            model: 'deepseek-ai/deepseek-r1-0528-maas',
        });

        expect(completion.result).toEqual([
            { type: 'thoughts', value: 'visible reasoning' },
            { type: 'text', value: 'answer' },
        ]);
        expect(JSON.stringify(completion.conversation)).not.toContain('visible reasoning');
    });

    it('replays DeepSeek V3.2 reasoning only within the current user tool turn', () => {
        const currentTurn = prepareOpenAIChatCompletionsConversation(
            {
                messages: [
                    { role: 'user', content: 'first question' },
                    {
                        role: 'assistant',
                        content: null,
                        reasoning_content: 'current reasoning',
                        tool_calls: [
                            {
                                id: 'call-1',
                                type: 'function',
                                function: { name: 'lookup', arguments: '{}' },
                            },
                        ],
                    },
                    { role: 'tool', tool_call_id: 'call-1', content: 'result' },
                ],
            },
            {
                model: 'deepseek-ai/deepseek-v3.2-maas',
                tools: [{ name: 'lookup', input_schema: { type: 'object' } }],
            },
        );
        expect(currentTurn.messages[1].reasoning_content).toBe('current reasoning');

        const nextTurn = prepareOpenAIChatCompletionsConversation(
            { messages: [...currentTurn.messages, { role: 'user', content: 'next question' }] },
            {
                model: 'deepseek-ai/deepseek-v3.2-maas',
                tools: [{ name: 'lookup', input_schema: { type: 'object' } }],
            },
        );
        expect(nextTurn.messages[1].reasoning_content).toBeUndefined();
    });

    it('keeps DeepSeek V4 tool reasoning history immutable until checkpoint', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-v4',
            object: 'chat.completion',
            created: 1,
            model: 'deepseek-v4-pro',
            choices: [
                {
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: null,
                        reasoning_content: 'tool reasoning',
                        tool_calls: [
                            {
                                id: 'call-1',
                                type: 'function',
                                function: { name: 'lookup', arguments: '{}' },
                            },
                        ],
                    },
                    finish_reason: 'tool_calls',
                    logprobs: null,
                },
            ],
        });
        const imagePrompt: OpenAIChatCompletionsPrompt = {
            messages: [
                {
                    role: 'user',
                    content: [
                        { type: 'text', text: 'question' },
                        { type: 'image_url', image_url: { url: 'data:image/png;base64,aW1hZ2U=' } },
                    ],
                },
            ],
        };

        const completion = await model.requestTextCompletion(undefined, imagePrompt, {
            ...options,
            model: 'deepseek-v4-pro',
            tools: [{ name: 'lookup', input_schema: { type: 'object' } }],
            stripImagesAfterTurns: 0,
        });
        const conversation = completion.conversation as OpenAIChatCompletionsPrompt;

        expect(conversation.messages[0]).toEqual(imagePrompt.messages[0]);
        expect(conversation.messages[1].reasoning_content).toBe('tool reasoning');
    });

    it('returns native reasoning separately whether or not answer content is present', async () => {
        const fallbackModel = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: null, reasoning: 'fallback text' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });
        const contentModel = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-2',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'visible', reasoning_content: 'hidden' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        await expect(fallbackModel.requestTextCompletion(undefined, prompt, options)).resolves.toMatchObject({
            result: [{ type: 'thoughts', value: 'fallback text' }],
        });
        await expect(contentModel.requestTextCompletion(undefined, prompt, options)).resolves.toMatchObject({
            result: [
                { type: 'thoughts', value: 'hidden' },
                { type: 'text', value: 'visible' },
            ],
        });
    });

    it('projects both native reasoning and embedded think blocks as thoughts', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '<think>hidden</think>\n\n',
                        reasoning: 'fallback text',
                    },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        const completion = await model.requestTextCompletion(undefined, prompt, options);

        expect(completion.result).toEqual([
            { type: 'thoughts', value: 'fallback text' },
            { type: 'thoughts', value: 'hidden' },
        ]);
    });

    it('projects provider think blocks while preserving native conversation content', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '<think>hidden reasoning</think>\n\n{"answer":"Paris"}',
                    },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        const completion = await model.requestTextCompletion(undefined, prompt, options);

        expect(completion.result).toEqual([
            { type: 'thoughts', value: 'hidden reasoning' },
            { type: 'text', value: '{"answer":"Paris"}' },
        ]);
        expect(completion.conversation).toMatchObject({
            messages: expect.arrayContaining([
                expect.objectContaining({
                    role: 'assistant',
                    content: '<think>hidden reasoning</think>\n\n{"answer":"Paris"}',
                }),
            ]),
        });
    });

    it('applies conversation stripping and turn metadata to non-streaming completions', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'ok' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });
        const imagePrompt: OpenAIChatCompletionsPrompt = {
            _is_openai_chat_completions: true,
            messages: [
                {
                    role: 'user',
                    content: [
                        { type: 'text', text: 'What is this?' },
                        {
                            type: 'image_url',
                            image_url: { url: 'data:image/png;base64,aW1hZ2U=', detail: 'auto' },
                        },
                    ],
                },
            ],
        };

        const completion = await model.requestTextCompletion(undefined, imagePrompt, {
            ...options,
            stripImagesAfterTurns: 0,
        });
        const conversation = completion.conversation as OpenAIChatCompletionsPrompt;

        expect(getConversationMeta(conversation).turnNumber).toBe(1);
        expect(conversation.messages[0].content).toEqual([
            { type: 'text', text: 'What is this?' },
            { type: 'text', text: '[Image removed from conversation history]' },
        ]);
    });

    it('counts turns from the stored conversation', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                { index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop', logprobs: null },
            ],
        });
        let conversation: unknown;
        for (const turn of [1, 2, 3]) {
            const prompt: OpenAIChatCompletionsPrompt = {
                _is_openai_chat_completions: true,
                messages: [{ role: 'user', content: `turn ${turn}` }],
            };
            conversation = (await model.requestTextCompletion(undefined, prompt, { ...options, conversation }))
                .conversation;
            expect(getConversationMeta(conversation).turnNumber).toBe(turn);
        }
    });

    it('keeps images while the model is still calling tools', async () => {
        const response = (answer: boolean) => ({
            id: 'chatcmpl-1',
            object: 'chat.completion' as const,
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: answer
                        ? { role: 'assistant' as const, content: 'Done.' }
                        : {
                              role: 'assistant' as const,
                              content: null,
                              tool_calls: [
                                  { id: 'c1', type: 'function' as const, function: { name: 'look', arguments: '{}' } },
                              ],
                          },
                    finish_reason: answer ? 'stop' : 'tool_calls',
                    logprobs: null,
                },
            ],
        });
        const image = { type: 'image_url' as const, image_url: { url: `data:image/png;base64,${'a'.repeat(2000)}` } };
        const toolTurn = (): OpenAIChatCompletionsPrompt => ({
            _is_openai_chat_completions: true,
            messages: [
                { role: 'tool', tool_call_id: 'c1', content: 'seen' },
                { role: 'user', content: [image] },
            ],
        });
        let conversation: unknown;
        const run = async (answer: boolean, prompt: OpenAIChatCompletionsPrompt) => {
            const model = new TestOpenAIChatCompletionsProtocol(response(answer) as never);
            conversation = (
                await model.requestTextCompletion(undefined, prompt, {
                    ...options,
                    conversation,
                    stripImagesAfterTurns: 2,
                    tools: [{ name: 'look', input_schema: { type: 'object' } }],
                })
            ).conversation;
        };
        await run(false, {
            _is_openai_chat_completions: true,
            messages: [{ role: 'user', content: [{ type: 'text', text: 'Look.' }, image] }],
        });
        await run(false, toolTurn());
        await run(false, toolTurn());
        expect(JSON.stringify(conversation)).not.toContain('[Image removed from conversation history]');

        await run(true, toolTurn());
        expect(JSON.stringify(conversation)).not.toContain('a'.repeat(2000));
    });

    it('does not treat every compatible reasoning field as an immutable history chain', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-reasoning',
            object: 'chat.completion',
            created: 1,
            model: 'compatible-model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'ok', reasoning_content: 'reasoning projection' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });
        const imagePrompt: OpenAIChatCompletionsPrompt = {
            messages: [
                {
                    role: 'user',
                    content: [
                        { type: 'text', text: 'question' },
                        { type: 'image_url', image_url: { url: 'data:image/png;base64,aW1hZ2U=' } },
                    ],
                },
            ],
        };

        const completion = await model.requestTextCompletion(undefined, imagePrompt, {
            ...options,
            stripImagesAfterTurns: 0,
            stripTextMaxTokens: 1,
        });
        const conversation = completion.conversation as OpenAIChatCompletionsPrompt;

        expect(JSON.stringify(conversation.messages[0].content)).not.toContain('aW1hZ2U=');
        expect(JSON.stringify(conversation.messages[0].content)).toContain('Content truncated');
        expect(conversation.messages[1].reasoning_content).toContain('Content truncated');
    });

    it('reads streaming content arrays', async () => {
        const model = new TestOpenAIChatCompletionsProtocol(
            undefined,
            createSSEStream([
                {
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [{ index: 0, delta: { content: [{ type: 'text', text: 'hello' }] } }],
                    }),
                },
            ]),
        );

        const chunks = await collectChunks(await model.requestTextCompletionStream(undefined, prompt, options));

        expect(chunks.flatMap((chunk) => chunk.result)).toEqual([{ type: 'text', value: 'hello' }]);
    });

    it('streams reasoning fields as thoughts', async () => {
        const model = new TestOpenAIChatCompletionsProtocol(
            undefined,
            createSSEStream([
                {
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [{ index: 0, delta: { reasoning_content: 'fallback' } }],
                    }),
                },
                {
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [{ index: 0, delta: { reasoning: ' text' }, finish_reason: 'stop' }],
                    }),
                },
            ]),
        );

        const chunks = await collectChunks(await model.requestTextCompletionStream(undefined, prompt, options));

        expect(chunks.flatMap((chunk) => chunk.result)).toEqual([
            { type: 'thoughts', value: 'fallback' },
            { type: 'thoughts', value: ' text' },
        ]);
    });

    it('finalizes streaming conversation from native reasoning and tool-call deltas', async () => {
        const model = new TestOpenAIChatCompletionsProtocol(
            undefined,
            createSSEStream([
                {
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [
                            {
                                index: 0,
                                delta: {
                                    reasoning_content: 'plan',
                                    tool_calls: [
                                        {
                                            index: 0,
                                            id: 'call-1',
                                            type: 'function',
                                            function: { name: 'lookup', arguments: '{"city":' },
                                        },
                                    ],
                                },
                            },
                        ],
                    }),
                },
                {
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [
                            {
                                index: 0,
                                finish_reason: 'tool_calls',
                                delta: {
                                    content: 'checking',
                                    tool_calls: [{ index: 0, function: { arguments: '"Paris"}' } }],
                                },
                            },
                        ],
                    }),
                },
            ]),
        );

        const stream = await model.requestTextCompletionStream(undefined, prompt, options);
        const results = [];
        for await (const chunk of stream) results.push(...chunk.result);
        const conversation = await stream.finalizeConversation?.();

        expect(conversation).toMatchObject({
            messages: expect.arrayContaining([
                expect.objectContaining({
                    role: 'assistant',
                    content: 'checking',
                    reasoning_content: 'plan',
                    tool_calls: [
                        {
                            id: 'call-1',
                            type: 'function',
                            function: { name: 'lookup', arguments: '{"city":"Paris"}' },
                        },
                    ],
                }),
            ]),
        });
    });

    it('streams native and embedded reasoning as thoughts', async () => {
        const model = new TestOpenAIChatCompletionsProtocol(
            undefined,
            createSSEStream([
                {
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [{ index: 0, delta: { reasoning: 'fallback text' } }],
                    }),
                },
                {
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [{ index: 0, delta: { content: '<think>hidden</think>' }, finish_reason: 'stop' }],
                    }),
                },
            ]),
        );

        const chunks = await collectChunks(await model.requestTextCompletionStream(undefined, prompt, options));

        expect(chunks.flatMap((chunk) => chunk.result)).toEqual([
            { type: 'thoughts', value: 'fallback text' },
            { type: 'thoughts', value: 'hidden' },
        ]);
    });

    it('keeps a whitespace-only delta inside the streamed text', async () => {
        const deltas = ['The', ' search', ' returned', ' ', '100', ' results', ' out', ' of', ' ', '550', '.'];
        const model = new TestOpenAIChatCompletionsProtocol(
            undefined,
            createSSEStream(
                deltas.map((content, index) => ({
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [
                            {
                                index: 0,
                                delta: { content },
                                finish_reason: index === deltas.length - 1 ? 'stop' : null,
                            },
                        ],
                    }),
                })),
            ),
        );

        const chunks = await collectChunks(await model.requestTextCompletionStream(undefined, prompt, options));

        const text = chunks
            .flatMap((chunk) => chunk.result)
            .filter((result) => result.type === 'text')
            .map((result) => result.value)
            .join('');
        expect(text).toBe('The search returned 100 results out of 550.');
    });

    it('drops whitespace before the streamed answer and after a think block', async () => {
        const deltas = ['\n', ' ', '<think>plan</think>', '\n\n', ' ', 'Paris', ' ', 'is', ' ', 'sunny'];
        const model = new TestOpenAIChatCompletionsProtocol(
            undefined,
            createSSEStream(
                deltas.map((content, index) => ({
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [
                            {
                                index: 0,
                                delta: { content },
                                finish_reason: index === deltas.length - 1 ? 'stop' : null,
                            },
                        ],
                    }),
                })),
            ),
        );

        const chunks = await collectChunks(await model.requestTextCompletionStream(undefined, prompt, options));

        const results = chunks.flatMap((chunk) => chunk.result);
        expect(results.filter((result) => result.type === 'thoughts')).toEqual([{ type: 'thoughts', value: 'plan' }]);
        expect(
            results
                .filter((result) => result.type === 'text')
                .map((result) => result.value)
                .join(''),
        ).toBe('Paris is sunny');
    });

    it('normalizes non-streaming tool-call finish reasons', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: null,
                        tool_calls: [
                            {
                                id: 'call_1',
                                type: 'function',
                                function: { name: 'get_weather', arguments: '{"location":"Paris"}' },
                            },
                        ],
                    },
                    finish_reason: 'tool_calls',
                    logprobs: null,
                },
            ],
        });

        const completion = await model.requestTextCompletion(undefined, prompt, options);

        expect(completion.finish_reason).toBe('tool_use');
    });

    it('injects synthetic tool results for interrupted prior Chat Completions tool calls', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'ok' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });
        const toolCall = {
            id: 'call_1',
            type: 'function' as const,
            function: { name: 'lookup', arguments: '{"city":"Paris"}' },
        };

        await model.requestTextCompletion(undefined, prompt, {
            ...options,
            conversation: {
                _is_openai_chat_completions: true,
                messages: [{ role: 'assistant', content: null, tool_calls: [toolCall] }],
            },
            tools: [{ name: 'lookup', description: 'Lookup weather', input_schema: { type: 'object' } }],
        });

        expect(model.payloads[0].messages).toEqual([
            { role: 'assistant', content: null, tool_calls: [toolCall] },
            {
                role: 'tool',
                tool_call_id: 'call_1',
                content: '[Tool interrupted: The user stopped the operation before "lookup" could execute.]',
            },
            { role: 'user', content: 'Hello' },
        ]);
    });

    it('temporarily accepts legacy array-shaped conversations', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'ok' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        await model.requestTextCompletion(undefined, prompt, {
            ...options,
            conversation: [{ role: 'assistant', content: 'legacy response' }],
        });

        expect(model.payloads[0].messages).toEqual([
            { role: 'assistant', content: 'legacy response' },
            { role: 'user', content: 'Hello' },
        ]);
    });

    it('converts prior tool calls and results to text when no tools are provided', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: 'ok' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        await model.requestTextCompletion(undefined, prompt, {
            ...options,
            conversation: {
                _is_openai_chat_completions: true,
                messages: [
                    {
                        role: 'assistant',
                        content: null,
                        tool_calls: [
                            {
                                id: 'call_1',
                                type: 'function',
                                function: { name: 'lookup', arguments: '{"city":"Paris"}' },
                            },
                        ],
                    },
                    { role: 'tool', tool_call_id: 'call_1', content: '15 degrees celsius, sunny' },
                ],
            },
            tools: [],
        });

        expect(model.payloads[0].messages).toEqual([
            { role: 'assistant', content: '[Tool call: lookup({"city":"Paris"})]' },
            { role: 'user', content: '[Tool result: 15 degrees celsius, sunny]' },
            { role: 'user', content: 'Hello' },
        ]);
    });

    it('rejects a required tool choice when no tools are available', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [],
        });

        await expect(
            model.requestTextCompletion(undefined, prompt, {
                ...options,
                tools: [],
                model_options: { _option_id: 'text-fallback', tool_choice: 'required' },
            }),
        ).rejects.toMatchObject({
            name: 'ToolChoiceConfigurationError',
            retryable: false,
            code: 400,
            message: expect.stringContaining('required tool choice was requested, but no tools are available'),
        });
        expect(model.payloads).toHaveLength(0);
    });

    it('throws when a non-streaming response has no content or tool calls', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: null },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        await expect(model.requestTextCompletion(undefined, prompt, options)).rejects.toThrow(
            'Chat Completions response is not valid: no data',
        );
    });

    it('preserves streaming function tool-call chunks', async () => {
        const model = new TestOpenAIChatCompletionsProtocol(
            undefined,
            createSSEStream([
                {
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [
                            {
                                index: 0,
                                delta: {
                                    tool_calls: [
                                        {
                                            index: 0,
                                            id: 'call_real_id',
                                            type: 'function',
                                            function: { name: 'get_weather', arguments: '{"location"' },
                                        },
                                    ],
                                },
                            },
                        ],
                    }),
                },
                {
                    type: 'event',
                    data: JSON.stringify({
                        id: 'chatcmpl-1',
                        object: 'chat.completion.chunk',
                        created: 1,
                        model: 'test/model',
                        choices: [
                            {
                                index: 0,
                                delta: { tool_calls: [{ index: 0, function: { arguments: ':"Paris"}' } }] },
                                finish_reason: 'tool_calls',
                            },
                        ],
                    }),
                },
            ]),
        );

        const chunks = await collectChunks(await model.requestTextCompletionStream(undefined, prompt, options));
        const toolChunks = chunks.flatMap((chunk) => chunk.tool_use ?? []);

        expect(toolChunks.map((tool) => tool.id)).toEqual(['tool_0', 'tool_0']);
        expect(toolChunks[0]).toMatchObject({
            _actual_id: 'call_real_id',
            tool_name: 'get_weather',
            tool_input: '{"location"',
        });
        expect(toolChunks.map((tool) => tool.tool_input).join('')).toBe('{"location":"Paris"}');
        expect(chunks[chunks.length - 1].finish_reason).toBe('tool_use');
    });

    it.each(['length', 'content_filter'])(
        'keeps empty argument deltas as strings and preserves a %s stop',
        async (reason) => {
            const model = new TestOpenAIChatCompletionsProtocol(
                undefined,
                createSSEStream([
                    {
                        type: 'event',
                        data: JSON.stringify({
                            id: 'chatcmpl-1',
                            object: 'chat.completion.chunk',
                            created: 1,
                            model: 'test/model',
                            choices: [
                                {
                                    index: 0,
                                    delta: {
                                        tool_calls: [
                                            {
                                                index: 0,
                                                id: 'call_real_id',
                                                type: 'function',
                                                function: { name: 'write_artifact', arguments: '{"name"' },
                                            },
                                        ],
                                    },
                                },
                            ],
                        }),
                    },
                    {
                        type: 'event',
                        data: JSON.stringify({
                            id: 'chatcmpl-1',
                            object: 'chat.completion.chunk',
                            created: 1,
                            model: 'test/model',
                            choices: [
                                {
                                    index: 0,
                                    delta: { tool_calls: [{ index: 0, function: { arguments: '' } }] },
                                    finish_reason: reason,
                                },
                            ],
                        }),
                    },
                ]),
            );

            const chunks = await collectChunks(await model.requestTextCompletionStream(undefined, prompt, options));
            expect(chunks.flatMap((chunk) => chunk.tool_use ?? []).map((tool) => tool.tool_input)).toEqual([
                '{"name"',
                '',
            ]);
            expect(chunks.at(-1)?.finish_reason).toBe(reason);
        },
    );

    it('normalizes tool schemas and structured-output schemas for Chat Completions payloads', async () => {
        const model = new TestOpenAIChatCompletionsProtocol({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'test/model',
            choices: [
                {
                    index: 0,
                    message: { role: 'assistant', content: '{"answer":"Paris"}' },
                    finish_reason: 'stop',
                    logprobs: null,
                },
            ],
        });

        await model.requestTextCompletion(undefined, prompt, {
            ...options,
            result_schema: {
                type: 'object',
                properties: { answer: { type: 'string' } },
                required: ['answer'],
                additionalProperties: false,
            },
            tools: [
                {
                    name: 'get_weather',
                    description: 'Get weather',
                    input_schema: {
                        type: 'object',
                        properties: { location: { type: 'string' } },
                        required: ['location'],
                        additionalProperties: false,
                    },
                },
            ],
        });

        expect(model.payloads[0].response_format).toEqual({
            type: 'json_schema',
            json_schema: {
                name: 'output',
                strict: true,
                schema: {
                    type: 'object',
                    properties: { answer: { type: 'string' } },
                    required: ['answer'],
                    additionalProperties: false,
                },
            },
        });
        const toolDefinition = model.payloads[0].tools?.[0];
        expect(toolDefinition?.type).toBe('function');
        if (toolDefinition?.type !== 'function') {
            throw new Error('Expected function tool definition');
        }
        expect(toolDefinition.function).toEqual({
            name: 'get_weather',
            description: 'Get weather',
            strict: true,
            parameters: {
                type: 'object',
                properties: { location: { type: 'string' } },
                required: ['location'],
                additionalProperties: false,
            },
        });
    });
});

describe('OpenAIChatCompletionsProtocol tool result attachments the model cannot read', () => {
    function source(name: string, mimeType: string): DataSource {
        return {
            name,
            mime_type: mimeType,
            getStream: vi.fn().mockResolvedValue(
                new ReadableStream({
                    start(controller) {
                        controller.enqueue(new Uint8Array([1, 2, 3]));
                        controller.close();
                    },
                }),
            ),
            getURL: vi.fn(),
            getURI: vi.fn(),
        };
    }

    it('replaces audio and bmp with a note in the tool message and keeps the png', async () => {
        const audio = source('report.wav', 'audio/wav');
        const prompt = await new TestOpenAIChatCompletionsProtocol().createPrompt(
            undefined,
            [
                {
                    role: PromptRole.tool,
                    tool_use_id: 'call_1',
                    content: 'Fetched',
                    files: [audio, source('scan.bmp', 'image/bmp'), source('chart.png', 'image/png')],
                } as PromptSegment,
            ],
            { model: 'llama-5' },
        );

        expect(prompt.messages).toContainEqual({
            role: 'tool',
            tool_call_id: 'call_1',
            content: [
                {
                    type: 'text',
                    text:
                        'Fetched\n' +
                        '[attachment omitted: report.wav (audio/wav) — llama-5 cannot read this type in a tool result]\n' +
                        '[attachment omitted: scan.bmp (image/bmp) — llama-5 cannot read this type in a tool result]',
                },
                { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID', detail: 'auto' } },
            ],
        });
        expect(audio.getStream).not.toHaveBeenCalled();
    });

    it('keeps an IMAGE/PNG and sends it in the user message after the text-only tool message', async () => {
        const prompt = await new TestOpenAIChatCompletionsProtocol().createPrompt(
            undefined,
            [
                {
                    role: PromptRole.tool,
                    tool_use_id: 'call_1',
                    content: 'Fetched',
                    files: [source('chart.png', 'IMAGE/PNG')],
                } as PromptSegment,
            ],
            { model: 'llama-5' },
        );

        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID', detail: 'auto' } };
        expect(prompt.messages).toContainEqual({
            role: 'tool',
            tool_call_id: 'call_1',
            content: [{ type: 'text', text: 'Fetched' }, image],
        });
        // The request carries text only in the tool role: the image moves to a following user message.
        expect(convertToOpenAIChatCompletionsMessages(prompt.messages)).toEqual([
            { role: 'tool', tool_call_id: 'call_1', content: 'Fetched\n[Image 1 attached below]' },
            { role: 'user', content: [{ type: 'text', text: 'Image 1 from tool result call_1:' }, image] },
        ]);
    });

    it('replaces a stored tool image with a note when the conversation moves to a text-only model', async () => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID', detail: 'auto' } };
        const conversation = {
            _is_openai_chat_completions: true,
            messages: [
                {
                    role: 'assistant',
                    content: null,
                    tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'fetch', arguments: '{}' } }],
                },
                { role: 'tool', tool_call_id: 'call_1', content: [{ type: 'text', text: 'Fetched' }, image] },
            ],
        };
        const protocol = new TestOpenAIChatCompletionsProtocol({
            id: 'chat_1',
            object: 'chat.completion',
            created: 0,
            model: 'gpt-oss-120b',
            choices: [
                { index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop', logprobs: null },
            ],
        } as unknown as OpenAIChatCompletionsResponse);
        await protocol.requestTextCompletion(
            undefined,
            { _is_openai_chat_completions: true, messages: [] } as unknown as OpenAIChatCompletionsPrompt,
            {
                model: 'gpt-oss-120b',
                conversation,
                tools: [{ name: 'fetch', input_schema: { type: 'object' } }],
            },
        );
        const payload = protocol.payloads[0];

        expect(payload.messages).toContainEqual({
            role: 'tool',
            tool_call_id: 'call_1',
            content:
                'Fetched\n[attachment omitted: image (image/png) — gpt-oss-120b cannot read this type in a tool result]',
        });
        expect(JSON.stringify(payload.messages)).not.toContain('base64');
        // The stored conversation keeps the image.
        expect(conversation.messages[1].content).toContainEqual(image);
    });

    function gptOssProtocol() {
        return new TestOpenAIChatCompletionsProtocol({
            id: 'chat_1',
            object: 'chat.completion',
            created: 0,
            model: 'gpt-oss-120b',
            choices: [
                { index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop', logprobs: null },
            ],
        } as unknown as OpenAIChatCompletionsResponse);
    }

    async function sentMessages(conversation: unknown, messages: unknown[] = []) {
        const protocol = gptOssProtocol();
        await protocol.requestTextCompletion(
            undefined,
            { _is_openai_chat_completions: true, messages } as unknown as OpenAIChatCompletionsPrompt,
            { model: 'gpt-oss-120b', conversation, tools: [{ name: 'fetch', input_schema: { type: 'object' } }] },
        );
        return JSON.stringify(protocol.payloads[0].messages);
    }

    it('filters a tool image a turn without tools saved before its origin was recorded', async () => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } };
        // The shape a turn without tools stored: tool calls and results written as text, no tool_result_call_id.
        const conversation = {
            _is_openai_chat_completions: true,
            messages: [
                { role: 'user', content: 'chart it' },
                { role: 'assistant', content: '[Tool call: fetch({})]\n[Tool call: fetch({"page":2})]' },
                { role: 'user', content: '[Tool result: page 1 has no chart]' },
                {
                    role: 'user',
                    content: [{ type: 'text', text: 'Tool result call_2:' }, { type: 'text', text: 'Fetched' }, image],
                },
            ],
        };
        const sent = await sentMessages(conversation);

        expect(sent).not.toContain('base64');
        expect(sent).toContain('gpt-oss-120b cannot read this type in a tool result');
        expect(conversation.messages[3].content).toContainEqual(image);
    });

    it('keeps a user upload whose caption looks like a flattened tool result', async () => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } };
        const sent = await sentMessages({
            _is_openai_chat_completions: true,
            messages: [
                { role: 'assistant', content: 'Send me the chart.' },
                { role: 'user', content: 'Here it is' },
                { role: 'user', content: [{ type: 'text', text: 'Tool result sample:' }, image] },
            ],
        });

        expect(sent).toContain('base64');
    });

    it('keeps a new upload captioned like a tool result after an assistant that quotes a tool call', async () => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } };
        const sent = await sentMessages(
            {
                _is_openai_chat_completions: true,
                messages: [{ role: 'assistant', content: 'Reply with the output of\n[Tool call: fetch({})]' }],
            },
            [{ role: 'user', content: [{ type: 'text', text: 'Tool result sample:' }, image] }],
        );

        expect(sent).toContain('base64');
    });

    it('keeps a stored upload after an assistant that quotes a tool call inside its text', async () => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } };
        const sent = await sentMessages({
            _is_openai_chat_completions: true,
            messages: [
                { role: 'assistant', content: 'Paste what [Tool call: fetch({})] returned.' },
                { role: 'user', content: [{ type: 'text', text: 'Tool result sample:' }, image] },
            ],
        });

        expect(sent).toContain('base64');
    });

    it('filters a stored tool image whose flattened tool call kept pretty-printed arguments', async () => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } };
        const args = JSON.stringify({ url: 'https://example.com/chart', page: 2 }, null, 2);
        const sent = await sentMessages({
            _is_openai_chat_completions: true,
            messages: [
                { role: 'user', content: 'chart it' },
                { role: 'assistant', content: `Fetching it.\n[Tool call: fetch(${args})]` },
                { role: 'user', content: [{ type: 'text', text: 'Tool result call_1:' }, image] },
            ],
        });

        expect(sent).not.toContain('base64');
    });

    it.each([
        [
            'prose between two quoted tool calls',
            '[Tool call: fetch({})] is one way, and\n[Tool call: fetch({"page":2})]',
        ],
        ['a quoted tool call followed by prose', '[Tool call: fetch({})]\nthen send me the result (as an image)]'],
    ])('keeps a stored upload after an assistant message with %s', async (_label, content) => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } };
        const sent = await sentMessages({
            _is_openai_chat_completions: true,
            messages: [
                { role: 'assistant', content },
                { role: 'user', content: [{ type: 'text', text: 'Tool result sample:' }, image] },
            ],
        });

        expect(sent).toContain('base64');
    });

    it('filters a stored tool image after flattened calls with truncated and empty arguments', async () => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } };
        const truncated = `${JSON.stringify({ q: 'x'.repeat(600) }).slice(0, 500)}...`;
        const sent = await sentMessages({
            _is_openai_chat_completions: true,
            messages: [
                { role: 'assistant', content: `[Tool call: search(${truncated})]\n[Tool call: fetch()]` },
                { role: 'user', content: [{ type: 'text', text: 'Tool result call_2:' }, image] },
            ],
        });

        expect(sent).not.toContain('base64');
    });

    it('filters a stored tool image after a flattened call whose arguments were malformed JSON', async () => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } };
        const sent = await sentMessages({
            _is_openai_chat_completions: true,
            messages: [
                { role: 'assistant', content: '[Tool call: fetch({"page":2,})]' },
                { role: 'user', content: [{ type: 'text', text: 'Tool result call_1:' }, image] },
            ],
        });

        expect(sent).not.toContain('base64');
    });

    it('keeps a stored upload after a quoted tool call followed by prose on the same line', async () => {
        const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } };
        const sent = await sentMessages({
            _is_openai_chat_completions: true,
            messages: [
                { role: 'assistant', content: 'Try\n[Tool call: fetch({})] and send the output (as a picture)]' },
                { role: 'user', content: [{ type: 'text', text: 'Tool result sample:' }, image] },
            ],
        });

        expect(sent).toContain('base64');
    });
});
