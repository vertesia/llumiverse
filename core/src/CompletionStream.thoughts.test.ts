import type {
    AIModel,
    Completion,
    CompletionChunkObject,
    CompletionResult,
    CompletionStream,
    CompletionStreamPart,
    DriverCompletionStream,
    DriverOptions,
    EmbeddingsOptions,
    EmbeddingsResult,
    ExecutionOptions,
    ModelSearchPayload,
} from '@llumiverse/common';
import { LlumiverseError } from '@llumiverse/common';
import { describe, expect, it, vi } from 'vitest';
import { DefaultCompletionStream, FallbackCompletionStream, leaseCompletionStream } from './CompletionStream.js';
import { readCompletionStreamParts } from './completion-parts.js';
import { AbstractDriver } from './Driver.js';

class ThoughtsStreamDriver extends AbstractDriver<DriverOptions, string> {
    provider = 'test';

    async requestTextCompletion(prompt: string): Promise<Completion> {
        if (prompt === 'video') {
            return {
                result: [
                    { type: 'video', value: 'gs://bucket/one.mp4' },
                    { type: 'video', value: 'gs://bucket/two.mp4' },
                ],
            };
        }
        return {
            result: [
                { type: 'thoughts', value: 'reason-fallback' },
                { type: 'text', value: 'answer-fallback' },
            ],
        };
    }

    async requestTextCompletionStream(prompt: string): Promise<DriverCompletionStream> {
        const nativeAssistant = { role: 'assistant', id: prompt };
        if (prompt === 'failed') {
            return {
                async *[Symbol.asyncIterator]() {
                    yield {
                        result: [],
                        token_usage: {
                            prompt: 10,
                            prompt_cached: 4,
                            prompt_cache_write: 3,
                            prompt_cache_write_12h: 1,
                            prompt_new: 3,
                            result: 2,
                            result_image: 2,
                            total: 12,
                            tool_usage: { image_generation: { prompt: 5, result: 7, total: 12 } },
                        },
                    };
                    throw new Error('provider failed after usage');
                },
            };
        }
        if (prompt === 'tool-usage-only') {
            return {
                async *[Symbol.asyncIterator]() {
                    yield { result: [{ type: 'text', value: 'answer' }] };
                    yield { result: [], token_usage: { tool_usage: { web_search_requests: 2 } } };
                },
            };
        }
        if (prompt === 'finalize-fails') {
            return {
                async *[Symbol.asyncIterator]() {
                    yield { result: [{ type: 'text', value: 'answer' }], finish_reason: 'stop' };
                },
                finalizeConversation: () => {
                    throw new Error('stream failed after the last event');
                },
            };
        }
        if (prompt === 'video') {
            return {
                async *[Symbol.asyncIterator]() {
                    yield { result: [{ type: 'video', value: 'gs://bucket/one.mp4' }] };
                    yield { result: [{ type: 'video', value: 'gs://bucket/two.mp4' }], finish_reason: 'stop' };
                },
                finalizeConversation: () => nativeAssistant,
            };
        }
        return {
            async *[Symbol.asyncIterator]() {
                yield { result: [{ type: 'thoughts', value: 'reason-' }] };
                yield { result: [{ type: 'thoughts', value: prompt }] };
                await Promise.resolve();
                yield {
                    result: [{ type: 'text', value: `answer-${prompt}` }],
                    finish_reason: 'stop',
                    service_tier: 'priority',
                };
            },
            finalizeConversation: () => nativeAssistant,
        };
    }

    async listModels(_params?: ModelSearchPayload): Promise<AIModel[]> {
        return [];
    }

    async validateConnection(): Promise<boolean> {
        return true;
    }

    async generateEmbeddings(_options: EmbeddingsOptions): Promise<EmbeddingsResult> {
        throw new Error('not used');
    }
}

describe('DefaultCompletionStream thoughts', () => {
    it('preserves terminal usage on a partial completion when the provider stream fails', async () => {
        const driver = new ThoughtsStreamDriver({});
        const stream = new DefaultCompletionStream(driver, 'failed', { model: 'test' });

        await expect(async () => {
            for await (const _chunk of stream) {
                // drain
            }
        }).rejects.toThrow('provider failed after usage');
        expect(stream.completion?.token_usage).toEqual({
            prompt: 10,
            prompt_cached: 4,
            prompt_cache_write: 3,
            prompt_cache_write_12h: 1,
            prompt_new: 3,
            result: 2,
            result_image: 2,
            total: 12,
            tool_usage: { image_generation: { prompt: 5, result: 7, total: 12 } },
        });
    });

    it('keeps hosted tool usage reported without token counts, without inventing zero counts', async () => {
        const driver = new ThoughtsStreamDriver({});
        const stream = new DefaultCompletionStream(driver, 'tool-usage-only', { model: 'test' });

        for await (const _chunk of stream) {
            // drain
        }
        expect(stream.completion?.token_usage).toEqual({ tool_usage: { web_search_requests: 2 } });
    });

    it('formats an error raised while finalizing the streamed conversation', async () => {
        const driver = new ThoughtsStreamDriver({});
        const stream = new DefaultCompletionStream(driver, 'finalize-fails', { model: 'test' });

        const error = await (async () => {
            for await (const _chunk of stream) {
                // drain
            }
        })().catch((caught: unknown) => caught);
        expect(LlumiverseError.isLlumiverseError(error)).toBe(true);
        expect(error).toMatchObject({ context: { provider: 'test', model: 'test', operation: 'stream' } });
        expect((error as Error).message).toContain('stream failed after the last event');
    });

    it('streams visible thoughts before the answer while preserving typed results', async () => {
        const driver = new ThoughtsStreamDriver({});
        const stream = new DefaultCompletionStream(driver, 'one', { model: 'test' });

        const visible: string[] = [];
        for await (const chunk of stream) visible.push(chunk);

        expect(visible).toEqual(['reason-', 'one', '\nanswer-one']);
        expect(stream.completion?.result).toEqual([
            { type: 'thoughts', value: 'reason-one' },
            { type: 'text', value: 'answer-one' },
        ]);
        expect(stream.completion?.conversation).toEqual({ role: 'assistant', id: 'one' });
        expect(stream.completion?.service_tier).toBe('priority');
    });

    it('separates thoughts from the answer in the fallback string stream', async () => {
        const driver = new ThoughtsStreamDriver({});
        const stream = new FallbackCompletionStream(driver, 'fallback', { model: 'test' });

        const visible: string[] = [];
        for await (const chunk of stream) visible.push(chunk);

        expect(visible).toEqual(['reason-fallback\nanswer-fallback']);
        expect(stream.completion?.result).toEqual([
            { type: 'thoughts', value: 'reason-fallback' },
            { type: 'text', value: 'answer-fallback' },
        ]);
    });

    it('isolates native finalizers across concurrent streams', async () => {
        const driver = new ThoughtsStreamDriver({});
        const streams = ['left', 'right'].map(
            (prompt) => new DefaultCompletionStream(driver, prompt, { model: 'test' } satisfies ExecutionOptions),
        );

        await Promise.all(
            streams.map(async (stream) => {
                for await (const _chunk of stream) {
                    // drain
                }
            }),
        );

        expect(streams[0].completion?.conversation).toEqual({ role: 'assistant', id: 'left' });
        expect(streams[1].completion?.conversation).toEqual({ role: 'assistant', id: 'right' });
    });

    it('keeps streamed video results discrete', async () => {
        const driver = new ThoughtsStreamDriver({});
        const stream = new DefaultCompletionStream(driver, 'video', { model: 'test' });

        const visible: string[] = [];
        for await (const chunk of stream) visible.push(chunk);

        expect(visible).toEqual(['\n[Video: gs://bucket/one.mp4]\n', '\n[Video: gs://bucket/two.mp4]\n']);
        expect(stream.completion?.result).toEqual([
            { type: 'video', value: 'gs://bucket/one.mp4' },
            { type: 'video', value: 'gs://bucket/two.mp4' },
        ]);
    });

    it('preserves video results through fallback streaming', async () => {
        const driver = new ThoughtsStreamDriver({});
        const stream = new FallbackCompletionStream(driver, 'video', { model: 'test' });

        const visible: string[] = [];
        for await (const chunk of stream) visible.push(chunk);

        expect(visible).toEqual(['[Video: gs://bucket/one.mp4][Video: gs://bucket/two.mp4]']);
        expect(stream.completion?.result).toHaveLength(2);
    });
});

describe('non-audio completion isolation', () => {
    it.each(['blocking', 'streaming', 'fallback'] as const)(
        'preserves structured data and tool arguments through %s execution',
        async (mode) => {
            const data = { audio: { data: 'business value' }, inlineData: { mimeType: 123 } };
            const completion: Completion = {
                result: [{ type: 'json', value: data }],
                tool_use: [{ id: 'call-1', tool_name: 'save_record', tool_input: data }],
                finish_reason: 'tool_use',
            };
            const driver = new ThoughtsStreamDriver({});
            vi.spyOn(driver, 'requestTextCompletion').mockResolvedValue(completion);
            vi.spyOn(driver, 'requestTextCompletionStream').mockResolvedValue({
                async *[Symbol.asyncIterator]() {
                    yield completion;
                },
            });
            try {
                if (mode === 'blocking') {
                    const result = await driver._execute('test', { model: 'test' });
                    expect(result.result).toEqual(completion.result);
                    expect(result.tool_use).toEqual(completion.tool_use);
                } else {
                    const stream =
                        mode === 'streaming'
                            ? new DefaultCompletionStream(driver, 'test', { model: 'test' })
                            : new FallbackCompletionStream(driver, 'test', { model: 'test' });
                    for await (const _chunk of stream) {
                        /* consume */
                    }
                    expect(stream.completion?.result).toEqual(completion.result);
                    expect(stream.completion?.tool_use).toEqual(completion.tool_use);
                }
            } finally {
                driver.destroy();
            }
        },
    );
});

describe('DefaultCompletionStream audio history', () => {
    it('strips audio from the prompt of a partial completion when the provider stream fails', async () => {
        class FailingAudioDriver extends ThoughtsStreamDriver {
            override async requestTextCompletionStream(): Promise<DriverCompletionStream> {
                return super.requestTextCompletionStream('failed');
            }
        }
        const prompt = [
            {
                type: 'message',
                role: 'user',
                content: [{ type: 'input_audio', audio_url: 'data:audio/wav;base64,secret-audio' }],
            },
        ];
        const stream = new DefaultCompletionStream(new FailingAudioDriver({}), prompt as unknown as string, {
            model: 'test',
        });

        await expect(async () => {
            for await (const _chunk of stream) {
                // drain
            }
        }).rejects.toThrow('provider failed after usage');
        expect(stream.completion?.token_usage?.prompt).toBe(10);
        expect(JSON.stringify(stream.completion?.prompt)).not.toContain('secret-audio');
        expect(JSON.stringify(stream.completion?.prompt)).toContain('[Audio file omitted from history]');
    });
});

describe('typed parts', () => {
    const image = 'data:image/png;base64,AAAA';
    const providerChunks: CompletionResult[][] = [
        [{ type: 'thoughts', value: 'first ' }],
        [
            { type: 'thoughts', value: 'thought' },
            { type: 'text', value: 'Hello' },
        ],
        [{ type: 'text', value: '' }],
        [{ type: 'text', value: ' world' }],
        [{ type: 'image', value: image }],
        [{ type: 'thoughts', value: 'again' }],
        [{ type: 'json', value: { a: 1 } }],
        [{ type: 'thoughts', value: 'last' }],
        [{ type: 'video', value: 'gs://bucket/one.mp4' }],
        [{ type: 'text', value: 'end' }],
    ];
    // What the string iterator yielded before parts() existed, chunk by chunk.
    const streamedStrings = [
        'first ',
        'thought\nHello',
        ' world',
        '\n[Image: data:image...]\n',
        'again',
        '{"a":1}',
        'last',
        '\n[Video: gs://bucket/one.mp4]\n',
        'end',
    ];
    const fallbackString =
        'first thought\nHello world[Image: data:image...]again{"a":1}last[Video: gs://bucket/one.mp4]end';

    function createStream(mode: 'streaming' | 'fallback', chunks: CompletionResult[][] = providerChunks) {
        const driver = new ThoughtsStreamDriver({});
        vi.spyOn(driver, 'requestTextCompletion').mockResolvedValue({ result: chunks.flat() });
        vi.spyOn(driver, 'requestTextCompletionStream').mockResolvedValue({
            async *[Symbol.asyncIterator]() {
                // Drivers extend the results they are given, so each stream gets its own.
                for (const result of structuredClone(chunks)) yield { result };
            },
        });
        return mode === 'streaming'
            ? new DefaultCompletionStream(driver, 'test', { model: 'test' })
            : new FallbackCompletionStream(driver, 'test', { model: 'test' });
    }

    async function collect<T>(source: AsyncIterable<T>): Promise<T[]> {
        const items: T[] = [];
        for await (const item of source) items.push(item);
        return items;
    }

    function joinDeltas(parts: CompletionStreamPart[]): string {
        return parts.map((part) => ('delta' in part ? part.delta : '')).join('');
    }

    it.each([
        ['streaming', streamedStrings],
        ['fallback', [fallbackString]],
    ] as const)('keeps the exact strings of the %s iterator', async (mode, expected) => {
        await expect(collect(createStream(mode))).resolves.toEqual(expected);
        await expect(collect(leaseCompletionStream(createStream(mode), () => undefined))).resolves.toEqual(expected);
    });

    it.each(['streaming', 'fallback'] as const)('carries the same text in the %s parts', async (mode) => {
        const strings = await collect(createStream(mode));
        const stream = createStream(mode);
        const parts = await collect(stream.parts());

        expect(joinDeltas(parts)).toBe(strings.join(''));
        expect(parts.every((part) => 'delta' in part && part.delta)).toBe(true);
        expect(stream.completion?.result.at(-1)).toEqual({ type: 'text', value: 'end' });
    });

    it('numbers a new part each time the type changes, and ends reasoning with the line break', async () => {
        await expect(collect(createStream('streaming', providerChunks.slice(0, 6)).parts())).resolves.toEqual([
            { type: 'reasoning', index: 0, delta: 'first ' },
            { type: 'reasoning', index: 0, delta: 'thought' },
            { type: 'reasoning', index: 0, delta: '\n' },
            { type: 'text', index: 1, delta: 'Hello' },
            { type: 'text', index: 1, delta: ' world' },
            { type: 'text', index: 1, delta: '\n[Image: data:image...]\n' },
            { type: 'reasoning', index: 2, delta: 'again' },
        ]);
    });

    it('numbers from 0 the first part that has text, after an empty delta of another type', async () => {
        const chunks: CompletionResult[][] = [
            [{ type: 'text', value: '' }],
            [{ type: 'thoughts', value: 'why' }],
            [{ type: 'text', value: 'Hello' }],
        ];

        await expect(collect(createStream('streaming', chunks))).resolves.toEqual(['why', '\nHello']);
        await expect(collect(createStream('streaming', chunks).parts())).resolves.toEqual([
            { type: 'reasoning', index: 0, delta: 'why' },
            { type: 'reasoning', index: 0, delta: '\n' },
            { type: 'text', index: 1, delta: 'Hello' },
        ]);
    });

    it('keeps yielding one empty string for an empty fallback completion, and no part', async () => {
        await expect(collect(createStream('fallback', []))).resolves.toEqual(['']);
        await expect(collect(createStream('fallback', []).parts())).resolves.toEqual([]);
    });

    it('keeps the strings of a driver that yields plain strings', async () => {
        const chunks = [{ result: [{ type: 'thoughts', value: 'why' }] }, 'plain', 'text'];
        const create = () => {
            const driver = new ThoughtsStreamDriver({});
            vi.spyOn(driver, 'requestTextCompletionStream').mockResolvedValue({
                async *[Symbol.asyncIterator]() {
                    for (const chunk of chunks) yield chunk as CompletionChunkObject;
                },
            });
            return new DefaultCompletionStream(driver, 'test', { model: 'test' });
        };

        await expect(collect(create())).resolves.toEqual(['why', 'plain', 'text']);
        await expect(collect(create().parts())).resolves.toEqual([
            { type: 'reasoning', index: 0, delta: 'why' },
            { type: 'text', index: 1, delta: 'plain' },
            { type: 'text', index: 1, delta: 'text' },
        ]);
    });

    it('forwards parts through the lease and releases it at the end', async () => {
        const release = vi.fn();
        const parts = await collect(
            readCompletionStreamParts(leaseCompletionStream(createStream('streaming'), release)),
        );

        expect(parts[0]).toEqual({ type: 'reasoning', index: 0, delta: 'first ' });
        expect(release).toHaveBeenCalled();
    });

    it('stops the provider stream when the reader of the parts stops', async () => {
        const closed = vi.fn();
        const driver = new ThoughtsStreamDriver({});
        vi.spyOn(driver, 'requestTextCompletionStream').mockResolvedValue({
            async *[Symbol.asyncIterator]() {
                try {
                    yield { result: [{ type: 'text', value: 'one' }] };
                    yield { result: [{ type: 'text', value: 'two' }] };
                } finally {
                    closed();
                }
            },
        });
        const release = vi.fn();
        const stream = leaseCompletionStream(new DefaultCompletionStream(driver, 'test', { model: 'test' }), release);
        for await (const _part of readCompletionStreamParts(stream)) break;

        expect(closed).toHaveBeenCalled();
        expect(release).toHaveBeenCalled();
    });

    it('reads a stream once, as strings or as parts', async () => {
        const stream = createStream('streaming');
        await collect(stream.parts());
        expect(() => stream[Symbol.asyncIterator]()).toThrow('can only be consumed once');
    });

    it('reads a stream without a typed view as one text part', async () => {
        const stream: CompletionStream = {
            completion: undefined,
            cancel: async () => undefined,
            async *[Symbol.asyncIterator]() {
                yield 'a';
                yield 'b';
            },
        };
        await expect(collect(readCompletionStreamParts(stream))).resolves.toEqual([
            { type: 'text', index: 0, delta: 'a' },
            { type: 'text', index: 0, delta: 'b' },
        ]);
    });
});
