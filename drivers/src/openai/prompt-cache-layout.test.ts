import { Providers } from '@llumiverse/core';
import type OpenAI from 'openai';
import { describe, expect, it, vi } from 'vitest';
import { OpenAIResponsesDriverBase } from './index.js';

type Input = OpenAI.Responses.ResponseInputItem[];

class TestResponsesDriver extends OpenAIResponsesDriverBase {
    provider: OpenAIResponsesDriverBase['provider'];
    service: OpenAI;

    constructor(create: (request: unknown) => Promise<unknown>, provider: Providers = Providers.openai) {
        super({});
        // Bedrock Mantle and Vertex AI reach this code through their own drivers; the test only needs the name.
        this.provider = provider as OpenAIResponsesDriverBase['provider'];
        this.service = { responses: { create } } as unknown as OpenAI;
    }
}

function response() {
    return {
        id: 'response-1',
        status: 'completed',
        output: [
            { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'ok', annotations: [] }] },
        ],
        usage: { input_tokens: 10, output_tokens: 2, total_tokens: 12 },
    };
}

type Request = { input: Input; prompt_cache_options?: Record<string, unknown> };

async function send(
    input: Input,
    options: { model?: string; provider?: Providers; key?: string; cache_ttl?: '30m'; streaming?: boolean } = {},
): Promise<Request> {
    const create = vi.fn(async (request: unknown) =>
        (request as { stream?: boolean }).stream
            ? (async function* () {
                  yield { type: 'response.completed', sequence_number: 1, response: response() };
              })()
            : response(),
    );
    const driver = new TestResponsesDriver(create, options.provider);
    const executionOptions = {
        model: options.model ?? 'gpt-6-luna',
        prompt_cache_key: options.key,
        model_options: {
            _option_id: 'openai-thinking' as const,
            ...(options.cache_ttl && { cache_ttl: options.cache_ttl }),
        },
    };
    if (options.streaming) {
        for await (const _chunk of await driver.requestTextCompletionStream(input, executionOptions)) {
            // Consume the provider stream.
        }
    } else {
        await driver.requestTextCompletion(input, executionOptions);
    }
    return create.mock.calls[0][0] as Request;
}

/** Index of each input item that carries an explicit breakpoint on its last content part. */
function breakpoints(input: Input): number[] {
    return input.flatMap((item, index) => {
        const content = 'content' in item && Array.isArray(item.content) ? item.content : [];
        return content.some((part) => 'prompt_cache_breakpoint' in part) ? [index] : [];
    });
}

const system = { role: 'system' as const, content: 'Extract the fields of the document.' };
const source = { role: 'user' as const, content: 'Stable source document.' };
const task = { role: 'user' as const, content: 'Changing task.' };

describe('OpenAI prompt-cache layout', () => {
    describe('conversations keep the default implicit mode', () => {
        it.each([
            ['an agent key on a first turn', [system, source], 'agent-run-key'],
            ['an assistant turn', [system, source, { role: 'assistant' as const, content: 'answer' }, task], 'key'],
            [
                'a tool call and its result',
                [
                    system,
                    source,
                    { type: 'function_call' as const, call_id: 'c1', name: 'fetch', arguments: '{}' },
                    { type: 'function_call_output' as const, call_id: 'c1', output: 'result' },
                ],
                undefined,
            ],
        ] as const)('with %s', async (_name, input, key) => {
            for (const streaming of [false, true]) {
                const request = await send([...input] as Input, { key, streaming });
                expect(request.prompt_cache_options).toBeUndefined();
                expect(breakpoints(request.input)).toEqual([]);
            }
        });

        it('keeps caller breakpoints in a conversation without switching to explicit mode', async () => {
            const marked = {
                role: 'user' as const,
                content: [
                    {
                        type: 'input_text' as const,
                        text: 'stable',
                        prompt_cache_breakpoint: { mode: 'explicit' as const },
                    },
                ],
            };
            const request = await send([system, marked, { role: 'assistant', content: 'answer' }, task] as Input);
            expect(request.prompt_cache_options).toBeUndefined();
            expect(breakpoints(request.input)).toEqual([1]);
        });
    });

    describe('a single prompt writes only its reusable prefix', () => {
        it('marks the instructions of an unkeyed prompt', async () => {
            for (const streaming of [false, true]) {
                const request = await send([system, source, task], { streaming });
                expect(request.prompt_cache_options).toEqual({ mode: 'explicit' });
                expect(breakpoints(request.input)).toEqual([0]);
            }
        });

        it('marks the instructions and the source of a keyed prompt', async () => {
            const request = await send([system, source, task], { key: 'document-key' });
            expect(request.prompt_cache_options).toEqual({ mode: 'explicit' });
            expect(breakpoints(request.input)).toEqual([0, 1]);
        });

        it('marks the end of a block of several instruction messages', async () => {
            const developer = { role: 'developer' as const, content: 'Schema rules.' };
            const request = await send([system, developer, source, task], { key: 'document-key' });
            expect(breakpoints(request.input)).toEqual([1, 2]);
        });

        it('keeps implicit mode with the instructions marked for a keyed prompt without a separate source', async () => {
            const request = await send([system, source], { key: 'document-key' });
            expect(request.prompt_cache_options).toBeUndefined();
            expect(breakpoints(request.input)).toEqual([0]);
        });

        it('marks the last user message with an image or file as the source of a keyed prompt', async () => {
            const pages = {
                role: 'user' as const,
                content: [
                    { type: 'input_image' as const, image_url: 'data:image/png;base64,page', detail: 'auto' as const },
                    { type: 'input_text' as const, text: 'Page text.' },
                ],
            };
            const request = await send([system, source, pages, task] as Input, { key: 'document-key' });
            expect(request.prompt_cache_options).toEqual({ mode: 'explicit' });
            expect(breakpoints(request.input)).toEqual([0, 2]);
        });

        it('marks the last user message with audio as the source of a keyed prompt', async () => {
            const recording = {
                type: 'message' as const,
                role: 'user' as const,
                content: [
                    { type: 'input_audio' as const, audio_url: 'data:audio/wav;base64,call' },
                    { type: 'input_text' as const, text: 'Call transcript request.' },
                ],
            };
            const request = await send([system, source, recording, task] as Input, {
                model: 'gpt-6.3-astra',
                key: 'recording-key',
            });
            expect(request.prompt_cache_options).toEqual({ mode: 'explicit' });
            expect(breakpoints(request.input)).toEqual([0, 2]);
        });

        it('turns caching off for an unkeyed prompt with nothing reusable to mark', async () => {
            const request = await send([source, task]);
            expect(request.prompt_cache_options).toEqual({ mode: 'explicit' });
            expect(breakpoints(request.input)).toEqual([]);
        });

        it.each([
            ['a key', { key: 'document-key' }],
            ['a cache lifetime', { cache_ttl: '30m' as const }],
        ])(
            'keeps the default mode when the caller asked for caching with %s and nothing can be marked',
            async (_name, options) => {
                const request = await send([source], options);
                expect(request.prompt_cache_options?.mode).toBeUndefined();
                expect(breakpoints(request.input)).toEqual([]);
            },
        );

        it('keeps the default mode with the instructions marked when the caller sets a cache lifetime', async () => {
            const request = await send([system, source, task], { cache_ttl: '30m' });
            expect(request.prompt_cache_options).toEqual({ ttl: '30m' });
            expect(breakpoints(request.input)).toEqual([0]);
        });

        it('keeps caller breakpoints as the only ones and selects explicit mode', async () => {
            const marked = {
                role: 'user' as const,
                content: [
                    {
                        type: 'input_text' as const,
                        text: 'stable',
                        prompt_cache_breakpoint: { mode: 'explicit' as const },
                    },
                ],
            };
            const request = await send([system, marked, task] as Input, { key: 'document-key' });
            expect(request.prompt_cache_options).toEqual({ mode: 'explicit' });
            expect(breakpoints(request.input)).toEqual([1]);
        });

        it('does not change the caller prompt', async () => {
            const input: Input = [{ ...system }, { ...source }, { ...task }];
            const before = JSON.stringify(input);
            await send(input, { key: 'document-key' });
            expect(JSON.stringify(input)).toBe(before);
        });
    });

    describe('scope', () => {
        it.each([
            ['gpt-5.5', Providers.openai],
            ['gpt-4.1', Providers.openai],
            ['o3', Providers.openai],
            ['gpt-6-luna', Providers.openai_compatible],
            ['gpt-6-luna', Providers.vertexai],
            ['gpt-6-luna', Providers.xai],
        ])('leaves %s on %s to the provider default', async (model, provider) => {
            const request = await send([system, source, task], { model, provider, key: 'document-key' });
            expect(request.prompt_cache_options).toBeUndefined();
            expect(breakpoints(request.input)).toEqual([]);
        });

        it.each([
            ['gpt-5.6-sol', Providers.openai],
            ['gpt-6.2-astra', Providers.openai],
            ['gpt-7', Providers.openai],
            ['gpt-6-luna', Providers.azure_openai],
            ['deployment::gpt-6-luna', Providers.azure_foundry],
            ['openai.gpt-6-luna', Providers.bedrock_mantle],
        ])('applies to %s on %s', async (model, provider) => {
            const request = await send([system, source, task], { model, provider });
            expect(request.prompt_cache_options).toEqual({ mode: 'explicit' });
            expect(breakpoints(request.input)).toEqual([0]);
        });
    });
});
