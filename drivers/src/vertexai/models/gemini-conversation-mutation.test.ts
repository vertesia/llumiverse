/**
 * Unit tests for the Gemini conversation mutation bug fix.
 *
 * Bug: When tools=[] is passed but the conversation contains functionCall/functionResponse
 * parts from prior turns, getGeminiPayload() was doing:
 *
 *   prompt.contents = convertGeminiFunctionPartsToText(prompt.contents);
 *
 * Since prompt.contents is the same object reference as the caller's conversation array,
 * this permanently corrupted the stored conversation with "[Tool call: ...]" text markers.
 * On the next turn the model would see those markers in context and echo them as literal output.
 *
 * Fix: use a local `payloadContents` variable so the caller's conversation is never mutated.
 */

import { type Content, FinishReason } from '@google/genai';
import {
    type DataSource,
    type ExecutionOptions,
    getConversationMeta,
    PromptRole,
    type PromptSegment,
    type VertexAIGeminiOptions,
} from '@llumiverse/core';
import { describe, expect, it, vi } from 'vitest';
import type { GenerateContentPrompt, VertexAIDriver } from '../index.js';
import {
    convertGeminiFunctionPartsToText,
    GeminiModelDefinition,
    getGeminiPayload,
    normalizeVertexAIResolvedServiceTier,
    resolveVertexAIServiceTier,
} from './gemini.js';

// ---------------------------------------------------------------------------
// Pure function tests — no driver needed
// ---------------------------------------------------------------------------

describe('resolveVertexAIServiceTier', () => {
    it('uses the deprecated flex alias when service_tier is absent', () => {
        expect(resolveVertexAIServiceTier({ _option_id: 'vertexai-gemini', flex: true })).toBe('flex');
        expect(resolveVertexAIServiceTier({ _option_id: 'vertexai-gemini', flex: false })).toBeUndefined();
    });

    it('gives service_tier precedence over the deprecated flex alias', () => {
        expect(
            resolveVertexAIServiceTier({
                _option_id: 'vertexai-gemini',
                service_tier: 'future-tier',
                flex: true,
            }),
        ).toBe('future-tier');
    });
});

describe('normalizeVertexAIResolvedServiceTier', () => {
    it.each([
        ['ON_DEMAND', 'default'],
        ['ON_DEMAND_PRIORITY', 'priority'],
        ['ON_DEMAND_FLEX', 'flex'],
        ['PROVISIONED_THROUGHPUT', 'provisioned'],
        ['TRAFFIC_TYPE_UNSPECIFIED', undefined],
    ])('maps %s to %s', (trafficType, expected) => {
        expect(normalizeVertexAIResolvedServiceTier(trafficType)).toBe(expected);
    });
});

describe('convertGeminiFunctionPartsToText', () => {
    it('does not mutate the input array', () => {
        const original = [
            {
                role: 'model',
                parts: [{ functionCall: { name: 'plan', args: { task: 'write tests' } } }],
            },
            {
                role: 'user',
                parts: [{ functionResponse: { name: 'plan', response: { output: 'done' } } }],
            },
        ];
        const originalItemRefs = original.map((c) => c);
        const originalPartRefs = original.map((c) => c.parts[0]);

        const result = convertGeminiFunctionPartsToText(original);

        // Result must be a different array
        expect(result).not.toBe(original);
        // Original items must be unchanged (same references, not mutated)
        original.forEach((item, i) => {
            expect(item).toBe(originalItemRefs[i]);
            expect(item.parts[0]).toBe(originalPartRefs[i]);
        });
        // Original functionCall part must still be a functionCall, not text
        expect(original[0].parts[0]).toHaveProperty('functionCall');
        expect(original[0].parts[0]).not.toHaveProperty('text');
        expect(original[1].parts[0]).toHaveProperty('functionResponse');
        expect(original[1].parts[0]).not.toHaveProperty('text');
    });

    it('converts functionCall parts to the expected text format', () => {
        const contents = [
            {
                role: 'model',
                parts: [{ functionCall: { name: 'get_weather', args: { location: 'Paris' } } }],
            },
        ];

        const result = convertGeminiFunctionPartsToText(contents);

        expect(result[0].parts?.[0]).toEqual({
            text: '[Tool call: get_weather({"location":"Paris"})]',
        });
    });

    it('converts functionResponse parts to the expected text format', () => {
        const contents = [
            {
                role: 'user',
                parts: [{ functionResponse: { name: 'get_weather', response: { temperature: '15°C' } } }],
            },
        ];

        const result = convertGeminiFunctionPartsToText(contents);

        expect(result[0].parts?.[0]).toEqual({
            text: '[Tool result for get_weather: {"temperature":"15°C"}]',
        });
    });

    it('leaves non-function parts intact', () => {
        const textPart = { text: 'Hello world' };
        const contents = [{ role: 'user', parts: [textPart] }];

        const result = convertGeminiFunctionPartsToText(contents);

        expect(result[0].parts?.[0]).toBe(textPart);
    });
});

describe('Gemini thinking configuration', () => {
    const prompt = { contents: [{ role: 'user' as const, parts: [{ text: 'Hello' }] }] };

    it('omits thinkingConfig when Gemini 2.5 Flash thinking is disabled by default', () => {
        const payload = getGeminiPayload({ model: 'publishers/google/models/gemini-2.5-flash' }, prompt);

        expect(payload.config?.thinkingConfig).toBeUndefined();
    });

    it('sends a zero thinking budget to disable thinking', () => {
        const payload = getGeminiPayload(
            {
                model: 'publishers/google/models/gemini-2.5-flash',
                model_options: {
                    _option_id: 'vertexai-gemini',
                    thinking_budget_tokens: 0,
                },
            },
            prompt,
        );

        expect(payload.config?.thinkingConfig).toEqual({ includeThoughts: false, thinkingBudget: 0 });
    });

    it('includes thought summaries when Gemini thinking is enabled', () => {
        const payload = getGeminiPayload(
            {
                model: 'publishers/google/models/gemini-2.5-flash',
                model_options: {
                    _option_id: 'vertexai-gemini',
                    thinking_budget_tokens: 128,
                },
            },
            prompt,
        );

        expect(payload.config?.thinkingConfig).toEqual({ includeThoughts: true, thinkingBudget: 128 });
    });
});

// ---------------------------------------------------------------------------
// Integration-level tests — verify the driver does not mutate the conversation
// ---------------------------------------------------------------------------

function makeContentsWithFunctionParts() {
    return [
        { role: 'model', parts: [{ functionCall: { name: 'plan', args: { task: 'test' } } }] },
        { role: 'user', parts: [{ functionResponse: { name: 'plan', response: { result: 'ok' } } }] },
    ];
}

function makeDriver(overrides: {
    generateContent?: (request?: unknown) => Promise<unknown>;
    generateContentStream?: (request?: unknown) => Promise<AsyncIterable<unknown>>;
}) {
    return {
        logger: { warn: () => {}, info: () => {}, error: () => {} },
        getGoogleGenAIClient: () => ({
            models: {
                generateContent: overrides.generateContent ?? (async () => ({})),
                generateContentStream: overrides.generateContentStream ?? (async () => (async function* () {})()),
            },
        }),
    } as unknown as VertexAIDriver;
}

const mockNonStreamingResponse = {
    usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5, totalTokenCount: 15 },
    candidates: [
        {
            finishReason: FinishReason.STOP,
            content: { role: 'model', parts: [{ text: 'Summary.' }] },
            safetyRatings: [],
        },
    ],
};

const mockStreamingChunk = {
    usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5, totalTokenCount: 15 },
    candidates: [
        {
            finishReason: FinishReason.STOP,
            content: { role: 'model', parts: [{ text: 'Summary.' }] },
            safetyRatings: [],
        },
    ],
};

describe('GeminiModelDefinition - no conversation mutation', () => {
    it('preserves signatures on arbitrary Parts and empty terminal Parts across JSON roundtrip', async () => {
        const modelDef = new GeminiModelDefinition('gemini-3-flash');
        const nativeContent = {
            role: 'model',
            parts: [
                { text: 'plan', thought: true, thoughtSignature: 'thought-signature' },
                {
                    functionCall: { name: 'first', args: { value: 1 } },
                    thoughtSignature: 'call-signature',
                },
                { text: 'answer', thoughtSignature: 'text-signature' },
                { text: '', thoughtSignature: 'terminal-signature' },
            ],
        };
        const requests: unknown[] = [];
        const driver = makeDriver({
            generateContent: async (request) => {
                requests.push(request);
                // A fresh copy per response, as the SDK returns: the driver stamps call ids on the response
                // in place, and the next request must echo the native content without those generated ids.
                return {
                    usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
                    candidates: [
                        { finishReason: FinishReason.STOP, content: structuredClone(nativeContent), safetyRatings: [] },
                    ],
                };
            },
        });
        const first = await modelDef.requestTextCompletion(
            driver,
            { contents: [{ role: 'user', parts: [{ text: 'question' }] }] },
            {
                model: 'publishers/google/models/gemini-3-flash',
                tools: [
                    { name: 'first', input_schema: { type: 'object' } },
                    { name: 'second', input_schema: { type: 'object' } },
                ],
                stripTextMaxTokens: 1,
                stripImagesAfterTurns: 0,
            },
        );
        expect(first.result).toEqual([
            { type: 'thoughts', value: 'plan' },
            { type: 'text', value: 'answer' },
        ]);

        const persisted = JSON.parse(JSON.stringify(first.conversation));
        await modelDef.requestTextCompletion(
            driver,
            {
                contents: [
                    {
                        role: 'user',
                        parts: [
                            { functionResponse: { name: 'first', response: { output: 'one' } } },
                            { functionResponse: { name: 'second', response: { output: 'two' } } },
                        ],
                    },
                ],
            },
            {
                model: 'publishers/google/models/gemini-3-flash',
                conversation: persisted,
                tools: [
                    { name: 'first', input_schema: { type: 'object' } },
                    { name: 'second', input_schema: { type: 'object' } },
                ],
            },
        );
        expect(requests[1]).toMatchObject({ contents: expect.arrayContaining([nativeContent]) });

        const hidden = await modelDef.requestTextCompletion(
            driver,
            { contents: [{ role: 'user', parts: [{ text: 'hidden' }] }] },
            {
                model: 'publishers/google/models/gemini-3-flash',
                model_options: { _option_id: 'vertexai-gemini', include_thoughts: false },
            },
        );
        expect(hidden.result).toEqual([{ type: 'text', value: 'answer' }]);
        expect(JSON.stringify(hidden.conversation)).toContain('terminal-signature');
    });

    it('reconstructs streamed thought, parallel function-call, and terminal signatures in order', async () => {
        const modelDef = new GeminiModelDefinition('gemini-3-flash');
        const driver = makeDriver({
            generateContentStream: async () =>
                (async function* () {
                    yield {
                        candidates: [
                            {
                                content: {
                                    role: 'model',
                                    parts: [
                                        { text: 'plan ', thought: true },
                                        {
                                            functionCall: { name: 'first', args: { value: 1 } },
                                            thoughtSignature: 'first-signature',
                                        },
                                    ],
                                },
                            },
                        ],
                    };
                    yield {
                        usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 2, totalTokenCount: 3 },
                        candidates: [
                            {
                                finishReason: FinishReason.STOP,
                                content: {
                                    role: 'model',
                                    parts: [
                                        { text: 'continued', thought: true, thoughtSignature: 'thought-signature' },
                                        {
                                            functionCall: { name: 'second', args: { value: 2 } },
                                            thoughtSignature: 'second-signature',
                                        },
                                        { text: 'answer', thoughtSignature: 'answer-signature' },
                                        { text: '', thoughtSignature: 'terminal-signature' },
                                    ],
                                },
                                safetyRatings: [],
                            },
                        ],
                    };
                })(),
        });
        const stream = await modelDef.requestTextCompletionStream(
            driver,
            { contents: [{ role: 'user', parts: [{ text: 'question' }] }] },
            { model: 'publishers/google/models/gemini-3-flash' },
        );
        const results = [];
        for await (const chunk of stream) results.push(...chunk.result);
        const conversation = await stream.finalizeConversation?.();

        expect(results).toContainEqual({ type: 'thoughts', value: 'plan ' });
        expect(results).toContainEqual({ type: 'thoughts', value: 'continued' });
        // Each call keeps the id it was returned under, so its result can be paired with it.
        const GENERATED_CALL_ID = expect.stringMatching(/^llumiverse_call_/);
        expect(conversation).toMatchObject({
            _arrayConversation: expect.arrayContaining([
                {
                    role: 'model',
                    parts: [
                        { text: 'plan ', thought: true },
                        {
                            functionCall: { id: GENERATED_CALL_ID, name: 'first', args: { value: 1 } },
                            thoughtSignature: 'first-signature',
                        },
                        { text: 'continued', thought: true, thoughtSignature: 'thought-signature' },
                        {
                            functionCall: { id: GENERATED_CALL_ID, name: 'second', args: { value: 2 } },
                            thoughtSignature: 'second-signature',
                        },
                        { text: 'answer', thoughtSignature: 'answer-signature' },
                        { text: '', thoughtSignature: 'terminal-signature' },
                    ],
                },
            ]),
        });
    });

    it('prunes adjacent conversation content while preserving signed thought Parts', async () => {
        const modelDef = new GeminiModelDefinition('gemini-3-flash');
        const driver = makeDriver({
            generateContent: async () => ({
                usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
                candidates: [
                    {
                        finishReason: FinishReason.STOP,
                        content: {
                            role: 'model',
                            parts: [{ text: 'signed plan', thought: true, thoughtSignature: 'signed-plan' }],
                        },
                        safetyRatings: [],
                    },
                ],
            }),
        });

        const completion = await modelDef.requestTextCompletion(
            driver,
            {
                contents: [
                    {
                        role: 'user',
                        parts: [{ text: 'old tool output that should be truncated' }],
                    },
                ],
            },
            {
                model: 'publishers/google/models/gemini-3-flash',
                stripTextMaxTokens: 1,
                stripImagesAfterTurns: 0,
            },
        );

        const serialized = JSON.stringify(completion.conversation);
        expect(serialized).toContain('signed plan');
        expect(serialized).toContain('signed-plan');
        expect(serialized).toContain('[Content truncated - exceeded token limit]');

        const imageCompletion = await modelDef.requestTextCompletion(
            driver,
            {
                contents: [
                    {
                        role: 'user',
                        parts: [{ inlineData: { data: 'a'.repeat(1001), mimeType: 'image/png' } }],
                    },
                ],
            },
            {
                model: 'publishers/google/models/gemini-3-flash',
                stripImagesAfterTurns: 0,
            },
        );
        expect(JSON.stringify(imageCompletion.conversation)).toContain('[Image removed from conversation history]');

        const heartbeatCompletion = await modelDef.requestTextCompletion(
            driver,
            {
                contents: [{ role: 'user', parts: [{ text: '<heartbeat>old status</heartbeat>' }] }],
            },
            {
                model: 'publishers/google/models/gemini-3-flash',
                stripHeartbeatsAfterTurns: 0,
            },
        );
        expect(JSON.stringify(heartbeatCompletion.conversation)).toContain(
            '[Heartbeat removed from conversation history]',
        );
    });

    it('does not merge a signed streamed Part into an unsigned Part', async () => {
        const modelDef = new GeminiModelDefinition('gemini-3-flash');
        const driver = makeDriver({
            generateContentStream: async () =>
                (async function* () {
                    yield {
                        candidates: [{ content: { role: 'model', parts: [{ text: 'first ', thought: true }] } }],
                    };
                    yield {
                        candidates: [
                            {
                                finishReason: FinishReason.STOP,
                                content: {
                                    role: 'model',
                                    parts: [{ text: 'second', thought: true, thoughtSignature: 'signed-second' }],
                                },
                            },
                        ],
                    };
                })(),
        });

        const stream = await modelDef.requestTextCompletionStream(
            driver,
            { contents: [{ role: 'user', parts: [{ text: 'question' }] }] },
            { model: 'publishers/google/models/gemini-3-flash' },
        );
        for await (const _chunk of stream) {
            // Consume the stream so native finalization has all Parts.
        }
        const conversation = await stream.finalizeConversation?.();

        expect(conversation).toMatchObject({
            _arrayConversation: expect.arrayContaining([
                {
                    role: 'model',
                    parts: [
                        { text: 'first ', thought: true },
                        { text: 'second', thought: true, thoughtSignature: 'signed-second' },
                    ],
                },
            ]),
        });
    });

    it('createPrompt uses DataSource URIs directly for Gemini file data', async () => {
        const modelDef = new GeminiModelDefinition('gemini-2.0-flash');
        const file: DataSource = {
            name: 'doc.pdf',
            mime_type: 'application/pdf',
            getURI: vi.fn().mockResolvedValue('gs://test-bucket/doc.pdf'),
            getURL: vi.fn().mockResolvedValue('https://signed.example/doc.pdf'),
            getStream: vi.fn().mockResolvedValue(new ReadableStream()),
        };
        const segments: PromptSegment[] = [
            {
                role: PromptRole.user,
                files: [file],
            } as PromptSegment,
        ];
        const options: ExecutionOptions = { model: 'publishers/google/models/gemini-2.0-flash' };

        const prompt = await modelDef.createPrompt({} as VertexAIDriver, segments, options);

        expect(file.getURI).toHaveBeenCalledTimes(1);
        expect(file.getURL).not.toHaveBeenCalled();
        expect(file.getStream).not.toHaveBeenCalled();
        expect(prompt.contents[0].parts?.[0]).toEqual({
            fileData: {
                fileUri: 'gs://test-bucket/doc.pdf',
                mimeType: 'application/pdf',
            },
        });
    });

    describe('createPrompt with a file at an https URL', () => {
        const part = async (uri: string, mime_type: string) => {
            const file: DataSource = {
                name: 'input',
                mime_type,
                getURI: vi.fn().mockResolvedValue(uri),
                getURL: vi.fn().mockResolvedValue(uri),
                getStream: vi.fn().mockResolvedValue(new Blob(['bytes']).stream()),
            };
            const prompt = await new GeminiModelDefinition('gemini-nano-banana-3').createPrompt(
                {} as VertexAIDriver,
                [{ role: PromptRole.user, content: 'Draw a thumbnail.', files: [file] }],
                { model: 'publishers/google/models/gemini-nano-banana-3' },
            );
            return { part: prompt.contents[0].parts?.[1], file };
        };

        it.each([
            'https://www.youtube.com/watch?v=rjoMZyxncUI',
            'https://youtube.com/watch?v=rjoMZyxncUI&t=10s',
            'https://m.youtube.com/watch?v=rjoMZyxncUI',
            'https://youtu.be/rjoMZyxncUI',
            'https://www.youtube.com/shorts/rjoMZyxncUI',
        ])('sends the YouTube video %s by its URL, without reading it', async (uri) => {
            // A page URL has no extension, so the source reports a generic or an HTML type.
            for (const mime of ['application/octet-stream', 'text/html']) {
                const { part: sent, file } = await part(uri, mime);
                expect(sent).toEqual({ fileData: { fileUri: uri, mimeType: 'video/mp4' } });
                expect(file.getStream).not.toHaveBeenCalled();
            }
        });

        it('keeps a video type the source names', async () => {
            const { part: sent } = await part('https://youtu.be/rjoMZyxncUI', 'video/webm');
            expect(sent).toEqual({ fileData: { fileUri: 'https://youtu.be/rjoMZyxncUI', mimeType: 'video/webm' } });
        });

        it.each([
            'https://example.com/clip.mp4',
            'https://youtube.com.example.com/watch?v=x',
            'https://example.com/?u=https://www.youtube.com/watch?v=x',
            'http://www.youtube.com/watch?v=x',
            'https://notyoutube.com/watch?v=x',
        ])('still reads the bytes of %s', async (uri) => {
            const { part: sent, file } = await part(uri, 'video/mp4');
            expect(file.getStream).toHaveBeenCalledTimes(1);
            expect(sent).toEqual({
                inlineData: { data: Buffer.from('bytes').toString('base64'), mimeType: 'video/mp4' },
            });
        });
    });

    it('requestTextCompletion: does not mutate prompt.contents when tools=[] and conversation has function parts', async () => {
        const modelDef = new GeminiModelDefinition('gemini-2.0-flash');
        const originalContents = makeContentsWithFunctionParts();
        const contentsSnapshot = JSON.stringify(originalContents);

        const driver = makeDriver({ generateContent: async () => mockNonStreamingResponse });
        const prompt = { contents: originalContents, system: undefined } as unknown as GenerateContentPrompt;
        const options: ExecutionOptions = { model: 'publishers/google/models/gemini-2.0-flash', tools: [] };

        await modelDef.requestTextCompletion(driver, prompt, options);

        expect(JSON.stringify(originalContents)).toBe(contentsSnapshot);
        expect(originalContents[0].parts[0]).toHaveProperty('functionCall');
        expect(originalContents[1].parts[0]).toHaveProperty('functionResponse');
    });

    it('normalizes the transcription model finish reason', async () => {
        const modelDef = new GeminiModelDefinition('gemini-4-transcribe');
        const driver = makeDriver({
            generateContent: async () => ({
                candidates: [
                    {
                        finishReason: FinishReason.STOP,
                        content: { parts: [{ audioTranscription: { text: 'recognized words' } }] },
                    },
                ],
            }),
        });
        const prompt = {
            contents: [{ role: 'user', parts: [{ text: 'Transcribe this recording.' }] }],
            system: undefined,
        } as unknown as GenerateContentPrompt;

        const completion = await modelDef.requestTextCompletion(driver, prompt, {
            model: 'publishers/google/models/gemini-4-transcribe',
        });

        expect(completion.finish_reason).toBe('stop');
    });

    it('normalizes the speech synthesis model finish reason', async () => {
        const modelDef = new GeminiModelDefinition('gemini-4-tts');
        const driver = makeDriver({
            generateContent: async () => ({
                candidates: [
                    {
                        finishReason: FinishReason.STOP,
                        content: { parts: [{ inlineData: { mimeType: 'audio/pcm', data: 'AQIDBA==' } }] },
                    },
                ],
            }),
        });
        const prompt = {
            contents: [{ role: 'user', parts: [{ text: 'Say hello.' }] }],
            system: undefined,
        } as unknown as GenerateContentPrompt;

        const completion = await modelDef.requestTextCompletion(driver, prompt, {
            model: 'publishers/google/models/gemini-4-tts',
            store_audio: async (stream) => {
                await new Response(stream).arrayBuffer();
                return 'gs://bucket/speech.pcm';
            },
        });

        expect(completion.finish_reason).toBe('stop');
    });

    it('requestTextCompletionStream: does not mutate prompt.contents when tools=[] and conversation has function parts', async () => {
        const modelDef = new GeminiModelDefinition('gemini-2.0-flash');
        const originalContents = makeContentsWithFunctionParts();
        const contentsSnapshot = JSON.stringify(originalContents);

        const driver = makeDriver({
            generateContentStream: async () =>
                (async function* () {
                    yield mockStreamingChunk;
                })(),
        });
        const prompt = { contents: originalContents, system: undefined } as unknown as GenerateContentPrompt;
        const options: ExecutionOptions = { model: 'publishers/google/models/gemini-2.0-flash', tools: [] };

        const stream = await modelDef.requestTextCompletionStream(driver, prompt, options);
        // Drain the stream to trigger all processing
        for await (const _chunk of stream) {
            /* noop */
        }

        expect(JSON.stringify(originalContents)).toBe(contentsSnapshot);
        expect(originalContents[0].parts[0]).toHaveProperty('functionCall');
        expect(originalContents[1].parts[0]).toHaveProperty('functionResponse');
    });
});

describe('Nano Banana image requests', () => {
    it.each(['gemini-nano-banana-2.1', 'gemini-nano-banana-3'])(
        'uses image configuration without sampling for %s',
        (model) => {
            const payload = getGeminiPayload(
                {
                    model,
                    result_schema: { type: 'object' },
                    model_options: {
                        _option_id: 'vertexai-gemini',
                        temperature: 1,
                        top_p: 0.9,
                        top_k: 40,
                        seed: 42,
                        image_size: '2K',
                        image_aspect_ratio: '16:9',
                        effort: 'minimal',
                    },
                },
                { contents: [{ role: 'user', parts: [{ text: 'Draw a banana.' }] }] },
            );
            expect(payload.config).toMatchObject({
                responseModalities: ['TEXT', 'IMAGE'],
                imageConfig: { imageSize: '2K', aspectRatio: '16:9' },
                thinkingConfig: { thinkingLevel: 'MINIMAL' },
            });
            for (const key of ['temperature', 'topP', 'topK', 'seed', 'logprobs', 'responseJsonSchema']) {
                expect(payload.config?.[key as keyof NonNullable<typeof payload.config>]).toBeUndefined();
            }
        },
    );

    const nanoBanana3Config = (model_options: Partial<VertexAIGeminiOptions>) =>
        getGeminiPayload(
            { model: 'gemini-nano-banana-3', model_options: { _option_id: 'vertexai-gemini', ...model_options } },
            { contents: [{ role: 'user', parts: [{ text: 'Draw a banana.' }] }] },
        ).config;

    it('sends Nano Banana 3 size, background and task', () => {
        expect(
            nanoBanana3Config({ image_size: '8K', image_aspect_ratio: '8:1', image_background: 'TRANSPARENT' }),
        ).toMatchObject({
            responseModalities: ['TEXT', 'IMAGE'],
            imageConfig: { imageSize: '8K', aspectRatio: '8:1', background: 'TRANSPARENT' },
        });
        expect(nanoBanana3Config({ image_task: 'SVG_LAYERING' })).toMatchObject({
            responseModalities: ['TEXT', 'IMAGE'],
            imageConfig: { task: 'SVG_LAYERING' },
        });
    });

    describe('upscale task', () => {
        const image = { inlineData: { mimeType: 'image/jpeg', data: 'aW1hZ2U=' } };
        const storedImage = { fileData: { mimeType: 'image/png', fileUri: 'gs://bucket/input.png' } };
        const withTask = (contents: Content[], image_task: VertexAIGeminiOptions['image_task']) =>
            getGeminiPayload(
                {
                    model: 'gemini-nano-banana-3',
                    model_options: { _option_id: 'vertexai-gemini', image_task, image_size: '4K' },
                },
                { contents },
            );
        const upscale = (contents: Content[]) => withTask(contents, 'UPSCALE');

        it.each<[string, Content[]]>([
            ['one image', [{ role: 'user', parts: [image] }]],
            ['several images, inline and stored', [{ role: 'user', parts: [image, storedImage] }]],
            ['blank text beside the image', [{ role: 'user', parts: [image, { text: ' \n' }] }]],
            [
                'wording in earlier messages only',
                [
                    { role: 'user', parts: [{ text: 'Draw a banana.' }] },
                    { role: 'model', parts: [{ text: 'Here it is.' }, image] },
                    { role: 'user', parts: [image] },
                ],
            ],
        ])('sends %s', (_name, contents) => {
            const payload = upscale(contents);
            expect(payload.config?.imageConfig).toMatchObject({ task: 'UPSCALE', imageSize: '4K' });
            expect(payload.contents).toEqual(contents);
        });

        it.each<[string, Content[], RegExp]>([
            ['text beside the image', [{ role: 'user', parts: [image, { text: 'Upscale this.' }] }], /images only/],
            ['text and no image', [{ role: 'user', parts: [{ text: 'Upscale.' }] }], /images only/],
            ['no image', [{ role: 'user', parts: [{ text: ' ' }] }], /at least one image/],
            [
                'an image in an earlier message only',
                [
                    { role: 'user', parts: [image] },
                    { role: 'model', parts: [image] },
                    { role: 'user', parts: [] },
                ],
                /at least one image/,
            ],
            [
                'a file that is not an image',
                [{ role: 'user', parts: [{ inlineData: { mimeType: 'application/pdf', data: 'cGRm' } }] }],
                /at least one image/,
            ],
            ['no message', [], /at least one image/],
        ])('rejects %s before sending', (_name, contents, message) => {
            expect(() => upscale(contents)).toThrow(message);
        });

        it('leaves other tasks alone', () => {
            const contents = [{ role: 'user', parts: [{ text: 'Draw a banana.' }] }];
            expect(withTask(contents, 'SVG_LAYERING').config?.imageConfig).toMatchObject({ task: 'SVG_LAYERING' });
            expect(withTask(contents, undefined).contents).toEqual(contents);
        });
    });

    describe('media_resolution', () => {
        const image = { inlineData: { mimeType: 'image/png', data: 'aW1hZ2U=' } };
        const storedImage = { fileData: { mimeType: 'image/jpeg', fileUri: 'gs://bucket/input.jpg' } };
        // The provider rejects the ultra high level on anything but an image.
        const pdf = { inlineData: { mimeType: 'application/pdf', data: 'cGRm' } };
        const video = { fileData: { mimeType: 'video/mp4', fileUri: 'gs://bucket/input.mp4' } };
        const contents = [
            { role: 'user', parts: [image, pdf, { text: 'Make it blue.' }] },
            { role: 'model', parts: [{ text: 'Done.' }, image] },
            { role: 'user', parts: [storedImage, video, { text: 'Now compare.' }] },
        ];
        const payload = (model: string, media_resolution?: string) =>
            getGeminiPayload(
                { model, model_options: { _option_id: 'vertexai-gemini', media_resolution } as VertexAIGeminiOptions },
                { contents },
            );
        const partLevels = (sent: ReturnType<typeof payload>) =>
            (sent.contents as typeof contents).flatMap((content) =>
                content.parts.map((part) => (part as { mediaResolution?: { level: string } }).mediaResolution?.level),
            );

        it.each(['gemini-nano-banana-3', 'gemini-3.5-flash'])('sends a request-wide level for %s', (model) => {
            for (const level of ['low', 'medium', 'high']) {
                const sent = payload(model, level);
                expect(sent.config?.mediaResolution).toBe(`MEDIA_RESOLUTION_${level.toUpperCase()}`);
                expect(partLevels(sent).filter(Boolean)).toEqual([]);
            }
        });

        it.each(['gemini-nano-banana-3', 'gemini-3.5-flash'])(
            'sends nothing when the option is unset or not a level, for %s',
            (model) => {
                for (const level of [undefined, 'constructor', 'toString']) {
                    const sent = payload(model, level);
                    expect(sent.config?.mediaResolution).toBeUndefined();
                    expect(partLevels(sent).filter(Boolean)).toEqual([]);
                }
            },
        );

        it.each(['gemini-nano-banana-3', 'gemini-3.5-flash'])(
            'reads images at ultra high and the other media at high for %s',
            (model) => {
                const sent = payload(model, 'ultra_high');
                expect(sent.config?.mediaResolution).toBe('MEDIA_RESOLUTION_HIGH');
                const ultra = 'MEDIA_RESOLUTION_ULTRA_HIGH';
                expect(partLevels(sent)).toEqual([
                    ...[ultra, undefined, undefined],
                    ...[undefined, ultra],
                    ...[ultra, undefined, undefined],
                ]);
                // The caller's conversation is stored and replayed with other options: it stays as it was.
                expect(JSON.stringify(contents)).not.toContain('mediaResolution');
            },
        );
    });

    it.each([false, true])(
        'writes images to Cloud Storage and returns their URIs (streaming=%s)',
        async (streaming) => {
            const candidates = [
                {
                    content: {
                        role: 'model',
                        parts: [
                            // Interim thinking images, inline or stored, are not part of the answer.
                            { text: 'Planning the layout.', thought: true },
                            { inlineData: { mimeType: 'image/png', data: 'aW50ZXJpbQ==' }, thought: true },
                            {
                                fileData: { mimeType: 'image/png', fileUri: 'gs://out/prefix/thoughtimage_1.png' },
                                thought: true,
                            },
                            { text: 'Here it is.' },
                            { fileData: { mimeType: 'image/png', fileUri: 'gs://out/prefix/image_1.png' } },
                        ],
                    },
                    finishReason: FinishReason.STOP,
                },
            ];
            const usageMetadata = { promptTokenCount: 5, candidatesTokenCount: 10, totalTokenCount: 15 };
            const request = vi.fn();
            const driver = makeDriver({
                generateContent: async (payload: unknown) => {
                    request(payload);
                    return { candidates, usageMetadata };
                },
                generateContentStream: async (payload: unknown) => {
                    request(payload);
                    return (async function* () {
                        yield { candidates, usageMetadata };
                    })();
                },
            });
            const model = new GeminiModelDefinition('gemini-nano-banana-3');
            const prompt = { contents: [{ role: 'user', parts: [{ text: 'Draw a banana.' }] }] };
            const options: ExecutionOptions = {
                model: 'publishers/google/models/gemini-nano-banana-3',
                output_storage_uri: 'gs://out/prefix/',
            };
            let results: unknown[] = [];
            if (streaming) {
                const stream = await model.requestTextCompletionStream(driver, prompt, options);
                for await (const chunk of stream) results = results.concat(chunk.result ?? []);
            } else {
                results = (await model.requestTextCompletion(driver, prompt, options)).result;
            }
            expect(request.mock.calls[0][0].config.generationOutputConfig).toEqual({
                outputUriPrefix: 'gs://out/prefix/',
            });
            expect(results).toEqual([
                { type: 'thoughts', value: 'Planning the layout.' },
                { type: 'text', value: 'Here it is.' },
                { type: 'image', value: 'gs://out/prefix/image_1.png' },
            ]);
            // Without a storage prefix images stay inline, and a text model never gets one.
            expect(nanoBanana3Config({})).not.toHaveProperty('generationOutputConfig');
            const textPayload = getGeminiPayload(
                { model: 'gemini-3.5-flash', output_storage_uri: 'gs://out/prefix/' },
                prompt,
            );
            expect(textPayload.config).not.toHaveProperty('generationOutputConfig');
        },
    );

    it('sends custom dimensions as the image size and leaves the aspect ratio to the provider', () => {
        expect(
            nanoBanana3Config({ image_width: 1536, image_height: 768, image_aspect_ratio: '16:9' })?.imageConfig,
        ).toMatchObject({ imageSize: '1536x768', aspectRatio: '16:9' });
        expect(() => nanoBanana3Config({ image_width: 1536 })).toThrow('must be set together');
        expect(() => nanoBanana3Config({ image_height: 768 })).toThrow('must be set together');
        expect(() => nanoBanana3Config({ image_width: 1536, image_height: 768, image_size: '2K' })).toThrow(
            'cannot be combined',
        );
    });

    it('ignores unpaired image dimensions on a model that sends no image configuration', () => {
        const payload = getGeminiPayload(
            { model: 'gemini-3.5-flash', model_options: { _option_id: 'vertexai-gemini', image_width: 1536 } },
            { contents: [{ role: 'user', parts: [{ text: 'Hello.' }] }] },
        );
        expect(payload.config?.imageConfig).toBeUndefined();
    });

    describe('binary mask editing', () => {
        const image = (name: string): DataSource => ({
            name,
            mime_type: 'image/png',
            getURI: vi.fn().mockResolvedValue(`gs://test-bucket/${name}`),
            getURL: vi.fn(),
            getStream: vi.fn(),
        });
        const createPrompt = (model: string, segments: PromptSegment[]) =>
            new GeminiModelDefinition(model).createPrompt({} as VertexAIDriver, segments, {
                model: `publishers/google/models/${model}`,
            });
        const fileData = (name: string) => ({ fileUri: `gs://test-bucket/${name}`, mimeType: 'image/png' });

        it.each([
            ['gemini-nano-banana-3', false],
            ['gemini-nano-banana-3', true],
            ['gemini-nano-banana-3.5', false],
            ['gemini-nano-banana-4', false],
        ])('tags the mask and the first image of the user turn for %s (mask first: %s)', async (model, first) => {
            const user = {
                role: PromptRole.user,
                content: 'Replace the masked area with a lamp.',
                files: [image('room.png'), image('lamp.png')],
            };
            const mask = { role: PromptRole.mask, content: '', files: [image('mask.png')] };
            const prompt = await createPrompt(model, first ? [mask, user] : [user, mask]);
            expect(prompt.contents).toEqual([
                {
                    role: 'user',
                    parts: [
                        { text: 'Replace the masked area with a lamp.' },
                        { fileData: fileData('room.png'), imageMetadata: { referenceType: 'BASE_IMAGE' } },
                        { fileData: fileData('lamp.png') },
                        { fileData: fileData('mask.png'), imageMetadata: { referenceType: 'MASK' } },
                    ],
                },
            ]);
        });

        it('attaches the mask to the turn that holds the image, not a later text turn', async () => {
            const prompt = await createPrompt('gemini-nano-banana-3', [
                { role: PromptRole.user, content: '', files: [image('room.png')] },
                { role: PromptRole.user, content: 'Replace the masked area with a lamp.' },
                { role: PromptRole.mask, content: '', files: [image('mask.png')] },
            ]);
            expect(prompt.contents).toEqual([
                {
                    role: 'user',
                    parts: [
                        { fileData: fileData('room.png'), imageMetadata: { referenceType: 'BASE_IMAGE' } },
                        { fileData: fileData('mask.png'), imageMetadata: { referenceType: 'MASK' } },
                    ],
                },
                { role: 'user', parts: [{ text: 'Replace the masked area with a lamp.' }] },
            ]);
        });

        it('keeps the mask in the current turn when earlier turns are part of the prompt', async () => {
            const prompt = await createPrompt('gemini-nano-banana-3', [
                { role: PromptRole.user, content: 'Draw a room.', files: [image('reference.png')] },
                { role: PromptRole.assistant, content: 'Done.' },
                { role: PromptRole.user, content: 'Now change this area.' },
                { role: PromptRole.mask, content: '', files: [image('mask.png')] },
            ]);
            expect(prompt.contents).toEqual([
                { role: 'user', parts: [{ text: 'Draw a room.' }, { fileData: fileData('reference.png') }] },
                { role: 'model', parts: [{ text: 'Done.' }] },
                {
                    role: 'user',
                    parts: [
                        { text: 'Now change this area.' },
                        { fileData: fileData('mask.png'), imageMetadata: { referenceType: 'MASK' } },
                    ],
                },
            ]);
        });

        it('sends a mask on its own when the image to edit is in the conversation', async () => {
            const prompt = await createPrompt('gemini-nano-banana-3', [
                { role: PromptRole.mask, content: 'Replace this area.', files: [image('mask.png')] },
            ]);
            expect(prompt.contents).toEqual([
                {
                    role: 'user',
                    parts: [
                        { text: 'Replace this area.' },
                        { fileData: fileData('mask.png'), imageMetadata: { referenceType: 'MASK' } },
                    ],
                },
            ]);
        });

        it('tags no base image when the mask segment has no file', async () => {
            const prompt = await createPrompt('gemini-nano-banana-3', [
                { role: PromptRole.user, content: 'Edit.', files: [image('room.png')] },
                { role: PromptRole.mask, content: 'note' },
            ]);
            expect(prompt.contents[0].parts).toEqual([
                { text: 'Edit.' },
                { fileData: fileData('room.png') },
                { text: 'note' },
            ]);
        });

        it('leaves mask segments untagged for models without mask editing', async () => {
            const prompt = await createPrompt('gemini-nano-banana-2.1', [
                { role: PromptRole.user, content: 'Edit.', files: [image('room.png')] },
                { role: PromptRole.mask, content: '', files: [image('mask.png')] },
            ]);
            expect(prompt.contents).toEqual([
                { role: 'user', parts: [{ text: 'Edit.' }, { fileData: fileData('room.png') }] },
                { role: 'user', parts: [{ fileData: fileData('mask.png') }] },
            ]);
        });
    });

    it.each([false, true])('routes image requests globally (streaming=%s)', async (streaming) => {
        const driver = makeDriver({ generateContent: async () => mockNonStreamingResponse });
        const getClient = vi.spyOn(driver, 'getGoogleGenAIClient');
        const model = new GeminiModelDefinition('gemini-nano-banana-2.1');
        const prompt = { contents: [{ role: 'user', parts: [{ text: 'Draw a banana.' }] }] };
        const options: ExecutionOptions = {
            model: 'locations/us-central1/publishers/google/models/gemini-nano-banana-2.1',
        };
        if (streaming) await model.requestTextCompletionStream(driver, prompt, options);
        else await model.requestTextCompletion(driver, prompt, options);
        expect(getClient).toHaveBeenCalledWith('global', undefined, undefined);
    });
});

describe('GeminiModelDefinition - turn count', () => {
    it.each([false, true])('counts turns from the stored conversation (streaming: %s)', async (streaming) => {
        const modelDef = new GeminiModelDefinition('gemini-3-flash');
        const driver = makeDriver({
            generateContent: async () => structuredClone(mockNonStreamingResponse),
            generateContentStream: async () =>
                (async function* () {
                    yield structuredClone(mockStreamingChunk);
                })(),
        });
        const image = { inlineData: { data: 'a'.repeat(1001), mimeType: 'image/png' } };
        let conversation: unknown;
        for (const turn of [1, 2, 3]) {
            const prompt = { contents: [{ role: 'user', parts: [{ text: `turn ${turn}` }, image] }] };
            const options = {
                model: 'publishers/google/models/gemini-3-flash',
                conversation,
                stripImagesAfterTurns: 3,
            };
            if (streaming) {
                const stream = await modelDef.requestTextCompletionStream(driver, prompt, options);
                for await (const _chunk of stream) {
                    // Consume the stream.
                }
                conversation = await (stream as { finalizeConversation: () => unknown }).finalizeConversation();
            } else {
                conversation = (await modelDef.requestTextCompletion(driver, prompt, options)).conversation;
            }
            expect(getConversationMeta(conversation).turnNumber).toBe(turn);
            // Images are kept for the turns before stripImagesAfterTurns, then removed.
            expect(JSON.stringify(conversation).includes('[Image removed from conversation history]')).toBe(turn >= 3);
        }
    });

    it('keeps images while the model is still calling tools', async () => {
        const modelDef = new GeminiModelDefinition('gemini-3-flash');
        const callResponse = (answer: boolean) => ({
            usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5, totalTokenCount: 15 },
            candidates: [
                {
                    finishReason: FinishReason.STOP,
                    content: {
                        role: 'model',
                        parts: [answer ? { text: 'Done.' } : { functionCall: { id: 'c1', name: 'look', args: {} } }],
                    },
                    safetyRatings: [],
                },
            ],
        });
        let answer = false;
        const driver = makeDriver({ generateContent: async () => callResponse(answer) });
        const image = { inlineData: { data: 'a'.repeat(1001), mimeType: 'image/png' } };
        const options = (conversation: unknown) => ({
            model: 'publishers/google/models/gemini-3-flash',
            conversation,
            stripImagesAfterTurns: 2,
            tools: [{ name: 'look', input_schema: { type: 'object' as const } }],
        });
        let conversation: unknown = (
            await modelDef.requestTextCompletion(
                driver,
                { contents: [{ role: 'user', parts: [{ text: 'Look.' }, image] }] },
                options(undefined),
            )
        ).conversation;
        // A new prompt each call: the driver adds the stored history to the prompt it is given.
        const toolResult = () => ({
            contents: [
                {
                    role: 'user',
                    parts: [{ functionResponse: { id: 'c1', name: 'look', response: {}, parts: [image] } }],
                },
            ],
        });
        for (const _turn of [2, 3]) {
            conversation = (await modelDef.requestTextCompletion(driver, toolResult(), options(conversation)))
                .conversation;
        }
        expect(JSON.stringify(conversation)).not.toContain('[Image removed from conversation history]');

        answer = true;
        conversation = (await modelDef.requestTextCompletion(driver, toolResult(), options(conversation))).conversation;
        expect(JSON.stringify(conversation)).not.toContain('a'.repeat(1001));
    });
});
