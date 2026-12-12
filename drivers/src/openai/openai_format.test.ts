/**
 * Unit tests for the Responses API prompt formatter, focused on attachments carried by a
 * tool result.
 *
 * A tool can hand back an image (a chart it rendered, a screenshot, an artifact it promoted
 * into the conversation). The Responses API represents that as a content list on
 * `function_call_output`; emitting only the text drops the image with no error, and the model
 * then insists it cannot see what it just asked for.
 */

import { type DataSource, type PromptOptions, PromptRole, type PromptSegment } from '@llumiverse/common';
import { describe, expect, it, vi } from 'vitest';
import {
    convertResponseItemsToChatMessages,
    formatOpenAIDebugPrompt,
    formatOpenAILikeMultimodalPrompt,
    omitUnreadableToolOutputParts,
} from './openai_format.js';

const OPTIONS = { model: 'gpt-5.6' } as unknown as PromptOptions;

function source(name: string, mimeType: string | undefined, bytes = [1, 2, 3]): DataSource {
    return {
        name,
        mime_type: mimeType as string,
        getStream: vi.fn().mockResolvedValue(
            new ReadableStream({
                start(controller) {
                    controller.enqueue(new Uint8Array(bytes));
                    controller.close();
                },
            }),
        ),
        getURL: vi.fn(),
        getURI: vi.fn(),
    } as unknown as DataSource;
}

function toolSegment(files?: DataSource[], content = '{"artifact_path":"out/plot.png"}'): PromptSegment {
    return { role: PromptRole.tool, tool_use_id: 'call_1', content, files } as unknown as PromptSegment;
}

function functionCallOutput(prompt: Awaited<ReturnType<typeof formatOpenAILikeMultimodalPrompt>>) {
    const item = prompt.find((i) => 'type' in i && i.type === 'function_call_output');
    if (!item) throw new Error('no function_call_output in prompt');
    return item as { call_id: string; output: string | Array<Record<string, unknown>> };
}

describe('formatOpenAILikeMultimodalPrompt - tool result attachments', () => {
    it('emits an image attached to a tool result as an input_image content part', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [toolSegment([source('plot.png', 'image/png')])],
            OPTIONS,
        );

        const output = functionCallOutput(prompt).output;
        expect(Array.isArray(output)).toBe(true);
        expect(output).toEqual([
            { type: 'input_text', text: '{"artifact_path":"out/plot.png"}' },
            { type: 'input_image', image_url: 'data:image/png;base64,AQID', detail: 'auto' },
        ]);
    });

    it('keeps the tool text first so the result reads before its attachments', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [toolSegment([source('a.png', 'image/png'), source('b.png', 'image/png')])],
            OPTIONS,
        );

        const output = functionCallOutput(prompt).output as Array<Record<string, unknown>>;
        expect(output.map((part) => part.type)).toEqual(['input_text', 'input_image', 'input_image']);
    });

    it('keeps the plain-string output when the tool result has no attachments', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt([toolSegment()], OPTIONS);

        expect(functionCallOutput(prompt).output).toBe('{"artifact_path":"out/plot.png"}');
    });

    it('omits the text part when a tool returns an attachment and no text', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [toolSegment([source('plot.png', 'image/png')], '')],
            OPTIONS,
        );

        expect(functionCallOutput(prompt).output).toEqual([
            { type: 'input_image', image_url: 'data:image/png;base64,AQID', detail: 'auto' },
        ]);
    });

    it('notes a media type the API cannot carry instead of mislabelling it as an image', async () => {
        // The tool-result attachment resolver lets audio/video through; sending either as
        // `input_image` is rejected by the API, which would fail the whole turn.
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [toolSegment([source('clip.mp4', 'video/mp4')])],
            OPTIONS,
        );

        expect(functionCallOutput(prompt).output).toBe(
            '{"artifact_path":"out/plot.png"}\n' +
                '[attachment omitted: clip.mp4 (video/mp4) — gpt-5.6 cannot read this type in a tool result]',
        );
    });

    it('still requires a tool_use_id', async () => {
        const segments = [{ role: PromptRole.tool, content: 'result' }] as unknown as PromptSegment[];

        await expect(formatOpenAILikeMultimodalPrompt(segments, OPTIONS)).rejects.toThrow(/tool use id/i);
    });
});

describe('formatOpenAILikeMultimodalPrompt - attachment types', () => {
    it('maps a PDF to input_file rather than input_image', async () => {
        const segments = [
            { role: PromptRole.user, content: 'Read this', files: [source('report.pdf', 'application/pdf')] },
        ] as unknown as PromptSegment[];

        const prompt = await formatOpenAILikeMultimodalPrompt(segments, OPTIONS);

        expect(prompt[0]).toMatchObject({
            content: [
                {
                    type: 'input_file',
                    filename: 'report.pdf',
                    file_data: 'data:application/pdf;base64,AQID',
                },
                { type: 'input_text', text: 'Read this' },
            ],
        });
    });

    it('inlines a text attachment as text', async () => {
        const segments = [
            { role: PromptRole.user, content: 'Read this', files: [source('notes.txt', 'text/plain', [104, 105])] },
        ] as unknown as PromptSegment[];

        const prompt = await formatOpenAILikeMultimodalPrompt(segments, OPTIONS);

        expect(prompt[0]).toMatchObject({
            content: [
                { type: 'input_text', text: 'hi' },
                { type: 'input_text', text: 'Read this' },
            ],
        });
    });

    it('assumes an image when the attachment has no mime type', async () => {
        const segments = [
            { role: PromptRole.user, content: 'Look', files: [source('unknown', undefined)] },
        ] as unknown as PromptSegment[];

        const prompt = await formatOpenAILikeMultimodalPrompt(segments, OPTIONS);

        expect(prompt[0]).toMatchObject({
            content: [
                { type: 'input_image', image_url: 'data:image/jpeg;base64,AQID', detail: 'auto' },
                { type: 'input_text', text: 'Look' },
            ],
        });
    });
});

describe('Responses tool output conversion to Chat Completions', () => {
    it.each([undefined, null, ''])('rejects a tool output without a usable call_id (%s)', (call_id) => {
        expect(() =>
            convertResponseItemsToChatMessages([{ type: 'function_call_output', call_id, output: 'result' }]),
        ).toThrow('without call_id');
    });

    it('preserves the call ID and output', () => {
        expect(
            convertResponseItemsToChatMessages([{ type: 'function_call_output', call_id: 'call_1', output: 'result' }]),
        ).toEqual([{ role: 'tool', tool_call_id: 'call_1', content: 'result' }]);
    });
});

describe('formatOpenAILikeMultimodalPrompt - tool result attachments the model cannot read', () => {
    it('replaces audio and bmp with a note in the tool output and keeps the png', async () => {
        const audio = source('report.wav', 'audio/wav');
        const bitmap = source('scan.bmp', 'image/bmp');
        const warn = vi.fn();
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [toolSegment([audio, bitmap, source('chart.png', 'image/png')], 'Fetched')],
            { ...OPTIONS, logger: { warn } },
        );

        expect(functionCallOutput(prompt).output).toEqual([
            {
                type: 'input_text',
                text:
                    'Fetched\n' +
                    '[attachment omitted: report.wav (audio/wav) — gpt-5.6 cannot read this type in a tool result]\n' +
                    '[attachment omitted: scan.bmp (image/bmp) — gpt-5.6 cannot read this type in a tool result]',
            },
            { type: 'input_image', image_url: 'data:image/png;base64,AQID', detail: 'auto' },
        ]);
        expect(audio.getStream).not.toHaveBeenCalled();
        expect(bitmap.getStream).not.toHaveBeenCalled();
        expect(warn).toHaveBeenCalledTimes(1);
    });

    it('keeps the plain-string output when every attachment was omitted', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [toolSegment([source('clip.mp4', 'video/mp4')], 'Fetched')],
            OPTIONS,
        );

        expect(functionCallOutput(prompt).output).toBe(
            'Fetched\n[attachment omitted: clip.mp4 (video/mp4) — gpt-5.6 cannot read this type in a tool result]',
        );
    });

    it('sends a kept attachment whose MIME type needs normalising instead of dropping it', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [toolSegment([source('chart.png', 'IMAGE/PNG'), source('report.pdf', 'application/pdf; charset=utf-8')])],
            OPTIONS,
        );

        expect(functionCallOutput(prompt).output).toEqual([
            { type: 'input_text', text: '{"artifact_path":"out/plot.png"}' },
            { type: 'input_image', image_url: 'data:image/png;base64,AQID', detail: 'auto' },
            { type: 'input_file', filename: 'report.pdf', file_data: 'data:application/pdf;base64,AQID' },
        ]);
    });
});

describe('convertResponseItemsToChatMessages - tool outputs with attachments', () => {
    it('keeps the tool message text-only and moves its images after the consecutive tool messages', () => {
        const image = 'data:image/png;base64,AQID';
        const messages = convertResponseItemsToChatMessages([
            {
                type: 'function_call_output',
                call_id: 'call_1',
                output: [
                    { type: 'input_text', text: 'Fetched' },
                    { type: 'input_image', image_url: image, detail: 'auto' },
                    { type: 'input_file', filename: 'report.pdf', file_data: 'data:application/pdf;base64,AQID' },
                ],
            },
            { type: 'function_call_output', call_id: 'call_2', output: 'done' },
            { role: 'user', content: 'Next' },
        ]);

        expect(messages).toEqual([
            {
                role: 'tool',
                tool_call_id: 'call_1',
                content:
                    'Fetched\n[Image 1 attached below]\n[attachment omitted: report.pdf (application/pdf) — a Chat Completions tool result cannot carry a file]',
            },
            { role: 'tool', tool_call_id: 'call_2', content: 'done' },
            {
                role: 'user',
                content: [
                    { type: 'text', text: 'Image 1 from tool result call_1:' },
                    { type: 'image_url', image_url: { url: image } },
                ],
            },
            { role: 'user', content: 'Next' },
        ]);
    });
});

describe('formatOpenAILikeMultimodalPrompt - models known to take no image', () => {
    it('replaces a tool-result image with a note for a text-only model of the provider', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [toolSegment([source('chart.png', 'image/png')], 'Fetched')],
            { model: 'openai.gpt-oss-120b', provider: 'bedrock_mantle', toolResultApi: 'openai_chat' } as never,
        );

        expect(functionCallOutput(prompt).output).toBe(
            'Fetched\n[attachment omitted: chart.png (image/png) — openai.gpt-oss-120b cannot read this type in a tool result]',
        );
    });
});

describe('omitUnreadableToolOutputParts', () => {
    const image = { type: 'input_image' as const, image_url: 'data:image/png;base64,AQID', detail: 'auto' as const };
    const pdf = { type: 'input_file' as const, filename: 'report.pdf', file_data: 'data:application/pdf;base64,AQID' };
    const items = [
        {
            type: 'function_call_output' as const,
            call_id: 'call_1',
            output: [{ type: 'input_text' as const, text: 'Fetched' }, image, pdf],
        },
    ];

    it('replaces stored parts the model cannot read and leaves the input untouched', () => {
        const warn = vi.fn();
        const result = omitUnreadableToolOutputParts(items, 'openai_chat', 'gpt-oss-120b', {
            provider: 'groq',
            logger: { warn },
        });

        expect(result).toEqual([
            {
                type: 'function_call_output',
                call_id: 'call_1',
                output: [
                    { type: 'input_text', text: 'Fetched' },
                    {
                        type: 'input_text',
                        text:
                            '[attachment omitted: image (image/png) — gpt-oss-120b cannot read this type in a tool result]\n' +
                            '[attachment omitted: report.pdf (application/pdf) — gpt-oss-120b cannot read this type in a tool result]',
                    },
                ],
            },
        ]);
        expect(items[0].output).toHaveLength(3);
        expect(warn).toHaveBeenCalledOnce();
    });

    it('returns the same items when every part is readable', () => {
        expect(omitUnreadableToolOutputParts(items, 'openai_responses', 'gpt-5.6', { provider: 'openai' })[0]).toBe(
            items[0],
        );
    });
});

describe('formatOpenAILikeMultimodalPrompt - audio input', () => {
    function userSegment(files: DataSource[], content = 'What is said?'): PromptSegment {
        return { role: PromptRole.user, content, files } as PromptSegment;
    }
    function options(model: string, provider = 'openai'): PromptOptions & { provider: string } {
        return { model, provider } as PromptOptions & { provider: string };
    }

    it('sends an audio file to GPT-6.3 Astra as an input_audio data URL in a user message', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [userSegment([source('call.mp3', 'audio/mpeg')])],
            options('gpt-6.3-astra'),
        );
        expect(prompt).toEqual([
            {
                type: 'message',
                role: 'user',
                content: [
                    { type: 'input_audio', audio_url: 'data:audio/mpeg;base64,AQID' },
                    { type: 'input_text', text: 'What is said?' },
                ],
            },
        ]);
    });

    it.each([
        ['audio/x-wav', 'audio/wav'],
        ['audio/mp3', 'audio/mpeg'],
        ['audio/x-m4a', 'audio/mp4'],
        ['audio/webm', 'audio/webm'],
        ['AUDIO/OGG; codecs=opus', 'audio/ogg'],
    ])('writes %s as the documented %s', async (mimeType, documented) => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [userSegment([source('clip', mimeType)])],
            options('gpt-6.3-astra'),
        );
        expect(JSON.stringify(prompt)).toContain(`"audio_url":"data:${documented};base64,AQID"`);
    });

    it.each(['gpt-6.4-astra', 'gpt-7-astra'])('sends audio to the later generation %s', async (model) => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [userSegment([source('call.wav', 'audio/wav')])],
            options(model),
        );
        expect(JSON.stringify(prompt)).toContain('"type":"input_audio"');
    });

    it('sends audio for the model family on an OpenAI-compatible Responses endpoint, which validates it', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [userSegment([source('call.wav', 'audio/wav')])],
            options('gpt-6.3-astra', 'openai_compatible'),
        );
        expect(JSON.stringify(prompt)).toContain('"type":"input_audio"');
    });

    it.each([
        ['gpt-6.2-astra', 'openai'],
        ['gpt-6.3-terra', 'openai'],
        ['gpt-5.6', 'openai'],
        ['gpt-6.2-astra', 'openai_compatible'],
        ['gpt-6.3-astra', 'azure_openai'],
        ['gpt-6.3-astra', 'azure_foundry'],
    ])('skips the audio file for %s on %s, as before, and logs it', async (model, provider) => {
        const audio = source('call.wav', 'audio/wav');
        const logger = { warn: vi.fn() };
        const prompt = await formatOpenAILikeMultimodalPrompt([userSegment([audio])], {
            ...options(model, provider),
            logger,
        });
        expect(prompt).toEqual([
            { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'What is said?' }] },
        ]);
        expect(audio.getStream).not.toHaveBeenCalled();
        expect(logger.warn).toHaveBeenCalledWith(
            {
                file_index: 0,
                mime_type: 'audio/wav',
                model,
                provider,
                role: PromptRole.user,
                reason: 'audio input is not known for this model and provider on the Responses API',
            },
            'Audio attachment not sent to the Responses API',
        );
    });

    it('rejects and cancels the stream when the caller aborts while the audio source starts opening', async () => {
        const controller = new AbortController();
        const cancel = vi.fn();
        const audio = {
            ...source('call.wav', 'audio/wav'),
            getStream: vi.fn(async () => {
                controller.abort(new Error('caller aborted'));
                return new ReadableStream<Uint8Array>({ cancel });
            }),
        } as DataSource;
        await expect(
            formatOpenAILikeMultimodalPrompt([userSegment([audio])], {
                ...options('gpt-6.3-astra'),
                signal: controller.signal,
            }),
        ).rejects.toThrow('caller aborted');
        await vi.waitFor(() => expect(cancel).toHaveBeenCalled());
    });

    it('stops waiting for an audio source that never opens when the caller aborts', async () => {
        const controller = new AbortController();
        let resolveStream: (stream: ReadableStream<Uint8Array>) => void = () => {};
        const cancel = vi.fn();
        const audio = {
            ...source('call.wav', 'audio/wav'),
            getStream: vi.fn(() => new Promise<ReadableStream<Uint8Array>>((resolve) => (resolveStream = resolve))),
        } as DataSource;
        const formatting = formatOpenAILikeMultimodalPrompt([userSegment([audio])], {
            ...options('gpt-6.3-astra'),
            signal: controller.signal,
        });
        await vi.waitFor(() => expect(audio.getStream).toHaveBeenCalled());
        controller.abort(new Error('caller aborted'));
        await expect(formatting).rejects.toThrow('caller aborted');

        // A stream that arrives after the abort is cancelled rather than left open.
        resolveStream(new ReadableStream({ cancel }));
        await vi.waitFor(() => expect(cancel).toHaveBeenCalled());
    });

    it('sets no local size limit, and recognises a routing variant', async () => {
        // 44 MiB of WAV is over OpenAI's documented 50 MiB data URL limit; the endpoint, not llumiverse, enforces it.
        const chunk = new Uint8Array(4 * 1024 * 1024);
        const large = (): DataSource =>
            ({
                ...source('long.wav', 'audio/wav'),
                getStream: vi.fn(async () => {
                    let sent = 0;
                    return new ReadableStream<Uint8Array>({
                        pull(controller) {
                            if (sent++ === 11) controller.close();
                            else controller.enqueue(chunk);
                        },
                    });
                }),
            }) as DataSource;
        const direct = await formatOpenAILikeMultimodalPrompt([userSegment([large()])], options('gpt-6.3-astra'));
        expect((direct[0] as { content: Array<{ type: string }> }).content[0].type).toBe('input_audio');
        const model = 'openai/gpt-6.3-astra:nitro';
        const compatible = await formatOpenAILikeMultimodalPrompt(
            [userSegment([large()])],
            options(model, 'openai_compatible'),
        );
        const part = (compatible[0] as { content: Array<{ type: string; audio_url?: string }> }).content[0];
        expect(part.type).toBe('input_audio');
        expect(part.audio_url?.length).toBeGreaterThan(50 * 1024 * 1024);
    });

    it('cancels the audio read when the caller aborts', async () => {
        const controller = new AbortController();
        let cancelled = false;
        const audio = {
            ...source('call.wav', 'audio/wav'),
            getStream: vi.fn().mockResolvedValue(
                new ReadableStream({
                    pull(streamController) {
                        streamController.enqueue(new Uint8Array([1, 2, 3]));
                        controller.abort(new Error('caller aborted'));
                    },
                    cancel() {
                        cancelled = true;
                    },
                }),
            ),
        } as DataSource;
        await expect(
            formatOpenAILikeMultimodalPrompt([userSegment([audio])], {
                ...options('gpt-6.3-astra'),
                signal: controller.signal,
            }),
        ).rejects.toThrow('caller aborted');
        expect(cancelled).toBe(true);
    });

    it('judges a deployment by its source model', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt([userSegment([source('call.wav', 'audio/wav')])], {
            ...options('my-deployment'),
            attachmentModel: 'gpt-6.3-astra',
        });
        expect(JSON.stringify(prompt)).toContain('"type":"input_audio"');
    });

    it('keeps audio out of assistant messages', async () => {
        const audio = source('reply.wav', 'audio/wav');
        const logger = { warn: vi.fn() };
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [{ role: PromptRole.assistant, content: 'Done.', files: [audio] } as PromptSegment],
            { ...options('gpt-6.3-astra'), logger },
        );
        expect(logger.warn).toHaveBeenCalledWith(
            expect.objectContaining({ reason: 'audio input is accepted only in user messages' }),
            'Audio attachment not sent to the Responses API',
        );
        expect(prompt).toEqual([
            { type: 'message', role: 'assistant', content: [{ type: 'input_text', text: 'Done.' }] },
        ]);
        expect(audio.getStream).not.toHaveBeenCalled();
    });

    it('rejects raw PCM, which needs a sample rate the file does not carry', async () => {
        await expect(
            formatOpenAILikeMultimodalPrompt(
                [userSegment([source('call.pcm', 'audio/pcm')])],
                options('gpt-6.3-astra'),
            ),
        ).rejects.toThrow('raw PCM needs a sample rate');
    });

    it.each(['data:audio/wav;base64,', 'DATA:AUDIO/WAV;BASE64,'])(
        'omits the audio of a debug prompt message that also holds a video reference (%s)',
        (prefix) => {
            const payload = 'QUJD'.repeat(1000);
            const video = { type: 'input_video_reference', video_id: 'video_1' };
            const prompt = [
                {
                    type: 'message',
                    role: 'user',
                    content: [
                        { type: 'input_audio', audio_url: `${prefix}${payload}` },
                        video,
                        { type: 'input_text', text: 'Hi' },
                    ],
                },
            ] as unknown as Parameters<typeof formatOpenAIDebugPrompt>[0];
            const [message] = formatOpenAIDebugPrompt(prompt) as unknown as Array<{ content: unknown[] }>;
            expect(JSON.stringify(message)).not.toContain('QUJD');
            expect(message.content[0]).toEqual({ type: 'input_audio', audio_url: '[audio omitted]' });
            expect(message.content[1]).toEqual(video);
            expect(message.content[2]).toEqual({ type: 'input_text', text: 'Hi' });
        },
    );

    it('omits the audio data URL in the debug prompt', async () => {
        const prompt = await formatOpenAILikeMultimodalPrompt(
            [
                userSegment([
                    source(
                        'call.wav',
                        'audio/wav',
                        Array.from({ length: 3000 }, (_, i) => i % 256),
                    ),
                ]),
            ],
            options('gpt-6.3-astra'),
        );
        const debug = JSON.stringify(formatOpenAIDebugPrompt(prompt));
        expect(debug).toContain('{"type":"input_audio","audio_url":"[audio omitted]"}');
        expect(debug).not.toContain('base64');
    });
});
