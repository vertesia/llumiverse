import type { Decisions } from '@google/genai';
import { type DataSource, DECISION_INPUT_NOT_SUPPORTED, LlumiverseError, PromptRole } from '@llumiverse/common';
import { describe, expect, it, vi } from 'vitest';
import {
    buildGeminiDecisionRequest,
    fromGeminiDecision,
    toGeminiDecisionInput,
    toGeminiDecisionModel,
    toGeminiDecisionQuestions,
} from './decisions.js';
import { VertexAIDriver } from './index.js';

function source(mime_type: string, text: string, name = 'file'): DataSource {
    return {
        name,
        mime_type,
        getURL: async () => `memory://${name}`,
        getURI: async () => `memory://${name}`,
        getStream: async () =>
            new ReadableStream<Uint8Array>({
                start(controller) {
                    controller.enqueue(new TextEncoder().encode(text));
                    controller.close();
                },
            }),
    };
}

const base64 = (text: string) => Buffer.from(text).toString('base64');

describe('Gemini decision input', () => {
    it('puts system and safety text first, ends each text with a blank line, and skips negative segments', async () => {
        const input = await toGeminiDecisionInput(
            [
                { role: PromptRole.user, content: 'Classify this.' },
                { role: PromptRole.system, content: 'You classify documents.' },
                { role: PromptRole.safety, content: 'Never guess.' },
                { role: PromptRole.negative, content: 'ignored' },
            ],
            'gemini-decision-2',
        );
        expect(input).toEqual([
            { type: 'text', text: 'You classify documents.\n\n' },
            { type: 'text', text: 'IMPORTANT: Never guess.\n\n' },
            { type: 'text', text: 'Classify this.\n\n' },
        ]);
    });

    it('carries images, PDFs, audio and video inline, and inlines text files', async () => {
        const input = await toGeminiDecisionInput(
            [
                {
                    role: PromptRole.user,
                    content: 'Which type?',
                    files: [
                        source('image/png', 'png'),
                        source('application/pdf', 'pdf'),
                        source('audio/mpeg', 'mp3'),
                        source('video/mp4', 'mp4'),
                        source('text/plain', 'plain text'),
                        source('', 'unknown'),
                    ],
                },
            ],
            'gemini-decision-2',
        );
        expect(input).toEqual([
            { type: 'image', data: base64('png'), mime_type: 'image/png' },
            { type: 'document', data: base64('pdf'), mime_type: 'application/pdf' },
            { type: 'audio', data: base64('mp3'), mime_type: 'audio/mpeg' },
            { type: 'video', data: base64('mp4'), mime_type: 'video/mp4' },
            { type: 'text', text: 'plain text\n\n' },
            { type: 'image', data: base64('unknown'), mime_type: 'image/jpeg' },
            { type: 'text', text: 'Which type?\n\n' },
        ]);
    });

    it('labels a tool result', async () => {
        const input = await toGeminiDecisionInput(
            [{ role: PromptRole.tool, tool_use_id: 'call_1', content: '{"ok":true}' }],
            'gemini-decision-2',
        );
        expect(input).toEqual([
            { type: 'text', text: 'Result of tool call call_1:\n\n' },
            { type: 'text', text: '{"ok":true}\n\n' },
        ]);
    });

    it('reads a PDF whose media type carries parameters or capitals', async () => {
        const input = await toGeminiDecisionInput(
            [{ role: PromptRole.user, content: '', files: [source('Application/PDF; version=1.7', 'pdf')] }],
            'gemini-decision-2',
        );
        expect(input).toEqual([{ type: 'document', data: base64('pdf'), mime_type: 'application/pdf' }]);
    });

    it('passes a Cloud Storage file by URI and reads a stored text file into text', async () => {
        const stored = (mime_type: string, text: string, uri: string): DataSource => ({
            ...source(mime_type, text),
            getURI: async () => uri,
        });
        const input = await toGeminiDecisionInput(
            [
                {
                    role: PromptRole.user,
                    content: '',
                    files: [
                        stored('application/pdf', 'unread', 'gs://bucket/scan.pdf'),
                        stored('text/plain', 'stored notes', 'gs://bucket/notes.txt'),
                    ],
                },
            ],
            'gemini-decision-2',
        );
        expect(input).toEqual([
            { type: 'document', uri: 'gs://bucket/scan.pdf', mime_type: 'application/pdf' },
            { type: 'text', text: 'stored notes\n\n' },
        ]);
    });

    it('takes the type the source resolves when its stream opens', async () => {
        const download = source('image/png', 'pdf', 'scan.png');
        const getStream = download.getStream;
        download.getStream = async () => {
            (download as { mime_type: string }).mime_type = 'application/pdf';
            return getStream();
        };
        const input = await toGeminiDecisionInput(
            [{ role: PromptRole.user, content: '', files: [download] }],
            'gemini-decision-2',
        );
        expect(input).toEqual([{ type: 'document', data: base64('pdf'), mime_type: 'application/pdf' }]);
    });

    it('reads a stored file of a generic type inline, where its download resolves the type', async () => {
        const download: DataSource = {
            ...source('application/octet-stream', 'pdf', 'scan'),
            getURI: async () => 'https://storage.googleapis.com/bucket/scan',
        };
        const getStream = download.getStream;
        download.getStream = async () => {
            (download as { mime_type: string }).mime_type = 'application/pdf';
            return getStream();
        };
        const input = await toGeminiDecisionInput(
            [{ role: PromptRole.user, content: '', files: [download] }],
            'gemini-decision-2',
        );
        expect(input).toEqual([{ type: 'document', data: base64('pdf'), mime_type: 'application/pdf' }]);
    });

    it('chooses the block of a stored text file from the type its download resolves', async () => {
        const download: DataSource = {
            ...source('text/plain', 'pdf', 'scan.txt'),
            getURI: async () => 'gs://bucket/scan.txt',
        };
        const getStream = download.getStream;
        download.getStream = async () => {
            (download as { mime_type: string }).mime_type = 'application/pdf';
            return getStream();
        };
        const input = await toGeminiDecisionInput(
            [{ role: PromptRole.user, content: '', files: [download] }],
            'gemini-decision-2',
        );
        expect(input).toEqual([{ type: 'document', data: base64('pdf'), mime_type: 'application/pdf' }]);
    });

    it('applies the audio cap to a stored file whose download resolves to audio', async () => {
        const download: DataSource = {
            ...source('application/octet-stream', '', 'call'),
            getURI: async () => 'gs://bucket/call',
            getStream: async () => {
                (download as { mime_type: string }).mime_type = 'audio/mpeg';
                return new ReadableStream<Uint8Array>({
                    start(controller) {
                        controller.enqueue(new Uint8Array(30_000_000));
                        controller.close();
                    },
                });
            },
        };
        await expect(
            toGeminiDecisionInput([{ role: PromptRole.user, content: '', files: [download] }], 'gemini-decision-2'),
        ).rejects.toMatchObject({ name: DECISION_INPUT_NOT_SUPPORTED, message: expect.stringMatching(/25000000/) });
    });

    it('lets a byte-order mark decide the encoding of UTF-16 text', async () => {
        const utf16be: DataSource = {
            ...source('text/plain; charset=UTF-16', '', 'note.txt'),
            getStream: async () =>
                new ReadableStream<Uint8Array>({
                    start(controller) {
                        controller.enqueue(new Uint8Array([0xfe, 0xff, 0x00, 0x41, 0x00, 0x42]));
                        controller.close();
                    },
                }),
        };
        expect(
            await toGeminiDecisionInput(
                [{ role: PromptRole.user, content: '', files: [utf16be] }],
                'gemini-decision-2',
            ),
        ).toEqual([{ type: 'text', text: 'AB\n\n' }]);
    });

    it('decodes text in its declared charset, and refuses one it cannot decode', async () => {
        const latin1: DataSource = {
            ...source('text/plain; charset=ISO-8859-1', '', 'menu.txt'),
            getStream: async () =>
                new ReadableStream<Uint8Array>({
                    start(controller) {
                        controller.enqueue(new Uint8Array([0x43, 0x61, 0x66, 0xe9]));
                        controller.close();
                    },
                }),
        };
        expect(
            await toGeminiDecisionInput([{ role: PromptRole.user, content: '', files: [latin1] }], 'gemini-decision-2'),
        ).toEqual([{ type: 'text', text: 'Café\n\n' }]);
        await expect(
            toGeminiDecisionInput(
                [{ role: PromptRole.user, content: '', files: [source('text/plain; charset=x-unknown', 'x')] }],
                'gemini-decision-2',
            ),
        ).rejects.toMatchObject({ name: DECISION_INPUT_NOT_SUPPORTED });
    });

    it('stops reading audio past its tighter inline limit, whatever the case of its type', async () => {
        const audio: DataSource = {
            ...source('Audio/MPEG', '', 'call.mp3'),
            getStream: async () =>
                new ReadableStream<Uint8Array>({
                    start(controller) {
                        controller.enqueue(new Uint8Array(30_000_000));
                        controller.close();
                    },
                }),
        };
        await expect(
            toGeminiDecisionInput([{ role: PromptRole.user, content: '', files: [audio] }], 'gemini-decision-2'),
        ).rejects.toMatchObject({ name: DECISION_INPUT_NOT_SUPPORTED, message: expect.stringMatching(/25000000/) });
    });

    it('stops reading media past the inline limit for one request', async () => {
        const chunk = new Uint8Array(60_000_000);
        const big = (name: string): DataSource => ({
            ...source('video/mp4', '', name),
            getStream: async () =>
                new ReadableStream<Uint8Array>({
                    start(controller) {
                        controller.enqueue(chunk);
                        controller.close();
                    },
                }),
        });
        await expect(
            toGeminiDecisionInput(
                [{ role: PromptRole.user, content: 'Which type?', files: [big('a'), big('b'), big('c')] }],
                'gemini-decision-2',
            ),
        ).rejects.toMatchObject({
            name: DECISION_INPUT_NOT_SUPPORTED,
            message: expect.stringMatching(/exceeds the 150000000 byte limit at c/),
        });
    });

    it('fails with a typed error on a file type the endpoint cannot carry', async () => {
        const conversion = toGeminiDecisionInput(
            [{ role: PromptRole.user, content: '', files: [source('application/zip', 'zip', 'archive.zip')] }],
            'gemini-decision-2',
        );
        await expect(conversion).rejects.toBeInstanceOf(LlumiverseError);
        await expect(conversion).rejects.toMatchObject({ name: DECISION_INPUT_NOT_SUPPORTED, code: 400 });
    });
});

describe('Gemini decision questions', () => {
    it('keys questions by name and maps each type', () => {
        expect(
            toGeminiDecisionQuestions([
                { type: 'boolean', name: 'is_invoice', instructions: 'Is it an invoice?' },
                {
                    type: 'choice',
                    name: 'document_type',
                    instructions: 'Which type?',
                    options: [{ value: 'invoice', description: 'A bill' }, { value: 'other' }],
                },
                {
                    type: 'score',
                    name: 'quality',
                    instructions: 'How legible?',
                    levels: [{ label: 'poor', description: 'Hard to read' }, { label: 'good' }],
                },
            ]),
        ).toEqual({
            is_invoice: { type: 'noul', instructions: 'Is it an invoice?' },
            document_type: { type: 'choice', instructions: 'Which type?', criteria: { invoice: 'A bill', other: '' } },
            quality: { type: 'score', instructions: 'How legible?', criteria: ['poor: Hard to read', 'good'] },
        });
    });

    it('sends the bare model name, which is the only form Vertex accepts', async () => {
        expect(toGeminiDecisionModel('publishers/google/models/gemini-decision-2')).toBe('gemini-decision-2');
        const request = await buildGeminiDecisionRequest({
            model: 'locations/global/publishers/google/models/gemini-decision-2',
            input: [{ role: PromptRole.user, content: 'x' }],
            questions: [{ type: 'boolean', name: 'q', instructions: 'Is it x?' }],
        });
        expect(request.model).toBe('gemini-decision-2');
    });
});

describe('Gemini decision answers', () => {
    const questions = [
        { type: 'boolean' as const, name: 'is_invoice', instructions: 'Is it an invoice?' },
        {
            type: 'choice' as const,
            name: 'document_type',
            instructions: 'Which type?',
            options: [{ value: 'invoice' }, { value: 'other' }],
        },
        {
            type: 'score' as const,
            name: 'quality',
            instructions: 'How legible?',
            levels: [{ label: 'poor' }, { label: 'fair' }, { label: 'good' }],
        },
    ];

    it('maps answers in question order, with level labels and token usage', () => {
        const response: Decisions.CreateDecisionResponse = {
            answers: {
                quality: {
                    type: 'score',
                    score: 1.7,
                    confidence: 0.6,
                    legend: { '0': 'poor', '1': 'fair', '2': 'good' },
                    probabilities: { '0': 0.1, '1': 0.1, '2': 0.8 },
                },
                document_type: {
                    type: 'choice',
                    choice: 'invoice',
                    confidence: 0.97,
                    probabilities: { invoice: 0.97, other: 0.03 },
                },
                is_invoice: { type: 'noul', noul: 0.95, confidence: 0.95 },
            },
            usage: { total_input_tokens: 73, total_output_tokens: 0, total_tokens: 73 },
        };
        expect(fromGeminiDecision(response, questions, 'gemini-decision-2')).toEqual({
            model: 'gemini-decision-2',
            answers: [
                { type: 'boolean', name: 'is_invoice', probability: 0.95 },
                {
                    type: 'choice',
                    name: 'document_type',
                    value: 'invoice',
                    confidence: 0.97,
                    probabilities: { invoice: 0.97, other: 0.03 },
                },
                {
                    type: 'score',
                    name: 'quality',
                    score: 1.7,
                    label: 'good',
                    confidence: 0.6,
                    probabilities: { poor: 0.1, fair: 0.1, good: 0.8 },
                },
            ],
            token_usage: { prompt: 73, result: 0, total: 73 },
        });
    });

    it('turns a blocked input into a refusal for every question', () => {
        const result = fromGeminiDecision(
            { prompt_feedback: { block_reason: 'safety' } },
            questions,
            'gemini-decision-2',
        );
        expect(result.answers).toEqual([
            { type: 'refusal', name: 'is_invoice' },
            { type: 'refusal', name: 'document_type' },
            { type: 'refusal', name: 'quality' },
        ]);
    });

    it('leaves out a question the response does not answer', () => {
        const result = fromGeminiDecision(
            { answers: { is_invoice: { type: 'noul', noul: 0.2, confidence: 0.8 } } },
            questions,
            'gemini-decision-2',
        );
        expect(result.answers).toEqual([{ type: 'boolean', name: 'is_invoice', probability: 0.2 }]);
        expect(result.token_usage).toBeUndefined();
    });

    it('does not read an answer from the prototype for a question named like an Object member', () => {
        const result = fromGeminiDecision(
            { answers: {} },
            [{ type: 'boolean', name: 'constructor', instructions: 'Is it?' }],
            'gemini-decision-2',
        );
        expect(result.answers).toEqual([]);
    });
});

describe('Gemini decision calls', () => {
    const options = { input: [{ role: PromptRole.user, content: 'An invoice' }], questions: [] };

    /** A driver whose decisions client records the request options instead of calling Vertex. */
    function driver(region: string, httpTimeout?: { headersTimeout: number; bodyTimeout: number }) {
        const vertex = new VertexAIDriver({ project: 'test', region, ...(httpTimeout ? { httpTimeout } : {}) });
        const create = vi.fn(
            async (_request: unknown, _options: { fetch_options?: { signal?: AbortSignal }; retries?: unknown }) => ({
                decisions: {},
            }),
        );
        (vertex as unknown as { decisionsClient: unknown }).decisionsClient = { decisions: { create } };
        return { vertex, create };
    }

    it('refuses a location other than global instead of sending the input there', async () => {
        const regional = driver('us-central1');
        // The typed error callers already route to execute(): nothing reached the provider.
        await expect(regional.vertex.decide({ ...options, model: 'gemini-decision-2' })).rejects.toMatchObject({
            name: DECISION_INPUT_NOT_SUPPORTED,
            message: expect.stringContaining('locations/global/gemini-decision-2'),
        });
        const named = driver('global');
        await expect(
            named.vertex.decide({ ...options, model: 'locations/europe-west4/gemini-decision-2' }),
        ).rejects.toThrow(/runs in europe-west4/);
        await expect(
            named.vertex.decide({
                ...options,
                model: 'projects/p/locations/europe-west4/publishers/google/models/gemini-decision-2',
            }),
        ).rejects.toThrow(/runs in europe-west4/);
        expect(regional.create).not.toHaveBeenCalled();
        expect(named.create).not.toHaveBeenCalled();
    });

    it('runs at global when the model ID names it, whatever the driver region', async () => {
        const { vertex, create } = driver('us-central1');
        await vertex.decide({ ...options, model: 'locations/global/publishers/google/models/gemini-decision-2' });
        expect(create.mock.calls[0][0]).toMatchObject({ model: 'gemini-decision-2' });
        // A failed decision is the caller's cue to fall back: SDK retries would only delay it past the deadline.
        expect(create.mock.calls[0][1]).toMatchObject({ retries: { strategy: 'none' } });
    });

    it('keeps the request deadline when the caller passes a signal', async () => {
        const { vertex, create } = driver('global', { headersTimeout: 20, bodyTimeout: 20 });
        const caller = new AbortController();
        await vertex.decide({ ...options, model: 'gemini-decision-2' }, caller.signal);
        const signal = create.mock.calls[0][1].fetch_options?.signal;
        expect(signal).toBeDefined();
        expect(signal).not.toBe(caller.signal);
        await vi.waitFor(() => expect(signal?.aborted).toBe(true), { timeout: 1000 });
        expect(caller.signal.aborted).toBe(false);
    });

    it('runs the request in the per-call HTTP scope, so per-call transport timeouts apply', async () => {
        const { vertex, create } = driver('global');
        const scope = vi.spyOn(vertex, 'createExecutionHttpAgentScope');
        const httpTimeout = { connectTimeout: 1000, headersTimeout: 2000, bodyTimeout: 3000 };
        await vertex.decide({ ...options, model: 'gemini-decision-2', httpTimeout });
        expect(scope).toHaveBeenCalledWith(expect.objectContaining({ httpTimeout }), false);
        expect(create).toHaveBeenCalledOnce();
    });

    it('adds no deadline when the timeouts are disabled, and keeps the SDK from adding its own', async () => {
        for (const caller of [new AbortController().signal, undefined]) {
            const { vertex, create } = driver('global', { headersTimeout: 0, bodyTimeout: 0 });
            await vertex.decide({ ...options, model: 'gemini-decision-2' }, caller);
            // The SDK applies its own timeout only when no signal is set.
            const signal = create.mock.calls[0][1].fetch_options?.signal;
            expect(signal).toBeDefined();
            await new Promise((resolve) => setTimeout(resolve, 20));
            expect(signal?.aborted).toBe(false);
        }
    });

    it('aborts the request when the caller cancels', async () => {
        const { vertex, create } = driver('global');
        const caller = new AbortController();
        await vertex.decide({ ...options, model: 'gemini-decision-2' }, caller.signal);
        const signal = create.mock.calls[0][1].fetch_options?.signal;
        caller.abort();
        expect(signal?.aborted).toBe(true);
    });
});
