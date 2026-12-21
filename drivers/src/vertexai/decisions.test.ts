import type { Decisions } from '@google/genai';
import { type DataSource, DECISION_INPUT_NOT_SUPPORTED, LlumiverseError, PromptRole } from '@llumiverse/common';
import { describe, expect, it } from 'vitest';
import {
    buildGeminiDecisionRequest,
    fromGeminiDecision,
    toGeminiDecisionInput,
    toGeminiDecisionModel,
    toGeminiDecisionQuestions,
} from './decisions.js';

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
            { type: 'text', text: 'plain text' },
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
});
