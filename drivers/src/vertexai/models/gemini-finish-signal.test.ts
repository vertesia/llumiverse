/**
 * The last chunk of a complete Gemini stream carries the candidate's finishReason. The driver sets `tool_use` itself as
 * soon as a function call arrives, so the finish reason alone cannot show whether the stream ended; the stream reports
 * whether Gemini's own finishReason arrived.
 */

import { FinishReason } from '@google/genai';
import { describe, expect, it } from 'vitest';
import type { VertexAIDriver } from '../index.js';
import { GeminiModelDefinition } from './gemini.js';

const MODEL = 'publishers/google/models/gemini-2.5-flash';

function makeDriver(chunks: unknown[]) {
    const generateContentStream = async () =>
        (async function* () {
            yield* chunks;
        })();
    return {
        logger: { warn: () => {}, info: () => {}, error: () => {}, debug: () => {} },
        getGoogleGenAIClient: () => ({ models: { generateContentStream } }),
    } as unknown as VertexAIDriver;
}

function chunk(parts: unknown[], finishReason?: FinishReason) {
    return {
        usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5, totalTokenCount: 15 },
        candidates: [{ ...(finishReason && { finishReason }), content: { role: 'model', parts } }],
    };
}

async function finishSignalAfter(chunks: unknown[]) {
    const stream = await new GeminiModelDefinition('gemini-2.5-flash').requestTextCompletionStream(
        makeDriver(chunks),
        { contents: [{ role: 'user', parts: [{ text: 'hello' }] }] },
        { model: MODEL },
    );
    for await (const _chunk of stream) {
        // drain
    }
    return stream.finishSignalReceived?.();
}

describe('Gemini stream finish signal', () => {
    it('reports the finish signal when the last chunk carries finishReason', async () => {
        await expect(
            finishSignalAfter([chunk([{ text: 'The answer' }]), chunk([{ text: ' is 4.' }], FinishReason.STOP)]),
        ).resolves.toBe(true);
    });

    it('reports no finish signal when the stream ends without finishReason', async () => {
        await expect(finishSignalAfter([chunk([{ text: 'The answer' }])])).resolves.toBe(false);
    });

    it('does not count the tool_use the driver derives from a function call as the finish signal', async () => {
        await expect(
            finishSignalAfter([chunk([{ functionCall: { name: 'search', args: { q: 'x' } } }])]),
        ).resolves.toBe(false);
    });

    it('does not count the unspecified default finish reason as the finish signal', async () => {
        await expect(
            finishSignalAfter([chunk([{ text: 'The answer' }], FinishReason.FINISH_REASON_UNSPECIFIED)]),
        ).resolves.toBe(false);
    });

    it('reports the finish signal for a blocked prompt', async () => {
        await expect(finishSignalAfter([{ promptFeedback: { blockReason: 'SAFETY' } }])).resolves.toBe(true);
    });

    it('reports the finish signal for prompt feedback without a block reason', async () => {
        await expect(finishSignalAfter([{ promptFeedback: { safetyRatings: [] } }])).resolves.toBe(true);
    });
});
