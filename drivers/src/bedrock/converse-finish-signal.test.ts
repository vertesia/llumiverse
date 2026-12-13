/**
 * A complete Converse stream always sends `messageStop`, which carries the stop reason. The stream reports whether it
 * arrived so that a stream cut short is not mistaken for a complete answer.
 */

import type { ConverseRequest, ConverseStreamOutput } from '@aws-sdk/client-bedrock-runtime';
import { describe, expect, it, vi } from 'vitest';
import { BedrockDriver } from './index.js';

const MODEL = 'amazon.nova-lite-v1:0';

async function finishSignalAfter(events: ConverseStreamOutput[]) {
    const converseStream = vi.fn(async (_request: ConverseRequest) => ({
        stream: (async function* () {
            yield* events;
        })(),
    }));
    const driver = new BedrockDriver({ region: 'us-east-1' });
    Object.defineProperty(driver, 'getExecutor', { value: () => ({ converseStream, destroy: vi.fn() }) });
    const stream = await driver.requestTextCompletionStream(
        { modelId: MODEL, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
        { model: MODEL },
    );
    for await (const _chunk of stream) {
        // drain
    }
    return stream.finishSignalReceived?.();
}

const answer: ConverseStreamOutput[] = [
    { messageStart: { role: 'assistant' } },
    { contentBlockDelta: { contentBlockIndex: 0, delta: { text: 'The answer' } } },
];

describe('Bedrock Converse stream finish signal', () => {
    it('reports the finish signal once messageStop arrived', async () => {
        await expect(
            finishSignalAfter([
                ...answer,
                { contentBlockStop: { contentBlockIndex: 0 } },
                { messageStop: { stopReason: 'end_turn' } },
            ]),
        ).resolves.toBe(true);
    });

    it('reports no finish signal when the stream ends before messageStop', async () => {
        await expect(finishSignalAfter(answer)).resolves.toBe(false);
    });
});
