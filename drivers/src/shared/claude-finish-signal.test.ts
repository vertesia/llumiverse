/**
 * The Messages protocol reports the stop reason on the final `message_delta`. A stream that ends without it was cut
 * short, so the stream says whether that event arrived and the completion stream can warn about it.
 */

import type { Message, RawMessageStreamEvent } from '@anthropic-ai/sdk/resources/messages.js';
import type { CompletionChunkObject, DriverCompletionStream } from '@llumiverse/core';
import { describe, expect, it } from 'vitest';
import { type ClaudePrompt, streamClaudeCompletion } from './claude-messages.js';
import { withClaudeStructuredOutputFallback } from './claude-structured-output.js';

const prompt: ClaudePrompt = { messages: [{ role: 'user', content: 'Summarize the report.' }] };

const partial = {
    id: 'msg-1',
    type: 'message',
    role: 'assistant',
    model: 'claude-test',
    content: [],
    stop_reason: null,
    stop_details: null,
    stop_sequence: null,
    usage: { input_tokens: 2, output_tokens: 1 },
} as unknown as Message;

const answerEvents = [
    { type: 'message_start', message: partial },
    { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '', citations: null } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'The report' } },
] as unknown as RawMessageStreamEvent[];

const finishEvents = [
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 3 } },
    { type: 'message_stop' },
] as unknown as RawMessageStreamEvent[];

function clientFor(events: RawMessageStreamEvent[]) {
    const stream = () => ({
        async *[Symbol.asyncIterator]() {
            for (const event of events) yield event;
        },
        async finalMessage() {
            return partial;
        },
    });
    return { messages: { stream } } as never;
}

async function drain(stream: DriverCompletionStream) {
    for await (const _chunk of stream) {
        // drain
    }
    return stream;
}

describe('Claude stream finish signal', () => {
    it('reports the finish signal once the final message_delta carried a stop reason', async () => {
        const stream = await drain(
            await streamClaudeCompletion(clientFor([...answerEvents, ...finishEvents]), prompt, {
                model: 'claude-test',
            }),
        );

        expect(stream.finishSignalReceived?.()).toBe(true);
    });

    it('reports no finish signal when the stream ends before message_delta', async () => {
        const stream = await drain(
            await streamClaudeCompletion(clientFor(answerEvents), prompt, { model: 'claude-test' }),
        );

        expect(stream.finishSignalReceived?.()).toBe(false);
    });

    it('reports the signal of the stream that ran behind the structured-output fallback', async () => {
        const streamOf = (received: boolean | undefined): DriverCompletionStream => ({
            async *[Symbol.asyncIterator]() {
                yield { result: [] } satisfies CompletionChunkObject;
            },
            ...(received !== undefined && { finishSignalReceived: () => received }),
        });
        const fallbackUnused = async () => streamOf(true);

        const cut = await drain(withClaudeStructuredOutputFallback(streamOf(false), fallbackUnused, () => {}));
        const complete = await drain(withClaudeStructuredOutputFallback(streamOf(true), fallbackUnused, () => {}));
        const noPromise = await drain(
            withClaudeStructuredOutputFallback(streamOf(undefined), fallbackUnused, () => {}),
        );

        expect(cut.finishSignalReceived?.()).toBe(false);
        expect(complete.finishSignalReceived?.()).toBe(true);
        expect(noPromise.finishSignalReceived?.()).toBe(true);
    });
});
