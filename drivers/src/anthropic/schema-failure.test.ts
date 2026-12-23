/**
 * A Claude `schema_enforcement_failed` stop through the public driver API: the driver returns no completion, so no
 * output, tool call or conversation can be used, and raises a retryable error so the request is sent again.
 * https://platform.claude.com/docs/en/build-with-claude/structured-outputs/output-that-never-matches
 */

import type { Message, RawMessageStreamEvent } from '@anthropic-ai/sdk/resources/messages.js';
import { type ExecutionOptions, LlumiverseError, PromptRole } from '@llumiverse/common';
import { describe, expect, it, vi } from 'vitest';
import { BedrockDriver } from '../bedrock/index.js';
import { ClaudeSchemaEnforcementError } from '../shared/claude-messages.js';
import { AnthropicDriver } from './index.js';

const searchCall = { type: 'tool_use', id: 'toolu_search', name: 'search', input: { query: 'expenses 2025' } };
const failed = {
    id: 'msg-1',
    type: 'message',
    role: 'assistant',
    model: 'claude-test',
    content: [{ type: 'text', text: '{"total":"12', citations: null }, searchCall],
    stop_reason: 'schema_enforcement_failed',
    stop_details: null,
    stop_sequence: null,
    usage: { input_tokens: 2, output_tokens: 3 },
} as unknown as Message;

const events = [
    {
        type: 'message_start',
        message: { ...failed, content: [], stop_reason: null, usage: { input_tokens: 2, output_tokens: 1 } },
    },
    { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '', citations: null } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: '{"total":"12' } },
    { type: 'content_block_stop', index: 0 },
    {
        type: 'content_block_start',
        index: 1,
        content_block: { type: 'tool_use', id: 'toolu_search', name: 'search', input: {} },
    },
    {
        type: 'content_block_delta',
        index: 1,
        delta: { type: 'input_json_delta', partial_json: '{"query":"expenses 2025"}' },
    },
    { type: 'content_block_stop', index: 1 },
    {
        type: 'message_delta',
        delta: { stop_reason: 'schema_enforcement_failed', stop_sequence: null, stop_details: null },
        usage: { output_tokens: 40 },
    },
    { type: 'message_stop' },
] as unknown as RawMessageStreamEvent[];

function driverWithStream(streamed: RawMessageStreamEvent[] = events, interrupted = false) {
    const driver = new AnthropicDriver({ apiKey: 'test' });
    vi.spyOn(driver.client.messages, 'stream').mockImplementation(
        () =>
            ({
                async *[Symbol.asyncIterator]() {
                    for (const event of streamed) yield event;
                },
                async finalMessage() {
                    if (interrupted) throw new Error('stream ended without message_stop');
                    return failed;
                },
            }) as never,
    );
    return driver;
}

const earlier = {
    messages: [{ role: 'user' as const, content: [{ type: 'text' as const, text: 'Earlier question' }] }],
};

const options: ExecutionOptions = {
    model: 'claude-sonnet-5-6',
    conversation: earlier,
    result_schema: { type: 'object', properties: { total: { type: 'number' } }, required: ['total'] },
};
const segments = [{ role: PromptRole.user, content: 'What was the total spend in 2025?' }];

async function drain(driver: AnthropicDriver) {
    const stream = await driver.stream(segments, options);
    const error = await (async () => {
        for await (const _chunk of stream) {
            // drain
        }
    })().then(
        () => undefined,
        (e: unknown) => e,
    );
    return { error, completion: stream.completion };
}

const interruptedEvents = events.filter((event) => event.type !== 'message_stop');

function expectSchemaFailure(error: unknown) {
    expect(error).toBeInstanceOf(LlumiverseError);
    const failure = error as LlumiverseError;
    expect(failure.retryable).toBe(true);
    expect(failure.name).toBe('ClaudeSchemaEnforcementError');
    expect(failure.message).toContain('schema_enforcement_failed');
    expect(failure.context).toMatchObject({ provider: 'anthropic', model: 'claude-sonnet-5-6' });
}

describe('a Claude schema failure through the driver', () => {
    it.each([
        ['a complete stream', events, false],
        ['a stream that ends before message_stop', interruptedEvents, true],
    ])('rejects execute with a retryable error after %s', async (_label, streamed, interrupted) => {
        const driver = driverWithStream(streamed, interrupted);
        const error = await driver.execute(segments, options).then(
            () => undefined,
            (e: unknown) => e,
        );
        expectSchemaFailure(error);
    });

    it.each([
        ['at the stop reason', events, false],
        ['even when it ends before message_stop', interruptedEvents, true],
    ])('fails the stream %s and keeps only the usage', async (_label, streamed, interrupted) => {
        const { error, completion } = await drain(driverWithStream(streamed, interrupted));
        expectSchemaFailure(error);
        // The partial completion kept for usage telemetry carries none of the discarded output.
        expect(completion?.result).toEqual([]);
        expect(completion?.tool_use).toBeUndefined();
        expect(completion?.conversation).toBeUndefined();
        // The final output count from message_delta, not the placeholder from message_start.
        expect(completion?.token_usage).toMatchObject({ prompt: 2, result: 40 });
    });

    it('stays retryable through the Bedrock error formatting', () => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const error = driver.formatLlumiverseError(new ClaudeSchemaEnforcementError('msg-1'), {
            provider: 'bedrock',
            model: 'us.anthropic.claude-sonnet-5-6',
            operation: 'execute',
        });
        expect(error.retryable).toBe(true);
        expect(error.name).toBe('ClaudeSchemaEnforcementError');
        expect(error.message).toContain('msg-1');
    });
});
