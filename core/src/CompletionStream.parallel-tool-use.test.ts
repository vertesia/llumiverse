/**
 * The streaming accumulator merges tool-use fragments by `id`. A driver that streams calls under
 * synthetic keys (for example by output index) carries the provider-facing id in `_actual_id`.
 * Each call must keep its own key, otherwise parallel calls to one tool collapse into a single
 * call and the follow-up request answers fewer calls than the model made.
 */

import { describe, expect, it } from 'vitest';
import { accumulateToolUseChunk, finalizeStreamingToolUse } from './CompletionStream.js';

type StreamingToolUse = Parameters<typeof accumulateToolUseChunk>[1];

const parallelCalls = (): StreamingToolUse[] => [
    { id: 'create_document#1', _actual_id: 'create_document', tool_name: 'create_document', tool_input: { name: 'A' } },
    { id: 'create_document#2', _actual_id: 'create_document', tool_name: 'create_document', tool_input: { name: 'B' } },
    { id: 'create_document#3', _actual_id: 'create_document', tool_name: 'create_document', tool_input: { name: 'C' } },
];

describe('streaming tool-use accumulation for calls that share a provider id', () => {
    it('collapses calls streamed under one shared id (the shape that produced the Vertex 400)', () => {
        const accumulated = new Map<string, StreamingToolUse>();
        for (const call of parallelCalls()) {
            accumulateToolUseChunk(accumulated, { ...call, id: 'create_document', _actual_id: undefined });
        }
        // Documents the failure mode: three calls merged into one, with the inputs folded together.
        expect(accumulated.size).toBe(1);
        expect(accumulated.get('create_document')?.tool_input).toEqual({ name: 'C' });
    });

    it('keeps every call when each is streamed under its own key and restores the shared id', () => {
        const accumulated = new Map<string, StreamingToolUse>();
        for (const call of parallelCalls()) {
            accumulateToolUseChunk(accumulated, call);
        }
        expect(accumulated.size).toBe(3);

        const finalized = finalizeStreamingToolUse(Array.from(accumulated.values()), 'tool_use', {
            provider: 'vertexai',
            model: 'gemini-2.5-flash',
        });
        expect(finalized).toEqual([
            { id: 'create_document', tool_name: 'create_document', tool_input: { name: 'A' } },
            { id: 'create_document', tool_name: 'create_document', tool_input: { name: 'B' } },
            { id: 'create_document', tool_name: 'create_document', tool_input: { name: 'C' } },
        ]);
    });
});

describe('streamed tool calls cut off by a stop', () => {
    const context = { provider: 'vertexai', model: 'claude-test' };
    const calls = (): StreamingToolUse[] => [
        { id: 'toolu_1', tool_name: 'search', tool_input: '{"query":"expenses 2025"}' },
        { id: 'toolu_2', tool_name: 'think', tool_input: '{"message_to_human":"Plan' },
        { id: 'toolu_3', tool_name: 'think', tool_input: '' },
    ];
    const complete = [{ id: 'toolu_1', tool_name: 'search', tool_input: { query: 'expenses 2025' } }];

    it.each(['length', 'refusal', 'content_filter', 'content_filtered', 'guardrail_intervened'])(
        'keeps complete calls and leaves out cut-off ones after a %s stop',
        (reason) => {
            expect(finalizeStreamingToolUse(calls(), reason, context)).toEqual(complete);
        },
    );

    it('keeps an earlier zero-argument call: only the last call can have been cut off', () => {
        const tools: StreamingToolUse[] = [
            { id: 'toolu_0', tool_name: 'list_files', tool_input: '' },
            { id: 'toolu_1', tool_name: 'search', tool_input: '{"query":"expenses 2025"}' },
            { id: 'toolu_2', tool_name: 'think', tool_input: '{"message_to_human":"Plan' },
        ];
        expect(finalizeStreamingToolUse(tools, 'refusal', context)).toEqual([
            { id: 'toolu_0', tool_name: 'list_files', tool_input: {} },
            complete[0],
        ]);
    });

    it('returns malformed arguments as they are when the response was not cut off', () => {
        expect(finalizeStreamingToolUse(calls(), 'tool_use', context)).toEqual([
            complete[0],
            {
                id: 'toolu_2',
                tool_name: 'think',
                tool_input: null,
                tool_input_raw: '{"message_to_human":"Plan',
                tool_input_error: expect.stringMatching(/JSON/),
            },
            { id: 'toolu_3', tool_name: 'think', tool_input: {} },
        ]);
    });
});
