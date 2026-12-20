/**
 * Some Responses-compatible endpoints stream a function call's arguments only in its completed events
 * (`response.function_call_arguments.done`, `response.output_item.done`, or the terminal response) and send no
 * argument deltas. The stream must still return the call's arguments instead of an empty input.
 */

import type { CompletionChunkObject, ToolUse } from '@llumiverse/core';
import type OpenAI from 'openai';
import { describe, expect, it } from 'vitest';
import { mapResponseStream } from './index.js';

type Event = OpenAI.Responses.ResponseStreamEvent;

async function* events(list: unknown[]): AsyncIterable<Event> {
    for (const event of list) {
        yield event as Event;
    }
}

/** Collects the streamed calls the way the core stream does: arguments concatenated per call id. */
async function streamedCalls(list: unknown[]): Promise<Record<string, { name: string; input: string }>> {
    const calls: Record<string, { name: string; input: string }> = {};
    for await (const chunk of mapResponseStream(events(list))) {
        for (const tool of (chunk as CompletionChunkObject).tool_use ?? []) {
            const call = calls[tool.id] ?? { name: '', input: '' };
            calls[tool.id] = call;
            if (tool.tool_name) call.name = tool.tool_name;
            if (typeof tool.tool_input === 'string') call.input += tool.tool_input;
        }
    }
    return calls;
}

function added(index: number, name: string): unknown {
    return {
        type: 'response.output_item.added',
        output_index: index,
        item: { type: 'function_call', id: `fc_${index}`, call_id: `call_${index}`, name, arguments: '' },
    };
}

function functionCall(index: number, name: string, args: string): OpenAI.Responses.ResponseFunctionToolCall {
    return { type: 'function_call', id: `fc_${index}`, call_id: `call_${index}`, name, arguments: args };
}

function completed(output: unknown[]): unknown {
    return {
        type: 'response.completed',
        response: { id: 'resp_1', status: 'completed', output, usage: null },
    };
}

describe('mapResponseStream function call arguments', () => {
    it('takes the arguments from function_call_arguments.done when no delta arrived', async () => {
        const calls = await streamedCalls([
            added(0, 'execute_shell'),
            added(1, 'discover_tools'),
            {
                type: 'response.function_call_arguments.done',
                item_id: 'fc_0',
                output_index: 0,
                arguments: '{"command":"date"}',
            },
            {
                type: 'response.function_call_arguments.done',
                item_id: 'fc_1',
                output_index: 1,
                arguments: '{"task":"find tools"}',
            },
            completed([
                functionCall(0, 'execute_shell', '{"command":"date"}'),
                functionCall(1, 'discover_tools', '{"task":"find tools"}'),
            ]),
        ]);

        expect(calls).toEqual({
            tool_0: { name: 'execute_shell', input: '{"command":"date"}' },
            tool_1: { name: 'discover_tools', input: '{"task":"find tools"}' },
        });
    });

    it('takes the arguments from output_item.done when no delta arrived', async () => {
        const calls = await streamedCalls([
            added(0, 'list_revisions'),
            {
                type: 'response.output_item.done',
                output_index: 0,
                item: functionCall(0, 'list_revisions', '{"id":"a1"}'),
            },
            completed([functionCall(0, 'list_revisions', '{"id":"a1"}')]),
        ]);

        expect(calls).toEqual({ tool_0: { name: 'list_revisions', input: '{"id":"a1"}' } });
    });

    it('takes the arguments from the terminal response when no other event carried them', async () => {
        const calls = await streamedCalls([added(0, 'search'), completed([functionCall(0, 'search', '{"q":"x"}')])]);

        expect(calls).toEqual({ tool_0: { name: 'search', input: '{"q":"x"}' } });
    });

    it('does not repeat arguments that already arrived as deltas', async () => {
        const calls = await streamedCalls([
            added(0, 'search'),
            { type: 'response.function_call_arguments.delta', item_id: 'fc_0', output_index: 0, delta: '{"q":' },
            { type: 'response.function_call_arguments.delta', item_id: 'fc_0', output_index: 0, delta: '"x"}' },
            { type: 'response.function_call_arguments.done', item_id: 'fc_0', output_index: 0, arguments: '{"q":"x"}' },
            { type: 'response.output_item.done', output_index: 0, item: functionCall(0, 'search', '{"q":"x"}') },
            completed([functionCall(0, 'search', '{"q":"x"}')]),
        ]);

        expect(calls).toEqual({ tool_0: { name: 'search', input: '{"q":"x"}' } });
    });

    it('keeps the provider call id for a call completed without deltas', async () => {
        const tools: ToolUse<unknown>[] = [];
        for await (const chunk of mapResponseStream(
            events([added(0, 'search'), completed([functionCall(0, 'search', '{"q":"x"}')])]),
        )) {
            tools.push(...((chunk as CompletionChunkObject).tool_use ?? []));
        }

        expect(tools.at(-1)).toMatchObject({ id: 'tool_0', _actual_id: 'call_0', tool_input: '{"q":"x"}' });
    });

    describe('when the terminal response is numbered differently from the stream', () => {
        // The stream counts a leading message as output 0; the terminal response leaves it out.
        const terminal = completed([functionCall(1, 'search', '{"q":"x"}'), functionCall(2, 'fetch', '{"id":"a1"}')]);
        const expected = {
            tool_1: { name: 'search', input: '{"q":"x"}' },
            tool_2: { name: 'fetch', input: '{"id":"a1"}' },
        };
        const delta = (index: number, text: string) => ({
            type: 'response.function_call_arguments.delta',
            item_id: `fc_${index}`,
            output_index: index,
            delta: text,
        });
        const done = (index: number, name: string, args: string) => ({
            type: 'response.output_item.done',
            output_index: index,
            item: functionCall(index, name, args),
        });

        it.each([
            [
                'deltas',
                [added(1, 'search'), delta(1, '{"q":"x"}'), added(2, 'fetch'), delta(2, '{"id":"a1"}'), terminal],
            ],
            [
                'completed items that were never announced',
                [done(1, 'search', '{"q":"x"}'), done(2, 'fetch', '{"id":"a1"}'), terminal],
            ],
            ['the terminal response only', [added(1, 'search'), added(2, 'fetch'), terminal]],
        ])('returns each call once, with arguments from %s', async (_label, list) => {
            expect(await streamedCalls(list)).toEqual(expected);
        });
    });

    it('keeps a call that only the terminal response has when the others are matched by id', async () => {
        const calls = await streamedCalls([
            added(1, 'search'),
            { type: 'response.output_item.done', output_index: 3, item: functionCall(3, 'fetch', '{"id":"a3"}') },
            completed([
                functionCall(1, 'search', '{"q":"x"}'),
                functionCall(2, 'fetch', '{"id":"a2"}'),
                functionCall(3, 'fetch', '{"id":"a3"}'),
            ]),
        ]);
        expect(Object.values(calls).map((call) => call.input)).toEqual(['{"q":"x"}', '{"id":"a3"}', '{"id":"a2"}']);
    });

    describe('when reading the terminal response by position returns no call twice', () => {
        it('goes by position when an endpoint sends no ids', async () => {
            const noIds = (name: string, args: string) => ({ type: 'function_call', name, arguments: args });
            const calls = await streamedCalls([
                { type: 'response.output_item.added', output_index: 0, item: noIds('search', '') },
                { type: 'response.function_call_arguments.delta', output_index: 0, delta: '{"q":"x"}' },
                { type: 'response.output_item.added', output_index: 1, item: noIds('fetch', '') },
                completed([noIds('search', '{"q":"x"}'), noIds('fetch', '{"id":"a1"}')]),
            ]);
            expect(calls).toEqual({
                tool_0: { name: 'search', input: '{"q":"x"}' },
                tool_1: { name: 'fetch', input: '{"id":"a1"}' },
            });
        });

        it('goes by position for all calls when only some are known', async () => {
            const calls = await streamedCalls([
                added(0, 'search'),
                added(1, 'fetch'),
                completed([
                    functionCall(1, 'fetch', '{"id":"a1"}'),
                    { type: 'function_call', call_id: 'call_new', name: 'search', arguments: '{"q":"x"}' },
                ]),
            ]);
            expect(calls).toEqual({
                tool_0: { name: 'fetch', input: '{"id":"a1"}' },
                tool_1: { name: 'search', input: '{"q":"x"}' },
            });
        });

        it('goes by position when a completed item never reached the caller', async () => {
            // The response stopped inside the second call. It must stay the last call the caller sees, to be dropped.
            const calls = await streamedCalls([
                { type: 'response.output_item.done', output_index: 0, item: functionCall(0, 'search', '') },
                added(1, 'delete_rows'),
                {
                    type: 'response.incomplete',
                    response: {
                        id: 'resp_1',
                        status: 'incomplete',
                        incomplete_details: { reason: 'max_output_tokens' },
                        output: [
                            { type: 'message', content: [] },
                            functionCall(0, 'search', '{"q":"x"}'),
                            functionCall(1, 'delete_rows', '{"where":"id='),
                        ],
                        usage: null,
                    },
                },
            ]);
            expect(calls).toEqual({ tool_1: { name: 'search', input: '{"q":"x"}' } });
        });

        it('goes by position when arguments arrived for a call that was never announced', async () => {
            // Those arguments reached the caller without a name, so the terminal response still has to supply the call.
            const calls = await streamedCalls([
                {
                    type: 'response.function_call_arguments.done',
                    item_id: 'fc_0',
                    output_index: 0,
                    arguments: '{"q":"x"}',
                },
                { type: 'response.output_item.done', output_index: 0, item: functionCall(0, 'search', '{"q":"x"}') },
                completed([{ type: 'message', content: [] }, functionCall(0, 'search', '{"q":"x"}')]),
            ]);
            expect(calls.tool_1).toEqual({ name: 'search', input: '{"q":"x"}' });
        });

        it('goes by position when the call id and the item id lead to different calls', async () => {
            const calls = await streamedCalls([
                { ...(added(0, 'search') as object), item: { ...functionCall(0, 'search', ''), call_id: 'call_1' } },
                { ...(added(1, 'fetch') as object), item: { ...functionCall(1, 'fetch', ''), call_id: 'call_0' } },
                { type: 'response.output_item.done', output_index: 1, item: functionCall(1, 'fetch', '{"id":"a1"}') },
                completed([functionCall(0, 'search', '{"q":"x"}'), functionCall(1, 'fetch', '{"id":"a1"}')]),
            ]);
            expect(calls).toEqual({
                tool_0: { name: 'search', input: '{"q":"x"}' },
                tool_1: { name: 'fetch', input: '{"id":"a1"}' },
            });
        });

        it('goes by position when ids first appear on completed items without arguments', async () => {
            // The items complete in another order than they were announced, so their index names the wrong call.
            const unnamed = (index: number, name: string) => ({
                ...(added(index, name) as object),
                item: { type: 'function_call', name, arguments: '' },
            });
            const calls = await streamedCalls([
                unnamed(0, 'search'),
                unnamed(1, 'fetch'),
                { type: 'response.output_item.done', output_index: 0, item: functionCall(1, 'fetch', '') },
                { type: 'response.output_item.done', output_index: 1, item: functionCall(0, 'search', '') },
                completed([functionCall(0, 'search', '{"q":"x"}'), functionCall(1, 'fetch', '{"id":"a1"}')]),
            ]);
            expect(calls).toEqual({
                tool_0: { name: 'search', input: '{"q":"x"}' },
                tool_1: { name: 'fetch', input: '{"id":"a1"}' },
            });
        });

        it('goes by position when a reused item id leads to an earlier call', async () => {
            const reused = (name: string, args: string, callId?: string) => ({
                type: 'function_call',
                id: 'fc_same',
                ...(callId ? { call_id: callId } : {}),
                name,
                arguments: args,
            });
            const calls = await streamedCalls([
                { type: 'response.output_item.added', output_index: 0, item: reused('search', '') },
                { type: 'response.output_item.done', output_index: 0, item: reused('search', '{"q":"x"}') },
                { type: 'response.output_item.added', output_index: 1, item: reused('fetch', '') },
                completed([{ type: 'message', content: [] }, reused('fetch', '{"id":"a1"}', 'call_1')]),
            ]);
            expect(calls).toEqual({
                tool_0: { name: 'search', input: '{"q":"x"}' },
                tool_1: { name: 'fetch', input: '{"id":"a1"}' },
            });
        });

        it('goes by position when a new call reuses the item id of a call the terminal response leaves out', async () => {
            const calls = await streamedCalls([
                added(0, 'search'),
                { type: 'response.output_item.done', output_index: 0, item: functionCall(0, 'search', '{"q":"x"}') },
                completed([
                    { type: 'message', content: [] },
                    { ...functionCall(0, 'fetch', '{"id":"a1"}'), call_id: 'call_new' },
                ]),
            ]);
            expect(calls).toEqual({
                tool_0: { name: 'search', input: '{"q":"x"}' },
                tool_1: { name: 'fetch', input: '{"id":"a1"}' },
            });
        });

        it('goes by position when the call id only comes with the terminal response', async () => {
            const calls = await streamedCalls([
                {
                    type: 'response.output_item.added',
                    output_index: 1,
                    item: { ...functionCall(1, 'search', ''), call_id: undefined },
                },
                {
                    type: 'response.function_call_arguments.delta',
                    item_id: 'fc_1',
                    output_index: 1,
                    delta: '{"q":"x"}',
                },
                completed([functionCall(1, 'search', '{"q":"x"}')]),
            ]);
            // The call that carries the real id has to reach the caller.
            expect(calls.tool_0).toEqual({ name: 'search', input: '{"q":"x"}' });
        });

        it('does not take events without an item id for the same call', async () => {
            const argumentsDone = (index: number, args: string) => ({
                type: 'response.function_call_arguments.done',
                output_index: index,
                arguments: args,
            });
            const swapped = (index: number, name: string, callId: string) => ({
                ...(added(index, name) as object),
                item: { ...functionCall(index, name, ''), call_id: callId },
            });
            const calls = await streamedCalls([
                swapped(0, 'search', 'call_1'),
                swapped(1, 'fetch', 'call_0'),
                argumentsDone(2, '{"id":"a2"}'),
                argumentsDone(3, '{"id":"a3"}'),
                completed([
                    functionCall(0, 'search', '{"q":"x"}'),
                    functionCall(1, 'fetch', '{"id":"a1"}'),
                    functionCall(2, 'fetch', '{"id":"a2"}'),
                    functionCall(3, 'fetch', '{"id":"a3"}'),
                ]),
            ]);
            expect(calls).toMatchObject({
                tool_0: { name: 'search', input: '{"q":"x"}' },
                tool_1: { name: 'fetch', input: '{"id":"a1"}' },
            });
        });

        it('does not take empty call ids for the same call', async () => {
            const emptyId = (index: number, args: string) => ({ ...functionCall(index, 'fetch', args), call_id: '' });
            const calls = await streamedCalls([
                { ...(added(3, 'search') as object), item: functionCall(0, 'search', '') },
                completed([
                    functionCall(0, 'search', '{"q":"x"}'),
                    emptyId(1, '{"id":"a1"}'),
                    emptyId(2, '{"id":"a2"}'),
                    functionCall(3, 'fetch', '{"id":"a3"}'),
                ]),
            ]);
            expect(Object.values(calls).map((call) => call.input)).toEqual([
                '{"id":"a3"}',
                '{"q":"x"}',
                '{"id":"a1"}',
                '{"id":"a2"}',
            ]);
        });

        it('goes by position when two calls were streamed at the same index', async () => {
            const calls = await streamedCalls([
                added(0, 'search'),
                { ...(added(1, 'fetch') as object), output_index: 0 },
                completed([functionCall(0, 'search', '{"q":"x"}'), functionCall(1, 'fetch', '{"id":"a1"}')]),
            ]);
            expect(calls).toEqual({
                tool_0: { name: 'search', input: '{"q":"x"}' },
                tool_1: { name: 'fetch', input: '{"id":"a1"}' },
            });
        });
    });

    it('leaves a cut-off call without arguments when the response stopped inside it', async () => {
        const inputs: Record<string, string> = {};
        const stream = mapResponseStream(
            events([
                added(0, 'search'),
                added(1, 'delete_rows'),
                {
                    type: 'response.incomplete',
                    response: {
                        id: 'resp_1',
                        status: 'incomplete',
                        incomplete_details: { reason: 'max_output_tokens' },
                        output: [
                            functionCall(0, 'search', '{"q":"x"}'),
                            functionCall(1, 'delete_rows', '{"where":"id='),
                        ],
                        usage: null,
                    },
                },
            ]),
        );
        try {
            for await (const chunk of stream) {
                for (const tool of (chunk as CompletionChunkObject).tool_use ?? []) {
                    inputs[tool.id] =
                        (inputs[tool.id] ?? '') + (typeof tool.tool_input === 'string' ? tool.tool_input : '');
                }
            }
        } catch {
            // An incomplete response may surface as an error after its chunks; the chunks are what matter here.
        }

        expect(inputs).toEqual({ tool_0: '{"q":"x"}', tool_1: '' });
    });
});
