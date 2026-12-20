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

    it('returns each call once when the terminal response numbers its output differently from the stream', async () => {
        // The stream counts a leading message as output 0; the terminal response leaves it out.
        const first = functionCall(1, 'search', '{"q":"x"}');
        const second = functionCall(2, 'fetch', '{"id":"a1"}');
        const calls = await streamedCalls([
            added(1, 'search'),
            { type: 'response.function_call_arguments.delta', item_id: 'fc_1', output_index: 1, delta: '{"q":"x"}' },
            added(2, 'fetch'),
            { type: 'response.function_call_arguments.delta', item_id: 'fc_2', output_index: 2, delta: '{"id":"a1"}' },
            completed([first, second]),
        ]);

        expect(calls).toEqual({
            tool_1: { name: 'search', input: '{"q":"x"}' },
            tool_2: { name: 'fetch', input: '{"id":"a1"}' },
        });
    });

    it('fills each call from a terminal response numbered differently, when no delta arrived', async () => {
        const calls = await streamedCalls([
            added(1, 'search'),
            added(2, 'fetch'),
            completed([functionCall(1, 'search', '{"q":"x"}'), functionCall(2, 'fetch', '{"id":"a1"}')]),
        ]);

        expect(calls).toEqual({
            tool_1: { name: 'search', input: '{"q":"x"}' },
            tool_2: { name: 'fetch', input: '{"id":"a1"}' },
        });
    });

    it('keeps parallel calls apart when the endpoint gives them the same output index', async () => {
        const tools: (ToolUse<unknown> & { _actual_id?: string })[] = [];
        const at0 = (event: unknown) => ({ ...(event as object), output_index: 0 });
        for await (const chunk of mapResponseStream(
            events([
                at0(added(0, 'search')),
                at0(added(1, 'fetch')),
                completed([functionCall(0, 'search', '{"q":"x"}'), functionCall(1, 'fetch', '{"id":"a1"}')]),
            ]),
        )) {
            tools.push(...((chunk as CompletionChunkObject).tool_use ?? []));
        }

        const inputs = tools.filter((tool) => tool.tool_input);
        expect(new Set(inputs.map((tool) => tool.id)).size).toBe(2);
        expect(inputs.map((tool) => [tool._actual_id, tool.tool_input])).toEqual([
            ['call_0', '{"q":"x"}'],
            ['call_1', '{"id":"a1"}'],
        ]);
    });

    it('returns each call once when the endpoint sends no ids', async () => {
        const noIds = (name: string, args: string) => ({ type: 'function_call', name, arguments: args });
        const calls = await streamedCalls([
            { type: 'response.output_item.added', output_index: 0, item: noIds('search', '') },
            { type: 'response.function_call_arguments.delta', output_index: 0, delta: '{"q":"x"}' },
            { type: 'response.output_item.done', output_index: 0, item: noIds('search', '{"q":"x"}') },
            { type: 'response.output_item.added', output_index: 1, item: noIds('fetch', '') },
            { type: 'response.output_item.done', output_index: 1, item: noIds('fetch', '{"id":"a1"}') },
            completed([noIds('search', '{"q":"x"}'), noIds('fetch', '{"id":"a1"}')]),
        ]);

        expect(calls).toEqual({
            tool_0: { name: 'search', input: '{"q":"x"}' },
            tool_1: { name: 'fetch', input: '{"id":"a1"}' },
        });
    });

    it('returns a call once when only some of its events carry its ids', async () => {
        const noIds = { type: 'function_call', name: 'search', arguments: '{"q":"x"}' };
        const withIds = functionCall(0, 'search', '{"q":"x"}');
        const expected = { tool_0: { name: 'search', input: '{"q":"x"}' } };

        for (const [first, last] of [
            [noIds, withIds],
            [withIds, noIds],
        ]) {
            const calls = await streamedCalls([
                { type: 'response.output_item.added', output_index: 0, item: { ...first, arguments: '' } },
                { type: 'response.output_item.done', output_index: 0, item: last },
                completed([withIds]),
            ]);
            expect(calls).toEqual(expected);
        }
    });

    describe('when an endpoint sends incomplete or overlapping ids', () => {
        type Item = { id?: string; call_id?: string; name?: string; arguments?: string };
        const item = (fields: Item) => ({ type: 'function_call', name: 'search', arguments: '', ...fields });
        const addedItem = (index: number, fields: Item) => ({
            type: 'response.output_item.added',
            output_index: index,
            item: item(fields),
        });
        const doneItem = (index: number, fields: Item) => ({
            type: 'response.output_item.done',
            output_index: index,
            item: item(fields),
        });
        const delta = (index: number, itemId: string | undefined, text: string) => ({
            type: 'response.function_call_arguments.delta',
            output_index: index,
            item_id: itemId,
            delta: text,
        });
        const X = '{"q":"x"}';
        const Y = '{"q":"y"}';

        /** The calls as the caller runs them: result id and arguments, in arrival order. */
        async function finalCalls(list: unknown[]): Promise<{ id: string; input: string }[]> {
            const calls = new Map<string, { id: string; input: string }>();
            for await (const chunk of mapResponseStream(events(list))) {
                for (const tool of ((chunk as CompletionChunkObject).tool_use ?? []) as (ToolUse<unknown> & {
                    _actual_id?: string;
                })[]) {
                    const call = calls.get(tool.id) ?? { id: tool.id, input: '' };
                    calls.set(tool.id, call);
                    if (tool._actual_id) call.id = tool._actual_id;
                    if (typeof tool.tool_input === 'string') call.input += tool.tool_input;
                }
            }
            return [...calls.values()];
        }

        it('keeps one call when its events carry different id fields', async () => {
            const calls = await finalCalls([
                addedItem(0, { id: 'item_a' }),
                delta(0, 'item_a', X),
                doneItem(0, { call_id: 'call_a', arguments: X }),
                completed([item({ id: 'item_a', call_id: 'call_a', arguments: X })]),
            ]);
            expect(calls.map((call) => call.input)).toEqual([X]);
        });

        it('sends arguments without an item id to the call last announced at that index', async () => {
            const a = { id: 'item_a', call_id: 'call_a' };
            const b = { id: 'item_b', call_id: 'call_b' };
            for (const arguments_ of [
                delta(0, undefined, Y),
                { type: 'response.function_call_arguments.done', output_index: 0, arguments: Y },
            ]) {
                const calls = await finalCalls([
                    addedItem(0, a),
                    addedItem(0, b),
                    arguments_,
                    completed([item({ ...b, arguments: Y }), item({ ...a, arguments: X })]),
                ]);
                expect(calls).toEqual([
                    { id: 'call_a', input: X },
                    { id: 'call_b', input: Y },
                ]);
            }
        });

        it('keeps two calls when the item id of one equals the call id of the other', async () => {
            const a = { id: 'item_a', call_id: 'call_a' };
            const b = { id: 'item_b', call_id: 'item_a' };
            const calls = await finalCalls([
                addedItem(0, a),
                addedItem(1, b),
                completed([item({ ...a, arguments: X }), item({ ...b, arguments: Y })]),
            ]);
            expect(calls).toEqual([
                { id: 'call_a', input: X },
                { id: 'item_a', input: Y },
            ]);
        });

        it('uses a provider id that arrives after the call was announced without one', async () => {
            for (const late of [{ id: 'item_a' }, { call_id: 'item_a' }]) {
                const calls = await finalCalls([
                    addedItem(0, {}),
                    doneItem(0, { ...late, arguments: X }),
                    completed([item({ ...late, arguments: X })]),
                ]);
                expect(calls).toEqual([{ id: 'item_a', input: X }]);
            }
        });

        it('keeps one call when its ids arrive one event at a time', async () => {
            const calls = await finalCalls([
                addedItem(0, {}),
                doneItem(0, { id: 'item_a', arguments: X }),
                completed([item({ id: 'item_a', call_id: 'call_a', arguments: X })]),
            ]);
            expect(calls.map((call) => call.input)).toEqual([X]);
        });

        it('keeps one call when its item id changes between events', async () => {
            const calls = await finalCalls([
                addedItem(0, { id: 'item_1', call_id: 'call_a' }),
                delta(0, 'item_2', X),
                doneItem(0, { id: 'item_3', call_id: 'call_a', arguments: X }),
                completed([item({ id: 'item_4', call_id: 'call_a', arguments: X })]),
            ]);
            expect(calls).toEqual([{ id: 'call_a', input: X }]);

            const withoutCallId = await finalCalls([
                addedItem(0, { id: 'item_1' }),
                doneItem(0, { id: 'item_2', arguments: X }),
                completed([item({ id: 'item_3', call_id: 'call_a', arguments: X })]),
            ]);
            expect(withoutCallId.map((call) => call.input)).toEqual([X]);
        });

        it('matches arguments whose item id is the call id', async () => {
            const calls = await finalCalls([
                addedItem(0, { id: 'item_a', call_id: 'call_a' }),
                addedItem(0, { id: 'item_b', call_id: 'call_b' }),
                delta(0, 'call_a', X),
                delta(0, 'call_b', Y),
                completed([
                    item({ id: 'item_a', call_id: 'call_a', arguments: X }),
                    item({ id: 'item_b', call_id: 'call_b', arguments: Y }),
                ]),
            ]);
            expect(calls).toEqual([
                { id: 'call_a', input: X },
                { id: 'call_b', input: Y },
            ]);
        });

        it('returns the call id even when it arrives after the arguments', async () => {
            for (const first of [delta(0, 'call_a', X), delta(0, 'item_a', X), delta(0, undefined, X)]) {
                const calls = await finalCalls([
                    addedItem(0, {}),
                    first,
                    completed([item({ call_id: 'call_a', arguments: X })]),
                ]);
                expect(calls).toEqual([{ id: 'call_a', input: X }]);
            }
        });

        it('merges arguments that arrive before the call is announced', async () => {
            const calls = await finalCalls([
                delta(0, 'item_1', X),
                addedItem(0, { id: 'item_2', call_id: 'call_a' }),
                completed([item({ id: 'item_2', call_id: 'call_a', arguments: X })]),
            ]);
            expect(calls).toEqual([{ id: 'call_a', input: X }]);
        });

        it('treats an empty id as a missing one', async () => {
            const calls = await finalCalls([
                addedItem(0, { id: 'item_a', call_id: '' }),
                doneItem(0, { id: 'item_a', call_id: 'call_a', arguments: X }),
                completed([item({ id: 'item_a', call_id: 'call_a', arguments: X })]),
            ]);
            expect(calls).toEqual([{ id: 'call_a', input: X }]);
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
