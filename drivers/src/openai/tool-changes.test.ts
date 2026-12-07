import { getConversationMeta, Providers, type ToolDefinition, unwrapConversationArray } from '@llumiverse/core';
import type OpenAI from 'openai';
import { describe, expect, it, vi } from 'vitest';
import { OpenAIResponsesDriverBase } from './index.js';
import type { OpenAIConversationMeta } from './tool-changes.js';

type Input = OpenAI.Responses.ResponseInputItem[];
type Request = {
    input: Input;
    tools?: Array<{ type: string; name?: string }>;
    tool_choice?: unknown;
};

class TestResponsesDriver extends OpenAIResponsesDriverBase {
    provider: OpenAIResponsesDriverBase['provider'];
    service: OpenAI;

    constructor(create: (request: unknown) => Promise<unknown>, provider: Providers = Providers.openai) {
        super({});
        // Bedrock Mantle reaches this code through its own driver; the test only needs the name.
        this.provider = provider as OpenAIResponsesDriverBase['provider'];
        this.service = { responses: { create, compact: create } } as unknown as OpenAI;
    }
}

function response(output: unknown[] = [assistant('ok')]) {
    return {
        id: 'response-1',
        status: 'completed',
        output,
        usage: { input_tokens: 10, output_tokens: 2, total_tokens: 12 },
    };
}

function assistant(text: string) {
    return { type: 'message', role: 'assistant', content: [{ type: 'output_text', text, annotations: [] }] };
}

function call(name: string, id = `call-${name}`) {
    return { type: 'function_call', call_id: id, name, arguments: '{}' };
}

function tool(name: string, description = `The ${name} tool.`): ToolDefinition {
    return { name, description, input_schema: { type: 'object', properties: {} } };
}

const fetch = tool('fetch');
const search = tool('search');
const write = tool('write');

interface Turn {
    prompt?: Input;
    tools?: ToolDefinition[];
    output?: unknown[];
    model?: string;
    provider?: Providers;
    streaming?: boolean;
    tool_choice?: string;
    required_tool_name?: string;
    compact?: boolean;
    image_generation?: boolean;
    stripImagesAfterTurns?: number;
}

/** Runs turns in order, passing each returned conversation to the next, and returns every request sent. */
async function conversation(turns: Turn[]): Promise<{ requests: Request[]; conversation: unknown }> {
    const requests: Request[] = [];
    let stored: unknown;
    for (const turn of turns) {
        const output = turn.output ?? [assistant('ok')];
        const create = vi.fn(async (request: unknown) => {
            requests.push(structuredClone(request) as Request);
            return (request as { stream?: boolean }).stream
                ? (async function* () {
                      yield { type: 'response.completed', sequence_number: 1, response: response(output) };
                  })()
                : response(output);
        });
        const driver = new TestResponsesDriver(create, turn.provider);
        const options = {
            model: turn.model ?? 'gpt-6-luna',
            conversation: stored,
            tools: turn.tools,
            ...(turn.compact && { compact_conversation: {} }),
            ...(turn.stripImagesAfterTurns !== undefined && { stripImagesAfterTurns: turn.stripImagesAfterTurns }),
            model_options: {
                _option_id: 'openai-thinking' as const,
                ...(turn.tool_choice && { tool_choice: turn.tool_choice }),
                ...(turn.required_tool_name && { required_tool_name: turn.required_tool_name }),
                ...(turn.image_generation && { image_generation: { model: 'gpt-image-2' } }),
            },
        };
        // Raw Responses items, as the driver sends them after formatting the prompt.
        const prompt = structuredClone(turn.prompt ?? [{ role: 'user', content: 'Next.' }]) as Input;
        if (turn.streaming) {
            const stream = await driver.requestTextCompletionStream(prompt, options as never);
            for await (const _chunk of stream) {
                // Consume the provider stream.
            }
            stored = await stream.finalizeConversation?.();
        } else {
            stored = (await driver.requestTextCompletion(prompt, options as never)).conversation;
        }
    }
    return { requests, conversation: stored };
}

function toolNames(request: Request): Array<string | undefined> {
    return (request.tools ?? []).map((t) => t.name);
}

function additions(input: Input): Array<Array<string | undefined>> {
    return input
        .filter((item) => (item as { type?: string }).type === 'additional_tools')
        .map((item) => (item as { tools: Array<{ name?: string }> }).tools.map((t) => t.name));
}

function items(stored: unknown): Input {
    return unwrapConversationArray<Input[number]>(stored) ?? (stored as Input);
}

function toolState(stored: unknown) {
    return (getConversationMeta(stored) as OpenAIConversationMeta).openai_tools;
}

describe('OpenAI tool changes', () => {
    it.each([false, true])('keeps the declared tools and appends new ones (streaming: %s)', async (streaming) => {
        const { requests, conversation: stored } = await conversation([
            { tools: [fetch, search], output: [call('learn')], streaming },
            { tools: [fetch, search, write], prompt: [], streaming },
            { tools: [search, fetch, write], streaming },
        ]);

        expect(requests.map(toolNames)).toEqual([
            ['fetch', 'search'],
            ['fetch', 'search'],
            ['fetch', 'search'],
        ]);
        expect(additions(requests[0].input)).toEqual([]);
        expect(requests[1].input.at(-1)).toEqual({
            type: 'additional_tools',
            role: 'developer',
            tools: [expect.objectContaining({ type: 'function', name: 'write' })],
        });
        // The third request replays the item where it was added and adds nothing.
        expect(additions(requests[2].input)).toEqual([['write']]);
        expect(requests[2].input.slice(0, requests[1].input.length)).toEqual(requests[1].input);
        expect(requests.map((r) => r.tool_choice)).toEqual([undefined, undefined, undefined]);
        expect(additions(items(stored))).toEqual([['write']]);
        expect(toolState(stored)?.declared.map((t) => t.name)).toEqual(['fetch', 'search']);
        expect(Object.keys(toolState(stored)?.added ?? {})).toEqual(['write']);
    });

    it('restricts the callable tools with allowed_tools instead of removing one', async () => {
        const { requests } = await conversation([
            { tools: [fetch, search] },
            { tools: [fetch, search, write] },
            { tools: [write, fetch] },
            { tools: [write, fetch], tool_choice: 'required' },
            { tools: [write, fetch], required_tool_name: 'write' },
        ]);

        expect(requests.slice(2).map(toolNames)).toEqual([
            ['fetch', 'search'],
            ['fetch', 'search'],
            ['fetch', 'search'],
        ]);
        const allowed = (mode: string) => ({
            type: 'allowed_tools',
            mode,
            tools: [
                { type: 'function', name: 'write' },
                { type: 'function', name: 'fetch' },
            ],
        });
        expect(requests[2].tool_choice).toEqual(allowed('auto'));
        expect(requests[3].tool_choice).toEqual(allowed('required'));
        expect(requests[4].tool_choice).toEqual({ type: 'function', name: 'write' });
        expect(additions(requests[4].input)).toEqual([['write']]);
    });

    it('keeps the declared tools and the tool calls for a request without tools', async () => {
        const { requests, conversation: stored } = await conversation([
            { tools: [fetch], output: [call('fetch')] },
            { tools: undefined, prompt: [{ type: 'function_call_output', call_id: 'call-fetch', output: 'done' }] },
        ]);

        expect(toolNames(requests[1])).toEqual(['fetch']);
        expect(requests[1].tool_choice).toBe('none');
        expect(requests[1].input.map((item) => (item as { type?: string }).type)).toContain('function_call');
        expect(toolState(stored)?.declared.map((t) => t.name)).toEqual(['fetch']);
    });

    it('keeps the image generation tool callable when the function tools narrow', async () => {
        const { requests } = await conversation([
            { tools: [fetch, search], image_generation: true },
            { tools: [fetch], image_generation: true },
            { tools: undefined, image_generation: true },
        ]);

        expect(requests[1].tool_choice).toEqual({
            type: 'allowed_tools',
            mode: 'auto',
            tools: [{ type: 'function', name: 'fetch' }, { type: 'image_generation' }],
        });
        expect(requests[2].tool_choice).toEqual({
            type: 'allowed_tools',
            mode: 'auto',
            tools: [{ type: 'image_generation' }],
        });
        expect(requests[2].tools?.map((t) => t.type)).toEqual(['function', 'function', 'image_generation']);
    });

    it('keeps images until the agent answers the request it is working on', async () => {
        const screenshot = (id: string) => ({
            type: 'function_call_output',
            call_id: id,
            output: [{ type: 'input_image', image_url: `data:image/png;base64,${'a'.repeat(2000)}` }],
        });
        const turns: Turn[] = [
            [[{ role: 'user', content: 'Look at the pages.' }], 'c1'],
            [[screenshot('c1')], 'c2'],
            [[screenshot('c2')], 'c3'],
        ].map(([prompt, next]) => ({
            tools: [fetch],
            prompt: prompt as Input,
            output: [call('fetch', next as string)],
            stripImagesAfterTurns: 2,
        }));
        const working = await conversation(turns);
        expect(JSON.stringify(working.conversation)).not.toContain('[Image removed');

        const answered = await conversation([
            ...turns,
            {
                tools: [fetch],
                prompt: [screenshot('c3')] as Input,
                output: [assistant('Done.')],
                stripImagesAfterTurns: 2,
            },
        ]);
        expect(JSON.stringify(answered.conversation)).not.toContain('base64,aaaa');
    });

    it('declares the requested tools again when a definition changes', async () => {
        const { requests, conversation: stored } = await conversation([
            { tools: [fetch] },
            { tools: [fetch, search] },
            { tools: [tool('fetch', 'A new description.'), search] },
        ]);

        expect(toolNames(requests[2])).toEqual(['fetch', 'search']);
        expect(additions(requests[2].input)).toEqual([]);
        expect(requests[2].tool_choice).toBeUndefined();
        expect(toolState(stored)).toEqual({ declared: requests[2].tools });
    });

    it('counts turns across requests', async () => {
        for (const streaming of [false, true]) {
            const { conversation: stored } = await conversation([
                { tools: [fetch], streaming },
                { tools: [fetch], streaming },
                { tools: [fetch], streaming },
            ]);
            expect(getConversationMeta(stored).turnNumber).toBe(3);
        }
    });

    it('declares the tools again after a compaction', async () => {
        const compaction = { type: 'compaction', id: 'cmp-1', encrypted_content: 'summary' };
        const { requests, conversation: stored } = await conversation([
            { tools: [fetch] },
            { tools: [fetch, search] },
            { tools: [fetch, search], output: [compaction, assistant('ok')] },
            { tools: [fetch, search] },
        ]);

        expect(items(stored)[0]).toEqual(compaction);
        expect(toolNames(requests[3])).toEqual(['fetch', 'search']);
        expect(additions(requests[3].input)).toEqual([]);
    });

    it('sends on-demand compaction without additional_tools items and forgets the tool state', async () => {
        const compaction = { type: 'compaction', id: 'cmp-1', encrypted_content: 'summary' };
        const { requests, conversation: stored } = await conversation([
            { tools: [fetch] },
            { tools: [fetch, search] },
            { compact: true, output: [{ role: 'user', content: 'Next.' }, compaction] },
        ]);

        expect(additions(requests[2].input)).toEqual([]);
        expect(toolState(stored)).toBeUndefined();
        expect(getConversationMeta(stored).turnNumber).toBe(3);
    });

    describe('scope', () => {
        it.each([
            ['gpt-5.3', Providers.openai],
            ['gpt-4.1', Providers.openai],
            ['o3', Providers.openai],
            ['gpt-6-luna', Providers.azure_openai],
            ['gpt-6-luna', Providers.openai_compatible],
            ['openai.gpt-5.3', Providers.bedrock_mantle],
        ])('sends %s on %s the requested tools', async (model, provider) => {
            const { requests, conversation: stored } = await conversation([
                { tools: [fetch], model, provider },
                { tools: [fetch, search], model, provider },
                { tools: [search], model, provider },
            ]);
            expect(requests.map(toolNames)).toEqual([['fetch'], ['fetch', 'search'], ['search']]);
            expect(requests.flatMap((r) => additions(r.input))).toEqual([]);
            expect(requests.map((r) => r.tool_choice)).toEqual([undefined, undefined, undefined]);
            expect(toolState(stored)).toBeUndefined();
        });

        it.each([
            ['gpt-5.4', Providers.openai],
            ['gpt-6.2-astra', Providers.openai],
            ['gpt-7', Providers.openai],
            ['deployment::gpt-6-luna', Providers.azure_foundry],
            ['openai.gpt-5.5', Providers.bedrock_mantle],
        ])('tracks tool changes on %s on %s', async (model, provider) => {
            const { requests } = await conversation([
                { tools: [fetch], model, provider },
                { tools: [fetch, search], model, provider },
            ]);
            expect(toolNames(requests[1])).toEqual(['fetch']);
            expect(additions(requests[1].input)).toEqual([['search']]);
        });

        it('drops additional_tools items when the conversation moves to a model without tool changes', async () => {
            const { requests, conversation: stored } = await conversation([
                { tools: [fetch] },
                { tools: [fetch, search] },
                { tools: [fetch, search], model: 'gpt-4.1' },
            ]);
            expect(toolNames(requests[2])).toEqual(['fetch', 'search']);
            expect(additions(requests[2].input)).toEqual([]);
            expect(additions(items(stored))).toEqual([]);
            expect(toolState(stored)).toBeUndefined();
        });
    });
});
