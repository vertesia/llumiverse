import type {
    ContentBlock,
    ConverseCommandOutput,
    ConverseRequest,
    ConverseStreamOutput,
} from '@aws-sdk/client-bedrock-runtime';
import { PromptRole } from '@llumiverse/common';
import { assert, describe, expect, it, vi } from 'vitest';
import {
    DEEPSEEK_TOOL_CALL_MARKER,
    DeepSeekToolCallMarkerFilter,
    stripDeepSeekToolCallMarker,
    stripDeepSeekToolCallMarkers,
} from './deepseek-tool-marker.js';
import { BedrockDriver } from './index.js';

const MODEL = 'arn:aws:bedrock:us-east-1::foundation-model/deepseek.v3.2';
const MARKER = DEEPSEEK_TOOL_CALL_MARKER;
const tools = [
    {
        name: 'get_weather',
        description: 'Get the weather for a city',
        input_schema: { type: 'object' as const, properties: { city: { type: 'string' } }, required: ['city'] },
    },
];

/** Feeds the text to the filter as one block, split at the given offsets. */
function filtered(text: string, cuts: number[]): string {
    const filter = new DeepSeekToolCallMarkerFilter();
    let out = '';
    let start = 0;
    for (const cut of [...cuts, text.length]) {
        out += filter.push(0, text.slice(start, cut));
        start = cut;
    }
    return out + filter.stop(0);
}

describe('stripDeepSeekToolCallMarker', () => {
    it.each([
        [`Let me check the template reference:\n\n${MARKER}`, 'Let me check the template reference:'],
        [`Checking.  ${MARKER} ${MARKER}\n`, 'Checking.'],
        [MARKER, ''],
        [`Text with ${MARKER} in the middle.`, `Text with ${MARKER} in the middle.`],
        ['a < b and <｜DSML', 'a < b and <｜DSML'],
        ['Plain answer.\n', 'Plain answer.\n'],
    ])('%j -> %j', (input, expected) => {
        expect(stripDeepSeekToolCallMarker(input)).toBe(expected);
    });

    it('drops text blocks that held only a marker and keeps the others untouched', () => {
        const toolUse = { toolUseId: 't1', name: 'get_weather', input: { city: 'Paris' } };
        const kept = { text: 'Unrelated.' };
        expect(
            stripDeepSeekToolCallMarkers([{ text: `Calling.\n\n${MARKER}` }, kept, { toolUse }, { text: MARKER }]),
        ).toEqual([{ text: 'Calling.' }, kept, { toolUse }]);
    });
});

describe('DeepSeekToolCallMarkerFilter', () => {
    const texts = [
        `I'll get the weather for both Rome and Oslo.\n\n${MARKER}`,
        `Checking twice. ${MARKER}  ${MARKER}`,
        `Compare a < b, then <｜DSML｜ is not a call.`,
        `Ends with an open angle <`,
        `Ends with a partial marker <｜DSML｜func`,
        `Marker then trailing space ${MARKER}\n`,
        'No marker at all.',
        '',
    ];

    it.each(texts)('matches the non-streaming strip at every single split of %j', (text) => {
        for (let cut = 0; cut <= text.length; cut++) {
            expect(filtered(text, [cut])).toBe(stripDeepSeekToolCallMarker(text));
        }
    });

    it.each(texts)('matches the non-streaming strip at every pair of splits of %j', (text) => {
        for (let first = 0; first <= text.length; first++) {
            for (let second = first; second <= text.length; second++) {
                expect(filtered(text, [first, second])).toBe(stripDeepSeekToolCallMarker(text));
            }
        }
    });

    it('releases held text as soon as the next delta shows it is not a marker', () => {
        const filter = new DeepSeekToolCallMarkerFilter();
        expect(filter.push(0, 'x <')).toBe('x');
        expect(filter.push(0, ' y')).toBe(' < y');
    });

    it('keeps each content block separate', () => {
        const filter = new DeepSeekToolCallMarkerFilter();
        expect(filter.push(0, 'a\n\n<')).toBe('a');
        expect(filter.push(2, 'b <')).toBe('b');
        expect(filter.push(0, '｜DSML｜function_calls')).toBe('');
        expect(filter.stop(0)).toBe('');
        expect(filter.stop(2)).toBe(' <');
    });

    it('flushes blocks that never stopped, in block order', () => {
        const filter = new DeepSeekToolCallMarkerFilter();
        expect(filter.push(3, 'c ')).toBe('c');
        expect(filter.push(1, `a\n\n${MARKER}`)).toBe('a');
        expect(filter.flush()).toBe(' ');
        expect(filter.flush()).toBe('');
    });
});

// Events as Bedrock ConverseStream returns them for deepseek.v3.2 with tools.
const streamedToolCall: ConverseStreamOutput[] = [
    { messageStart: { role: 'assistant' } },
    { contentBlockDelta: { contentBlockIndex: 0, delta: { text: '' } } },
    { contentBlockDelta: { contentBlockIndex: 0, delta: { text: "I'll get the weather for Rome.\n\n<" } } },
    { contentBlockDelta: { contentBlockIndex: 0, delta: { text: '｜DSML｜function_calls' } } },
    { contentBlockStop: { contentBlockIndex: 0 } },
    {
        contentBlockStart: {
            contentBlockIndex: 1,
            start: { toolUse: { toolUseId: 'tooluse_1', name: 'get_weather' } },
        },
    },
    { contentBlockDelta: { contentBlockIndex: 1, delta: { toolUse: { input: '{"city": "Rome"}' } } } },
    { contentBlockStop: { contentBlockIndex: 1 } },
    { contentBlockDelta: { contentBlockIndex: 2, delta: { text: '' } } },
    { contentBlockStop: { contentBlockIndex: 2 } },
    { messageStop: { stopReason: 'tool_use' } },
    { metadata: { usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30 }, metrics: { latencyMs: 1 } } },
];

function executingDriver(content: ContentBlock[]) {
    const response: ConverseCommandOutput = {
        $metadata: {},
        output: { message: { role: 'assistant', content } },
        stopReason: content.some((block) => block.toolUse) ? 'tool_use' : 'end_turn',
        usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30 },
        metrics: { latencyMs: 1 },
    };
    const converse = vi.fn(async (_request: ConverseRequest) => response);
    const logger = { debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn() };
    const driver = new BedrockDriver({ region: 'us-east-1', logger });
    Object.defineProperty(driver, 'getExecutor', { value: () => ({ converse, destroy: vi.fn() }) });
    return { driver, logger };
}

describe('legacy Converse: DeepSeek tool-call marker', () => {
    it('removes the marker from streamed text and from the persisted conversation', async () => {
        const converseStream = vi.fn(async (_request: ConverseRequest) => ({
            stream: (async function* () {
                yield* streamedToolCall;
            })(),
        }));
        const driver = new BedrockDriver({ region: 'us-east-1' });
        Object.defineProperty(driver, 'getExecutor', { value: () => ({ converseStream, destroy: vi.fn() }) });
        // Skip the model-metadata lookup that decides whether to stream; it would call AWS.
        Object.defineProperty(driver, 'canStream', { value: async () => true });

        const stream = await driver.stream([{ role: PromptRole.user, content: 'Weather in Rome?' }], {
            model: MODEL,
            tools,
        });
        let streamed = '';
        for await (const chunk of stream) streamed += chunk;
        const completion = stream.completion;
        assert(completion, 'Expected a completion');

        expect(streamed).toBe("I'll get the weather for Rome.");
        expect(completion.tool_use).toEqual([
            expect.objectContaining({ id: 'tooluse_1', tool_name: 'get_weather', tool_input: { city: 'Rome' } }),
        ]);
        const assistant = (completion.conversation as ConverseRequest).messages?.at(-1);
        expect(assistant).toEqual({
            role: 'assistant',
            content: [
                { text: "I'll get the weather for Rome." },
                { toolUse: { toolUseId: 'tooluse_1', name: 'get_weather', input: { city: 'Rome' } } },
            ],
        });
    });

    it('removes the marker from a non-streaming result and its persisted conversation', async () => {
        const { driver, logger } = executingDriver([
            { text: `I'll check the weather in Paris.\n\n${MARKER}` },
            { toolUse: { toolUseId: 'tooluse_2', name: 'get_weather', input: { city: 'Paris' } } },
        ]);

        const completion = await driver.execute([{ role: PromptRole.user, content: 'Weather in Paris?' }], {
            model: MODEL,
            tools,
        });

        expect(completion.result).toEqual([{ type: 'text', value: "I'll check the weather in Paris." }]);
        expect(completion.tool_use).toEqual([
            expect.objectContaining({ id: 'tooluse_2', tool_name: 'get_weather', tool_input: { city: 'Paris' } }),
        ]);
        const assistant = (completion.conversation as ConverseRequest).messages?.at(-1);
        expect(assistant?.content).toEqual([
            { text: "I'll check the weather in Paris." },
            { toolUse: { toolUseId: 'tooluse_2', name: 'get_weather', input: { city: 'Paris' } } },
        ]);
        expect(logger.warn).not.toHaveBeenCalled();
    });

    it('logs a marker that Bedrock left without a parsed tool call', async () => {
        const { driver, logger } = executingDriver([{ text: `Let me check the reference: ${MARKER} ${MARKER}` }]);

        const completion = await driver.execute([{ role: PromptRole.user, content: 'Check it.' }], {
            model: MODEL,
            tools,
        });

        expect(completion.result).toEqual([{ type: 'text', value: 'Let me check the reference:' }]);
        expect(logger.warn).toHaveBeenCalledWith(
            { model: MODEL },
            '[Bedrock] DeepSeek wrote a tool-call marker without a parsed tool call',
        );
    });

    it('leaves the text of other models untouched', async () => {
        const model = 'mistral.mistral-large-3-675b-instruct';
        const text = `Quoting the token: ${MARKER}`;
        const { driver, logger } = executingDriver([{ text }]);

        const completion = await driver.execute([{ role: PromptRole.user, content: 'Quote it.' }], { model });

        expect(completion.result).toEqual([{ type: 'text', value: text }]);
        expect((completion.conversation as ConverseRequest).messages?.at(-1)?.content).toEqual([{ text }]);
        expect(logger.warn).not.toHaveBeenCalled();
    });
});
