import type {
    AIModel,
    Completion,
    CompletionChunkObject,
    DriverCompletionStream,
    DriverOptions,
    EmbeddingsOptions,
    EmbeddingsResult,
    Logger,
    ModelSearchPayload,
} from '@llumiverse/common';
import { describe, expect, it, vi } from 'vitest';
import { DefaultCompletionStream } from './CompletionStream.js';
import { AbstractDriver } from './Driver.js';
import { parseToolArguments } from './json.js';

/** Streams the chunks it is given, as a provider streams a tool call's arguments in fragments. */
class ChunkStreamDriver extends AbstractDriver<DriverOptions, string> {
    provider = 'test';

    constructor(
        private readonly chunks: CompletionChunkObject[],
        logger: Logger,
    ) {
        super({ logger });
    }

    async requestTextCompletion(): Promise<Completion> {
        throw new Error('not used');
    }

    async requestTextCompletionStream(): Promise<DriverCompletionStream> {
        const chunks = this.chunks;
        return {
            async *[Symbol.asyncIterator]() {
                yield* chunks;
            },
        };
    }

    async listModels(_params?: ModelSearchPayload): Promise<AIModel[]> {
        return [];
    }

    async validateConnection(): Promise<boolean> {
        return true;
    }

    async generateEmbeddings(_options: EmbeddingsOptions): Promise<EmbeddingsResult> {
        throw new Error('not used');
    }
}

function testLogger() {
    return { debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn() } satisfies Logger;
}

/** A single call whose arguments arrive in the given fragments, then a tool_use stop. */
function streamedCall(fragments: string[]): CompletionChunkObject[] {
    return [
        ...fragments.map((fragment, index) => ({
            result: [],
            tool_use: [
                {
                    id: 'tool_0',
                    ...(index === 0 && { _actual_id: 'call_abc' }),
                    tool_name: index === 0 ? 'search' : '',
                    tool_input: fragment,
                },
            ],
        })),
        { result: [], finish_reason: 'tool_use' },
    ];
}

async function runStream(chunks: CompletionChunkObject[]) {
    const logger = testLogger();
    const driver = new ChunkStreamDriver(chunks, logger);
    const stream = new DefaultCompletionStream(driver, 'prompt', { model: 'test-model' });
    try {
        for await (const _chunk of stream) {
            // drain
        }
        return { completion: stream.completion, logger };
    } finally {
        driver.destroy();
    }
}

describe('streamed tool calls whose arguments are not valid JSON', () => {
    it('returns a call with truncated JSON with its raw arguments and the parse error', async () => {
        const raw = '{"query":"quarterly report","limit":';
        const { completion, logger } = await runStream(streamedCall(['{"query":"quarterly', ' report","limit":']));

        expect(completion?.finish_reason).toBe('tool_use');
        expect(completion?.tool_use).toEqual([
            {
                id: 'call_abc',
                tool_name: 'search',
                tool_input: null,
                tool_input_raw: raw,
                tool_input_error: expect.stringMatching(/JSON/),
            },
        ]);
        expect(logger.warn).toHaveBeenCalledTimes(1);
    });

    it('returns a call with a JSON syntax error with its raw arguments and the parse error', async () => {
        const raw = '{"query":"quarterly report" "limit":5}';
        const { completion } = await runStream(streamedCall(['{"query":"quarterly report"', ' "limit":5}']));

        expect(completion?.tool_use).toEqual([
            {
                id: 'call_abc',
                tool_name: 'search',
                tool_input: null,
                tool_input_raw: raw,
                tool_input_error: expect.stringContaining("Expected ',' or '}' after property value"),
            },
        ]);
    });

    it('logs which call was malformed and why, without the argument text', async () => {
        const { logger } = await runStream(streamedCall(['{"secret":"do not log me" oops}']));

        expect(logger.warn).toHaveBeenCalledTimes(1);
        const [details, message] = logger.warn.mock.calls[0] as [Record<string, unknown>, string];
        expect(details).toMatchObject({
            provider: 'test',
            model: 'test-model',
            tool_use_id: 'call_abc',
            tool_name: 'search',
            streaming: true,
        });
        expect(message).toContain('search');
        expect(JSON.stringify(logger.warn.mock.calls)).not.toContain('do not log me');
    });

    it('leaves a valid call unchanged and logs nothing', async () => {
        const { completion, logger } = await runStream(streamedCall(['{"query":"quarterly', ' report","limit":5}']));

        expect(completion?.tool_use).toEqual([
            { id: 'call_abc', tool_name: 'search', tool_input: { query: 'quarterly report', limit: 5 } },
        ]);
        expect(logger.warn).not.toHaveBeenCalled();
    });
});

describe('parseToolArguments', () => {
    it('keeps the parser error without the text V8 quotes from the input', () => {
        const parsed = parseToolArguments('private data, not json');

        expect(parsed.tool_input).toBeNull();
        expect(parsed.tool_input_raw).toBe('private data, not json');
        expect(parsed.tool_input_error).toBeDefined();
        expect(parsed.tool_input_error).not.toContain('private data');
    });

    it('reads empty argument text as a call without arguments', () => {
        expect(parseToolArguments('  ')).toEqual({ tool_input: {} });
    });
});
