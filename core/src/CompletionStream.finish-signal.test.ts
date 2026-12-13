import type {
    AIModel,
    Completion,
    CompletionChunkObject,
    DriverCompletionStream,
    DriverOptions,
    EmbeddingsOptions,
    EmbeddingsResult,
    ModelSearchPayload,
} from '@llumiverse/common';
import { describe, expect, it, vi } from 'vitest';
import { DefaultCompletionStream } from './CompletionStream.js';
import { AbstractDriver } from './Driver.js';

interface ScriptedStream {
    chunks: CompletionChunkObject[];
    finishSignalReceived?: () => boolean;
}

class ScriptedStreamDriver extends AbstractDriver<DriverOptions, string> {
    provider = 'test';

    constructor(private readonly script: ScriptedStream) {
        super({});
    }

    async requestTextCompletion(): Promise<Completion> {
        return { result: [] };
    }

    async requestTextCompletionStream(): Promise<DriverCompletionStream> {
        const { chunks, finishSignalReceived } = this.script;
        return {
            async *[Symbol.asyncIterator]() {
                yield* chunks;
            },
            ...(finishSignalReceived && { finishSignalReceived }),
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

async function drain(script: ScriptedStream) {
    const driver = new ScriptedStreamDriver(script);
    const warn = vi.spyOn(driver.logger, 'warn').mockImplementation(() => undefined);
    const stream = new DefaultCompletionStream(driver, 'prompt', { model: 'test-model' });
    for await (const _chunk of stream) {
        // drain
    }
    return { completion: stream.completion, warn };
}

const truncatedAnswer: CompletionChunkObject[] = [
    { result: [{ type: 'text', value: 'The answer is' }], token_usage: { prompt: 10, result: 4 } },
];

describe('DefaultCompletionStream finish signal', () => {
    it('warns, without failing, when a stream that promises a finish signal ends without one', async () => {
        const { completion, warn } = await drain({ chunks: truncatedAnswer, finishSignalReceived: () => false });

        expect(completion?.result).toEqual([{ type: 'text', value: 'The answer is' }]);
        expect(completion?.finish_reason).toBeUndefined();
        expect(warn).toHaveBeenCalledTimes(1);
        expect(warn).toHaveBeenCalledWith(
            {
                provider: 'test',
                model: 'test-model',
                finish_reason: undefined,
                chunks: 1,
                result_tokens: 4,
                output_chars: 13,
                tool_calls: 0,
            },
            '[test] Completion stream ended without a finish signal; the output may be truncated',
        );
    });

    it('does not warn when the finish signal arrived', async () => {
        const { warn } = await drain({
            chunks: [...truncatedAnswer, { result: [], finish_reason: 'stop' }],
            finishSignalReceived: () => true,
        });

        expect(warn).not.toHaveBeenCalled();
    });

    it('does not warn for a protocol that makes no finish-signal promise', async () => {
        const { warn } = await drain({ chunks: truncatedAnswer });

        expect(warn).not.toHaveBeenCalled();
    });

    it('counts the streamed tool calls of a stream cut after a complete call', async () => {
        const { completion, warn } = await drain({
            chunks: [{ result: [], tool_use: [{ id: 'call_1', tool_name: 'search', tool_input: '{"q":"x"}' }] }],
            finishSignalReceived: () => false,
        });

        expect(completion?.tool_use).toEqual([{ id: 'call_1', tool_name: 'search', tool_input: { q: 'x' } }]);
        expect(warn).toHaveBeenCalledWith(
            expect.objectContaining({ tool_calls: 1, result_tokens: undefined }),
            expect.any(String),
        );
    });
});
