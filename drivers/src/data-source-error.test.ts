import {
    type AbstractDriver,
    type DataSource,
    DataSourceError,
    LlumiverseError,
    type LlumiverseErrorContext,
    PromptRole,
} from '@llumiverse/core';
import { describe, expect, it } from 'vitest';
import { getProp } from '../test/__helpers__/test-utils.js';
import { BedrockDriver } from './bedrock/index.js';
import { OpenAIChatCompletionsDriver } from './openai/openai_chat_completions.js';
import { VertexAIDriver } from './vertexai/index.js';

// A source that cannot be read is a failure of the input. Whatever its own status or message says, no
// driver may report it as a response of its provider: these drivers each classify provider errors their
// own way (the OpenAI SDK error shape, and two `formatLlumiverseError` overrides).
const drivers: { name: string; model: string; create: () => AbstractDriver }[] = [
    {
        name: 'openai_compatible',
        model: 'test-model',
        create: () => new OpenAIChatCompletionsDriver({ apiKey: 'test', endpoint: 'https://example.test/v1' }),
    },
    {
        name: 'vertexai',
        model: 'gemini-2.5-flash',
        create: () => new VertexAIDriver({ project: 'test', region: 'global' }),
    },
    {
        name: 'bedrock',
        model: 'anthropic.claude-3-haiku-20240307-v1:0',
        create: () => new BedrockDriver({ region: 'us-east-1' }),
    },
];

const HEURISTIC_MESSAGES = ['Request timeout', 'Too many requests (status: 429)', 'rate limit exceeded', 'gone'];
const RETRYABLE = [true, false] as const;
const statuses = [undefined, ...Array.from({ length: 200 }, (_, index) => 400 + index)];
const sourceErrors = () =>
    statuses.map(
        (status, index) =>
            new DataSourceError(`Failed to read source: ${HEURISTIC_MESSAGES[index % HEURISTIC_MESSAGES.length]}`, {
                retryable: RETRYABLE[index % RETRYABLE.length],
                status,
            }),
    );

function failingSource(error: DataSourceError, name = 'image.png', mime_type = 'image/png'): DataSource {
    const fail = () => Promise.reject(error);
    return { name, mime_type, getStream: fail, getURL: fail, getURI: fail };
}

function expectDataSourceFailure(error: unknown, source: DataSourceError) {
    expect(error).toBeInstanceOf(LlumiverseError);
    expect(error).toMatchObject({
        name: 'DataSourceError',
        message: source.message,
        retryable: source.retryable,
        originalError: source,
    });
    expect(getProp(error, 'code')).toBeUndefined();
}

describe.each(drivers)('$name data source errors', ({ model, create }) => {
    const context: LlumiverseErrorContext = { provider: 'test', model, operation: 'execute' };

    it('reports an unreadable prompt file as an input failure for every source status', async () => {
        const driver = create();
        for (const source of sourceErrors()) {
            const segments = [{ role: PromptRole.user, content: 'Describe', files: [failingSource(source)] }];
            for (const run of [() => driver.execute(segments, { model }), () => driver.stream(segments, { model })]) {
                expectDataSourceFailure(await run().catch((caught: unknown) => caught), source);
            }
        }
    });

    it('recognises a source failure that an SDK wrapped, for every source status', () => {
        const driver = create();
        for (const source of sourceErrors()) {
            const wrapped = Object.assign(new Error('Connection error.', { cause: source }), { status: 503 });
            expectDataSourceFailure(driver.toLlumiverseError(wrapped, context), source);
        }
    });
});

describe('openai_compatible audio request data source errors', () => {
    // The audio route reads its file outside the base driver's prompt and request handling.
    it('reports an unreadable audio file as an input failure for every source status', async () => {
        const driver = new OpenAIChatCompletionsDriver({ apiKey: 'test', endpoint: 'https://example.test/v1' });
        for (const source of sourceErrors()) {
            const files = [failingSource(source, 'speech.mp3', 'audio/mpeg')];
            const error = await driver
                .execute([{ role: PromptRole.user, content: '', files }], { model: 'gpt-4o-transcribe' })
                .catch((caught: unknown) => caught);
            expectDataSourceFailure(error, source);
        }
    });
});

describe('bedrock embeddings data source errors', () => {
    // Embedding inputs are read inside the request's own error handling, which formats any error that
    // carries a numeric status as a provider failure and rethrows any other as a validation error.
    it('reports an unreadable media input as an input failure for every source status', async () => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        for (const source of sourceErrors()) {
            const error = await driver
                .generateEmbeddings({ inputs: [{ type: 'image', source: failingSource(source) }] })
                .catch((caught: unknown) => caught);
            expectDataSourceFailure(error, source);
        }
    });
});
