import type {
    AIModel,
    Completion,
    DriverCompletionStream,
    DriverOptions,
    EmbeddingsOptions,
    EmbeddingsResult,
    ExecutionOptions,
    ModelSearchPayload,
} from '@llumiverse/common';
import { describe, expect, it } from 'vitest';
import { AbstractDriver } from './Driver.js';

class TestDriver extends AbstractDriver<DriverOptions, string> {
    provider = 'test-provider';

    async requestTextCompletion(_prompt: string, _options: ExecutionOptions): Promise<Completion> {
        throw new Error('Not implemented');
    }

    async requestTextCompletionStream(_prompt: string, _options: ExecutionOptions): Promise<DriverCompletionStream> {
        throw new Error('Not implemented');
    }

    async listModels(_params?: ModelSearchPayload): Promise<AIModel[]> {
        return [];
    }

    async validateConnection(): Promise<boolean> {
        return true;
    }

    async generateEmbeddings(_options: EmbeddingsOptions): Promise<EmbeddingsResult> {
        throw new Error('Not implemented');
    }
}

describe('result validation after a provider schema failure', () => {
    const options: ExecutionOptions = {
        model: 'claude-test',
        result_schema: { type: 'object', properties: { total: { type: 'number' } }, required: ['total'] },
    };

    it('reports a validation error instead of coercing locally recoverable JSON', () => {
        const completion: Completion = {
            result: [{ type: 'text', value: '{"total":"123"}' }],
            finish_reason: 'schema_enforcement_failed',
        };
        new TestDriver({}).validateResult(completion, options);

        expect(completion.error).toMatchObject({ code: 'validation_error' });
        expect(completion.error?.message).toContain('schema_enforcement_failed');
        // The failed text is kept on the error only, not offered as the result.
        expect(completion.error?.data).toEqual([{ type: 'text', value: '{"total":"123"}' }]);
        expect(completion.result).toEqual([]);
    });

    it('reports the failure even without a result schema', () => {
        const completion: Completion = { result: [], finish_reason: 'schema_enforcement_failed' };
        new TestDriver({}).validateResult(completion, { model: 'claude-test' });
        expect(completion.error?.code).toBe('validation_error');
    });

    it('still validates and coerces an ordinary stop', () => {
        const completion: Completion = { result: [{ type: 'text', value: '{"total":"123"}' }], finish_reason: 'stop' };
        new TestDriver({}).validateResult(completion, options);
        expect(completion.error).toBeUndefined();
        expect(completion.result).toEqual([{ type: 'json', value: { total: 123 } }]);
    });
});
