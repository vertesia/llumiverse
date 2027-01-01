import type { ExecutionOptions } from '@llumiverse/core';
import type OpenAI from 'openai';
import { describe, expect, it, vi } from 'vitest';
import { OpenAIDriver } from './openai.js';

const prompt: OpenAI.Responses.ResponseInputItem[] = [{ role: 'user', content: 'hello' }];

/** The request that a call sends, streamed or not. */
async function sentRequest(options: Partial<ExecutionOptions>, isStream: boolean) {
    const driver = new OpenAIDriver({ apiKey: 'test-key' });
    const content = [{ type: 'output_text', text: 'hi' }];
    const response = { id: 'resp-1', status: 'completed', output: [{ type: 'message', role: 'assistant', content }] };
    const create = vi.fn(async () => (isStream ? (async function* () {})() : response));
    vi.spyOn(driver.service.responses, 'create').mockImplementation(create as never);
    const all: ExecutionOptions = { model: 'gpt-4.1', ...options };
    await (isStream ? driver.requestTextCompletionStream(prompt, all) : driver.requestTextCompletion(prompt, all));
    return (create.mock.calls as unknown as [OpenAI.Responses.ResponseCreateParams][])[0][0];
}

describe.each([
    ['a request', false],
    ['a streamed request', true],
])('store_response of %s', (_, isStream) => {
    it('leaves the default of the provider when it is not set', async () => {
        expect(await sentRequest({}, isStream)).not.toHaveProperty('store');
    });

    it('asks the provider to keep nothing', async () => {
        expect(await sentRequest({ store_response: false }, isStream)).toMatchObject({ store: false });
    });

    it('wins over the extra body', async () => {
        const model_options = { _option_id: 'openai-text', extra_body: { store: true } } as never;

        expect(await sentRequest({ store_response: false, model_options }, isStream)).toMatchObject({ store: false });
    });
});
