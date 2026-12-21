import type { ConverseRequest } from '@aws-sdk/client-bedrock-runtime';
import type { ExecutionOptions } from '@llumiverse/common';
import { describe, expect, it } from 'vitest';
import { BedrockDriver } from './index.js';

const driver = new BedrockDriver({ region: 'us-east-1' });

function singlePrompt(model: string): ConverseRequest {
    return {
        modelId: model,
        system: [{ text: 'You classify documents.' }],
        messages: [{ role: 'user', content: [{ text: 'An invoice for item 7.' }] }],
    };
}

function prepare(prompt: ConverseRequest, options: Partial<ExecutionOptions> & { model: string }): ConverseRequest {
    return driver.preparePayload(prompt, options as ExecutionOptions);
}

describe('legacy Converse: GPT prompt caching', () => {
    it.each([
        'global.openai.gpt-6.1-terra',
        'us.openai.gpt-5.6-luna',
        'arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.openai.gpt-6.1-terra',
        'global.openai.gpt-7-sol',
    ])('writes only the system block of a single prompt to the cache on %s', (model) => {
        const request = prepare(singlePrompt(model), { model });

        expect(request.additionalModelRequestFields).toMatchObject({ prompt_cache_options: { mode: 'explicit' } });
        expect(request.system).toEqual([{ text: 'You classify documents.' }, { cachePoint: { type: 'default' } }]);
    });

    it('turns caching off for a single prompt without a system block', () => {
        const model = 'global.openai.gpt-6.1-terra';
        const request = prepare({ modelId: model, messages: singlePrompt(model).messages }, { model });

        expect(request.additionalModelRequestFields).toMatchObject({ prompt_cache_options: { mode: 'explicit' } });
        expect(request.system).toBeUndefined();
    });

    it('treats a null conversation as a single prompt', () => {
        const model = 'global.openai.gpt-6.1-terra';
        const request = prepare(singlePrompt(model), { model, conversation: null });

        expect(request.additionalModelRequestFields).toMatchObject({ prompt_cache_options: { mode: 'explicit' } });
    });

    it('leaves an opaque ARN whose backing model is unknown unchanged, whatever its name', () => {
        const model = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/gpt-7-experiment';
        const request = prepare(singlePrompt(model), { model });

        expect(request.additionalModelRequestFields ?? {}).not.toHaveProperty('prompt_cache_options');
        expect(request.system).toEqual([{ text: 'You classify documents.' }]);
    });

    it('keeps the cache points a custom formatter already placed', () => {
        const model = 'global.openai.gpt-6.1-terra';
        const system: ConverseRequest['system'] = [
            { text: 'You classify documents.' },
            { cachePoint: { type: 'default' } },
            { text: 'Today is 2026-12-21.' },
        ];
        const request = prepare({ ...singlePrompt(model), system }, { model });

        expect(request.additionalModelRequestFields ?? {}).not.toHaveProperty('prompt_cache_options');
        expect(request.system).toEqual(system);
    });

    it('keeps the default caching for conversations and keyed prompts', () => {
        const model = 'global.openai.gpt-6.1-terra';
        const continued: ConverseRequest = {
            ...singlePrompt(model),
            messages: [
                { role: 'user', content: [{ text: 'Hello' }] },
                { role: 'assistant', content: [{ text: 'Hi' }] },
                { role: 'user', content: [{ text: 'Classify this.' }] },
            ],
        };
        const requests = [
            prepare(continued, { model }),
            prepare(singlePrompt(model), { model, conversation: [] }),
            prepare(singlePrompt(model), { model, prompt_cache_key: 'agent-run-1' }),
            prepare(singlePrompt(model), { model, prompt_cache_key: 'source-1' }),
        ];

        for (const request of requests) {
            expect(request.additionalModelRequestFields ?? {}).not.toHaveProperty('prompt_cache_options');
            expect(request.system).toEqual([{ text: 'You classify documents.' }]);
        }
    });

    it('leaves GPT models before 5.6 and other model families as they are', () => {
        for (const model of ['us.openai.gpt-5.5', 'global.openai.gpt-5.4', 'amazon.nova-pro-v1:0']) {
            const request = prepare(singlePrompt(model), { model });

            expect(request.additionalModelRequestFields ?? {}).not.toHaveProperty('prompt_cache_options');
            expect(request.system).toEqual([{ text: 'You classify documents.' }]);
        }
    });
});
