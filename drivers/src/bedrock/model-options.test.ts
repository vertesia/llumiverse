import type { ConverseRequest } from '@aws-sdk/client-bedrock-runtime';
import { type ModelOptions, PromptRole, type PromptSegment } from '@llumiverse/common';
import { describe, expect, it, vi } from 'vitest';
import { BedrockDriver } from './index.js';

describe('legacy Converse: Bedrock provider-specific model options', () => {
    it('serializes Claude between-tools mode through Converse reasoning_config', () => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const model = 'anthropic.claude-sonnet-5-5';
        const request = driver.preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            {
                model,
                model_options: {
                    _option_id: 'bedrock-claude',
                    thinking_mode: 'between_tools',
                    effort: 'high',
                    include_thoughts: true,
                    thinking_budget_tokens: 8000,
                },
            },
        );
        expect(request.additionalModelRequestFields).toEqual({
            reasoning_config: { type: 'between_tools' },
            output_config: { effort: 'high' },
        });
    });

    it('asks Converse to drop mismatched thinking blocks for adaptive Claude Sonnet 5.5', () => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const model = 'us.anthropic.claude-sonnet-5-5';
        const request = driver.preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            { model, model_options: { _option_id: 'bedrock-claude', effort: 'medium' } },
        );
        expect(request.additionalModelRequestFields).toEqual({
            reasoning_config: {
                type: 'adaptive',
                display: 'omitted',
                block_binding: { prefix_mismatch_behavior: 'drop_block' },
            },
            anthropic_beta: ['thinking-binding-controls-2026-08-01'],
            output_config: { effort: 'medium' },
        });
    });

    it('sends no thinking binding to Claude Opus 4.6, which rejects block_binding on Bedrock', () => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const model = 'us.anthropic.claude-opus-4-6-v1';
        const request = driver.preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            { model, model_options: { _option_id: 'bedrock-claude', effort: 'medium' } },
        );
        expect(request.additionalModelRequestFields).toMatchObject({ reasoning_config: { type: 'adaptive' } });
        expect(request.additionalModelRequestFields).not.toHaveProperty('anthropic_beta');
        expect(request.additionalModelRequestFields).not.toHaveProperty('reasoning_config.block_binding');
    });

    it.each([
        ['amazon.nova-pro-v1:0', { _option_id: 'bedrock-nova', top_k: 12 }, { inferenceConfig: { topK: 12 } }],
        ['mistral.mixtral-8x7b-instruct-v0:1', { _option_id: 'bedrock-mistral', top_k: 12 }, { top_k: 12 }],
        ['cohere.command-text-v14', { _option_id: 'bedrock-cohere-command', top_k: 12 }, { k: 12 }],
        [
            'cohere.command-r-v1:0',
            { _option_id: 'bedrock-cohere-command', top_k: 12, presence_penalty: 0.4, frequency_penalty: 0.2 },
            { k: 12, presence_penalty: 0.4, frequency_penalty: 0.2 },
        ],
        [
            'ai21.jamba-1-5-large-v1:0',
            { _option_id: 'bedrock-ai21', presence_penalty: 0.4, frequency_penalty: 0.2 },
            { presence_penalty: 0.4, frequency_penalty: 0.2 },
        ],
        [
            'ai21.j2-ultra-v1',
            { _option_id: 'bedrock-ai21', presence_penalty: 0.4, frequency_penalty: 0.2 },
            { presencePenalty: { scale: 0.4 }, frequencyPenalty: { scale: 0.2 } },
        ],
    ] satisfies [string, ModelOptions, object][])(
        'serializes supported fields for %s',
        (model, model_options, expected) => {
            const driver = new BedrockDriver({ region: 'us-east-1' });
            const request = driver.preparePayload(
                { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
                { model, model_options },
            );
            expect(request.additionalModelRequestFields).toEqual(expected);
        },
    );
});

describe('Bedrock Converse Grok options', () => {
    it('transports supplied Grok effort through the reasoning field', () => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const model = 'global.xai.grok-4.7';
        const request = driver.preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            { model, model_options: { _option_id: 'bedrock-converse', effort: 'xhigh', max_tokens: 100 } },
        );
        expect(request.additionalModelRequestFields).toEqual({ reasoning: { effort: 'xhigh' } });
    });

    it('omits the reasoning field when Grok effort is not supplied', () => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const model = 'us.xai.grok-4.7';
        const request = driver.preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            { model, model_options: { _option_id: 'bedrock-converse', max_tokens: 100 } },
        );
        expect(request.additionalModelRequestFields).toBeUndefined();
    });
});

describe('Bedrock Converse Z.AI GLM options', () => {
    const segments: PromptSegment[] = [{ role: PromptRole.user, content: 'hello' }];
    const prepare = (model: string, model_options: ModelOptions) =>
        new BedrockDriver({ region: 'us-east-1' }).preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            { model, model_options },
        );

    it.each([
        ['us.zai.glm-5.4', 'low'],
        ['global.zai.glm-5.4', 'max'],
        ['global.zai.glm-5.3', 'xhigh'],
        ['us.zai.glm-5.5', 'high'],
    ] as const)('sends supplied effort for %s as reasoning_effort %s', (model, effort) => {
        const request = prepare(model, { _option_id: 'bedrock-converse', effort, max_tokens: 100 });
        expect(request.additionalModelRequestFields).toEqual({ reasoning_effort: effort });
        expect(request.inferenceConfig).toMatchObject({ maxTokens: 100 });
    });

    it('accepts the legacy reasoning_effort alias for GLM', () => {
        const request = prepare('us.zai.glm-5.4', { _option_id: 'bedrock-converse', reasoning_effort: 'low' });
        expect(request.additionalModelRequestFields).toEqual({ reasoning_effort: 'low' });
    });

    it('passes a supplied effort through for Bedrock to validate, even outside the documented levels', () => {
        const request = prepare('global.zai.glm-5.4', { _option_id: 'bedrock-converse', effort: 'medium' });
        expect(request.additionalModelRequestFields).toEqual({ reasoning_effort: 'medium' });
    });

    function profileDriver(getInferenceProfile: () => Promise<{ models: { modelArn: string }[] }>) {
        const converse = vi.fn(async (_request: ConverseRequest) => ({
            $metadata: {},
            output: { message: { role: 'assistant' as const, content: [{ text: 'ok' }] } },
            stopReason: 'end_turn' as const,
            usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
            metrics: { latencyMs: 1 },
        }));
        const warn = vi.fn();
        const driver = new BedrockDriver({
            region: 'us-east-1',
            logger: { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() },
        });
        Object.defineProperty(driver, 'getExecutor', { value: () => ({ converse, destroy: vi.fn() }) });
        Object.defineProperty(driver, 'getService', { value: () => ({ getInferenceProfile }) });
        return { driver, converse, warn };
    }

    it('identifies GLM behind an application inference profile and keeps the profile ARN as the model', async () => {
        const arn = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/team-coder';
        const getInferenceProfile = vi.fn(async () => ({
            models: [{ modelArn: 'arn:aws:bedrock:us-east-1::foundation-model/zai.glm-5.4' }],
        }));
        const { driver, converse } = profileDriver(getInferenceProfile);
        const options = {
            model: arn,
            model_options: { _option_id: 'bedrock-converse' as const, effort: 'low' as const },
        };

        await driver.requestTextCompletion(await driver.createPrompt(segments, options), options);

        expect(converse).toHaveBeenCalledOnce();
        expect(converse.mock.calls[0][0]).toMatchObject({
            modelId: arn,
            additionalModelRequestFields: { reasoning_effort: 'low' },
        });
        // Resolved once for the prompt, then read from the cache for the request.
        expect(getInferenceProfile).toHaveBeenCalledOnce();
    });

    it('resolves a cold profile for a custom-formatted prompt without effort, and sends no effort', async () => {
        const arn = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/no-effort';
        const getInferenceProfile = vi.fn(async () => ({
            models: [{ modelArn: 'arn:aws:bedrock:us-east-1::foundation-model/zai.glm-5.4' }],
        }));
        const { driver, converse, warn } = profileDriver(getInferenceProfile);
        const options = { model: arn, model_options: { _option_id: 'bedrock-converse' as const, max_tokens: 100 } };
        // A prompt built without createPrompt, so the profile has not been resolved and cached by formatPrompt.
        const prompt: ConverseRequest = { modelId: arn, messages: [{ role: 'user', content: [{ text: 'hello' }] }] };

        await driver.requestTextCompletion(prompt, options);

        expect(getInferenceProfile).toHaveBeenCalledOnce();
        expect(converse.mock.calls[0][0].additionalModelRequestFields ?? {}).toEqual({});
        expect(warn).not.toHaveBeenCalled();
    });

    it('reads no profile for a keyed request without effort', async () => {
        const arn = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/keyed';
        const getInferenceProfile = vi.fn(async () => ({
            models: [{ modelArn: 'arn:aws:bedrock:us-east-1::foundation-model/openai.gpt-6.1-terra' }],
        }));
        const { driver, converse } = profileDriver(getInferenceProfile);
        const options = {
            model: arn,
            prompt_cache_key: 'source-1',
            model_options: { _option_id: 'bedrock-converse' as const, max_tokens: 100 },
        };
        const prompt: ConverseRequest = { modelId: arn, messages: [{ role: 'user', content: [{ text: 'hello' }] }] };

        await driver.requestTextCompletion(prompt, options);

        expect(getInferenceProfile).not.toHaveBeenCalled();
        expect(converse.mock.calls[0][0].additionalModelRequestFields ?? {}).not.toHaveProperty('prompt_cache_options');
    });

    it('applies the GPT cache layout behind a cold profile on a custom-formatted prompt', async () => {
        const arn = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/gpt-custom-format';
        const getInferenceProfile = vi.fn(async () => ({
            models: [{ modelArn: 'arn:aws:bedrock:us-east-1::foundation-model/openai.gpt-6.1-terra' }],
        }));
        const { driver, converse } = profileDriver(getInferenceProfile);
        const options = { model: arn, model_options: { _option_id: 'bedrock-converse' as const, max_tokens: 100 } };
        const prompt: ConverseRequest = {
            modelId: arn,
            system: [{ text: 'Classify the document.' }],
            messages: [{ role: 'user', content: [{ text: 'hello' }] }],
        };

        await driver.requestTextCompletion(prompt, options);

        expect(converse.mock.calls[0][0]).toMatchObject({
            modelId: arn,
            additionalModelRequestFields: { prompt_cache_options: { mode: 'explicit' } },
        });
    });

    it('uses the backing model resolved for the prompt when no effort is supplied', async () => {
        const arn = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/gpt-classifier';
        const getInferenceProfile = vi.fn(async () => ({
            models: [{ modelArn: 'arn:aws:bedrock:us-east-1::foundation-model/openai.gpt-6.1-terra' }],
        }));
        const { driver, converse } = profileDriver(getInferenceProfile);
        const options = { model: arn, model_options: { _option_id: 'bedrock-converse' as const, max_tokens: 100 } };
        const prompt: PromptSegment[] = [
            { role: PromptRole.system, content: 'Classify the document.' },
            { role: PromptRole.user, content: 'hello' },
        ];

        await driver.requestTextCompletion(await driver.createPrompt(prompt, options), options);

        expect(converse.mock.calls[0][0]).toMatchObject({
            modelId: arn,
            additionalModelRequestFields: { prompt_cache_options: { mode: 'explicit' } },
        });
        expect(getInferenceProfile).toHaveBeenCalledOnce();
    });

    it('sends no GLM effort field behind a resolved profile when no effort is supplied', async () => {
        const arn = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/glm-no-effort';
        const getInferenceProfile = vi.fn(async () => ({
            models: [{ modelArn: 'arn:aws:bedrock:us-east-1::foundation-model/zai.glm-5.4' }],
        }));
        const { driver, converse } = profileDriver(getInferenceProfile);
        const options = { model: arn, model_options: { _option_id: 'bedrock-converse' as const, max_tokens: 100 } };

        await driver.requestTextCompletion(await driver.createPrompt(segments, options), options);

        expect(converse.mock.calls[0][0].additionalModelRequestFields ?? {}).toEqual({});
    });

    it('logs the effort it cannot send when the profile cannot be read', async () => {
        const arn = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/unreadable';
        const getInferenceProfile = vi.fn(async (): Promise<{ models: { modelArn: string }[] }> => {
            throw new Error('AccessDeniedException');
        });
        const { driver, converse, warn } = profileDriver(getInferenceProfile);
        const options = {
            model: arn,
            model_options: { _option_id: 'bedrock-converse' as const, effort: 'high' as const },
        };

        await driver.requestTextCompletion(await driver.createPrompt(segments, options), options);

        expect(converse.mock.calls[0][0]).not.toHaveProperty('additionalModelRequestFields');
        expect(warn).toHaveBeenCalledWith(
            { model: arn, option_names: ['effort'], reason: 'bedrock_base_model_unresolved' },
            expect.any(String),
        );
    });

    it.each(['us.zai.glm-5.4', 'global.zai.glm-5.3', 'zai.glm-5'])(
        'omits reasoning_effort when no effort is supplied for %s',
        (model) => {
            const request = prepare(model, { _option_id: 'bedrock-converse', max_tokens: 100 });
            expect(request.additionalModelRequestFields).toBeUndefined();
        },
    );
});

describe('Bedrock Converse Amazon Ergo options', () => {
    type ResultSchema = Parameters<BedrockDriver['preparePayload']>[1]['result_schema'];
    const prepare = (model: string, model_options: ModelOptions, result_schema?: ResultSchema) =>
        new BedrockDriver({ region: 'us-east-1' }).preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            { model, model_options, ...(result_schema && { result_schema }) },
        );

    it.each(['low', 'xhigh', 'max'] as const)(
        'transports supplied Ergo effort %s through the reasoning field',
        (effort) => {
            const request = prepare('global.amazon.ergo-1.0', {
                _option_id: 'bedrock-converse',
                effort,
                max_tokens: 8192,
            });
            expect(request.additionalModelRequestFields).toEqual({ reasoning: { effort } });
            expect(request.inferenceConfig).toMatchObject({ maxTokens: 8192 });
        },
    );

    it('transports effort for the inference-profile ARNs that model listing returns', () => {
        const request = prepare('arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0', {
            _option_id: 'bedrock-converse',
            effort: 'high',
        });
        expect(request.additionalModelRequestFields).toEqual({ reasoning: { effort: 'high' } });
    });

    it('accepts the legacy reasoning_effort alias for Ergo', () => {
        const request = prepare('us.amazon.ergo-1.0', { _option_id: 'bedrock-converse', reasoning_effort: 'medium' });
        expect(request.additionalModelRequestFields).toEqual({ reasoning: { effort: 'medium' } });
    });

    it('omits the reasoning field when Ergo effort is not supplied', () => {
        const request = prepare('us.amazon.ergo-1.0', { _option_id: 'bedrock-converse' });
        expect(request.additionalModelRequestFields).toBeUndefined();
    });

    it('uses native structured output for Ergo instead of a JSON prefill', () => {
        const schema: ResultSchema = { type: 'object', properties: { a: { type: 'string' } }, required: ['a'] };
        const request = prepare('global.amazon.ergo-1.0', { _option_id: 'bedrock-converse' }, schema);
        expect(request.outputConfig).toBeDefined();
        expect(request.messages?.at(-1)?.role).toBe('user');
    });
});

describe('Bedrock Converse closed-weight GPT options', () => {
    it('warns when canonical GPT effort overrides a conflicting alias', () => {
        const logger = { warn: vi.fn(), info: vi.fn(), debug: vi.fn(), error: vi.fn() };
        const driver = new BedrockDriver({ region: 'us-east-1', logger });
        const model = 'openai.gpt-6.1-sol';
        const request = driver.preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            { model, model_options: { _option_id: 'bedrock-converse', effort: 'low', reasoning_effort: 'high' } },
        );
        expect(request.additionalModelRequestFields).toMatchObject({ reasoning: { effort: 'low' } });
        expect(logger.warn).toHaveBeenCalledWith(
            { model, option_names: ['reasoning_effort'], reason: 'openai_effort_alias_precedence' },
            'Model option compatibility exception changed caller input',
        );
    });

    it.each([
        'openai.gpt-5.5',
        'us.openai.gpt-5.6-sol',
        'global.openai.gpt-6-luna',
        'us.openai.gpt-6.1-sol',
        'us.openai.gpt-daybreak-blue-5.6-sol',
        'arn:aws:bedrock:us-east-1:000000000000:inference-profile/global.openai.gpt-6-luna',
    ])('transports effort and strict output together for %s', (model) => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const result_schema = {
            type: 'object' as const,
            properties: { answer: { type: 'string' as const } },
            required: ['answer'],
            additionalProperties: false,
        };
        const request = driver.preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            {
                model,
                result_schema,
                model_options: {
                    _option_id: 'bedrock-converse',
                    effort: 'high',
                    reasoning_effort: 'low',
                    verbosity: 'low',
                    temperature: 0.7,
                    top_p: 0.9,
                    stop_sequence: ['STOP'],
                    max_tokens: 100,
                },
            },
        );
        expect(request.modelId).toBe(model);
        expect(request.inferenceConfig).toEqual({
            maxTokens: 100,
            temperature: 0.7,
            topP: 0.9,
            stopSequences: ['STOP'],
        });
        expect(request.additionalModelRequestFields).toEqual({
            reasoning: { effort: 'high' },
            text: { verbosity: 'low', format: { strict: true } },
            // GPT-5.6 and later write only the system block of a single prompt to the cache (gpt-prompt-cache.test.ts).
            ...(model === 'openai.gpt-5.5' ? {} : { prompt_cache_options: { mode: 'explicit' } }),
        });
        expect(request.outputConfig?.textFormat?.structure?.jsonSchema?.schema).toBe(JSON.stringify(result_schema));
    });

    it.each([undefined, 0])('preserves omitted and zero GPT sampling values (%s) without warnings', (value) => {
        const logger = { warn: vi.fn(), info: vi.fn(), debug: vi.fn(), error: vi.fn() };
        const driver = new BedrockDriver({ region: 'us-east-1', logger });
        const model = 'global.openai.gpt-6-luna';
        const model_options: ModelOptions = {
            _option_id: 'bedrock-converse',
            temperature: value,
            top_p: value,
            stop_sequence: value === undefined ? undefined : ['STOP'],
        };
        const original = { ...model_options };
        const request = driver.preparePayload(
            { modelId: model, messages: [{ role: 'user', content: [{ text: 'hello' }] }] },
            { model, model_options },
        );
        expect(request.inferenceConfig).toEqual(
            value === undefined ? undefined : { temperature: 0, topP: 0, stopSequences: ['STOP'] },
        );
        expect(model_options).toEqual(original);
        expect(logger.warn).not.toHaveBeenCalled();
    });

    it.each(['none', 'max'] as const)('preserves the reasoning_effort alias value %s', (reasoning_effort) => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const request = driver.preparePayload(
            { modelId: undefined, messages: [] },
            {
                model: 'us.openai.gpt-6-luna',
                model_options: { _option_id: 'bedrock-converse', reasoning_effort },
            },
        );
        expect(request.additionalModelRequestFields).toMatchObject({ reasoning: { effort: reasoning_effort } });
    });

    it('leaves reasoning to provider defaults when effort is unset', () => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const request = driver.preparePayload({ modelId: undefined, messages: [] }, { model: 'us.openai.gpt-6.1-sol' });
        expect(request.additionalModelRequestFields).not.toHaveProperty('reasoning');
    });
});

describe('Bedrock Nova extended thinking', () => {
    it.each(['none', 'low', 'medium', 'high'] as const)('transports %s effort', (effort) => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const request = driver.preparePayload(
            { modelId: undefined, messages: [] },
            {
                model: 'us.amazon.nova-2-lite-v1:0',
                model_options: { _option_id: 'bedrock-nova', effort, max_tokens: 1000, temperature: 0.7, top_k: 12 },
            },
        );
        expect(request.additionalModelRequestFields).toEqual({
            inferenceConfig: { topK: 12 },
            reasoningConfig: effort === 'none' ? { type: 'disabled' } : { type: 'enabled', maxReasoningEffort: effort },
        });
        expect(request.inferenceConfig).toEqual({ maxTokens: 1000, temperature: 0.7 });
    });

    it('passes explicit effort through for Nova versions without known reasoning support', () => {
        const request = new BedrockDriver({ region: 'us-east-1' }).preparePayload(
            { modelId: undefined, messages: [] },
            { model: 'amazon.nova-pro-v1:0', model_options: { _option_id: 'bedrock-nova', effort: 'high' } },
        );
        expect(request.additionalModelRequestFields).toEqual({
            reasoningConfig: { type: 'enabled', maxReasoningEffort: 'high' },
        });
    });

    it('preserves Nova 1.5 high-effort output and sampling controls', () => {
        const driver = new BedrockDriver({ region: 'us-east-1' });
        const request = driver.preparePayload(
            { modelId: undefined, messages: [] },
            {
                model: 'amazon.nova-lite-1-5-v1:0',
                model_options: { _option_id: 'bedrock-nova', effort: 'high', max_tokens: 40000, temperature: 0 },
            },
        );
        expect(request.additionalModelRequestFields).toMatchObject({
            reasoningConfig: { type: 'enabled', maxReasoningEffort: 'high' },
        });
        expect(request.inferenceConfig).toEqual({ maxTokens: 40000, temperature: 0 });
    });

    it('preserves provider defaults when effort is unset', () => {
        const request = new BedrockDriver({ region: 'us-east-1' }).preparePayload(
            { modelId: undefined, messages: [] },
            {
                model: 'amazon.nova-2-lite-v1:0',
                model_options: { _option_id: 'bedrock-nova', max_tokens: 1000 },
            },
        );
        expect(request.additionalModelRequestFields).toBeUndefined();
        expect(request.inferenceConfig).toEqual({ maxTokens: 1000 });
    });
});
