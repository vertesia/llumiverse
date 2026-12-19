import { describe, expect, it } from 'vitest';
import { getContextWindowSize, getMaxInputTokens, getMaxOutputTokens } from './context-windows.js';

describe('Claude context window limits', () => {
    it.each([
        'claude-sonnet-5',
        'claude-fable-5',
        'claude-mythos-5',
        'claude-fable-5-2',
        'claude-mythos-5-2',
        'global.anthropic.claude-fable-5-2',
        'claude-mythos-preview',
        'claude-sonnet-5-20260701',
        'publishers/anthropic/models/claude-sonnet-5@20260701',
        'us.anthropic.claude-sonnet-5-v1:0',
        'arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-5-v1:0',
        'claude-sonnet-5-1',
    ])('uses future-compatible limits for %s', (model) => {
        expect(getMaxOutputTokens(model)).toBe(128_000);
        expect(getContextWindowSize(model)).toBe(1_000_000);
    });

    it('uses the 1M context and 128K output limits for Claude 4.6 outside Bedrock', () => {
        for (const model of ['claude-sonnet-4-6', 'claude-opus-4-6']) {
            expect(getMaxOutputTokens(model)).toBe(128_000);
            expect(getContextWindowSize(model)).toBe(1_000_000);
        }
    });

    it('preserves release limits for older Claude models', () => {
        expect(getMaxOutputTokens('claude-3-5-sonnet-20241022')).toBe(8192);
        expect(getContextWindowSize('claude-3-5-sonnet-20241022')).toBe(200_000);
    });
});

describe('OpenAI context window limits', () => {
    it.each(['gpt-5', 'gpt-5.2', 'models/gpt-5.3-20260101'])('preserves GPT-5 through 5.3 limits for %s', (model) => {
        expect(getMaxOutputTokens(model)).toBe(128_000);
        expect(getContextWindowSize(model)).toBe(400_000);
    });

    it.each(['gpt-5.4', 'gpt-5.6-sol', 'models/gpt-5.7-20270101'])(
        'uses current and future GPT-5 context limits for %s',
        (model) => {
            expect(getMaxOutputTokens(model)).toBe(128_000);
            expect(getContextWindowSize(model)).toBe(1_050_000);
        },
    );

    it('normalizes uppercase qualified IDs', () => {
        expect(getContextWindowSize('~OPENAI/GPT-5.6-SOL')).toBe(1_050_000);
        expect(getMaxOutputTokens('~OPENAI/GPT-5.6-SOL')).toBe(128_000);
    });

    it.each(['openai.gpt-5.4', 'us.openai.gpt-5.6-sol-v1:0'])(
        'does not infer transport limits from a source-qualified model ID for %s',
        (model) => {
            expect(getMaxOutputTokens(model)).toBe(128_000);
            expect(getContextWindowSize(model)).toBe(1_050_000);
        },
    );

    it('preserves the larger GPT-5 Pro output limit and o-series limits', () => {
        expect(getMaxOutputTokens('gpt-5-pro')).toBe(272_000);
        expect(getMaxOutputTokens('gpt-5.4-pro')).toBe(128_000);
        expect(getMaxOutputTokens('gpt-6-pro')).toBe(128_000);
        expect(getMaxOutputTokens('o4-mini')).toBe(100_000);
        expect(getMaxOutputTokens('~O5-PREVIEW')).toBe(100_000);
        expect(getContextWindowSize('~O5-PREVIEW')).toBe(200_000);
    });
});

describe('open-model context window limits', () => {
    it('inherits the newest known Llama context rule for future versions', () => {
        expect(getContextWindowSize('meta-llama/LLAMA-5-SCOUT')).toBe(10_000_000);
        expect(getContextWindowSize('meta.llama6-maverick-v1:0')).toBe(1_000_000);
    });

    it('uses current Mistral limits and leaves unknown limits unset', () => {
        expect(getContextWindowSize('mistral-small-2603')).toBe(256_000);
        expect(getContextWindowSize('mistral-medium-3.6')).toBe(256_000);
        expect(getContextWindowSize('magistral-medium-2509')).toBe(128_000);
        expect(getContextWindowSize('voxtral-small-2507')).toBe(32_000);
        expect(getContextWindowSize('labs-leanstral-1-5')).toBe(256_000);
        expect(getContextWindowSize('future-provider/new-capability-v1')).toBeUndefined();
    });

    it.each([
        'mistral-5-flash',
        'mistral-5-nano',
        'mistral-5-0-flash',
        'mistral-5-0-nano',
        'mistralai/mistral-5-flash',
        'mistralai/mistral-5-nano:batch',
        'mistral.mistral-5-flash',
        'MISTRAL-5-FLASH',
        'mistral-6-flash',
    ])('uses published Mistral 5 limits for %s', (model) => {
        expect(getContextWindowSize(model)).toBe(1_048_576);
        expect(getMaxOutputTokens(model)).toBe(262_144);
        expect(getMaxInputTokens(model)).toBe(1_048_576 - 262_144);
    });

    it('keeps legacy Mistral parameter-size and dated models off Mistral 5 limits', () => {
        expect(getMaxOutputTokens('mistral-7b-instruct-v0:2')).toBe(8_192);
        expect(getContextWindowSize('mistral-7b-instruct-v0:2')).toBeUndefined();
        expect(getMaxOutputTokens('open-mistral-7b')).toBe(8_192);
        expect(getContextWindowSize('open-mistral-7b')).toBe(32_000);
        expect(getMaxOutputTokens('mistral-large-2411')).toBe(8_192);
        expect(getContextWindowSize('mistral-large-2411')).toBe(256_000);
    });

    it.each([
        'amazon.ergo-1.0',
        'global.amazon.ergo-1.0',
        'us.amazon.ergo-1.0',
        'eu.amazon.ergo-1.0',
        'arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0',
        'arn:aws:bedrock:us-east-1::foundation-model/amazon.ergo-1.0',
        'amazon.ergo-2.0',
        'amazon/ergo-1.0',
        'amazon/ergo-1.0:tee',
    ])('uses published Amazon Ergo limits for %s', (model) => {
        expect(getContextWindowSize(model)).toBe(1_000_000);
        expect(getMaxOutputTokens(model)).toBe(131_072);
        expect(getMaxInputTokens(model)).toBe(1_000_000 - 131_072);
    });

    it.each(['ergonomic-7b', 'vergo-1.0'])('does not apply Amazon Ergo limits to %s', (model) => {
        expect(getContextWindowSize(model)).toBeUndefined();
    });
});

describe('Grok, GLM and Qwen context window limits', () => {
    it.each([
        ['grok-4.7', 500_000],
        ['x-ai/grok-4.6', 500_000],
        ['grok-4.5', 500_000],
        ['grok-4.3', 1_000_000],
        // The 4.20 line is not ordered after the single-digit releases.
        ['grok-4.20-0309-reasoning', 1_000_000],
        ['grok-build-0.1', 256_000],
    ])('uses the published xAI context window for %s', (model, contextWindow) => {
        expect(getContextWindowSize(model)).toBe(contextWindow);
    });

    it.each([
        ['glm-4.5', 128_000, 32_768],
        ['z-ai/glm-4.6', 200_000, 128_000],
        ['glm-4.7-flash', 200_000, 128_000],
        ['glm-5-turbo', 200_000, 128_000],
        ['glm-5.1', 200_000, 128_000],
        ['glm-5.2', 1_000_000, 128_000],
        ['glm-5.3', 1_000_000, 131_072],
        // Vision variants keep the earlier rule until their limits are published.
        ['glm-4.5v', 128_000, 32_768],
        ['glm-5v-turbo', 128_000, 32_768],
    ])('uses the published Z.ai limits for %s', (model, contextWindow, maxOutput) => {
        expect(getContextWindowSize(model)).toBe(contextWindow);
        expect(getMaxOutputTokens(model)).toBe(maxOutput);
    });

    it.each([
        ['qwen3.5-plus', 1_000_000, 65_536],
        ['qwen/qwen3.6-flash', 1_000_000, 65_536],
        ['qwen3.7-max', 1_000_000, 131_072],
        ['qwen/qwen3.8-max-0902', 1_000_000, 131_072],
        ['qwen3.9-plus', 1_000_000, 131_072],
        // https://www.alibabacloud.com/help/en/model-studio/qwen3-8-omni-flash
        ['qwen/qwen3.8-omni-flash', 1_000_000, 131_072],
        // Open-weight sizes and earlier hosted tiers keep the open-weight window.
        ['qwen/qwen3.8-27b', 262_144, 32_768],
        ['qwen3-max', 262_144, 32_768],
    ])('uses the published Qwen hosted-tier limits for %s', (model, contextWindow, maxOutput) => {
        expect(getContextWindowSize(model)).toBe(contextWindow);
        expect(getMaxOutputTokens(model)).toBe(maxOutput);
    });
});
