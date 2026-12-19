import { describe, expect, it } from 'vitest';
import { getBedrockModelKnowledge } from '../capability/bedrock-models.js';
import { getModelCapabilities } from '../capability.js';
import { resolveModelProfile } from '../model-directory.js';
import { getOptions } from '../options.js';
import { OptionType, Providers } from '../types.js';
import { getBedrockOptions, getMaxTokensLimitBedrock } from './bedrock.js';
import { getBedrockMantleProtocol } from './bedrock_mantle.js';
import { getContextWindowSize } from './context-windows.js';
import { getClaudeMaxTokensLimit } from './shared-parsing.js';
import { hasSamplingParameterRestriction, parseClaudeVersion, supportsAdaptiveThinking } from './version-parsing.js';

const MANTLE_PROTOCOL_CASES = [
    ['openai.gpt-5.5', 'responses'],
    ['xai.grok-4.3', 'responses'],
    ['openai.gpt-oss-20b', 'chat_completions'],
    ['deepseek.v3.2', 'chat_completions'],
    ['google.gemma-3-4b-it', 'chat_completions'],
    ['google.gemma-4-31b', 'responses'],
    ['minimax.minimax-m2.5', 'chat_completions'],
    ['mistral.mistral-large-3-675b-instruct', 'chat_completions'],
    ['moonshotai.kimi-k2.5', 'chat_completions'],
    ['nvidia.nemotron-super-3-120b', 'chat_completions'],
    ['qwen.qwen3-coder-next', 'chat_completions'],
    ['writer.palmyra-vision-7b', 'chat_completions'],
    ['zai.glm-5', 'chat_completions'],
    ['anthropic.claude-opus-4-8', 'messages'],
] as const;

describe('Bedrock Mantle metadata', () => {
    it.each(MANTLE_PROTOCOL_CASES)('classifies %s as %s', (model, protocol) => {
        expect(getBedrockMantleProtocol(model)).toBe(protocol);
    });

    it('assumes future models follow the latest protocol for their publisher family', () => {
        expect(getBedrockMantleProtocol('openai.gpt-6.1')).toBe('responses');
        expect(getBedrockMantleProtocol('openai.gpt-oss-200b')).toBe('chat_completions');
        expect(getBedrockMantleProtocol('anthropic.claude-opus-6')).toBe('messages');
        expect(getBedrockMantleProtocol('qwen.qwen4-coder')).toBe('chat_completions');
        expect(getBedrockMantleProtocol('mistral.mistral-large-4')).toBe('chat_completions');
        expect(getBedrockMantleProtocol('google.gemma-5-70b')).toBe('responses');
        expect(getBedrockMantleProtocol('unverified.model-1')).toBeUndefined();
    });

    it('uses Responses options and capabilities for listed OpenAI models', () => {
        const options = getOptions('openai.gpt-5.5', Providers.bedrock_mantle);
        const capabilities = getModelCapabilities('openai.gpt-5.5', Providers.bedrock_mantle);

        expect(options._option_id).toBe('bedrock-mantle-responses');
        expect(options.options.map((option) => option.name)).toContain('verbosity');
        expect(capabilities.input).toMatchObject({ text: true, image: true });
        expect(capabilities.output.text).toBe(true);
        expect(capabilities.tool_support).toBe(true);
        expect(capabilities.tool_support_streaming).toBe(true);
    });

    it('uses Chat Completions for GPT-OSS on Bedrock Mantle', () => {
        const options = getOptions('openai.gpt-oss-120b', Providers.bedrock_mantle);
        const capabilities = getModelCapabilities('openai.gpt-oss-120b', Providers.bedrock_mantle);

        expect(options._option_id).toBe('bedrock-mantle-chat-completions');
        expect(options.options.map((option) => option.name)).not.toContain('verbosity');
        expect(capabilities.input).toMatchObject({ text: true, image: false });
        expect(capabilities.output.text).toBe(true);
    });

    it('uses Chat Completions options and model-card modalities', () => {
        const options = getOptions('google.gemma-3-4b-it', Providers.bedrock_mantle);
        const capabilities = getModelCapabilities('google.gemma-3-4b-it', Providers.bedrock_mantle);

        expect(options._option_id).toBe('bedrock-mantle-chat-completions');
        expect(options.options.map((option) => option.name)).toEqual([
            'max_tokens',
            'temperature',
            'top_p',
            'stop_sequence',
            'include_thoughts',
        ]);
        expect(capabilities.input).toMatchObject({ text: true, image: true });
        expect(capabilities.output.text).toBe(true);
    });

    it('uses Responses options for Gemma 4 and later generations', () => {
        for (const model of ['google.gemma-4-31b', 'google.gemma-5-70b']) {
            const options = getOptions(model, Providers.bedrock_mantle);
            const capabilities = getModelCapabilities(model, Providers.bedrock_mantle);

            expect(options._option_id).toBe('bedrock-mantle-responses');
            expect(capabilities.input).toMatchObject({ text: true, image: true });
            expect(capabilities.output.text).toBe(true);
        }
    });

    it('uses Claude options and 1M context metadata for Mantle Messages models', () => {
        const options = getOptions('anthropic.claude-fable-5', Providers.bedrock_mantle);
        const capabilities = getModelCapabilities('anthropic.claude-fable-5', Providers.bedrock_mantle);

        expect(options._option_id).toBe('bedrock-mantle-claude');
        expect(options.options.map((option) => option.name)).toEqual(
            expect.arrayContaining(['max_tokens', 'effort', 'include_thoughts', 'cache_enabled']),
        );
        expect(capabilities.input).toMatchObject({ text: true, image: true });
        expect(getContextWindowSize('anthropic.claude-fable-5')).toBe(1_000_000);
        expect(getContextWindowSize('anthropic.claude-mythos-preview')).toBe(1_000_000);
        expect(getContextWindowSize('anthropic.claude-opus-4-8')).toBe(1_000_000);
        expect(getClaudeMaxTokensLimit('anthropic.claude-fable-5')).toBe(128_000);
        expect(getClaudeMaxTokensLimit('anthropic.claude-opus-4-8')).toBe(128_000);
        expect(parseClaudeVersion('anthropic.claude-mythos-preview')).toEqual({
            major: 5,
            minor: 0,
            variant: 'mythos',
        });
        expect(parseClaudeVersion('anthropic.claude-3-7-unknown-20250219')).toBeNull();
        expect(supportsAdaptiveThinking('anthropic.claude-fable-5')).toBe(true);
        expect(hasSamplingParameterRestriction('anthropic.claude-mythos-preview')).toBe(true);
    });

    it('applies the Bedrock Runtime-specific 64K cap to Sonnet 4.6', () => {
        expect(getClaudeMaxTokensLimit('claude-sonnet-4-6')).toBe(128_000);
        expect(getMaxTokensLimitBedrock('anthropic.claude-sonnet-4-6')).toBe(64_000);
        expect(
            getOptions('anthropic.claude-sonnet-4-6', Providers.bedrock).options.find(
                (option) => option.name === 'max_tokens',
            ),
        ).toMatchObject({ max: 64_000 });
    });

    it('uses the full 64K output limit for Claude 4.5 models on Bedrock', () => {
        expect(getBedrockModelKnowledge('anthropic.claude-sonnet-4-5')).toMatchObject({
            max_output_tokens: 64_000,
        });
        expect(getMaxTokensLimitBedrock('anthropic.claude-sonnet-4-5-20250929-v1:0')).toBe(64_000);
        expect(getMaxTokensLimitBedrock('anthropic.claude-haiku-4-5-20251001-v1:0')).toBe(64_000);
        expect(
            getOptions('anthropic.claude-sonnet-4-5', Providers.bedrock).options.find(
                (option) => option.name === 'max_tokens',
            ),
        ).toMatchObject({ max: 64_000 });
        expect(
            getOptions('anthropic.claude-haiku-4-5', Providers.bedrock_mantle).options.find(
                (option) => option.name === 'max_tokens',
            ),
        ).toMatchObject({ max: 64_000 });
    });

    it('uses the endpoint-specific Claude Sonnet 5 limit on Bedrock', () => {
        const runtimeMax = getOptions('anthropic.claude-sonnet-5', Providers.bedrock).options.find(
            (option) => option.name === 'max_tokens',
        );
        const mantleMax = getOptions('anthropic.claude-sonnet-5', Providers.bedrock_mantle).options.find(
            (option) => option.name === 'max_tokens',
        );

        expect(runtimeMax).toMatchObject({ max: 127_999 });
        expect(mantleMax).toMatchObject({ max: 128_000 });
    });

    it('uses Responses options for GPT-5.5 under the Bedrock Mantle provider', () => {
        const options = getOptions('openai.gpt-5.5', Providers.bedrock_mantle);
        const optionNames = options.options.map((option) => option.name);

        expect(options._option_id).toBe('bedrock-mantle-responses');
        expect(optionNames).toContain('max_tokens');
        expect(optionNames).toContain('effort');
        expect(optionNames).not.toContain('reasoning_effort');
        expect(optionNames).toContain('verbosity');
        expect(optionNames).toContain('image_detail');
        expect(optionNames).not.toContain('stop_sequence');
        expect(options.options.find((option) => option.name === 'effort')).toMatchObject({
            enum: {
                low: 'low',
                medium: 'medium',
                high: 'high',
                xhigh: 'xhigh',
            },
        });
    });

    it.each(['openai.gpt-5.6-sol', 'openai.gpt-5.6-terra', 'openai.gpt-5.6-luna'])(
        'advertises current GPT-5.6 Bedrock output limits for %s',
        (model) => {
            const maxTokens = getOptions(model, Providers.bedrock_mantle).options.find(
                (option) => option.name === 'max_tokens',
            );
            expect(maxTokens).toMatchObject({ max: 128_000 });
        },
    );

    it('carries GPT-5.6 reasoning options forward to future GPT releases', () => {
        const options = getOptions('openai.gpt-6.1-terra', Providers.bedrock_mantle);
        expect(options.options.find((option) => option.name === 'effort')).toMatchObject({
            enum: { none: 'none', low: 'low', medium: 'medium', high: 'high', xhigh: 'xhigh', max: 'max' },
        });
        expect(options.options.find((option) => option.name === 'max_tokens')).toMatchObject({ max: 128_000 });
        const sol = getOptions('openai.gpt-6.1-sol', Providers.bedrock_mantle);
        expect(sol.options.find((option) => option.name === 'max_tokens')).toMatchObject({ max: 131_072 });
    });

    it('carries modern Claude limits forward to newer Claude families', () => {
        expect(getBedrockModelKnowledge('anthropic.claude-opus-5')).toMatchObject({
            context_window: 1_000_000,
            max_output_tokens: 127_999,
        });
    });

    it('sets GPT-5.5 Bedrock Mantle capabilities and context window', () => {
        const capabilities = getModelCapabilities('openai.gpt-5.5', Providers.bedrock_mantle);

        expect(capabilities.input.text).toBe(true);
        expect(capabilities.input.image).toBe(true);
        expect(capabilities.output.text).toBe(true);
        expect(capabilities.tool_support).toBe(true);
        expect(capabilities.tool_support_streaming).toBe(true);
        expect(resolveModelProfile('openai.gpt-5.5', Providers.bedrock_mantle).context_window).toBe(1_050_000);
        expect(resolveModelProfile('openai.gpt-6.1-sol', Providers.bedrock_mantle).context_window).toBe(1_000_000);
        expect(resolveModelProfile('openai.gpt-6.1-terra', Providers.bedrock_mantle).context_window).toBe(1_050_000);
        expect(getContextWindowSize('openai.gpt-5.5')).toBe(1_050_000);
    });

    it('uses Responses options for Grok 4.3 under the Bedrock Mantle provider', () => {
        const options = getOptions('xai.grok-4.3', Providers.bedrock_mantle);
        const optionNames = options.options.map((option) => option.name);
        const effort = options.options.find((option) => option.name === 'effort');

        expect(options._option_id).toBe('bedrock-mantle-responses');
        expect(optionNames).toContain('max_tokens');
        expect(optionNames).toContain('temperature');
        expect(optionNames).toContain('top_p');
        expect(optionNames).toContain('effort');
        expect(optionNames).not.toContain('reasoning_effort');
        expect(optionNames).toContain('image_detail');
        expect(optionNames).not.toContain('verbosity');
        expect(optionNames).not.toContain('stop_sequence');
        expect(effort).toMatchObject({
            enum: { none: 'none', low: 'low', medium: 'medium', high: 'high' },
            default: 'low',
        });
    });

    it('sets Grok 4.3 Bedrock Mantle capabilities and context window', () => {
        const capabilities = getModelCapabilities('xai.grok-4.3', Providers.bedrock_mantle);

        expect(capabilities.input.text).toBe(true);
        expect(capabilities.input.image).toBe(true);
        expect(capabilities.output.text).toBe(true);
        expect(capabilities.tool_support).toBe(true);
        expect(capabilities.tool_support_streaming).toBe(true);
        expect(getContextWindowSize('xai.grok-4.3')).toBe(1_000_000);
        // Later generations inherit the newest single-digit release's 500K window (Grok 4.5 to 4.7).
        expect(getContextWindowSize('xai.grok-5.0')).toBe(500_000);
    });

    it('inherits the latest DeepSeek limits for later versions and publisher-style IDs', () => {
        expect(getBedrockModelKnowledge('deepseek.v3.2')).toMatchObject({
            context_window: 163_840,
            max_output_tokens: 8_192,
        });
        expect(getBedrockModelKnowledge('deepseek.v3.3')).toMatchObject({
            context_window: 163_840,
            max_output_tokens: 8_192,
        });
    });

    it('keeps Bedrock Runtime capabilities separate from Mantle options', () => {
        const options = getBedrockOptions('openai.gpt-5.5');
        const capabilities = getModelCapabilities('openai.gpt-5.5', Providers.bedrock);

        expect(options._option_id).toBe('bedrock-converse');
        expect(capabilities.input.image).toBe(true);
        expect(capabilities.tool_support).toBe(true);
    });

    it('inherits Bedrock Runtime capabilities across newly discovered model families', () => {
        expect(getModelCapabilities('google.gemma-3-30b-it', Providers.bedrock).input.image).toBe(true);
        expect(getModelCapabilities('minimax.minimax-m3', Providers.bedrock).input.text).toBe(true);
        expect(getModelCapabilities('moonshotai.kimi-k3', Providers.bedrock).input.image).toBe(true);
        expect(getModelCapabilities('nvidia.nemotron-nano-12b-v3', Providers.bedrock).input.image).toBe(true);
        expect(getModelCapabilities('nvidia.nemotron-super-4-180b', Providers.bedrock).input.image).toBe(false);
        expect(getModelCapabilities('nvidia.nemotron-nano-9b-v2', Providers.bedrock_mantle)).toMatchObject({
            tool_support: true,
            tool_support_streaming: true,
        });
        expect(getModelCapabilities('zai.glm-6', Providers.bedrock).output.text).toBe(true);
    });

    it('normalizes Runtime profile modalities through the shared family knowledge', () => {
        const nova = getModelCapabilities(
            'arn:aws:bedrock:us-east-1:123:inference-profile/us.amazon.nova-pro-v1:0',
            Providers.bedrock,
        );
        const pegasus = getModelCapabilities(
            'arn:aws:bedrock:us-east-1:123:inference-profile/us.twelvelabs.pegasus-1-2-v1:0',
            Providers.bedrock,
        );

        expect(nova.input).toMatchObject({ text: true, image: true, video: true });
        expect(pegasus.input).toMatchObject({ text: true, video: true });
    });

    it.each([
        ['ai21.jamba-1-5-large-v1:0', true],
        ['ai21.jamba-1-5-mini-v1:0', true],
        ['amazon.nova-premier-v1:0', true],
        ['amazon.nova-pro-v1:0', true],
        ['deepseek.r1-v1:0', false],
        ['deepseek.v3-v1:0', true],
        ['deepseek.v3.2', true],
        ['meta.llama3-2-90b-instruct-v1:0', true],
        ['meta.llama4-scout-17b-instruct-v1:0', true],
        ['mistral.mistral-large-3-675b-instruct', true],
        ['openai.gpt-oss-120b-1:0', true],
        ['qwen.qwen3-235b-a22b-2507-v1:0', true],
        ['qwen.qwen3-32b-v1:0', true],
        ['writer.palmyra-vision-7b', true],
    ] as const)('uses the Runtime execution tool capability for %s', (model, expected) => {
        expect(getModelCapabilities(model, Providers.bedrock).tool_support).toBe(expected);
    });

    it('distinguishes Runtime streaming tool support from blocking tool support', () => {
        const llama = getModelCapabilities('meta.llama3-1-70b-instruct-v1:0', Providers.bedrock);
        const nova = getModelCapabilities('amazon.nova-pro-v1:0', Providers.bedrock);

        expect(llama).toMatchObject({ tool_support: true, tool_support_streaming: false });
        expect(nova).toMatchObject({ tool_support: true, tool_support_streaming: true });
    });

    it('does not assume tool support for an unknown Bedrock Runtime model', () => {
        const capabilities = getModelCapabilities('future-provider.unknown-chat-v1', Providers.bedrock);
        expect(capabilities.tool_support).toBeUndefined();
        expect(capabilities.tool_support_streaming).toBeUndefined();
    });

    it.each([
        ['amazon.nova-2-lite-v1:0', 1_000_000, 65_535],
        ['anthropic.claude-haiku-4-5-20251001-v1:0', 200_000, 64_000],
        ['google.gemma-3-12b-it', 128_000, 8_192],
        ['meta.llama4-scout-17b-instruct-v1:0', 10_000_000, 8_192],
        ['meta.llama5-scout-17b-instruct-v1:0', 10_000_000, 8_192],
        ['meta.llama5-maverick-17b-instruct-v1:0', 1_000_000, 8_192],
        ['minimax.minimax-m2.5', 196_000, 8_192],
        ['mistral.magistral-small-2509', 128_000, 40_960],
        ['moonshotai.kimi-k2.5', 256_000, 16_384],
        ['nvidia.nemotron-super-3-120b', 256_000, 32_768],
        ['qwen.qwen3-coder-next', 256_000, 16_384],
        ['zai.glm-5', 200_000, 131_072],
    ] as const)('uses model-card limits for %s', (model, contextWindow, maxOutputTokens) => {
        expect(getBedrockModelKnowledge(model)).toMatchObject({
            context_window: contextWindow,
            max_output_tokens: maxOutputTokens,
        });
    });

    it.each([
        ['anthropic.claude-opus-5-v1:0', 1_000_000, 127_999],
        ['anthropic.claude-opus-5-5', 1_000_000, 127_999],
        ['anthropic.claude-fable-5-v1:0', 1_000_000, 127_999],
        ['anthropic.claude-fable-5-1', 1_000_000, 127_999],
        ['anthropic.claude-sonnet-5-20260701-v1:0', 1_000_000, 127_999],
        ['anthropic.claude-sonnet-5', 1_000_000, 127_999],
        ['anthropic.claude-mythos-5-1', 1_000_000, 127_999],
        ['anthropic.claude-mythos-preview-v1:0', 1_000_000, 127_999],
        ['anthropic.claude-opus-4-8-v1:0', 1_000_000, 127_999],
        ['anthropic.claude-haiku-4-7-v1:0', 1_000_000, 127_999],
        ['anthropic.claude-opus-4-6-v1:0', 1_000_000, 127_999],
        ['anthropic.claude-sonnet-4-6-v1:0', 1_000_000, 64_000],
        ['anthropic.claude-haiku-4-5-20251001-v1:0', 200_000, 64_000],
        ['anthropic.claude-sonnet-4-5-20250929-v1:0', 200_000, 64_000],
        ['anthropic.claude-opus-4-5-v1:0', 200_000, 64_000],
        ['anthropic.claude-sonnet-4-20250514-v1:0', 200_000, 64_000],
        ['anthropic.claude-opus-4-1-20250805-v1:0', 200_000, 32_000],
        ['anthropic.claude-sonnet-4-6-v1:0', 1_000_000, 64_000],
    ] as const)('derives Claude limits from the model version for %s', (model, contextWindow, maxOutputTokens) => {
        expect(getBedrockModelKnowledge(model)).toMatchObject({
            context_window: contextWindow,
            max_output_tokens: maxOutputTokens,
        });
    });

    it('keeps Bedrock max_tokens below the exclusive 128K bound for the current Claude generation', () => {
        expect(getMaxTokensLimitBedrock('anthropic.claude-opus-5-v1:0')).toBe(127_999);
        expect(getMaxTokensLimitBedrock('anthropic.claude-fable-5-v1:0')).toBe(127_999);
    });

    it('resolves model knowledge through cross-region inference prefixes', () => {
        expect(getBedrockModelKnowledge('us.anthropic.claude-opus-5-v1:0')).toMatchObject({
            context_window: 1_000_000,
            max_output_tokens: 127_999,
        });
        expect(getBedrockModelKnowledge('eu.openai.gpt-5.6-sol-v1:0')).toMatchObject({
            context_window: 1_000_000,
            input: { image: true },
        });
        expect(getBedrockModelKnowledge('apac.amazon.nova-pro-v1:0').context_window).toBe(300_000);
        expect(getModelCapabilities('us.openai.gpt-5.6-sol-v1:0', Providers.bedrock_mantle).input.image).toBe(true);
    });

    it('inherits Mantle GPT context limits for later majors', () => {
        expect(getBedrockModelKnowledge('openai.gpt-6-v1:0').context_window).toBe(1_050_000);
        expect(getBedrockModelKnowledge('openai.gpt-oss-120b')).toMatchObject({
            context_window: 128_000,
            max_output_tokens: 16_384,
        });
    });

    it('applies model-card limits to Runtime and Mantle option metadata', () => {
        const runtimeMaxTokens = getBedrockOptions('mistral.magistral-small-2509').options.find(
            (option) => option.name === 'max_tokens',
        );
        const mantleMaxTokens = getOptions('minimax.minimax-m2.5', Providers.bedrock_mantle).options.find(
            (option) => option.name === 'max_tokens',
        );

        expect(runtimeMaxTokens).toMatchObject({ type: OptionType.numeric, max: 40_960 });
        expect(mantleMaxTokens).toMatchObject({ type: OptionType.numeric, max: 8_192 });
    });
});

describe('current Bedrock GPT families', () => {
    it.each([
        ['openai.gpt-5.5', 1_050_000, 128_000, true],
        ['openai.gpt-5.6-sol', 1_000_000, 128_000, true],
        ['openai.gpt-5.6-terra', 1_050_000, 128_000, true],
        ['openai.gpt-5.6-luna', 1_050_000, 128_000, true],
        ['openai.gpt-6-astra', 1_050_000, 128_000, false],
        ['openai.gpt-6-sol', 1_050_000, 128_000, true],
        ['openai.gpt-6-luna', 1_050_000, 128_000, true],
        ['openai.gpt-6.1-sol', 1_000_000, 131_072, false],
        ['openai.gpt-6.1-terra', 1_050_000, 128_000, true],
        ['openai.gpt-6.1-terra-v1:0', 1_050_000, 128_000, true],
        ['openai.gpt-6.2-terra', 1_050_000, 128_000, true],
        ['openai.gpt-6.1-luna', 1_050_000, 128_000, true],
        // GPT-6.2 Sol's card returns to 1.05M / 128K, so the GPT-6.1 Sol limits do not carry forward.
        ['openai.gpt-6.2-sol', 1_050_000, 128_000, false],
        ['openai.gpt-6.2-astra', 1_050_000, 128_000, false],
        ['openai.gpt-7-sol', 1_050_000, 128_000, false],
        // Daybreak Blue's card gives 1.05M, unlike plain GPT-5.6 Sol.
        ['openai.gpt-daybreak-blue-5.6-sol', 1_050_000, 128_000, true],
        ['openai.gpt-5.6-cyber', 1_050_000, 128_000, true],
    ])('resolves limits and Mantle effort for %s', (model, context_window, max_output_tokens, allowsNone) => {
        for (const id of [model, `us.${model}`, `global.${model}`]) {
            expect(getBedrockModelKnowledge(id)).toMatchObject({ context_window, max_output_tokens });
            const options = getOptions(id, Providers.bedrock_mantle);
            expect(options._option_id).toBe('bedrock-mantle-responses');
            const effort = options.options.find((item) => item.name === 'effort');
            expect(effort).toMatchObject({ default: 'medium' });
            if (effort?.type !== OptionType.enum) throw new Error('Missing effort options');
            expect(Object.values(effort.enum)).toContain('xhigh');
            expect(Object.values(effort.enum).includes('none')).toBe(allowsNone);
            expect(options.options.map((item) => item.name)).not.toContain('reasoning_effort');
        }
    });
});

describe('Bedrock Converse GPT options', () => {
    it.each([
        'openai.gpt-5.5',
        'us.openai.gpt-5.6-sol',
        'global.openai.gpt-6-luna',
        'us.openai.gpt-6.1-sol',
        'us.openai.gpt-6.1-terra',
        'global.openai.gpt-6.1-terra',
        'us.openai.gpt-daybreak-blue-5.6-sol',
    ])('exposes model-specific effort and verbosity for %s', (model) => {
        const runtime = getOptions(model, Providers.bedrock);
        const mantle = getOptions(model, Providers.bedrock_mantle);
        expect(runtime._option_id).toBe('bedrock-converse');
        expect(runtime.options).toEqual(mantle.options.filter((item) => item.name !== 'image_detail'));
        expect(runtime.options.map((item) => item.name)).not.toEqual(
            expect.arrayContaining(['temperature', 'top_p', 'stop_sequence']),
        );
        expect(resolveModelProfile(model, Providers.bedrock).reasoning_effort_levels).toEqual(
            resolveModelProfile(model, Providers.bedrock_mantle).reasoning_effort_levels,
        );
    });
});

describe('Bedrock service tier options', () => {
    it.each([
        ['anthropic.claude-haiku-5-5', ['default']],
        ['global.anthropic.claude-haiku-5-5', ['default']],
        ['arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.anthropic.claude-haiku-5-5', ['default']],
        ['us.anthropic.claude-opus-4-1-20250805-v1:0', ['default']],
        ['global.anthropic.claude-sonnet-4-20250514-v1:0', ['default']],
        ['us.anthropic.claude-haiku-4-5-20251001-v1:0', ['default', 'reserved']],
        ['us.anthropic.claude-opus-4-5-20251101-v1:0', ['default', 'reserved']],
        ['us.anthropic.claude-sonnet-4-5-20250929-v1:0', ['default', 'reserved']],
        ['global.anthropic.claude-opus-4-6-v1', ['default', 'reserved']],
        ['global.anthropic.claude-sonnet-4-6', ['default', 'reserved']],
        ['global.anthropic.claude-opus-4-7', ['default']],
        ['us.amazon.nova-lite-v1:0', ['default']],
        ['us.amazon.nova-pro-v1:0', ['default', 'flex', 'priority']],
        ['us.amazon.nova-premier-v1:0', ['default', 'flex', 'priority']],
        ['global.amazon.nova-2-lite-v1:0', ['default', 'flex', 'priority']],
        ['deepseek.v3-v1:0', ['default']],
        ['deepseek.v3.2', ['default', 'flex', 'priority']],
        ['global.amazon.ergo-1.0', ['default', 'flex']],
        ['arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0', ['default', 'flex']],
        ['us.amazon.ergo-2.0', ['default', 'flex']],
        ['google.gemma-2-9b-it', ['default']],
        ['google.gemma-3-4b-it', ['default', 'flex', 'priority']],
        ['minimax.minimax-m1', ['default']],
        ['minimax.minimax-m2', ['default', 'flex', 'priority']],
        ['mistral.mistral-7b-instruct-v0:2', ['default', 'flex', 'priority']],
        ['moonshotai.kimi-k1.5', ['default']],
        ['moonshot.kimi-k2-thinking', ['default', 'flex', 'priority']],
        ['moonshotai.kimi-k3', ['default', 'flex', 'priority']],
        ['nvidia.nemotron-nano-9b-v1', ['default']],
        ['nvidia.nemotron-nano-9b-v2', ['default', 'flex', 'priority']],
        ['nvidia.nemotron-nano-3-30b', ['default', 'flex', 'priority']],
        ['nvidia.nemotron-super-3-120b', ['default', 'flex', 'priority']],
        ['openai.gpt-oss-120b-1:0', ['default', 'flex', 'priority']],
        ['qwen.qwen3-coder-next', ['default']],
        ['qwen.qwen3-coder-480b-a35b-v1:0', ['default', 'flex', 'priority']],
        ['writer.palmyra-x5-v1:0', ['default']],
        ['writer.palmyra-vision-7b', ['default', 'flex', 'priority']],
        ['xai.grok-4.2', ['default']],
        ['xai.grok-4.3', ['default', 'flex', 'priority']],
        ['zai.glm-4.6', ['default']],
        ['zai.glm-4.7', ['default', 'flex', 'priority']],
        ['zai.glm-6', ['default', 'flex', 'priority']],
        ['unverified.model-1', ['default']],
    ])('lists the supported tiers for %s', (model, expected) => {
        const tier = getOptions(model, Providers.bedrock).options.find((option) => option.name === 'service_tier');

        expect(tier?.type === OptionType.enum && Object.values(tier.enum)).toEqual(expected);
    });

    it('preserves tier selection for an application profile with an unknown backing model', () => {
        const model = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123xyz';
        const tier = getOptions(model, Providers.bedrock).options.find((option) => option.name === 'service_tier');

        expect(tier?.type === OptionType.enum && Object.values(tier.enum)).toEqual([
            'default',
            'flex',
            'priority',
            'reserved',
        ]);
        expect(tier?.description).toContain('Bedrock validates');
    });

    it.each(['custom-model', 'custom-model-deployment', 'provisioned-model'])(
        'does not inherit foundation model tiers for a %s ARN',
        (resource) => {
            const model = {
                id: `arn:aws:bedrock:us-east-1:123456789012:${resource}/abc123xyz`,
                base_model_id: 'arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-pro-v1:0',
            };
            const tier = getOptions(model, Providers.bedrock).options.find((option) => option.name === 'service_tier');

            expect(tier?.type === OptionType.enum && Object.values(tier.enum)).toEqual(['default']);
        },
    );
});

describe('Bedrock open-weight model cards', () => {
    it.each([
        ['zai.glm-4.7', 203_000, 131_072],
        ['zai.glm-4.7-flash', 203_000, 131_072],
        ['zai.glm-5', 200_000, 131_072],
        ['global.zai.glm-5.3', 1_000_000, 131_072],
        ['moonshotai.kimi-k2.5', 256_000, 16_384],
        ['global.moonshotai.kimi-k3', 1_000_000, undefined],
        ['global.xai.grok-4.7', 500_000, undefined],
        ['xai.grok-4.3', 1_000_000, undefined],
        ['mistral.mistral-large-4-0', 1_000_000, undefined],
        ['mistral.mistral-5-flash', 1_048_576, 262_144],
        ['global.amazon.ergo-1.0', 1_000_000, 131_072],
        ['us.amazon.ergo-1.0', 1_000_000, 131_072],
        ['arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0', 1_000_000, 131_072],
        ['amazon.ergo-1.5', 1_000_000, 131_072],
    ])('resolves documented limits for %s', (model, context_window, max_output_tokens) => {
        const knowledge = getBedrockModelKnowledge(model);
        expect(knowledge.context_window).toBe(context_window);
        expect(knowledge.max_output_tokens).toBe(max_output_tokens);
        expect(getMaxTokensLimitBedrock(model)).toBe(max_output_tokens);
    });

    it.each(['moonshot.kimi-k2-thinking', 'global.moonshotai.kimi-k3', 'zai.glm-5', 'global.zai.glm-5.3'])(
        'reports client-side tool support for %s',
        (model) => {
            expect(resolveModelProfile(model, Providers.bedrock).capabilities.tool_support).toBe(true);
            expect(resolveModelProfile(model, Providers.bedrock_mantle).capabilities).toMatchObject({
                tool_support: true,
                tool_support_streaming: true,
            });
        },
    );

    it.each([
        ['twelvelabs.pegasus-1-2-v1:0', 1, 4_096],
        ['us.twelvelabs.pegasus-1-2-v1:0', 1, 4_096],
        ['global.twelvelabs.pegasus-1-5-v1:0', 512, 98_304],
    ])('describes Pegasus as a tool-less video model for %s', (model, min, max) => {
        expect(resolveModelProfile(model, Providers.bedrock).capabilities).toMatchObject({
            input: { text: true, video: true },
            output: { text: true },
            tool_support: false,
        });
        const options = getOptions(model, Providers.bedrock);
        expect(options._option_id).toBe('bedrock-twelvelabs-pegasus');
        expect(options.options.map((item) => item.name)).not.toContain('service_tier');
        expect(options.options.find((item) => item.name === 'max_tokens')).toMatchObject({ min, max });
    });

    it('describes Voxtral on Bedrock as text-only, unlike the native Mistral API', () => {
        for (const provider of [Providers.bedrock, Providers.bedrock_mantle]) {
            expect(resolveModelProfile('mistral.voxtral-small-24b-2507', provider).capabilities.input).toMatchObject({
                text: true,
                audio: false,
            });
        }
        expect(resolveModelProfile('voxtral-small-latest', Providers.mistralai).capabilities.input.audio).toBe(true);
    });

    it('keeps the dated Mistral Large 2402 release on its legacy limits', () => {
        expect(getBedrockModelKnowledge('mistral.mistral-large-2402-v1:0')).toMatchObject({
            context_window: 32_000,
            max_output_tokens: 4_096,
            input: { image: false },
        });
    });

    it.each([
        'global.amazon.ergo-1.0',
        'us.amazon.ergo-1.0',
        'arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0',
        'amazon.ergo-2.0',
    ])('describes Ergo as a text-only tool-calling model for %s', (model) => {
        expect(resolveModelProfile(model, Providers.bedrock).capabilities).toMatchObject({
            input: { text: true, image: false, video: false, audio: false },
            output: { text: true, image: false },
            tool_support: true,
            tool_support_streaming: true,
        });
        expect(resolveModelProfile(model, Providers.bedrock).reasoning_effort_levels).toEqual([
            'low',
            'medium',
            'high',
            'xhigh',
            'max',
        ]);
    });

    it.each([
        'global.amazon.ergo-1.0',
        'arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0',
    ])('exposes Ergo effort without none, a default or the sampling controls it rejects for %s', (model) => {
        const options = getOptions(model, Providers.bedrock);
        const names = options.options.map((item) => item.name);
        expect(options._option_id).toBe('bedrock-converse');
        expect(names).toEqual(['max_tokens', 'service_tier', 'effort']);
        expect(options.options.find((item) => item.name === 'max_tokens')).toMatchObject({ max: 131_072 });
        const effort = options.options.find((item) => item.name === 'effort');
        if (effort?.type !== OptionType.enum) throw new Error('Missing effort option');
        expect(Object.values(effort.enum)).toEqual(['low', 'medium', 'high', 'xhigh', 'max']);
        expect(effort).not.toHaveProperty('default');
    });

    it('exposes Grok effort without stop sequences on Bedrock Runtime', () => {
        const options = getOptions('global.xai.grok-4.7', Providers.bedrock);
        const names = options.options.map((item) => item.name);
        expect(options._option_id).toBe('bedrock-converse');
        expect(names).not.toContain('stop_sequence');
        const effort = options.options.find((item) => item.name === 'effort');
        if (effort?.type !== OptionType.enum) throw new Error('Missing effort option');
        expect(Object.values(effort.enum)).toEqual(['low', 'medium', 'high', 'xhigh']);
        expect(effort).not.toHaveProperty('default');
    });
});

describe('Bedrock Nova reasoning metadata', () => {
    it.each(['amazon.nova-lite-1-5-v1:0', 'us.amazon.nova-2-lite-v1:0', 'global.amazon.nova-3-lite-v1:0'])(
        'exposes extended thinking for %s',
        (model) => {
            expect(getOptions(model, Providers.bedrock).options.find((item) => item.name === 'effort')).toMatchObject({
                enum: { None: 'none', Low: 'low', Medium: 'medium', High: 'high' },
            });
        },
    );
    it.each(['amazon.nova-lite-v1:0', 'amazon.nova-pro-v1:0', 'amazon.nova-micro-v1:0'])(
        'keeps older models without reasoning controls for %s',
        (model) => {
            expect(getOptions(model, Providers.bedrock).options.find((item) => item.name === 'effort')).toBeUndefined();
        },
    );
});

describe('Bedrock Z.AI GLM reasoning effort', () => {
    const effortValues = (model: string) => {
        const effort = getOptions(model, Providers.bedrock).options.find((item) => item.name === 'effort');
        if (effort === undefined) return undefined;
        if (effort.type !== OptionType.enum) throw new Error('Effort is not an enum');
        expect(effort).not.toHaveProperty('default');
        return Object.values(effort.enum);
    };

    it.each(['zai.glm-4.7', 'zai.glm-4.7-flash', 'zai.glm-5', 'zai.glm-5.2'])(
        'offers no effort on %s, whose model card documents none',
        (model) => {
            expect(effortValues(model)).toBeUndefined();
        },
    );

    it.each(['us.zai.glm-5.3', 'global.zai.glm-5.3', 'zai.glm-5.3'])('offers the GLM 5.3 levels on %s', (model) => {
        expect(effortValues(model)).toEqual(['low', 'medium', 'high', 'xhigh', 'max']);
    });

    it.each(['us.zai.glm-5.4', 'global.zai.glm-5.4', 'zai.glm-5.5', 'global.zai.glm-6'])(
        'offers the GLM 5.4 levels on %s and later versions',
        (model) => {
            expect(effortValues(model)).toEqual(['low', 'high', 'max']);
        },
    );

    it('reads the GLM levels from the backing model of an application inference profile', () => {
        const id = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/team-coder';
        const base_model_id = 'arn:aws:bedrock:us-east-1::foundation-model/zai.glm-5.4';
        const effort = getOptions({ id, base_model_id }, Providers.bedrock).options.find(
            (item) => item.name === 'effort',
        );
        if (effort?.type !== OptionType.enum) throw new Error('Missing effort option');
        expect(Object.values(effort.enum)).toEqual(['low', 'high', 'max']);
        expect(effortValues(id)).toBeUndefined();
    });

    it.each([
        ['us.zai.glm-5.3', ['low', 'medium', 'high', 'xhigh', 'max']],
        ['global.zai.glm-5.4', ['low', 'high', 'max']],
        ['global.zai.glm-5.5', ['low', 'high', 'max']],
        ['zai.glm-5', undefined],
        ['zai.glm-4.7', undefined],
    ] as const)('reports the same levels in the model profile for %s', (model, levels) => {
        expect(resolveModelProfile(model, Providers.bedrock).reasoning_effort_levels).toEqual(levels);
        expect(effortValues(model)).toEqual(levels);
    });

    it('keeps the base Converse options alongside effort', () => {
        const options = getOptions('global.zai.glm-5.4', Providers.bedrock);
        expect(options._option_id).toBe('bedrock-converse');
        expect(options.options.map((item) => item.name)).toEqual([
            'max_tokens',
            'service_tier',
            'temperature',
            'top_p',
            'stop_sequence',
            'effort',
        ]);
    });
});
