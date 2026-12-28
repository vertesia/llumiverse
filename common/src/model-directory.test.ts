import { describe, expect, it } from 'vitest';
import { normalizeBedrockModelId } from './capability/bedrock-models.js';
import { isMistralAdjustableReasoningModel } from './capability/mistral.js';
import { getModelCapabilities } from './capability.js';
import { resolveModelProfile } from './model-directory.js';
import { getOptions } from './options.js';
import { Providers } from './types.js';

describe('central model directory', () => {
    it('preserves source-model semantics through the native OpenRouter transport', () => {
        const profile = resolveModelProfile('google/gemini-3.5-flash', Providers.openrouter);
        const options = getOptions(profile.model_id, Providers.openrouter);

        expect(profile).toMatchObject({
            family: 'gemini',
            source_provider: 'google',
            reasoning_effort_levels: ['minimal', 'low', 'medium', 'high'],
        });
        expect(options._option_id).toBe('openrouter-text');
        expect(options.options.map((option) => option.name)).toEqual(
            expect.arrayContaining(['provider_sort', 'provider_order', 'provider_allow_fallbacks']),
        );
        expect(options.options.map((option) => option.name)).not.toContain('extra_body');
    });

    it.each([
        'grok-4.3',
        'grok-4.6',
        'grok-4.7',
        'grok-4.20-reasoning',
        'grok-4.20-non-reasoning',
        'grok-4.1-fast-reasoning',
        'grok-4.1-fast-non-reasoning',
        'grok-4.8',
        'grok-5',
    ])('preserves unknown Vertex output limits for %s in profiles and option metadata', (model) => {
        const id = `locations/global/publishers/xai/models/${model}`;
        expect(resolveModelProfile(id, Providers.vertexai).max_output_tokens).toBeUndefined();
        const maxTokens = getOptions(id, Providers.vertexai).options.find((item) => item.name === 'max_tokens');
        expect(maxTokens).toBeDefined();
        expect(maxTokens).not.toHaveProperty('max');
    });

    it('keeps documented Vertex MaaS limits distinct from direct provider limits', () => {
        const model = 'locations/global/publishers/zai-org/models/glm-5.2-maas';
        expect(resolveModelProfile(model, Providers.vertexai)).toMatchObject({
            context_window: 1_000_000,
            max_output_tokens: 64_000,
        });
        expect(
            getOptions(model, Providers.vertexai).options.find((option) => option.name === 'max_tokens'),
        ).toMatchObject({
            max: 64_000,
        });
        expect(resolveModelProfile('grok-4.7', Providers.vertexai).context_window).toBe(524_288);
        expect(resolveModelProfile('grok-4.7', Providers.xai).context_window).toBe(500_000);
    });

    it('resolves provider-qualified Gemini models through OpenAI-compatible transport', () => {
        const profile = resolveModelProfile('google/gemini-3.5-flash', Providers.openai_compatible);
        const capabilities = getModelCapabilities('google/gemini-3.5-flash', Providers.openai_compatible);
        const options = getOptions('google/gemini-3.5-flash', Providers.openai_compatible);

        expect(profile.family).toBe('gemini');
        expect(profile.source_provider).toBe('google');
        expect(capabilities.input.image).toBe(true);
        expect(capabilities.tool_support).toBe(true);
        expect(options._option_id).toBe('openai-text');
        expect(options.options.map((option) => option.name)).not.toContain('service_tier');
        expect(options.options.map((option) => option.name)).not.toContain('thinking_level');
        expect(options.options.find((option) => option.name === 'extra_body')).toMatchObject({
            type: 'json_object',
        });
        expect(options.options.find((option) => option.name === 'max_tokens')).toMatchObject({ max: 65_536 });
        expect(options.options.find((option) => option.name === 'effort')).toMatchObject({
            enum: { minimal: 'minimal', low: 'low', medium: 'medium', high: 'high' },
        });
    });

    it('keeps the same canonical Gemini family on Vertex transport', () => {
        const profile = resolveModelProfile('gemini-3.5-flash', Providers.vertexai);
        const options = getOptions('gemini-3.5-flash', Providers.vertexai);

        expect(profile.family).toBe('gemini');
        expect(options._option_id).toBe('vertexai-gemini');
        expect(options.options.find((option) => option.name === 'service_tier')).toMatchObject({
            enum: { Default: 'default', Flex: 'flex' },
        });
    });

    it('applies Bedrock Mantle overrides separately from direct OpenAI', () => {
        const direct = resolveModelProfile('gpt-5.5', Providers.openai);
        const mantle = resolveModelProfile('openai.gpt-5.5', Providers.bedrock_mantle);

        expect(direct.context_window).toBe(1_050_000);
        expect(mantle.context_window).toBe(1_050_000);
        expect(mantle.max_output_tokens).toBe(128_000);
    });

    it.each([
        ['gemma-5-27b-it-maas', 'gemma-4-26b-a4b-it-maas'],
        ['mistral-small-2703', 'mistral-small-2503'],
        ['mistral-medium-4', 'mistral-medium-3'],
        ['codestral-3', 'codestral-2'],
    ])('inherits Vertex capabilities for %s from %s', (model, latestKnown) => {
        expect(resolveModelProfile(model, Providers.vertexai).capabilities).toEqual(
            resolveModelProfile(latestKnown, Providers.vertexai).capabilities,
        );
    });

    it('keeps future hosted Grok limits separate from direct xAI limits', () => {
        expect(resolveModelProfile('grok-4.8', Providers.vertexai).context_window).toBe(524_288);
        expect(resolveModelProfile('grok-4.8', Providers.xai).context_window).toBe(500_000);
    });

    it('carries version rules into future model releases', () => {
        expect(resolveModelProfile('gpt-6.1', Providers.openai).reasoning_effort_levels).toEqual([
            'none',
            'low',
            'medium',
            'high',
            'xhigh',
            'max',
        ]);
        expect(resolveModelProfile('gemini-4.0-flash', Providers.openai_compatible).family).toBe('gemini');
        expect(
            resolveModelProfile('google/gemini-4-argon', Providers.openai_compatible).reasoning_effort_levels,
        ).toEqual(['low', 'medium', 'high']);
        expect(
            resolveModelProfile('google/gemini-4-carbon', Providers.openai_compatible).reasoning_effort_levels,
        ).toEqual(['low', 'medium', 'high']);
        // https://openrouter.ai/google/gemini-4-hydrogen lists xhigh, high, medium and low.
        expect(
            resolveModelProfile('google/gemini-4-hydrogen', Providers.openai_compatible).reasoning_effort_levels,
        ).toEqual(['low', 'medium', 'high', 'xhigh']);
        expect(
            resolveModelProfile('google/gemini-5-hydrogen:batch', Providers.openai_compatible).reasoning_effort_levels,
        ).toEqual(['low', 'medium', 'high', 'xhigh']);
        // https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-neon lists LOW, MEDIUM, HIGH
        // and XHIGH.
        for (const model of ['google/gemini-4-neon', 'google/gemini-4-neon:batch']) {
            expect(resolveModelProfile(model, Providers.openai_compatible).reasoning_effort_levels).toEqual([
                'low',
                'medium',
                'high',
                'xhigh',
            ]);
        }
        // https://openrouter.ai/google/gemini-helium lists xhigh, high, medium, low and minimal.
        for (const model of [
            'google/gemini-helium',
            'google/gemini-helium:batch',
            '~google/gemini-helium-latest',
            'google/gemini-helium-preview',
            'google/gemini-4-helium',
        ]) {
            expect(resolveModelProfile(model, Providers.openai_compatible).reasoning_effort_levels).toEqual([
                'minimal',
                'low',
                'medium',
                'high',
                'xhigh',
            ]);
        }
        expect(resolveModelProfile('anthropic/claude-opus-6', Providers.openai_compatible).family).toBe('claude');
    });

    it('keeps documented OpenAI variant limits instead of applying the base-model limit', () => {
        expect(resolveModelProfile('gpt-5.4-mini', Providers.openai)).toMatchObject({
            context_window: 400_000,
            max_output_tokens: 128_000,
        });
        expect(resolveModelProfile('gpt-5.4-nano', Providers.openai)).toMatchObject({
            context_window: 400_000,
            max_output_tokens: 128_000,
        });
        expect(resolveModelProfile('gpt-5-chat-latest', Providers.openai)).toMatchObject({
            family: 'gpt',
            context_window: 128_000,
            max_output_tokens: 16_384,
        });
        expect(resolveModelProfile('chat-latest', Providers.openai)).toMatchObject({
            family: 'gpt',
            source_provider: 'openai',
            context_window: 400_000,
            max_output_tokens: 128_000,
            capabilities: { input: { text: true, image: true }, output: { text: true }, tool_support: true },
        });
    });

    it('classifies embeddings as non-inference models', () => {
        const profile = resolveModelProfile('google/text-embedding-005', Providers.openai_compatible);
        expect(profile.family).toBe('embedding');
        expect(profile.capabilities.output.embed).toBe(true);
        expect(profile.capabilities.tool_support).toBe(false);
    });

    it('advertises compatible gpt-audio output through the implemented audio path', () => {
        expect(getModelCapabilities('gpt-audio', Providers.openai_compatible).output.audio).toBe(true);
    });

    it('classifies listing aliases and provider-qualified IDs without losing family semantics', () => {
        expect(resolveModelProfile('~openai/gpt-latest', Providers.openai_compatible).capabilities).toMatchObject({
            input: { text: true, image: true },
            output: { text: true },
            tool_support: true,
        });
        expect(resolveModelProfile('~google/gemini-flash-latest', Providers.openai_compatible).family).toBe('gemini');
        expect(resolveModelProfile('google/gemma-4-E4B-it', Providers.openai_compatible).family).toBe('gemma');
        expect(
            resolveModelProfile(
                'arn:aws:bedrock:us-east-1:381492301031:inference-profile/global.anthropic.claude-sonnet-4-6',
                Providers.bedrock,
            ).family,
        ).toBe('claude');
        expect(resolveModelProfile('OPENAI/GPT-5.6-SOL', Providers.openai_compatible).canonical_id).toBe('gpt-5.6-sol');
        expect(resolveModelProfile('openai/gpt-oss-120b', Providers.openai_compatible).capabilities.input.image).toBe(
            false,
        );
        expect(resolveModelProfile('o5-preview', Providers.openai).family).toBe('gpt');
        expect(resolveModelProfile('openai/gpt-5.6-sol-batch', Providers.openai_compatible).family).toBe('gpt');
    });

    it('uses open-model family semantics for Together and OpenAI-compatible catalogs', () => {
        expect(resolveModelProfile('google/gemma-4-31B-it', Providers.togetherai).capabilities).toMatchObject({
            input: { text: true, image: true },
            output: { text: true },
            tool_support: true,
        });
        expect(resolveModelProfile('google/gemma-3-1B-it', Providers.togetherai).capabilities.input.image).toBe(false);
        expect(resolveModelProfile('llama-4-scout', Providers.openai_compatible).capabilities.input.image).toBe(true);
        expect(resolveModelProfile('qwen3-vl-32b', Providers.openai_compatible).capabilities.input.image).toBe(true);
    });

    it('keeps source identity separate from transport-specific limits', () => {
        expect(resolveModelProfile('openai.gpt-5.6-sol', Providers.openai_compatible).context_window).toBe(1_050_000);
        expect(resolveModelProfile('openai.gpt-5.6-sol', Providers.bedrock_mantle).context_window).toBe(1_000_000);
    });

    it('uses conservative capabilities and options for genuinely unknown models', () => {
        const profile = resolveModelProfile('future-provider/new-capability-v1', Providers.openai_compatible);
        expect(profile.capabilities).toMatchObject({ input: { text: true }, output: { text: true } });
        expect(profile.capabilities.tool_support).toBeUndefined();
        expect(profile.context_window).toBeUndefined();
        expect(profile.max_output_tokens).toBeUndefined();
        expect(
            getOptions(profile.model_id, Providers.openai_compatible).options.map((option) => option.name),
        ).not.toContain('effort');
        expect(
            getOptions(profile.model_id, Providers.openai_compatible).options.find(
                (option) => option.name === 'max_tokens',
            ),
        ).toMatchObject({ max: 4_096 });
        expect(resolveModelProfile('future-provider/new-capability-v1', Providers.vertexai).capabilities).toMatchObject(
            {
                input: { text: true },
                output: { text: true },
            },
        );
        expect(resolveModelProfile('vectorized-chat-v1', Providers.openai_compatible).family).toBe('generic');
    });

    it('inherits the newest known Llama family behavior across transports', () => {
        expect(resolveModelProfile('meta-llama/llama-5-scout', Providers.openai_compatible).capabilities).toMatchObject(
            {
                input: { text: true, image: true },
                output: { text: true },
                tool_support: true,
                tool_support_streaming: true,
            },
        );
        expect(resolveModelProfile('meta.llama5-scout', Providers.bedrock).capabilities).toMatchObject({
            input: { text: true, image: true },
            output: { text: true },
            tool_support: true,
            tool_support_streaming: false,
        });
        expect(resolveModelProfile('meta.llama5-scout', Providers.bedrock).context_window).toBe(10_000_000);
        expect(resolveModelProfile('llama-5-scout-maas', Providers.vertexai).capabilities).toMatchObject({
            input: { text: true, image: true },
            output: { text: true },
            tool_support: true,
        });
        expect(resolveModelProfile('llama-5-scout', Providers.azure_foundry).capabilities.input.image).toBe(true);
        expect(resolveModelProfile('llama-5-scout', Providers.azure_foundry).context_window).toBe(10_000_000);
        const azureOptions = getOptions('deployment::LLAMA-5-SCOUT', Providers.azure_foundry);
        expect(azureOptions.options.find((option) => option.name === 'max_tokens')).toMatchObject({ max: 8_192 });
        expect(azureOptions.options.map((option) => option.name)).toContain('image_detail');
    });

    it('uses current Mistral family rules without claiming an output limit', () => {
        const small = resolveModelProfile('MISTRAL-SMALL-2603', Providers.mistralai);
        expect(small).toMatchObject({
            family: 'mistral',
            source_provider: 'mistralai',
            context_window: 256_000,
            capabilities: { input: { text: true, image: true }, output: { text: true }, tool_support: true },
            reasoning_effort_levels: ['none', 'high'],
        });
        expect(small.max_output_tokens).toBeUndefined();
        expect(resolveModelProfile('mistral-medium-3.6', Providers.mistralai).reasoning_effort_levels).toEqual([
            'none',
            'high',
        ]);
        expect(resolveModelProfile('voxtral-small-latest', Providers.mistralai).capabilities.input.audio).toBe(true);
        expect(resolveModelProfile('voxtral-mini-2507', Providers.mistralai).capabilities).toMatchObject({
            input: { text: true, audio: true },
            output: { text: true },
            tool_support: false,
        });
        expect(resolveModelProfile('voxtral-mini-transcribe-2602', Providers.mistralai).capabilities).toMatchObject({
            input: { audio: true },
            output: { text: true },
            tool_support: false,
        });
        expect(resolveModelProfile('mistral-tts-latest', Providers.mistralai).capabilities).toMatchObject({
            input: { text: true },
            output: { audio: true },
            tool_support: false,
        });
        const maxTokens = getOptions('mistral-small-2603', Providers.mistralai).options.find(
            (option) => option.name === 'max_tokens',
        );
        expect(maxTokens).not.toHaveProperty('max');
        expect(resolveModelProfile('labs-leanstral-1-5', Providers.mistralai)).toMatchObject({
            family: 'mistral',
            context_window: 256_000,
            capabilities: { tool_support: true },
        });
        const compatibleOptions = getOptions('mistralai/mistral-small-2603', Providers.openai_compatible);
        expect(compatibleOptions._option_id).toBe('openai-text');
        expect(compatibleOptions.options.map((option) => option.name)).not.toContain('safe_prompt');
    });

    it.each(['mistral-5-flash', 'mistral-5-nano', 'mistral-5-0-flash', 'mistral-5-0-nano', 'mistral-6-flash'])(
        'describes Mistral 5 limits, vision, and low/high/max effort for %s',
        (model) => {
            expect(isMistralAdjustableReasoningModel(model)).toBe(true);
            const profile = resolveModelProfile(model, Providers.mistralai);
            expect(profile).toMatchObject({
                family: 'mistral',
                source_provider: 'mistralai',
                context_window: 1_048_576,
                max_output_tokens: 262_144,
                capabilities: {
                    input: { text: true, image: true },
                    output: { text: true },
                    tool_support: true,
                    tool_support_streaming: true,
                },
                reasoning_effort_levels: ['low', 'high', 'max'],
            });
            const options = getOptions(model, Providers.mistralai);
            expect(options._option_id).toBe('mistral-text');
            expect(options.options.find((option) => option.name === 'max_tokens')).toMatchObject({ max: 262_144 });
            expect(options.options.find((option) => option.name === 'effort')).toMatchObject({
                enum: { low: 'low', high: 'high', max: 'max' },
            });
            expect(options.options.map((option) => option.name)).toEqual(
                expect.arrayContaining(['include_thoughts', 'prompt_mode', 'parallel_tool_calls', 'tool_choice']),
            );
        },
    );

    it('does not treat mistral-7b parameter-size IDs as Mistral 5+', () => {
        expect(isMistralAdjustableReasoningModel('mistral-7b-instruct-v0:2')).toBe(false);
        expect(
            resolveModelProfile('mistral-7b-instruct-v0:2', Providers.mistralai).reasoning_effort_levels,
        ).toBeUndefined();
    });

    it.each(['mistral-large-4', 'mistral-large-4-0', 'mistral-large-5'])(
        'describes Mistral Large 4+ reasoning and context for %s',
        (model) => {
            const profile = resolveModelProfile(model, Providers.mistralai);
            expect(profile).toMatchObject({
                family: 'mistral',
                context_window: 1_000_000,
                capabilities: { input: { text: true, image: true }, tool_support: true },
                reasoning_effort_levels: ['none', 'high'],
            });
            expect(profile.max_output_tokens).toBeUndefined();
        },
    );

    it('keeps earlier Mistral Large releases on their documented limits', () => {
        expect(resolveModelProfile('mistral-large-2411', Providers.mistralai)).toMatchObject({
            context_window: 256_000,
        });
        expect(resolveModelProfile('mistral-large-2411', Providers.mistralai).reasoning_effort_levels).toBeUndefined();
    });

    it.each([
        ['z-ai/glm-5.3', Providers.openai_compatible],
        ['zai-org/GLM-5.3', Providers.togetherai],
        ['zai-glm-5-3', Providers.mistralai],
    ])('describes GLM 5.3 limits and effort for %s', (model, provider) => {
        expect(resolveModelProfile(model, provider)).toMatchObject({
            family: 'glm',
            context_window: 1_000_000,
            max_output_tokens: 131_072,
            reasoning_effort_levels: ['low', 'high', 'max'],
        });
    });

    it.each([
        // Hybrid generations: thinking can only be switched off.
        ['Qwen/Qwen3.5-9B', ['none']],
        ['Qwen/Qwen3.6-Plus', ['none']],
        ['Qwen/Qwen3.7-Max', ['none']],
        // Effort generations, including a plausible future release.
        ['Qwen/Qwen3.8-Flash', ['low', 'medium', 'xhigh']],
        ['Qwen/Qwen3.8-2.4T-A95B', ['low', 'medium', 'xhigh']],
        ['Qwen/Qwen4-Plus', ['low', 'medium', 'xhigh']],
        // Earlier generations and coder models have no documented Together reasoning control.
        ['Qwen/Qwen3-235B-A22B-Instruct-2507-tput', undefined],
        ['Qwen/Qwen3-Coder-Next', undefined],
    ])('describes Together reasoning control for %s', (model, levels) => {
        expect(resolveModelProfile(model, Providers.togetherai).reasoning_effort_levels).toEqual(levels);
    });

    it('advertises the Together Qwen effort levels as the effort option', () => {
        const effortOf = (model: string) =>
            getOptions(model, Providers.togetherai).options.find((option) => option.name === 'effort');
        expect(effortOf('Qwen/Qwen3.5-9B')).toMatchObject({ enum: { none: 'none' } });
        expect(effortOf('Qwen/Qwen3.8-Flash')).toMatchObject({
            enum: { low: 'low', medium: 'medium', xhigh: 'xhigh' },
        });
        // The rule is Together-specific: other providers keep their own Qwen behaviour.
        expect(
            resolveModelProfile('qwen/qwen3.5-9b', Providers.openai_compatible).reasoning_effort_levels,
        ).toBeUndefined();
    });

    it.each([
        ['qwen/qwen3.8-27b', ['none', 'low', 'medium', 'high']],
        ['qwen/qwen3.6-27b', ['none']],
        // Qwen 3 32B, not 3.32: the dash starts the size, so it keeps the Groq Qwen 3 on/off control.
        ['qwen/qwen3-32b', ['none']],
    ])('describes Groq reasoning control for %s', (model, levels) => {
        expect(resolveModelProfile(model, Providers.groq).reasoning_effort_levels).toEqual(levels);
    });

    it('keeps the Groq Qwen 3.8 27B output limit off Qwen 3 models', () => {
        expect(resolveModelProfile('qwen/qwen3.8-27b', Providers.groq).max_output_tokens).toBe(16_384);
        expect(resolveModelProfile('qwen/qwen3-27b', Providers.groq).max_output_tokens).not.toBe(16_384);
    });

    it('keeps Mistral prompt mode off hosted third-party models', () => {
        const names = getOptions('zai-glm-5-3', Providers.mistralai).options.map((option) => option.name);
        expect(names).toContain('effort');
        expect(names).not.toContain('prompt_mode');
        expect(getOptions('mistral-large-4', Providers.mistralai).options.map((option) => option.name)).toContain(
            'prompt_mode',
        );
    });

    it.each([
        ['meta/muse-spark-1.3', 'muse', 1_048_576, undefined, ['minimal', 'low', 'medium', 'high', 'xhigh', 'max']],
        ['meta/muse-wonder', 'muse', 1_048_576, undefined, ['minimal', 'low', 'medium', 'high', 'xhigh', 'max']],
        ['meta/muse-ember', 'muse', 1_048_576, undefined, ['minimal', 'low', 'medium', 'high', 'xhigh', 'max']],
        ['meta/muse-spark-1.1', 'muse', 1_048_576, undefined, ['minimal', 'low', 'medium', 'high', 'xhigh']],
        ['meta/muse-glimmer-30b', 'muse', 131_072, undefined, ['low', 'medium', 'high', 'xhigh']],
        ['stepfun/step-5-preview', 'step', 1_048_576, 64_000, ['low', 'medium', 'high']],
        ['xiaomi/mimo-v2.6-pro', 'mimo', 1_050_000, 131_072, undefined],
        ['minimax/minimax-m3', 'minimax', 1_048_576, 512_000, undefined],
    ])('describes OpenRouter-hosted %s', (model, family, context_window, max_output_tokens, effort) => {
        const profile = resolveModelProfile(model, Providers.openai_compatible);
        expect(profile).toMatchObject({ family, context_window, capabilities: { tool_support: true } });
        expect(profile.max_output_tokens).toBe(max_output_tokens);
        expect(profile.capabilities.input.image).toBe(true);
        expect(profile.reasoning_effort_levels).toEqual(effort);
        const maxTokens = getOptions(model, Providers.openai_compatible).options.find(
            (option) => option.name === 'max_tokens',
        );
        if (maxTokens?.type !== 'numeric') throw new Error('Missing max_tokens option');
        expect(maxTokens.max).toBe(max_output_tokens);
    });

    // Levels from the `reasoning.supported_efforts` of OpenRouter's model listing; source-model rules keep their
    // native levels, which leave out OpenRouter's extra `none`.
    it.each([
        ['anthropic/claude-opus-5.5', ['low', 'medium', 'high', 'xhigh', 'max']],
        ['anthropic/claude-fable-5.2:batch', ['low', 'medium', 'high', 'xhigh', 'max']],
        ['anthropic/claude-sonnet-4.6', ['low', 'medium', 'high', 'max']],
        ['anthropic/claude-3.7-sonnet', undefined],
        ['anthropic/claude-opus-4.5', undefined],
        ['anthropic/claude-opus-4.5:batch', undefined],
        ['anthropic/claude-sonnet-4.5', undefined],
        ['x-ai/grok-4.7', ['low', 'medium', 'high', 'xhigh']],
        ['x-ai/grok-4.3:batch', ['none', 'low', 'medium', 'high']],
        ['mistralai/mistral-medium-3-5', ['none', 'high']],
        ['mistralai/mistral-5-flash', ['low', 'high', 'max']],
        ['mistralai/mistral-5-nano', ['low', 'high', 'max']],
        ['moonshotai/kimi-k3.1-pro', ['none', 'low', 'high', 'max']],
        ['moonshotai/kimi-k4', ['none', 'low', 'high', 'max']],
        ['moonshotai/kimi-k3.2-flash', ['low', 'medium', 'high', 'xhigh', 'max']],
        ['moonshotai/kimi-k3.2-flash-20261221', ['low', 'medium', 'high', 'xhigh', 'max']],
        ['moonshotai/kimi-k2.6', undefined],
        ['google/gemini-omni-1.2-flash', ['low', 'high']],
        ['qwen/qwen4-max', ['none', 'low', 'high', 'xhigh']],
        ['qwen/qwen4.1-max-preview', ['none', 'low', 'high', 'xhigh']],
        ['qwen/qwen4-35b-a3b', ['none', 'low', 'high', 'xhigh']],
        ['qwen/qwen4-35b-a3b:batch', ['none', 'low', 'high', 'xhigh']],
        ['deepseek/deepseek-v4.1-flash', ['none', 'low', 'high', 'max']],
        ['deepseek/deepseek-v4.1-flash-1214:tee', ['none', 'low', 'high', 'max']],
        ['deepseek/deepseek-v5-pro', ['none', 'low', 'high', 'max']],
        ['deepseek/deepseek-v4-pro', undefined],
        ['deepseek/deepseek-v3.2', undefined],
        ['qwen/qwen3.8-max-0902:batch', ['minimal', 'low', 'medium', 'high', 'xhigh']],
        ['qwen/qwen3.8-27b', ['none', 'low', 'medium', 'xhigh']],
        ['qwen/qwen3.8-27b:batch', ['none', 'low', 'medium', 'xhigh']],
        ['qwen/qwen3.8-2.4t-a95b', ['low', 'medium', 'xhigh']],
        ['qwen/qwen3.8-flash', undefined],
        ['qwen/qwen3.8-omni-flash', undefined],
        ['qwen/qwen3.7-max', undefined],
        ['tencent/hy4', ['none', 'low', 'high']],
        ['tencent/hy3-preview', ['none', 'low', 'high']],
        ['tencent/hy5', ['none', 'low', 'high']],
        ['tencent/hy4-flash', undefined],
        ['tencent/hy4.1-flash', ['none', 'high']],
        ['tencent/hy5-flash', ['none', 'high']],
        ['tencent/hy4.1', ['none', 'low', 'high']],
        ['tencent/hy-mt2-7b', undefined],
    ])('describes OpenRouter effort levels for %s', (model, levels) => {
        expect(resolveModelProfile(model, Providers.openrouter).reasoning_effort_levels).toEqual(levels);
        const effort = getOptions(model, Providers.openrouter).options.find((option) => option.name === 'effort');
        expect(effort?.type === 'enum' ? Object.values(effort.enum) : undefined).toEqual(levels);
    });

    it('keeps OpenRouter effort rules off generic OpenAI-compatible endpoints', () => {
        for (const model of ['anthropic/claude-opus-5.5', 'qwen/qwen4-max', 'tencent/hy4', 'moonshotai/kimi-k3']) {
            expect(resolveModelProfile(model, Providers.openai_compatible).reasoning_effort_levels).toBeUndefined();
        }
    });

    it.each([
        ['anthropic/claude-opus-4.6', 1_000_000, 128_000],
        ['anthropic/claude-opus-4.8:batch', 1_000_000, 128_000],
        ['anthropic/claude-3.7-sonnet', 200_000, 64_000],
        ['moonshotai/kimi-k3', 1_048_576, undefined],
        ['moonshotai/kimi-k2.6', 262_144, undefined],
        ['moonshotai/kimi-k2-0905', 262_144, undefined],
        ['moonshotai/kimi-k2', 131_072, undefined],
        ['qwen/qwen4-35b-a3b', 1_048_576, undefined],
        ['qwen/qwen4-35b-a3b:batch', 1_048_576, undefined],
        ['qwen/qwen4-max', 1_000_000, undefined],
        ['qwen/qwen3.8-27b', 262_144, undefined],
        ['meta/muse-glimmer-1.5', 1_048_576, undefined],
        ['meta-models/Muse-Glimmer-1.5-30B', 1_048_576, undefined],
        ['meta/muse-glimmer-2-30b', 1_048_576, undefined],
        ['meta/muse-glimmer-30b:batch', 131_072, undefined],
        ['nvidia/nemotron-3-super-120b-a12b', 256_000, undefined],
        ['nvidia/nemotron-3.5-lightning', 256_000, undefined],
        ['openai/gpt-5.2-chat', 128_000, 16_384],
        ['google/gemma-3-27b-it', 131_072, undefined],
        ['mistralai/codestral-2508', 256_000, undefined],
        ['mistralai/mistral-small-2603:batch', 256_000, undefined],
    ])('resolves aggregator id %s limits', (model, context_window, max_output_tokens) => {
        const profile = resolveModelProfile(model, Providers.openai_compatible);
        expect(profile.context_window).toBe(context_window);
        if (max_output_tokens !== undefined) expect(profile.max_output_tokens).toBe(max_output_tokens);
    });

    it.each([
        ['moonshotai/kimi-k2.5', true],
        ['moonshotai/kimi-k3', true],
        ['moonshotai/kimi-k2-0905', false],
        ['openai/o3-mini', false],
        ['openai/o4-mini', true],
        ['mistralai/mistral-small-2603:batch', true],
    ])('resolves aggregator id %s image input as %s', (model, image) => {
        expect(!!resolveModelProfile(model, Providers.openai_compatible).capabilities.input.image).toBe(image);
    });

    it('applies Claude 4.6+ reasoning controls to dotted aggregator ids', () => {
        const dotted = getOptions('anthropic/claude-opus-4.8', Providers.openai_compatible).options;
        const dashed = getOptions('anthropic/claude-opus-4-8', Providers.openai_compatible).options;
        expect(dotted.map((option) => option.name)).toEqual(dashed.map((option) => option.name));
    });

    it.each([
        ['meta/muse-wonder', true],
        ['meta/muse-ember', true],
        ['meta/muse-ember-1.1', true],
        ['meta/muse-spark-open', true],
        ['Muse-Spark-Open-816B-A42B', true],
        ['meta/muse-spark-1.2', true],
        ['meta/muse-spark-1.3', true],
        ['meta/muse-spark-2-open', true],
        ['meta/muse-glimmer-1.5', false],
        ['meta/muse-glimmer-30b', false],
        ['meta/muse-image-1.0', false],
        ['meta/muse-image-2.0', false],
        ['xiaomi/mimo-v2.6-pro', true],
        ['stepfun/step-5-preview', false],
    ])('describes %s audio input as %s', (model, audio) => {
        expect(!!resolveModelProfile(model, Providers.openai_compatible).capabilities.input.audio).toBe(audio);
    });

    it('keeps the Vertex Muse table, which serves no audio, ahead of the canonical capabilities', () => {
        const input = resolveModelProfile('meta/muse-ember-1.0', Providers.vertexai).capabilities.input;
        expect(input.audio).toBeFalsy();
        expect(resolveModelProfile('meta/muse-ember-1.0', Providers.openai_compatible).capabilities.input.audio).toBe(
            true,
        );
    });

    // Each row is the input list the model's maker publishes.
    it.each([
        ['qwen/qwen3.5-plus-02-15', 'text,image,video'],
        ['qwen/qwen3.6-27b', 'text,image,video'],
        ['qwen/qwen3.7-plus', 'text,image,video'],
        ['qwen/qwen3.7-max', 'text'],
        ['qwen3.7-max-2026-06-08', 'text,image,video'],
        ['qwen/qwen3.8-flash', 'text,image,video'],
        ['qwen/qwen3.8-omni-flash', 'text,image,video,audio'],
        ['qwen/qwen3.8-2.4t-a95b', 'text'],
        ['qwen/qwen3-coder-next', 'text'],
        ['qwen/qwen3-vl-8b-instruct', 'text,image'],
        ['z-ai/glm-4.6v', 'text,image,video'],
        ['z-ai/glm-5v-turbo', 'text,image,video'],
        ['z-ai/glm-5.3-flashx', 'text,image,video'],
        ['z-ai/glm-5.3', 'text'],
        ['z-ai/glm-4.7-flash', 'text'],
        ['moonshotai/kimi-k3.1-pro', 'text,image,video'],
        ['moonshotai/kimi-k2.6', 'text,image'],
        ['nvidia/nemotron-3.5-super-vl', 'text,image,video'],
        ['nvidia/nemotron-3-nano-omni-30b-a3b-reasoning', 'text,image,video,audio'],
        ['nvidia/nemotron-3.5-content-safety', 'text,image'],
        ['nvidia/nemotron-3.5-lightning', 'text'],
        ['google/gemma-4-31b-it', 'text,image,video'],
        ['google/gemma-4-e4b-it', 'text,image,video,audio'],
        ['x-ai/grok-build-0.1', 'text,image'],
        ['meta-llama/llama-guard-4-12b', 'text,image'],
        ['deepseek/deepseek-v4-flash-vision-exp', 'text,image'],
        ['xiaomi/mimo-v2.5-pro', 'text'],
        ['xiaomi/mimo-v2.5', 'text,image,video,audio'],
        ['google/gemini-omni-1.2-flash', 'text,image,video'],
        ['thinkingmachines/inkling-2-mini', 'text,image'],
        ['thinkingmachines/inkling-2-small', 'text,image'],
        ['thinkingmachines/inkling-2-small:tee', 'text,image'],
        ['unsloth/Inkling-2-Mini-GGUF:Q4_K_M', 'text,image'],
        ['thinkingmachines/inkling', 'text,image,audio'],
        ['thinkingmachines/inkling-small:batch', 'text,image,audio'],
        ['thinkingmachines/inkling-20260715', 'text,image,audio'],
        ['Inkling-Small-GGUF:Q4_K_M', 'text,image,audio'],
        ['thinkingmachines/inkling_2_mini', 'text,image'],
        ['inkling.2.mini', 'text,image'],
        ['thinkingmachines/inkling-v2-small', 'text,image'],
        ['thinkingmachines/inkling-3', 'text,image'],
        ['thinkingmachines/inkling-1', 'text,image,audio'],
        ['thinkingmachines/inkling-v1-small', 'text,image,audio'],
        ['mlx-community/Inkling-8bit', 'text,image,audio'],
        ['inkling-30b', 'text,image,audio'],
        ['meta/muse-glimmer-30b', 'text,image'],
        ['meta/muse-glimmer-30b:batch', 'text,image'],
        ['meta/muse-glimmer-1.5', 'text,image,video'],
        ['meta/muse-image-1.0', 'text,image'],
        ['Muse-Glimmer-1.5-30B', 'text,image,video'],
    ])('describes %s input as %s', (model, expected) => {
        const input = resolveModelProfile(model, Providers.openai_compatible).capabilities.input;
        const modalities = (['text', 'image', 'video', 'audio'] as const).filter((modality) => input[modality]);
        expect(modalities.join(',')).toBe(expected);
    });

    it('describes DeepSeek V4 limits and V4.1 Flash image input', () => {
        expect(resolveModelProfile('deepseek-v4-pro', Providers.openai_compatible)).toMatchObject({
            context_window: 1_048_576,
            max_output_tokens: 393_216,
            capabilities: { input: { image: false } },
        });
        expect(
            resolveModelProfile('deepseek/deepseek-v4.1-flash', Providers.openai_compatible).capabilities.input.image,
        ).toBe(true);
        const vertex = resolveModelProfile(
            'locations/global/publishers/deepseek-ai/models/deepseek-v4.1-flash-maas',
            Providers.vertexai,
        );
        expect(vertex).toMatchObject({
            context_window: 1_048_576,
            max_output_tokens: 393_216,
            capabilities: { input: { text: true, image: true }, tool_support: true },
        });
    });

    it('reapplies exact source semantics after provider overlays', () => {
        for (const provider of [Providers.openai, Providers.azure_foundry, Providers.bedrock]) {
            expect(resolveModelProfile('gpt-image-1', provider).capabilities).toMatchObject({
                input: { text: true, image: true },
                output: { text: false, image: true },
                tool_support: false,
                tool_support_streaming: false,
            });
        }
        expect(resolveModelProfile('image-deployment::gpt-image-1', Providers.azure_foundry).family).toBe('image');
        expect(resolveModelProfile('speech-deployment::gpt-4o-mini-tts', Providers.azure_foundry).family).toBe(
            'speech',
        );
    });

    it('classifies current OpenAI audio models independently from text GPT models', () => {
        expect(resolveModelProfile('gpt-audio-1.5', Providers.openai)).toMatchObject({
            family: 'audio',
            context_window: 128_000,
            max_output_tokens: 16_384,
            capabilities: {
                input: { text: true, audio: true },
                output: { text: true, audio: true },
                tool_support: false,
            },
        });
        expect(resolveModelProfile('gpt-realtime-3', Providers.openai)).toMatchObject({
            family: 'realtime',
            context_window: 128_000,
            max_output_tokens: 32_000,
        });
        expect(resolveModelProfile('gpt-realtime-translate', Providers.openai)).toMatchObject({
            family: 'realtime',
            context_window: 16_000,
            max_output_tokens: 2_000,
            capabilities: {
                input: { text: false, image: false, audio: true },
                output: { text: true, audio: true },
                tool_support: false,
            },
        });
    });

    it('keeps Vertex file transcription and speech modalities distinct from generic Gemini', () => {
        expect(getModelCapabilities('gemini-3.5-transcribe-preview', Providers.vertexai)).toMatchObject({
            input: { audio: true, text: false, image: false, video: false },
            output: { text: true, audio: false },
            tool_support: false,
        });
        expect(getModelCapabilities('gemini-3.1-flash-tts-preview', Providers.vertexai)).toMatchObject({
            input: { text: true, audio: false, image: false, video: false },
            output: { audio: true, text: false },
        });
    });

    it.each([
        ['gemini-3-pro-image', false],
        ['gemini-3-pro-image-preview', false],
        ['gemini-4-pro-image', false],
        ['gemini-3.1-flash-lite-image', true],
        ['gemini-3.1-flash-lite-image-preview', true],
        ['gemini-4-flash-lite-image', true],
    ])('uses image-generation capabilities for Vertex %s', (model, video) => {
        const id = `locations/global/publishers/google/models/${model}`;
        expect(getModelCapabilities(id, Providers.vertexai)).toMatchObject({
            input: { text: true, image: true, video, audio: false },
            output: { text: true, image: true, video: false, audio: false },
            tool_support: false,
        });
    });

    it.each(['gemini-3.5-transcribe', 'gemini-3.5-transcribe-preview', 'gemini-4-transcribe'])(
        'uses audio-only input and no tools for Vertex %s',
        (model) => {
            const id = `locations/global/publishers/google/models/${model}`;
            expect(getModelCapabilities(id, Providers.vertexai)).toMatchObject({
                input: { text: false, image: false, video: false, audio: true },
                output: { text: true, image: false, video: false, audio: false },
                tool_support: false,
            });
        },
    );

    it('uses image-generation metadata for Gemini 3.1 Flash Image', () => {
        expect(resolveModelProfile('gemini-3.1-flash-image-preview', Providers.vertexai)).toMatchObject({
            context_window: 131_072,
            max_output_tokens: 32_768,
            capabilities: {
                input: { text: true, image: true, video: true, audio: false },
                output: { text: true, image: true },
                tool_support: false,
            },
        });
    });

    it.each([
        ['gemini-nano-banana-2.1', 32_768],
        ['locations/global/publishers/google/models/gemini-nano-banana-3', 65_536],
    ])('uses image metadata and options for %s', (model, maxOutputTokens) => {
        expect(resolveModelProfile(model, Providers.vertexai)).toMatchObject({
            context_window: 131_072,
            max_output_tokens: maxOutputTokens,
            capabilities: {
                input: { text: true, image: true, video: true, audio: false },
                output: { text: true, image: true },
                tool_support: false,
            },
        });
        const options = getOptions(model, Providers.vertexai).options;
        const names = options.map((option) => option.name);
        expect(names).toEqual(expect.arrayContaining(['image_size', 'image_aspect_ratio', 'effort']));
        for (const name of ['temperature', 'top_p', 'top_k', 'seed']) expect(names).not.toContain(name);
        expect(options.find((option) => option.name === 'max_tokens')).toMatchObject({ max: maxOutputTokens });
    });

    it('retains Nemotron family identity and newest family limits', () => {
        expect(resolveModelProfile('nvidia.nemotron-nano-12b-v2-vl-bf16', Providers.bedrock)).toMatchObject({
            family: 'nemotron',
            source_provider: 'nvidia',
            context_window: 128_000,
            max_output_tokens: 8_192,
            capabilities: { input: { text: true, image: true }, output: { text: true } },
        });
        expect(resolveModelProfile('nvidia.nemotron-super-4-180b', Providers.bedrock)).toMatchObject({
            family: 'nemotron',
            context_window: 256_000,
            max_output_tokens: 32_768,
        });
    });

    it('keeps moderation models executable without advertising tool use', () => {
        const profile = resolveModelProfile('meta-llama/llama-prompt-guard-2-86m', Providers.groq);
        expect(profile.family).toBe('moderation');
        expect(profile.capabilities).toMatchObject({
            input: { text: true },
            output: { text: true },
            tool_support: false,
            tool_support_streaming: false,
        });
    });

    it('exposes reasoning effort only when it is compatible with the transport', () => {
        expect(resolveModelProfile('openai/gpt-oss-120b', Providers.togetherai).reasoning_effort_levels).toEqual([
            'low',
            'medium',
            'high',
        ]);
        expect(resolveModelProfile('gpt-5.6-sol', Providers.togetherai).reasoning_effort_levels).toBeUndefined();
        expect(resolveModelProfile('mistral-small-latest', Providers.mistralai).reasoning_effort_levels).toEqual([
            'none',
            'high',
        ]);
        expect(resolveModelProfile('grok-4.3', Providers.xai).reasoning_effort_levels).toEqual([
            'none',
            'low',
            'medium',
            'high',
        ]);
        expect(resolveModelProfile('grok-4.5', Providers.xai).reasoning_effort_levels).toEqual([
            'low',
            'medium',
            'high',
        ]);
        expect(resolveModelProfile('grok-4.20-multi-agent', Providers.xai).reasoning_effort_levels).toEqual([
            'low',
            'medium',
            'high',
            'xhigh',
        ]);
    });
});

describe('Foundry Claude source capabilities', () => {
    it.each(['claude-opus-5-5', 'claude-sonnet-5-5-20260901', 'claude-opus-6', 'claude-fable-5-2'])(
        'matches Anthropic controls and capabilities for %s, apart from fast mode',
        (model) => {
            const foundry = resolveModelProfile(`opaque::${model}`, Providers.azure_foundry);
            expect(foundry.capabilities).toEqual(resolveModelProfile(model, Providers.anthropic).capabilities);
            expect(foundry.capabilities.input.image).toBe(true);
            expect(foundry.capabilities.tool_support).toBe(true);
            // Foundry serves fast mode as a separate `-fast` model, not through the `speed` option.
            const anthropic = getOptions(model, Providers.anthropic);
            expect(getOptions(`opaque::${model}`, Providers.azure_foundry)).toEqual({
                ...anthropic,
                options: anthropic.options.filter((option) => option.name !== 'speed'),
            });
        },
    );
});

describe('Thinking Machines Inkling', () => {
    // The ids an aggregator and local servers report for it (local servers use the repository the weights came
    // from, with an optional quantization tag), and a later generation.
    it.each([
        'thinkingmachines/inkling',
        'thinkingmachines/inkling-2-mini',
        'Inkling-2-Mini-GGUF',
        'lmstudio-community/Inkling-2-Mini-GGUF',
        'unsloth/Inkling-2-Mini-GGUF:Q4_K_M',
        'thinkingmachines/inkling-3',
    ])('describes %s as a tool-capable 1M-token model with image input', (model) => {
        const profile = resolveModelProfile(model, Providers.openai_compatible);
        expect(profile).toMatchObject({
            family: 'inkling',
            source_provider: 'thinkingmachines',
            context_window: 1_048_576,
            capabilities: { tool_support: true, tool_support_streaming: true, input: { text: true } },
        });
        expect(profile.capabilities.input.image).toBe(true);
        expect(profile.max_output_tokens).toBeUndefined();
    });

    it.each(['inklingly-7b', 'blinkling-2'])('does not take %s for Inkling', (model) => {
        expect(resolveModelProfile(model, Providers.openai_compatible).family).not.toBe('inkling');
    });
});

describe('Bedrock cross-Region inference profile prefixes', () => {
    // `global.` and every geographic prefix AWS documents for cross-Region inference profiles, for example
    // `jp.anthropic.claude-sonnet-5-5` and `ca.anthropic.claude-sonnet-5-5`.
    // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-5.html
    const prefixes = ['global', 'us', 'us-gov', 'ca', 'eu', 'apac', 'jp', 'au', 'in'];
    const base = 'anthropic.claude-sonnet-5-5';

    it.each(prefixes)('resolves the %s. profile to its foundation model', (prefix) => {
        const id = `${prefix}.${base}`;
        const arn = `arn:aws:bedrock:us-east-1:123456789012:inference-profile/${id}`;
        expect(normalizeBedrockModelId(id)).toBe(base);
        expect(normalizeBedrockModelId(arn)).toBe(base);

        const { model_id: _modelId, ...profile } = resolveModelProfile(id, Providers.bedrock);
        const { model_id: _baseId, ...baseProfile } = resolveModelProfile(base, Providers.bedrock);
        expect(profile.canonical_id).toBe('claude-sonnet-5-5');
        expect(profile).toEqual(baseProfile);
        expect(resolveModelProfile(arn, Providers.bedrock).canonical_id).toBe('claude-sonnet-5-5');
        expect(getOptions(id, Providers.bedrock)).toEqual(getOptions(base, Providers.bedrock));
    });

    it('resolves a geography AWS adds later', () => {
        expect(resolveModelProfile(`zz.${base}`, Providers.bedrock).canonical_id).toBe('claude-sonnet-5-5');
        expect(resolveModelProfile(`jp.${base}`, Providers.bedrock_mantle).canonical_id).toBe('claude-sonnet-5-5');
    });

    it('keeps other two-letter prefixes outside Bedrock', () => {
        // A `qa.` alias must not match the exact entry of `gpt-realtime-translate`, which has no tools.
        for (const provider of [Providers.openai_compatible, Providers.openrouter, Providers.azure_foundry]) {
            const profile = resolveModelProfile('qa.gpt-realtime-translate', provider);
            expect(profile.canonical_id, provider).toBe('qa.gpt-realtime-translate');
            expect(profile.capabilities.tool_support, provider).not.toBe(false);
        }
        expect(resolveModelProfile('jp.gpt-5.5', Providers.openai_compatible).canonical_id).toBe('jp.gpt-5.5');
    });

    it('still strips the prefixes every provider stripped before', () => {
        for (const prefix of ['global', 'us', 'eu', 'apac']) {
            expect(resolveModelProfile(`${prefix}.openai.gpt-5.5`, Providers.openai_compatible).canonical_id).toBe(
                'gpt-5.5',
            );
        }
    });
});

describe('Amazon Ergo', () => {
    it.each([
        'amazon.ergo-1.0',
        'global.amazon.ergo-1.0',
        'us.amazon.ergo-1.0',
        'arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0',
    ])('classifies Bedrock %s with Ergo limits, tools, and effort levels', (model) => {
        const profile = resolveModelProfile(model, Providers.bedrock);
        expect(profile).toMatchObject({
            family: 'ergo',
            source_provider: 'amazon',
            context_window: 1_000_000,
            max_output_tokens: 131_072,
            capabilities: {
                input: { text: true, image: false, video: false, audio: false },
                output: { text: true },
                tool_support: true,
                tool_support_streaming: true,
            },
            reasoning_effort_levels: ['low', 'medium', 'high', 'xhigh', 'max'],
        });
    });

    it.each(['amazon/ergo-1.0', 'amazon/ergo-1.0:tee'])(
        'classifies OpenRouter %s as text-only tool-capable Ergo without Bedrock-only effort levels',
        (model) => {
            const profile = resolveModelProfile(model, Providers.openrouter);
            expect(profile).toMatchObject({
                family: 'ergo',
                source_provider: 'amazon',
                context_window: 1_000_000,
                max_output_tokens: 131_072,
                capabilities: {
                    input: { text: true, image: false, video: false, audio: false },
                    output: { text: true },
                    tool_support: true,
                    tool_support_streaming: true,
                },
            });
            expect(profile.reasoning_effort_levels).toBeUndefined();
        },
    );

    it.each(['ergonomic-7b', 'vergo-1.0'])('does not take %s for Amazon Ergo', (model) => {
        expect(resolveModelProfile(model, Providers.openai_compatible).family).not.toBe('ergo');
    });
});
