import { describe, expect, it } from 'vitest';
import { getModelCapabilities } from '../capability.js';
import { resolveModelProfile } from '../model-directory.js';
import { VertexAIGeminiOptionsSchema } from '../schemas/model-options.js';
import { Providers } from '../types.js';
import { getContextWindowSize, getMaxOutputTokens } from './context-windows.js';
import {
    getMaxTokensLimitVertexAi,
    getVertexAiOptions,
    isFlexSupportedGeminiModel,
    isVertexOpenAIResponsesModel,
} from './vertexai.js';

describe('Vertex AI MaaS metadata', () => {
    it.each([
        'gemini-3.1-flash-lite-image',
        'gemini-3.1-flash-lite-image-preview',
        'locations/global/publishers/google/models/gemini-3.1-flash-lite-image',
        'gemini-4.0-flash-lite-image',
    ])('keeps documented Flash-Lite Image limits consistent for %s', (model) => {
        expect(getContextWindowSize(model)).toBe(65_536);
        expect(getMaxOutputTokens(model)).toBe(4_096);
        expect(resolveModelProfile(model, Providers.vertexai)).toMatchObject({
            context_window: 65_536,
            max_output_tokens: 4_096,
        });
        expect(getMaxTokensLimitVertexAi(model)).toBe(4_096);
        const maxTokens = getVertexAiOptions(model).options.find((item) => item.name === 'max_tokens');
        expect(maxTokens).toMatchObject({ max: 4_096 });
        expect(maxTokens).not.toHaveProperty('default');
    });

    it.each([
        ['gemini-2.0-flash-001', 1_048_576, 8_192],
        ['gemini-2.0-flash-lite-001', 1_048_576, 8_192],
        ['gemini-2.0-flash-thinking-exp-01-21', 1_048_576, 65_535],
        ['gemini-2.5-pro', 1_048_576, 65_536],
        ['gemini-2.5-flash', 1_048_576, 65_536],
        ['gemini-2.5-flash-lite', 1_048_576, 65_536],
        ['gemini-3-pro-preview', 1_048_576, 65_536],
        ['gemini-3-flash-preview', 1_048_576, 65_536],
        ['gemini-3.1-pro-preview', 1_048_576, 65_536],
        ['gemini-3.1-flash-lite', 1_048_576, 65_536],
        ['gemini-3.5-flash', 1_048_576, 65_536],
        ['gemini-3.5-flash-lite', 1_048_576, 65_536],
        ['gemini-3.6-flash', 1_048_576, 65_536],
        ['gemini-3.7-flash', 1_048_576, 65_536],
        ['gemini-3.8-flash', 1_048_576, 65_536],
        ['gemini-3.8-flash-cyber', 1_048_576, 65_536],
        ['gemini-2.5-flash-image', 32_768, 32_768],
        ['gemini-3-pro-image-preview', 65_536, 32_768],
        ['gemini-3.1-flash-image-preview', 131_072, 32_768],
        ['gemini-nano-banana-2.1', 131_072, 32_768],
        ['gemini-nano-banana-3', 131_072, 65_536],
        ['gemini-4-pro-image', 65_536, 32_768],
        ['gemini-4-flash-image', 131_072, 32_768],
        // Gemini 4+ chat models continue output across requests on Vertex (long decode), up to the unified window.
        ['gemini-4-flash', 1_048_576, 65_536, 1_048_576],
        ['gemini-4-argon', 1_048_576, 65_536, 1_048_576],
        ['gemini-4-argon-cyber-permissive', 1_048_576, 65_536, 1_048_576],
        ['gemini-helium', 1_048_576, 65_536, 1_048_576],
        ['gemini-5-pro', 1_048_576, 65_536, 1_048_576],
    ] as const)(
        'aligns Gemini limits across public metadata for %s',
        (model, context, output, vertexOutput: number = output) => {
            const qualified = `locations/global/publishers/google/models/${model}`;
            for (const id of [model, qualified]) {
                expect(getContextWindowSize(id)).toBe(context);
                expect(getMaxOutputTokens(id)).toBe(output);
                expect(getMaxTokensLimitVertexAi(id)).toBe(vertexOutput);
                expect(resolveModelProfile(id, Providers.vertexai)).toMatchObject({
                    context_window: context,
                    max_output_tokens: vertexOutput,
                });
                // Transports without continuation keep the single-request cap.
                expect(resolveModelProfile(id, Providers.openrouter).max_output_tokens).toBe(output);
                expect(getVertexAiOptions(id).options.find((item) => item.name === 'max_tokens')).toMatchObject({
                    max: vertexOutput,
                });
            }
        },
    );

    it.each(['gemini-omni-flash-preview', 'gemini-omni-1.1-flash-preview'])(
        'uses dedicated video limits without adding a chat max_tokens control for %s',
        (model) => {
            expect(getContextWindowSize(model)).toBe(131_072);
            expect(getMaxOutputTokens(model)).toBe(57_920);
            expect(getMaxTokensLimitVertexAi(model)).toBe(57_920);
            expect(resolveModelProfile(model, Providers.vertexai)).toMatchObject({
                context_window: 131_072,
                max_output_tokens: 57_920,
            });
            expect(getVertexAiOptions(model).options.map((item) => item.name)).not.toContain('max_tokens');
        },
    );

    // https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/omni-1-2-flash
    it.each(['gemini-omni-1.2-flash', 'locations/global/publishers/google/models/gemini-omni-1.3-flash'])(
        'uses the Omni 1.2 output limit for %s',
        (model) => {
            expect(getContextWindowSize(model)).toBe(131_072);
            expect(getMaxOutputTokens(model)).toBe(260_640);
            expect(resolveModelProfile(model, Providers.vertexai)).toMatchObject({
                context_window: 131_072,
                max_output_tokens: 260_640,
            });
            expect(getModelCapabilities(model, Providers.vertexai).output.video).toBe(true);
            expect(getVertexAiOptions(model).options.map((item) => item.name)).not.toContain('max_tokens');
        },
    );

    it.each(['gemini-3.5-transcribe', 'gemini-3.5-transcribe-preview', 'gemini-4-transcribe'])(
        'leaves unpublished Transcribe limits unknown for %s',
        (model) => {
            expect(getContextWindowSize(model)).toBeUndefined();
            expect(getMaxOutputTokens(model)).toBeUndefined();
            expect(getMaxTokensLimitVertexAi(model)).toBeUndefined();
            expect(resolveModelProfile(model, Providers.vertexai).context_window).toBeUndefined();
            expect(resolveModelProfile(model, Providers.vertexai).max_output_tokens).toBeUndefined();
            expect(getVertexAiOptions(model).options.map((item) => item.name)).not.toContain('max_tokens');
        },
    );

    it('exposes model-specific Gemini Omni tasks and resolutions', () => {
        const omni10 = getVertexAiOptions('gemini-omni-flash-preview');
        const omni11 = getVertexAiOptions('locations/global/publishers/google/models/gemini-omni-1.1-flash-preview');

        expect(omni10.options.find((option) => option.name === 'task')).toMatchObject({
            enum: {
                'Text to video': 'text_to_video',
                'Image to video': 'image_to_video',
                'References to video': 'reference_to_video',
                'Edit video': 'edit',
            },
        });
        expect(omni10.options.find((option) => option.name === 'resolution')).toMatchObject({
            enum: { '720p': '720p' },
        });
        expect(omni11.options.find((option) => option.name === 'task')).toMatchObject({
            enum: { 'Extend video': 'extend' },
        });
        expect(omni11.options.find((option) => option.name === 'resolution')).toMatchObject({
            enum: {
                '360p': '360p',
                '720p': '720p',
                '1080p': '1080p',
                '4K': '4k',
            },
        });
    });

    it.each(['gemini-omni-1.2-flash', 'gemini-omni-1.3-flash'])(
        'offers upscaling, 15-second generation and a seed on %s',
        (model) => {
            const find = (options: ReturnType<typeof getVertexAiOptions>, name: string) =>
                options.options.find((option) => option.name === name);
            const generation = getVertexAiOptions(model);
            expect(find(generation, 'task')).toMatchObject({
                enum: { 'Extend video': 'extend', 'Upscale video': 'upscale' },
                refresh: true,
            });
            expect(find(generation, 'duration_seconds')).toMatchObject({ min: 3, max: 15 });
            expect(find(generation, 'seed')).toMatchObject({ type: 'numeric', integer: true });
            expect(find(generation, 'seed')).not.toHaveProperty('default');

            const extend = getVertexAiOptions(model, { _option_id: 'vertexai-gemini-omni-video', task: 'extend' });
            expect(find(extend, 'duration_seconds')).toMatchObject({ max: 10 });

            const upscale = getVertexAiOptions(model, { _option_id: 'vertexai-gemini-omni-video', task: 'upscale' });
            expect(upscale.options.map((option) => option.name)).toEqual(['task', 'resolution', 'seed']);
            expect(find(upscale, 'resolution')).toMatchObject({
                enum: { '720p': '720p', '1080p': '1080p', '4K': '4k' },
            });
        },
    );

    it.each(['gemini-omni-flash-preview', 'gemini-omni-1.1-flash-preview'])(
        'keeps the 10-second limit and no upscale or seed on %s',
        (model) => {
            const options = getVertexAiOptions(model);
            expect(options.options.find((option) => option.name === 'duration_seconds')).toMatchObject({ max: 10 });
            expect(options.options.find((option) => option.name === 'task')).not.toMatchObject({
                enum: { 'Upscale video': 'upscale' },
            });
            expect(options.options.map((option) => option.name)).not.toContain('seed');
        },
    );

    it.each(['gemini-3.5-flash', 'gemini-3.5-flash-lite', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-4.0-flash'])(
        'supports current Gemini Flash Flex inference for %s',
        (model) => {
            expect(isFlexSupportedGeminiModel(model)).toBe(true);
            const options = getVertexAiOptions(model).options;
            expect(options.map((option) => option.name)).toEqual(
                expect.arrayContaining(['effort', 'include_thoughts', 'max_tokens', 'service_tier']),
            );
            expect(options.find((option) => option.name === 'service_tier')).toMatchObject({
                default: 'default',
                enum: { Default: 'default', Flex: 'flex' },
            });
        },
    );

    it('uses family capability prefixes for future open MaaS models', () => {
        const capabilities = getModelCapabilities(
            'locations/global/publishers/qwen/models/qwen4-new-instruct-maas',
            Providers.vertexai,
        );

        expect(capabilities.input.text).toBe(true);
        expect(capabilities.input.image).toBe(false);
        expect(capabilities.output.text).toBe(true);
        expect(capabilities.tool_support).toBe(true);
    });

    it('exposes Gemma 4 MaaS tool support', () => {
        const gemma = getModelCapabilities(
            'locations/global/publishers/google/models/gemma-4-26b-a4b-it-maas',
            Providers.vertexai,
        );
        expect(gemma.input.text).toBe(true);
        expect(gemma.input.image).toBe(true);
        expect(gemma.output.text).toBe(true);
        expect(gemma.tool_support).toBe(true);
    });

    it('uses MaaS modality and tool-support metadata for key model families', () => {
        const llama4 = getModelCapabilities(
            'locations/us-east5/publishers/meta/models/llama-4-maverick-17b-128e-instruct-maas',
            Providers.vertexai,
        );
        expect(llama4.input.image).toBe(true);
        expect(llama4.tool_support).toBe(true);

        const llama33 = getModelCapabilities(
            'locations/us-central1/publishers/meta/models/llama-3.3-70b-instruct-maas',
            Providers.vertexai,
        );
        expect(llama33.input.text).toBe(true);
        expect(llama33.input.image).toBe(false);
        expect(llama33.tool_support).toBe(true);

        expect(
            getModelCapabilities('locations/global/publishers/openai/models/gpt-oss-120b-maas', Providers.vertexai)
                .tool_support,
        ).toBe(true);
        expect(
            getModelCapabilities(
                'locations/global/publishers/qwen/models/qwen3-next-80b-a3b-instruct-maas',
                Providers.vertexai,
            ).tool_support,
        ).toBe(true);
    });

    it('uses OpenAI-compatible options for open MaaS chat families', () => {
        const options = getVertexAiOptions('locations/global/publishers/zai-org/models/glm-6-future-maas');
        const optionNames = options.options.map((option) => option.name);

        expect(options._option_id).toBe('openai-text');
        expect(optionNames).toContain('max_tokens');
        expect(optionNames).toContain('temperature');
        expect(optionNames).toContain('top_p');
        expect(optionNames).not.toContain('top_k');
        expect(optionNames).not.toContain('presence_penalty');
        expect(optionNames).not.toContain('frequency_penalty');
    });

    it('inherits verified GPT-OSS reasoning options on future Vertex MaaS versions', () => {
        const options = getVertexAiOptions('locations/global/publishers/openai/models/gpt-oss-200b-maas');

        expect(options._option_id).toBe('openai-text');
        expect(options.options.find((option) => option.name === 'effort')).toMatchObject({
            enum: { low: 'low', medium: 'medium', high: 'high' },
        });
    });

    it('uses model-specific MaaS output token limits where known', () => {
        expect(getMaxTokensLimitVertexAi('qwen3-next-80b-a3b-thinking-maas')).toBe(262144);
        expect(
            getVertexAiOptions('qwen3-next-80b-a3b-thinking-maas').options.find((item) => item.name === 'max_tokens'),
        ).toMatchObject({ max: 262144 });
    });

    it('uses Claude Sonnet 4.6 128K output limit on Vertex AI', () => {
        const options = getVertexAiOptions('claude-sonnet-4-6');

        expect(getMaxTokensLimitVertexAi('claude-sonnet-4-6')).toBe(128_000);
        expect(options.options.find((option) => option.name === 'max_tokens')).toMatchObject({ max: 128_000 });
    });
});

describe('Vertex Gemini reasoning metadata', () => {
    it.each([
        ['gemini-3.6-flash', ['minimal', 'low', 'medium', 'high']],
        ['gemini-3.7-flash', ['low', 'medium', 'high']],
        ['gemini-3.8-flash-cyber', ['low', 'medium', 'high']],
        ['gemini-4.0-flash', ['low', 'medium', 'high']],
        ['gemini-4-argon', ['low', 'medium', 'high']],
        ['gemini-4-argon-cyber-permissive', ['low', 'medium', 'high']],
        ['gemini-4.1-argon', ['low', 'medium', 'high']],
        ['gemini-4-carbon', ['low', 'medium', 'high']],
        ['gemini-4-hydrogen', ['low', 'medium', 'high', 'xhigh']],
        ['gemini-4.5-hydrogen-preview', ['low', 'medium', 'high', 'xhigh']],
        ['gemini-4-neon', ['low', 'medium', 'high', 'xhigh']],
        ['gemini-helium', ['minimal', 'low', 'medium', 'high', 'xhigh']],
        ['gemini-3-pro-preview', ['low', 'high']],
        ['gemini-3.1-pro-preview', ['low', 'medium', 'high']],
        ['gemini-3.1-flash-lite-image', ['minimal', 'high']],
        ['gemini-nano-banana-2.1', ['minimal', 'medium', 'high']],
        ['gemini-nano-banana-3', ['minimal', 'medium', 'high']],
    ])('offers supported effort levels for %s', (model, values) => {
        const effort = getVertexAiOptions(`publishers/google/models/${model}`).options.find(
            (item) => item.name === 'effort',
        );
        expect(effort?.type).toBe('enum');
        if (effort?.type !== 'enum') throw new Error('Missing effort option');
        expect(Object.values(effort.enum)).toEqual(values);
    });

    it.each(['gemini-3.7-flash', 'gemini-3.8-flash', 'gemini-4.0-flash', 'gemini-4-argon', 'gemini-helium'])(
        'hides unsupported sampling options for %s',
        (model) => {
            const names = getVertexAiOptions(model).options.map((item) => item.name);
            for (const name of ['temperature', 'top_p', 'top_k', 'presence_penalty', 'frequency_penalty']) {
                expect(names).not.toContain(name);
            }
        },
    );

    it('describes Gemini 4 Argon as a multimodal-input, text-output tool model without Flex', () => {
        const model = 'locations/global/publishers/google/models/gemini-4-argon';
        expect(getModelCapabilities(model, Providers.vertexai)).toMatchObject({
            input: { text: true, image: true, video: true, audio: true },
            output: { text: true, image: false, audio: false },
            tool_support: true,
        });
        expect(isFlexSupportedGeminiModel(model)).toBe(false);
        const names = getVertexAiOptions(model).options.map((item) => item.name);
        expect(names).toEqual(expect.arrayContaining(['max_tokens', 'effort', 'include_thoughts']));
        expect(names).not.toContain('service_tier');
    });
});

describe('Gemini 2.5 thinking defaults', () => {
    it.each([
        ['gemini-2.5-flash-lite', false],
        ['gemini-2.5-flash', true],
        ['gemini-2.5-pro', true],
    ])('uses a compatible summary default for %s', (model, includeThoughts) => {
        const options = getVertexAiOptions(model).options;
        expect(options.find((option) => option.name === 'include_thoughts')?.default).toBe(includeThoughts);
        expect(options.find((option) => option.name === 'thinking_budget_tokens')?.default).toBeUndefined();
        expect(options.find((option) => option.name === 'effort')?.default).toBeUndefined();
    });
});

describe('Vertex regional Mistral chat metadata', () => {
    it.each([
        'mistral-small-2503',
        'mistral-medium-3',
        'codestral-2',
        'mistral-small-2603',
        'mistral-medium-4',
        'codestral-3',
    ])('uses compatible chat options without reasoning defaults for %s', (model) => {
        const options = getVertexAiOptions(`locations/europe-west4/publishers/mistralai/models/${model}`);
        expect(options._option_id).toBe('openai-text');
        expect(options.options.map((option) => option.name)).toEqual(
            expect.arrayContaining(['temperature', 'top_p', 'max_tokens', 'stop_sequence', 'extra_body']),
        );
        expect(options.options.map((option) => option.name)).not.toContain('top_k');
        expect(options.options.map((option) => option.name)).not.toContain('presence_penalty');
        expect(options.options.map((option) => option.name)).not.toContain('frequency_penalty');
        expect(options.options.map((option) => option.name)).not.toContain('effort');
        const maxTokens = options.options.find((option) => option.name === 'max_tokens');
        expect(maxTokens).toBeDefined();
        expect(maxTokens).not.toHaveProperty('max');
        expect(maxTokens?.default).toBeUndefined();
    });
    it.each(['mistral-small-2503', 'mistral-medium-3', 'codestral-2'])(
        'preserves documented capabilities for %s',
        (model) => {
            const capabilities = getModelCapabilities(model, Providers.vertexai);
            expect(capabilities.input).toMatchObject({ text: true, image: model !== 'codestral-2' });
            expect(capabilities.tool_support).toBe(model !== 'codestral-2');
        },
    );
    it.each(['mistral-small-2603', 'publishers/google/models/mistral-small-2603'])(
        'does not advertise regional Mistral transport options for %s',
        (model) => expect(getVertexAiOptions(model)._option_id).toBe('text-fallback'),
    );
    it.each([
        'locations/global/publishers/xai/models/grok-4.7',
        'publishers/mistralai/models/mistral-small-2503',
        'publishers/mistralai/models/mistral-medium-3',
        'publishers/mistralai/models/codestral-2',
        'publishers/mistralai/models/mistral-small-2603',
    ])('keeps unknown Vertex output limits unknown for %s', (model) => {
        expect(getMaxTokensLimitVertexAi(model)).toBeUndefined();
        expect(getVertexAiOptions(model).options.find((option) => option.name === 'max_tokens')).not.toHaveProperty(
            'max',
        );
    });
    it('excludes OCR from the compatible chat option surface', () => {
        expect(getVertexAiOptions('publishers/mistralai/models/mistral-ocr-2505')._option_id).toBe('text-fallback');
    });
});

describe('Vertex Meta Muse metadata', () => {
    const withoutMax = ['minimal', 'low', 'medium', 'high', 'xhigh'];
    it.each([
        ['locations/global/publishers/meta/models/muse-wonder-1.0', withoutMax, undefined],
        ['publishers/meta/models/muse-spark-1.3', withoutMax, undefined],
        ['publishers/meta/models/muse-ember-1.0', [...withoutMax, 'max'], 524_288],
        // Later generations inherit the newest documented Vertex rules.
        ['publishers/meta/models/muse-spark-1.4', withoutMax, undefined],
        ['publishers/meta/models/muse-wonder-2.0', withoutMax, undefined],
        ['publishers/meta/models/muse-ember-1.1', [...withoutMax, 'max'], 524_288],
    ])('describes %s as Vertex serves it', (model, effort, maxOutput) => {
        const profile = resolveModelProfile(model, Providers.vertexai);
        expect(profile).toMatchObject({ family: 'muse', context_window: 1_048_576 });
        expect(profile.max_output_tokens).toBe(maxOutput);
        expect(profile.reasoning_effort_levels).toEqual(effort);
        expect(getModelCapabilities(model, Providers.vertexai)).toMatchObject({
            input: { text: true, image: true, video: false, audio: false },
            output: { text: true },
            tool_support: true,
        });
        expect(getMaxTokensLimitVertexAi(model)).toBe(maxOutput);

        const options = getVertexAiOptions(model);
        expect(options._option_id).toBe('openai-text');
        expect(options.options.map((option) => option.name).sort()).toEqual(
            ['effort', 'extra_body', 'image_detail', 'max_tokens', 'temperature', 'top_p'].sort(),
        );
        const effortOption = options.options.find((option) => option.name === 'effort');
        expect(Object.values((effortOption as { enum: Record<string, string> }).enum)).toEqual(effort);
        expect(effortOption).not.toHaveProperty('default');
        const maxTokens = options.options.find((option) => option.name === 'max_tokens');
        expect(maxTokens).not.toHaveProperty('default');
        if (maxOutput === undefined) expect(maxTokens).not.toHaveProperty('max');
        else expect(maxTokens).toMatchObject({ max: maxOutput });
        for (const name of ['temperature', 'top_p']) {
            expect(options.options.find((option) => option.name === name)).not.toHaveProperty('default');
        }
    });

    it('keeps the source-model Muse metadata on OpenRouter', () => {
        const profile = resolveModelProfile('meta/muse-wonder', Providers.openrouter);
        expect(profile.reasoning_effort_levels).toContain('max');
        expect(profile.capabilities.input.audio).toBe(true);
    });
});

describe('Vertex DeepSeek V4.1 Flash metadata', () => {
    it.each([
        'locations/global/publishers/deepseek-ai/models/deepseek-v4.1-flash-maas',
        // The dated 1017 service is separate from the undated one and has the same capabilities.
        'locations/global/publishers/deepseek-ai/models/deepseek-v4.1-flash-1017-maas',
        // Later snapshots and generations inherit the same rules.
        'publishers/deepseek-ai/models/deepseek-v4.1-flash-1203-maas',
        'publishers/deepseek-ai/models/deepseek-v4.2-flash-maas',
    ])('describes %s as Vertex serves it', (model) => {
        const profile = resolveModelProfile(model, Providers.vertexai);
        expect(profile).toMatchObject({ context_window: 1_048_576, max_output_tokens: 393_216 });
        expect(profile.reasoning_effort_levels).toEqual(['minimal', 'low', 'medium', 'high', 'max']);
        expect(getModelCapabilities(model, Providers.vertexai)).toMatchObject({
            input: { text: true, image: true, video: false, audio: false },
            tool_support: true,
        });
        expect(getMaxTokensLimitVertexAi(model)).toBe(393_216);

        const options = getVertexAiOptions(model).options;
        const effort = options.find((option) => option.name === 'effort');
        expect(Object.values((effort as { enum: Record<string, string> }).enum)).toEqual([
            'minimal',
            'low',
            'medium',
            'high',
            'max',
        ]);
        expect(effort).not.toHaveProperty('default');
        expect(options.map((option) => option.name)).toContain('image_detail');
    });

    it.each([
        'locations/global/publishers/deepseek-ai/models/deepseek-v3.2-maas',
        // Below the 4.1 floor: the snapshot pattern alone does not select the V4.1 Flash record.
        'locations/global/publishers/deepseek-ai/models/deepseek-v4-flash-maas',
        'locations/global/publishers/deepseek-ai/models/deepseek-v4-flash-0731-maas',
    ])('keeps %s text-only and without an effort control', (model) => {
        expect(getModelCapabilities(model, Providers.vertexai).input.image).toBe(false);
        expect(getVertexAiOptions(model).options.map((option) => option.name)).not.toContain('effort');
    });

    it.each([
        // Not a dated snapshot: the suffix between `-flash-` and `-maas` is not four digits.
        'locations/global/publishers/deepseek-ai/models/deepseek-v4.1-flash-lite-maas',
        'locations/global/publishers/deepseek-ai/models/deepseek-v4.1-flash-10170-maas',
    ])('does not give %s the V4.1 Flash record', (model) => {
        expect(getModelCapabilities(model, Providers.vertexai).input.image).toBe(false);
    });
});

describe('Vertex publisher/model ids', () => {
    it('resolves the publisher of a two-segment id like the driver routing does', () => {
        expect(getVertexAiOptions('mistralai/mistral-small-2503')._option_id).toBe('openai-text');
        expect(getVertexAiOptions('meta/muse-wonder-1.0')).toEqual(
            getVertexAiOptions('locations/global/publishers/meta/models/muse-wonder-1.0'),
        );
    });
});

describe('Vertex OpenAI GPT models', () => {
    it.each([
        'locations/global/publishers/openai/models/gpt-6-luna',
        'publishers/openai/models/gpt-6.1-sol',
        'openai/gpt-6-astra',
        'gpt-6.1-terra',
        'publishers/openai/models/gpt-7',
    ])('recognises %s as a Responses model', (model) => {
        expect(isVertexOpenAIResponsesModel(model)).toBe(true);
    });

    it.each([
        'publishers/openai/models/gpt-oss-120b-maas',
        'openai/gpt-oss-20b-maas',
        'publishers/meta/models/muse-spark-1.3',
        'publishers/xai/models/grok-4.7',
    ])('does not treat %s as one', (model) => {
        expect(isVertexOpenAIResponsesModel(model)).toBe(false);
    });

    it('offers the OpenAI reasoning controls without processing tiers or hosted image generation', () => {
        const info = getVertexAiOptions('locations/global/publishers/openai/models/gpt-6-luna');
        const names = info.options.map((option) => option.name);
        expect(info._option_id).toBe('openai-thinking');
        expect(names).toEqual(expect.arrayContaining(['max_tokens', 'effort', 'image_detail']));
        expect(names).not.toContain('service_tier');
        expect(names).not.toContain('image_generation');
        expect(names).not.toContain('temperature');
    });

    it('keeps gpt-oss on the open MaaS options', () => {
        expect(getVertexAiOptions('publishers/openai/models/gpt-oss-120b-maas')._option_id).not.toBe('openai-thinking');
    });
});

describe('Vertex OpenAI GPT limits', () => {
    it('reads the documented token limits', () => {
        expect(getMaxTokensLimitVertexAi('locations/global/publishers/openai/models/gpt-6-luna')).toBe(128_000);
        expect(
            resolveModelProfile('locations/global/publishers/openai/models/gpt-6-luna', Providers.vertexai),
        ).toMatchObject({
            context_window: 1_050_000,
            max_output_tokens: 128_000,
        });
    });
});

describe('Gemini media resolution option', () => {
    const levels = (model: string) => {
        const option = getVertexAiOptions(`publishers/google/models/${model}`).options.find(
            (item) => item.name === 'media_resolution',
        );
        return option?.type === 'enum' ? Object.values(option.enum) : undefined;
    };

    it.each([
        'gemini-3-flash-preview',
        'gemini-3.1-pro-preview',
        'gemini-3.5-flash',
        'gemini-3.1-flash-image',
        'gemini-3.1-flash-lite-image',
        'gemini-nano-banana-2.1',
        'gemini-nano-banana-3',
        // Later generations inherit the newest known behaviour.
        'gemini-4-flash',
        'gemini-4-flash-image',
        'gemini-nano-banana-4',
    ])('offers every level for %s', (model) => {
        expect(levels(model)).toEqual(['low', 'medium', 'high', 'ultra_high']);
    });

    // Per-part resolution, the only way to ask for the highest level, starts with Gemini 3.0.
    it.each(['gemini-2.5-flash', 'gemini-2.5-pro', 'gemini-2.5-flash-lite', 'gemini-2.5-flash-image'])(
        'offers the request-wide levels for %s',
        (model) => {
            expect(levels(model)).toEqual(['low', 'medium', 'high']);
        },
    );

    it.each([
        'gemini-3-pro-image',
        'gemini-3-pro-image-preview',
        'gemini-3.5-transcribe',
        'gemini-2.5-flash-tts',
        'gemini-3.8-flash-lite-tts',
        'gemini-embedding-2',
        'gemini-live-2.5-flash-native-audio',
        'gemini-3.5-live-translate-preview',
        'gemini-omni-1.2-flash',
    ])('is not offered for %s', (model) => {
        expect(levels(model)).toBeUndefined();
    });

    it('names no default, so an unset option leaves the choice to the model', () => {
        const option = getVertexAiOptions('publishers/google/models/gemini-nano-banana-3').options.find(
            (item) => item.name === 'media_resolution',
        );
        expect(option).not.toHaveProperty('default');
    });
});

describe('Nano Banana 3 image options', () => {
    const NEW_OPTIONS = ['image_width', 'image_height', 'image_background', 'image_task'];
    const enumValues = (model: string, name: string) => {
        const option = getVertexAiOptions(`publishers/google/models/${model}`).options.find(
            (item) => item.name === name,
        );
        return option?.type === 'enum' ? Object.values(option.enum) : undefined;
    };

    it.each(['gemini-nano-banana-3', 'gemini-nano-banana-3.5', 'gemini-nano-banana-4'])(
        'offers 8K, the wider aspect ratios, custom dimensions, background and task for %s',
        (model) => {
            expect(enumValues(model, 'image_size')).toEqual(['1K', '2K', '4K', '8K']);
            expect(enumValues(model, 'image_aspect_ratio')).toEqual(
                expect.arrayContaining(['1:1', '21:9', '4:5', '5:4', '1:4', '4:1', '1:8', '8:1']),
            );
            expect(enumValues(model, 'image_aspect_ratio')).toHaveLength(14);
            expect(enumValues(model, 'image_background')).toEqual(['AUTO', 'OPAQUE', 'TRANSPARENT']);
            expect(enumValues(model, 'image_task')).toEqual(['UPSCALE', 'SVG_LAYERING']);
            const names = getVertexAiOptions(`publishers/google/models/${model}`).options.map((item) => item.name);
            expect(names).toEqual(expect.arrayContaining(NEW_OPTIONS));
            expect(getMaxTokensLimitVertexAi(`publishers/google/models/${model}`)).toBe(65_536);
            // The provider picks the aspect ratio when it is omitted, so the metadata names no default.
            const options = getVertexAiOptions(`publishers/google/models/${model}`).options;
            expect(options.find((item) => item.name === 'image_aspect_ratio')).not.toHaveProperty('default');
        },
    );

    it.each(['gemini-nano-banana-2.1', 'gemini-3-pro-image', 'gemini-3.1-flash-image'])(
        'keeps the earlier option set for %s',
        (model) => {
            expect(enumValues(model, 'image_size')).toEqual(['1K', '2K', '4K']);
            expect(enumValues(model, 'image_aspect_ratio')).toHaveLength(8);
            const names = getVertexAiOptions(`publishers/google/models/${model}`).options.map((item) => item.name);
            for (const name of NEW_OPTIONS) expect(names).not.toContain(name);
        },
    );

    // A metadata default is the value a UI loads for the option; it is not sent unless the caller supplies it.
    const optionDefault = (model: string, name: string) =>
        getVertexAiOptions(`publishers/google/models/${model}`).options.find((item) => item.name === name)?.default;

    it.each([
        'gemini-nano-banana-2.1',
        'gemini-nano-banana-3',
        'gemini-nano-banana-4',
        'gemini-3-pro-image',
        'gemini-3.1-flash-image',
        'gemini-4-flash-image',
    ])('defaults thought summaries off for the image model %s', (model) => {
        expect(optionDefault(model, 'include_thoughts')).toBe(false);
        expect(optionDefault(model, 'output_mime_type')).toBe('image/png');
        expect(optionDefault(model, 'image_size')).toBe('1K');
    });

    it('keeps thought summaries on by default for a text model', () => {
        expect(optionDefault('gemini-3.1-pro-preview', 'include_thoughts')).toBe(true);
    });

    it('accepts every offered value in the options schema', () => {
        for (const name of ['image_size', 'image_aspect_ratio', 'image_background', 'image_task']) {
            for (const value of enumValues('gemini-nano-banana-3', name) ?? []) {
                expect(
                    VertexAIGeminiOptionsSchema.safeParse({ _option_id: 'vertexai-gemini', [name]: value }).success,
                ).toBe(true);
            }
        }
    });
});
