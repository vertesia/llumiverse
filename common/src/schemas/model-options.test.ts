import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { getOptions } from '../options.js';
import { type ModelOptions, type ModelOptionsInfo, Providers } from '../types.js';
import { ModelOptionsSchema } from './model-options.js';

/** Exact type identity — `extends` in both directions is too weak (`any`/`unknown` slip through). */
type Equals<A, B> = (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false;
function assertType<T extends true>(_ok: T): void {}

/**
 * `ModelOptions` is published by Vertesia as a discriminated union whose members are named components.
 * These pin the properties that a consumer of the published document
 * depends on and that a careless edit here would break silently — the union is large enough that a
 * dropped member reads as a normal diff.
 */
const rawEmitted = z.toJSONSchema(ModelOptionsSchema, { target: 'draft-2020-12', io: 'input' }) as {
    $ref?: string;
    type?: string;
    anyOf?: { $ref: string }[];
    oneOf?: { $ref: string }[];
    $defs: Record<
        string,
        {
            anyOf?: { $ref: string }[];
            oneOf?: { $ref: string }[];
            properties?: Record<string, unknown>;
            required?: string[];
        }
    >;
};
const emitted = rawEmitted.$ref
    ? { ...rawEmitted.$defs[rawEmitted.$ref.replace('#/$defs/', '')], $defs: rawEmitted.$defs }
    : rawEmitted;

const union = emitted.$defs.ModelOptions;
const MEMBERS = (union.oneOf ?? union.anyOf ?? []).map((member) => member.$ref.replace('#/$defs/', ''));

describe('ModelOptionsSchema', () => {
    it.each(['openai-thinking', 'openai-text'] as const)('accepts and publishes verbosity for %s', (_option_id) => {
        const options = { _option_id, verbosity: 'low' as const };
        const typed: ModelOptions = options;
        expect(ModelOptionsSchema.parse(typed)).toEqual(options);
        const component = _option_id === 'openai-thinking' ? 'OpenAiThinkingOptions' : 'OpenAiTextOptions';
        expect(emitted.$defs[component].properties?.verbosity).toEqual({
            type: 'string',
            enum: ['low', 'medium', 'high'],
        });
        expect(emitted.$defs[component].required ?? []).not.toContain('verbosity');
        expect(ModelOptionsSchema.safeParse({ _option_id }).success).toBe(true);
        expect(ModelOptionsSchema.safeParse({ _option_id, verbosity: 'invalid' }).success).toBe(false);
    });

    it.each(['gpt-6-sol', 'gpt-6-luna', 'gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-7-terra'])(
        'offers optional verbosity independently of effort for %s',
        (model) => {
            const options = getOptions(model, Providers.openai);
            expect(options.options.find((option) => option.name === 'verbosity')).toEqual({
                name: 'verbosity',
                type: 'enum',
                enum: { Low: 'low', Medium: 'medium', High: 'high' },
                description: expect.any(String),
            });
        },
    );

    it.each([42, 0])('accepts and publishes optional seed %s for compatible chat options', (seed) => {
        const options = { _option_id: 'openai-text', effort: 'high', seed } as const;
        const typed: ModelOptions = options;
        expect(ModelOptionsSchema.parse(typed)).toEqual(options);
        expect(emitted.$defs.OpenAiTextOptions.properties?.seed).toEqual({ type: 'number' });
        expect(emitted.$defs.OpenAiTextOptions.required ?? []).not.toContain('seed');
        expect(ModelOptionsSchema.safeParse({ ...options, seed: '42' }).success).toBe(false);
    });
    it('accepts and publishes Nova reasoning effort', () => {
        const options = { _option_id: 'bedrock-nova', effort: 'high' };
        expect(ModelOptionsSchema.parse(options)).toEqual(options);
        expect(emitted.$defs.BedrockNovaOptions.properties?.effort).toEqual({
            $ref: '#/$defs/ReasoningEffort',
        });
        expect(ModelOptionsSchema.safeParse({ ...options, effort: 'invalid' }).success).toBe(false);
    });

    it('accepts and publishes Converse GPT reasoning controls', () => {
        const options = { _option_id: 'bedrock-converse', effort: 'max', reasoning_effort: 'low', verbosity: 'high' };
        expect(ModelOptionsSchema.parse(options)).toEqual(options);
        expect(emitted.$defs.BedrockConverseOptions.properties).toMatchObject({
            effort: { $ref: '#/$defs/ReasoningEffort' },
            reasoning_effort: { $ref: '#/$defs/ReasoningEffort' },
            verbosity: { type: 'string', enum: ['low', 'medium', 'high'] },
        });
        expect(ModelOptionsSchema.safeParse({ _option_id: 'bedrock-converse', effort: 'invalid' }).success).toBe(false);
    });

    it.each(['anthropic-claude', 'bedrock-claude', 'bedrock-mantle-claude', 'vertexai-claude'])(
        'accepts and publishes optional thinking mode for %s',
        (_option_id) => {
            for (const thinking_mode of ['adaptive', 'between_tools']) {
                const options = { _option_id, thinking_mode, effort: 'medium' };
                expect(ModelOptionsSchema.parse(options)).toEqual(options);
            }
            expect(ModelOptionsSchema.safeParse({ _option_id, thinking_mode: 'disabled' }).success).toBe(false);
            expect(ModelOptionsSchema.safeParse({ _option_id }).success).toBe(true);
        },
    );

    it('accepts fast mode only on the Claude platforms that take the speed field', () => {
        for (const _option_id of ['anthropic-claude', 'vertexai-claude']) {
            const options = { _option_id, speed: 'fast' };
            expect(ModelOptionsSchema.parse(options)).toEqual(options);
            expect(ModelOptionsSchema.safeParse({ _option_id, speed: 'turbo' }).success).toBe(false);
        }
        for (const _option_id of ['bedrock-claude', 'bedrock-mantle-claude']) {
            expect(ModelOptionsSchema.safeParse({ _option_id, speed: 'fast' }).success).toBe(false);
        }
        expect(emitted.$defs.VertexAIClaudeOptions.properties?.speed).toMatchObject({
            type: 'string',
            enum: ['standard', 'fast'],
        });
    });

    it.each(['AnthropicClaudeOptions', 'BedrockClaudeOptions', 'BedrockMantleClaudeOptions', 'VertexAIClaudeOptions'])(
        'emits thinking mode in the %s JSON Schema',
        (name) => {
            expect(emitted.$defs[name].properties?.thinking_mode).toMatchObject({
                type: 'string',
                enum: ['adaptive', 'between_tools'],
            });
            expect(emitted.$defs[name].required ?? []).not.toContain('thinking_mode');
        },
    );

    it('accepts the Gemini XHIGH thinking level as effort and as a native thinking level', () => {
        for (const options of [
            { _option_id: 'vertexai-gemini', effort: 'xhigh' },
            { _option_id: 'vertexai-gemini', thinking_level: 'XHIGH' },
        ]) {
            expect(ModelOptionsSchema.parse(options)).toEqual(options);
        }
    });

    it('validates strict Gemini Omni video option boundaries', () => {
        expect(
            ModelOptionsSchema.safeParse({
                _option_id: 'vertexai-gemini-omni-video',
                task: 'reference_to_video',
                aspect_ratio: '16:9',
                duration_seconds: 3,
                resolution: '4k',
            }).success,
        ).toBe(true);
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini-omni-video', duration_seconds: 10 }).success,
        ).toBe(true);
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini-omni-video', duration_seconds: 15 }).success,
        ).toBe(true);
        expect(
            ModelOptionsSchema.safeParse({
                _option_id: 'vertexai-gemini-omni-video',
                task: 'upscale',
                seed: 42,
            }).success,
        ).toBe(true);
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini-omni-video', duration_seconds: 16 }).success,
        ).toBe(false);
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini-omni-video', duration_seconds: 2 }).success,
        ).toBe(false);
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini-omni-video', duration_seconds: 5.5 }).success,
        ).toBe(false);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini-omni-video', task: 'edit' }).success).toBe(
            true,
        );
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini-omni-video', resolution: '1440p' }).success,
        ).toBe(false);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini-omni-video', unknown: true }).success).toBe(
            false,
        );
    });
    it('is the only definition of the union — the public type is inferred from it', () => {
        // Vacuous as an equality, and that is the point: `ModelOptions` in `../types.js` IS
        // `z.infer` of this schema, so there is no second declaration for it to disagree with. The
        // assertion is kept because it fails to COMPILE if the public type is ever redeclared as a
        // hand-written union — which is the regression, not an inequality at runtime.
        assertType<Equals<ModelOptions, z.infer<typeof ModelOptionsSchema>>>(true);
        // A real value, checked against the schema rather than only against the compiler.
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini', temperature: 0.2 } as ModelOptions).success,
        ).toBe(true);
    });

    it('carries every driver option set, in the published order', () => {
        // Order is significant: it becomes the `oneOf` order in the document, which decides the branch
        // order a generated Java or Go client tries.
        expect(MEMBERS).toEqual([
            'TextFallbackOptions',
            'AzureFoundryChatOptions',
            'ImagenOptions',
            'VertexAIClaudeOptions',
            'VertexAIGeminiOptions',
            'VertexAIGeminiOmniVideoOptions',
            'VertexAIGrokOptions',
            'NovaCanvasOptions',
            'BedrockConverseOptions',
            'BedrockNovaOptions',
            'BedrockMistralOptions',
            'BedrockAI21Options',
            'BedrockCohereCommandOptions',
            'BedrockClaudeOptions',
            'BedrockPalmyraOptions',
            'BedrockGptOssOptions',
            'TwelvelabsPegasusOptions',
            'BedrockMantleResponsesOptions',
            'BedrockMantleChatCompletionsOptions',
            'BedrockMantleClaudeOptions',
            'OpenAiThinkingOptions',
            'OpenAiTextOptions',
            'OpenRouterTextOptions',
            'OpenAiDalleOptions',
            'OpenAiGptImageOptions',
            'OpenAiTranscriptionOptions',
            'OpenAiSpeechOptions',
            'OpenAiAudioOptions',
            'XAIGrokImageOptions',
            'GroqOptions',
            'MistralTextOptions',
            'AnthropicClaudeOptions',
        ]);
    });

    it('publishes every registered schema in union order', () => {
        expect(MEMBERS).toEqual(ModelOptionsSchema.options.map((schema) => schema.meta()?.id));
    });

    it('requires factory IDs to belong to the schema union at compile time', () => {
        assertType<Equals<ModelOptionsInfo['_option_id'], NonNullable<ModelOptions['_option_id']>>>(true);
        // Factory metadata must still identify a family, unlike caller-authored payloads.
        // @ts-expect-error Metadata factories cannot omit their registered ID.
        const missing: ModelOptionsInfo = { options: [] };
        expect(missing._option_id).toBeUndefined();
        // This must fail compilation even if no model fixture exercises the new factory branch.
        // @ts-expect-error An unregistered option ID cannot be returned by a typed factory.
        const unregistered: ModelOptionsInfo['_option_id'] = 'unregistered-provider';
        expect(ModelOptionsSchema.safeParse({ _option_id: unregistered }).success).toBe(false);
    });

    it('validates Anthropic factory options and rejects invalid fields', () => {
        const { _option_id } = getOptions('claude-sonnet-4-6', Providers.anthropic);
        expect(_option_id).toBe('anthropic-claude');
        const options = {
            _option_id,
            max_tokens: 4096,
            temperature: 0.5,
            top_p: 0.9,
            top_k: 10,
            stop_sequence: ['STOP'],
            effort: 'high',
            thinking_budget_tokens: 1024,
            include_thoughts: true,
            cache_enabled: true,
            cache_ttl: '1h',
        };
        expect(ModelOptionsSchema.parse(options)).toEqual(options);
        for (const invalid of [{ effort: 'none' }, { cache_ttl: '2h' }, { max_tokens: '4096' }, { unknown: true }]) {
            expect(ModelOptionsSchema.safeParse({ ...options, ...invalid }).success).toBe(false);
        }
    });

    it('publishes optional unique IDs and anyOf for overlapping untagged objects', () => {
        expect(emitted.oneOf).toBeUndefined();
        expect(union.oneOf).toBeUndefined();
        expect(union.anyOf).toBeDefined();
        const ids = MEMBERS.map((name) => {
            const member = emitted.$defs[name];
            expect(member.required ?? [], name).not.toContain('_option_id');
            const hint = member.properties?._option_id as { const?: string } | undefined;
            expect(hint?.const, name).toBeTypeOf('string');
            return hint?.const;
        });
        expect(new Set(ids).size).toBe(ids.length);
    });

    it.each([
        {},
        { temperature: 0.2, max_tokens: 1024 },
        { cache_enabled: true, cache_ttl: '1h', thinking_budget_tokens: 1024 },
        { extra_body: { provider_extension: true } },
    ] satisfies ModelOptions[])('accepts untagged options without adding a family: %j', (options) => {
        expect(ModelOptionsSchema.parse(options)).toEqual(options);
        expect(ModelOptionsSchema.parse(options)).not.toHaveProperty('_option_id');
    });

    it.each([
        { _option_id: null },
        { _option_id: 12 },
        { _option_id: 'unknown' },
        { max_tokens: '1024' },
        { cache_ttl: '2h' },
        { unknown_option: true },
        { _option_id: 'openai-text', cache_ttl: '1h' },
    ])('still rejects invalid fields and supplied IDs: %j', (options) => {
        expect(ModelOptionsSchema.safeParse(options).success).toBe(false);
    });

    it('closes every member, so an unknown option is rejected rather than dropped', () => {
        // `z.object` would publish `additionalProperties: false` — the component has always said so —
        // while silently STRIPPING an unknown option at parse time. `strictObject` makes the enforced
        // behaviour the published one, and since the public type is inferred from this schema, it is
        // also what the compiler enforces.
        for (const name of MEMBERS) {
            expect((emitted.$defs[name] as { additionalProperties?: unknown }).additionalProperties, name).toBe(false);
        }
    });

    it('parses a real option object and rejects a foreign key', () => {
        const options = { _option_id: 'text-fallback', max_tokens: 100, temperature: 0.7 } as const;
        expect(ModelOptionsSchema.parse(options)).toEqual(options);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'text-fallback', nope: 1 }).success).toBe(false);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'not-a-driver' }).success).toBe(false);
    });

    it.each(['text-fallback', 'openai-thinking', 'openai-text'] as const)(
        'accepts an explicit tool choice for %s',
        (_option_id) => {
            expect(ModelOptionsSchema.parse({ _option_id, tool_choice: 'required' })).toEqual({
                _option_id,
                tool_choice: 'required',
            });
        },
    );

    it('accepts current and future service tiers for provider option schemas', () => {
        expect(ModelOptionsSchema.safeParse({ _option_id: 'openai-text', service_tier: 'flex' }).success).toBe(true);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'openai-thinking', service_tier: 'priority' }).success).toBe(
            true,
        );
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini', service_tier: 'future-tier' }).success,
        ).toBe(true);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'vertexai-gemini', flex: true }).success).toBe(true);
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'bedrock-claude', service_tier: 'future-tier' }).success,
        ).toBe(true);
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'bedrock-twelvelabs-pegasus', service_tier: 'flex' }).success,
        ).toBe(true);
    });

    it('validates OpenRouter provider routing options', () => {
        expect(
            ModelOptionsSchema.safeParse({
                _option_id: 'openrouter-text',
                provider_sort: 'throughput',
                provider_order: ['google-vertex', 'amazon-bedrock'],
                provider_allow_fallbacks: false,
            }).success,
        ).toBe(true);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'openrouter-text', provider_sort: 'random' }).success).toBe(
            false,
        );
    });

    it('accepts provider-specific extra body fields only as a JSON object', () => {
        expect(
            ModelOptionsSchema.safeParse({
                _option_id: 'openai-text',
                extra_body: {
                    provider: { sort: 'throughput', allow_fallbacks: false },
                    baseten: { performance: 'max' },
                },
            }).success,
        ).toBe(true);
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'openai-thinking', extra_body: { custom_flag: true } }).success,
        ).toBe(true);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'openai-text', extra_body: ['invalid'] }).success).toBe(
            false,
        );
        expect(
            ModelOptionsSchema.safeParse({ _option_id: 'openrouter-text', extra_body: { unsupported: true } }).success,
        ).toBe(false);
    });

    it('accepts OpenAI prompt-cache lifetimes and rejects other values', () => {
        for (const _option_id of ['openai-thinking', 'openai-text'] as const) {
            for (const cache_ttl of ['30m', '12h', 'in_memory', '24h']) {
                expect(ModelOptionsSchema.safeParse({ _option_id, cache_ttl }).success).toBe(true);
            }
            expect(ModelOptionsSchema.safeParse({ _option_id, cache_ttl: '1h' }).success).toBe(false);
        }
        expect(
            ModelOptionsSchema.safeParse({
                _option_id: 'openrouter-text',
                cache_enabled: true,
                cache_ttl: '1h',
            }).success,
        ).toBe(true);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'openrouter-text', cache_enabled: false }).success).toBe(
            true,
        );
        expect(ModelOptionsSchema.safeParse({ _option_id: 'openrouter-text', cache_ttl: '5m' }).success).toBe(true);
        expect(ModelOptionsSchema.safeParse({ _option_id: 'openrouter-text', cache_ttl: '12h' }).success).toBe(false);
    });

    it('accepts persisted reasoning context choices for OpenAI thinking options', () => {
        for (const reasoning_context of ['auto', 'current_turn', 'all_turns']) {
            expect(ModelOptionsSchema.safeParse({ _option_id: 'openai-thinking', reasoning_context }).success).toBe(
                true,
            );
        }
    });
});
