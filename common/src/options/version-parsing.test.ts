import { describe, expect, it } from 'vitest';
import {
    getAvailableEffortLevels,
    getClaudeFastModeStatus,
    getGeminiModelVersion,
    getGeminiOmniVersion,
    getOpenAIReasoningEffortLevels,
    isAmazonErgoModel,
    isClaudeVersionGTE,
    isGeminiLongDecodeModel,
    isGeminiModelVersionGte,
    isGeminiOmniVersionGte,
    isGeminiOmniVideoModel,
    isOpenAIGptVersionGTE,
    isQwenVersionGte,
    keepsClaudePriorTurnThinking,
    parseClaudeVersion,
    parseOpenAIGptVersion,
    supportsAdaptiveThinking,
    supportsClaudeFastMode,
    supportsClaudeForcedToolChoice,
    supportsEffort,
    supportsGeminiXHighThinking,
    supportsMidConversationToolChanges,
    supportsVertexAIClaudeFastMode,
} from './version-parsing.js';

describe('Claude model version parsing', () => {
    it.each([
        ['claude-sonnet-5', { major: 5, minor: 0, variant: 'sonnet' }],
        ['claude-opus-5-5', { major: 5, minor: 5, variant: 'opus' }],
        ['claude-fable-5-20260701', { major: 5, minor: 0, variant: 'fable' }],
        ['publishers/anthropic/models/claude-mythos-5@20260701', { major: 5, minor: 0, variant: 'mythos' }],
        ['claude-mythos-preview', { major: 5, minor: 0, variant: 'mythos' }],
        ['us.anthropic.claude-opus-4-8-v1:0', { major: 4, minor: 8, variant: 'opus' }],
        ['claude-3-7-sonnet-20250219', { major: 3, minor: 7, variant: 'sonnet' }],
    ] as const)('parses %s', (model, expected) => {
        expect(parseClaudeVersion(model)).toEqual(expected);
    });

    it('uses numeric GTE comparisons for current and future families', () => {
        expect(isClaudeVersionGTE('claude-sonnet-5', 4, 7)).toBe(true);
        expect(isClaudeVersionGTE('claude-opus-4-10', 4, 8)).toBe(true);
        expect(isClaudeVersionGTE('claude-sonnet-4-6', 4, 7)).toBe(false);
    });

    it.each([
        ['claude-opus-4-5-20251101', true],
        ['locations/global/publishers/anthropic/models/claude-sonnet-4-6', true],
        ['global.anthropic.claude-haiku-5-5', true],
        ['claude-fable-5-2', true],
        ['claude-mythos-preview', true],
        ['claude-opus-6', true],
        ['claude-sonnet-4-5', false],
        ['us.anthropic.claude-haiku-4-5-20251001-v1:0', false],
        ['claude-opus-4-1', false],
        ['claude-3-7-sonnet-20250219', false],
    ] as const)('reports whether %s keeps earlier-turn thinking', (model, expected) => {
        expect(keepsClaudePriorTurnThinking(model)).toBe(expected);
    });

    it('does not infer behavior for an unknown Claude family', () => {
        expect(parseClaudeVersion('claude-unknown-5')).toBeNull();
    });

    it.each(['claude-fable-5', 'claude-mythos-5', 'claude-sonnet-5', 'claude-sonnet-5-5', 'claude-opus-4-8'])(
        'advertises adaptive thinking and current effort levels for %s',
        (model) => {
            expect(supportsAdaptiveThinking(model)).toBe(true);
            expect(supportsEffort(model)).toBe(true);
            expect(getAvailableEffortLevels(model)).toEqual({
                Low: 'low',
                Medium: 'medium',
                'High (default)': 'high',
                'Extra High': 'xhigh',
                Max: 'max',
            });
        },
    );

    it.each(['claude-haiku-5', 'claude-haiku-5-4', 'claude-opus-5', 'claude-opus-5-4', 'claude-opus-6'])(
        'preserves high default effort below the Haiku boundary and for other generations: %s',
        (model) => {
            expect(getAvailableEffortLevels(model)).toHaveProperty('High (default)', 'high');
            expect(getAvailableEffortLevels(model)).not.toHaveProperty('Medium (default)');
        },
    );

    it.each([
        'claude-opus-5-5',
        'claude-haiku-5-5',
        'us.anthropic.claude-haiku-5-5',
        'claude-haiku-6',
        'claude-opus-5-6',
        'claude-sonnet-5-6',
        'global.anthropic.claude-sonnet-5-6',
        'claude-sonnet-5-7',
        'claude-sonnet-6',
    ])('marks medium as the default effort for %s', (model) => {
        expect(getAvailableEffortLevels(model)).toEqual({
            Low: 'low',
            'Medium (default)': 'medium',
            High: 'high',
            'Extra High': 'xhigh',
            Max: 'max',
        });
    });
});

describe('Claude dotted versions from aggregators', () => {
    it.each([
        ['anthropic/claude-opus-4.6', { major: 4, minor: 6, variant: 'opus' }],
        ['anthropic/claude-sonnet-4.6:batch', { major: 4, minor: 6, variant: 'sonnet' }],
        ['anthropic/claude-3.7-sonnet', { major: 3, minor: 7, variant: 'sonnet' }],
        ['claude-sonnet-4-20250514', { major: 4, minor: 0, variant: 'sonnet' }],
    ])('parses %s', (model, expected) => {
        expect(parseClaudeVersion(model)).toEqual(expected);
    });

    it('treats a dotted Claude 4.6+ model like its dashed form', () => {
        expect(supportsEffort('anthropic/claude-opus-4.6')).toBe(supportsEffort('claude-opus-4-6'));
        expect(getAvailableEffortLevels('anthropic/claude-opus-4.8')).toEqual(
            getAvailableEffortLevels('claude-opus-4-8'),
        );
    });
});

describe('OpenAI GPT model version parsing', () => {
    it.each([
        ['gpt-5', { major: 5, minor: 0 }],
        ['gpt-5.6-sol', { major: 5, minor: 6 }],
        ['models/gpt-5.4-2026-03-05', { major: 5, minor: 4 }],
        ['gpt-5.7-pro-20270101', { major: 5, minor: 7 }],
        ['us.openai.gpt-5.6-sol-v1:0', { major: 5, minor: 6 }],
        ['gpt-deployment::gpt-5', { major: 5, minor: 0 }],
        ['gpt-6', { major: 6, minor: 0 }],
        ['gpt-6-astra', { major: 6, minor: 0 }],
        ['openai.gpt-daybreak-blue-5.6-sol', { major: 5, minor: 6 }],
        ['global.openai.gpt-daybreak-blue-5.6-sol', { major: 5, minor: 6 }],
        ['gpt-daybreak-red-6', { major: 6, minor: 0 }],
    ] as const)('parses %s', (model, expected) => {
        expect(parseOpenAIGptVersion(model)).toEqual(expected);
    });

    it('uses numeric GTE comparisons rather than string ordering', () => {
        expect(isOpenAIGptVersionGTE('gpt-5.10', 5, 6)).toBe(true);
        expect(isOpenAIGptVersionGTE('gpt-5.2', 5, 6)).toBe(false);
        expect(parseOpenAIGptVersion('notgpt-6')).toBeNull();
    });

    it.each([
        ['gpt-5', { Minimal: 'minimal', Low: 'low', Medium: 'medium', High: 'high' }],
        ['gpt-5.1', { None: 'none', Low: 'low', Medium: 'medium', High: 'high' }],
        ['gpt-5.4', { None: 'none', Low: 'low', Medium: 'medium', High: 'high', 'Extra High': 'xhigh' }],
        [
            'gpt-5.6-sol',
            {
                None: 'none',
                Low: 'low',
                'Medium (default)': 'medium',
                High: 'high',
                'Extra High': 'xhigh',
                Max: 'max',
            },
        ],
        ['gpt-5-pro', { 'High (only)': 'high' }],
        ['gpt-5.4-pro', { Medium: 'medium', 'High (default)': 'high', 'Extra High': 'xhigh' }],
        ['gpt-6-astra', { Low: 'low', 'Medium (default)': 'medium', High: 'high', 'Extra High': 'xhigh', Max: 'max' }],
        [
            'gpt-6-sol',
            {
                None: 'none',
                Low: 'low',
                'Medium (default)': 'medium',
                High: 'high',
                'Extra High': 'xhigh',
                Max: 'max',
            },
        ],
        [
            'gpt-6-luna',
            {
                None: 'none',
                Low: 'low',
                'Medium (default)': 'medium',
                High: 'high',
                'Extra High': 'xhigh',
                Max: 'max',
            },
        ],
    ] as const)('advertises documented effort levels for %s', (model, expected) => {
        expect(getOpenAIReasoningEffortLevels(model)).toEqual(expected);
    });
});

describe('Gemini model version parsing', () => {
    it.each([
        ['gemini-3.5-flash', '3.5'],
        ['publishers/google/models/gemini-3.1-pro-preview', '3.1'],
        ['gemini-4-flash', '4'],
    ])('parses %s', (model, expected) => {
        expect(getGeminiModelVersion(model)).toBe(expected);
    });

    it('uses numeric GTE comparisons for future models', () => {
        expect(isGeminiModelVersionGte('gemini-3.10-flash', '3.5')).toBe(true);
        expect(isGeminiModelVersionGte('gemini-3.1-pro', '3.5')).toBe(false);
        expect(isGeminiModelVersionGte('gemini-4-pro', '3.5')).toBe(true);
    });
});

describe('supportsMidConversationToolChanges', () => {
    it.each([
        'claude-opus-4-8',
        'claude-opus-5',
        'claude-opus-5-5',
        'claude-sonnet-5-5',
        'claude-haiku-5-5',
        'claude-fable-5',
        'claude-fable-5-1',
        'claude-mythos-5-1',
        'us.anthropic.claude-sonnet-5-5',
        'arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.anthropic.claude-opus-5-5',
        'publishers/anthropic/models/claude-sonnet-5-5@20260901',
        'claude-sonnet-6',
        'claude-haiku-6',
        'claude-opus-6',
        'anthropic.claude-opus-4-8-v1:0',
        'claude-opus-4-8@20260901',
        'eu.anthropic.claude-haiku-5-5-20261001-v1:0',
        'claude-opus-4-10',
        'claude-sonnet-5-6',
        'claude-mythos-5',
        'claude-fable-6',
    ])('accepts %s', (model) => {
        expect(supportsMidConversationToolChanges(model)).toBe(true);
    });

    it.each([
        'claude-sonnet-5',
        'claude-haiku-5',
        'claude-opus-4-7',
        'claude-sonnet-4-6',
        'claude-haiku-4-5',
        'claude-3-7-sonnet-20250219',
        'claude-mythos-preview',
        'gpt-5',
        'claude-sonnet-5@20260901',
        'claude-sonnet-5-20260901',
        'claude-sonnet-5-v1:0',
        'claude-opus-4',
        'claude-opus-4-1',
        'us.anthropic.claude-mythos-preview-v1:0',
        'claude-mythos-preview-1',
    ])('rejects %s', (model) => {
        expect(supportsMidConversationToolChanges(model)).toBe(false);
    });
});

describe('supportsClaudeForcedToolChoice', () => {
    it.each([
        'claude-opus-5-5',
        'claude-sonnet-5-5',
        'claude-sonnet-5-6',
        'claude-opus-6',
        'claude-sonnet-6',
        'us.anthropic.claude-opus-5-5-v1:0',
        'global.anthropic.claude-sonnet-5-5',
        'arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.anthropic.claude-opus-5-5',
        'publishers/anthropic/models/claude-sonnet-5-5@20260901',
        'claude-opus-5-5@20260901',
        'claude-fable-5-1',
        'global.anthropic.claude-fable-5-1',
        'claude-fable-6',
        'claude-mythos-5-1',
        'claude-fable-5-2',
        'anthropic.claude-fable-5-2',
        'claude-mythos-5-2',
    ])('rejects a forced tool choice on %s', (model) => {
        expect(supportsClaudeForcedToolChoice(model)).toBe(false);
    });

    it.each([
        'claude-haiku-5-5',
        'claude-haiku-6',
        'claude-opus-5',
        'claude-sonnet-5',
        'claude-sonnet-5-20260901',
        'claude-opus-4-8',
        'claude-sonnet-4-6',
        'claude-fable-5',
        'global.anthropic.claude-fable-5',
        'claude-mythos-5',
        'eu.anthropic.claude-haiku-5-5-20261001-v1:0',
        'anthropic.claude-opus-4-8-v1:0',
        'claude-3-7-sonnet-20250219',
        'gpt-5',
    ])('accepts a forced tool choice on %s', (model) => {
        expect(supportsClaudeForcedToolChoice(model)).toBe(true);
    });
});

describe('Claude fast mode', () => {
    it.each([
        ['claude-opus-5', 'research_preview'],
        ['claude-opus-5-1', 'research_preview'],
        ['claude-opus-5-5', 'available'],
        ['claude-opus-6', 'available'],
        ['claude-fable-5-2', 'available'],
        ['claude-mythos-5-2', 'available'],
        ['claude-fable-5-3', 'available'],
        ['claude-fable-6', 'available'],
        // Fast mode on Opus 4.8 is removed on 2026-11-30.
        ['claude-opus-4-8', undefined],
        ['claude-opus-4-7', undefined],
        ['claude-sonnet-5-5', undefined],
        ['claude-haiku-5-5', undefined],
        ['claude-fable-5', undefined],
        ['claude-fable-5-1', undefined],
        ['claude-mythos-5-1', undefined],
        ['claude-mythos-preview', undefined],
        ['claude-3-7-sonnet-20250219', undefined],
        ['my-deployment', undefined],
        ['gpt-5', undefined],
    ] as const)('classifies %s as %s', (model, status) => {
        expect(getClaudeFastModeStatus(model)).toBe(status);
        expect(supportsClaudeFastMode(model)).toBe(status !== undefined);
    });

    // Every family and version from Claude 4.0 to 6.9, oldest first.
    const generations = (['opus', 'sonnet', 'haiku', 'fable', 'mythos'] as const).map((variant) =>
        [4, 5, 6].flatMap((major) =>
            Array.from({ length: 10 }, (_, minor) => ({
                bare: `claude-${variant}-${major}${minor ? `-${minor}` : ''}`,
                dotted: `claude-${variant}-${major}.${minor}`,
            })),
        ),
    );

    it('classifies every provider form of a model ID like the bare ID', () => {
        for (const { bare, dotted } of generations.flat()) {
            const status = getClaudeFastModeStatus(bare);
            for (const id of [
                `anthropic.${bare}`,
                `global.anthropic.${bare}-v1:0`,
                `arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.${bare}`,
                `locations/global/publishers/anthropic/models/${bare}@20261109`,
                `${bare}-20261109`,
                `${bare}-fast`,
                `anthropic/${dotted}`,
            ]) {
                expect(getClaudeFastModeStatus(id), id).toBe(status);
            }
        }
    });

    it('never withdraws fast mode from a later generation of a family', () => {
        const rank = (model: string) => ['research_preview', 'available'].indexOf(getClaudeFastModeStatus(model) ?? '');
        for (const family of generations) {
            for (let i = 1; i < family.length; i++) {
                expect(rank(family[i].bare), family[i].bare).toBeGreaterThanOrEqual(rank(family[i - 1].bare));
            }
        }
    });
});

describe('Claude fast mode on Vertex AI', () => {
    it.each([
        ['claude-fable-5-2', true],
        ['claude-mythos-5-2', true],
        ['claude-fable-5-3', true],
        ['claude-mythos-6', true],
        ['locations/global/publishers/anthropic/models/claude-fable-5-2@20261109', true],
        ['claude-fable-5-1', false],
        ['claude-mythos-5', false],
        ['claude-opus-5-6', true],
        ['claude-opus-5-6@20261221', true],
        ['claude-opus-5-7', true],
        ['claude-opus-6', true],
        ['locations/global/publishers/anthropic/models/claude-opus-5-6', true],
        ['claude-opus-5-5', false],
        ['claude-opus-5', false],
        ['claude-sonnet-5-5', false],
        ['claude-sonnet-5-6', false],
        ['gemini-3-pro', false],
    ] as const)('classifies %s as %s', (model, supported) => {
        expect(supportsVertexAIClaudeFastMode(model)).toBe(supported);
    });
});

describe('Gemini Omni versions', () => {
    it.each([
        ['gemini-omni-flash-preview', { major: 1, minor: 0 }],
        ['gemini-omni-1.1-flash-preview', { major: 1, minor: 1 }],
        ['locations/global/publishers/google/models/gemini-omni-1.2-flash', { major: 1, minor: 2 }],
        ['gemini-omni-1.3-flash', { major: 1, minor: 3 }],
        ['gemini-omni-2-flash', { major: 2, minor: 0 }],
        ['gemini-3.5-flash', undefined],
        ['gemini-omnia-flash', undefined],
    ])('%s -> %o', (model, expected) => {
        expect(getGeminiOmniVersion(model)).toEqual(expected);
        expect(isGeminiOmniVideoModel(model)).toBe(expected !== undefined);
    });

    it('compares versions so later releases inherit the latest behavior', () => {
        expect(isGeminiOmniVersionGte('gemini-omni-1.2-flash', 1, 2)).toBe(true);
        expect(isGeminiOmniVersionGte('gemini-omni-2-flash', 1, 2)).toBe(true);
        expect(isGeminiOmniVersionGte('gemini-omni-1.1-flash-preview', 1, 2)).toBe(false);
        expect(isGeminiOmniVersionGte('gemini-omni-flash-preview', 1, 1)).toBe(false);
        expect(isGeminiOmniVersionGte('gemini-3.5-flash', 1, 0)).toBe(false);
    });
});

describe('Gemini tiers without a version', () => {
    it.each([
        ['gemini-helium', '4'],
        ['locations/global/publishers/google/models/gemini-helium', '4'],
        ['google/gemini-helium:batch', '4'],
        ['publishers/google/models/gemini-helium', '4'],
        ['gemini-helium-preview', '4'],
        ['gemini-4-helium', '4'],
        ['~google/gemini-hydrogen-latest', '4'],
        ['gemini-4.5-hydrogen-preview', '4.5'],
        ['gemini-5-helium', '5'],
        ['gemini-heliumx', undefined],
        ['gemini-pro', undefined],
        ['gemini-flash-latest', undefined],
        ['gemini-embedding-2', undefined],
        ['gemini-decision-2', undefined],
        ['gemini-live-1', undefined],
        ['gemini-nano-banana-3', undefined],
        ['gemini-omni-1.2-flash', undefined],
    ])('%s -> %s', (model, expected) => {
        expect(getGeminiModelVersion(model)).toBe(expected);
    });
});

describe('Gemini XHIGH thinking', () => {
    it.each([
        ['gemini-4-hydrogen', true],
        ['publishers/google/models/gemini-4-hydrogen', true],
        ['google/gemini-4-hydrogen:batch', true],
        ['gemini-4.5-hydrogen-preview', true],
        ['gemini-4-neon', true],
        ['publishers/google/models/gemini-4-neon', true],
        ['google/gemini-4-neon:batch', true],
        ['gemini-helium', true],
        ['google/gemini-helium:batch', true],
        ['~google/gemini-helium-latest', true],
        ['gemini-5-helium', true],
        ['publishers/google/models/gemini-helium', true],
        ['gemini-helium-preview', true],
        ['gemini-4-helium', true],
        ['gemini-4-argon', false],
        ['gemini-4-carbon', false],
        ['gemini-4-flash', false],
        ['gemini-4-hydrogenx', false],
        ['gemini-4-neonx', false],
        ['gemini-heliumx', false],
        ['gemini-helium2', false],
        ['gemini-embedding-helium', false],
    ])('%s -> %s', (model, expected) => {
        expect(supportsGeminiXHighThinking(model)).toBe(expected);
    });
});

describe('Gemini long decode', () => {
    it.each([
        ['gemini-4-argon', true],
        ['gemini-4-argon-cyber-permissive', true],
        ['gemini-helium', true],
        ['gemini-4-flash', true],
        ['locations/global/publishers/google/models/gemini-5-pro', true],
        ['gemini-3.8-flash', false],
        ['gemini-4-flash-image', false],
        ['gemini-4-flash-tts', false],
        ['gemini-4-flash-live', false],
        ['gemini-4-flash-native-audio', false],
        ['gemini-4-flash-transcribe', false],
        ['gemini-4-robotics', false],
        ['gemini-embedding-4', false],
    ])('classifies %s', (model, expected) => {
        expect(isGeminiLongDecodeModel(model)).toBe(expected);
    });
});

describe('Qwen model version parsing', () => {
    it.each([
        ['Qwen/Qwen3.5-9B', 3, 5, true],
        ['qwen3.8-flash', 3, 8, true],
        ['Qwen/Qwen4-Plus', 3, 8, true],
        ['Qwen/Qwen3.7-Max', 3, 8, false],
        // A dash starts the model size, not a minor version.
        ['Qwen/Qwen3-235B-A22B-Instruct-2507-tput', 3, 5, false],
        ['qwen/qwen3-32b', 3, 8, false],
        ['llama-3.3-70b', 3, 0, false],
    ] as const)('%s >= %d.%d is %s', (model, major, minor, expected) => {
        expect(isQwenVersionGte(model, major, minor)).toBe(expected);
    });
});

describe('Amazon Ergo detection', () => {
    it.each([
        ['amazon.ergo-1.0', true],
        ['global.amazon.ergo-1.0', true],
        ['us.amazon.ergo-1.0', true],
        ['arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0', true],
        ['arn:aws:bedrock:us-east-1::foundation-model/amazon.ergo-1.0', true],
        ['amazon/ergo-1.0', true],
        ['amazon/ergo-1.0:tee', true],
        ['ergo-1.0', true],
        ['amazon.ergo-2.0', true],
        ['amazon.nova-pro-v1:0', false],
        ['ergonomic-7b', false],
        ['vergo-1.0', false],
        ['my-ergo-1.0', false],
    ] as const)('%s -> %s', (model, expected) => {
        expect(isAmazonErgoModel(model)).toBe(expected);
    });
});
