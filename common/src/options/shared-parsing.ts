/**
 * Shared Claude option builders used by multiple providers (Bedrock, VertexAI, …).
 *
 * Centralising these helpers means a single edit propagates to all drivers, and
 * the per-provider files stay focused on provider-specific concerns (base options,
 * max-tokens limits for non-Claude models, etc.).
 */

import { type ModelOptionInfoItem, OptionType } from '../types.js';
import { getMaxOutputTokens } from './context-windows.js';
import {
    getAvailableEffortLevels,
    getClaudeFastModeStatus,
    isClaudeVersionGTE,
    parseClaudeVersion,
    requiresAdaptiveThinkingOnly,
} from './version-parsing.js';

// ============================================================================
// Max tokens
// ============================================================================

/**
 * Canonical max output-tokens limit for Claude models, shared by all providers.
 *
 * - Claude 3.7:   128 K (all providers support extended output)
 * - Claude Opus 4.7+: 128 K
 * - All others:   delegated to {@link getMaxOutputTokens}
 */
export function getClaudeMaxTokensLimit(model: string): number {
    const claude = parseClaudeVersion(model);
    if (claude?.major === 3 && claude.minor === 7) return 128000;
    if (isClaudeVersionGTE(model, 4, 7)) return 128000;
    // Every Claude generation has a numeric canonical limit; unknown dedicated Gemini APIs do not.
    return getMaxOutputTokens(model) as number;
}

// ============================================================================
// Cache options
// ============================================================================

/** cache_enabled toggle — identical across providers. */
export function buildClaudeCacheOptions(): ModelOptionInfoItem[] {
    return [
        {
            name: 'cache_enabled',
            type: OptionType.boolean,
            default: false,
            description:
                'Enable prompt caching. Injects cache breakpoints at the system prompt, tools, and conversation pivot.',
        },
    ];
}

/**
 * native_compaction toggle — for the providers whose drivers implement on-demand compaction. The option is read by the
 * application that compacts conversations (an agent checkpoint, for example), which then requests `compact_conversation`.
 */
export function buildNativeCompactionOption(): ModelOptionInfoItem[] {
    return [
        {
            name: 'native_compaction',
            type: OptionType.boolean,
            default: false,
            description:
                "Compact long conversations with the provider's own server-side compaction instead of a summary " +
                'written by the model. Applications that compact conversations, such as agent checkpoints, read it.',
        },
    ];
}

/**
 * cache_ttl selector — only shown when caching is enabled.
 * Pass `option?.cache_enabled` from the current saved options.
 */
export function buildClaudeCacheTtlOptions(cacheEnabled?: boolean): ModelOptionInfoItem[] {
    if (!cacheEnabled) return [];
    return [
        {
            name: 'cache_ttl',
            type: OptionType.enum,
            enum: { '5 minutes (default)': '5m', '1 hour': '1h' },
            default: '5m',
            description: "TTL for cache breakpoints. '1h' requires extended caching to be enabled on your account.",
        },
    ];
}

/** Fast mode selector, for the Claude API models that support it. */
export function buildClaudeSpeedOption(model: string): ModelOptionInfoItem[] {
    const status = getClaudeFastModeStatus(model);
    if (!status) return [];
    const description = 'Fast mode generates output faster at premium pricing.';
    return [
        {
            name: 'speed',
            type: OptionType.enum,
            enum: { Standard: 'standard', Fast: 'fast' },
            default: 'standard',
            description:
                status === 'research_preview'
                    ? `${description} It is a research preview on this model and requires fast mode access.`
                    : description,
        },
    ];
}

// ============================================================================
// Effort option
// ============================================================================

/**
 * Effort selector — shown only for models that support it (Opus 4.5+, Sonnet 4.6+, all 4.7+).
 * Returns an empty array for unsupported models.
 */
export function buildClaudeEffortOptions(model: string): ModelOptionInfoItem[] {
    const effortLevels = getAvailableEffortLevels(model);
    if (!effortLevels) return [];
    return [
        {
            name: 'effort',
            type: OptionType.enum,
            enum: effortLevels,
            description:
                'Controls how many tokens Claude uses when responding. Lower effort trades thoroughness for speed and cost savings.',
        },
    ];
}

/**
 * Thinking mode selector for Sonnet 5.5, the only model that accepts `between_tools` thinking. Sonnet 5.6 rejects it
 * with a 400 at every effort level (https://platform.claude.com/docs/en/models/sonnet-5-6/whats-new-sonnet-5-6), so
 * later Sonnet generations follow 5.6 and do not offer it.
 */
export function buildClaudeThinkingModeOption(model: string): ModelOptionInfoItem[] {
    const version = parseClaudeVersion(model);
    if (version?.variant !== 'sonnet' || version.major !== 5 || version.minor !== 5) return [];
    return [
        {
            name: 'thinking_mode',
            type: OptionType.enum,
            enum: { 'Adaptive (default)': 'adaptive', 'Between tools': 'between_tools' },
            description:
                'Between tools skips up-front thinking and requires low, medium, or high effort. ' +
                'Keep effort fixed during the conversation. Include thoughts controls visibility only.',
        },
    ];
}

// ============================================================================
// Thinking / reasoning options
// ============================================================================

/**
 * Thinking budget option — shown for Claude models that still accept extended thinking.
 * Setting this enables extended thinking with the given token budget.
 *
 * Dual-mode 4.6 models retain the legacy budget control for compatibility.
 * Models at 4.7+ use adaptive thinking only and do not expose a budget.
 */
export function buildClaudeThinkingBudgetOption(model: string): ModelOptionInfoItem[] {
    if (!isClaudeVersionGTE(model, 3, 7) || requiresAdaptiveThinkingOnly(model)) return [];
    return [
        {
            name: 'thinking_budget_tokens',
            type: OptionType.numeric,
            min: 1024,
            integer: true,
            step: 1024,
            description: 'Token budget for extended thinking. Enables thinking when set.',
        },
    ];
}

/**
 * include_thoughts display toggle — shown for all Claude thinking-capable models.
 * Controls whether thinking content is returned in the response.
 * This does not enable thinking; set thinking_budget_tokens (extended) or effort (adaptive).
 *
 * Returns an empty array for models with no thinking support.
 */
export function buildClaudeIncludeThoughtsOption(model: string): ModelOptionInfoItem[] {
    if (!isClaudeVersionGTE(model, 3, 7)) return [];
    return [
        {
            name: 'include_thoughts',
            type: OptionType.boolean,
            default: true,
            description: "Include the model's thinking content in the response.",
        },
    ];
}

/**
 * @deprecated Use buildClaudeThinkingBudgetOption and buildClaudeIncludeThoughtsOption separately.
 * Kept for backwards compatibility — delegates to the two new helpers.
 */
export function buildClaudeThinkingOptions(model: string): ModelOptionInfoItem[] {
    return [...buildClaudeThinkingBudgetOption(model), ...buildClaudeIncludeThoughtsOption(model)];
}
