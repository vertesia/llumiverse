import type { z } from 'zod';
import type { AnthropicClaudeOptionsSchema } from '../schemas/model-options.js';
import { type ModelOptions, type ModelOptionsInfo, OptionType, Providers, SharedOptions } from '../types.js';
import { textOptionsFallback } from './fallback.js';
import {
    buildClaudeCacheOptions,
    buildClaudeCacheTtlOptions,
    buildClaudeEffortOptions,
    buildClaudeIncludeThoughtsOption,
    buildClaudeSpeedOption,
    buildClaudeThinkingBudgetOption,
    buildClaudeThinkingModeOption,
    buildNativeCompactionOption,
    getClaudeMaxTokensLimit,
} from './shared-parsing.js';
import { hasSamplingParameterRestriction } from './version-parsing.js';

export type AnthropicClaudeOptions = z.infer<typeof AnthropicClaudeOptionsSchema>;

/**
 * Claude options on the Messages API, for the platforms that serve it with this option surface. `provider` selects
 * what differs between them: of these platforms only the Claude API takes the `speed` field (Vertex AI builds its own
 * Claude options). Microsoft Foundry serves fast mode as a separate `-fast` model and rejects the field, and Amazon
 * Bedrock has no fast mode.
 */
export function getAnthropicOptions(
    model: string,
    option?: ModelOptions,
    provider: Providers = Providers.anthropic,
): ModelOptionsInfo {
    const max_tokens_limit = getClaudeMaxTokensLimit(model);
    const excludeOptions = ['max_tokens', 'presence_penalty', 'frequency_penalty', 'include_thoughts'];
    let commonOptions = textOptionsFallback.options.filter((o) => !excludeOptions.includes(o.name));

    const hasSamplingRestriction = hasSamplingParameterRestriction(model);
    if (hasSamplingRestriction) {
        commonOptions = commonOptions.filter(
            (o) => o.name !== SharedOptions.temperature && o.name !== SharedOptions.top_p && o.name !== 'top_k',
        );
    }

    return {
        _option_id: 'anthropic-claude',
        options: [
            {
                name: SharedOptions.max_tokens,
                type: OptionType.numeric,
                min: 1,
                max: max_tokens_limit,
                integer: true,
                step: 200,
                description: 'The maximum number of tokens to generate',
            },
            ...commonOptions,
            ...buildClaudeEffortOptions(model),
            ...buildClaudeThinkingBudgetOption(model),
            ...buildClaudeThinkingModeOption(model),
            ...buildClaudeIncludeThoughtsOption(model),
            ...buildClaudeCacheOptions(),
            ...buildClaudeCacheTtlOptions((option as unknown as AnthropicClaudeOptions)?.cache_enabled),
            ...buildNativeCompactionOption(),
            ...(provider === Providers.anthropic ? buildClaudeSpeedOption(model) : []),
        ],
    };
}
