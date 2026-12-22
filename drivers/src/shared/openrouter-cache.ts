import type { ExecutionOptions } from '@llumiverse/core';

/** OpenRouter's documented maximum length for `session_id` sticky routing keys. */
export const OPENROUTER_SESSION_ID_MAX_LENGTH = 256;

export interface OpenRouterCacheControl {
    type: 'ephemeral';
    ttl?: '5m' | '1h';
}

type OpenRouterCacheModelOptions = {
    cache_enabled?: boolean;
    cache_ttl?: string;
    prompt_cache_key?: string;
};

/** Whether `endpoint` points to OpenRouter (`openrouter.ai` or a subdomain such as `eu.openrouter.ai`). */
export function isOpenRouterEndpoint(endpoint: string | undefined): boolean {
    if (!endpoint) return false;
    try {
        const hostname = new URL(endpoint).hostname.toLowerCase();
        return hostname === 'openrouter.ai' || hostname.endsWith('.openrouter.ai');
    } catch {
        return false;
    }
}

/** Whether `model` is an Anthropic Claude model ID on OpenRouter (e.g. `anthropic/claude-sonnet-4.6`). */
export function isOpenRouterAnthropicModel(model: string): boolean {
    return model.trim().toLowerCase().startsWith('anthropic/claude');
}

/** Resolve the prompt cache key supplied at the top level or via legacy `model_options.prompt_cache_key`. */
export function resolveOpenRouterPromptCacheKey(
    options: Pick<ExecutionOptions, 'prompt_cache_key' | 'model_options'>,
): string | undefined {
    const modelOptions = options.model_options as OpenRouterCacheModelOptions | undefined;
    const raw = options.prompt_cache_key ?? modelOptions?.prompt_cache_key;
    if (typeof raw !== 'string') return undefined;
    const trimmed = raw.trim();
    return trimmed.length > 0 ? trimmed : undefined;
}

/** Resolve OpenRouter's `session_id` sticky routing key from the execution's prompt cache key. */
export function resolveOpenRouterSessionId(
    options: Pick<ExecutionOptions, 'prompt_cache_key' | 'model_options'>,
): string | undefined {
    const key = resolveOpenRouterPromptCacheKey(options);
    if (!key) return undefined;
    return key.length > OPENROUTER_SESSION_ID_MAX_LENGTH ? key.slice(0, OPENROUTER_SESSION_ID_MAX_LENGTH) : key;
}

/**
 * Whether to attach top-level `cache_control: { type: 'ephemeral' }` on an OpenRouter request.
 *
 * Explicit `model_options.cache_enabled` (`true` / `false`) always wins. Otherwise, Anthropic Claude models on
 * OpenRouter require top-level `cache_control` to activate prompt caching (0% -> ~90%+ cache hit on multi-turn
 * conversations), so it auto-enables whenever a `prompt_cache_key` is supplied.
 */
export function shouldEnableOpenRouterCacheControl(
    model: string,
    options: Pick<ExecutionOptions, 'prompt_cache_key' | 'model_options'>,
): boolean {
    const modelOptions = options.model_options as OpenRouterCacheModelOptions | undefined;
    if (modelOptions?.cache_enabled === true) return true;
    if (modelOptions?.cache_enabled === false) return false;
    return resolveOpenRouterPromptCacheKey(options) !== undefined && isOpenRouterAnthropicModel(model);
}

/** Build the OpenRouter top-level `cache_control` directive when caching is active for this request. */
export function toOpenRouterCacheControl(
    model: string,
    options: Pick<ExecutionOptions, 'prompt_cache_key' | 'model_options'>,
): OpenRouterCacheControl | undefined {
    if (!shouldEnableOpenRouterCacheControl(model, options)) return undefined;
    const modelOptions = options.model_options as OpenRouterCacheModelOptions | undefined;
    const ttl = modelOptions?.cache_ttl;
    if (ttl === '5m' || ttl === '1h') {
        return { type: 'ephemeral', ttl };
    }
    return { type: 'ephemeral' };
}
