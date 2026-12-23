import type { Logger } from '@llumiverse/core';
import { logModelRefusal, type RefusalLogContext } from './refusal-log.js';

/** Claude stop reasons that can end a response in the middle of its last content block. */
export const CLAUDE_CUT_OFF_STOP_REASONS = new Set([
    'max_tokens',
    'model_context_window_exceeded',
    'refusal',
    'schema_enforcement_failed',
]);

export function claudeFinishReason(reason: string | undefined): string | undefined {
    if (!reason) return undefined;
    switch (reason) {
        case 'end_turn':
            return 'stop';
        case 'max_tokens':
        case 'model_context_window_exceeded':
            return 'length';
        default:
            return reason;
    }
}

/** Preserve Claude's provider-native truncation cause after normalizing control flow to `length`. */
export function logClaudeTruncation(
    logger: Logger | undefined,
    reason: string | null | undefined,
    context: { provider: string; model: string },
): void {
    if (!logger) return;

    const details = {
        ...context,
        finish_reason: 'length',
        provider_finish_reason: reason,
    };
    if (reason === 'max_tokens') {
        logger.warn(details, '[Claude] Completion stopped at the output token limit');
    } else if (reason === 'model_context_window_exceeded') {
        logger.warn(details, '[Claude] Completion exceeded the model context window');
    }
}

/** Log a Claude `refusal` stop with the provider's `stop_details`. */
export function logClaudeRefusal(
    logger: Logger | undefined,
    reason: string | null | undefined,
    context: Pick<RefusalLogContext, 'provider' | 'model' | 'streaming' | 'response_id' | 'details'>,
): void {
    if (reason !== 'refusal') return;
    logModelRefusal(logger, { ...context, finish_reason: claudeFinishReason(reason), provider_finish_reason: reason });
}

/**
 * Log a Claude `schema_enforcement_failed` stop: output under structured outputs or strict tool use did not match its
 * schema, so the response's tool calls are discarded.
 */
export function logClaudeSchemaEnforcementFailure(
    logger: Logger | undefined,
    reason: string | null | undefined,
    context: { provider: string; model: string; streaming: boolean; response_id?: string },
): void {
    if (reason !== 'schema_enforcement_failed') return;
    logger?.warn(
        { ...context, finish_reason: reason },
        '[Claude] Output did not match its schema; the response and its tool calls are discarded',
    );
}
