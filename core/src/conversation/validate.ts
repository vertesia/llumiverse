import { detectConversationFormat } from './detect.js';
import { getFormatAdapter } from './formats.js';
import { extractContainer, type UnknownRecord } from './helpers.js';
import type {
    ConversationFormat,
    IndexedTurn,
    ValidateConversationOptions,
    ValidationIssue,
    ValidationResult,
} from './types.js';

/**
 * Validate provider replay invariants using pre-parsed turns to avoid redundant parsing
 * when the caller already indexed `items`.
 */
export function validateParsedConversation(
    format: ConversationFormat,
    items: UnknownRecord[],
    turns: readonly IndexedTurn[],
    allowPendingTail = true,
): ValidationResult {
    const adapter = getFormatAdapter(format);
    const issues: ValidationIssue[] = [...adapter.validateItems(items)];

    // Track tool calls waiting for results (FIFO per ID to support Gemini name-only IDs).
    // Store a bare turn index for the common unique-ID case to avoid per-call array allocations.
    const openCalls = new Map<string, number | number[]>();
    const lastTurnIndex = turns.length - 1;

    // The last turn before this one that is not a system message: a Claude tool change between a call and its result
    // takes no part in their pairing, since the driver moves it after the result on replay.
    let previousTurnIndex: number | undefined;
    for (const turn of turns) {
        if (turn.tool_results) {
            for (const tr of turn.tool_results) {
                const pending = openCalls.get(tr.call_id);
                let callTurnIndex: number | undefined;
                if (typeof pending === 'number') {
                    callTurnIndex = pending;
                    openCalls.delete(tr.call_id);
                } else if (pending !== undefined) {
                    callTurnIndex = pending.shift();
                    if (pending.length === 0) openCalls.delete(tr.call_id);
                }
                if (callTurnIndex === undefined) {
                    issues.push({
                        code: 'ORPHANED_TOOL_RESULT',
                        message: `Tool result "${tr.call_id}" at turn ${turn.index} has no matching earlier tool call`,
                        turn_index: turn.index,
                        call_id: tr.call_id,
                    });
                    continue;
                }

                // Anthropic and Bedrock Converse require tool results in the immediately following turn.
                if ((format === 'anthropic' || format === 'bedrock-converse') && previousTurnIndex !== callTurnIndex) {
                    issues.push({
                        code: 'ORPHANED_TOOL_RESULT',
                        message: `Tool result "${tr.call_id}" at turn ${turn.index} does not immediately follow tool call at turn ${callTurnIndex}`,
                        turn_index: turn.index,
                        call_id: tr.call_id,
                    });
                }
            }
        }

        if (turn.tool_calls) {
            for (const tc of turn.tool_calls) {
                const pending = openCalls.get(tc.id);
                if (pending === undefined) {
                    openCalls.set(tc.id, turn.index);
                } else if (typeof pending === 'number') {
                    openCalls.set(tc.id, [pending, turn.index]);
                } else {
                    pending.push(turn.index);
                }
            }
        }
        if (turn.role !== 'system') previousTurnIndex = turn.index;
    }

    for (const [callId, pending] of openCalls.entries()) {
        if (typeof pending === 'number') {
            if (allowPendingTail && pending === lastTurnIndex) continue;
            issues.push({
                code: 'UNANSWERED_TOOL_CALL',
                message: `Tool call "${callId}" at turn ${pending} has no matching tool result`,
                turn_index: pending,
                call_id: callId,
            });
            continue;
        }
        for (const callTurnIndex of pending) {
            if (allowPendingTail && callTurnIndex === lastTurnIndex) {
                continue;
            }
            issues.push({
                code: 'UNANSWERED_TOOL_CALL',
                message: `Tool call "${callId}" at turn ${callTurnIndex} has no matching tool result`,
                turn_index: callTurnIndex,
                call_id: callId,
            });
        }
    }

    return {
        valid: issues.length === 0,
        format,
        issues,
    };
}

/**
 * Validate provider replay invariants for a native conversation JSON:
 * - tool call / tool result pairing (optional pending tail tool calls)
 * - provider-specific alternation, non-empty content, and reasoning/thinking structure
 */
export function validateConversation(
    conversation: unknown,
    options: ValidateConversationOptions = {},
): ValidationResult {
    const format = options.format ?? detectConversationFormat(conversation, options.hint).format;
    if (format === 'unknown') {
        return {
            valid: false,
            format: 'unknown',
            issues: [
                {
                    code: 'UNKNOWN_FORMAT',
                    message: 'Could not determine conversation format.',
                },
            ],
        };
    }

    const container = extractContainer(conversation);
    if (!container) {
        return {
            valid: false,
            format,
            issues: [
                {
                    code: 'INVALID_STRUCTURE',
                    message: 'Conversation does not contain a valid message/item array.',
                },
            ],
        };
    }

    const adapter = getFormatAdapter(format);
    const turns = adapter.parseTurns(container.items, 0);
    return validateParsedConversation(format, container.items, turns, options.allow_pending_tail_tool_calls ?? true);
}
