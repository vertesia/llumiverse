import { detectConversationFormat } from './detect.js';
import { getFormatAdapter } from './formats.js';
import { extractContainer } from './helpers.js';
import type { ValidateConversationOptions, ValidationIssue, ValidationResult } from './types.js';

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
    const issues: ValidationIssue[] = [...adapter.validateItems(container.items)];
    const turns = adapter.parseTurns(container.items, 32);
    const allowPendingTail = options.allow_pending_tail_tool_calls ?? true;

    // Track tool calls waiting for results (FIFO queue per ID to support Gemini name-only IDs).
    const openCalls = new Map<string, number[]>();
    const lastTurnIndex = turns.length - 1;

    // The last turn before this one that is not a system message: a Claude tool change between a call and its result
    // takes no part in their pairing, since the driver moves it after the result on replay.
    let previousTurnIndex: number | undefined;
    for (const turn of turns) {
        if (turn.tool_results) {
            for (const tr of turn.tool_results) {
                const queue = openCalls.get(tr.call_id);
                const callTurnIndex = queue?.shift();
                if (callTurnIndex === undefined) {
                    issues.push({
                        code: 'ORPHANED_TOOL_RESULT',
                        message: `Tool result "${tr.call_id}" at turn ${turn.index} has no matching earlier tool call`,
                        turn_index: turn.index,
                        call_id: tr.call_id,
                    });
                    continue;
                }
                if (queue && queue.length === 0) openCalls.delete(tr.call_id);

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
                const queue = openCalls.get(tc.id) ?? [];
                queue.push(turn.index);
                openCalls.set(tc.id, queue);
            }
        }
        if (turn.role !== 'system') previousTurnIndex = turn.index;
    }

    for (const [callId, turnIndices] of openCalls.entries()) {
        for (const callTurnIndex of turnIndices) {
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
