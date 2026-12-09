import { detectConversationFormat } from './detect.js';
import { getFormatAdapter } from './formats.js';
import { extractContainer } from './helpers.js';
import {
    ConversationEditError,
    type ConversationFormat,
    type ConversationFormatHint,
    type ConversationIndex,
    type HeavyItemSummary,
    type IndexedTurn,
    type InspectConversationOptions,
} from './types.js';

export function resolveFormatOrThrow(
    conversation: unknown,
    explicitFormat?: ConversationFormat,
    hint?: ConversationFormatHint,
): ConversationFormat {
    if (explicitFormat) return explicitFormat;
    const detected = detectConversationFormat(conversation, hint);
    if (detected.format === 'unknown') {
        throw new ConversationEditError(
            'UNKNOWN_FORMAT',
            `Could not determine conversation format${
                detected.candidates?.length ? ` (candidates: ${detected.candidates.join(', ')})` : ''
            }. Pass an explicit format or provider/model hint.`,
            { candidates: detected.candidates },
        );
    }
    return detected.format;
}

/**
 * Attach tool names from earlier `tool_calls` onto `tool_results` that only carry a `call_id`
 * (e.g. Anthropic, Bedrock Converse, OpenAI Responses).
 */
export function enrichToolResultNames(turns: IndexedTurn[]): void {
    const callNames = new Map<string, string>();
    for (const turn of turns) {
        if (turn.tool_calls) {
            for (const tc of turn.tool_calls) {
                callNames.set(tc.id, tc.name);
            }
        }
        if (turn.tool_results) {
            for (const tr of turn.tool_results) {
                if (!tr.name && tr.call_id) {
                    const resolved = callNames.get(tr.call_id);
                    if (resolved) tr.name = resolved;
                }
            }
        }
    }
}

/**
 * Inspect a native conversation JSON and return a compact index of turns,
 * tool exchanges, token estimates, and heaviest context consumers.
 */
export function inspectConversation(
    conversation: unknown,
    options: InspectConversationOptions = {},
): ConversationIndex {
    const format = resolveFormatOrThrow(conversation, options.format, options.hint);
    const container = extractContainer(conversation);
    if (!container) {
        throw new ConversationEditError('UNKNOWN_FORMAT', 'Conversation is not a supported container.');
    }

    const previewChars = options.preview_chars ?? 160;
    const topK = options.top_k_heaviest ?? 5;
    const adapter = getFormatAdapter(format);
    const allTurns = adapter.parseTurns(container.items, previewChars);
    enrichToolResultNames(allTurns);

    let approxTotalTokens = 0;
    let toolCallCount = 0;
    let toolResultCount = 0;
    let mediaBlockCount = 0;
    let thinkingBlockCount = 0;
    const heavyCandidates: HeavyItemSummary[] = [];

    for (const turn of allTurns) {
        approxTotalTokens += turn.approx_tokens;
        toolCallCount += turn.tool_calls?.length ?? 0;
        toolResultCount += turn.tool_results?.length ?? 0;
        mediaBlockCount += turn.media_count;
        if (turn.has_thinking) thinkingBlockCount++;

        const hasToolResults = Boolean(turn.tool_results && turn.tool_results.length > 0);
        const hasToolCalls = Boolean(turn.tool_calls && turn.tool_calls.length > 0);
        if (hasToolResults && turn.tool_results) {
            for (const tr of turn.tool_results) {
                heavyCandidates.push({
                    turn_index: turn.index,
                    kind: 'tool_result',
                    call_id: tr.call_id,
                    ...(tr.name ? { tool_name: tr.name } : {}),
                    role: turn.role,
                    approx_tokens: tr.approx_tokens,
                    chars: tr.chars,
                    preview: tr.preview,
                });
            }
        }
        if (hasToolCalls && turn.tool_calls) {
            let toolCallTokens = 0;
            for (const tc of turn.tool_calls) {
                toolCallTokens += tc.approx_tokens;
                heavyCandidates.push({
                    turn_index: turn.index,
                    kind: 'tool_call',
                    call_id: tc.id,
                    tool_name: tc.name,
                    role: turn.role,
                    approx_tokens: tc.approx_tokens,
                    chars: tc.approx_tokens * 4,
                    preview: `[tool_call: ${tc.name}]`,
                });
            }
            // Also keep the whole turn as a candidate if non-tool-call text/thinking/media is substantial.
            const residualTokens = turn.approx_tokens - toolCallTokens;
            if (!hasToolResults && turn.role !== 'system' && residualTokens >= 500) {
                heavyCandidates.push({
                    turn_index: turn.index,
                    kind: turn.media_count > 0 ? 'media' : 'turn',
                    role: turn.role,
                    approx_tokens: turn.approx_tokens,
                    chars: turn.chars,
                    preview: turn.preview,
                });
            }
        } else if (!hasToolResults && turn.role !== 'system') {
            heavyCandidates.push({
                turn_index: turn.index,
                kind: turn.media_count > 0 ? 'media' : 'turn',
                role: turn.role,
                approx_tokens: turn.approx_tokens,
                chars: turn.chars,
                preview: turn.preview,
            });
        }
    }

    heavyCandidates.sort((a, b) => b.approx_tokens - a.approx_tokens || a.turn_index - b.turn_index);
    const heaviestItems = topK > 0 ? heavyCandidates.slice(0, topK) : [];

    const from = options.from ?? 0;
    const to = options.to ?? allTurns.length - 1;
    const minTokens = options.min_tokens ?? 0;
    const filteredTurns = allTurns.filter(
        (turn) => turn.index >= from && turn.index <= to && turn.approx_tokens >= minTokens,
    );

    return {
        format,
        turn_count: allTurns.length,
        approx_total_tokens: approxTotalTokens,
        tool_call_count: toolCallCount,
        tool_result_count: toolResultCount,
        media_block_count: mediaBlockCount,
        thinking_block_count: thinkingBlockCount,
        turns: filteredTurns,
        heaviest_items: heaviestItems,
    };
}

/**
 * Find the earliest turn index containing an unanswered tool call (the currently in-flight turn).
 * Returns `undefined` if every tool call has a matching tool result.
 */
export function findInFlightTurnIndex(
    conversation: unknown,
    options: { format?: ConversationFormat; hint?: ConversationFormatHint } = {},
): number | undefined {
    const index = inspectConversation(conversation, {
        format: options.format,
        hint: options.hint,
        top_k_heaviest: 0,
        preview_chars: 16,
    });
    // Track unanswered tool calls in order (handles both unique IDs and Gemini name-only pairing).
    const pendingCounts = new Map<string, number[]>();
    for (const turn of index.turns) {
        if (turn.tool_calls) {
            for (const tc of turn.tool_calls) {
                const list = pendingCounts.get(tc.id) ?? [];
                list.push(turn.index);
                pendingCounts.set(tc.id, list);
            }
        }
        if (turn.tool_results) {
            for (const tr of turn.tool_results) {
                const list = pendingCounts.get(tr.call_id);
                if (list && list.length > 0) {
                    list.shift();
                    if (list.length === 0) pendingCounts.delete(tr.call_id);
                }
            }
        }
    }

    let earliest: number | undefined;
    for (const turnIndices of pendingCounts.values()) {
        for (const turnIdx of turnIndices) {
            if (earliest === undefined || turnIdx < earliest) {
                earliest = turnIdx;
            }
        }
    }
    return earliest;
}
