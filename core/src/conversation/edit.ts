import { getFormatAdapter, type RawIndexRange } from './formats.js';
import {
    estimateSerializedChars,
    estimateTokensFromChars,
    extractContainer,
    rebuildContainer,
    type UnknownRecord,
} from './helpers.js';
import { resolveFormatOrThrow } from './inspect.js';
import {
    type AppliedEditSummary,
    ConversationEditError,
    type ConversationEditOp,
    type EditConversationOptions,
    type EditConversationResult,
    type IndexedTurn,
    type SplitToolPairPolicy,
} from './types.js';
import { validateParsedConversation } from './validate.js';

interface ToolPairLinks {
    /** For each turn index, every other turn index coupled to it via tool_call <-> tool_result. */
    coupledTurns: Map<number, Set<number>>;
    /** Map from call_id to turn indices holding matching tool_calls. */
    callTurnsByCallId: Map<string, number[]>;
    /** Map from call_id to turn indices holding matching tool_results. */
    resultTurnsByCallId: Map<string, number[]>;
}

function buildToolPairLinks(turns: IndexedTurn[], needsCoupling: boolean): ToolPairLinks {
    const coupledTurns = new Map<number, Set<number>>();
    const callTurnsByCallId = new Map<string, number[]>();
    const resultTurnsByCallId = new Map<string, number[]>();
    const openCalls = needsCoupling ? new Map<string, number | number[]>() : undefined;

    const link = (a: number, b: number): void => {
        if (a === b) return;
        let setA = coupledTurns.get(a);
        if (!setA) {
            setA = new Set();
            coupledTurns.set(a, setA);
        }
        setA.add(b);
        let setB = coupledTurns.get(b);
        if (!setB) {
            setB = new Set();
            coupledTurns.set(b, setB);
        }
        setB.add(a);
    };

    for (const turn of turns) {
        if (turn.tool_results) {
            for (const tr of turn.tool_results) {
                let resList = resultTurnsByCallId.get(tr.call_id);
                if (!resList) {
                    resList = [turn.index];
                    resultTurnsByCallId.set(tr.call_id, resList);
                } else {
                    resList.push(turn.index);
                }

                if (openCalls) {
                    const pending = openCalls.get(tr.call_id);
                    if (typeof pending === 'number') {
                        openCalls.delete(tr.call_id);
                        link(pending, turn.index);
                    } else if (pending !== undefined) {
                        const callTurnIdx = pending.shift();
                        if (callTurnIdx !== undefined) {
                            if (pending.length === 0) openCalls.delete(tr.call_id);
                            link(callTurnIdx, turn.index);
                        }
                    }
                }
            }
        }
        if (turn.tool_calls) {
            for (const tc of turn.tool_calls) {
                let callList = callTurnsByCallId.get(tc.id);
                if (!callList) {
                    callList = [turn.index];
                    callTurnsByCallId.set(tc.id, callList);
                } else {
                    callList.push(turn.index);
                }

                if (openCalls) {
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
        }
    }

    return { coupledTurns, callTurnsByCallId, resultTurnsByCallId };
}

function expandRangeForToolPairs(
    from: number,
    to: number,
    links: ToolPairLinks,
    policy: SplitToolPairPolicy,
): { from: number; to: number; expanded: boolean } {
    let curFrom = from;
    let curTo = to;
    let changed = true;

    while (changed) {
        changed = false;
        for (let idx = curFrom; idx <= curTo; idx++) {
            const partners = links.coupledTurns.get(idx);
            if (!partners) continue;
            for (const partner of partners) {
                if (partner < curFrom || partner > curTo) {
                    if (policy === 'reject') {
                        throw new ConversationEditError(
                            'SPLIT_TOOL_PAIR',
                            `Range [${from}..${to}] splits a tool call/result pair between turn ${idx} and turn ${partner}.`,
                            { from, to, turn: idx, coupled_turn: partner },
                        );
                    }
                    curFrom = Math.min(curFrom, partner);
                    curTo = Math.max(curTo, partner);
                    changed = true;
                }
            }
        }
    }

    return { from: curFrom, to: curTo, expanded: curFrom !== from || curTo !== to };
}

function assertValidRange(from: number, to: number, turnCount: number, opName: string): void {
    if (!Number.isInteger(from) || !Number.isInteger(to) || from < 0 || to < from || to >= turnCount) {
        throw new ConversationEditError(
            'INVALID_RANGE',
            `${opName} range [${from}..${to}] is out of bounds for conversation with ${turnCount} turns.`,
            { op: opName, from, to, turn_count: turnCount },
        );
    }
}

interface ResolvedSpanOp {
    op: 'drop_turns' | 'summarize_range';
    from: number;
    to: number;
    summary?: string;
    tokensBefore: number;
}

/**
 * Apply one or more safe, immutable edit operations directly to a native provider conversation JSON.
 *
 * All turn indices in `ops` refer to the initial pre-edit conversation index (so batching
 * multiple ops in a single call never suffers from index shifting). The input object is never
 * mutated; if any invariant or validation check fails, a `ConversationEditError` is thrown.
 */
export function editConversation(
    conversation: unknown,
    ops: ConversationEditOp[],
    options: EditConversationOptions = {},
): EditConversationResult {
    if (!Array.isArray(ops) || ops.length === 0) {
        throw new ConversationEditError('EMPTY_OPS', 'At least one edit operation is required.');
    }

    const format = resolveFormatOrThrow(conversation, options.format, options.hint);
    const container = extractContainer(conversation);
    if (!container) {
        throw new ConversationEditError('UNKNOWN_FORMAT', 'Conversation is not a supported container.');
    }

    const adapter = getFormatAdapter(format);
    const turns = adapter.parseTurns(container.items, 0);
    let tokensBeforeTotal = 0;
    for (const turn of turns) {
        tokensBeforeTotal += turn.approx_tokens;
    }

    const protectInitial = options.protect_initial_request ?? true;
    const protectedFromTurn = options.protected_from_turn;
    const initialUserTurn = turns.find((t) => t.role === 'user')?.index;

    const isTailProtected = (turnIdx: number): boolean =>
        protectedFromTurn !== undefined && turnIdx >= protectedFromTurn;

    // A system message stored inside Anthropic messages is a Claude tool change carrying tool definitions: dropping it
    // loses the tool, so it stays protected even when the initial request is not.
    const isToolChangeTurn = (turnIdx: number): boolean => format === 'anthropic' && turns[turnIdx]?.role === 'system';

    const isDropProtected = (turnIdx: number): boolean => {
        if (isTailProtected(turnIdx) || isToolChangeTurn(turnIdx)) return true;
        if (protectInitial) {
            if (turnIdx === initialUserTurn) return true;
            if (turns[turnIdx]?.role === 'system') return true;
        }
        return false;
    };

    const hasSpanOp = ops.some((o) => o.op === 'drop_turns' || o.op === 'summarize_range');
    const links = buildToolPairLinks(turns, hasSpanOp);
    const warnings: string[] = [];
    const applied: AppliedEditSummary[] = [];

    // Separate ops by phase so all turn indices remain anchored to the pre-edit snapshot.
    const replaceOps: Array<Extract<ConversationEditOp, { op: 'replace_tool_result' }>> = [];
    const replaceInputOps: Array<Extract<ConversationEditOp, { op: 'replace_tool_input' }>> = [];
    const stripMediaOps: Array<{ from: number; to: number }> = [];
    const stripThinkingOps: Array<{ from: number; to: number }> = [];
    const spanOps: ResolvedSpanOp[] = [];

    const maxEditableTurn =
        protectedFromTurn !== undefined ? Math.min(turns.length - 1, protectedFromTurn - 1) : turns.length - 1;

    for (const op of ops) {
        switch (op.op) {
            case 'replace_tool_result': {
                const resTurns = links.resultTurnsByCallId.get(op.call_id);
                if (!resTurns || resTurns.length === 0) {
                    throw new ConversationEditError(
                        'TOOL_CALL_NOT_FOUND',
                        `No tool result found for call_id "${op.call_id}".`,
                        { call_id: op.call_id },
                    );
                }
                for (const turnIdx of resTurns) {
                    if (isTailProtected(turnIdx)) {
                        throw new ConversationEditError(
                            'PROTECTED_TURN',
                            `Cannot edit tool result "${op.call_id}" in protected turn ${turnIdx}.`,
                            { call_id: op.call_id, turn_index: turnIdx, protected_from_turn: protectedFromTurn },
                        );
                    }
                }
                replaceOps.push(op);
                break;
            }
            case 'replace_tool_input': {
                const callTurns = links.callTurnsByCallId.get(op.call_id);
                if (!callTurns || callTurns.length === 0) {
                    throw new ConversationEditError(
                        'TOOL_CALL_NOT_FOUND',
                        `No tool call found for call_id "${op.call_id}".`,
                        { call_id: op.call_id },
                    );
                }
                for (const turnIdx of callTurns) {
                    if (isTailProtected(turnIdx)) {
                        throw new ConversationEditError(
                            'PROTECTED_TURN',
                            `Cannot edit tool input "${op.call_id}" in protected turn ${turnIdx}.`,
                            { call_id: op.call_id, turn_index: turnIdx, protected_from_turn: protectedFromTurn },
                        );
                    }
                }
                replaceInputOps.push(op);
                break;
            }
            case 'strip_media': {
                if (turns.length === 0) break;
                const from = op.from ?? 0;
                const to = op.to ?? maxEditableTurn;
                if (op.from === undefined && op.to === undefined && maxEditableTurn < 0) {
                    warnings.push('strip_media skipped: no editable turns before protected tail.');
                    break;
                }
                assertValidRange(from, to, turns.length, 'strip_media');
                for (let t = from; t <= to; t++) {
                    if (isTailProtected(t)) {
                        throw new ConversationEditError(
                            'PROTECTED_TURN',
                            `strip_media range [${from}..${to}] touches protected turn ${t}.`,
                            { from, to, turn_index: t, protected_from_turn: protectedFromTurn },
                        );
                    }
                }
                stripMediaOps.push({ from, to });
                break;
            }
            case 'strip_thinking': {
                if (turns.length === 0) break;
                const from = op.from ?? 0;
                const to = op.to ?? maxEditableTurn;
                if (op.from === undefined && op.to === undefined && maxEditableTurn < 0) {
                    warnings.push('strip_thinking skipped: no editable turns before protected tail.');
                    break;
                }
                assertValidRange(from, to, turns.length, 'strip_thinking');
                for (let t = from; t <= to; t++) {
                    if (isTailProtected(t)) {
                        throw new ConversationEditError(
                            'PROTECTED_TURN',
                            `strip_thinking range [${from}..${to}] touches protected turn ${t}.`,
                            { from, to, turn_index: t, protected_from_turn: protectedFromTurn },
                        );
                    }
                }
                stripThinkingOps.push({ from, to });
                break;
            }
            case 'drop_turns':
            case 'summarize_range': {
                assertValidRange(op.from, op.to, turns.length, op.op);
                const policy: SplitToolPairPolicy = op.on_split_tool_pair ?? 'expand';
                const resolved = expandRangeForToolPairs(op.from, op.to, links, policy);
                if (resolved.expanded) {
                    warnings.push(
                        `${op.op} [${op.from}..${op.to}] expanded to [${resolved.from}..${resolved.to}] to keep tool call/result pairs intact.`,
                    );
                }
                for (let t = resolved.from; t <= resolved.to; t++) {
                    if (isDropProtected(t)) {
                        const reason = isTailProtected(t)
                            ? `protected tail (turn >= ${protectedFromTurn})`
                            : isToolChangeTurn(t)
                              ? 'tool change message'
                              : t === initialUserTurn
                                ? 'initial user request (set protect_initial_request: false to override)'
                                : 'system message';
                        throw new ConversationEditError(
                            'PROTECTED_TURN',
                            `${op.op} [${resolved.from}..${resolved.to}] touches turn ${t}, which is protected (${reason}).`,
                            { op: op.op, from: resolved.from, to: resolved.to, turn_index: t },
                        );
                    }
                }
                let tokensBefore = 0;
                for (let t = resolved.from; t <= resolved.to; t++) {
                    tokensBefore += turns[t].approx_tokens;
                }
                spanOps.push({
                    op: op.op,
                    from: resolved.from,
                    to: resolved.to,
                    ...(op.op === 'summarize_range' ? { summary: op.summary } : {}),
                    tokensBefore,
                });
                break;
            }
        }
    }

    // Reject overlapping drop/summarize spans.
    const sortedSpans = [...spanOps].sort((a, b) => a.from - b.from);
    for (let i = 1; i < sortedSpans.length; i++) {
        if (sortedSpans[i].from <= sortedSpans[i - 1].to) {
            throw new ConversationEditError(
                'OVERLAPPING_EDITS',
                `Overlapping turn ranges [${sortedSpans[i - 1].from}..${sortedSpans[i - 1].to}] and [${sortedSpans[i].from}..${sortedSpans[i].to}].`,
                {
                    first: [sortedSpans[i - 1].from, sortedSpans[i - 1].to],
                    second: [sortedSpans[i].from, sortedSpans[i].to],
                },
            );
        }
    }

    // Copy-on-write item array — untouched items keep their references while every adapter
    // clones only the specific items and nested blocks/arrays it modifies.
    const clonedItems: UnknownRecord[] = container.items.slice();

    // Phase 1: replace_tool_result (in place, does not change indices).
    for (const op of replaceOps) {
        const resTurns = links.resultTurnsByCallId.get(op.call_id) ?? [];
        const beforeTokens = resTurns.reduce((sum, idx) => {
            const tr = turns[idx].tool_results?.find((r) => r.call_id === op.call_id);
            return sum + (tr?.approx_tokens ?? 0);
        }, 0);
        const rawRanges = collectRawRanges(turns, resTurns);
        const replaced = adapter.replaceToolResult(clonedItems, op.call_id, op.replacement, rawRanges);
        if (!replaced) {
            throw new ConversationEditError(
                'TOOL_CALL_NOT_FOUND',
                `Failed to locate native tool result for call_id "${op.call_id}".`,
                { call_id: op.call_id },
            );
        }
        const afterTokens = Math.ceil(op.replacement.length / 4);
        applied.push({
            op: 'replace_tool_result',
            description: `Replaced tool result ${op.call_id}`,
            affected_turns: resTurns,
            approx_tokens_delta: afterTokens - beforeTokens,
        });
    }

    // Phase 1b: replace_tool_input (in place, does not change indices).
    for (const op of replaceInputOps) {
        const callTurns = links.callTurnsByCallId.get(op.call_id) ?? [];
        const beforeTokens = callTurns.reduce((sum, idx) => {
            const tc = turns[idx].tool_calls?.find((c) => c.id === op.call_id);
            return sum + (tc?.approx_tokens ?? 0);
        }, 0);
        const rawRanges = collectRawRanges(turns, callTurns);
        const replaced = adapter.replaceToolInput(clonedItems, op.call_id, op.replacement, rawRanges);
        if (!replaced) {
            throw new ConversationEditError(
                'TOOL_CALL_NOT_FOUND',
                `Failed to locate native tool call for call_id "${op.call_id}".`,
                { call_id: op.call_id },
            );
        }
        const afterTokens = estimateTokensFromChars(estimateSerializedChars({ _compacted_input: op.replacement }));
        applied.push({
            op: 'replace_tool_input',
            description: `Replaced tool input ${op.call_id}`,
            affected_turns: callTurns,
            approx_tokens_delta: afterTokens - beforeTokens,
        });
    }

    // Phase 2: strip_media (in place, does not change indices).
    for (const op of stripMediaOps) {
        let totalRemoved = 0;
        let tokensDelta = 0;
        const affected: number[] = [];
        for (let t = op.from; t <= op.to; t++) {
            const [rawStart, rawEnd] = turns[t].raw_indices;
            let beforeChars = 0;
            for (let i = rawStart; i <= rawEnd; i++) {
                beforeChars += estimateSerializedChars(clonedItems[i]);
            }
            const removed = adapter.stripMedia(clonedItems, rawStart, rawEnd);
            if (removed > 0) {
                totalRemoved += removed;
                affected.push(t);
                let afterChars = 0;
                for (let i = rawStart; i <= rawEnd; i++) {
                    afterChars += estimateSerializedChars(clonedItems[i]);
                }
                tokensDelta += estimateTokensFromChars(afterChars) - estimateTokensFromChars(beforeChars);
            }
        }
        applied.push({
            op: 'strip_media',
            description: `Stripped ${totalRemoved} media block${totalRemoved === 1 ? '' : 's'} across turns ${op.from}..${op.to}`,
            affected_turns: affected,
            approx_tokens_delta: tokensDelta,
        });
    }

    let finalItems: UnknownRecord[];
    if (stripThinkingOps.length === 0 && sortedSpans.length === 0) {
        finalItems = clonedItems;
    } else {
        // Track per-raw-index survival so Phase 3 & Phase 4 never shift each other's raw indices.
        // `slots[i]` holds the replacement array of items for original raw index `i` (default `[clonedItems[i]]`).
        const slots: UnknownRecord[][] = clonedItems.map((item) => [item]);

        // Phase 3: strip_thinking (per turn so multi-item turns such as OpenAI Responses see their paired sibling items).
        for (const op of stripThinkingOps) {
            let totalRemoved = 0;
            let tokensDelta = 0;
            let skippedPairedThinkingTurns = 0;
            const affected: number[] = [];
            for (let t = op.from; t <= op.to; t++) {
                const [rawStart, rawEnd] = turns[t].raw_indices;
                const turnItems: UnknownRecord[] = [];
                for (let rawIdx = rawStart; rawIdx <= rawEnd; rawIdx++) {
                    turnItems.push(...slots[rawIdx]);
                }
                if (turnItems.length === 0) continue;
                let beforeChars = 0;
                for (const item of turnItems) beforeChars += estimateSerializedChars(item);
                const res = adapter.stripThinking(turnItems, 0, turnItems.length - 1);
                if (res.removed > 0) {
                    let afterChars = 0;
                    for (const item of res.items) afterChars += estimateSerializedChars(item);
                    slots[rawStart] = res.items;
                    for (let rawIdx = rawStart + 1; rawIdx <= rawEnd; rawIdx++) {
                        slots[rawIdx] = [];
                    }
                    totalRemoved += res.removed;
                    affected.push(t);
                    tokensDelta += estimateTokensFromChars(afterChars) - estimateTokensFromChars(beforeChars);
                } else if (format === 'openai-responses' && turns[t].has_thinking) {
                    skippedPairedThinkingTurns++;
                }
            }
            if (skippedPairedThinkingTurns > 0) {
                warnings.push(
                    `Preserved OpenAI Responses reasoning items in ${skippedPairedThinkingTurns} turn${skippedPairedThinkingTurns === 1 ? '' : 's'} because they are paired with following output items; use drop_turns or summarize_range to remove whole turns.`,
                );
            }
            applied.push({
                op: 'strip_thinking',
                description: `Stripped ${totalRemoved} thinking block${totalRemoved === 1 ? '' : 's'} across turns ${op.from}..${op.to}`,
                affected_turns: affected,
                approx_tokens_delta: tokensDelta,
            });
        }

        // Phase 4: drop_turns / summarize_range (non-overlapping spans on original raw indices).
        for (const span of sortedSpans) {
            const rawStart = turns[span.from].raw_indices[0];
            const rawEnd = turns[span.to].raw_indices[1];
            for (let rawIdx = rawStart; rawIdx <= rawEnd; rawIdx++) {
                slots[rawIdx] = [];
            }
            const affected: number[] = [];
            for (let t = span.from; t <= span.to; t++) affected.push(t);

            if (span.op === 'summarize_range') {
                // Choose 'assistant' when sandwiched between two 'user' turns to keep strict alternation clean.
                const preferredRole: 'user' | 'assistant' =
                    adapter.requiresRoleAlternation &&
                    neighbourRole(turns, span.from - 1, -1) === 'user' &&
                    neighbourRole(turns, span.to + 1, 1) === 'user'
                        ? 'assistant'
                        : 'user';
                const summaryItem = adapter.createSummaryItem(span.summary ?? '', preferredRole);
                slots[rawStart] = [summaryItem];
                const summaryTokens = Math.ceil((span.summary?.length ?? 0) / 4);
                applied.push({
                    op: 'summarize_range',
                    description: `Summarized turns ${span.from}..${span.to}`,
                    affected_turns: affected,
                    approx_tokens_delta: summaryTokens - span.tokensBefore,
                });
            } else {
                applied.push({
                    op: 'drop_turns',
                    description: `Dropped turns ${span.from}..${span.to}`,
                    affected_turns: affected,
                    approx_tokens_delta: -span.tokensBefore,
                });
            }
        }

        finalItems = slots.flat();
    }

    if (adapter.requiresRoleAlternation) {
        finalItems = adapter.repairAlternation(finalItems);
    }

    const updatedConversation = rebuildContainer(conversation, finalItems);
    const finalTurns = adapter.parseTurns(finalItems, 0);
    const validation = validateParsedConversation(
        format,
        finalItems,
        finalTurns,
        options.allow_pending_tail_tool_calls ?? true,
    );
    if (!validation.valid) {
        throw new ConversationEditError(
            'VALIDATION_FAILED',
            `Edited conversation failed ${format} validation: ${validation.issues.map((i) => i.message).join('; ')}`,
            { format, issues: validation.issues },
        );
    }

    let tokensAfterTotal = 0;
    for (const turn of finalTurns) {
        tokensAfterTotal += turn.approx_tokens;
    }

    return {
        conversation: updatedConversation,
        format,
        turns_before: turns.length,
        turns_after: finalTurns.length,
        tokens_before: tokensBeforeTotal,
        tokens_after: tokensAfterTotal,
        approx_tokens_saved: Math.max(0, tokensBeforeTotal - tokensAfterTotal),
        applied,
        warnings,
    };
}

function collectRawRanges(turns: readonly IndexedTurn[], turnIndices: readonly number[]): RawIndexRange[] {
    if (turnIndices.length === 1) {
        return [turns[turnIndices[0]].raw_indices];
    }
    const ranges: RawIndexRange[] = [];
    let lastTurnIdx = -1;
    for (const idx of turnIndices) {
        if (idx === lastTurnIdx) continue;
        lastTurnIdx = idx;
        ranges.push(turns[idx].raw_indices);
    }
    return ranges;
}

/** The role of the first non-system turn from `start` walking by `step`: system turns take no part in alternation. */
function neighbourRole(turns: readonly IndexedTurn[], start: number, step: 1 | -1): IndexedTurn['role'] | undefined {
    for (let i = start; i >= 0 && i < turns.length; i += step) {
        if (turns[i].role !== 'system') return turns[i].role;
    }
    return undefined;
}
