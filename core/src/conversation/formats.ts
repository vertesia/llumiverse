import {
    DOCUMENT_REMOVED_PLACEHOLDER,
    estimateSerializedChars,
    estimateTokensFromChars,
    IMAGE_REMOVED_PLACEHOLDER,
    isRecord,
    MEDIA_REMOVED_PLACEHOLDER,
    makePreview,
    makePreviewFromParts,
    nonEmptyString,
    SUMMARY_PREFIX,
    stringifyValue,
    THINKING_OMITTED_PLACEHOLDER,
    type UnknownRecord,
    VIDEO_REMOVED_PLACEHOLDER,
} from './helpers.js';
import type { ConversationFormat, IndexedToolCall, IndexedToolResult, IndexedTurn, ValidationIssue } from './types.js';

export type RawIndexRange = readonly [number, number];

export interface FormatAdapter {
    readonly format: ConversationFormat;
    readonly requiresRoleAlternation: boolean;
    parseTurns(items: UnknownRecord[], previewChars: number): IndexedTurn[];
    replaceToolResult(
        items: UnknownRecord[],
        callId: string,
        replacement: string,
        rawRanges?: readonly RawIndexRange[],
    ): boolean;
    replaceToolInput(
        items: UnknownRecord[],
        callId: string,
        replacement: string,
        rawRanges?: readonly RawIndexRange[],
    ): boolean;
    stripMedia(items: UnknownRecord[], rawStart: number, rawEnd: number): number;
    stripThinking(
        items: UnknownRecord[],
        rawStart: number,
        rawEnd: number,
    ): { items: UnknownRecord[]; removed: number };
    createSummaryItem(summary: string, preferredRole?: 'user' | 'assistant'): UnknownRecord;
    repairAlternation(items: UnknownRecord[]): UnknownRecord[];
    validateItems(items: UnknownRecord[]): ValidationIssue[];
}

function forEachTargetIndex(
    itemsLength: number,
    rawRanges: readonly RawIndexRange[] | undefined,
    visit: (index: number) => void,
): void {
    if (!rawRanges) {
        for (let i = 0; i < itemsLength; i++) {
            visit(i);
        }
        return;
    }
    for (const [start, end] of rawRanges) {
        const clampedStart = Math.max(start, 0);
        const clampedEnd = Math.min(end, itemsLength - 1);
        for (let i = clampedStart; i <= clampedEnd; i++) {
            visit(i);
        }
    }
}

function previewOfContentBlocks(content: unknown, maxChars: number): string {
    if (maxChars <= 0) return '';
    if (typeof content === 'string') return makePreview(content, maxChars);
    if (!Array.isArray(content)) return makePreview(stringifyValue(content), maxChars);
    const parts: string[] = [];
    for (const raw of content) {
        if (typeof raw === 'string') {
            parts.push(raw);
            continue;
        }
        if (!isRecord(raw)) continue;
        if (typeof raw.text === 'string') {
            parts.push(raw.text);
        } else if (raw.json !== undefined) {
            parts.push(stringifyValue(raw.json));
        } else if (
            raw.type === 'image' ||
            raw.type === 'image_url' ||
            raw.type === 'input_image' ||
            isRecord(raw.image)
        ) {
            parts.push('[image]');
        } else if (raw.type === 'document' || raw.type === 'input_file' || isRecord(raw.document)) {
            parts.push('[document]');
        } else if (isRecord(raw.video)) {
            parts.push('[video]');
        }
    }
    return makePreviewFromParts(parts, maxChars);
}

function buildTurnPreview(
    texts: string[],
    toolCalls: IndexedToolCall[],
    toolResults: IndexedToolResult[],
    mediaCount: number,
    hasThinking: boolean,
    previewChars: number,
): string {
    if (previewChars <= 0) return '';
    const textPreview = makePreviewFromParts(texts, previewChars);
    if (textPreview) return textPreview;
    if (toolCalls.length > 0) {
        return makePreview(`[tool_call: ${toolCalls.map((tc) => tc.name).join(', ')}]`, previewChars);
    }
    if (toolResults.length > 0) {
        const first = toolResults[0];
        return makePreview(`[tool_result ${first.call_id}: ${first.preview}]`, previewChars);
    }
    if (mediaCount > 0) return `[${mediaCount} media block${mediaCount === 1 ? '' : 's'}]`;
    if (hasThinking) return '[thinking]';
    return '';
}

// ---------------------------------------------------------------------------
// 1. Anthropic Messages
// ---------------------------------------------------------------------------

function hasOnlyRecords(arr: unknown[]): arr is UnknownRecord[] {
    for (let i = 0; i < arr.length; i++) {
        if (!isRecord(arr[i])) return false;
    }
    return true;
}

function normalizeAnthropicContent(content: unknown): UnknownRecord[] {
    if (typeof content === 'string') {
        return content.length > 0 ? [{ type: 'text', text: content }] : [];
    }
    if (Array.isArray(content)) {
        return hasOnlyRecords(content) ? content : content.filter(isRecord);
    }
    return [];
}

function stripAnthropicMediaInArray(blocks: unknown[]): { blocks: unknown[]; removed: number } {
    let removed = 0;
    const next = blocks.map((raw) => {
        if (!isRecord(raw)) return raw;
        if (raw.type === 'image') {
            removed++;
            return { type: 'text', text: IMAGE_REMOVED_PLACEHOLDER };
        }
        if (raw.type === 'document') {
            removed++;
            return { type: 'text', text: DOCUMENT_REMOVED_PLACEHOLDER };
        }
        if (raw.type === 'tool_result' && Array.isArray(raw.content)) {
            const inner = stripAnthropicMediaInArray(raw.content);
            if (inner.removed > 0) {
                removed += inner.removed;
                return { ...raw, content: inner.blocks };
            }
        }
        return raw;
    });
    return { blocks: next, removed };
}

const anthropicAdapter: FormatAdapter = {
    format: 'anthropic',
    requiresRoleAlternation: true,

    parseTurns(items, previewChars) {
        return items.map((item, idx) => {
            // A stored mid-conversation system message keeps its role, so the editor protects it like any system turn.
            const role: IndexedTurn['role'] =
                item.role === 'assistant' ? 'assistant' : item.role === 'system' ? 'system' : 'user';
            const texts: string[] = [];
            const toolCalls: IndexedToolCall[] = [];
            const toolResults: IndexedToolResult[] = [];
            let mediaCount = 0;
            let hasThinking = false;

            if (typeof item.content === 'string') {
                texts.push(item.content);
            } else if (Array.isArray(item.content)) {
                for (const raw of item.content) {
                    if (!isRecord(raw)) continue;
                    if (raw.type === 'text' && typeof raw.text === 'string') {
                        texts.push(raw.text);
                    } else if (raw.type === 'tool_use') {
                        const id = nonEmptyString(raw.id) ?? `tool_${idx}_${toolCalls.length}`;
                        const name = nonEmptyString(raw.name) ?? 'unknown';
                        const chars = estimateSerializedChars(raw.input);
                        toolCalls.push({ id, name, approx_tokens: estimateTokensFromChars(chars) });
                    } else if (raw.type === 'tool_result') {
                        const callId = nonEmptyString(raw.tool_use_id) ?? '';
                        const contentChars = estimateSerializedChars(raw.content);
                        if (Array.isArray(raw.content)) {
                            for (const inner of raw.content) {
                                if (isRecord(inner) && (inner.type === 'image' || inner.type === 'document')) {
                                    mediaCount++;
                                }
                            }
                        }
                        toolResults.push({
                            call_id: callId,
                            approx_tokens: estimateTokensFromChars(contentChars),
                            chars: contentChars,
                            ...(raw.is_error === true ? { is_error: true } : {}),
                            preview: previewOfContentBlocks(raw.content, previewChars),
                        });
                    } else if (raw.type === 'thinking' || raw.type === 'redacted_thinking') {
                        hasThinking = true;
                    } else if (raw.type === 'image' || raw.type === 'document') {
                        mediaCount++;
                    }
                }
            }

            const chars = estimateSerializedChars(item);
            return {
                index: idx,
                role,
                approx_tokens: estimateTokensFromChars(chars),
                chars,
                preview: buildTurnPreview(texts, toolCalls, toolResults, mediaCount, hasThinking, previewChars),
                ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
                ...(toolResults.length > 0 ? { tool_results: toolResults } : {}),
                media_count: mediaCount,
                has_thinking: hasThinking,
                raw_indices: [idx, idx],
            };
        });
    },

    replaceToolResult(items, callId, replacement, rawRanges) {
        let replaced = false;
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            if (!Array.isArray(item.content)) return;
            let nextContent: unknown[] | undefined;
            for (let j = 0; j < item.content.length; j++) {
                const raw = item.content[j];
                if (isRecord(raw) && raw.type === 'tool_result' && raw.tool_use_id === callId) {
                    if (!nextContent) nextContent = item.content.slice();
                    nextContent[j] = { ...raw, content: replacement };
                    replaced = true;
                }
            }
            if (nextContent) {
                items[i] = { ...item, content: nextContent };
            }
        });
        return replaced;
    },

    replaceToolInput(items, callId, replacement, rawRanges) {
        let replaced = false;
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            if (!Array.isArray(item.content)) return;
            let nextContent: unknown[] | undefined;
            for (let j = 0; j < item.content.length; j++) {
                const raw = item.content[j];
                if (isRecord(raw) && raw.type === 'tool_use' && raw.id === callId) {
                    if (!nextContent) nextContent = item.content.slice();
                    nextContent[j] = { ...raw, input: { _compacted_input: replacement } };
                    replaced = true;
                }
            }
            if (nextContent) {
                items[i] = { ...item, content: nextContent };
            }
        });
        return replaced;
    },

    stripMedia(items, rawStart, rawEnd) {
        let removed = 0;
        for (let i = rawStart; i <= rawEnd && i < items.length; i++) {
            const item = items[i];
            if (!Array.isArray(item.content)) continue;
            const result = stripAnthropicMediaInArray(item.content);
            if (result.removed > 0) {
                items[i] = { ...item, content: result.blocks };
                removed += result.removed;
            }
        }
        return removed;
    },

    stripThinking(items, rawStart, rawEnd) {
        let removed = 0;
        let out = items;
        for (let i = rawStart; i <= rawEnd && i < items.length; i++) {
            const item = items[i];
            if (!Array.isArray(item.content)) continue;
            const kept: unknown[] = [];
            let itemRemoved = 0;
            for (const raw of item.content) {
                if (isRecord(raw) && (raw.type === 'thinking' || raw.type === 'redacted_thinking')) {
                    itemRemoved++;
                } else {
                    kept.push(raw);
                }
            }
            if (itemRemoved > 0) {
                removed += itemRemoved;
                if (out === items) out = items.slice();
                out[i] = {
                    ...item,
                    content: kept.length > 0 ? kept : [{ type: 'text', text: THINKING_OMITTED_PLACEHOLDER }],
                };
            }
        }
        return { items: out, removed };
    },

    createSummaryItem(summary, preferredRole = 'user') {
        return {
            role: preferredRole,
            content: [{ type: 'text', text: `${SUMMARY_PREFIX}\n${summary}` }],
        };
    },

    repairAlternation(items) {
        // System messages (Claude tool changes) take no part in alternation and never move: each stays where the
        // driver placed it, after a user turn and before the assistant turn it applies to. Same-role turns are
        // merged as if they were absent, like the Claude driver does on replay: user content merges back across
        // them, with tool results first, as Claude requires. Two assistant turns are not merged across one: that
        // would move a tool call before the change defining it, or the change before a compaction block. A
        // continuation user turn goes before the change instead, as the driver inserts one. Adjacent system
        // messages stay separate: the driver reconciles opposing tool changes only across separate messages.
        const merged: UnknownRecord[] = [];
        let prevTurn: UnknownRecord | undefined;
        let prevTurnIdx = -1;
        for (const item of items) {
            let next: UnknownRecord;
            let blocks: UnknownRecord[] | undefined;
            if (typeof item.content === 'string') {
                if (item.content.length === 0) continue;
                next = item;
            } else if (Array.isArray(item.content)) {
                if (item.content.length === 0) continue;
                if (hasOnlyRecords(item.content)) {
                    blocks = item.content;
                    next = item;
                } else {
                    blocks = item.content.filter(isRecord);
                    if (blocks.length === 0) continue;
                    next = { ...item, content: blocks };
                }
            } else {
                continue;
            }
            if (item.role === 'system') {
                merged.push(next);
                continue;
            }
            if (prevTurn && prevTurn.role === item.role) {
                const firstSystem = prevTurnIdx + 1;
                if (item.role === 'user' || firstSystem === merged.length) {
                    const currentBlocks = blocks ?? normalizeAnthropicContent(item.content);
                    const content = [...normalizeAnthropicContent(prevTurn.content), ...currentBlocks];
                    const mergedContent =
                        item.role === 'user'
                            ? [
                                  ...content.filter((b) => b.type === 'tool_result'),
                                  ...content.filter((b) => b.type !== 'tool_result'),
                              ]
                            : content;
                    const updatedPrev: UnknownRecord = { ...prevTurn, content: mergedContent };
                    merged[prevTurnIdx] = updatedPrev;
                    prevTurn = updatedPrev;
                    continue;
                }
                merged.splice(firstSystem, 0, { role: 'user', content: [{ type: 'text', text: 'Continue.' }] });
            }
            prevTurnIdx = merged.length;
            merged.push(next);
            prevTurn = next;
        }
        return merged;
    },

    validateItems(items) {
        const issues: ValidationIssue[] = [];
        let prevRole: string | undefined;
        let prevIndex = -1;
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            const role = nonEmptyString(item.role);
            if (role !== 'user' && role !== 'assistant' && role !== 'system') {
                issues.push({
                    code: 'INVALID_STRUCTURE',
                    message: `Anthropic message at index ${i} has invalid role "${String(item.role)}"`,
                    turn_index: i,
                });
                continue;
            }
            // A mid-conversation system message (the Claude drivers store tool changes this way) sits between a user
            // turn and the next assistant turn: it takes no part in user/assistant alternation.
            if (role !== 'system' && prevRole && prevRole === role) {
                issues.push({
                    code: 'INVALID_ROLE_ALTERNATION',
                    message: `Consecutive "${role}" messages at index ${prevIndex} and ${i}`,
                    turn_index: i,
                });
            }
            if (role !== 'system') {
                prevRole = role;
                prevIndex = i;
            }

            if (typeof item.content === 'string') {
                if (item.content.length === 0) {
                    issues.push({
                        code: 'EMPTY_CONTENT',
                        message: `Empty content string at turn ${i}`,
                        turn_index: i,
                    });
                }
            } else if (Array.isArray(item.content)) {
                if (item.content.length === 0) {
                    issues.push({
                        code: 'EMPTY_CONTENT',
                        message: `Empty content array at turn ${i}`,
                        turn_index: i,
                    });
                }
                for (const raw of item.content) {
                    if (!isRecord(raw)) continue;
                    if (raw.type === 'thinking' && typeof raw.thinking !== 'string') {
                        issues.push({
                            code: 'CORRUPTED_THINKING_BLOCK',
                            message: `Thinking block missing string content at turn ${i}`,
                            turn_index: i,
                        });
                    }
                    if (raw.type === 'redacted_thinking' && !nonEmptyString(raw.data)) {
                        issues.push({
                            code: 'CORRUPTED_THINKING_BLOCK',
                            message: `Redacted thinking block missing data at turn ${i}`,
                            turn_index: i,
                        });
                    }
                }
            } else {
                issues.push({
                    code: 'EMPTY_CONTENT',
                    message: `Missing content at turn ${i}`,
                    turn_index: i,
                });
            }
        }
        return issues;
    },
};

// ---------------------------------------------------------------------------
// 2. OpenAI Chat Completions (also Mistral, Groq, Together, xAI, OpenRouter)
// ---------------------------------------------------------------------------

const openaiChatAdapter: FormatAdapter = {
    format: 'openai-chat',
    requiresRoleAlternation: false,

    parseTurns(items, previewChars) {
        const turns: IndexedTurn[] = [];
        let i = 0;
        while (i < items.length) {
            const item = items[i];
            if (item.role === 'tool') {
                const start = i;
                const toolResults: IndexedToolResult[] = [];
                let chars = 0;
                while (i < items.length && items[i].role === 'tool') {
                    const toolMsg = items[i];
                    const callId = nonEmptyString(toolMsg.tool_call_id ?? toolMsg.toolCallId) ?? '';
                    const name = nonEmptyString(toolMsg.name);
                    const contentChars = estimateSerializedChars(toolMsg.content);
                    chars += estimateSerializedChars(toolMsg);
                    toolResults.push({
                        call_id: callId,
                        ...(name ? { name } : {}),
                        approx_tokens: estimateTokensFromChars(contentChars),
                        chars: contentChars,
                        preview: previewOfContentBlocks(toolMsg.content, previewChars),
                    });
                    i++;
                }
                turns.push({
                    index: turns.length,
                    role: 'tool',
                    approx_tokens: estimateTokensFromChars(chars),
                    chars,
                    preview: buildTurnPreview([], [], toolResults, 0, false, previewChars),
                    tool_results: toolResults,
                    media_count: 0,
                    has_thinking: false,
                    raw_indices: [start, i - 1],
                });
                continue;
            }

            const role: IndexedTurn['role'] =
                item.role === 'system' || item.role === 'developer'
                    ? 'system'
                    : item.role === 'assistant'
                      ? 'assistant'
                      : 'user';
            const texts: string[] = [];
            const toolCalls: IndexedToolCall[] = [];
            let mediaCount = 0;
            const hasThinking =
                nonEmptyString(item.reasoning_content) !== undefined || nonEmptyString(item.reasoning) !== undefined;

            if (typeof item.content === 'string') {
                texts.push(item.content);
            } else if (Array.isArray(item.content)) {
                for (const raw of item.content) {
                    if (!isRecord(raw)) continue;
                    if (raw.type === 'text' && typeof raw.text === 'string') {
                        texts.push(raw.text);
                    } else if (raw.type === 'image_url' || raw.type === 'input_audio' || raw.type === 'file') {
                        mediaCount++;
                    }
                }
            }

            for (const list of [item.tool_calls, item.toolCalls]) {
                if (!Array.isArray(list)) continue;
                for (const rawCall of list) {
                    if (!isRecord(rawCall)) continue;
                    const fn = isRecord(rawCall.function) ? rawCall.function : undefined;
                    const id = nonEmptyString(rawCall.id) ?? `call_${i}_${toolCalls.length}`;
                    const name = nonEmptyString(fn?.name ?? rawCall.name) ?? 'unknown';
                    const argChars = estimateSerializedChars(fn?.arguments ?? rawCall.arguments);
                    toolCalls.push({ id, name, approx_tokens: estimateTokensFromChars(argChars) });
                }
            }

            const chars = estimateSerializedChars(item);
            turns.push({
                index: turns.length,
                role,
                approx_tokens: estimateTokensFromChars(chars),
                chars,
                preview: buildTurnPreview(texts, toolCalls, [], mediaCount, hasThinking, previewChars),
                ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
                media_count: mediaCount,
                has_thinking: hasThinking,
                raw_indices: [i, i],
            });
            i++;
        }
        return turns;
    },

    replaceToolResult(items, callId, replacement, rawRanges) {
        let replaced = false;
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            if (item.role === 'tool' && (item.tool_call_id === callId || item.toolCallId === callId)) {
                items[i] = { ...item, content: replacement };
                replaced = true;
            }
        });
        return replaced;
    },

    replaceToolInput(items, callId, replacement, rawRanges) {
        let replaced = false;
        const compacted = { _compacted_input: replacement };
        let compactedJson: string | undefined;
        const getCompactedJson = (): string => {
            if (compactedJson === undefined) {
                compactedJson = JSON.stringify(compacted);
            }
            return compactedJson;
        };
        const updateList = (list: unknown): unknown[] | undefined => {
            if (!Array.isArray(list)) return undefined;
            let nextList: unknown[] | undefined;
            for (let j = 0; j < list.length; j++) {
                const rawCall = list[j];
                if (!isRecord(rawCall) || rawCall.id !== callId) continue;
                if (isRecord(rawCall.function)) {
                    const args = typeof rawCall.function.arguments === 'string' ? getCompactedJson() : compacted;
                    if (!nextList) nextList = list.slice();
                    nextList[j] = { ...rawCall, function: { ...rawCall.function, arguments: args } };
                    replaced = true;
                } else if ('arguments' in rawCall) {
                    const args = typeof rawCall.arguments === 'string' ? getCompactedJson() : compacted;
                    if (!nextList) nextList = list.slice();
                    nextList[j] = { ...rawCall, arguments: args };
                    replaced = true;
                }
            }
            return nextList;
        };
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            const nextToolCalls = updateList(item.tool_calls);
            const nextCamelToolCalls = updateList(item.toolCalls);
            if (nextToolCalls || nextCamelToolCalls) {
                items[i] = {
                    ...item,
                    ...(nextToolCalls ? { tool_calls: nextToolCalls } : {}),
                    ...(nextCamelToolCalls ? { toolCalls: nextCamelToolCalls } : {}),
                };
            }
        });
        return replaced;
    },

    stripMedia(items, rawStart, rawEnd) {
        let removed = 0;
        for (let i = rawStart; i <= rawEnd && i < items.length; i++) {
            const item = items[i];
            if (!Array.isArray(item.content)) continue;
            let itemRemoved = 0;
            const next = item.content.map((raw) => {
                if (!isRecord(raw)) return raw;
                if (raw.type === 'image_url') {
                    itemRemoved++;
                    return { type: 'text', text: IMAGE_REMOVED_PLACEHOLDER };
                }
                if (raw.type === 'input_audio' || raw.type === 'file') {
                    itemRemoved++;
                    return { type: 'text', text: MEDIA_REMOVED_PLACEHOLDER };
                }
                return raw;
            });
            if (itemRemoved > 0) {
                items[i] = { ...item, content: next };
                removed += itemRemoved;
            }
        }
        return removed;
    },

    stripThinking(items, rawStart, rawEnd) {
        let removed = 0;
        let out = items;
        for (let i = rawStart; i <= rawEnd && i < items.length; i++) {
            const item = items[i];
            const hasReasoningContent = 'reasoning_content' in item && item.reasoning_content !== undefined;
            const hasReasoning = 'reasoning' in item && item.reasoning !== undefined;
            if (hasReasoningContent || hasReasoning) {
                const nextItem: UnknownRecord = { ...item };
                if (hasReasoningContent) {
                    delete nextItem.reasoning_content;
                    removed++;
                }
                if (hasReasoning) {
                    delete nextItem.reasoning;
                    removed++;
                }
                if (out === items) out = items.slice();
                out[i] = nextItem;
            }
        }
        return { items: out, removed };
    },

    createSummaryItem(summary, preferredRole = 'user') {
        return {
            role: preferredRole,
            content: `${SUMMARY_PREFIX}\n${summary}`,
        };
    },

    repairAlternation(items) {
        return items;
    },

    validateItems(items) {
        const issues: ValidationIssue[] = [];
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            if (item.role === 'tool' && !nonEmptyString(item.tool_call_id ?? item.toolCallId)) {
                issues.push({
                    code: 'ORPHANED_TOOL_RESULT',
                    message: `Tool message at raw index ${i} is missing tool_call_id`,
                    turn_index: i,
                });
            }
        }
        return issues;
    },
};

// ---------------------------------------------------------------------------
// 3. OpenAI Responses API
// ---------------------------------------------------------------------------

const RESPONSES_ASSISTANT_OUTPUT_TYPES = new Set([
    'reasoning',
    'function_call',
    'compaction',
    'image_generation_call',
    'item_reference',
    'web_search_call',
    'file_search_call',
    'code_interpreter_call',
    'computer_call',
    'local_shell_call',
    'shell_call',
    'mcp_call',
    'mcp_list_tools',
    'mcp_approval_request',
    'custom_tool_call',
    'apply_patch_call',
    'tool_search_call',
]);

function isResponsesAssistantSide(item: UnknownRecord): boolean {
    if (typeof item.type === 'string' && RESPONSES_ASSISTANT_OUTPUT_TYPES.has(item.type)) return true;
    return item.role === 'assistant';
}

function isResponsesReasoningPairedOutput(item: UnknownRecord): boolean {
    if (item.type === 'reasoning' || item.type === 'compaction') return false;
    return isResponsesAssistantSide(item);
}

const openaiResponsesAdapter: FormatAdapter = {
    format: 'openai-responses',
    requiresRoleAlternation: false,

    parseTurns(items, previewChars) {
        const turns: IndexedTurn[] = [];
        let i = 0;
        while (i < items.length) {
            const item = items[i];

            if (item.type === 'function_call_output') {
                const start = i;
                const toolResults: IndexedToolResult[] = [];
                let chars = 0;
                let mediaCount = 0;
                while (i < items.length && items[i].type === 'function_call_output') {
                    const out = items[i];
                    const callId = nonEmptyString(out.call_id) ?? '';
                    const outputChars = estimateSerializedChars(out.output);
                    if (Array.isArray(out.output)) {
                        for (const part of out.output) {
                            if (isRecord(part) && (part.type === 'input_image' || part.type === 'input_file')) {
                                mediaCount++;
                            }
                        }
                    }
                    chars += estimateSerializedChars(out);
                    toolResults.push({
                        call_id: callId,
                        approx_tokens: estimateTokensFromChars(outputChars),
                        chars: outputChars,
                        preview: previewOfContentBlocks(out.output, previewChars),
                    });
                    i++;
                }
                turns.push({
                    index: turns.length,
                    role: 'tool',
                    approx_tokens: estimateTokensFromChars(chars),
                    chars,
                    preview: buildTurnPreview([], [], toolResults, mediaCount, false, previewChars),
                    tool_results: toolResults,
                    media_count: mediaCount,
                    has_thinking: false,
                    raw_indices: [start, i - 1],
                });
                continue;
            }

            if (isResponsesAssistantSide(item)) {
                const start = i;
                const texts: string[] = [];
                const toolCalls: IndexedToolCall[] = [];
                let chars = 0;
                let hasThinking = false;
                while (i < items.length && isResponsesAssistantSide(items[i])) {
                    const cur = items[i];
                    chars += estimateSerializedChars(cur);
                    if (cur.type === 'reasoning') {
                        hasThinking = true;
                    } else if (cur.type === 'function_call') {
                        const id = nonEmptyString(cur.call_id ?? cur.id) ?? `call_${i}`;
                        const name = nonEmptyString(cur.name) ?? 'unknown';
                        const argChars = estimateSerializedChars(cur.arguments);
                        toolCalls.push({ id, name, approx_tokens: estimateTokensFromChars(argChars) });
                    } else if (cur.role === 'assistant') {
                        if (previewChars > 0) {
                            const text = previewOfContentBlocks(cur.content, previewChars);
                            if (text) texts.push(text);
                        }
                    }
                    i++;
                }
                turns.push({
                    index: turns.length,
                    role: 'assistant',
                    approx_tokens: estimateTokensFromChars(chars),
                    chars,
                    preview: buildTurnPreview(texts, toolCalls, [], 0, hasThinking, previewChars),
                    ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
                    media_count: 0,
                    has_thinking: hasThinking,
                    raw_indices: [start, i - 1],
                });
                continue;
            }

            const role: IndexedTurn['role'] = item.role === 'system' || item.role === 'developer' ? 'system' : 'user';
            const texts: string[] = [];
            let mediaCount = 0;
            if (typeof item.content === 'string') {
                texts.push(item.content);
            } else if (Array.isArray(item.content)) {
                for (const raw of item.content) {
                    if (!isRecord(raw)) continue;
                    if (
                        (raw.type === 'input_text' || raw.type === 'output_text' || raw.type === 'text') &&
                        typeof raw.text === 'string'
                    ) {
                        texts.push(raw.text);
                    } else if (raw.type === 'input_image' || raw.type === 'input_file') {
                        mediaCount++;
                    }
                }
            }
            const chars = estimateSerializedChars(item);
            turns.push({
                index: turns.length,
                role,
                approx_tokens: estimateTokensFromChars(chars),
                chars,
                preview: buildTurnPreview(texts, [], [], mediaCount, false, previewChars),
                media_count: mediaCount,
                has_thinking: false,
                raw_indices: [i, i],
            });
            i++;
        }
        return turns;
    },

    replaceToolResult(items, callId, replacement, rawRanges) {
        let replaced = false;
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            if (item.type === 'function_call_output' && item.call_id === callId) {
                items[i] = { ...item, output: replacement };
                replaced = true;
            }
        });
        return replaced;
    },

    replaceToolInput(items, callId, replacement, rawRanges) {
        let replaced = false;
        const compacted = JSON.stringify({ _compacted_input: replacement });
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            if (item.type === 'function_call' && (item.call_id === callId || (!item.call_id && item.id === callId))) {
                items[i] = { ...item, arguments: compacted };
                replaced = true;
            }
        });
        return replaced;
    },

    stripMedia(items, rawStart, rawEnd) {
        let removed = 0;
        const replaceBlocks = (arr: unknown[]): { blocks: unknown[]; count: number } => {
            let count = 0;
            const blocks = arr.map((raw) => {
                if (!isRecord(raw)) return raw;
                if (raw.type === 'input_image') {
                    count++;
                    return { type: 'input_text', text: IMAGE_REMOVED_PLACEHOLDER };
                }
                if (raw.type === 'input_file') {
                    count++;
                    return { type: 'input_text', text: DOCUMENT_REMOVED_PLACEHOLDER };
                }
                return raw;
            });
            return { blocks, count };
        };
        for (let i = rawStart; i <= rawEnd && i < items.length; i++) {
            const item = items[i];
            if (Array.isArray(item.content)) {
                const res = replaceBlocks(item.content);
                if (res.count > 0) {
                    items[i] = { ...item, content: res.blocks };
                    removed += res.count;
                }
            } else if (item.type === 'function_call_output' && Array.isArray(item.output)) {
                const res = replaceBlocks(item.output);
                if (res.count > 0) {
                    items[i] = { ...item, output: res.blocks };
                    removed += res.count;
                }
            }
        }
        return removed;
    },

    stripThinking(items, rawStart, rawEnd) {
        // In the OpenAI Responses API, a `reasoning` item (`rs_*`) is paired with the following assistant output
        // item(s) (`function_call` `fc_*`, `message` `msg_*`, `image_generation_call`, …) in the same turn.
        // Removing `rs_*` while keeping `fc_*` causes OpenAI to reject the next turn with:
        // "Item 'fc_...' of type 'function_call' was provided without its required 'reasoning' item: 'rs_...'."
        // Only strip standalone/dangling `reasoning` items that have no paired output item following them in the
        // same assistant turn.
        let removed = 0;
        const next: UnknownRecord[] = [];
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            if (i >= rawStart && i <= rawEnd && item.type === 'reasoning') {
                let hasPairedFollower = false;
                for (let j = i + 1; j < items.length; j++) {
                    const follower = items[j];
                    if (follower.type === 'reasoning') continue;
                    if (!isResponsesAssistantSide(follower) || follower.type === 'compaction') break;
                    if (isResponsesReasoningPairedOutput(follower)) {
                        hasPairedFollower = true;
                        break;
                    }
                }
                if (!hasPairedFollower) {
                    removed++;
                    continue;
                }
            }
            next.push(item);
        }
        return { items: next, removed };
    },

    createSummaryItem(summary, preferredRole = 'user') {
        return {
            type: 'message',
            role: preferredRole,
            content: `${SUMMARY_PREFIX}\n${summary}`,
        };
    },

    repairAlternation(items) {
        return items;
    },

    validateItems(items) {
        const issues: ValidationIssue[] = [];
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            if (
                item.type === 'function_call' &&
                (!nonEmptyString(item.call_id ?? item.id) || !nonEmptyString(item.name))
            ) {
                issues.push({
                    code: 'INVALID_STRUCTURE',
                    message: `Responses function_call at raw index ${i} missing call_id or name`,
                    turn_index: i,
                });
            }
            if (item.type === 'function_call_output' && !nonEmptyString(item.call_id)) {
                issues.push({
                    code: 'ORPHANED_TOOL_RESULT',
                    message: `Responses function_call_output at raw index ${i} missing call_id`,
                    turn_index: i,
                });
            }
        }
        return issues;
    },
};

// ---------------------------------------------------------------------------
// 4. Google Gemini / Vertex AI (`Content[]` with `parts`)
// ---------------------------------------------------------------------------

const geminiAdapter: FormatAdapter = {
    format: 'gemini',
    requiresRoleAlternation: true,

    parseTurns(items, previewChars) {
        return items.map((item, idx) => {
            const role: IndexedTurn['role'] = item.role === 'model' ? 'assistant' : 'user';
            const texts: string[] = [];
            const toolCalls: IndexedToolCall[] = [];
            const toolResults: IndexedToolResult[] = [];
            let mediaCount = 0;
            let hasThinking = false;

            if (Array.isArray(item.parts)) {
                for (const rawPart of item.parts) {
                    if (!isRecord(rawPart)) continue;
                    if (rawPart.thought === true) {
                        hasThinking = true;
                        continue;
                    }
                    if (typeof rawPart.text === 'string') {
                        texts.push(rawPart.text);
                    }
                    if (isRecord(rawPart.functionCall)) {
                        const fc = rawPart.functionCall;
                        const name = nonEmptyString(fc.name) ?? 'unknown';
                        const id = nonEmptyString(fc.id) ?? name;
                        const argChars = estimateSerializedChars(fc.args);
                        toolCalls.push({ id, name, approx_tokens: estimateTokensFromChars(argChars) });
                    }
                    if (isRecord(rawPart.functionResponse)) {
                        const fr = rawPart.functionResponse;
                        const name = nonEmptyString(fr.name);
                        const callId = nonEmptyString(fr.id) ?? name ?? '';
                        const body = isRecord(fr.response) ? fr.response : undefined;
                        const respChars = estimateSerializedChars(fr.response);
                        if (Array.isArray(fr.parts)) {
                            for (const inner of fr.parts) {
                                if (isRecord(inner) && (isRecord(inner.inlineData) || isRecord(inner.fileData))) {
                                    mediaCount++;
                                }
                            }
                        }
                        toolResults.push({
                            call_id: callId,
                            ...(name ? { name } : {}),
                            approx_tokens: estimateTokensFromChars(respChars),
                            chars: respChars,
                            ...(body && body.error !== undefined ? { is_error: true } : {}),
                            preview:
                                previewChars > 0
                                    ? makePreview(
                                          stringifyValue(body?.output ?? body?.result ?? body?.content ?? fr.response),
                                          previewChars,
                                      )
                                    : '',
                        });
                    }
                    if (isRecord(rawPart.inlineData) || isRecord(rawPart.fileData)) {
                        mediaCount++;
                    }
                }
            }

            const chars = estimateSerializedChars(item);
            return {
                index: idx,
                role,
                approx_tokens: estimateTokensFromChars(chars),
                chars,
                preview: buildTurnPreview(texts, toolCalls, toolResults, mediaCount, hasThinking, previewChars),
                ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
                ...(toolResults.length > 0 ? { tool_results: toolResults } : {}),
                media_count: mediaCount,
                has_thinking: hasThinking,
                raw_indices: [idx, idx],
            };
        });
    },

    replaceToolResult(items, callId, replacement, rawRanges) {
        let replaced = false;
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            if (!Array.isArray(item.parts)) return;
            let nextParts: unknown[] | undefined;
            for (let j = 0; j < item.parts.length; j++) {
                const rawPart = item.parts[j];
                if (!isRecord(rawPart) || !isRecord(rawPart.functionResponse)) continue;
                const fr = rawPart.functionResponse;
                const matches = fr.id === callId || (!fr.id && fr.name === callId);
                if (matches) {
                    const nextFr: UnknownRecord = { ...fr, response: { result: replacement } };
                    if ('parts' in nextFr) delete nextFr.parts;
                    if (!nextParts) nextParts = item.parts.slice();
                    nextParts[j] = { ...rawPart, functionResponse: nextFr };
                    replaced = true;
                }
            }
            if (nextParts) {
                items[i] = { ...item, parts: nextParts };
            }
        });
        return replaced;
    },

    replaceToolInput(items, callId, replacement, rawRanges) {
        let replaced = false;
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            if (!Array.isArray(item.parts)) return;
            let nextParts: unknown[] | undefined;
            for (let j = 0; j < item.parts.length; j++) {
                const rawPart = item.parts[j];
                if (!isRecord(rawPart) || !isRecord(rawPart.functionCall)) continue;
                const fc = rawPart.functionCall;
                const matches = fc.id === callId || (!fc.id && fc.name === callId);
                if (matches) {
                    if (!nextParts) nextParts = item.parts.slice();
                    nextParts[j] = {
                        ...rawPart,
                        functionCall: { ...fc, args: { _compacted_input: replacement } },
                    };
                    replaced = true;
                }
            }
            if (nextParts) {
                items[i] = { ...item, parts: nextParts };
            }
        });
        return replaced;
    },

    stripMedia(items, rawStart, rawEnd) {
        let removed = 0;
        for (let i = rawStart; i <= rawEnd && i < items.length; i++) {
            const item = items[i];
            if (!Array.isArray(item.parts)) continue;
            let itemRemoved = 0;
            const nextParts = item.parts.map((rawPart) => {
                if (!isRecord(rawPart)) return rawPart;
                if (isRecord(rawPart.inlineData) || isRecord(rawPart.fileData)) {
                    itemRemoved++;
                    return { text: MEDIA_REMOVED_PLACEHOLDER };
                }
                if (isRecord(rawPart.functionResponse) && Array.isArray(rawPart.functionResponse.parts)) {
                    const frParts = rawPart.functionResponse.parts;
                    let frRemoved = 0;
                    const kept = frParts.filter((inner) => {
                        if (isRecord(inner) && (isRecord(inner.inlineData) || isRecord(inner.fileData))) {
                            frRemoved++;
                            return false;
                        }
                        return true;
                    });
                    if (frRemoved > 0) {
                        itemRemoved += frRemoved;
                        const updatedFr: UnknownRecord = { ...rawPart.functionResponse };
                        if (kept.length > 0) {
                            updatedFr.parts = kept;
                        } else {
                            delete updatedFr.parts;
                        }
                        return { ...rawPart, functionResponse: updatedFr };
                    }
                }
                return rawPart;
            });
            if (itemRemoved > 0) {
                items[i] = { ...item, parts: nextParts };
                removed += itemRemoved;
            }
        }
        return removed;
    },

    stripThinking(items, rawStart, rawEnd) {
        let removed = 0;
        let out = items;
        for (let i = rawStart; i <= rawEnd && i < items.length; i++) {
            const item = items[i];
            if (!Array.isArray(item.parts)) continue;
            let itemRemoved = 0;
            // Remove only `thought: true` parts; never strip `thoughtSignature` from `functionCall` parts.
            const kept = item.parts.filter((rawPart) => {
                if (isRecord(rawPart) && rawPart.thought === true) {
                    itemRemoved++;
                    return false;
                }
                return true;
            });
            if (itemRemoved > 0) {
                removed += itemRemoved;
                if (out === items) out = items.slice();
                out[i] = { ...item, parts: kept.length > 0 ? kept : [{ text: THINKING_OMITTED_PLACEHOLDER }] };
            }
        }
        return { items: out, removed };
    },

    createSummaryItem(summary, preferredRole = 'user') {
        return {
            role: preferredRole === 'assistant' ? 'model' : 'user',
            parts: [{ text: `${SUMMARY_PREFIX}\n${summary}` }],
        };
    },

    repairAlternation(items) {
        const merged: UnknownRecord[] = [];
        for (const item of items) {
            const parts = Array.isArray(item.parts) ? item.parts : [];
            if (parts.length === 0) continue;
            const prev = merged[merged.length - 1];
            if (prev && prev.role === item.role && Array.isArray(prev.parts)) {
                merged[merged.length - 1] = { ...prev, parts: [...prev.parts, ...parts] };
            } else {
                merged.push(item);
            }
        }
        return merged;
    },

    validateItems(items) {
        const issues: ValidationIssue[] = [];
        let prevRole: string | undefined;
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            const role = nonEmptyString(item.role);
            if (role !== 'user' && role !== 'model') {
                issues.push({
                    code: 'INVALID_STRUCTURE',
                    message: `Gemini content at index ${i} has invalid role "${String(item.role)}"`,
                    turn_index: i,
                });
                continue;
            }
            if (prevRole && prevRole === role) {
                issues.push({
                    code: 'INVALID_ROLE_ALTERNATION',
                    message: `Consecutive Gemini "${role}" turns at index ${i - 1} and ${i}`,
                    turn_index: i,
                });
            }
            prevRole = role;
            if (!Array.isArray(item.parts) || item.parts.length === 0) {
                issues.push({
                    code: 'EMPTY_CONTENT',
                    message: `Empty Gemini parts array at turn ${i}`,
                    turn_index: i,
                });
            }
        }
        return issues;
    },
};

// ---------------------------------------------------------------------------
// 5. AWS Bedrock Converse
// ---------------------------------------------------------------------------

function stripBedrockMediaBlocks(blocks: unknown[]): { blocks: unknown[]; removed: number } {
    let removed = 0;
    const next = blocks.map((raw) => {
        if (!isRecord(raw)) return raw;
        if (isRecord(raw.image)) {
            removed++;
            return { text: IMAGE_REMOVED_PLACEHOLDER };
        }
        if (isRecord(raw.document)) {
            removed++;
            return { text: DOCUMENT_REMOVED_PLACEHOLDER };
        }
        if (isRecord(raw.video)) {
            removed++;
            return { text: VIDEO_REMOVED_PLACEHOLDER };
        }
        if (isRecord(raw.toolResult) && Array.isArray(raw.toolResult.content)) {
            const inner = stripBedrockMediaBlocks(raw.toolResult.content);
            if (inner.removed > 0) {
                removed += inner.removed;
                return { ...raw, toolResult: { ...raw.toolResult, content: inner.blocks } };
            }
        }
        return raw;
    });
    return { blocks: next, removed };
}

function hasRealBedrockContent(blocks: unknown[]): boolean {
    return blocks.some((b) => isRecord(b) && !('cachePoint' in b));
}

const bedrockConverseAdapter: FormatAdapter = {
    format: 'bedrock-converse',
    requiresRoleAlternation: true,

    parseTurns(items, previewChars) {
        return items.map((item, idx) => {
            const role: IndexedTurn['role'] = item.role === 'assistant' ? 'assistant' : 'user';
            const texts: string[] = [];
            const toolCalls: IndexedToolCall[] = [];
            const toolResults: IndexedToolResult[] = [];
            let mediaCount = 0;
            let hasThinking = false;

            if (Array.isArray(item.content)) {
                for (const raw of item.content) {
                    if (!isRecord(raw)) continue;
                    if (typeof raw.text === 'string') {
                        texts.push(raw.text);
                    } else if (isRecord(raw.toolUse)) {
                        const tu = raw.toolUse;
                        const id = nonEmptyString(tu.toolUseId) ?? `tool_${idx}_${toolCalls.length}`;
                        const name = nonEmptyString(tu.name) ?? 'unknown';
                        const argChars = estimateSerializedChars(tu.input);
                        toolCalls.push({ id, name, approx_tokens: estimateTokensFromChars(argChars) });
                    } else if (isRecord(raw.toolResult)) {
                        const tr = raw.toolResult;
                        const callId = nonEmptyString(tr.toolUseId) ?? '';
                        const contentChars = estimateSerializedChars(tr.content);
                        if (Array.isArray(tr.content)) {
                            for (const inner of tr.content) {
                                if (
                                    isRecord(inner) &&
                                    (isRecord(inner.image) || isRecord(inner.document) || isRecord(inner.video))
                                ) {
                                    mediaCount++;
                                }
                            }
                        }
                        toolResults.push({
                            call_id: callId,
                            approx_tokens: estimateTokensFromChars(contentChars),
                            chars: contentChars,
                            ...(tr.status === 'error' ? { is_error: true } : {}),
                            preview: previewOfContentBlocks(tr.content, previewChars),
                        });
                    } else if (isRecord(raw.reasoningContent)) {
                        hasThinking = true;
                    } else if (isRecord(raw.image) || isRecord(raw.document) || isRecord(raw.video)) {
                        mediaCount++;
                    }
                }
            }

            const chars = estimateSerializedChars(item);
            return {
                index: idx,
                role,
                approx_tokens: estimateTokensFromChars(chars),
                chars,
                preview: buildTurnPreview(texts, toolCalls, toolResults, mediaCount, hasThinking, previewChars),
                ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
                ...(toolResults.length > 0 ? { tool_results: toolResults } : {}),
                media_count: mediaCount,
                has_thinking: hasThinking,
                raw_indices: [idx, idx],
            };
        });
    },

    replaceToolResult(items, callId, replacement, rawRanges) {
        let replaced = false;
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            if (!Array.isArray(item.content)) return;
            let nextContent: unknown[] | undefined;
            for (let j = 0; j < item.content.length; j++) {
                const raw = item.content[j];
                if (isRecord(raw) && isRecord(raw.toolResult) && raw.toolResult.toolUseId === callId) {
                    if (!nextContent) nextContent = item.content.slice();
                    nextContent[j] = {
                        ...raw,
                        toolResult: { ...raw.toolResult, content: [{ text: replacement }] },
                    };
                    replaced = true;
                }
            }
            if (nextContent) {
                items[i] = { ...item, content: nextContent };
            }
        });
        return replaced;
    },

    replaceToolInput(items, callId, replacement, rawRanges) {
        let replaced = false;
        forEachTargetIndex(items.length, rawRanges, (i) => {
            const item = items[i];
            if (!Array.isArray(item.content)) return;
            let nextContent: unknown[] | undefined;
            for (let j = 0; j < item.content.length; j++) {
                const raw = item.content[j];
                if (isRecord(raw) && isRecord(raw.toolUse) && raw.toolUse.toolUseId === callId) {
                    if (!nextContent) nextContent = item.content.slice();
                    nextContent[j] = {
                        ...raw,
                        toolUse: { ...raw.toolUse, input: { _compacted_input: replacement } },
                    };
                    replaced = true;
                }
            }
            if (nextContent) {
                items[i] = { ...item, content: nextContent };
            }
        });
        return replaced;
    },

    stripMedia(items, rawStart, rawEnd) {
        let removed = 0;
        for (let i = rawStart; i <= rawEnd && i < items.length; i++) {
            const item = items[i];
            if (!Array.isArray(item.content)) continue;
            const res = stripBedrockMediaBlocks(item.content);
            if (res.removed > 0) {
                items[i] = { ...item, content: res.blocks };
                removed += res.removed;
            }
        }
        return removed;
    },

    stripThinking(items, rawStart, rawEnd) {
        let removed = 0;
        let out = items;
        for (let i = rawStart; i <= rawEnd && i < items.length; i++) {
            const item = items[i];
            if (!Array.isArray(item.content)) continue;
            let itemRemoved = 0;
            const kept = item.content.filter((raw) => {
                if (isRecord(raw) && isRecord(raw.reasoningContent)) {
                    itemRemoved++;
                    return false;
                }
                return true;
            });
            if (itemRemoved > 0) {
                removed += itemRemoved;
                if (out === items) out = items.slice();
                out[i] = {
                    ...item,
                    content: hasRealBedrockContent(kept) ? kept : [{ text: THINKING_OMITTED_PLACEHOLDER }],
                };
            }
        }
        return { items: out, removed };
    },

    createSummaryItem(summary, preferredRole = 'user') {
        return {
            role: preferredRole,
            content: [{ text: `${SUMMARY_PREFIX}\n${summary}` }],
        };
    },

    repairAlternation(items) {
        const merged: UnknownRecord[] = [];
        for (const item of items) {
            const blocks = Array.isArray(item.content) ? item.content : [];
            if (!hasRealBedrockContent(blocks)) continue;
            const prev = merged[merged.length - 1];
            if (prev && prev.role === item.role && Array.isArray(prev.content)) {
                merged[merged.length - 1] = { ...prev, content: [...prev.content, ...blocks] };
            } else {
                merged.push(item);
            }
        }
        return merged;
    },

    validateItems(items) {
        const issues: ValidationIssue[] = [];
        let prevRole: string | undefined;
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            const role = nonEmptyString(item.role);
            if (role !== 'user' && role !== 'assistant') {
                issues.push({
                    code: 'INVALID_STRUCTURE',
                    message: `Bedrock Converse message at index ${i} has invalid role "${String(item.role)}"`,
                    turn_index: i,
                });
                continue;
            }
            if (prevRole && prevRole === role) {
                issues.push({
                    code: 'INVALID_ROLE_ALTERNATION',
                    message: `Consecutive Bedrock "${role}" messages at index ${i - 1} and ${i}`,
                    turn_index: i,
                });
            }
            prevRole = role;
            if (!Array.isArray(item.content) || !hasRealBedrockContent(item.content)) {
                issues.push({
                    code: 'EMPTY_CONTENT',
                    message: `Empty Bedrock content array at turn ${i}`,
                    turn_index: i,
                });
            }
        }
        return issues;
    },
};

const ADAPTERS: Record<ConversationFormat, FormatAdapter> = {
    anthropic: anthropicAdapter,
    'openai-chat': openaiChatAdapter,
    'openai-responses': openaiResponsesAdapter,
    gemini: geminiAdapter,
    'bedrock-converse': bedrockConverseAdapter,
};

export function getFormatAdapter(format: ConversationFormat): FormatAdapter {
    return ADAPTERS[format];
}
