import { unwrapConversationArray } from '../conversation-utils.js';

export type UnknownRecord = Record<string, unknown>;

export const IMAGE_REMOVED_PLACEHOLDER = '[Image removed from conversation history]';
export const DOCUMENT_REMOVED_PLACEHOLDER = '[Document removed from conversation history]';
export const VIDEO_REMOVED_PLACEHOLDER = '[Video removed from conversation history]';
export const MEDIA_REMOVED_PLACEHOLDER = '[Media removed from conversation history]';
export const THINKING_OMITTED_PLACEHOLDER = '[Thinking omitted]';
export const SUMMARY_PREFIX = '[Conversation summary]';

export function isRecord(value: unknown): value is UnknownRecord {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function nonEmptyString(value: unknown): string | undefined {
    return typeof value === 'string' && value.length > 0 ? value : undefined;
}

/**
 * Rough token estimate (~4 chars/token) used for relative sizing and context-state telemetry.
 * Avoids heavy tokenizer dependencies while staying consistent across all providers.
 */
export function estimateTokensFromChars(chars: number): number {
    if (chars <= 0) return 0;
    return Math.ceil(chars / 4);
}

const EXACT_STRING_SCAN_LIMIT = 256;

function isJsWhitespace(code: number): boolean {
    if (code <= 0x20) {
        return code === 0x20 || (code >= 0x09 && code <= 0x0d);
    }
    if (code < 0xa0) return false;
    return (
        code === 0xa0 ||
        code === 0xfeff ||
        code === 0x1680 ||
        (code >= 0x2000 && code <= 0x200a) ||
        code === 0x2028 ||
        code === 0x2029 ||
        code === 0x202f ||
        code === 0x205f ||
        code === 0x3000
    );
}

function estimateJsonStringLength(str: string): number {
    const len = str.length;
    if (len > EXACT_STRING_SCAN_LIMIT) {
        return len + 2;
    }
    let extra = 2; // opening and closing quotes
    for (let i = 0; i < len; i++) {
        const code = str.charCodeAt(i);
        if (
            code === 0x22 ||
            code === 0x5c ||
            code === 0x08 ||
            code === 0x09 ||
            code === 0x0a ||
            code === 0x0c ||
            code === 0x0d
        ) {
            extra += 1;
        } else if (code < 0x20) {
            extra += 5;
        } else if (code >= 0xd800 && code <= 0xdfff) {
            // Lone surrogates are escaped as \uXXXX by JSON.stringify; valid surrogate pairs are emitted verbatim.
            if (code <= 0xdbff && i + 1 < len) {
                const next = str.charCodeAt(i + 1);
                if (next >= 0xdc00 && next <= 0xdfff) {
                    i++;
                    continue;
                }
            }
            extra += 5;
        }
    }
    return len + extra;
}

/**
 * Returns the estimated JSON serialized length of `value`, or `-1` when `value` would be omitted
 * as an object property (or serialized as `null` inside an array).
 */
function estimateJsonLength(value: unknown, stack: Set<object>): number {
    if (value === null) return 4;
    const type = typeof value;
    if (type === 'string') return estimateJsonStringLength(value as string);
    if (type === 'number') return Number.isFinite(value as number) ? String(value).length : 4;
    if (type === 'boolean') return value ? 4 : 5;
    if (type === 'undefined' || type === 'function' || type === 'symbol') return -1;
    if (type === 'bigint') throw new TypeError('BigInt values cannot be serialized to JSON');

    const obj = value as object;
    if (stack.has(obj)) {
        throw new TypeError('Circular reference in JSON');
    }

    const maybeToJson = (obj as { toJSON?: unknown }).toJSON;
    if (typeof maybeToJson === 'function') {
        stack.add(obj);
        try {
            const converted = (maybeToJson as () => unknown).call(obj);
            return estimateJsonLength(converted, stack);
        } finally {
            stack.delete(obj);
        }
    }

    stack.add(obj);
    try {
        if (Array.isArray(obj)) {
            const len = obj.length;
            if (len === 0) return 2;
            let total = 2; // '[' and ']'
            for (let i = 0; i < len; i++) {
                if (i > 0) total += 1;
                const elemLen = estimateJsonLength(obj[i], stack);
                total += elemLen < 0 ? 4 : elemLen;
            }
            return total;
        }

        const record = obj as UnknownRecord;
        let total = 2; // '{' and '}'
        let propCount = 0;
        for (const key in record) {
            if (!Object.hasOwn(record, key)) continue;
            const prop = record[key];
            if (prop === undefined || typeof prop === 'function' || typeof prop === 'symbol') continue;
            const valLen = estimateJsonLength(prop, stack);
            if (valLen < 0) continue;
            if (propCount > 0) total += 1;
            total += estimateJsonStringLength(key) + 1 + valLen;
            propCount++;
        }
        return total;
    } finally {
        stack.delete(obj);
    }
}

const SHARED_SEEN_STACK = new Set<object>();
let sharedSeenStackInUse = false;

export function estimateSerializedChars(value: unknown): number {
    if (value === undefined || value === null) return 0;
    if (typeof value === 'string') return value.length;
    if (typeof value === 'boolean') return value ? 4 : 5;
    if (typeof value === 'number') return Number.isFinite(value) ? String(value).length : 4;
    if (typeof value !== 'object') return 0;
    const useShared = !sharedSeenStackInUse;
    const stack = useShared ? SHARED_SEEN_STACK : new Set<object>();
    if (useShared) sharedSeenStackInUse = true;
    try {
        const len = estimateJsonLength(value, stack);
        return Math.max(len, 0);
    } catch {
        return 0;
    } finally {
        if (useShared) {
            SHARED_SEEN_STACK.clear();
            sharedSeenStackInUse = false;
        }
    }
}

export function estimateTokens(value: unknown): number {
    return estimateTokensFromChars(estimateSerializedChars(value));
}

export function makePreview(text: string, maxChars = 160): string {
    if (maxChars <= 0 || text.length === 0) return '';
    const len = text.length;
    let i = 0;
    while (i < len && isJsWhitespace(text.charCodeAt(i))) {
        i++;
    }
    if (i === len) return '';

    let out = '';
    let pendingSpace = false;

    while (i < len) {
        if (isJsWhitespace(text.charCodeAt(i))) {
            pendingSpace = true;
            i++;
            while (i < len && isJsWhitespace(text.charCodeAt(i))) {
                i++;
            }
            continue;
        }

        if (out.length >= maxChars) {
            return maxChars <= 3 ? out.slice(0, maxChars) : `${out.slice(0, maxChars - 1)}…`;
        }

        if (pendingSpace) {
            out += ' ';
            pendingSpace = false;
            if (out.length >= maxChars) {
                return maxChars <= 3 ? out.slice(0, maxChars) : `${out.slice(0, maxChars - 1)}…`;
            }
        }

        const remaining = maxChars - out.length;
        const runStart = i;
        const stopAt = Math.min(len, runStart + remaining);
        while (i < stopAt && !isJsWhitespace(text.charCodeAt(i))) {
            i++;
        }
        out += text.slice(runStart, i);

        if (out.length >= maxChars && i < len && !isJsWhitespace(text.charCodeAt(i))) {
            return maxChars <= 3 ? out.slice(0, maxChars) : `${out.slice(0, maxChars - 1)}…`;
        }
    }

    return out;
}

export function makePreviewFromParts(parts: readonly string[], maxChars = 160): string {
    if (maxChars <= 0 || parts.length === 0) return '';
    if (parts.length === 1) return makePreview(parts[0], maxChars);

    let out = '';
    let pendingSpace = false;

    for (let p = 0; p < parts.length; p++) {
        const text = parts[p];
        const len = text.length;
        if (len === 0) continue;

        let i = 0;
        if (out.length > 0) {
            pendingSpace = true;
        }
        while (i < len && isJsWhitespace(text.charCodeAt(i))) {
            i++;
        }

        while (i < len) {
            if (isJsWhitespace(text.charCodeAt(i))) {
                pendingSpace = true;
                i++;
                while (i < len && isJsWhitespace(text.charCodeAt(i))) {
                    i++;
                }
                continue;
            }

            if (out.length >= maxChars) {
                return maxChars <= 3 ? out.slice(0, maxChars) : `${out.slice(0, maxChars - 1)}…`;
            }

            if (pendingSpace) {
                out += ' ';
                pendingSpace = false;
                if (out.length >= maxChars) {
                    return maxChars <= 3 ? out.slice(0, maxChars) : `${out.slice(0, maxChars - 1)}…`;
                }
            }

            const remaining = maxChars - out.length;
            const runStart = i;
            const stopAt = Math.min(len, runStart + remaining);
            while (i < stopAt && !isJsWhitespace(text.charCodeAt(i))) {
                i++;
            }
            out += text.slice(runStart, i);

            if (out.length >= maxChars && i < len && !isJsWhitespace(text.charCodeAt(i))) {
                return maxChars <= 3 ? out.slice(0, maxChars) : `${out.slice(0, maxChars - 1)}…`;
            }
        }
    }

    return out;
}

export function stringifyValue(value: unknown): string {
    if (typeof value === 'string') return value;
    if (value === undefined || value === null) return '';
    try {
        return JSON.stringify(value);
    } catch {
        return String(value);
    }
}

/**
 * Extract the mutable-style item array from any of the 3 container shapes used across llumiverse:
 * - bare array (`[...]`)
 * - wrapped array (`{ _arrayConversation: [...], _llumiverse_meta?, _llumiverse_system? }`)
 * - messages container (`{ messages: [...], system?, modelId?, _is_openai_chat_completions?, _llumiverse_meta? }`)
 */
export interface ExtractedContainer {
    kind: 'array' | 'wrapped-array' | 'messages-object';
    items: UnknownRecord[];
}

export function extractContainer(conversation: unknown): ExtractedContainer | undefined {
    if (Array.isArray(conversation)) {
        return {
            kind: 'array',
            items: conversation.filter(isRecord),
        };
    }
    const unwrapped = unwrapConversationArray<unknown>(conversation);
    if (unwrapped) {
        return {
            kind: 'wrapped-array',
            items: unwrapped.filter(isRecord),
        };
    }
    if (isRecord(conversation) && Array.isArray(conversation.messages)) {
        return {
            kind: 'messages-object',
            items: conversation.messages.filter(isRecord),
        };
    }
    return undefined;
}

/**
 * Rebuild the outer container with new items while preserving every top-level metadata/system field
 * (`_llumiverse_meta`, `_llumiverse_system`, `_is_openai_chat_completions`, `system`, `modelId`, etc.).
 */
export function rebuildContainer(original: unknown, items: UnknownRecord[]): unknown {
    if (Array.isArray(original)) {
        return items;
    }
    if (isRecord(original)) {
        if (Array.isArray(original._arrayConversation)) {
            return {
                ...original,
                _arrayConversation: items,
            };
        }
        if (Array.isArray(original.messages)) {
            return {
                ...original,
                messages: items,
            };
        }
    }
    return items;
}
