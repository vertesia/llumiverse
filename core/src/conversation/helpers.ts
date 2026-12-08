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

export function estimateSerializedChars(value: unknown): number {
    if (value === undefined || value === null) return 0;
    if (typeof value === 'string') return value.length;
    try {
        return JSON.stringify(value).length;
    } catch {
        return 0;
    }
}

export function estimateTokens(value: unknown): number {
    return estimateTokensFromChars(estimateSerializedChars(value));
}

export function makePreview(text: string, maxChars = 160): string {
    const normalized = text.replace(/\s+/g, ' ').trim();
    if (normalized.length <= maxChars) return normalized;
    if (maxChars <= 3) return normalized.slice(0, maxChars);
    return `${normalized.slice(0, maxChars - 1)}…`;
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

export function deepClone<T>(value: T): T {
    return structuredClone(value);
}
