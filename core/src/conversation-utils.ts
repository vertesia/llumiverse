import type { ExecutionResponse } from '@llumiverse/common';

/**
 * Utilities for cleaning up conversation objects before storage.
 *
 * These functions strip binary data (Uint8Array) and large base64 strings
 * from conversation objects to prevent JSON.stringify corruption and reduce
 * storage bloat.
 *
 * IMPORTANT: These functions replace entire image/document/video BLOCKS with
 * text placeholders, not just the data. This ensures the conversation remains
 * valid for subsequent API calls.
 */

const IMAGE_PLACEHOLDER = '[Image removed from conversation history]';
const DOCUMENT_PLACEHOLDER = '[Document removed from conversation history]';
const VIDEO_PLACEHOLDER = '[Video removed from conversation history]';
const TEXT_TRUNCATED_MARKER = '\n\n[Content truncated - exceeded token limit]';

/** Metadata key used to store turn information in conversations */
const META_KEY = '_llumiverse_meta';

/**
 * Metadata stored in conversation objects to track turn numbers for deferred image stripping.
 */
export interface ConversationMeta {
    /** Current turn number (incremented each time a message is added) */
    turnNumber: number;
    /** Driver-specific state stored with the conversation (e.g. Claude's declared tools). */
    [key: string]: unknown;
}

/**
 * Options for stripping functions
 */
export interface StripOptions {
    /**
     * Provider hook for native protocol units that must remain byte-for-byte unchanged.
     * When true, generic media, text, and heartbeat cleanup does not descend into the value.
     */
    preserveSubtree?: (value: unknown) => boolean;
    /**
     * Number of turns to keep images before stripping.
     * - Infinity or undefined: Never strip (default — callers must opt in)
     * - 0: Strip immediately
     * - N > 0: Keep images for N turns, then strip
     */
    keepForTurns?: number;
    /**
     * Current turn number. Used with keepForTurns to determine when to strip.
     * If not provided, will be read from conversation metadata.
     */
    currentTurn?: number;
    /**
     * Maximum tokens for text content in tool results.
     * Text exceeding this limit will be truncated.
     * - undefined/0: No truncation (default)
     * - N > 0: Truncate text to approximately N tokens (~4 chars/token)
     */
    textMaxTokens?: number;
    /**
     * Number of most-recent messages to leave untouched when truncating large
     * text (the active working set). Only messages OLDER than the last
     * `keepRecentMessages` entries get their large strings truncated to
     * `textMaxTokens`. Requires a conversation with a `messages` array.
     * - undefined/0: No turn awareness — truncate every large string (legacy).
     * - N > 0: Keep the last N messages full; truncate older ones.
     */
    keepRecentMessages?: number;
}

/**
 * Check if an object is a Bedrock image block: { image: { source: { bytes: Uint8Array } } }
 */
function isBedrockImageBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (!o.image || typeof o.image !== 'object') return false;
    const img = o.image as Record<string, unknown>;
    if (!img.source || typeof img.source !== 'object') return false;
    const src = img.source as Record<string, unknown>;
    return src.bytes instanceof Uint8Array;
}

/**
 * Check if an object is a serialized Bedrock image block (Uint8Array converted to base64)
 */
function isSerializedBedrockImageBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (!o.image || typeof o.image !== 'object') return false;
    const img = o.image as Record<string, unknown>;
    if (!img.source || typeof img.source !== 'object') return false;
    const src = img.source as Record<string, unknown>;
    // Check for our serialized format: bytes: { _base64: string }
    if (!src.bytes || typeof src.bytes !== 'object') return false;
    const bytes = src.bytes as Record<string, unknown>;
    return typeof bytes._base64 === 'string';
}

/**
 * Check if an object is a Bedrock document block: { document: { source: { bytes: Uint8Array } } }
 */
function isBedrockDocumentBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (!o.document || typeof o.document !== 'object') return false;
    const doc = o.document as Record<string, unknown>;
    if (!doc.source || typeof doc.source !== 'object') return false;
    const src = doc.source as Record<string, unknown>;
    return src.bytes instanceof Uint8Array;
}

/**
 * Check if an object is a serialized Bedrock document block
 */
function isSerializedBedrockDocumentBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (!o.document || typeof o.document !== 'object') return false;
    const doc = o.document as Record<string, unknown>;
    if (!doc.source || typeof doc.source !== 'object') return false;
    const src = doc.source as Record<string, unknown>;
    // Check for our serialized format: bytes: { _base64: string }
    if (!src.bytes || typeof src.bytes !== 'object') return false;
    const bytes = src.bytes as Record<string, unknown>;
    return typeof bytes._base64 === 'string';
}

/**
 * Check if an object is a Bedrock video block: { video: { source: { bytes: Uint8Array } } }
 */
function isBedrockVideoBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (!o.video || typeof o.video !== 'object') return false;
    const vid = o.video as Record<string, unknown>;
    if (!vid.source || typeof vid.source !== 'object') return false;
    const src = vid.source as Record<string, unknown>;
    return src.bytes instanceof Uint8Array;
}

/**
 * Check if an object is a serialized Bedrock video block
 */
function isSerializedBedrockVideoBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (!o.video || typeof o.video !== 'object') return false;
    const vid = o.video as Record<string, unknown>;
    if (!vid.source || typeof vid.source !== 'object') return false;
    const src = vid.source as Record<string, unknown>;
    // Check for our serialized format: bytes: { _base64: string }
    if (!src.bytes || typeof src.bytes !== 'object') return false;
    const bytes = src.bytes as Record<string, unknown>;
    return typeof bytes._base64 === 'string';
}

function isBedrockRedactedReasoningBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const reasoningContent = (obj as Record<string, unknown>).reasoningContent;
    if (typeof reasoningContent !== 'object' || reasoningContent === null) return false;
    const redacted = (reasoningContent as Record<string, unknown>).redactedContent;
    if (redacted instanceof Uint8Array) return true;
    return (
        typeof redacted === 'object' &&
        redacted !== null &&
        typeof (redacted as Record<string, unknown>)._base64 === 'string'
    );
}

/**
 * Check if an object is an OpenAI image_url block with base64 data
 */
function isOpenAIBase64ImageBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (o.type !== 'image_url') return false;
    if (!o.image_url || typeof o.image_url !== 'object') return false;
    const imgUrl = o.image_url as Record<string, unknown>;
    return typeof imgUrl.url === 'string' && imgUrl.url.startsWith('data:image/') && imgUrl.url.includes(';base64,');
}

function isBase64DataUrl(value: unknown, prefix = 'data:'): boolean {
    return typeof value === 'string' && value.startsWith(prefix) && value.includes(';base64,');
}

/**
 * Check if an object is an OpenAI Responses image block: { type: "input_image", image_url: "data:image/...;base64,..." }.
 *
 * Distinct from the Chat Completions `image_url` block above - the Responses API keeps the data
 * URL in a plain string field. Without this, the generic string walker would blank the URL in
 * place and leave behind an `input_image` block the API rejects.
 */
function isOpenAIResponsesBase64ImageBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    return o.type === 'input_image' && isBase64DataUrl(o.image_url, 'data:image/');
}

/**
 * Check if an object is an OpenAI Responses file block: { type: "input_file", file_data: "data:...;base64,..." }
 */
function isOpenAIResponsesBase64FileBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    return o.type === 'input_file' && isBase64DataUrl(o.file_data);
}

/**
 * Check if an object is an Anthropic base64 image block: { type: "image", source: { type: "base64", data: "...", media_type: "..." } }
 */
function isAnthropicBase64ImageBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (o.type !== 'image') return false;
    if (!o.source || typeof o.source !== 'object') return false;
    const src = o.source as Record<string, unknown>;
    return src.type === 'base64' && typeof src.data === 'string';
}

/**
 * Check if an object is an Anthropic base64 document block: { type: "document", source: { type: "base64", data: "...", media_type: "..." } }
 */
function isAnthropicBase64DocumentBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (o.type !== 'document') return false;
    if (!o.source || typeof o.source !== 'object') return false;
    const src = o.source as Record<string, unknown>;
    return src.type === 'base64' && typeof src.data === 'string';
}

/**
 * Check if an object is a Gemini inlineData block with large base64 data
 */
function isGeminiInlineDataBlock(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;
    const o = obj as Record<string, unknown>;
    if (!o.inlineData || typeof o.inlineData !== 'object') return false;
    const inlineData = o.inlineData as Record<string, unknown>;
    return typeof inlineData.data === 'string' && (inlineData.data as string).length > 1000;
}

/**
 * Convert Uint8Array to base64 string for safe JSON serialization.
 */
function uint8ArrayToBase64(bytes: Uint8Array): string {
    let binary = '';
    for (let i = 0; i < bytes.byteLength; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
}

/**
 * Convert base64 string back to Uint8Array.
 */
function base64ToUint8Array(base64: string): Uint8Array {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
}

/**
 * Get metadata from a conversation object, or return defaults.
 */
export function getConversationMeta(conversation: unknown): ConversationMeta {
    if (typeof conversation === 'object' && conversation !== null) {
        const meta = (conversation as Record<string, unknown>)[META_KEY];
        if (meta && typeof meta === 'object') {
            return meta as ConversationMeta;
        }
    }
    return { turnNumber: 0 };
}

/** Key used to wrap array conversations to preserve their type through JSON serialization */
const ARRAY_WRAPPER_KEY = '_arrayConversation';

/**
 * Whether a driver has stored the tools this conversation declared: Claude conversations that track tool changes
 * (`claude_tools`). Until then, the next request declares the conversation's tools and is the only one that reads
 * `ExecutionOptions.standby_tools`, so a caller can leave them out of every other request.
 */
export function conversationDeclaresTools(conversation: unknown): boolean {
    const declared = (getConversationMeta(conversation).claude_tools as { declared?: unknown } | undefined)?.declared;
    return Array.isArray(declared);
}

/**
 * Set metadata on a conversation object, keeping fields a driver stored there (e.g. Claude's declared tools).
 * Arrays are wrapped in an object to preserve their type through JSON serialization.
 */
export function setConversationMeta(conversation: unknown, meta: ConversationMeta): unknown {
    if (Array.isArray(conversation)) {
        // Wrap arrays in an object to preserve their array nature through JSON serialization
        return { [ARRAY_WRAPPER_KEY]: conversation, [META_KEY]: meta };
    }
    if (typeof conversation === 'object' && conversation !== null) {
        const existing = (conversation as Record<string, unknown>)[META_KEY];
        return { ...(conversation as object), [META_KEY]: { ...(existing as object | undefined), ...meta } };
    }
    return conversation;
}

/**
 * Unwrap a conversation array that was wrapped by setConversationMeta.
 * If the conversation is not a wrapped array, returns undefined.
 * Use this to extract the actual message array from a conversation object.
 */
export function unwrapConversationArray<T = unknown>(conversation: unknown): T[] | undefined {
    if (typeof conversation === 'object' && conversation !== null) {
        const c = conversation as Record<string, unknown>;
        if (Array.isArray(c[ARRAY_WRAPPER_KEY])) {
            return c[ARRAY_WRAPPER_KEY] as T[];
        }
    }
    return undefined;
}

/**
 * Increment the turn number in a conversation and return the updated conversation.
 */
export function incrementConversationTurn(conversation: unknown): unknown {
    const meta = getConversationMeta(conversation);
    return setConversationMeta(conversation, { ...meta, turnNumber: meta.turnNumber + 1 });
}

/**
 * Strip binary data (Uint8Array) from conversation to prevent JSON.stringify corruption.
 *
 * When Uint8Array is passed through JSON.stringify, it gets corrupted into an object
 * like { "0": 137, "1": 80, ... } instead of proper binary data. This breaks
 * subsequent API calls that expect binary data.
 *
 * This function either:
 * - Serializes images to base64 for safe storage (keepForTurns = Infinity, default)
 * - Strips images immediately (keepForTurns = 0)
 * - Strips images after N turns
 *
 * A subtree `preserveSubtree` matches is serialized for storage rather than stripped.
 *
 * @param obj The conversation object to strip binary data from
 * @param options Optional settings for turn-based stripping
 * @returns A new object with binary content handled appropriately
 */
export function stripBinaryFromConversation(obj: unknown, options?: StripOptions): unknown {
    const { keepForTurns = Infinity } = options ?? {};
    const currentTurn = options?.currentTurn ?? getConversationMeta(obj).turnNumber;

    // If we should keep images and haven't exceeded the turn threshold,
    // serialize Uint8Array to base64 for safe JSON storage
    if (keepForTurns > 0 && currentTurn < keepForTurns) {
        return serializeBinaryForStorage(obj);
    }

    // Strip all binary/serialized images
    return stripBinaryFromConversationInternal(obj, options?.preserveSubtree);
}

/**
 * Serialize Uint8Array to base64 for safe JSON storage, preserving the image structure.
 */
function serializeBinaryForStorage(obj: unknown): unknown {
    if (obj === null || obj === undefined) return obj;

    if (obj instanceof Uint8Array) {
        return { _base64: uint8ArrayToBase64(obj) };
    }

    if (Array.isArray(obj)) {
        return obj.map((item) => serializeBinaryForStorage(item));
    }

    if (typeof obj === 'object') {
        const result: Record<string, unknown> = {};
        for (const [key, value] of Object.entries(obj)) {
            result[key] = serializeBinaryForStorage(value);
        }
        return result;
    }

    return obj;
}

/**
 * Restore Uint8Array from base64 serialization.
 * Call this before sending conversation to API if images were preserved.
 */
export function deserializeBinaryFromStorage(obj: unknown): unknown {
    if (obj === null || obj === undefined) return obj;

    // Check for our serialized format
    if (typeof obj === 'object' && obj !== null) {
        const o = obj as Record<string, unknown>;
        if (typeof o._base64 === 'string' && Object.keys(o).length === 1) {
            return base64ToUint8Array(o._base64);
        }
    }

    if (Array.isArray(obj)) {
        return obj.map((item) => deserializeBinaryFromStorage(item));
    }

    if (typeof obj === 'object') {
        const result: Record<string, unknown> = {};
        for (const [key, value] of Object.entries(obj)) {
            result[key] = deserializeBinaryFromStorage(value);
        }
        return result;
    }

    return obj;
}

function stripBinaryFromConversationInternal(obj: unknown, preserveSubtree?: (value: unknown) => boolean): unknown {
    if (obj === null || obj === undefined) return obj;
    if (preserveSubtree?.(obj)) return serializeBinaryForStorage(obj);

    if (isBedrockRedactedReasoningBlock(obj)) {
        return serializeBinaryForStorage(obj);
    }

    // Handle Uint8Array directly
    if (obj instanceof Uint8Array) {
        return IMAGE_PLACEHOLDER;
    }

    // Handle our serialized format
    if (typeof obj === 'object' && obj !== null) {
        const o = obj as Record<string, unknown>;
        if (typeof o._base64 === 'string' && Object.keys(o).length === 1) {
            return IMAGE_PLACEHOLDER;
        }
    }

    if (Array.isArray(obj)) {
        return obj.map((item) => {
            if (preserveSubtree?.(item)) return serializeBinaryForStorage(item);
            // Replace entire Bedrock image/document/video blocks with text blocks
            if (isBedrockImageBlock(item) || isSerializedBedrockImageBlock(item)) {
                return { text: IMAGE_PLACEHOLDER };
            }
            if (isBedrockDocumentBlock(item) || isSerializedBedrockDocumentBlock(item)) {
                return { text: DOCUMENT_PLACEHOLDER };
            }
            if (isBedrockVideoBlock(item) || isSerializedBedrockVideoBlock(item)) {
                return { text: VIDEO_PLACEHOLDER };
            }
            return stripBinaryFromConversationInternal(item, preserveSubtree);
        });
    }

    if (typeof obj === 'object') {
        const result: Record<string, unknown> = {};
        for (const [key, value] of Object.entries(obj)) {
            // Preserve metadata
            if (key === META_KEY) {
                result[key] = value;
            } else {
                result[key] = stripBinaryFromConversationInternal(value, preserveSubtree);
            }
        }
        return result;
    }

    return obj;
}

/**
 * Strip large base64 image data from conversation to reduce storage bloat.
 *
 * While base64 strings survive JSON.stringify (unlike Uint8Array), they can
 * significantly bloat conversation storage. This function replaces entire
 * image blocks with text placeholders:
 * - OpenAI: { type: "image_url", image_url: { url: "data:..." } } → { type: "text", text: "[placeholder]" }
 * - Gemini: { inlineData: { data: "...", mimeType: "..." } } → { text: "[placeholder]" }
 *
 * @param obj The conversation object to strip base64 images from
 * @param options Optional settings for turn-based stripping
 * @returns A new object with image blocks replaced with text placeholders
 */
export function stripBase64ImagesFromConversation(obj: unknown, options?: StripOptions): unknown {
    const { keepForTurns = Infinity } = options ?? {};
    const currentTurn = options?.currentTurn ?? getConversationMeta(obj).turnNumber;

    // If we should keep images and haven't exceeded the turn threshold, don't strip
    // (base64 strings are already safe for JSON serialization)
    if (keepForTurns > 0 && currentTurn < keepForTurns) {
        return obj;
    }

    return stripBase64ImagesFromConversationInternal(obj, options?.preserveSubtree);
}

function stripBase64ImagesFromConversationInternal(
    obj: unknown,
    preserveSubtree?: (value: unknown) => boolean,
): unknown {
    if (obj === null || obj === undefined) return obj;
    if (preserveSubtree?.(obj)) return obj;

    // Handle base64 data URL string directly
    if (typeof obj === 'string' && obj.startsWith('data:image/') && obj.includes(';base64,')) {
        return IMAGE_PLACEHOLDER;
    }

    if (Array.isArray(obj)) {
        return obj.map((item) => {
            // Replace entire OpenAI image_url blocks with text blocks
            if (isOpenAIBase64ImageBlock(item)) {
                return { type: 'text', text: IMAGE_PLACEHOLDER };
            }
            // Same for the OpenAI Responses shapes, in a message's content or a tool result's output
            if (isOpenAIResponsesBase64ImageBlock(item)) {
                return { type: 'input_text', text: IMAGE_PLACEHOLDER };
            }
            if (isOpenAIResponsesBase64FileBlock(item)) {
                return { type: 'input_text', text: DOCUMENT_PLACEHOLDER };
            }
            // Replace entire Gemini inlineData blocks with text blocks
            if (isGeminiInlineDataBlock(item)) {
                return { text: IMAGE_PLACEHOLDER };
            }
            // Replace Anthropic base64 image blocks with text blocks
            if (isAnthropicBase64ImageBlock(item)) {
                return { type: 'text', text: IMAGE_PLACEHOLDER };
            }
            // Replace Anthropic base64 document blocks with text blocks
            if (isAnthropicBase64DocumentBlock(item)) {
                return { type: 'text', text: DOCUMENT_PLACEHOLDER };
            }
            return stripBase64ImagesFromConversationInternal(item, preserveSubtree);
        });
    }

    if (typeof obj === 'object') {
        const result: Record<string, unknown> = {};
        for (const [key, value] of Object.entries(obj)) {
            // Preserve metadata
            if (key === META_KEY) {
                result[key] = value;
            } else {
                result[key] = stripBase64ImagesFromConversationInternal(value, preserveSubtree);
            }
        }
        return result;
    }

    return obj;
}

/** Approximate characters per token for text truncation */
const CHARS_PER_TOKEN = 4;

/**
 * Truncate large text content in conversation to reduce storage and context bloat.
 *
 * This function finds text strings in tool results and truncates them if they
 * exceed the specified token limit (using ~4 chars/token estimate).
 *
 * Works with:
 * - Bedrock: toolResult.content[].text
 * - OpenAI: tool message content (string)
 * - Gemini: function response content
 *
 * @param obj The conversation object to truncate text in
 * @param options Options including textMaxTokens
 * @returns A new object with large text content truncated
 */
export function truncateLargeTextInConversation(obj: unknown, options?: StripOptions): unknown {
    const maxTokens = options?.textMaxTokens;

    // If no max tokens specified or 0, don't truncate
    if (!maxTokens || maxTokens <= 0) {
        return obj;
    }

    const maxChars = maxTokens * CHARS_PER_TOKEN;
    const keepRecent = options?.keepRecentMessages;

    // Turn-aware path: keep the most recent `keepRecent` messages untouched (the
    // agent's active working set — the file it just read/wrote, latest
    // diagnostics) and truncate large strings only in older messages. This lets
    // callers use an aggressive cap without blinding the model to current work.
    if (keepRecent && keepRecent > 0) {
        const messages = getConversationMessages(obj);
        if (messages && messages.length > keepRecent) {
            const cutoff = messages.length - keepRecent;
            const truncated = messages.map((m, i) =>
                i < cutoff ? truncateLargeTextInternal(m, maxChars, options?.preserveSubtree) : m,
            );
            return setConversationMessages(obj, truncated);
        }
        // No identifiable messages array, or short conversation: leave it full.
        return obj;
    }

    // Legacy path: truncate every large string in the conversation.
    return truncateLargeTextInternal(obj, maxChars, options?.preserveSubtree);
}

/**
 * Extract the message history array from a conversation object, handling the
 * `{ messages: [...] }` shape (Claude/OpenAI), the wrapped-array shape, and a
 * plain array. Returns undefined when no message array is identifiable.
 */
function getConversationMessages(obj: unknown): unknown[] | undefined {
    if (Array.isArray(obj)) return obj;
    const wrapped = unwrapConversationArray(obj);
    if (wrapped) return wrapped;
    if (typeof obj === 'object' && obj !== null) {
        const messages = (obj as Record<string, unknown>).messages;
        if (Array.isArray(messages)) return messages;
    }
    return undefined;
}

/**
 * Rebuild a conversation with a new message array, matching the shape returned
 * by getConversationMessages.
 */
function setConversationMessages(obj: unknown, messages: unknown[]): unknown {
    if (Array.isArray(obj)) return messages;
    if (unwrapConversationArray(obj)) {
        return { ...(obj as object), [ARRAY_WRAPPER_KEY]: messages };
    }
    if (typeof obj === 'object' && obj !== null) {
        return { ...(obj as object), messages };
    }
    return obj;
}

function shouldPreserveMediaPayload(obj: unknown): boolean {
    if (typeof obj !== 'object' || obj === null) return false;

    const o = obj as Record<string, unknown>;

    // Preserved Bedrock binary blocks and their serialized storage wrapper.
    if (
        isBedrockImageBlock(obj) ||
        isSerializedBedrockImageBlock(obj) ||
        isBedrockDocumentBlock(obj) ||
        isSerializedBedrockDocumentBlock(obj) ||
        isBedrockVideoBlock(obj) ||
        isSerializedBedrockVideoBlock(obj)
    ) {
        return true;
    }

    if (typeof o._base64 === 'string' && Object.keys(o).length === 1) {
        return true;
    }

    // Preserved base64 media payloads for OpenAI, Gemini, and Anthropic/Claude.
    if (
        isOpenAIBase64ImageBlock(obj) ||
        isOpenAIResponsesBase64ImageBlock(obj) ||
        isOpenAIResponsesBase64FileBlock(obj) ||
        isGeminiInlineDataBlock(obj) ||
        isAnthropicBase64ImageBlock(obj) ||
        isAnthropicBase64DocumentBlock(obj)
    ) {
        return true;
    }

    return false;
}

function truncateLargeTextInternal(
    obj: unknown,
    maxChars: number,
    preserveSubtree?: (value: unknown) => boolean,
): unknown {
    if (obj === null || obj === undefined) return obj;
    if (preserveSubtree?.(obj)) return obj;

    // Truncate large strings
    if (typeof obj === 'string') {
        if (obj.startsWith('data:image/') && obj.includes(';base64,')) {
            return obj;
        }
        if (obj.length > maxChars) {
            // Don't cut through a surrogate pair: substring() slices at a UTF-16
            // code-unit index, so a boundary that lands between the two halves of
            // a non-BMP character (emoji, CJK-ext, …) leaves a lone high surrogate.
            // That is invalid Unicode — it can't be UTF-8 encoded losslessly and
            // strict JSON parsers (e.g. Vertex/Gemini) reject the request body as
            // "The input data is not valid json". Step back one unit in that case.
            let end = maxChars;
            const lastUnit = obj.charCodeAt(end - 1);
            if (lastUnit >= 0xd800 && lastUnit <= 0xdbff) {
                end -= 1;
            }
            return obj.substring(0, end) + TEXT_TRUNCATED_MARKER;
        }
        return obj;
    }

    if (Array.isArray(obj)) {
        return obj.map((item) => truncateLargeTextInternal(item, maxChars, preserveSubtree));
    }

    if (typeof obj === 'object') {
        if (shouldPreserveMediaPayload(obj)) {
            return obj;
        }
        const record = obj as Record<string, unknown>;
        const carriesJsonArgs = isToolCallArgumentsCarrier(record);
        const result: Record<string, unknown> = {};
        for (const [key, value] of Object.entries(record)) {
            // Preserve metadata without truncation
            if (key === META_KEY || isProtocolIdentifierField(key)) {
                result[key] = value;
            } else if (carriesJsonArgs && key === 'arguments' && typeof value === 'string') {
                result[key] = truncateSerializedJsonArguments(value, maxChars, preserveSubtree);
            } else {
                result[key] = truncateLargeTextInternal(value, maxChars, preserveSubtree);
            }
        }
        return result;
    }

    return obj;
}

/**
 * OpenAI Responses (`function_call`, `mcp_call`) and Chat Completions (`tool_calls[].function`)
 * store tool call `arguments` as a JSON-encoded string. Raw-slicing that string leaves unclosed
 * quotes/braces and literal newlines, which strict endpoints (e.g. Vertex Meta Responses API)
 * reject with `400 \`arguments\` must be valid JSON` on replay.
 */
function isToolCallArgumentsCarrier(record: Record<string, unknown>): boolean {
    return (
        typeof record.arguments === 'string' &&
        (record.type === 'function_call' || record.type === 'mcp_call' || typeof record.name === 'string')
    );
}

function truncateSerializedJsonArguments(
    raw: string,
    maxChars: number,
    preserveSubtree?: (value: unknown) => boolean,
): string {
    if (raw.length <= maxChars) {
        return raw;
    }
    try {
        const parsed: unknown = JSON.parse(raw);
        const truncated = truncateLargeTextInternal(parsed, maxChars, preserveSubtree);
        return JSON.stringify(truncated);
    } catch {
        // Not valid JSON already; leave untouched rather than appending a raw marker that corrupts structure.
        return raw;
    }
}

const PROTOCOL_IDENTIFIER_FIELDS = new Set([
    'role',
    'type',
    'id',
    'name',
    'modelId',
    'tool_use_id',
    'toolUseId',
    'call_id',
    'signature',
    'thoughtSignature',
    'encrypted_content',
    '_base64',
]);

function isProtocolIdentifierField(key: string): boolean {
    return PROTOCOL_IDENTIFIER_FIELDS.has(key);
}

const HEARTBEAT_OPEN_TAG = '<heartbeat>';
const HEARTBEAT_CLOSE_TAG = '</heartbeat>';
const HEARTBEAT_PLACEHOLDER = '[Heartbeat removed from conversation history]';

/**
 * Strip heartbeat status messages from conversation to reduce context bloat.
 *
 * Heartbeat messages are periodic workstream status updates injected by the
 * workstream management system. They are wrapped with `<heartbeat>...</heartbeat>`
 * tags at the point of injection.
 *
 * This function recursively walks the conversation and replaces any string
 * wrapped in heartbeat tags with a short placeholder.
 *
 * @param obj The conversation object to strip heartbeats from
 * @param options Optional settings for turn-based stripping (default keepForTurns: 1)
 * @returns A new object with old heartbeat messages replaced
 */
export function stripHeartbeatsFromConversation(obj: unknown, options?: StripOptions): unknown {
    const { keepForTurns = 1 } = options ?? {};
    const currentTurn = options?.currentTurn ?? getConversationMeta(obj).turnNumber;

    // If keepForTurns is Infinity, never strip
    if (keepForTurns === Infinity) {
        return obj;
    }

    // Keep heartbeats if we haven't exceeded the turn threshold
    if (keepForTurns > 0 && currentTurn < keepForTurns) {
        return obj;
    }

    return stripHeartbeatsInternal(obj, options?.preserveSubtree);
}

function stripHeartbeatsInternal(obj: unknown, preserveSubtree?: (value: unknown) => boolean): unknown {
    if (obj === null || obj === undefined) return obj;
    if (preserveSubtree?.(obj)) return obj;

    // Replace heartbeat-tagged strings with placeholder
    if (typeof obj === 'string') {
        if (obj.startsWith(HEARTBEAT_OPEN_TAG) && obj.endsWith(HEARTBEAT_CLOSE_TAG)) {
            return HEARTBEAT_PLACEHOLDER;
        }
        return obj;
    }

    if (Array.isArray(obj)) {
        return obj.map((item) => stripHeartbeatsInternal(item, preserveSubtree));
    }

    if (typeof obj === 'object') {
        const result: Record<string, unknown> = {};
        for (const [key, value] of Object.entries(obj)) {
            // Preserve metadata
            if (key === META_KEY) {
                result[key] = value;
            } else {
                result[key] = stripHeartbeatsInternal(value, preserveSubtree);
            }
        }
        return result;
    }

    return obj;
}

/** Sanitize provider envelopes only. Results, tool arguments and error data are application-owned. */
export function stripAudioFromCompletion<T extends ExecutionResponse>(completion: T): T {
    return {
        ...completion,
        prompt: stripAudioPayloads(completion.prompt),
        ...(completion.conversation !== undefined && { conversation: stripAudioPayloads(completion.conversation) }),
        ...(completion.original_response !== undefined && {
            original_response: stripAudioPayloads(completion.original_response),
        }),
    };
}

/**
 * Visit only provider message/content positions, never arbitrary object subtrees. In particular,
 * JSON results, function arguments, tool responses, schemas and provider extension data are opaque.
 * Unchanged objects retain their identity (including SDK response instances).
 */
export function stripAudioPayloads<T>(value: T): T {
    return audioEnvelope(value) as T;
}

function audioRecord(value: unknown): value is Record<string, unknown> {
    return value !== null && typeof value === 'object' && !Array.isArray(value) && !ArrayBuffer.isView(value);
}

function mapAudioArray(value: unknown, map: (item: unknown) => unknown): unknown {
    if (!Array.isArray(value)) return value;
    const mapped = value.map(map);
    return mapped.some((item, index) => item !== value[index]) ? mapped : value;
}

function mapAudioField(value: unknown, key: string, map: (item: unknown) => unknown): unknown {
    if (!audioRecord(value) || !(key in value)) return value;
    const mapped = map(value[key]);
    return mapped === value[key] ? value : { ...value, [key]: mapped };
}

function audioBlock(value: unknown): unknown {
    if (!audioRecord(value)) return value;
    const inline = value.inlineData;
    if (audioRecord(inline) && typeof inline.mimeType === 'string' && inline.mimeType.startsWith('audio/')) {
        return { text: '[Audio file omitted from history]' };
    }
    if (value.type === 'input_audio' && audioRecord(value.input_audio)) {
        return { type: 'text', text: '[Audio file omitted from history]' };
    }
    // The Responses form carries the audio in a data URL; its placeholder must be a Responses text part.
    if (value.type === 'input_audio' && typeof value.audio_url === 'string') {
        return { type: 'input_text', text: '[Audio file omitted from history]' };
    }
    const audio = value.audio;
    if (audioRecord(audio) && audioRecord(audio.source) && audio.source.bytes !== undefined) {
        return { text: '[Audio file omitted from history]' };
    }
    // Gemini function-response media is separate from its application-owned `response` object.
    return mapAudioField(value, 'functionResponse', (response) =>
        mapAudioField(response, 'parts', (parts) => mapAudioArray(parts, audioBlock)),
    );
}

function audioMessage(value: unknown): unknown {
    if (!audioRecord(value) || typeof value.role !== 'string') return value;
    let message = mapAudioField(value, 'parts', (parts) => mapAudioArray(parts, audioBlock));
    message = mapAudioField(message, 'content', (content) => mapAudioArray(content, audioBlock));
    if (value.role === 'assistant' && audioRecord(value.audio) && typeof value.audio.data === 'string') {
        const { data: _data, ...metadata } = value.audio;
        return { ...(message as Record<string, unknown>), audio: metadata };
    }
    return message;
}

function audioEnvelope(value: unknown): unknown {
    if (Array.isArray(value)) return mapAudioArray(value, audioMessage);
    let envelope = value;
    for (const key of ['messages', 'contents', '_arrayConversation']) {
        envelope = mapAudioField(envelope, key, (messages) => mapAudioArray(messages, audioMessage));
    }
    envelope = mapAudioField(envelope, 'system', audioMessage);
    envelope = mapAudioField(envelope, 'candidates', (candidates) =>
        mapAudioArray(candidates, (candidate) =>
            mapAudioField(candidate, 'content', (content) =>
                // Gemini response content may omit its role.
                mapAudioField(content, 'parts', (parts) => mapAudioArray(parts, audioBlock)),
            ),
        ),
    );
    envelope = mapAudioField(envelope, 'choices', (choices) =>
        mapAudioArray(choices, (choice) => mapAudioField(choice, 'message', audioMessage)),
    );
    envelope = mapAudioField(envelope, 'output', (output) =>
        Array.isArray(output) ? mapAudioArray(output, audioMessage) : mapAudioField(output, 'message', audioMessage),
    );
    return envelope;
}
