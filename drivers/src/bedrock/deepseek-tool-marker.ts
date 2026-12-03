import type { ContentBlock } from '@aws-sdk/client-bedrock-runtime';

/**
 * DeepSeek V3.2 opens a tool call with this token. Bedrock Converse returns the call as a structured `toolUse`
 * block, but leaves the opening token at the end of the text block before it. Shown to users it is noise; replayed
 * in history next to Bedrock's own rendering of the same call, the model sees the token twice per call.
 */
export const DEEPSEEK_TOOL_CALL_MARKER = '<｜DSML｜function_calls';

const WHITESPACE = /\s/u;

/** Whether the model is a DeepSeek model, the only family that leaks this marker. */
export function leaksDeepSeekToolCallMarker(model: string): boolean {
    return model.toLowerCase().includes('deepseek');
}

/** Removes leaked tool-call markers, and the whitespace before them, from the end of a text block. */
export function stripDeepSeekToolCallMarker(text: string): string {
    const run = trailingRun(text, text.length);
    return run.hasMarker ? text.slice(0, run.start) : text;
}

/** Strips leaked markers from an assistant message's text blocks, dropping blocks that held only a marker. */
export function stripDeepSeekToolCallMarkers(content: ContentBlock[]): ContentBlock[] {
    if (!content.some((block) => block.text?.includes(DEEPSEEK_TOOL_CALL_MARKER))) return content;
    return content.flatMap((block) => {
        if (typeof block.text !== 'string' || !block.text.includes(DEEPSEEK_TOOL_CALL_MARKER)) return [block];
        const text = stripDeepSeekToolCallMarker(block.text);
        if (text === block.text) return [block];
        return text ? [{ text }] : [];
    });
}

/**
 * Holds back streamed text that may be the start of a leaked marker, per content block. Bedrock splits the marker
 * across deltas (`"…\n\n<"` then `"｜DSML｜function_calls"`), so it cannot be stripped from one delta alone. Held
 * text that turns out not to be a marker is released by the next delta or when its block stops.
 */
export class DeepSeekToolCallMarkerFilter {
    private readonly held = new Map<number, string>();

    /** Returns the text that can be shown now. */
    push(index: number, text: string): string {
        const combined = (this.held.get(index) ?? '') + text;
        const keep = heldSuffixStart(combined);
        this.held.set(index, combined.slice(keep));
        return combined.slice(0, keep);
    }

    /** Releases what the block still holds, without a leaked marker at its end. */
    stop(index: number): string {
        const held = this.held.get(index) ?? '';
        this.held.delete(index);
        return held.includes(DEEPSEEK_TOOL_CALL_MARKER) ? stripDeepSeekToolCallMarker(held) : held;
    }

    /** Releases every block's held text, for a message that ends without stopping all its blocks. */
    flush(): string {
        return [...this.held.keys()]
            .sort((left, right) => left - right)
            .map((index) => this.stop(index))
            .join('');
    }
}

/**
 * Where the held suffix starts: a partial marker at the end, and every marker and whitespace character before it.
 * Trailing whitespace is held even without a marker, because a marker may still follow in the next delta.
 */
function heldSuffixStart(text: string): number {
    const lastOpen = text.lastIndexOf('<');
    const end = lastOpen !== -1 && DEEPSEEK_TOOL_CALL_MARKER.startsWith(text.slice(lastOpen)) ? lastOpen : text.length;
    return trailingRun(text, end).start;
}

/**
 * The run of whitespace and whole markers that ends at `end`. Scans backwards in one pass: an end-anchored regex
 * would retry from every position of a long whitespace run.
 */
function trailingRun(text: string, end: number): { start: number; hasMarker: boolean } {
    let start = end;
    let hasMarker = false;
    for (;;) {
        if (start > 0 && WHITESPACE.test(text[start - 1])) {
            start--;
        } else if (start >= DEEPSEEK_TOOL_CALL_MARKER.length && text.endsWith(DEEPSEEK_TOOL_CALL_MARKER, start)) {
            start -= DEEPSEEK_TOOL_CALL_MARKER.length;
            hasMarker = true;
        } else {
            return { start, hasMarker };
        }
    }
}
