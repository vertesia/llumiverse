import type { CompletionResult, CompletionStream, CompletionStreamPart } from '@llumiverse/common';

export type CompletionOutputPart = Extract<CompletionStreamPart, { delta: string }>;

/**
 * Turns results into typed parts. Both views of a stream are read from them, so the joined deltas always equal the text
 * of the string iterator.
 */
export class CompletionPartWriter {
    private index = -1;
    private partType: CompletionOutputPart['type'] | undefined;
    private previousResultType: CompletionResult['type'] | undefined;

    /** @param mediaBreak what surrounds the placeholder of a media result */
    constructor(private readonly mediaBreak: '\n' | '') {}

    write(results: readonly CompletionResult[]): CompletionOutputPart[] {
        const parts: CompletionOutputPart[] = [];
        for (const result of results) {
            if (result.type === 'text' && this.previousResultType === 'thoughts') {
                parts.push(this.part('reasoning', '\n'));
            }
            this.previousResultType = result.type;
            parts.push(this.part(result.type === 'thoughts' ? 'reasoning' : 'text', this.render(result)));
        }
        return parts;
    }

    /** A chunk from a driver that yields plain strings. */
    untyped(chunk: string): CompletionOutputPart {
        return this.part('text', chunk);
    }

    private part(type: CompletionOutputPart['type'], delta: string): CompletionOutputPart {
        // An empty delta, such as the one that opens a Claude message, is no output: it starts no part.
        if (delta && type !== this.partType) {
            this.partType = type;
            this.index++;
        }
        return { type, index: this.index, delta };
    }

    private render(result: CompletionResult): string {
        switch (result.type) {
            case 'text':
            case 'thoughts':
                return result.value;
            case 'json':
                return JSON.stringify(result.value);
            case 'image': {
                const truncatedValue = String(result.value).slice(0, 10);
                return `${this.mediaBreak}[Image: ${truncatedValue}...]${this.mediaBreak}`;
            }
            case 'audio':
            case 'video':
                return `${this.mediaBreak}[${result.type === 'audio' ? 'Audio' : 'Video'}: ${result.value}]${this.mediaBreak}`;
            default: {
                const _exhaustive: never = result;
                return String(_exhaustive);
            }
        }
    }
}

export function joinPartDeltas(parts: readonly CompletionOutputPart[]): string {
    return parts.map((part) => part.delta).join('');
}

/**
 * The typed parts of any completion stream. A stream that has no typed view does not tell reasoning from text, so
 * everything it yields is one text part.
 */
export function readCompletionStreamParts(stream: CompletionStream<unknown>): AsyncIterable<CompletionStreamPart> {
    return stream.parts?.() ?? stringsAsParts(stream);
}

async function* stringsAsParts(stream: AsyncIterable<string>): AsyncGenerator<CompletionStreamPart, void, unknown> {
    for await (const delta of stream) yield { type: 'text', index: 0, delta };
}
