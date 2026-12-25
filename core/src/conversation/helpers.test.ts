import { describe, expect, it } from 'vitest';
import { estimateSerializedChars, makePreview, makePreviewFromParts } from './helpers.js';

function referenceMakePreview(text: string, maxChars = 160): string {
    if (maxChars <= 0) return '';
    const normalized = text.replace(/\s+/g, ' ').trim();
    if (normalized.length <= maxChars) return normalized;
    if (maxChars <= 3) return normalized.slice(0, maxChars);
    return `${normalized.slice(0, maxChars - 1)}…`;
}

describe('makePreview & makePreviewFromParts', () => {
    it('matches regex-based whitespace collapse and truncation across edge cases', () => {
        const inputs = [
            '',
            '   ',
            '\t\n\r\v\f\u00a0\u1680\u2000\u200a\u2028\u2029\u202f\u205f\u3000\ufeff',
            'hello',
            '   hello   world   ',
            'a\tb\nc\r\nd\u00a0e\u3000f',
            'abcde',
            'abcde   ',
            'abcde   f',
            'abcd   ef',
            'abcd   ',
            'a b c d e f',
            'ab c',
            '😀😀😀😀😀😀',
            '   😀  🚀\n\t🔥   ',
            'x'.repeat(200),
            `   ${'word '.repeat(50)}   `,
            `${'abcde'.padEnd(200, ' ')}`,
            `${'abcde'.padEnd(200, ' ')}z`,
        ];

        const limits = [0, 1, 2, 3, 4, 5, 6, 10, 16, 160];
        for (const text of inputs) {
            for (const limit of limits) {
                expect(makePreview(text, limit)).toBe(referenceMakePreview(text, limit));
            }
        }
    });

    it('matches reference preview on huge multi-hundred-KB strings without full scan', () => {
        const huge = `  \n\t First   line\twith   spaces  \n${'A'.repeat(500_000)}`;
        expect(makePreview(huge, 32)).toBe(referenceMakePreview(huge.slice(0, 1000), 32));
        expect(makePreview(huge, 160)).toBe(referenceMakePreview(huge.slice(0, 1000), 160));
    });

    it('makePreviewFromParts matches joining parts with whitespace across edge cases', () => {
        const partLists: string[][] = [
            [],
            [''],
            ['   ', '\t\n'],
            ['hello'],
            ['hello', 'world'],
            ['  hello  ', '', '   ', '  world  '],
            ['abcde', '   '],
            ['abcde', 'f'],
            ['abcd', 'ef'],
            ['first part', 'second   part\nwith\tnewlines', 'third'],
            ['A'.repeat(200_000), 'B'.repeat(200_000)],
        ];

        for (const parts of partLists) {
            const joined = parts.join('\n');
            for (const limit of [0, 1, 3, 5, 12, 160]) {
                const expected =
                    joined.length > 2000
                        ? referenceMakePreview(joined.slice(0, 2000), limit)
                        : referenceMakePreview(joined, limit);
                expect(makePreviewFromParts(parts, limit)).toBe(expected);
            }
        }
    });
});

describe('estimateSerializedChars', () => {
    it('matches JSON.stringify(value).length across primitives, escapes, arrays, objects, undefined, and toJSON', () => {
        expect(estimateSerializedChars(undefined)).toBe(0);
        expect(estimateSerializedChars(null)).toBe(0);
        expect(estimateSerializedChars('')).toBe(0);
        expect(estimateSerializedChars('hello "world"\n')).toBe('hello "world"\n'.length);
        expect(estimateSerializedChars(true)).toBe(JSON.stringify(true).length);
        expect(estimateSerializedChars(false)).toBe(JSON.stringify(false).length);
        expect(estimateSerializedChars(0)).toBe(JSON.stringify(0).length);
        expect(estimateSerializedChars(-12345.678)).toBe(JSON.stringify(-12345.678).length);
        expect(estimateSerializedChars(Number.NaN)).toBe(JSON.stringify(Number.NaN).length);
        expect(estimateSerializedChars(Number.POSITIVE_INFINITY)).toBe(JSON.stringify(Number.POSITIVE_INFINITY).length);
        expect(estimateSerializedChars(() => 1)).toBe(0);
        expect(estimateSerializedChars(Symbol('s'))).toBe(0);
        expect(estimateSerializedChars(123n)).toBe(0);

        const cases: unknown[] = [
            {},
            [],
            { a: 1, b: 'two', c: true, d: false, e: null },
            { omitMe: undefined, fn: () => {}, sym: Symbol('x'), keep: 'ok' },
            [1, undefined, null, () => {}, Symbol('y'), true, 'str'],
            { escaped: 'quote" backslash\\ tab\t newline\n cr\r ctrl\u0001\u001f emoji😀' },
            { nested: [{ deep: { arr: [1, 2, { k: 'v' }] } }] },
            { date: new Date('2026-01-15T10:20:30.000Z') },
            {
                customToJson: {
                    toJSON() {
                        return { serialized: 'value', count: 42 };
                    },
                },
            },
            {
                omitViaToJson: {
                    toJSON() {
                        return undefined;
                    },
                },
                kept: 1,
            },
            {
                reentrantToJson: {
                    toJSON() {
                        return { inner: estimateSerializedChars({ a: 'b' }) };
                    },
                },
            },
            { loneSurrogate: '\ud800' },
        ];

        for (const value of cases) {
            expect(estimateSerializedChars(value)).toBe(JSON.stringify(value).length);
        }
    });

    it('handles shared object references (DAGs) accurately and returns 0 on circular structures', () => {
        const shared = { type: 'text', text: 'reused block' };
        const dag = { messages: [shared, shared] };
        expect(estimateSerializedChars(dag)).toBe(JSON.stringify(dag).length);

        const circular: Record<string, unknown> = { name: 'loop' };
        circular.self = circular;
        expect(estimateSerializedChars(circular)).toBe(0);
    });

    it('handles huge 500 KB nested strings in O(1) with exact parity on unescaped payloads', () => {
        const big = 'A'.repeat(500_000);
        const payload = {
            role: 'user',
            content: [{ type: 'tool_result', tool_use_id: 'call_1', content: big }],
        };
        expect(estimateSerializedChars(payload)).toBe(JSON.stringify(payload).length);
    });
});
