import { describe, expect, it } from 'vitest';
import { discardsToolCalls, isCutOffFinishReason } from './finish-reasons.js';

describe('finish reasons', () => {
    it.each([
        'length',
        'refusal',
        'content_filter',
        'content_filtered',
        'guardrail_intervened',
        'schema_enforcement_failed',
    ])('treats %s as a cut-off stop', (reason) => {
        expect(isCutOffFinishReason(reason)).toBe(true);
    });

    it.each(['stop', 'tool_use', undefined, null])('does not treat %s as a cut-off stop', (reason) => {
        expect(isCutOffFinishReason(reason)).toBe(false);
    });

    it('discards every tool call only after schema_enforcement_failed', () => {
        expect(discardsToolCalls('schema_enforcement_failed')).toBe(true);
        for (const reason of ['length', 'refusal', 'tool_use', 'stop', undefined]) {
            expect(discardsToolCalls(reason)).toBe(false);
        }
    });
});
