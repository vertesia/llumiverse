import { describe, expect, it } from 'vitest';
import {
    ConversationEditError,
    type ConversationEditOp,
    type ConversationFormat,
    detectConversationFormat,
    editConversation,
    findInFlightTurnIndex,
    findInFlightTurnIndexFromTurns,
    inspectConversation,
    validateConversation,
} from './index.js';

const LARGE_TEXT = 'A'.repeat(20_000);

function makeAnthropicConversation(withPendingTail = false) {
    const messages: Array<Record<string, unknown>> = [
        { role: 'user', content: [{ type: 'text', text: 'Analyze the quarterly report.' }] },
        {
            role: 'assistant',
            content: [
                { type: 'thinking', thinking: 'I should fetch the report first.', signature: 'sig_abc123' },
                { type: 'tool_use', id: 'toolu_1', name: 'fetch_documents', input: { id: 'doc-1' } },
            ],
        },
        {
            role: 'user',
            content: [
                { type: 'tool_result', tool_use_id: 'toolu_1', content: LARGE_TEXT },
                {
                    type: 'image',
                    source: { type: 'base64', media_type: 'image/png', data: 'iVBORw0KGgoAAAANSUhEUg==' },
                },
            ],
        },
        {
            role: 'assistant',
            content: [{ type: 'text', text: 'Revenue grew 18% YoY.' }],
        },
    ];
    if (withPendingTail) {
        messages.push({ role: 'user', content: [{ type: 'text', text: 'Now check costs too.' }] });
        messages.push({
            role: 'assistant',
            content: [
                { type: 'thinking', thinking: 'Let me call edit_conversation.', signature: 'sig_tail' },
                { type: 'tool_use', id: 'toolu_2', name: 'edit_conversation', input: {} },
            ],
        });
    }
    return {
        system: [{ type: 'text', text: 'You are a helpful analyst.' }],
        messages,
        _llumiverse_meta: { turnNumber: 4, claude_tools: { declared: ['fetch_documents'] } },
    };
}

function makeOpenAIChatConversation() {
    return {
        _is_openai_chat_completions: true,
        messages: [
            { role: 'system', content: 'You are a helpful analyst.' },
            { role: 'user', content: 'Analyze the quarterly report.' },
            {
                role: 'assistant',
                content: null,
                reasoning_content: 'Fetching the document...',
                tool_calls: [
                    { id: 'call_1', type: 'function', function: { name: 'fetch_documents', arguments: '{"id":"1"}' } },
                    { id: 'call_2', type: 'function', function: { name: 'search_docs', arguments: '{"q":"costs"}' } },
                ],
            },
            { role: 'tool', tool_call_id: 'call_1', name: 'fetch_documents', content: LARGE_TEXT },
            { role: 'tool', tool_call_id: 'call_2', name: 'search_docs', content: 'Costs rose 4%.' },
            { role: 'assistant', content: 'Revenue +18%, costs +4%.' },
            {
                role: 'user',
                content: [
                    { type: 'text', text: 'Look at this chart:' },
                    { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
                ],
            },
            { role: 'assistant', content: 'Chart confirms the upward trend.' },
        ],
        _llumiverse_meta: { turnNumber: 3 },
    };
}

function makeOpenAIResponsesConversation() {
    return {
        _arrayConversation: [
            { type: 'message', role: 'user', content: 'Analyze the quarterly report.' },
            {
                type: 'reasoning',
                id: 'rs_1',
                summary: [{ type: 'summary_text', text: 'Need docs' }],
                encrypted_content: 'enc_1',
            },
            {
                type: 'function_call',
                id: 'fc_1',
                call_id: 'call_resp_1',
                name: 'fetch_documents',
                arguments: '{"id":"1"}',
            },
            { type: 'function_call_output', call_id: 'call_resp_1', output: LARGE_TEXT },
            { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Revenue grew 18%.' }] },
            {
                type: 'message',
                role: 'user',
                content: [
                    { type: 'input_text', text: 'Check this slide.' },
                    { type: 'input_image', image_url: 'data:image/png;base64,BBBB' },
                ],
            },
            { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Looks good.' }] },
        ],
        _llumiverse_meta: { turnNumber: 2 },
    };
}

function makeGeminiConversation() {
    return {
        _arrayConversation: [
            { role: 'user', parts: [{ text: 'Analyze the quarterly report.' }] },
            {
                role: 'model',
                parts: [
                    { text: 'Thinking about fetching...', thought: true, thoughtSignature: 'gsig_1' },
                    {
                        functionCall: { id: 'gcall_1', name: 'fetch_documents', args: { id: '1' } },
                        thoughtSignature: 'fc_sig_keep',
                    },
                ],
            },
            {
                role: 'user',
                parts: [
                    { functionResponse: { id: 'gcall_1', name: 'fetch_documents', response: { result: LARGE_TEXT } } },
                    { inlineData: { mimeType: 'image/png', data: 'CCCC' } },
                ],
            },
            { role: 'model', parts: [{ text: 'Revenue grew 18%.' }] },
        ],
        _llumiverse_system: { role: 'user', parts: [{ text: 'You are a helpful analyst.' }] },
        _llumiverse_meta: { turnNumber: 2 },
    };
}

function makeBedrockConverseConversation() {
    return {
        modelId: 'anthropic.claude-sonnet-4-5',
        system: [{ text: 'You are a helpful analyst.' }],
        messages: [
            { role: 'user', content: [{ text: 'Analyze the quarterly report.' }] },
            {
                role: 'assistant',
                content: [
                    { reasoningContent: { reasoningText: { text: 'Need docs', signature: 'bsig_1' } } },
                    { toolUse: { toolUseId: 'btool_1', name: 'fetch_documents', input: { id: '1' } } },
                ],
            },
            {
                role: 'user',
                content: [
                    { toolResult: { toolUseId: 'btool_1', content: [{ text: LARGE_TEXT }] } },
                    { image: { format: 'png', source: { bytes: { _base64: 'DDDD' } } } },
                ],
            },
            { role: 'assistant', content: [{ text: 'Revenue grew 18%.' }] },
        ],
        _llumiverse_meta: { turnNumber: 2 },
    };
}

describe('detectConversationFormat', () => {
    it('detects all 5 native formats exactly', () => {
        expect(detectConversationFormat(makeAnthropicConversation()).format).toBe('anthropic');
        expect(detectConversationFormat(makeOpenAIChatConversation()).format).toBe('openai-chat');
        expect(detectConversationFormat(makeOpenAIResponsesConversation()).format).toBe('openai-responses');
        expect(detectConversationFormat(makeGeminiConversation()).format).toBe('gemini');
        expect(detectConversationFormat(makeBedrockConverseConversation()).format).toBe('bedrock-converse');
    });

    it('reports ambiguous plain text-only conversations without a hint and resolves them with a hint', () => {
        const ambiguous = {
            messages: [
                { role: 'user', content: 'Hello' },
                { role: 'assistant', content: 'Hi!' },
            ],
        };
        const noHint = detectConversationFormat(ambiguous);
        expect(noHint.format).toBe('unknown');
        expect(noHint.confidence).toBe('ambiguous');
        expect(noHint.candidates).toContain('anthropic');
        expect(noHint.candidates).toContain('openai-chat');

        expect(detectConversationFormat(ambiguous, { provider: 'anthropic' })).toEqual({
            format: 'anthropic',
            confidence: 'inferred',
        });
        expect(detectConversationFormat(ambiguous, { provider: 'mistral' })).toEqual({
            format: 'openai-chat',
            confidence: 'inferred',
        });
    });
});

describe('inspectConversation & findInFlightTurnIndex', () => {
    it('indexes turns, enriches tool_result names, and ranks heaviest items', () => {
        const index = inspectConversation(makeAnthropicConversation());
        expect(index.format).toBe('anthropic');
        expect(index.turn_count).toBe(4);
        expect(index.tool_call_count).toBe(1);
        expect(index.tool_result_count).toBe(1);
        expect(index.media_block_count).toBe(1);
        expect(index.thinking_block_count).toBe(1);
        expect(index.heaviest_items[0]).toMatchObject({
            turn_index: 2,
            kind: 'tool_result',
            call_id: 'toolu_1',
            tool_name: 'fetch_documents',
        });
        expect(index.heaviest_items[0].approx_tokens).toBeGreaterThanOrEqual(5_000);
    });

    it('groups parallel OpenAI Chat tool messages and OpenAI Responses assistant items into logical turns', () => {
        const chatIndex = inspectConversation(makeOpenAIChatConversation());
        // system(0), user(1), assistant+2 calls(2), tool(2 results grouped)(3), assistant(4), user+img(5), assistant(6)
        expect(chatIndex.turn_count).toBe(7);
        expect(chatIndex.turns[3].role).toBe('tool');
        expect(chatIndex.turns[3].tool_results?.map((r) => r.call_id)).toEqual(['call_1', 'call_2']);
        expect(chatIndex.turns[3].raw_indices).toEqual([3, 4]);

        const respIndex = inspectConversation(makeOpenAIResponsesConversation());
        // user(0), assistant(reasoning+function_call)(1), tool(output)(2), assistant(3), user+img(4), assistant(5)
        expect(respIndex.turn_count).toBe(6);
        expect(respIndex.turns[1].role).toBe('assistant');
        expect(respIndex.turns[1].has_thinking).toBe(true);
        expect(respIndex.turns[1].tool_calls?.[0].id).toBe('call_resp_1');
        expect(respIndex.turns[1].raw_indices).toEqual([1, 2]);
    });

    it('detects the in-flight tail turn with unanswered tool_use', () => {
        expect(findInFlightTurnIndex(makeAnthropicConversation(false))).toBeUndefined();
        expect(findInFlightTurnIndex(makeAnthropicConversation(true))).toBe(5);
    });
});

describe('editConversation across all 5 native formats', () => {
    it.each([
        ['anthropic', makeAnthropicConversation(), 'toolu_1'],
        ['openai-chat', makeOpenAIChatConversation(), 'call_1'],
        ['openai-responses', makeOpenAIResponsesConversation(), 'call_resp_1'],
        ['gemini', makeGeminiConversation(), 'gcall_1'],
        ['bedrock-converse', makeBedrockConverseConversation(), 'btool_1'],
    ] as const)(
        '%s: replace_tool_result, strip_media, and strip_thinking preserve validity and metadata',
        (format, conv, callId) => {
            const originalSnapshot = JSON.stringify(conv);
            const result = editConversation(conv, [
                { op: 'replace_tool_result', call_id: callId, replacement: 'Summary: Q3 revenue grew 18% YoY.' },
                { op: 'strip_media' },
                { op: 'strip_thinking' },
            ]);

            // Input must never be mutated.
            expect(JSON.stringify(conv)).toBe(originalSnapshot);
            expect(result.format).toBe(format);
            expect(result.approx_tokens_saved).toBeGreaterThan(4_000);
            expect(validateConversation(result.conversation, { format }).valid).toBe(true);

            const afterIndex = inspectConversation(result.conversation, { format });
            expect(afterIndex.media_block_count).toBe(0);
            expect(afterIndex.tool_call_count).toBeGreaterThanOrEqual(1);
            expect(afterIndex.tool_result_count).toBeGreaterThanOrEqual(1);
            const thinkingSummary = result.applied.find((a) => a.op === 'strip_thinking');
            if (format === 'openai-responses') {
                // OpenAI Responses binds `rs_*` reasoning items to their paired `fc_*` function_call items,
                // so strip_thinking preserves paired reasoning instead of orphaning `fc_*`.
                expect(afterIndex.thinking_block_count).toBe(1);
                expect(thinkingSummary?.affected_turns).toEqual([]);
                expect(result.warnings.some((w) => w.includes('OpenAI Responses reasoning items'))).toBe(true);
                const arr = (result.conversation as { _arrayConversation: Array<Record<string, unknown>> })
                    ._arrayConversation;
                expect(arr[1]).toMatchObject({ type: 'reasoning', id: 'rs_1', encrypted_content: 'enc_1' });
                expect(arr[2]).toMatchObject({ type: 'function_call', id: 'fc_1', call_id: 'call_resp_1' });
            } else {
                expect(afterIndex.thinking_block_count).toBe(0);
                expect(thinkingSummary?.affected_turns.length).toBe(1);
                expect(thinkingSummary?.approx_tokens_delta).toBeLessThan(0);
            }

            // Top-level metadata and system keys remain intact.
            const out = result.conversation as Record<string, unknown>;
            expect(out._llumiverse_meta).toBeDefined();
            if (format === 'gemini') {
                expect(out._llumiverse_system).toBeDefined();
                // FunctionCall thoughtSignature must NOT be stripped by strip_thinking.
                const arr = out._arrayConversation as Array<{ parts: Array<Record<string, unknown>> }>;
                expect(arr[1].parts[0].thoughtSignature).toBe('fc_sig_keep');
            }
        },
    );

    it('auto-expands drop_turns to keep tool call/result pairs intact and repairs Anthropic alternation', () => {
        const conv = makeAnthropicConversation(true);
        // Turn 1 is assistant tool_use, turn 2 is user tool_result. Dropping only turn 1 must expand to [1..2].
        const res = editConversation(conv, [{ op: 'drop_turns', from: 1, to: 1 }], { protected_from_turn: 5 });
        expect(res.warnings[0]).toContain('expanded to [1..2]');
        expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
    });

    it('accepts an Anthropic conversation holding a stored mid-conversation system message', () => {
        const conv = makeAnthropicConversation(true);
        // Claude drivers announce tool changes in a system message between a user turn and the next assistant turn.
        conv.messages.splice(3, 0, {
            role: 'system',
            content: [{ type: 'tool_addition', tool: { type: 'tool_reference', name: 'search_documents' } }],
        });
        expect(validateConversation(conv, { format: 'anthropic' }).valid).toBe(true);

        const res = editConversation(conv, [{ op: 'strip_media', from: 2, to: 2 }], {
            format: 'anthropic',
            protected_from_turn: 6,
        });
        expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
    });

    it('protects a stored Anthropic system message from drop_turns', () => {
        const conv = makeAnthropicConversation(true);
        conv.messages.splice(3, 0, {
            role: 'system',
            content: [{ type: 'tool_addition', tool: { type: 'tool_reference', name: 'search_documents' } }],
        });
        const index = inspectConversation(conv, { hint: { format: 'anthropic' } });
        expect(index.turns[3].role).toBe('system');
        expect(() =>
            editConversation(conv, [{ op: 'drop_turns', from: 3, to: 3 }], {
                format: 'anthropic',
                protected_from_turn: 6,
            }),
        ).toThrow(ConversationEditError);
    });

    it('keeps adjacent Anthropic system messages separate when repairing alternation', () => {
        const addition = {
            role: 'system',
            content: [{ type: 'tool_addition', tool: { type: 'tool_reference', name: 'search_documents' } }],
        };
        const removal = {
            role: 'system',
            content: [{ type: 'tool_removal', tool: { type: 'tool_reference', name: 'search_documents' } }],
        };
        const conv = {
            messages: [
                { role: 'user', content: [{ type: 'text', text: 'Hi' }] },
                addition,
                { role: 'assistant', content: [{ type: 'text', text: 'One' }] },
                { role: 'user', content: [{ type: 'text', text: 'Two' }] },
                removal,
                { role: 'assistant', content: [{ type: 'text', text: 'Three' }] },
            ],
        };
        const res = editConversation(conv, [{ op: 'drop_turns', from: 2, to: 3 }], {
            format: 'anthropic',
            protect_initial_request: false,
            protected_from_turn: 5,
        });
        const messages = (res.conversation as { messages: Array<{ role: string }> }).messages;
        expect(messages.map((m) => m.role)).toEqual(['user', 'system', 'system', 'assistant']);
    });

    it('still rejects consecutive Anthropic user turns around a system message', () => {
        const conv = {
            messages: [
                { role: 'user', content: [{ type: 'text', text: 'Hi' }] },
                { role: 'system', content: [{ type: 'text', text: 'note' }] },
                { role: 'user', content: [{ type: 'text', text: 'Again' }] },
            ],
        };
        const validation = validateConversation(conv, { format: 'anthropic' });
        expect(validation.issues.map((i) => i.code)).toContain('INVALID_ROLE_ALTERNATION');
        expect(validation.issues.map((i) => i.code)).not.toContain('INVALID_STRUCTURE');
        expect(validation.issues.find((i) => i.code === 'INVALID_ROLE_ALTERNATION')?.message).toContain(
            'index 0 and 2',
        );
    });

    it('protects a stored Anthropic system message even without initial-request protection', () => {
        const conv = makeAnthropicConversation(true);
        conv.messages.splice(3, 0, {
            role: 'system',
            content: [{ type: 'tool_addition', tool: { type: 'tool_reference', name: 'search_documents' } }],
        });
        expect(() =>
            editConversation(conv, [{ op: 'drop_turns', from: 3, to: 3 }], {
                format: 'anthropic',
                protect_initial_request: false,
                protected_from_turn: 6,
            }),
        ).toThrow(/tool change message/);
    });

    describe('Anthropic edits around a stored system message', () => {
        const makeConv = () => ({
            messages: [
                { role: 'user', content: [{ type: 'text', text: 'Hi' }] },
                {
                    role: 'system',
                    content: [{ type: 'tool_addition', tool: { type: 'tool_reference', name: 'search_documents' } }],
                },
                { role: 'assistant', content: [{ type: 'text', text: 'One' }] },
                { role: 'user', content: [{ type: 'text', text: 'Two' }] },
                { role: 'assistant', content: [{ type: 'text', text: 'Three' }] },
            ],
        });

        it('merges the user turns a dropped reply leaves on either side of the system message', () => {
            const res = editConversation(makeConv(), [{ op: 'drop_turns', from: 2, to: 2 }], {
                format: 'anthropic',
                protected_from_turn: 4,
            });
            const messages = (res.conversation as { messages: Array<{ role: string; content: unknown }> }).messages;
            expect(messages.map((m) => m.role)).toEqual(['user', 'system', 'assistant']);
            expect(messages[0].content).toEqual([
                { type: 'text', text: 'Hi' },
                { type: 'text', text: 'Two' },
            ]);
            expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
        });

        it('separates assistant turns around a tool change with a continuation turn instead of merging them', () => {
            const conv = {
                messages: [
                    { role: 'user', content: [{ type: 'text', text: 'Hi' }] },
                    { role: 'assistant', content: [{ type: 'text', text: 'One' }] },
                    { role: 'user', content: [{ type: 'text', text: 'Two' }] },
                    {
                        role: 'system',
                        content: [
                            { type: 'tool_addition', tool: { type: 'tool_reference', name: 'search_documents' } },
                        ],
                    },
                    {
                        role: 'assistant',
                        content: [{ type: 'tool_use', id: 'call_1', name: 'search_documents', input: {} }],
                    },
                    { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call_1', content: 'ok' }] },
                ],
            };
            const res = editConversation(conv, [{ op: 'drop_turns', from: 2, to: 2 }], {
                format: 'anthropic',
                protected_from_turn: 5,
            });
            const messages = (res.conversation as { messages: Array<{ role: string }> }).messages;
            expect(messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user', 'system', 'assistant', 'user']);
            expect(messages[2]).toEqual({ role: 'user', content: [{ type: 'text', text: 'Continue.' }] });
            expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
        });

        it('puts tool results first when user turns merge across a tool change', () => {
            const conv = {
                messages: [
                    { role: 'user', content: [{ type: 'text', text: 'Hi' }] },
                    { role: 'assistant', content: [{ type: 'tool_use', id: 'call_1', name: 'search', input: {} }] },
                    { role: 'user', content: [{ type: 'text', text: 'Continue.' }] },
                    {
                        role: 'system',
                        content: [{ type: 'tool_removal', tool: { type: 'tool_reference', name: 'search' } }],
                    },
                    { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call_1', content: 'ok' }] },
                    { role: 'assistant', content: [{ type: 'text', text: 'Done' }] },
                ],
            };
            const res = editConversation(conv, [{ op: 'strip_media', from: 0, to: 0 }], {
                format: 'anthropic',
                protected_from_turn: 5,
            });
            const messages = (res.conversation as { messages: Array<{ role: string; content: unknown }> }).messages;
            expect(messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user', 'system', 'assistant']);
            expect(messages[2].content).toEqual([
                { type: 'tool_result', tool_use_id: 'call_1', content: 'ok' },
                { type: 'text', text: 'Continue.' },
            ]);
            expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
        });

        it('pairs a tool call with its result across a tool change between them', () => {
            const conv = {
                messages: [
                    { role: 'user', content: [{ type: 'text', text: 'Hi' }] },
                    { role: 'assistant', content: [{ type: 'tool_use', id: 'call_1', name: 'search', input: {} }] },
                    { role: 'user', content: [{ type: 'text', text: 'Continue.' }] },
                    {
                        role: 'system',
                        content: [{ type: 'tool_removal', tool: { type: 'tool_reference', name: 'search' } }],
                    },
                    { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call_1', content: 'ok' }] },
                    { role: 'assistant', content: [{ type: 'text', text: 'Done' }] },
                ],
            };
            const res = editConversation(conv, [{ op: 'drop_turns', from: 2, to: 2 }], {
                format: 'anthropic',
                protected_from_turn: 5,
            });
            const messages = (res.conversation as { messages: Array<{ role: string }> }).messages;
            expect(messages.map((m) => m.role)).toEqual(['user', 'assistant', 'system', 'user', 'assistant']);
            expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
        });

        it('still detects the Anthropic format from a tool change once the Claude metadata is gone', () => {
            expect(detectConversationFormat(makeConv())).toMatchObject({ format: 'anthropic', confidence: 'exact' });
        });

        it('summarizes a reply after the system message as an assistant turn', () => {
            const res = editConversation(makeConv(), [{ op: 'summarize_range', from: 2, to: 2, summary: 'S' }], {
                format: 'anthropic',
                protected_from_turn: 4,
            });
            const messages = (res.conversation as { messages: Array<{ role: string }> }).messages;
            expect(messages.map((m) => m.role)).toEqual(['user', 'system', 'assistant', 'user', 'assistant']);
            expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
        });
    });

    it('rejects splitting a tool pair when on_split_tool_pair is "reject"', () => {
        const conv = makeAnthropicConversation(false);
        expect(() =>
            editConversation(conv, [{ op: 'drop_turns', from: 1, to: 1, on_split_tool_pair: 'reject' }]),
        ).toThrowError(ConversationEditError);
        try {
            editConversation(conv, [{ op: 'drop_turns', from: 1, to: 1, on_split_tool_pair: 'reject' }]);
        } catch (err: unknown) {
            expect(err).toBeInstanceOf(ConversationEditError);
            expect((err as ConversationEditError).code).toBe('SPLIT_TOOL_PAIR');
        }
    });

    it('protects initial user request and protected in-flight tail turns', () => {
        const conv = makeAnthropicConversation(true);
        // Turn 0 is the initial request.
        expect(() =>
            editConversation(conv, [{ op: 'drop_turns', from: 0, to: 2 }], { protected_from_turn: 5 }),
        ).toThrow(/initial user request/);
        // Turn 5 is the protected tail.
        expect(() =>
            editConversation(conv, [{ op: 'strip_thinking', from: 5, to: 5 }], { protected_from_turn: 5 }),
        ).toThrow(/protected turn 5/);

        // Default strip_thinking with no explicit range clamps cleanly below protected_from_turn (leaves tail thinking intact!).
        const res = editConversation(conv, [{ op: 'strip_thinking' }], { protected_from_turn: 5 });
        const messages = (res.conversation as { messages: Array<{ content: Array<{ type: string }> }> }).messages;
        const tailMsg = messages[messages.length - 1];
        expect(tailMsg.content.some((b) => b.type === 'thinking')).toBe(true);
    });

    it('summarizes a tool exchange cleanly across all 5 formats without index shifting on batched ops', () => {
        const chat = makeOpenAIChatConversation();
        // Batch: summarize turns [2..3] (assistant tool_calls + grouped tool results) AND drop turns [5..6] using original indices!
        const res = editConversation(chat, [
            { op: 'summarize_range', from: 2, to: 3, summary: 'Fetched report (+18% rev) and costs (+4%).' },
            { op: 'drop_turns', from: 5, to: 6 },
        ]);
        expect(validateConversation(res.conversation, { format: 'openai-chat' }).valid).toBe(true);
        // System(0), initial user(1), summary(2), assistant "Revenue +18%, costs +4%."(3)
        expect(res.turns_after).toBe(4);
    });

    it('detects invalid conversations with orphaned tool results or unanswered mid-conversation tool calls', () => {
        const broken = {
            _is_openai_chat_completions: true,
            messages: [
                { role: 'user', content: 'Hi' },
                { role: 'tool', tool_call_id: 'ghost_call', content: 'orphan' },
            ],
        };
        const validation = validateConversation(broken);
        expect(validation.valid).toBe(false);
        expect(validation.issues.some((i) => i.code === 'ORPHANED_TOOL_RESULT')).toBe(true);
    });

    it('handles Anthropic summarize_range sandwiched between two user turns with strict alternation', () => {
        const conv = makeAnthropicConversation(true);
        // Turns: 0=user, 1=assistant(tool_use), 2=user(tool_result), 3=assistant(text), 4=user, 5=assistant(pending)
        // Summarizing [1..3] sits between turn 0 (user) and turn 4 (user) -> assistant summary preserves alternation.
        const res = editConversation(
            conv,
            [{ op: 'summarize_range', from: 1, to: 3, summary: 'Fetched doc-1: revenue +18% YoY.' }],
            { protected_from_turn: 5 },
        );
        expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
        const messages = (res.conversation as { messages: Array<{ role: string }> }).messages;
        expect(messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user', 'assistant']);
    });

    it('handles Gemini name-only tool pairing (without explicit functionCall.id)', () => {
        const conv = {
            _arrayConversation: [
                { role: 'user', parts: [{ text: 'Check weather' }] },
                { role: 'model', parts: [{ functionCall: { name: 'get_weather', args: { city: 'Paris' } } }] },
                {
                    role: 'user',
                    parts: [{ functionResponse: { name: 'get_weather', response: { result: LARGE_TEXT } } }],
                },
                { role: 'model', parts: [{ text: 'Sunny in Paris.' }] },
            ],
            _llumiverse_meta: { turnNumber: 2 },
        };
        const res = editConversation(conv, [
            { op: 'replace_tool_result', call_id: 'get_weather', replacement: 'Paris: 22C sunny.' },
        ]);
        expect(validateConversation(res.conversation, { format: 'gemini' }).valid).toBe(true);
        expect(res.approx_tokens_saved).toBeGreaterThan(4_000);
    });

    it('drops OpenAI Responses reasoning + function_call + output together cleanly', () => {
        const conv = makeOpenAIResponsesConversation();
        const res = editConversation(conv, [{ op: 'drop_turns', from: 1, to: 1 }]);
        expect(res.warnings[0]).toContain('expanded to [1..2]');
        expect(validateConversation(res.conversation, { format: 'openai-responses' }).valid).toBe(true);
        const items = (res.conversation as { _arrayConversation: Array<{ type?: string }> })._arrayConversation;
        expect(
            items.some(
                (i) => i.type === 'reasoning' || i.type === 'function_call' || i.type === 'function_call_output',
            ),
        ).toBe(false);
    });

    it('rejects overlapping drop/summarize ranges cleanly', () => {
        const conv = makeOpenAIChatConversation();
        expect(() =>
            editConversation(conv, [
                { op: 'drop_turns', from: 2, to: 4 },
                { op: 'summarize_range', from: 4, to: 5, summary: 'overlap' },
            ]),
        ).toThrowError(ConversationEditError);
    });

    it('replaces bulky tool inputs across all 5 provider formats while preserving pairing and signatures', () => {
        const cases: Array<{
            name: string;
            format: 'anthropic' | 'openai-chat' | 'openai-responses' | 'gemini' | 'bedrock-converse';
            callId: string;
            conv: unknown;
            check: (edited: unknown) => void;
        }> = [
            {
                name: 'anthropic',
                format: 'anthropic',
                callId: 'toolu_write_1',
                conv: {
                    messages: [
                        { role: 'user', content: 'Write a script' },
                        {
                            role: 'assistant',
                            content: [
                                {
                                    type: 'tool_use',
                                    id: 'toolu_write_1',
                                    name: 'write_artifact',
                                    input: { path: 'scripts/a.py', content: LARGE_TEXT },
                                },
                            ],
                        },
                        {
                            role: 'user',
                            content: [
                                { type: 'tool_result', tool_use_id: 'toolu_write_1', content: 'Saved scripts/a.py' },
                            ],
                        },
                    ],
                },
                check: (edited) => {
                    const msgs = (edited as { messages: Array<{ content: Array<Record<string, unknown>> }> }).messages;
                    expect(msgs[1].content[0].input).toEqual({ _compacted_input: 'Wrote scripts/a.py (v1)' });
                },
            },
            {
                name: 'openai-chat',
                format: 'openai-chat',
                callId: 'call_write_1',
                conv: {
                    messages: [
                        { role: 'user', content: 'Write a script' },
                        {
                            role: 'assistant',
                            content: null,
                            tool_calls: [
                                {
                                    id: 'call_write_1',
                                    type: 'function',
                                    function: {
                                        name: 'write_artifact',
                                        arguments: JSON.stringify({ path: 'scripts/a.py', content: LARGE_TEXT }),
                                    },
                                },
                            ],
                        },
                        { role: 'tool', tool_call_id: 'call_write_1', content: 'Saved scripts/a.py' },
                    ],
                },
                check: (edited) => {
                    const msgs = (
                        edited as { messages: Array<{ tool_calls?: Array<{ function: { arguments: string } }> }> }
                    ).messages;
                    expect(JSON.parse(msgs[1].tool_calls?.[0].function.arguments ?? '{}')).toEqual({
                        _compacted_input: 'Wrote scripts/a.py (v1)',
                    });
                },
            },
            {
                name: 'openai-responses',
                format: 'openai-responses',
                callId: 'fc_write_1',
                conv: {
                    _arrayConversation: [
                        { role: 'user', content: [{ type: 'input_text', text: 'Write a script' }] },
                        {
                            type: 'function_call',
                            call_id: 'fc_write_1',
                            name: 'write_artifact',
                            arguments: JSON.stringify({ path: 'scripts/a.py', content: LARGE_TEXT }),
                        },
                        { type: 'function_call_output', call_id: 'fc_write_1', output: 'Saved scripts/a.py' },
                    ],
                },
                check: (edited) => {
                    const items = (edited as { _arrayConversation: Array<Record<string, unknown>> })._arrayConversation;
                    expect(JSON.parse(String(items[1].arguments))).toEqual({
                        _compacted_input: 'Wrote scripts/a.py (v1)',
                    });
                },
            },
            {
                name: 'gemini',
                format: 'gemini',
                callId: 'gem_write_1',
                conv: {
                    _arrayConversation: [
                        { role: 'user', parts: [{ text: 'Write a script' }] },
                        {
                            role: 'model',
                            parts: [
                                {
                                    thoughtSignature: 'sig_keep_me',
                                    functionCall: {
                                        id: 'gem_write_1',
                                        name: 'write_artifact',
                                        args: { path: 'scripts/a.py', content: LARGE_TEXT },
                                    },
                                },
                            ],
                        },
                        {
                            role: 'user',
                            parts: [
                                {
                                    functionResponse: {
                                        id: 'gem_write_1',
                                        name: 'write_artifact',
                                        response: { result: 'Saved scripts/a.py' },
                                    },
                                },
                            ],
                        },
                    ],
                },
                check: (edited) => {
                    const items = (edited as { _arrayConversation: Array<{ parts: Array<Record<string, unknown>> }> })
                        ._arrayConversation;
                    expect(items[1].parts[0].thoughtSignature).toBe('sig_keep_me');
                    expect((items[1].parts[0].functionCall as Record<string, unknown>).args).toEqual({
                        _compacted_input: 'Wrote scripts/a.py (v1)',
                    });
                },
            },
            {
                name: 'bedrock-converse',
                format: 'bedrock-converse',
                callId: 'bdr_write_1',
                conv: {
                    messages: [
                        { role: 'user', content: [{ text: 'Write a script' }] },
                        {
                            role: 'assistant',
                            content: [
                                {
                                    toolUse: {
                                        toolUseId: 'bdr_write_1',
                                        name: 'write_artifact',
                                        input: { path: 'scripts/a.py', content: LARGE_TEXT },
                                    },
                                },
                            ],
                        },
                        {
                            role: 'user',
                            content: [
                                { toolResult: { toolUseId: 'bdr_write_1', content: [{ text: 'Saved scripts/a.py' }] } },
                            ],
                        },
                    ],
                },
                check: (edited) => {
                    const msgs = (edited as { messages: Array<{ content: Array<Record<string, unknown>> }> }).messages;
                    expect((msgs[1].content[0].toolUse as Record<string, unknown>).input).toEqual({
                        _compacted_input: 'Wrote scripts/a.py (v1)',
                    });
                },
            },
        ];

        for (const c of cases) {
            const inspected = inspectConversation(c.conv, { format: c.format });
            expect(inspected.heaviest_items[0]).toMatchObject({
                kind: 'tool_call',
                call_id: c.callId,
                tool_name: 'write_artifact',
            });

            const res = editConversation(
                c.conv,
                [{ op: 'replace_tool_input', call_id: c.callId, replacement: 'Wrote scripts/a.py (v1)' }],
                { format: c.format },
            );
            expect(res.approx_tokens_saved).toBeGreaterThan(4_000);
            expect(res.applied[0].op).toBe('replace_tool_input');
            expect(validateConversation(res.conversation, { format: c.format }).valid).toBe(true);
            c.check(res.conversation);
        }
    });

    it('rejects replace_tool_input on protected in-flight turn and unknown call_id', () => {
        const conv = makeAnthropicConversation(true);
        const inFlightTurn = findInFlightTurnIndex(conv, { format: 'anthropic' });
        expect(inFlightTurn).toBe(5);
        expect(() =>
            editConversation(conv, [{ op: 'replace_tool_input', call_id: 'toolu_2', replacement: 'nope' }], {
                format: 'anthropic',
                protected_from_turn: inFlightTurn,
            }),
        ).toThrowError(/protected turn/i);
        expect(() =>
            editConversation(conv, [{ op: 'replace_tool_input', call_id: 'toolu_missing', replacement: 'nope' }], {
                format: 'anthropic',
            }),
        ).toThrowError(/No tool call found/i);
    });

    it('preserves OpenAI Responses reasoning items paired with function_calls and assistant messages, while stripping dangling ones', () => {
        const conv = {
            _arrayConversation: [
                { type: 'message', role: 'user', content: 'Run analysis.' },
                // Paired reasoning + parallel function calls
                {
                    type: 'reasoning',
                    id: 'rs_0773af2c794bd09a006b1f0a069a9887d1a96412c36a94d9fc',
                    summary: [{ type: 'summary_text', text: 'Plan calls' }],
                    encrypted_content: 'enc_pair_1',
                },
                {
                    type: 'function_call',
                    id: 'fc_0773af2c794bd09a006b1f0a078f7087d196b8641cd8e1aa18',
                    call_id: 'call_1',
                    name: 'search_docs',
                    arguments: '{"q":"a"}',
                },
                {
                    type: 'function_call',
                    id: 'fc_parallel_2',
                    call_id: 'call_2',
                    name: 'fetch_doc',
                    arguments: '{"id":"b"}',
                },
                { type: 'function_call_output', call_id: 'call_1', output: LARGE_TEXT },
                { type: 'function_call_output', call_id: 'call_2', output: 'ok' },
                // Paired reasoning + assistant message
                {
                    type: 'reasoning',
                    id: 'rs_msg',
                    summary: [{ type: 'summary_text', text: 'Draft answer' }],
                    encrypted_content: 'enc_msg',
                },
                {
                    type: 'message',
                    id: 'msg_1',
                    role: 'assistant',
                    content: [{ type: 'output_text', text: 'Intermediate findings.' }],
                },
                { type: 'message', role: 'user', content: 'Continue.' },
                // Standalone dangling reasoning turn (no following output item)
                {
                    type: 'reasoning',
                    id: 'rs_dangling',
                    summary: [{ type: 'summary_text', text: 'Cut off before output' }],
                    encrypted_content: 'enc_dangling',
                },
                { type: 'message', role: 'user', content: 'Please retry.' },
                // In-flight edit turn (protected)
                {
                    type: 'reasoning',
                    id: 'rs_inflight',
                    summary: [{ type: 'summary_text', text: 'Editing context' }],
                    encrypted_content: 'enc_inflight',
                },
                {
                    type: 'function_call',
                    id: 'fc_inflight',
                    call_id: 'call_edit',
                    name: 'edit_context_window',
                    arguments: '{}',
                },
            ],
            _llumiverse_meta: { turnNumber: 4 },
        };

        const inFlight = findInFlightTurnIndex(conv, { format: 'openai-responses' });
        const res = editConversation(
            conv,
            [
                { op: 'replace_tool_result', call_id: 'call_1', replacement: 'Compact search summary.' },
                { op: 'strip_thinking' },
            ],
            { format: 'openai-responses', protected_from_turn: inFlight },
        );

        const items = (res.conversation as { _arrayConversation: Array<Record<string, unknown>> })._arrayConversation;
        // Both paired reasoning items stay immediately before their paired items.
        expect(items.findIndex((i) => i.id === 'rs_0773af2c794bd09a006b1f0a069a9887d1a96412c36a94d9fc')).toBe(1);
        expect(items.findIndex((i) => i.id === 'fc_0773af2c794bd09a006b1f0a078f7087d196b8641cd8e1aa18')).toBe(2);
        expect(items.findIndex((i) => i.id === 'rs_msg')).toBeGreaterThan(-1);
        expect(items.findIndex((i) => i.id === 'msg_1')).toBe(items.findIndex((i) => i.id === 'rs_msg') + 1);
        // The dangling standalone reasoning item IS stripped.
        expect(items.some((i) => i.id === 'rs_dangling')).toBe(false);
        // The in-flight turn stays intact.
        expect(items.some((i) => i.id === 'rs_inflight')).toBe(true);
        expect(items.some((i) => i.id === 'fc_inflight')).toBe(true);
        expect(res.warnings.some((w) => w.includes('OpenAI Responses reasoning items'))).toBe(true);
        expect(validateConversation(res.conversation, { format: 'openai-responses' }).valid).toBe(true);
    });

    it('keeps OpenAI Responses reasoning, image_generation_call/item_reference, and function_call grouped in one turn for drop_turns', () => {
        const conv = {
            _arrayConversation: [
                { type: 'message', role: 'user', content: 'Draw and look up.' },
                {
                    type: 'reasoning',
                    id: 'rs_img_fc',
                    summary: [{ type: 'summary_text', text: 'Generate image then lookup' }],
                    encrypted_content: 'enc_img_fc',
                },
                { type: 'item_reference', id: 'img_1' },
                {
                    type: 'function_call',
                    id: 'fc_after_img',
                    call_id: 'call_after_img',
                    name: 'lookup',
                    arguments: '{}',
                },
                { type: 'function_call_output', call_id: 'call_after_img', output: 'done' },
                { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Finished.' }] },
            ],
            _llumiverse_meta: { turnNumber: 2 },
        };

        const index = inspectConversation(conv, { format: 'openai-responses' });
        // Turn 0: user, Turn 1: assistant(reasoning + item_reference + function_call), Turn 2: tool(output), Turn 3: assistant
        expect(index.turn_count).toBe(4);
        expect(index.turns[1].raw_indices).toEqual([1, 3]);

        // Dropping turn 1 expands to [1..2] and removes reasoning, item_reference, function_call, and output together.
        const res = editConversation(conv, [{ op: 'drop_turns', from: 1, to: 1 }], { format: 'openai-responses' });
        const items = (res.conversation as { _arrayConversation: Array<Record<string, unknown>> })._arrayConversation;
        expect(items).toHaveLength(2);
        expect(
            items.some((i) => i.type === 'reasoning' || i.type === 'function_call' || i.type === 'item_reference'),
        ).toBe(false);
        expect(validateConversation(res.conversation, { format: 'openai-responses' }).valid).toBe(true);
    });
});

function deepFreeze<T>(value: T): T {
    if (value && typeof value === 'object') {
        Object.freeze(value);
        for (const key of Object.keys(value as Record<string, unknown>)) {
            deepFreeze((value as Record<string, unknown>)[key]);
        }
    }
    return value;
}

function makeMultiTurnConversation(format: ConversationFormat, pairCount: number, payloadBytes: number): unknown {
    const payload = 'X'.repeat(payloadBytes);
    if (format === 'anthropic') {
        const messages: Array<Record<string, unknown>> = [
            { role: 'user', content: [{ type: 'text', text: 'Analyze dataset.' }] },
        ];
        for (let i = 0; i < pairCount; i++) {
            messages.push({
                role: 'assistant',
                content: [
                    { type: 'tool_use', id: `call_${i}`, name: 'fetch_doc', input: { id: `doc_${i}`, body: payload } },
                ],
            });
            messages.push({
                role: 'user',
                content: [{ type: 'tool_result', tool_use_id: `call_${i}`, content: payload }],
            });
        }
        messages.push({
            role: 'assistant',
            content: [{ type: 'tool_use', id: 'call_tail', name: 'edit_context_window', input: {} }],
        });
        return { system: [{ type: 'text', text: 'Analyst' }], messages, _llumiverse_meta: { turnNumber: pairCount } };
    }
    if (format === 'openai-chat') {
        const messages: Array<Record<string, unknown>> = [{ role: 'user', content: 'Analyze dataset.' }];
        for (let i = 0; i < pairCount; i++) {
            messages.push({
                role: 'assistant',
                content: null,
                tool_calls: [
                    {
                        id: `call_${i}`,
                        type: 'function',
                        function: { name: 'fetch_doc', arguments: JSON.stringify({ id: `doc_${i}`, body: payload }) },
                    },
                ],
            });
            messages.push({ role: 'tool', tool_call_id: `call_${i}`, name: 'fetch_doc', content: payload });
        }
        messages.push({
            role: 'assistant',
            content: null,
            tool_calls: [
                { id: 'call_tail', type: 'function', function: { name: 'edit_context_window', arguments: '{}' } },
            ],
        });
        return { _is_openai_chat_completions: true, messages, _llumiverse_meta: { turnNumber: pairCount } };
    }
    if (format === 'openai-responses') {
        const items: Array<Record<string, unknown>> = [{ type: 'message', role: 'user', content: 'Analyze dataset.' }];
        for (let i = 0; i < pairCount; i++) {
            items.push({
                type: 'function_call',
                id: `fc_${i}`,
                call_id: `call_${i}`,
                name: 'fetch_doc',
                arguments: JSON.stringify({ id: `doc_${i}`, body: payload }),
            });
            items.push({ type: 'function_call_output', call_id: `call_${i}`, output: payload });
        }
        items.push({
            type: 'function_call',
            id: 'fc_tail',
            call_id: 'call_tail',
            name: 'edit_context_window',
            arguments: '{}',
        });
        return { _arrayConversation: items, _llumiverse_meta: { turnNumber: pairCount } };
    }
    if (format === 'gemini') {
        const items: Array<Record<string, unknown>> = [{ role: 'user', parts: [{ text: 'Analyze dataset.' }] }];
        for (let i = 0; i < pairCount; i++) {
            items.push({
                role: 'model',
                parts: [
                    { functionCall: { id: `call_${i}`, name: 'fetch_doc', args: { id: `doc_${i}`, body: payload } } },
                ],
            });
            items.push({
                role: 'user',
                parts: [{ functionResponse: { id: `call_${i}`, name: 'fetch_doc', response: { result: payload } } }],
            });
        }
        items.push({
            role: 'model',
            parts: [{ functionCall: { id: 'call_tail', name: 'edit_context_window', args: {} } }],
        });
        return { _arrayConversation: items, _llumiverse_meta: { turnNumber: pairCount } };
    }
    const messages: Array<Record<string, unknown>> = [{ role: 'user', content: [{ text: 'Analyze dataset.' }] }];
    for (let i = 0; i < pairCount; i++) {
        messages.push({
            role: 'assistant',
            content: [
                { toolUse: { toolUseId: `call_${i}`, name: 'fetch_doc', input: { id: `doc_${i}`, body: payload } } },
            ],
        });
        messages.push({
            role: 'user',
            content: [{ toolResult: { toolUseId: `call_${i}`, content: [{ text: payload }] } }],
        });
    }
    messages.push({
        role: 'assistant',
        content: [{ toolUse: { toolUseId: 'call_tail', name: 'edit_context_window', input: {} } }],
    });
    return { modelId: 'anthropic.claude-sonnet-4-5', messages, _llumiverse_meta: { turnNumber: pairCount } };
}

describe('copy-on-write immutability, multi-op parity, and large-scale conversations', () => {
    it.each([
        ['anthropic', makeAnthropicConversation(true), 'toolu_1'],
        ['openai-chat', makeOpenAIChatConversation(), 'call_1'],
        ['openai-responses', makeOpenAIResponsesConversation(), 'call_resp_1'],
        ['gemini', makeGeminiConversation(), 'gcall_1'],
        ['bedrock-converse', makeBedrockConverseConversation(), 'btool_1'],
    ] as const)(
        '%s: never mutates a deeply frozen input across replace_tool_result, replace_tool_input, strip_media, strip_thinking, and summarize_range',
        (format, rawConv, callId) => {
            const conv = deepFreeze(rawConv);
            const inFlight = findInFlightTurnIndex(conv, { format });
            const res = editConversation(
                conv,
                [
                    { op: 'replace_tool_result', call_id: callId, replacement: 'Compact result.' },
                    { op: 'replace_tool_input', call_id: callId, replacement: 'Compact input.' },
                    { op: 'strip_media' },
                    { op: 'strip_thinking' },
                ],
                { format, ...(inFlight !== undefined ? { protected_from_turn: inFlight } : {}) },
            );
            expect(validateConversation(res.conversation, { format }).valid).toBe(true);
            expect(res.approx_tokens_saved).toBeGreaterThan(4_000);

            // Also verify drop_turns + summarize_range + alternation repair on a deeply frozen input.
            const dropTurn = format === 'openai-chat' ? 2 : 1;
            const dropRes = editConversation(conv, [{ op: 'drop_turns', from: dropTurn, to: dropTurn }], {
                format,
                ...(inFlight !== undefined ? { protected_from_turn: inFlight } : {}),
            });
            expect(validateConversation(dropRes.conversation, { format }).valid).toBe(true);

            const sumRes = editConversation(
                conv,
                [{ op: 'summarize_range', from: dropTurn, to: dropTurn, summary: 'Fetched quarterly report.' }],
                { format, ...(inFlight !== undefined ? { protected_from_turn: inFlight } : {}) },
            );
            expect(validateConversation(sumRes.conversation, { format }).valid).toBe(true);
        },
    );

    it.each(['anthropic', 'openai-chat', 'openai-responses', 'gemini', 'bedrock-converse'] as const)(
        '%s: applies multi-op replace_tool_result + replace_tool_input + drop_turns cleanly on frozen input',
        (format) => {
            const conv = deepFreeze(makeMultiTurnConversation(format, 8, 2_000));
            const index = inspectConversation(conv, { format });
            const inFlight = findInFlightTurnIndexFromTurns(index.turns);
            expect(inFlight).toBe(17);

            const ops: ConversationEditOp[] = [
                { op: 'replace_tool_result', call_id: 'call_0', replacement: 'Summary 0' },
                { op: 'replace_tool_input', call_id: 'call_0', replacement: 'Input 0' },
                { op: 'replace_tool_result', call_id: 'call_3', replacement: 'Summary 3' },
                { op: 'replace_tool_input', call_id: 'call_5', replacement: 'Input 5' },
                { op: 'drop_turns', from: 3, to: 4 },
            ];
            const res = editConversation(conv, ops, { format, protected_from_turn: inFlight });
            expect(res.turns_before).toBe(18);
            expect(res.turns_after).toBe(16);
            expect(res.approx_tokens_saved).toBeGreaterThan(2_000);
            expect(validateConversation(res.conversation, { format }).valid).toBe(true);

            // Untouched items share references via copy-on-write while modified turns are cloned.
            const beforeItems =
                (conv as { messages?: unknown[]; _arrayConversation?: unknown[] }).messages ??
                (conv as { _arrayConversation: unknown[] })._arrayConversation;
            const afterItems =
                (res.conversation as { messages?: unknown[]; _arrayConversation?: unknown[] }).messages ??
                (res.conversation as { _arrayConversation: unknown[] })._arrayConversation;
            // Initial user turn (index 0) and trailing in-flight turn (last) were not modified.
            expect(afterItems[0]).toBe(beforeItems[0]);
            expect(afterItems[afterItems.length - 1]).toBe(beforeItems[beforeItems.length - 1]);
            // Modified turn (index 1, call_0) was cloned, not mutated in place.
            expect(afterItems[1]).not.toBe(beforeItems[1]);
        },
    );

    it('handles a 2,000-turn conversation with ~1,990 targeted replacement ops cleanly and accurately', () => {
        const pairs = 1_000;
        const conv = makeMultiTurnConversation('anthropic', pairs, 256);
        const ops: ConversationEditOp[] = [];
        for (let i = 0; i < pairs - 5; i++) {
            ops.push({ op: 'replace_tool_result', call_id: `call_${i}`, replacement: `R${i}` });
            ops.push({ op: 'replace_tool_input', call_id: `call_${i}`, replacement: `I${i}` });
        }

        const index = inspectConversation(conv, { format: 'anthropic', top_k_heaviest: 0, preview_chars: 0 });
        expect(index.turn_count).toBe(2_002);
        const inFlight = findInFlightTurnIndexFromTurns(index.turns);
        expect(inFlight).toBe(2_001);

        const res = editConversation(conv, ops, { format: 'anthropic', protected_from_turn: inFlight });
        expect(res.turns_before).toBe(2_002);
        expect(res.turns_after).toBe(2_002);
        expect(res.applied).toHaveLength((pairs - 5) * 2);
        expect(res.approx_tokens_saved).toBeGreaterThan(100_000);
        expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
    });

    it('handles a 25 MB tool-result conversation (50 pairs x 500 KB) without mutating or cloning untouched payloads', () => {
        const pairs = 50;
        const payloadBytes = 500_000;
        const payload = 'Z'.repeat(payloadBytes);
        const messages: Array<Record<string, unknown>> = [
            { role: 'user', content: [{ type: 'text', text: 'Analyze large files.' }] },
        ];
        for (let i = 0; i < pairs; i++) {
            messages.push({
                role: 'assistant',
                content: [{ type: 'tool_use', id: `big_${i}`, name: 'read_file', input: { path: `f_${i}.txt` } }],
            });
            messages.push({
                role: 'user',
                content: [{ type: 'tool_result', tool_use_id: `big_${i}`, content: payload }],
            });
        }
        messages.push({
            role: 'assistant',
            content: [{ type: 'tool_use', id: 'big_tail', name: 'edit_context_window', input: {} }],
        });
        const conv = { messages, _llumiverse_meta: { turnNumber: pairs } };

        const index = inspectConversation(conv, { format: 'anthropic', top_k_heaviest: 5, preview_chars: 80 });
        expect(index.turn_count).toBe(102);
        expect(index.heaviest_items).toHaveLength(5);
        expect(index.heaviest_items[0].chars).toBe(payloadBytes);
        expect(index.heaviest_items[0].preview.length).toBe(80);

        const inFlight = findInFlightTurnIndexFromTurns(index.turns);
        expect(inFlight).toBe(101);

        const ops: ConversationEditOp[] = [];
        for (let i = 0; i < 40; i++) {
            ops.push({ op: 'replace_tool_result', call_id: `big_${i}`, replacement: `Summary for file ${i}` });
        }
        const res = editConversation(conv, ops, { format: 'anthropic', protected_from_turn: inFlight });
        expect(validateConversation(res.conversation, { format: 'anthropic' }).valid).toBe(true);
        // 40 x 500,000 chars ~= 5,000,000 tokens saved
        expect(res.approx_tokens_saved).toBeGreaterThan(4_900_000);

        const afterMessages = (res.conversation as { messages: Array<Record<string, unknown>> }).messages;
        // Untouched 500 KB turn (pair 45 -> message index 92) shares the exact original reference.
        expect(afterMessages[92]).toBe(conv.messages[92]);
        // Edited turn (pair 0 -> message index 2) was copy-on-write replaced; original still holds 500 KB payload.
        expect(afterMessages[2]).not.toBe(conv.messages[2]);
        expect((conv.messages[2].content as Array<{ content: string }>)[0].content.length).toBe(payloadBytes);
    });
});
