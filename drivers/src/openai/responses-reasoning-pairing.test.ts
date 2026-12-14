import { editConversation, PromptRole, Providers } from '@llumiverse/core';
import type OpenAI from 'openai';
import { describe, expect, it, vi } from 'vitest';
import {
    convertOpenAIFunctionItemsToText,
    OpenAIResponsesDriverBase,
    sanitizeResponsesReasoningPairing,
} from './index.js';

type ResponseInputItem = OpenAI.Responses.ResponseInputItem;

class TestResponsesDriver extends OpenAIResponsesDriverBase {
    provider: OpenAIResponsesDriverBase['provider'] = Providers.openai;
    service: OpenAI;

    constructor(
        create: (request: unknown) => Promise<unknown>,
        compact: (request: unknown) => Promise<unknown> = () => Promise.reject(new Error('not expected')),
    ) {
        super({});
        this.service = { responses: { create, compact } } as unknown as OpenAI;
    }
}

function makeCompletionResponse() {
    return {
        id: 'resp-1',
        object: 'response',
        created_at: 1,
        model: 'gpt-6.2-sol',
        status: 'completed',
        output: [
            {
                id: 'msg-done',
                type: 'message',
                role: 'assistant',
                status: 'completed',
                content: [{ type: 'output_text', text: 'Done.', annotations: [], logprobs: [] }],
            },
        ],
        output_text: 'Done.',
        parallel_tool_calls: true,
        tool_choice: 'auto',
        tools: [],
        error: null,
        incomplete_details: null,
        instructions: null,
        metadata: null,
        temperature: null,
        top_p: null,
        usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15, input_tokens_details: { cached_tokens: 0 } },
    } as unknown as OpenAI.Responses.Response;
}

const PROD_RS_ID = 'rs_0773af2c794bd09a006b1f0a069a9887d1a96412c36a94d9fc';
const PROD_FC_ID = 'fc_0773af2c794bd09a006b1f0a078f7087d196b8641cd8e1aa18';

describe('sanitizeResponsesReasoningPairing', () => {
    it('returns valid paired [reasoning, function_call, ...] turns untouched (preserving prompt cache and IDs)', () => {
        const items: ResponseInputItem[] = [
            { type: 'message', role: 'user', content: 'Analyze report' },
            {
                type: 'reasoning',
                id: PROD_RS_ID,
                summary: [{ type: 'summary_text', text: 'Checking docs' }],
                encrypted_content: 'enc_state',
            },
            {
                type: 'function_call',
                id: PROD_FC_ID,
                call_id: 'call_1',
                name: 'fetch_documents',
                arguments: '{"id":"1"}',
                status: 'completed',
            },
            {
                type: 'function_call',
                id: 'fc_parallel_2',
                call_id: 'call_2',
                name: 'search_documents',
                arguments: '{"q":"costs"}',
                status: 'completed',
            },
            { type: 'function_call_output', call_id: 'call_1', output: 'doc content' },
            { type: 'function_call_output', call_id: 'call_2', output: 'search hits' },
        ];
        const warn = vi.fn();

        const sanitized = sanitizeResponsesReasoningPairing(items, {
            logger: { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() },
            provider: Providers.openai,
            model: 'gpt-6.2-sol',
            isReasoningModel: true,
        });

        expect(sanitized).toBe(items);
        expect(warn).not.toHaveBeenCalled();
    });

    it('preserves paired reasoning when an assistant preamble message sits before a function_call', () => {
        const items: ResponseInputItem[] = [
            { type: 'message', role: 'user', content: 'Look it up' },
            {
                type: 'reasoning',
                id: PROD_RS_ID,
                summary: [{ type: 'summary_text', text: 'Explain then call' }],
                encrypted_content: 'enc_state',
            },
            {
                type: 'message',
                id: 'msg_preamble',
                role: 'assistant',
                status: 'completed',
                content: [{ type: 'output_text', text: 'Checking now.', annotations: [] }],
            },
            {
                type: 'function_call',
                id: PROD_FC_ID,
                call_id: 'call_1',
                name: 'lookup',
                arguments: '{}',
            },
            { type: 'function_call_output', call_id: 'call_1', output: 'ok' },
        ];

        expect(sanitizeResponsesReasoningPairing(items)).toBe(items);
    });

    it('strips server item id from an orphaned fc_* function_call while keeping call_id and output symmetry intact', () => {
        const orphanedCall: ResponseInputItem = {
            type: 'function_call',
            id: PROD_FC_ID,
            call_id: 'call_1',
            name: 'fetch_documents',
            arguments: '{"id":"1"}',
            status: 'completed',
        };
        const items: ResponseInputItem[] = [
            { type: 'message', role: 'user', content: 'Analyze report' },
            orphanedCall,
            { type: 'function_call_output', call_id: 'call_1', output: 'Summary: Q3 revenue grew 18%.' },
        ];
        const snapshot = JSON.stringify(items);
        const warn = vi.fn();

        const sanitized = sanitizeResponsesReasoningPairing(items, {
            logger: { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() },
            provider: Providers.openai,
            model: 'gpt-6.2-sol',
            isReasoningModel: true,
        });

        // Caller items must never be mutated.
        expect(JSON.stringify(items)).toBe(snapshot);
        // Server `id` is stripped; `call_id`, `name`, `arguments`, and `function_call_output` stay paired.
        expect(sanitized[1]).toEqual({
            type: 'function_call',
            call_id: 'call_1',
            name: 'fetch_documents',
            arguments: '{"id":"1"}',
            status: 'completed',
        });
        expect('id' in sanitized[1]).toBe(false);
        expect(sanitized[2]).toEqual(items[2]);
        expect(warn).toHaveBeenCalledWith(
            expect.objectContaining({
                model: 'gpt-6.2-sol',
                stripped_function_call_id_count: 1,
                first_function_call_id: PROD_FC_ID,
            }),
            expect.stringContaining('orphaned function_call'),
        );
    });

    it('does not log a warning for non-reasoning models whose function_calls naturally omit reasoning items', () => {
        const items: ResponseInputItem[] = [
            { type: 'message', role: 'user', content: 'Search' },
            { type: 'function_call', id: 'fc_41', call_id: 'call_1', name: 'search', arguments: '{}' },
            { type: 'function_call_output', call_id: 'call_1', output: 'hit' },
        ];
        const warn = vi.fn();

        const sanitized = sanitizeResponsesReasoningPairing(items, {
            logger: { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() },
            provider: Providers.openai,
            model: 'gpt-4.1',
            isReasoningModel: false,
        });

        expect('id' in sanitized[1]).toBe(false);
        expect(warn).not.toHaveBeenCalled();
    });

    it('drops dangling reasoning items that have no following assistant output item', () => {
        const items: ResponseInputItem[] = [
            { type: 'message', role: 'user', content: 'First question' },
            {
                type: 'reasoning',
                id: 'rs_dangling_mid',
                summary: [{ type: 'summary_text', text: 'Interrupted' }],
                encrypted_content: 'enc_1',
            },
            { type: 'message', role: 'user', content: 'Retry please' },
            {
                type: 'reasoning',
                id: 'rs_dangling_tail',
                summary: [{ type: 'summary_text', text: 'Also interrupted' }],
                encrypted_content: 'enc_2',
            },
        ];
        const warn = vi.fn();

        const sanitized = sanitizeResponsesReasoningPairing(items, {
            logger: { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() },
            provider: Providers.openai,
            model: 'gpt-6.2-sol',
            isReasoningModel: true,
        });

        expect(sanitized).toEqual([
            { type: 'message', role: 'user', content: 'First question' },
            { type: 'message', role: 'user', content: 'Retry please' },
        ]);
        expect(warn).toHaveBeenCalledWith(
            expect.objectContaining({
                dropped_reasoning_count: 2,
                first_reasoning_id: 'rs_dangling_mid',
            }),
            expect.stringContaining('dangling reasoning'),
        );
    });
});

describe('convertOpenAIFunctionItemsToText reasoning safety', () => {
    it('drops reasoning items whose paired function_calls are converted to plain text', () => {
        const items: ResponseInputItem[] = [
            { type: 'message', role: 'user', content: 'Analyze report' },
            {
                type: 'reasoning',
                id: PROD_RS_ID,
                summary: [{ type: 'summary_text', text: 'Need docs' }],
                encrypted_content: 'enc_state',
            },
            {
                type: 'function_call',
                id: PROD_FC_ID,
                call_id: 'call_1',
                name: 'fetch_documents',
                arguments: '{"id":"1"}',
            },
            { type: 'function_call_output', call_id: 'call_1', output: 'doc content' },
        ];

        const converted = convertOpenAIFunctionItemsToText(items);

        expect(converted.some((item) => 'type' in item && item.type === 'reasoning')).toBe(false);
        expect(converted).toEqual([
            { type: 'message', role: 'user', content: 'Analyze report' },
            { role: 'assistant', content: '[Tool call: fetch_documents({"id":"1"})]' },
            { role: 'user', content: '[Tool result: doc content]' },
        ]);
    });
});

describe('OpenAIResponsesDriverBase end-to-end replay after editConversation and pre-orphaned history', () => {
    it('replays intact [rs_*, fc_*] pairs after editConversation with strip_thinking + replace_tool_result', async () => {
        const conversation = {
            _arrayConversation: [
                { type: 'message', role: 'user', content: 'Analyze Q3 report.' },
                {
                    type: 'reasoning',
                    id: PROD_RS_ID,
                    summary: [{ type: 'summary_text', text: 'Fetch Q3 doc' }],
                    encrypted_content: 'enc_q3',
                },
                {
                    type: 'function_call',
                    id: PROD_FC_ID,
                    call_id: 'call_q3',
                    name: 'fetch_documents',
                    arguments: '{"id":"q3"}',
                    status: 'completed',
                },
                { type: 'function_call_output', call_id: 'call_q3', output: 'X'.repeat(16_000) },
                {
                    type: 'reasoning',
                    id: 'rs_edit',
                    summary: [{ type: 'summary_text', text: 'Compact context' }],
                    encrypted_content: 'enc_edit',
                },
                {
                    type: 'function_call',
                    id: 'fc_edit',
                    call_id: 'call_edit',
                    name: 'edit_context_window',
                    arguments: '{}',
                    status: 'completed',
                },
            ],
            _llumiverse_meta: { turnNumber: 2 },
        };

        const edited = editConversation(
            conversation,
            [
                { op: 'replace_tool_result', call_id: 'call_q3', replacement: 'Q3 revenue grew 18%.' },
                { op: 'strip_thinking' },
            ],
            { format: 'openai-responses', protected_from_turn: 3 },
        );

        const create = vi.fn(async (_req: unknown) => makeCompletionResponse());
        const driver = new TestResponsesDriver(create);
        const warn = vi.fn();
        driver.logger = { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() };

        await driver.execute(
            [{ role: PromptRole.tool, tool_use_id: 'call_edit', content: '{"approx_tokens_saved":3900}' }],
            {
                model: 'gpt-6.2-sol',
                conversation: edited.conversation,
                tools: [
                    { name: 'fetch_documents', description: 'Fetch docs', input_schema: { type: 'object' } },
                    { name: 'edit_context_window', description: 'Edit context', input_schema: { type: 'object' } },
                ],
            },
        );

        const sent = create.mock.calls[0][0] as { input: Array<Record<string, unknown>> };
        expect(sent.input.findIndex((i) => i.id === PROD_RS_ID)).toBe(1);
        expect(sent.input.findIndex((i) => i.id === PROD_FC_ID)).toBe(2);
        expect(warn).not.toHaveBeenCalled();
    });

    it.each(['execute', 'stream', 'compact'] as const)(
        'sanitizes pre-orphaned fc_* items in %s requests so OpenAI never receives fc_* without its rs_*',
        async (mode) => {
            const preCorruptedConversation = {
                _arrayConversation: [
                    { type: 'message', role: 'user', content: 'Analyze Q3 report.' },
                    {
                        type: 'function_call',
                        id: PROD_FC_ID,
                        call_id: 'call_q3',
                        name: 'fetch_documents',
                        arguments: '{"id":"q3"}',
                        status: 'completed',
                    },
                    { type: 'function_call_output', call_id: 'call_q3', output: 'Q3 revenue grew 18%.' },
                ],
                _llumiverse_meta: { turnNumber: 2 },
            };

            const create = vi.fn(async (req: unknown) =>
                (req as { stream?: boolean }).stream
                    ? (async function* () {
                          yield {
                              type: 'response.completed',
                              sequence_number: 1,
                              response: makeCompletionResponse(),
                          };
                      })()
                    : makeCompletionResponse(),
            );
            const compact = vi.fn(async (_req: unknown) => ({
                id: 'cmp-1',
                object: 'response.compaction',
                created_at: 1,
                output: [{ id: 'cmp_item', type: 'compaction', encrypted_content: 'opaque' }],
                usage: {
                    input_tokens: 10,
                    output_tokens: 5,
                    total_tokens: 15,
                    input_tokens_details: { cached_tokens: 0 },
                },
            }));
            const driver = new TestResponsesDriver(create, compact);
            const warn = vi.fn();
            driver.logger = { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() };

            const options = {
                model: 'gpt-6.2-sol',
                conversation: preCorruptedConversation,
                tools: [{ name: 'fetch_documents', description: 'Fetch docs', input_schema: { type: 'object' } }],
                ...(mode === 'compact' ? { compact_conversation: {} } : {}),
            };

            if (mode === 'stream') {
                const stream = await driver.stream([{ role: PromptRole.user, content: 'Summarize.' }], options);
                for await (const _chunk of stream) {
                    // consume
                }
            } else {
                await driver.execute(
                    mode === 'compact' ? [] : [{ role: PromptRole.user, content: 'Summarize.' }],
                    options,
                );
            }

            const mockCall = mode === 'compact' ? compact.mock.calls[0][0] : create.mock.calls[0][0];
            const sentInput = (mockCall as { input: Array<Record<string, unknown>> }).input;
            const sentCall = sentInput.find((i) => i.type === 'function_call');
            const sentOutput = sentInput.find((i) => i.type === 'function_call_output');
            expect(sentCall).toMatchObject({
                type: 'function_call',
                call_id: 'call_q3',
                name: 'fetch_documents',
                arguments: '{"id":"q3"}',
            });
            expect(sentCall).not.toHaveProperty('id');
            expect(sentOutput).toMatchObject({
                type: 'function_call_output',
                call_id: 'call_q3',
                output: 'Q3 revenue grew 18%.',
            });
            expect(warn).toHaveBeenCalledWith(
                expect.objectContaining({ first_function_call_id: PROD_FC_ID }),
                expect.stringContaining('orphaned function_call'),
            );
        },
    );
});
