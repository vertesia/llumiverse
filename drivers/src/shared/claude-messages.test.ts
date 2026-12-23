import { AnthropicError, APIError, RetryableError } from '@anthropic-ai/sdk/error';
import type { MessageParam } from '@anthropic-ai/sdk/resources/messages.js';
import { type DataSource, type ExecutionOptions, PromptRole, type PromptSegment } from '@llumiverse/core';
import { describe, expect, it, vi } from 'vitest';
import {
    anthropicUsageToTokenUsage,
    buildClaudeStreamingConversation,
    ClaudeInvalidRequestError,
    ClaudeStreamError,
    claudeServiceTier,
    formatAnthropicLlumiverseError,
    formatClaudePrompt,
    getClaudePayload,
    isClaudeErrorRetryable,
    mergeConsecutiveUserMessages,
    streamClaudeCompletion,
    updateClaudeConversation,
} from './claude-messages.js';

describe('formatClaudePrompt', () => {
    const imageSource = (): DataSource => ({
        name: 'page.jpg',
        mime_type: 'image/jpeg',
        getStream: vi.fn().mockResolvedValue(
            new ReadableStream({
                start(controller) {
                    controller.enqueue(new Uint8Array([1, 2, 3]));
                    controller.close();
                },
            }),
        ),
        getURL: vi.fn(),
        getURI: vi.fn(),
    });

    it('warns and skips video attachments', async () => {
        const getStream = vi.fn();
        const warn = vi.fn();
        const segments = [
            {
                role: PromptRole.user,
                content: 'Look at this',
                files: [
                    {
                        name: 'clip.mp4',
                        mime_type: 'video/mp4',
                        getStream,
                    },
                ],
            },
        ] as unknown as PromptSegment[];

        const prompt = await formatClaudePrompt(segments, { model: 'claude-haiku-4-5' } as never, { warn });

        expect(prompt.messages).toEqual([
            {
                role: 'user',
                content: [{ type: 'text', text: 'Look at this' }],
            },
        ]);
        expect(getStream).not.toHaveBeenCalled();
        expect(warn).toHaveBeenCalledWith(
            { file_name: 'clip.mp4', mime_type: 'video/mp4' },
            '[Claude] Skipping unsupported video attachment',
        );
    });

    it('places a routed cache breakpoint after stable source attachments and before the final task', async () => {
        const options: ExecutionOptions = {
            model: 'claude-sonnet-4-6',
            prompt_cache_key: 'document-prefix',
            result_schema: { type: 'object', properties: { value: { type: 'string' } } },
        };
        const prompt = await formatClaudePrompt(
            [
                { role: PromptRole.user, content: 'stable document source', files: [imageSource()] },
                { role: PromptRole.user, content: 'dynamic extraction task' },
            ],
            options,
        );

        const { payload } = getClaudePayload(options, prompt);

        expect(payload.messages).toEqual([
            {
                role: 'user',
                content: [
                    { type: 'text', text: 'stable document source' },
                    {
                        type: 'image',
                        source: { type: 'base64', media_type: 'image/jpeg', data: 'AQID' },
                        cache_control: { type: 'ephemeral' },
                    },
                    { type: 'text', text: expect.stringContaining('dynamic extraction task') },
                ],
            },
        ]);
        expect(payload.messages[0].content[2]).toMatchObject({ text: expect.stringContaining('"value"') });
    });

    it('keeps the routed source prefix stable across different tasks and schemas', async () => {
        const createPayload = async (task: string, field: string) => {
            const options: ExecutionOptions = {
                model: 'claude-sonnet-4-6',
                prompt_cache_key: 'document-prefix',
                result_schema: { type: 'object', properties: { [field]: { type: 'string' } } },
            };
            const prompt = await formatClaudePrompt(
                [
                    { role: PromptRole.system, content: 'shared system' },
                    { role: PromptRole.user, content: 'stable document source' },
                    { role: PromptRole.user, content: task },
                ],
                options,
            );
            return getClaudePayload(options, prompt).payload;
        };

        const extraction = await createPayload('extract fields', 'invoice_number');
        const review = await createPayload('review fields', 'review_verdict');
        const extractionContent = extraction.messages[0].content;
        const reviewContent = review.messages[0].content;

        expect(extraction.system).toEqual(review.system);
        expect(Array.isArray(extractionContent) ? extractionContent[0] : undefined).toEqual(
            Array.isArray(reviewContent) ? reviewContent[0] : undefined,
        );
        expect(JSON.stringify(extraction.system)).not.toContain('invoice_number');
        expect(JSON.stringify(review.system)).not.toContain('review_verdict');
        expect(Array.isArray(extractionContent) ? extractionContent[1] : undefined).toMatchObject({
            type: 'text',
            text: expect.stringContaining('invoice_number'),
        });
        expect(Array.isArray(reviewContent) ? reviewContent[1] : undefined).toMatchObject({
            type: 'text',
            text: expect.stringContaining('review_verdict'),
        });
    });

    it('moves the agent tail breakpoint to the end as the conversation grows', () => {
        const messages = Array.from({ length: 49 }, (_, index) => ({
            role: (index % 2 === 0 ? 'user' : 'assistant') as 'user' | 'assistant',
            content: [{ type: 'text' as const, text: `block-${index}` }],
        }));
        const options: ExecutionOptions = {
            model: 'claude-sonnet-4-6',
            prompt_cache_key: 'agent-stable-prefix',
            model_options: { cache_ttl: '1h' } as never,
        };

        const first = getClaudePayload(options, {
            system: [{ type: 'text', text: 'system' }],
            messages: messages.slice(0, 25),
        }).payload;
        const second = getClaudePayload(options, {
            system: [{ type: 'text', text: 'system' }],
            messages,
        }).payload;

        const markedMessages = (payload: typeof first) =>
            payload.messages.flatMap((message, messageIndex) =>
                Array.isArray(message.content)
                    ? message.content
                          .map((block) => ('cache_control' in block ? messageIndex : undefined))
                          .filter((index): index is number => index !== undefined)
                    : [],
            );
        const withoutMarkers = (payload: typeof first) =>
            JSON.parse(JSON.stringify(payload.messages, (key, value) => (key === 'cache_control' ? undefined : value)));

        expect(withoutMarkers(second).slice(0, first.messages.length)).toEqual(withoutMarkers(first));
        // Sonnet 4.6 keeps earlier turns' thinking, so its history is never pruned: only the tail is marked.
        expect(markedMessages(first)).toEqual([24]);
        expect(markedMessages(second)).toEqual([48]);
        const pruned = getClaudePayload(
            { ...options, model: 'claude-sonnet-4-5' },
            { system: [{ type: 'text', text: 'system' }], messages },
        ).payload;
        // Sonnet 4.5 is pruned at turn boundaries, so the two plain user turns before the tail are marked too.
        expect(markedMessages(pruned)).toEqual([44, 46, 48]);
        expect(second.system).toEqual([
            { type: 'text', text: 'system', cache_control: { type: 'ephemeral', ttl: '1h' } },
        ]);
        expect(second.messages[48].content[0]).toMatchObject({ cache_control: { type: 'ephemeral', ttl: '1h' } });
    });

    it('keeps one stable result-schema system block across agent tool continuations', async () => {
        const options: ExecutionOptions = {
            model: 'claude-sonnet-4-6',
            prompt_cache_key: 'agent-stable-prefix',
            result_schema: { type: 'object', properties: { value: { type: 'string' } } },
        };
        const initial = await formatClaudePrompt(
            [
                { role: PromptRole.system, content: 'agent instructions' },
                { role: PromptRole.user, content: 'start work' },
            ],
            options,
        );
        const continuation = await formatClaudePrompt(
            [{ role: PromptRole.tool, tool_use_id: 'tool-1', content: 'first result' }],
            options,
        );
        const nextContinuation = await formatClaudePrompt(
            [{ role: PromptRole.tool, tool_use_id: 'tool-2', content: 'second result' }],
            options,
        );

        const firstConversation = updateClaudeConversation(initial, continuation);
        const secondConversation = updateClaudeConversation(firstConversation, nextContinuation);
        const schemaBlocks = secondConversation.system?.filter((block) => block.text.includes('JSON Schema'));

        expect(initial.messages[0].content[0]).toEqual({ type: 'text', text: 'start work' });
        expect(firstConversation.system).toEqual(secondConversation.system);
        expect(schemaBlocks).toHaveLength(1);
        expect(schemaBlocks?.[0].text).toContain('"value"');
    });

    it('collapses legacy duplicate agent result-schema system blocks on the next continuation', async () => {
        const options: ExecutionOptions = {
            model: 'claude-sonnet-4-6',
            prompt_cache_key: 'agent-stable-prefix',
            result_schema: { type: 'object', properties: { value: { type: 'string' } } },
        };
        const continuation = await formatClaudePrompt(
            [{ role: PromptRole.tool, tool_use_id: 'tool-1', content: 'result' }],
            options,
        );
        const schemaBlock = continuation.system?.find((block) => block.text.includes('JSON Schema'));
        expect(schemaBlock).toBeDefined();
        if (!schemaBlock) throw new Error('Expected generated result-schema system block');
        const legacyConversation = {
            messages: [{ role: 'user' as const, content: [{ type: 'text' as const, text: 'start work' }] }],
            system: [
                { type: 'text' as const, text: 'agent instructions' },
                schemaBlock,
                { ...schemaBlock },
                { ...schemaBlock },
            ],
        };

        const repaired = updateClaudeConversation(legacyConversation, continuation);

        expect(repaired.system?.filter((block) => block.text.includes('JSON Schema'))).toHaveLength(1);
    });

    it('appends a user turn when the conversation ends with an assistant message on no-prefill models', () => {
        const options: ExecutionOptions = { model: 'claude-fable-5' };
        const prompt = {
            system: undefined,
            messages: [
                { role: 'user' as const, content: [{ type: 'text' as const, text: 'do the task' }] },
                { role: 'assistant' as const, content: [{ type: 'text' as const, text: 'partial answer' }] },
            ],
        };

        const { payload } = getClaudePayload(options, prompt);

        const last = payload.messages[payload.messages.length - 1];
        expect(last).toEqual({ role: 'user', content: [{ type: 'text', text: 'Continue.' }] });
    });

    it('preserves intentional assistant prefill on pre-4.6 models', () => {
        const options: ExecutionOptions = { model: 'claude-3-5-sonnet-20241022' };
        const prompt = {
            system: undefined,
            messages: [
                { role: 'user' as const, content: [{ type: 'text' as const, text: 'answer as JSON' }] },
                { role: 'assistant' as const, content: [{ type: 'text' as const, text: '{' }] },
            ],
        };

        const { payload } = getClaudePayload(options, prompt);

        const last = payload.messages[payload.messages.length - 1];
        expect(last?.role).toBe('assistant');
    });

    it('does not touch conversations already ending with a user turn', () => {
        const options: ExecutionOptions = { model: 'claude-fable-5' };
        const prompt = {
            system: undefined,
            messages: [
                { role: 'assistant' as const, content: [{ type: 'text' as const, text: 'previous reply' }] },
                { role: 'user' as const, content: [{ type: 'text' as const, text: 'next instruction' }] },
            ],
        };

        const { payload } = getClaudePayload(options, prompt);

        expect(payload.messages).toHaveLength(2);
        expect(payload.messages[payload.messages.length - 1]?.role).toBe('user');
    });

    it('maps private required-tool hints to native Claude tool choice', () => {
        const { payload } = getClaudePayload(
            {
                model: 'claude-haiku-4-5',
                tools: [{ name: 'write_artifact', input_schema: { type: 'object', properties: {} } }],
                model_options: {
                    _option_id: 'anthropic-claude',
                    tool_choice: 'required',
                    required_tool_name: 'write_artifact',
                    parallel_tool_calls: false,
                } as never,
            },
            { messages: [{ role: 'user', content: [{ type: 'text', text: 'Act now.' }] }] },
        );

        expect(payload.tool_choice).toEqual({
            type: 'tool',
            name: 'write_artifact',
            disable_parallel_tool_use: true,
        });
    });

    it('preserves adaptive thinking for a forced Claude tool turn', () => {
        const { payload } = getClaudePayload(
            {
                model: 'claude-sonnet-4-6',
                tools: [{ name: 'write_artifact', input_schema: { type: 'object', properties: {} } }],
                model_options: {
                    _option_id: 'anthropic-claude',
                    effort: 'medium',
                    tool_choice: 'required',
                    required_tool_name: 'write_artifact',
                } as never,
            },
            { messages: [{ role: 'user', content: [{ type: 'text', text: 'Act now.' }] }] },
        );

        expect(payload.tool_choice).toEqual({
            type: 'tool',
            name: 'write_artifact',
            disable_parallel_tool_use: false,
        });
        expect(payload.thinking).toEqual({ type: 'adaptive', display: 'omitted' });
        expect(payload.output_config).toEqual({ effort: 'medium' });
    });

    it('disables only manual extended thinking for forced Anthropic-compatible tool turns', () => {
        const { payload } = getClaudePayload(
            {
                model: 'claude-3-7-sonnet',
                tools: [{ name: 'write_artifact', input_schema: { type: 'object', properties: {} } }],
                model_options: {
                    _option_id: 'anthropic-claude',
                    thinking_budget_tokens: 8_000,
                    tool_choice: 'required',
                    required_tool_name: 'write_artifact',
                } as never,
            },
            { messages: [{ role: 'user', content: [{ type: 'text', text: 'Act now.' }] }] },
        );

        expect(payload.tool_choice).toMatchObject({ type: 'tool', name: 'write_artifact' });
        expect(payload.thinking).toEqual({ type: 'disabled' });
    });

    it('keeps sampling parameters suppressed for a forced future-Claude tool turn', () => {
        const { payload } = getClaudePayload(
            {
                model: 'claude-fable-5',
                tools: [{ name: 'write_artifact', input_schema: { type: 'object', properties: {} } }],
                model_options: {
                    _option_id: 'anthropic-claude',
                    effort: 'medium',
                    temperature: 0.4,
                    top_p: 0.8,
                    top_k: 20,
                    tool_choice: 'required',
                    required_tool_name: 'write_artifact',
                } as never,
            },
            { messages: [{ role: 'user', content: [{ type: 'text', text: 'Act now.' }] }] },
        );

        expect(payload.tool_choice).toMatchObject({ type: 'tool', name: 'write_artifact' });
        expect(payload.thinking).toEqual({ type: 'adaptive', display: 'omitted' });
        expect(payload.output_config).toEqual({ effort: 'medium' });
        expect(payload.temperature).toBeUndefined();
        expect(payload.top_p).toBeUndefined();
        expect(payload.top_k).toBeUndefined();
    });

    it('rejects forced tool choice for Claude Mythos preview turns', () => {
        expect(() =>
            getClaudePayload(
                {
                    model: 'claude-mythos-preview',
                    tools: [{ name: 'write_artifact', input_schema: { type: 'object', properties: {} } }],
                    model_options: {
                        _option_id: 'anthropic-claude',
                        effort: 'medium',
                        tool_choice: 'required',
                        required_tool_name: 'write_artifact',
                    } as never,
                },
                { messages: [{ role: 'user', content: [{ type: 'text', text: 'Act now.' }] }] },
            ),
        ).toThrowError(
            expect.objectContaining({
                name: 'ToolChoiceConfigurationError',
                retryable: false,
                code: 400,
                message: expect.stringContaining('does not support forced tool choice'),
            }),
        );
    });

    it('preserves adaptive thinking and forced tool choice for released Claude Mythos turns', () => {
        const { payload } = getClaudePayload(
            {
                model: 'claude-mythos-5',
                tools: [{ name: 'write_artifact', input_schema: { type: 'object', properties: {} } }],
                model_options: {
                    _option_id: 'anthropic-claude',
                    effort: 'medium',
                    tool_choice: 'required',
                    required_tool_name: 'write_artifact',
                } as never,
            },
            { messages: [{ role: 'user', content: [{ type: 'text', text: 'Act now.' }] }] },
        );

        expect(payload.tool_choice).toMatchObject({ type: 'tool', name: 'write_artifact' });
        expect(payload.thinking).toEqual({ type: 'adaptive', display: 'omitted' });
        expect(payload.output_config).toEqual({ effort: 'medium' });
    });

    it('rejects a forced Claude tool turn when no tools are available', () => {
        expect(() =>
            getClaudePayload(
                {
                    model: 'claude-sonnet-4-6',
                    model_options: {
                        _option_id: 'anthropic-claude',
                        tool_choice: 'required',
                        required_tool_name: 'write_artifact',
                    } as never,
                },
                { messages: [{ role: 'user', content: [{ type: 'text', text: 'Act now.' }] }] },
            ),
        ).toThrowError(
            expect.objectContaining({
                name: 'ToolChoiceConfigurationError',
                retryable: false,
                code: 400,
            }),
        );
    });

    it('preserves model-option cache controls when no routing identity is supplied', () => {
        const options: ExecutionOptions = {
            model: 'claude-sonnet-4-6',
            model_options: { _option_id: 'anthropic-claude', cache_enabled: true } as never,
        };
        const prompt = {
            system: [{ type: 'text' as const, text: 'stable system prompt' }],
            messages: [{ role: 'user' as const, content: [{ type: 'text' as const, text: 'task' }] }],
        };

        const { payload } = getClaudePayload(options, prompt);

        expect(payload.system).toEqual([
            {
                type: 'text',
                text: 'stable system prompt',
                cache_control: { type: 'ephemeral' },
            },
        ]);
    });

    it('reports Claude cache reads and writes consistently for direct, Vertex, and Bedrock Mantle clients', () => {
        expect(
            anthropicUsageToTokenUsage({
                input_tokens: 25,
                output_tokens: 10,
                cache_read_input_tokens: 100,
                cache_creation_input_tokens: 50,
            }),
        ).toEqual({
            prompt: 175,
            prompt_new: 25,
            prompt_cached: 100,
            prompt_cache_write: 50,
            result: 10,
            total: 185,
        });
    });

    it('requests fast mode with its beta header unless the model has generally available fast mode', () => {
        const prompt = { system: [{ type: 'text' as const, text: 'system' }], messages: [] };
        const preview = getClaudePayload({ model: 'claude-opus-5', model_options: { speed: 'fast' } as never }, prompt);
        expect(preview.payload).toMatchObject({ speed: 'fast' });
        expect(preview.requestOptions?.headers).toEqual({ 'anthropic-beta': 'fast-mode-2026-02-01' });

        const both = getClaudePayload(
            { model: 'claude-3-7-sonnet-20250219', model_options: { speed: 'fast', max_tokens: 100_000 } as never },
            prompt,
        );
        expect(both.requestOptions?.headers).toEqual({
            'anthropic-beta': 'output-128k-2025-02-19,fast-mode-2026-02-01',
        });

        // A model with no known fast mode keeps the header it was always sent with.
        const unknown = getClaudePayload(
            { model: 'claude-sonnet-5-5', model_options: { speed: 'fast' } as never },
            prompt,
        );
        expect(unknown.payload).toMatchObject({ speed: 'fast' });
        expect(unknown.requestOptions?.headers).toEqual({
            'anthropic-beta': 'fast-mode-2026-02-01,thinking-binding-controls-2026-08-01',
        });
    });

    it.each(['claude-opus-5-5', 'claude-fable-5-2', 'claude-mythos-5-2'])(
        'requests generally available fast mode on %s without a fast mode beta header',
        (model) => {
            const prompt = { system: [{ type: 'text' as const, text: 'system' }], messages: [] };
            const bindingOnly = { 'anthropic-beta': 'thinking-binding-controls-2026-08-01' };
            const fast = getClaudePayload({ model, model_options: { speed: 'fast' } as never }, prompt);
            expect(fast.payload).toMatchObject({ speed: 'fast' });
            expect(fast.requestOptions?.headers).toEqual(bindingOnly);

            const standard = getClaudePayload({ model, model_options: { speed: 'standard' } as never }, prompt);
            expect(standard.payload).not.toHaveProperty('speed');
            expect(standard.requestOptions?.headers).toEqual(bindingOnly);
        },
    );

    it.each([
        'claude-fable-5-2',
        'claude-mythos-5-2',
        'claude-opus-5-6',
        'projects/p/locations/global/publishers/anthropic/models/claude-opus-5-6',
    ])('requests fast mode on Vertex AI for %s with the speed field and no fast mode beta header', (model) => {
        const prompt = { system: [{ type: 'text' as const, text: 'system' }], messages: [] };
        const options = { _option_id: 'vertexai-claude', speed: 'fast' } as const;
        const fast = getClaudePayload({ model, model_options: options }, prompt, 'vertexai');
        expect(fast.payload).toMatchObject({ model, speed: 'fast' });
        expect(fast.requestOptions?.headers?.['anthropic-beta']).not.toContain('fast-mode');

        const standard = getClaudePayload(
            { model, model_options: { ...options, speed: 'standard' } },
            prompt,
            'vertexai',
        );
        expect(standard.payload).not.toHaveProperty('speed');
    });

    it('builds a Claude Fable 5.2 request with always-on adaptive thinking and automatic tool choice', () => {
        const logger = { debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn() };
        const { payload, requestOptions } = getClaudePayload(
            {
                model: 'claude-fable-5-2',
                tools: [{ name: 'lookup', description: 'Look up', input_schema: { type: 'object', properties: {} } }],
                model_options: {
                    effort: 'xhigh',
                    include_thoughts: true,
                    temperature: 0.2,
                    top_p: 0.9,
                    top_k: 5,
                    thinking_budget_tokens: 4096,
                    tool_choice: 'required',
                } as never,
            },
            { messages: [{ role: 'user', content: 'question' }] },
            'anthropic',
            'stream',
            logger,
        );
        expect(payload).toMatchObject({
            model: 'claude-fable-5-2',
            thinking: {
                type: 'adaptive',
                display: 'summarized',
                block_binding: { prefix_mismatch_behavior: 'drop_block' },
            },
            output_config: { effort: 'xhigh' },
            tool_choice: { type: 'auto' },
        });
        expect(payload.temperature).toBeUndefined();
        expect(payload.top_p).toBeUndefined();
        expect(payload.top_k).toBeUndefined();
        expect(requestOptions?.headers).toEqual({ 'anthropic-beta': 'thinking-binding-controls-2026-08-01' });
        // Each caller option the request overrides is reported, by name only.
        expect(logger.warn.mock.calls.map(([entry]) => [entry.reason, entry.option_names])).toEqual(
            expect.arrayContaining([
                ['claude_thinking_mode', ['thinking_budget_tokens']],
                ['claude_forced_tool_choice', ['tool_choice']],
                ['claude_sampling_restriction', ['temperature', 'top_p', 'top_k']],
            ]),
        );
        expect(logger.warn).toHaveBeenCalledTimes(3);
    });

    it('reports fast mode as the fast tier, otherwise the service tier the response reports', () => {
        expect(claudeServiceTier({ service_tier: 'standard', speed: 'fast' })).toBe('fast');
        expect(claudeServiceTier({ service_tier: 'priority', speed: 'standard' })).toBe('priority');
        expect(claudeServiceTier({ service_tier: 'standard' })).toBe('standard');
        expect(claudeServiceTier({})).toBeUndefined();
    });

    it('reports the one-hour share of cache writes', () => {
        expect(
            anthropicUsageToTokenUsage({
                input_tokens: 25,
                output_tokens: 10,
                cache_creation_input_tokens: 50,
                cache_creation: { ephemeral_1h_input_tokens: 30 },
            }),
        ).toMatchObject({ prompt_cache_write: 50, prompt_cache_write_1h: 30 });
    });

    it('keeps the serialized cached conversation prefix immutable as tool turns are appended', () => {
        const largeHistoricalResult = `SOURCE:${'x'.repeat(12_000)}`;
        const historicalMessages = Array.from({ length: 14 }, (_, index) => ({
            role: (index % 2 === 0 ? 'assistant' : 'user') as 'assistant' | 'user',
            content: [
                index === 1
                    ? {
                          type: 'tool_result' as const,
                          tool_use_id: 'historical-read',
                          content: largeHistoricalResult,
                      }
                    : { type: 'text' as const, text: `historical-${index}` },
            ],
        }));
        const options: ExecutionOptions = {
            model: 'claude-sonnet-4-6',
            model_options: { cache_enabled: true } as never,
            stripTextMaxTokens: 8_000,
            conversation: { messages: historicalMessages },
        };

        const first = buildClaudeStreamingConversation(
            {
                messages: [
                    {
                        role: 'user',
                        content: [{ type: 'text', text: 'first new tool result' }],
                    },
                ],
            },
            [],
            [{ id: 'tool-1', tool_name: 'app_workspace_edit', tool_input: { path: 'src/App.tsx' } }],
            options,
            'anthropic',
        );
        const second = buildClaudeStreamingConversation(
            {
                messages: [
                    {
                        role: 'user',
                        content: [{ type: 'text', text: 'second new tool result' }],
                    },
                ],
            },
            [],
            [{ id: 'tool-2', tool_name: 'app_workspace_typecheck', tool_input: {} }],
            { ...options, conversation: first },
            'anthropic',
        );

        expect(JSON.stringify(first.messages)).toContain(largeHistoricalResult);
        expect(second.messages.slice(0, first.messages.length)).toEqual(first.messages);
        expect(JSON.stringify(second.messages.slice(0, first.messages.length))).toBe(JSON.stringify(first.messages));
    });

    it('retains sliding text truncation when prompt caching is disabled', () => {
        const largeHistoricalResult = `SOURCE:${'x'.repeat(12_000)}`;
        const conversation = buildClaudeStreamingConversation(
            {
                messages: Array.from({ length: 14 }, (_, index) => ({
                    role: (index % 2 === 0 ? 'assistant' : 'user') as 'assistant' | 'user',
                    content: [
                        index === 1
                            ? {
                                  type: 'tool_result' as const,
                                  tool_use_id: 'historical-read',
                                  content: largeHistoricalResult,
                              }
                            : { type: 'text' as const, text: `historical-${index}` },
                    ],
                })),
            },
            [],
            [{ id: 'tool-1', tool_name: 'app_workspace_edit', tool_input: { path: 'src/App.tsx' } }],
            {
                model: 'claude-sonnet-4-6',
                stripTextMaxTokens: 8_000,
            },
            'anthropic',
        );

        expect(JSON.stringify(conversation.messages)).not.toContain(largeHistoricalResult);
        expect(JSON.stringify(conversation.messages)).toContain('[Content truncated');
    });
});

describe('Sonnet between-tools payload', () => {
    it.each(['anthropic-claude', 'vertexai-claude', 'bedrock-mantle-claude'] as const)(
        'serializes only the mode for %s',
        (_option_id) => {
            const { payload, requestOptions } = getClaudePayload(
                {
                    model: 'claude-sonnet-5-5',
                    model_options: {
                        _option_id,
                        thinking_mode: 'between_tools',
                        effort: 'medium',
                        include_thoughts: true,
                        thinking_budget_tokens: 8000,
                        temperature: 0.5,
                    },
                },
                { messages: [{ role: 'user', content: 'Hello' }] },
            );
            expect(payload.thinking).toEqual({ type: 'between_tools' });
            expect(requestOptions).toBeUndefined();
            expect(payload.output_config).toEqual({ effort: 'medium' });
            expect(payload.temperature).toBeUndefined();
            expect(payload.tool_choice).toBeUndefined();
        },
    );
});

describe('Haiku 5.5 payload', () => {
    it.each(['anthropic-claude', 'vertexai-claude', 'bedrock-mantle-claude'] as const)(
        'requests thinking summaries without effort and removes legacy parameters for %s',
        (_option_id) => {
            const { payload, requestOptions } = getClaudePayload(
                {
                    model: 'claude-haiku-5-5',
                    model_options: {
                        _option_id,
                        include_thoughts: true,
                        thinking_budget_tokens: 8000,
                        temperature: 0.5,
                        top_p: 0.8,
                        top_k: 20,
                    },
                },
                { messages: [{ role: 'user', content: 'Hello' }] },
            );
            expect(payload.thinking).toEqual({
                type: 'adaptive',
                display: 'summarized',
                block_binding: { prefix_mismatch_behavior: 'drop_block' },
            });
            expect(requestOptions?.headers).toEqual({ 'anthropic-beta': 'thinking-binding-controls-2026-08-01' });
            expect(payload.output_config).toBeUndefined();
            expect(payload.temperature).toBeUndefined();
            expect(payload.top_p).toBeUndefined();
            expect(payload.top_k).toBeUndefined();
        },
    );
});

describe('anthropic-beta header', () => {
    it('keeps the 128k output beta alone for Claude 3.7, which does not bind thinking blocks', () => {
        const { requestOptions } = getClaudePayload(
            { model: 'claude-3-7-sonnet', model_options: { _option_id: 'anthropic-claude', max_tokens: 100_000 } },
            { messages: [{ role: 'user', content: 'Hello' }] },
        );
        expect(requestOptions?.headers).toEqual({ 'anthropic-beta': 'output-128k-2025-02-19' });
    });
});

describe('forced Claude tool choice', () => {
    const forcedOptions = (model: string): ExecutionOptions => ({
        model,
        tools: [{ name: 'write_artifact', input_schema: { type: 'object', properties: {} } }],
        model_options: {
            _option_id: 'anthropic-claude',
            tool_choice: 'required',
            required_tool_name: 'write_artifact',
            parallel_tool_calls: false,
        } as never,
    });
    const prompt = { messages: [{ role: 'user' as const, content: [{ type: 'text' as const, text: 'Act now.' }] }] };
    const logger = () => ({ debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn() });

    it.each([
        'claude-opus-5-5',
        'claude-sonnet-5-5',
        'global.anthropic.claude-sonnet-5-5',
        // Plausible future generations keep the latest behaviour.
        'claude-sonnet-5-6',
        'claude-opus-6',
    ])('falls back to automatic tool choice and logs it for %s', (model) => {
        const log = logger();
        const { payload } = getClaudePayload(forcedOptions(model), prompt, 'anthropic', 'execute', log);
        expect(payload.tool_choice).toEqual({ type: 'auto', disable_parallel_tool_use: true });
        expect(log.warn).toHaveBeenCalledWith(
            expect.objectContaining({
                model,
                option_names: ['tool_choice', 'required_tool_name'],
                reason: 'claude_forced_tool_choice',
            }),
            expect.any(String),
        );
    });

    it.each(['claude-haiku-5-5', 'claude-opus-5', 'claude-sonnet-5', 'claude-opus-4-8'])(
        'keeps the forced tool choice for %s',
        (model) => {
            const log = logger();
            const { payload } = getClaudePayload(forcedOptions(model), prompt, 'anthropic', 'execute', log);
            expect(payload.tool_choice).toEqual({
                type: 'tool',
                name: 'write_artifact',
                disable_parallel_tool_use: true,
            });
            expect(log.warn).not.toHaveBeenCalledWith(
                expect.objectContaining({ reason: 'claude_forced_tool_choice' }),
                expect.any(String),
            );
        },
    );

    it('falls back from an any tool choice without a named tool', () => {
        const options: ExecutionOptions = {
            ...forcedOptions('claude-opus-5-5'),
            model_options: { _option_id: 'anthropic-claude', tool_choice: 'any' } as never,
        };
        const { payload } = getClaudePayload(options, prompt);
        expect(payload.tool_choice).toEqual({ type: 'auto', disable_parallel_tool_use: false });
    });
});

describe('Claude attachments', () => {
    const textSource = (name: string, mime_type: string, text: string): DataSource => ({
        name,
        mime_type,
        getStream: vi.fn().mockResolvedValue(
            new ReadableStream({
                start(controller) {
                    controller.enqueue(new TextEncoder().encode(text));
                    controller.close();
                },
            }),
        ),
        getURL: vi.fn(),
        getURI: vi.fn(),
    });
    const attach = (file: DataSource): PromptSegment[] => [{ role: PromptRole.user, content: 'Read', files: [file] }];

    it.each([
        'application/json',
        'application/xml',
        'application/x-yaml',
        'application/ld+json',
        'application/json; charset=utf-8',
    ])('sends %s as a plain-text document', async (mimeType) => {
        const prompt = await formatClaudePrompt(attach(textSource('data', mimeType, '{"a":1}')), {
            model: 'claude-sonnet-5-5',
        });
        expect(prompt.messages[0].content).toEqual([
            { type: 'text', text: 'Read' },
            {
                title: 'data',
                type: 'document',
                source: { type: 'text', data: '{"a":1}', media_type: 'text/plain' },
            },
        ]);
    });

    it('sends image/jpg as image/jpeg', async () => {
        const prompt = await formatClaudePrompt(attach(textSource('photo.jpg', 'image/jpg', 'abc')), {
            model: 'claude-sonnet-5-5',
        });
        expect(prompt.messages[0].content).toEqual([
            { type: 'text', text: 'Read' },
            { type: 'image', source: { type: 'base64', data: 'YWJj', media_type: 'image/jpeg' } },
        ]);
    });

    it('skips an unsupported attachment with a warning', async () => {
        const mimeType = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
        const file = textSource('report.docx', mimeType, 'binary');
        const warn = vi.fn();
        const prompt = await formatClaudePrompt(attach(file), { model: 'claude-sonnet-5-5' }, { warn });
        expect(prompt.messages[0].content).toEqual([{ type: 'text', text: 'Read' }]);
        expect(file.getStream).not.toHaveBeenCalled();
        expect(warn).toHaveBeenCalledWith(
            { file_name: 'report.docx', mime_type: mimeType },
            '[Claude] Skipping unsupported attachment',
        );
    });
});

describe('mergeConsecutiveUserMessages', () => {
    it('moves tool results ahead of text within a single user message', () => {
        const messages = [
            { role: 'assistant', content: [{ type: 'tool_use', id: 't1', name: 'lookup', input: {} }] },
            {
                role: 'user',
                content: [
                    { type: 'text', text: 'Continue.' },
                    { type: 'tool_result', tool_use_id: 't1', content: 'ok' },
                ],
            },
        ] as MessageParam[];
        expect(mergeConsecutiveUserMessages(messages)[1].content).toEqual([
            { type: 'tool_result', tool_use_id: 't1', content: 'ok' },
            { type: 'text', text: 'Continue.' },
        ]);
    });
});

describe('isClaudeErrorRetryable', () => {
    it.each(['overloaded_error', 'api_error'])('retries a mid-stream %s without an HTTP status', (type) => {
        // The SDK raises a plain APIError (no status) for an SSE error event.
        const error = new APIError(
            undefined,
            { type: 'error', error: { type, message: 'm' } },
            undefined,
            new Headers(),
        );
        expect(isClaudeErrorRetryable(error, undefined, type)).toBe(true);
        const formatted = formatAnthropicLlumiverseError(error, {
            provider: 'anthropic',
            model: 'claude-sonnet-5-5',
            operation: 'stream',
        });
        expect(formatted.retryable).toBe(true);
    });

    it('does not retry a mid-stream invalid request', () => {
        expect(isClaudeErrorRetryable(new Error('bad'), undefined, 'invalid_request_error')).toBe(false);
    });

    it.each([
        ['rate_limit_error', true],
        ['timeout_error', true],
        ['conflict_error', true],
        ['authentication_error', false],
        ['billing_error', false],
        ['permission_error', false],
        ['not_found_error', false],
        ['memory_precondition_failed_error', undefined],
    ] as const)('classifies a mid-stream %s as retryable: %s', (type, expected) => {
        const error = new APIError(
            undefined,
            { type: 'error', error: { type, message: 'm' } },
            undefined,
            new Headers(),
        );
        expect(isClaudeErrorRetryable(error, undefined, type)).toBe(expected);
    });

    it('leaves an error type the API does not document unclassified', () => {
        expect(isClaudeErrorRetryable(new Error('m'), undefined, 'toString')).toBeUndefined();
    });

    it("honours the SDK's RetryableError, which opts into a retry", () => {
        const formatted = formatAnthropicLlumiverseError(new RetryableError('try again'), {
            provider: 'anthropic',
            model: 'claude-sonnet-5-5',
            operation: 'execute',
        });
        expect(formatted.retryable).toBe(true);
    });
});

describe('streamClaudeCompletion errors', () => {
    it('surfaces an error the SDK iterator dropped, before the stream ends', async () => {
        const failure = new APIError(
            undefined,
            { type: 'error', error: { type: 'overloaded_error' } },
            'mid',
            undefined,
        );
        const stream = () => ({
            async *[Symbol.asyncIterator]() {
                yield { type: 'message_start', message: { id: 'm', usage: { input_tokens: 1, output_tokens: 0 } } };
            },
            abort: () => undefined,
            finalMessage: () => Promise.reject(failure),
        });
        const completion = await streamClaudeCompletion(
            { messages: { stream } } as never,
            { messages: [] },
            {
                model: 'claude-sonnet-4-6',
            },
        );
        const chunks: unknown[] = [];
        await expect(
            (async () => {
                for await (const chunk of completion) chunks.push(chunk);
            })(),
        ).rejects.toBe(failure);
        expect(chunks).toHaveLength(1);
    });

    const failingStream = (eventsBeforeFailure: number, failure: Error) => () => ({
        async *[Symbol.asyncIterator]() {
            for (let i = 0; i < eventsBeforeFailure; i++) {
                yield { type: 'message_start', message: { id: 'm', usage: { input_tokens: 1, output_tokens: 0 } } };
            }
            throw failure;
        },
        abort: () => undefined,
        finalMessage: () => Promise.reject(failure),
    });

    async function streamError(eventsBeforeFailure: number, failure: Error): Promise<unknown> {
        const stream = failingStream(eventsBeforeFailure, failure);
        const completion = await streamClaudeCompletion(
            { messages: { stream } } as never,
            { messages: [] },
            {
                model: 'claude-sonnet-4-6',
            },
        );
        return (async () => {
            for await (const _chunk of completion) {
                // drain
            }
        })().catch((error: unknown) => error);
    }

    const context = { provider: 'anthropic', model: 'claude-sonnet-4-6', operation: 'stream' as const };

    it('retries a client-side failure after the stream started', async () => {
        const error = await streamError(1, new AnthropicError('terminated'));
        expect(error).toBeInstanceOf(ClaudeStreamError);
        const formatted = formatAnthropicLlumiverseError(error, context);
        expect(formatted.retryable).toBe(true);
        expect(formatted.message).toContain('terminated');
    });

    it('keeps a client-side error before the first event a configuration error', async () => {
        const error = await streamError(0, new AnthropicError('Could not resolve authentication method'));
        expect(error).not.toBeInstanceOf(ClaudeStreamError);
        expect(formatAnthropicLlumiverseError(error, context).retryable).toBe(false);
    });

    it('leaves API errors after the stream started to their own classification', async () => {
        const overloaded = new APIError(
            undefined,
            { type: 'error', error: { type: 'overloaded_error' } },
            'o',
            undefined,
        );
        const error = await streamError(1, overloaded);
        expect(error).toBe(overloaded);
    });
});

describe('Claude tool result attachments the model cannot read', () => {
    const fileSource = (name: string, mime_type: string, bytes = [1, 2, 3]): DataSource => ({
        name,
        mime_type,
        getStream: vi.fn().mockResolvedValue(
            new ReadableStream({
                start(controller) {
                    controller.enqueue(new Uint8Array(bytes));
                    controller.close();
                },
            }),
        ),
        getURL: vi.fn(),
        getURI: vi.fn(),
    });

    // The run's stored history: the assistant asked for the recording, and the tool result that answered it is
    // replayed with every later turn.
    const replayedHistory: MessageParam[] = [
        { role: 'user', content: [{ type: 'text', text: 'Fetch the meeting recording' }] },
        {
            role: 'assistant',
            content: [{ type: 'tool_use', id: 'toolu_fetch', name: 'fetch_recording', input: {} }],
        },
    ];

    it('replaces audio and bmp with a note, keeps the png, and never throws on a replayed result', async () => {
        const audio = fileSource('report.wav', 'audio/wav');
        const bitmap = fileSource('scan.bmp', 'IMAGE/BMP ');
        const png = fileSource('chart.png', 'image/png');
        const warn = vi.fn();
        const options = {
            model: 'claude-sonnet-5-5',
            conversation: { messages: replayedHistory },
            tools: [{ name: 'fetch_recording', description: 'Fetch', input_schema: { type: 'object' } }],
        } as unknown as ExecutionOptions;

        const prompt = await formatClaudePrompt(
            [
                {
                    role: PromptRole.tool,
                    tool_use_id: 'toolu_fetch',
                    content: 'Recording fetched',
                    files: [audio, bitmap, png],
                },
            ],
            options,
            { warn },
        );
        const { payload } = getClaudePayload(options, updateClaudeConversation({ messages: replayedHistory }, prompt));

        expect(payload.messages.slice(0, 2)).toEqual(replayedHistory);
        expect(payload.messages[2]).toMatchObject({
            role: 'user',
            content: [
                {
                    type: 'tool_result',
                    tool_use_id: 'toolu_fetch',
                    content: [
                        {
                            type: 'text',
                            text:
                                'Recording fetched\n' +
                                '[attachment omitted: report.wav (audio/wav) — claude-sonnet-5-5 cannot read this type ' +
                                'in a tool result]\n' +
                                '[attachment omitted: scan.bmp (image/bmp) — claude-sonnet-5-5 cannot read this type ' +
                                'in a tool result]',
                        },
                        { type: 'image', source: { type: 'base64', data: 'AQID', media_type: 'image/png' } },
                    ],
                },
            ],
        });
        expect(audio.getStream).not.toHaveBeenCalled();
        expect(bitmap.getStream).not.toHaveBeenCalled();
        expect(warn).toHaveBeenCalledWith(
            {
                model: 'claude-sonnet-5-5',
                api: 'claude',
                omitted_attachments: [
                    { file_name: 'report.wav', mime_type: 'audio/wav' },
                    { file_name: 'scan.bmp', mime_type: 'image/bmp' },
                ],
            },
            '[llumiverse] Tool result attachments the model cannot read were replaced with a note',
        );
    });

    it('turns a tool result holding only an unreadable attachment into its note', async () => {
        const prompt = await formatClaudePrompt(
            [
                {
                    role: PromptRole.tool,
                    tool_use_id: 'toolu_fetch',
                    content: '',
                    files: [fileSource('clip.mp4', 'video/mp4')],
                },
            ],
            { model: 'claude-sonnet-5-5' },
        );
        expect(prompt.messages[0].content).toEqual([
            {
                type: 'tool_result',
                tool_use_id: 'toolu_fetch',
                content: [
                    {
                        type: 'text',
                        text: '[attachment omitted: clip.mp4 (video/mp4) — claude-sonnet-5-5 cannot read this type in a tool result]',
                    },
                ],
            },
        ]);
    });

    it('keeps PDF and text attachments of a tool result', async () => {
        const prompt = await formatClaudePrompt(
            [
                {
                    role: PromptRole.tool,
                    tool_use_id: 'toolu_fetch',
                    content: 'ok',
                    files: [fileSource('a.pdf', 'application/pdf'), fileSource('a.csv', 'text/csv', [104, 105])],
                },
            ],
            { model: 'claude-sonnet-5-5' },
        );
        expect(prompt.messages[0].content).toEqual([
            {
                type: 'tool_result',
                tool_use_id: 'toolu_fetch',
                content: [
                    { type: 'text', text: 'ok' },
                    {
                        title: 'a.pdf',
                        type: 'document',
                        source: { type: 'base64', data: 'AQID', media_type: 'application/pdf' },
                    },
                    {
                        title: 'a.csv',
                        type: 'document',
                        source: { type: 'text', data: 'hi', media_type: 'text/plain' },
                    },
                ],
            },
        ]);
    });

    it.each([
        [
            'an unsupported image type',
            [{ role: PromptRole.user, content: 'Look', files: [fileSource('a.bmp', 'image/bmp')] }],
        ],
        ['a tool result without a tool use ID', [{ role: PromptRole.tool, content: 'result' }]],
    ] as [string, PromptSegment[]][])('refuses %s as an invalid request', async (_name, segments) => {
        await expect(formatClaudePrompt(segments, { model: 'claude-sonnet-5-5' })).rejects.toBeInstanceOf(
            ClaudeInvalidRequestError,
        );
    });

    it('refuses a tool whose input schema is not an object as an invalid request', () => {
        const options = {
            model: 'claude-sonnet-5-5',
            tools: [{ name: 'lookup', description: 'Look up', input_schema: { type: 'string' } }],
        } as unknown as ExecutionOptions;
        expect(() => getClaudePayload(options, { messages: [] })).toThrow(ClaudeInvalidRequestError);
    });

    it('still refuses audio uploaded by the user, who can act on the error', async () => {
        const error = await formatClaudePrompt(
            [{ role: PromptRole.user, content: 'Listen', files: [fileSource('memo.wav', 'audio/wav')] }],
            { model: 'claude-sonnet-5-5' },
        ).catch((err: unknown) => err);
        expect(error).toBeInstanceOf(ClaudeInvalidRequestError);
        expect((error as Error).message).toContain('Claude does not support audio input');

        // Classified as the API's own 400 invalid_request_error: retrying the same input can never succeed.
        const formatted = formatAnthropicLlumiverseError(error, {
            provider: 'vertexai',
            model: 'claude-sonnet-5-5',
            operation: 'execute',
        });
        expect(formatted.retryable).toBe(false);
        expect(formatted.code).toBe(400);
        expect(formatted.message).toBe(
            '[vertexai] invalid_request_error: [400] Claude does not support audio input; supply a transcript instead',
        );
    });
});
