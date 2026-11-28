/**
 * A tool call whose arguments are not valid JSON is returned with `tool_input: null`, the raw argument text and the
 * parser's error, instead of being read as an empty object or a string, so the caller can tell the model what was
 * wrong. Valid calls are unchanged.
 */

import type { Logger } from '@llumiverse/core';
import type OpenAI from 'openai';
import { describe, expect, it, vi } from 'vitest';
import { collectTools } from './index.js';
import { parseOpenAIChatCompletionsToolCalls } from './openai_chat_completions.js';

function testLogger() {
    return { debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn() } satisfies Logger;
}

function chatCall(id: string, args: string): OpenAI.Chat.ChatCompletionMessageFunctionToolCall {
    return { id, type: 'function', function: { name: 'search', arguments: args } };
}

function responsesCall(id: string, args: string): OpenAI.Responses.ResponseOutputItem {
    return { type: 'function_call', id: `fc_${id}`, call_id: id, name: 'search', arguments: args };
}

describe('OpenAI chat completions tool calls with malformed arguments', () => {
    it('keeps the call with its raw arguments and the parse error, and warns without the arguments', () => {
        const logger = testLogger();
        const tools = parseOpenAIChatCompletionsToolCalls(
            [chatCall('call_1', '{"query":"private words"'), chatCall('call_2', '{"query":"ok"}')],
            { logger, provider: 'openai', model: 'test-model' },
        );

        expect(tools).toEqual([
            {
                id: 'call_1',
                tool_name: 'search',
                tool_input: null,
                tool_input_raw: '{"query":"private words"',
                tool_input_error: expect.stringMatching(/JSON/),
            },
            { id: 'call_2', tool_name: 'search', tool_input: { query: 'ok' } },
        ]);
        expect(logger.warn).toHaveBeenCalledTimes(1);
        expect(JSON.stringify(logger.warn.mock.calls)).not.toContain('private words');
    });

    it('reads empty arguments as a call without arguments', () => {
        expect(parseOpenAIChatCompletionsToolCalls([chatCall('call_1', '')])).toEqual([
            { id: 'call_1', tool_name: 'search', tool_input: {} },
        ]);
    });
});

describe('OpenAI Responses tool calls with malformed arguments', () => {
    it('keeps the call with its raw arguments and the parse error', () => {
        const logger = testLogger();
        const tools = collectTools(
            [responsesCall('call_1', '{"query":"a" "limit":5}'), responsesCall('call_2', '{"query":"ok"}')],
            { logger, provider: 'openai', model: 'test-model' },
        );

        expect(tools).toEqual([
            {
                id: 'call_1',
                tool_name: 'search',
                tool_input: null,
                tool_input_raw: '{"query":"a" "limit":5}',
                tool_input_error: expect.stringContaining("Expected ',' or '}' after property value"),
            },
            { id: 'call_2', tool_name: 'search', tool_input: { query: 'ok' } },
        ]);
        expect(logger.warn).toHaveBeenCalledTimes(1);
    });
});
