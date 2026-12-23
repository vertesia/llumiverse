/**
 * Provider finish reasons that can end a response in the middle of a tool call: a token limit, a refusal
 * (Claude `refusal`), or a content filter (OpenAI `content_filter`, Bedrock `content_filtered` and
 * `guardrail_intervened`). Drivers pass these through unnormalized apart from `length`.
 */
const CUT_OFF_FINISH_REASONS = new Set([
    'length',
    'refusal',
    'content_filter',
    'content_filtered',
    'guardrail_intervened',
]);

/**
 * Provider finish reasons after which none of the response's tool calls may run. Claude returns
 * `schema_enforcement_failed` when output under structured outputs or strict tool use did not match its schema; the
 * content can be empty or cut short, and the response must be discarded without running its tool calls. The docs also
 * say earlier strict calls can stay, but their first recovery step discards the whole response, so every call goes.
 * https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
 */
const DISCARD_TOOL_CALLS_FINISH_REASONS = new Set(['schema_enforcement_failed']);

/** Whether a finish reason means the response may have stopped in the middle of its last tool call. */
export function isCutOffFinishReason(finishReason: string | null | undefined): boolean {
    return !!finishReason && CUT_OFF_FINISH_REASONS.has(finishReason);
}

/** Whether a finish reason means none of the response's tool calls may run. */
export function discardsToolCalls(finishReason: string | null | undefined): boolean {
    return !!finishReason && DISCARD_TOOL_CALLS_FINISH_REASONS.has(finishReason);
}
