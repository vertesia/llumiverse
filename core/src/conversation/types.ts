/**
 * Native-JSON conversation inspection, editing, and validation types.
 *
 * Operates directly on the provider-native conversation objects stored by
 * `@llumiverse/drivers` without requiring a canonical storage format rewrite.
 */

export type ConversationFormat = 'anthropic' | 'openai-chat' | 'openai-responses' | 'gemini' | 'bedrock-converse';

/**
 * Optional caller hint used to disambiguate structurally ambiguous conversations
 * (for example, plain text-only `{ messages: [{ role: 'user', content: '...' }] }`
 * which is valid in both `anthropic` and `openai-chat`).
 */
export interface ConversationFormatHint {
    /** Explicit format override when the caller already knows it. */
    format?: ConversationFormat;
    /** Provider or driver identifier (e.g. `'anthropic'`, `'openai'`, `'vertexai'`, `'bedrock'`, `'mistral'`). */
    provider?: string;
    /** Model identifier (e.g. `'claude-sonnet-4-5'`, `'gpt-5'`, `'gemini-2.5-pro'`). */
    model?: string;
    /** Driver option ID (e.g. `'anthropic-claude'`, `'openai-responses'`, `'bedrock-claude'`). */
    option_id?: string;
}

export interface FormatDetectionResult {
    format: ConversationFormat | 'unknown';
    confidence: 'exact' | 'inferred' | 'ambiguous';
    candidates?: ConversationFormat[];
}

export interface IndexedToolCall {
    id: string;
    name: string;
    approx_tokens: number;
}

export interface IndexedToolResult {
    call_id: string;
    name?: string;
    approx_tokens: number;
    chars: number;
    is_error?: boolean;
    preview: string;
}

export interface IndexedTurn {
    /** 0-based logical turn index. */
    index: number;
    role: 'system' | 'user' | 'assistant' | 'tool';
    approx_tokens: number;
    chars: number;
    preview: string;
    tool_calls?: IndexedToolCall[];
    tool_results?: IndexedToolResult[];
    media_count: number;
    has_thinking: boolean;
    /** Inclusive [start, end] raw item indices in the native container backing this logical turn. */
    raw_indices: [number, number];
}

export interface HeavyItemSummary {
    turn_index: number;
    kind: 'tool_result' | 'tool_call' | 'turn' | 'media';
    call_id?: string;
    tool_name?: string;
    role: IndexedTurn['role'];
    approx_tokens: number;
    chars: number;
    preview: string;
}

export interface ConversationIndex {
    format: ConversationFormat;
    turn_count: number;
    approx_total_tokens: number;
    tool_call_count: number;
    tool_result_count: number;
    media_block_count: number;
    thinking_block_count: number;
    turns: IndexedTurn[];
    heaviest_items: HeavyItemSummary[];
}

export interface InspectConversationOptions {
    format?: ConversationFormat;
    hint?: ConversationFormatHint;
    /** Inclusive start turn index for the returned `turns` slice. */
    from?: number;
    /** Inclusive end turn index for the returned `turns` slice. */
    to?: number;
    /** Filter returned `turns` to those with at least this many approximate tokens. */
    min_tokens?: number;
    /** Maximum characters for each text/tool-result preview (default: 160). */
    preview_chars?: number;
    /** Number of heaviest items to report in `heaviest_items` (default: 5). */
    top_k_heaviest?: number;
}

export type SplitToolPairPolicy = 'expand' | 'reject';

export type ConversationEditOp =
    | {
          op: 'replace_tool_result';
          call_id: string;
          replacement: string;
      }
    | {
          op: 'replace_tool_input';
          call_id: string;
          replacement: string;
      }
    | {
          op: 'drop_turns';
          from: number;
          to: number;
          on_split_tool_pair?: SplitToolPairPolicy;
      }
    | {
          op: 'summarize_range';
          from: number;
          to: number;
          summary: string;
          on_split_tool_pair?: SplitToolPairPolicy;
      }
    | {
          op: 'strip_media';
          from?: number;
          to?: number;
      }
    | {
          op: 'strip_thinking';
          from?: number;
          to?: number;
      };

export interface EditConversationOptions {
    format?: ConversationFormat;
    hint?: ConversationFormatHint;
    /**
     * Protect turns at index >= `protected_from_turn` from any edit
     * (e.g. an in-flight assistant turn whose tool calls are still running).
     */
    protected_from_turn?: number;
    /** Protect the first non-system user turn (the original request). Defaults to `true`. */
    protect_initial_request?: boolean;
    /** Allow pending (unanswered) tool calls at the tail when validating the edited result. Defaults to `true`. */
    allow_pending_tail_tool_calls?: boolean;
}

export interface AppliedEditSummary {
    op: ConversationEditOp['op'];
    description: string;
    affected_turns: number[];
    approx_tokens_delta: number;
}

export interface EditConversationResult {
    conversation: unknown;
    format: ConversationFormat;
    turns_before: number;
    turns_after: number;
    tokens_before: number;
    tokens_after: number;
    approx_tokens_saved: number;
    applied: AppliedEditSummary[];
    warnings: string[];
}

export type ValidationIssueCode =
    | 'UNKNOWN_FORMAT'
    | 'ORPHANED_TOOL_RESULT'
    | 'UNANSWERED_TOOL_CALL'
    | 'EMPTY_CONTENT'
    | 'INVALID_ROLE_ALTERNATION'
    | 'CORRUPTED_THINKING_BLOCK'
    | 'INVALID_STRUCTURE';

export interface ValidationIssue {
    code: ValidationIssueCode;
    message: string;
    turn_index?: number;
    call_id?: string;
}

export interface ValidateConversationOptions {
    format?: ConversationFormat;
    hint?: ConversationFormatHint;
    /** Allow unanswered tool calls in the trailing assistant turn (normal during an active tool turn). Defaults to `true`. */
    allow_pending_tail_tool_calls?: boolean;
}

export interface ValidationResult {
    valid: boolean;
    format: ConversationFormat | 'unknown';
    issues: ValidationIssue[];
}

export type ConversationEditErrorCode =
    | 'UNKNOWN_FORMAT'
    | 'INVALID_RANGE'
    | 'PROTECTED_TURN'
    | 'TOOL_CALL_NOT_FOUND'
    | 'SPLIT_TOOL_PAIR'
    | 'OVERLAPPING_EDITS'
    | 'EMPTY_OPS'
    | 'VALIDATION_FAILED';

export class ConversationEditError extends Error {
    constructor(
        public readonly code: ConversationEditErrorCode,
        message: string,
        public readonly details?: Record<string, unknown>,
        cause?: Error,
    ) {
        super(message, cause ? { cause } : undefined);
        this.name = 'ConversationEditError';
    }
}
