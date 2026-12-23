/**
 * Version parsing utilities for Claude, OpenAI, and Gemini models.
 *
 * Provides version detection helpers that are forward-compatible with future
 * model releases (e.g., Fable 5, Mythos 5, GPT-5.6, and Gemini 3.5).
 *
 * These helpers are used to:
 * - Control option visibility in the UI
 * - Construct appropriate API payloads for each model version
 *
 * Note: llumiverse does NOT validate options here. Errors from invalid
 * parameters propagate to the provider side.
 */

// ============================================================================
// Generic Model-Family Version Parsing
// ============================================================================

/**
 * Check a numeric model-family suffix using major/minor ordering.
 *
 * The family includes the stable part immediately before the version, for
 * example `openai.gpt-`, `xai.grok-`, or `deepseek.v`. This deliberately
 * accepts later versions so new models inherit the newest known behavior.
 */
export function isModelFamilyVersionGTE(
    modelString: string,
    family: string,
    targetMajor: number,
    targetMinor: number,
): boolean {
    const normalized = modelString.toLowerCase();
    const familyIndex = normalized.indexOf(family.toLowerCase());
    if (familyIndex === -1) return false;

    const version = normalized.slice(familyIndex + family.length).match(/^(\d+)(?:[.-](\d+))?/);
    if (!version) return false;

    const major = Number(version[1]);
    const minor = Number(version[2] ?? 0);
    return major > targetMajor || (major === targetMajor && minor >= targetMinor);
}

/** Nano Banana image models (`gemini-nano-banana-2.1`, `gemini-nano-banana-3`). */
export function isNanoBananaVersionGte(model: string, targetMajor: number, targetMinor: number): boolean {
    return isModelFamilyVersionGTE(model, 'gemini-nano-banana-', targetMajor, targetMinor);
}

/** Qwen writes minor versions after a dot (`qwen3.5`); a dash starts the size (`qwen3-235b`), not a minor version. */
export function isQwenVersionGte(model: string, targetMajor: number, targetMinor: number): boolean {
    const match = model.toLowerCase().match(/qwen(\d+)(?:\.(\d+))?/);
    if (!match) return false;
    const major = Number(match[1]);
    const minor = Number(match[2] ?? 0);
    return major > targetMajor || (major === targetMajor && minor >= targetMinor);
}

/** Grok 4.20 is a separate line; do not order it after single-digit releases such as 4.7. */
export function isSingleDigitGrokVersionGte(model: string, targetMajor: number, targetMinor: number): boolean {
    const match = model.match(/grok-(\d+)(?:\.(\d))?(?:[-_.]|$)/);
    if (!match) return false;
    const major = Number(match[1]);
    const minor = Number(match[2] ?? 0);
    return major > targetMajor || (major === targetMajor && minor >= targetMinor);
}

/** TwelveLabs Pegasus 1.5 changed its limits, response fields and structured-output request shape. */
export function isPegasus15OrLater(model: string): boolean {
    return isModelFamilyVersionGTE(model, 'pegasus-', 1, 5);
}

/** DeepSeek versions appear as `deepseek.v3.2` (Bedrock) and `deepseek-v3.2` elsewhere. */
export function isDeepSeekVersionGte(model: string, targetMajor: number, targetMinor: number): boolean {
    return (
        isModelFamilyVersionGTE(model, 'deepseek.v', targetMajor, targetMinor) ||
        isModelFamilyVersionGTE(model, 'deepseek-v', targetMajor, targetMinor)
    );
}

/** Meta Muse models (`muse-spark-1.3`, `muse-wonder`, `muse-glimmer-30b`). */
export function isMetaMuseModel(model: string): boolean {
    return /(?:^|[-_.])muse-/.test(model);
}

/**
 * Muse Glimmer 1.5 and later (`muse-glimmer-1.5`, `Muse-Glimmer-1.5-30B`). The first release carries only its size
 * (`muse-glimmer-30b`), which is not a version.
 */
export function isMuseGlimmer15OrLater(model: string): boolean {
    const match = /muse-glimmer-(\d+)(?:\.(\d+))?(?![\d.]*b)/i.exec(model);
    if (!match) return false;
    const major = Number(match[1]);
    return major > 1 || (major === 1 && Number(match[2] ?? 0) >= 5);
}

/** Thinking Machines Inkling, under any publisher prefix or local quantization suffix (`Inkling-2-Mini-GGUF`). */
export function isInklingModel(model: string): boolean {
    return /(?:^|[-_./])inkling(?:[-_.:]|$)/i.test(model);
}

/** Amazon Ergo models (`amazon.ergo-1.0`, `global.amazon.ergo-1.0`, `amazon/ergo-1.0`, Bedrock inference-profile ARNs). */
export function isAmazonErgoModel(model: string): boolean {
    const normalized = model.toLowerCase();
    return (
        /(?:^|[/.])amazon[/.]ergo-/.test(normalized) || /(?:^|[/.:])ergo-\d+(?:[.-]\d+)?(?:[-_.:]|$)/.test(normalized)
    );
}

/** Kimi versions use a dotted minor (`kimi-k2.5`); a dash introduces a date snapshot (`kimi-k2-0905`). */
export function isKimiVersionGte(model: string, targetMajor: number, targetMinor: number): boolean {
    const match = model.match(/kimi-k(\d+)(?:\.(\d+))?/);
    if (!match) return false;
    const major = Number(match[1]);
    const minor = Number(match[2] ?? 0);
    return major > targetMajor || (major === targetMajor && minor >= targetMinor);
}

/** Grok reasoning-effort values by generation; the Grok 4.20 multi-agent line is a separate exception. */
export function getGrokReasoningEffortLevels(model: string): readonly string[] | undefined {
    const grok420Index = model.indexOf('grok-4.20');
    if (grok420Index !== -1 && model.indexOf('multi-agent', grok420Index + 'grok-4.20'.length) !== -1) {
        return ['low', 'medium', 'high', 'xhigh'];
    }
    if (isSingleDigitGrokVersionGte(model, 4, 6)) return ['low', 'medium', 'high', 'xhigh'];
    if (isSingleDigitGrokVersionGte(model, 4, 5)) return ['low', 'medium', 'high'];
    if (isSingleDigitGrokVersionGte(model, 4, 3)) return ['none', 'low', 'medium', 'high'];
    return undefined;
}

/**
 * Gemini Flash 3.7+ and every Gemini 4+ chat tier (including named tiers such as Argon) reject candidate count and
 * penalties and no longer use sampling controls.
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-argon
 */
export function hasGeminiSamplingRestriction(model: string): boolean {
    if (/(?:image|tts|transcribe|live)/.test(model)) return false;
    return isGeminiModelVersionGte(model, '4.0') || (model.includes('flash') && isGeminiModelVersionGte(model, '3.7'));
}

/**
 * Gemini Omni video models run only on the Vertex Interactions API. `gemini-omni-flash-preview` is version 1.0; later
 * releases carry a version before the tier (`gemini-omni-1.1-flash-preview`, `gemini-omni-1.2-flash`).
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/omni-1-2-flash
 */
export function getGeminiOmniVersion(model: string): { major: number; minor: number } | undefined {
    const name = model.toLowerCase().split('/').pop() ?? '';
    const match = /^gemini-omni(?:-(\d+)(?:\.(\d+))?)?-[a-z][a-z0-9]*(?:-.+)?$/.exec(name);
    if (!match) return undefined;
    return { major: Number(match[1] ?? 1), minor: Number(match[2] ?? 0) };
}

export function isGeminiOmniVideoModel(model: string): boolean {
    return getGeminiOmniVersion(model) !== undefined;
}

export function isGeminiOmniVersionGte(model: string, major: number, minor: number): boolean {
    const version = getGeminiOmniVersion(model);
    if (!version) return false;
    return version.major > major || (version.major === major && version.minor >= minor);
}

/**
 * Model-specific exception: Gemini Hydrogen, Neon and Helium add the XHIGH thinking level, which Gemini 4 Argon and
 * Carbon do not offer, so it follows those tiers rather than a version. The tiers are matched on any generation, with
 * or without a version, and any suffix (`gemini-4-hydrogen`, `gemini-helium`, `google/gemini-4-neon:batch`) so later
 * releases keep it.
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-hydrogen
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-neon
 * https://docs.cloud.google.com/gemini/platform/models/gemini/helium
 */
export function supportsGeminiXHighThinking(model: string): boolean {
    return /(?:^|[/.])gemini-(?:\d+(?:\.\d+)?-)?(?:hydrogen|neon|helium)(?:$|[^a-z0-9])/.test(model.toLowerCase());
}

/**
 * Model-specific exception: Gemini Helium accepts the MINIMAL thinking level, which the Gemini 4 tiers reject.
 * https://docs.cloud.google.com/gemini/platform/models/gemini/helium
 */
export function isGeminiHeliumModel(model: string): boolean {
    return /(?:^|[/.])gemini-(?:\d+(?:\.\d+)?-)?helium(?:$|[^a-z0-9])/.test(model.toLowerCase());
}

/**
 * Gemini 4+ chat models support long decodes on Vertex generateContent: output continues across requests up to the
 * unified 1,048,576-token input-plus-output limit. Specialised image, speech, live, audio and robotics variants do not.
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-4-argon
 */
export function isGeminiLongDecodeModel(model: string): boolean {
    if (/(?:image|tts|transcribe|live|native-audio|robotics|embedding|omni|nano-banana)/.test(model)) return false;
    return isGeminiModelVersionGte(model, '4.0');
}

/** Nova Lite reasoning starts with 1.5; numbered Nova 2+ Lite models inherit it. */
export function supportsNovaReasoning(model: string): boolean {
    return (
        isModelFamilyVersionGTE(model, 'amazon.nova-lite-', 1, 5) ||
        (isModelFamilyVersionGTE(model, 'amazon.nova-', 2, 0) && /-lite(?:[-.:]|$)/.test(model))
    );
}

// ============================================================================
// Claude Version Parsing
// ============================================================================

/**
 * Parsed Claude model version information.
 */
export interface ClaudeVersion {
    /** Major version number (e.g., 3, 4, 5) */
    major: number;
    /** Minor version number (e.g., 5, 6, 7) */
    minor: number;
    /** Model family: opus, sonnet, haiku, fable, or mythos. */
    variant: 'opus' | 'sonnet' | 'haiku' | 'fable' | 'mythos';
}

function isClaudeVariant(value: string): value is ClaudeVersion['variant'] {
    return value === 'opus' || value === 'sonnet' || value === 'haiku' || value === 'fable' || value === 'mythos';
}

/**
 * Parse Claude model version from a model string.
 *
 * Examples:
 * - "claude-opus-4-7" -> { major: 4, minor: 7, variant: 'opus' }
 * - "claude-sonnet-4-6" -> { major: 4, minor: 6, variant: 'sonnet' }
 * - "claude-3-7-sonnet-20250219" -> { major: 3, minor: 7, variant: 'sonnet' }
 * - "claude-opus-4-6" -> { major: 4, minor: 6, variant: 'opus' }
 *
 * @param modelString - The model identifier string
 * @returns Parsed version info, or null if not parseable
 */
export function parseClaudeVersion(modelString: string): ClaudeVersion | null {
    if (/claude-mythos-preview(?:-|\b)/i.test(modelString)) {
        return { major: 5, minor: 0, variant: 'mythos' };
    }

    // Match pattern: claude-[variant-]-{major}-[optional minor]; aggregators such as OpenRouter write the minor
    // version after a dot (`claude-opus-4.6`). The minor version is limited to 1-2 digits to avoid matching dates.
    const match = modelString.match(/claude-(opus|sonnet|haiku|fable|mythos)-?(\d+)(?:[-.](\d{1,2}))?(?:-|\b)/i);
    if (match) {
        const variant = match[1].toLowerCase();
        if (!isClaudeVariant(variant)) return null;
        const major = parseInt(match[2], 10);
        const minor = match[3] ? parseInt(match[3], 10) : 0;
        return { major, minor, variant };
    }

    // Fallback for older format: claude-3-7-sonnet-20250219
    const fallbackMatch = modelString.match(/claude-(\d+)[-.](\d+)-(opus|sonnet|haiku|fable|mythos)(?:-|\b)/i);
    if (fallbackMatch) {
        const major = parseInt(fallbackMatch[1], 10);
        const minor = parseInt(fallbackMatch[2], 10);
        const variant = fallbackMatch[3].toLowerCase();
        if (!isClaudeVariant(variant)) return null;
        return { major, minor, variant };
    }

    return null;
}

/**
 * Check if a Claude model version is greater than or equal to a target version.
 *
 * @param modelString - The model identifier string
 * @param targetMajor - Target major version
 * @param targetMinor - Target minor version
 * @returns true if the model version is >= target version, false otherwise
 */
export function isClaudeVersionGTE(modelString: string, targetMajor: number, targetMinor: number): boolean {
    const version = parseClaudeVersion(modelString);
    if (!version) {
        return false;
    }
    if (version.major > targetMajor) {
        return true;
    }
    if (version.major === targetMajor && version.minor >= targetMinor) {
        return true;
    }
    return false;
}

/**
 * Check if a Claude variant model version is greater than or equal to a target version.
 *
 * @param modelString - The model identifier string
 * @param variant - Model family: "opus" or "sonnet"
 * @param targetMajor - Target major version
 * @param targetMinor - Target minor version
 * @returns true if the model matches the variant and version >= target
 */
function isClaudeVariantVersionGTE(
    modelString: string,
    variant: 'opus' | 'sonnet',
    targetMajor: number,
    targetMinor: number,
): boolean {
    const version = parseClaudeVersion(modelString);
    if (!version) return false;
    if (version.variant.toLowerCase() !== variant) return false;
    return version.major > targetMajor || (version.major === targetMajor && version.minor >= targetMinor);
}

/**
 * Whether a Claude model keeps earlier turns' thinking blocks in context when a plain (non-tool-result) user turn
 * follows: Opus 4.5 and later, and every 4.6+ model, including Haiku 5.5, Fable and Mythos. Earlier models strip
 * those blocks on that request, so the prompt cache breaks at the first one.
 */
export function keepsClaudePriorTurnThinking(modelString: string): boolean {
    return isClaudeVersionGTE(modelString, 4, 6) || isClaudeVariantVersionGTE(modelString, 'opus', 4, 5);
}

/**
 * Check if a model requires sampling parameter removal (behavior: sampling params removed on Opus 4.7+).
 *
 * This includes:
 * - claude-opus-4-7
 * - Future Opus 4.x with minor >= 7
 * - Future Opus 5.x+
 *
 * @param modelString - The model identifier string
 * @returns true if Opus 4.7+ or equivalent future model
 */
export function hasSamplingParameterRemoval(modelString: string): boolean {
    return isClaudeVariantVersionGTE(modelString, 'opus', 4, 7);
}

/**
 * Check if a model requires adaptive thinking (behavior: adaptive thinking required on Opus 4.6+).
 *
 * This includes:
 * - claude-opus-4-6
 * - claude-opus-4-7
 * - Future Opus 4.x with minor >= 6
 * - Future Opus 5.x+
 *
 * @param modelString - The model identifier string
 * @returns true if Opus 4.6+ or equivalent future model
 */
export function requiresAdaptiveThinking(modelString: string): boolean {
    return isClaudeVariantVersionGTE(modelString, 'opus', 4, 6);
}

/**
 * Check if a model supports adaptive thinking.
 *
 * Adaptive thinking was introduced in:
 * - Claude Opus 4.6
 * - Claude Sonnet 4.6
 *
 * @param modelString - The model identifier string
 * @returns true if the model supports adaptive thinking
 */
export function supportsAdaptiveThinking(modelString: string): boolean {
    return (
        isClaudeVersionGTE(modelString, 5, 0) ||
        requiresAdaptiveThinking(modelString) ||
        isClaudeVariantVersionGTE(modelString, 'sonnet', 4, 6)
    );
}

/**
 * Check if extended thinking is deprecated for this model.
 *
 * Extended thinking (thinking.type: "enabled" with budget_tokens) is deprecated
 * but still functional on:
 * - Claude Opus 4.6+
 * - Claude Sonnet 4.6+
 *
 * @param modelString - The model identifier string
 * @returns true if extended thinking is deprecated (adaptive thinking recommended)
 */
export function isExtendedThinkingDeprecated(modelString: string): boolean {
    return supportsAdaptiveThinking(modelString);
}

/**
 * Check if a model requires adaptive thinking ONLY (extended thinking removed).
 *
 * On Opus 4.7+, extended thinking returns a 400 error. Only adaptive thinking is supported.
 * Future models (Sonnet 4.7+, Haiku 4.7+, any 5.0+) follow the same pattern.
 *
 * @param modelString - The model identifier string
 * @returns true if extended thinking is removed (returns 400 error)
 */
export function requiresAdaptiveThinkingOnly(modelString: string): boolean {
    return hasSamplingParameterRestriction(modelString);
}

/**
 * Check if a model has sampling parameter restrictions.
 *
 * On Opus 4.7+, setting temperature, top_p, or top_k to any non-default value
 * returns a 400 error. Future models following the same pattern will also match:
 * - Opus 4.7+ (current restriction)
 * - Sonnet 4.7+, Haiku 4.7+ (future minor versions >= 7)
 * - Sonnet 5.0+, Haiku 5.0+, Opus 5.0+ (future major versions)
 *
 * @param modelString - The model identifier string
 * @returns true if sampling parameters are restricted
 */
export function hasSamplingParameterRestriction(modelString: string): boolean {
    const version = parseClaudeVersion(modelString);
    if (!version) {
        return false;
    }

    // Future major versions (5.0+) follow the same pattern as 4.7
    if (version.major > 4) {
        return true;
    }

    // Version 4.7+ (Opus 4.7, Sonnet 4.7, Haiku 4.7, etc.)
    if (version.major === 4 && version.minor >= 7) {
        return true;
    }

    return false;
}

// ============================================================================
// Claude Effort Parameter Support
// ============================================================================

/** Available effort levels for Claude models. */
export type ClaudeEffortLevel = 'low' | 'medium' | 'high' | 'xhigh' | 'max';

/**
 * Check if a model accepts mid-conversation tool changes: `tool_addition` / `tool_removal` blocks in a
 * `role: "system"` message (beta `mid-conversation-tool-changes-2026-07-01`).
 *
 * Supported on Claude Opus 4.8+, Fable 5+, Mythos 5+, and Sonnet and Haiku 5.5+. Not on Claude Sonnet 5,
 * Mythos Preview or older models. Later generations of each family are included.
 *
 * @param modelString - The model identifier string
 * @returns true if the model accepts mid-conversation tool changes
 */
export function supportsMidConversationToolChanges(modelString: string): boolean {
    if (/claude-mythos-preview\b/i.test(modelString)) return false;
    switch (parseClaudeVersion(modelString)?.variant) {
        case 'opus':
            return isClaudeVersionGTE(modelString, 4, 8);
        case 'fable':
        case 'mythos':
            return isClaudeVersionGTE(modelString, 5, 0);
        case undefined:
            return false;
        default:
            return isClaudeVersionGTE(modelString, 5, 5);
    }
}

/**
 * Check if a model accepts a forced `tool_choice` (`any` or a named tool).
 *
 * Claude Opus and Sonnet 5.5+ and Fable 5.1+ reject it ("tool_choice: type "tool" and "any" are not supported for
 * this model"). Mythos 5.1+ is treated like Fable 5.1, since automatic tool choice is always accepted. Haiku 5.5,
 * Claude 5 (including Fable 5) and older models accept it.
 *
 * @param modelString - The model identifier string
 * @returns false if the model rejects a forced tool choice
 */
export function supportsClaudeForcedToolChoice(modelString: string): boolean {
    switch (parseClaudeVersion(modelString)?.variant) {
        case 'opus':
        case 'sonnet':
            return !isClaudeVersionGTE(modelString, 5, 5);
        case 'fable':
        case 'mythos':
            return !isClaudeVersionGTE(modelString, 5, 1);
        default:
            return true;
    }
}

/**
 * Check if a model supports the effort parameter.
 *
 * Effort is supported on:
 * - Claude Opus 4.5+
 * - Claude Opus 4.6+
 * - Claude Sonnet 4.6+
 * - All variants at 4.7+ (Opus, Sonnet, Haiku)
 * - All variants at 5.0+
 *
 * @param modelString - The model identifier string
 * @returns true if the model supports the effort parameter
 */
export function supportsEffort(modelString: string): boolean {
    // All 4.7+ variants support effort (covers future Sonnet 4.7, Haiku 4.7, etc.)
    if (hasSamplingParameterRestriction(modelString)) {
        return true;
    }
    // Opus 4.5+ supports effort
    if (isClaudeVariantVersionGTE(modelString, 'opus', 4, 5)) {
        return true;
    }
    // Sonnet 4.6+ supports effort
    if (isClaudeVariantVersionGTE(modelString, 'sonnet', 4, 6)) {
        return true;
    }
    return false;
}

/** Where a model's fast mode stands on the Claude API. */
export type ClaudeFastModeStatus = 'research_preview' | 'available';

/**
 * Classify a model's fast mode on the Claude API: generally available on Opus 5.5 and later and on Fable and
 * Mythos 5.2 and later, a research preview on Opus 5, and otherwise absent. Opus 4.8 is left out: its fast mode
 * is deprecated and removed on 2026-11-30, after which `speed: "fast"` returns an error. Opus 4.7 rejects
 * `speed: "fast"` and Opus 4.6 ignores it.
 * https://platform.claude.com/docs/en/build-with-claude/fast-mode#feature-availability
 *
 * Other platforms differ. Vertex AI takes `speed` for Opus 5.6 and later and for Fable and Mythos 5.2 and later (see
 * {@link supportsVertexAIClaudeFastMode}), Microsoft Foundry serves fast mode as a separate `-fast` model and
 * rejects `speed`, and Amazon Bedrock has no fast mode.
 *
 * @param modelString - The model identifier string
 * @returns the fast mode status, or undefined if the model has no fast mode
 */
export function getClaudeFastModeStatus(modelString: string): ClaudeFastModeStatus | undefined {
    switch (parseClaudeVersion(modelString)?.variant) {
        case 'opus':
            if (isClaudeVersionGTE(modelString, 5, 5)) return 'available';
            return isClaudeVersionGTE(modelString, 5, 0) ? 'research_preview' : undefined;
        case 'fable':
        case 'mythos':
            return isClaudeVersionGTE(modelString, 5, 2) ? 'available' : undefined;
        default:
            return undefined;
    }
}

/**
 * Check if a model can run in fast mode on the Claude API. See {@link getClaudeFastModeStatus}.
 *
 * @param modelString - The model identifier string
 * @returns true if the model supports fast mode
 */
export function supportsClaudeFastMode(modelString: string): boolean {
    return getClaudeFastModeStatus(modelString) !== undefined;
}

/**
 * Check if Claude on Vertex AI (Claude Models on Google Cloud, Google managed) takes `speed: "fast"`: Opus 5.6 and
 * later, and Fable and Mythos 5.2 and later, where fast mode is generally available and needs no beta header. Opus 5.5
 * and earlier have no fast mode on the Google-managed offer.
 * https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude
 *
 * The no-beta decision and the option label come from {@link getClaudeFastModeStatus}, which reports `available` for
 * every model this function accepts.
 *
 * @param modelString - The model identifier string
 * @returns true if the model supports fast mode on Vertex AI
 */
export function supportsVertexAIClaudeFastMode(modelString: string): boolean {
    switch (parseClaudeVersion(modelString)?.variant) {
        case 'opus':
            return isClaudeVersionGTE(modelString, 5, 6);
        case 'fable':
        case 'mythos':
            return isClaudeVersionGTE(modelString, 5, 2);
        default:
            return false;
    }
}

/**
 * Check if a model supports the xhigh effort level.
 *
 * xhigh is available on the sampling-restricted Claude generation and Mythos Preview.
 *
 * @param modelString - The model identifier string
 * @returns true if the model supports xhigh effort
 */
export function supportsXHighEffort(modelString: string): boolean {
    return hasSamplingParameterRestriction(modelString);
}

// ============================================================================
// OpenAI GPT Version Parsing
// ============================================================================

export interface OpenAIGptVersion {
    major: number;
    minor: number;
}

/**
 * Parse GPT family versions from bare IDs, snapshots, or provider-qualified paths.
 *
 * Restricted-access Daybreak models put a `daybreak-<color>-` segment before the version, as in
 * `openai.gpt-daybreak-blue-5.6-sol`; they belong to the GPT generation that follows it.
 * https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-daybreak-blue-56-sol.html
 */
export function parseOpenAIGptVersion(modelString: string): OpenAIGptVersion | null {
    const match = modelString
        .toLowerCase()
        .match(/(?:^|[./:])(?:openai\.)?gpt-(?:daybreak-[a-z]+-)?(\d+)(?:\.(\d+))?(?:-|[.:@]|$)/);
    if (!match) return null;
    return { major: Number(match[1]), minor: Number(match[2] ?? '0') };
}

export function isOpenAIGptVersionGTE(modelString: string, targetMajor: number, targetMinor: number): boolean {
    const version = parseOpenAIGptVersion(modelString);
    if (!version) return false;
    return version.major > targetMajor || (version.major === targetMajor && version.minor >= targetMinor);
}

export function isOpenAIGptProModel(modelString: string): boolean {
    return /(?:^|[./:])(?:openai\.)?gpt-\d+(?:\.\d+)?-pro(?:-|[.:@]|$)/i.test(modelString);
}

export function isOpenAIGptAstraModel(modelString: string): boolean {
    return isOpenAIGptVersionGTE(modelString, 6, 0) && /(?:^|[-_.])astra(?:[-_.]|$)/i.test(modelString);
}

/** Current reasoning-effort metadata, expressed with version thresholds for future GPT releases. */
export function getOpenAIReasoningEffortLevels(modelString: string): Record<string, string> | null {
    if (!isOpenAIGptVersionGTE(modelString, 5, 0)) return null;

    if (isOpenAIGptProModel(modelString)) {
        if (isOpenAIGptVersionGTE(modelString, 5, 2)) {
            return { Medium: 'medium', 'High (default)': 'high', 'Extra High': 'xhigh' };
        }
        return { 'High (only)': 'high' };
    }
    if (isOpenAIGptVersionGTE(modelString, 5, 6)) {
        const levels: Record<string, string> = {
            Low: 'low',
            ...(isOpenAIGptVersionGTE(modelString, 5, 5) ? { 'Medium (default)': 'medium' } : { Medium: 'medium' }),
            High: 'high',
            'Extra High': 'xhigh',
            Max: 'max',
        };
        // Astra and GPT-6.1+ Sol reject `none`; GPT-6.0 Sol and Luna accept it.
        const isReasoningSol =
            isOpenAIGptVersionGTE(modelString, 6, 1) && /(?:^|[-_.])sol(?:[-_.]|$)/i.test(modelString);
        if (!isOpenAIGptAstraModel(modelString) && !isReasoningSol) {
            return { None: 'none', ...levels };
        }
        return levels;
    }
    if (isOpenAIGptVersionGTE(modelString, 5, 2)) {
        return {
            None: 'none',
            Low: 'low',
            ...(isOpenAIGptVersionGTE(modelString, 5, 5) ? { 'Medium (default)': 'medium' } : { Medium: 'medium' }),
            High: 'high',
            'Extra High': 'xhigh',
        };
    }
    if (isOpenAIGptVersionGTE(modelString, 5, 1)) {
        return { None: 'none', Low: 'low', Medium: 'medium', High: 'high' };
    }
    return { Minimal: 'minimal', Low: 'low', Medium: 'medium', High: 'high' };
}

/**
 * Get the available effort levels for a given Claude model.
 *
 * - Opus 4.7+: low, medium, high, xhigh, max
 * - Opus 4.5+, Opus 4.6+, Sonnet 4.6+: low, medium, high, max
 * - Other models: empty (effort not supported)
 *
 * @param modelString - The model identifier string
 * @returns Record of display label to effort level value, or null if not supported
 */
export function getAvailableEffortLevels(modelString: string): Record<string, ClaudeEffortLevel> | null {
    if (!supportsEffort(modelString)) {
        return null;
    }
    const version = parseClaudeVersion(modelString);
    // Medium is the provider default on Opus 5.5+ (within Opus 5), and on Sonnet 5.6 and Haiku 5.5 and every later
    // version. https://platform.claude.com/docs/en/build-with-claude/effort
    const mediumIsDefault =
        (version?.variant === 'opus' && version.major === 5 && version.minor >= 5) ||
        (version?.variant === 'sonnet' && isClaudeVersionGTE(modelString, 5, 6)) ||
        (version?.variant === 'haiku' && isClaudeVersionGTE(modelString, 5, 5));
    const levels: Record<string, ClaudeEffortLevel> = {
        Low: 'low',
        ...(mediumIsDefault ? { 'Medium (default)': 'medium' } : { Medium: 'medium' }),
        ...(mediumIsDefault ? { High: 'high' } : { 'High (default)': 'high' }),
        Max: 'max',
    };
    if (supportsXHighEffort(modelString)) {
        // Insert xhigh between high and max
        return {
            Low: 'low',
            ...(mediumIsDefault ? { 'Medium (default)': 'medium' } : { Medium: 'medium' }),
            ...(mediumIsDefault ? { High: 'high' } : { 'High (default)': 'high' }),
            'Extra High': 'xhigh',
            Max: 'max',
        };
    }
    return levels;
}

// ============================================================================
// Gemini Version Parsing
// ============================================================================

/**
 * Generation of the named Gemini tiers when their ID carries no version (`gemini-helium`, or an alias such as
 * `gemini-hydrogen-latest`). Google documents Helium as using the same core API design as the Gemini 4 models.
 * Only the known tier names match, so special-purpose IDs (`gemini-embedding-2`, `gemini-decision-2`) and legacy ones
 * (`gemini-pro`) stay unversioned.
 * https://aistudio.google.com/docs/whats-new-gemini-helium
 */
const UNVERSIONED_GEMINI_TIER = /^gemini-(?:argon|carbon|helium|hydrogen|neon)(?:$|[^a-z0-9])/i;
const UNVERSIONED_GEMINI_TIER_VERSION = '4';

/**
 * Extract Gemini version from a model ID.
 *
 * Examples:
 * - "locations/global/publishers/google/models/gemini-2.5-flash" -> "2.5"
 * - "publishers/google/models/gemini-3-pro-image-preview" -> "3"
 * - "gemini-3.1-flash-lite-preview" -> "3.1"
 * - "gemini-helium" -> "4" (named tier without a version)
 *
 * @param modelId - The model identifier string
 * @returns Version string (e.g., "2.5", "3", "3.1"), or undefined if not parseable
 */
export function getGeminiModelVersion(modelId: string): string | undefined {
    const modelName = modelId.split('/').pop() ?? modelId;
    const match = modelName.match(/^gemini-(\d+(?:\.\d+)?)/i);
    if (match) return match[1];
    return UNVERSIONED_GEMINI_TIER.test(modelName) ? UNVERSIONED_GEMINI_TIER_VERSION : undefined;
}

/**
 * Parse a version string into major.minor components.
 *
 * @param version - Version string (e.g., "2.5", "3", "3.1")
 * @returns Parsed version, or undefined if not parseable
 */
export function parseGeminiVersion(version: string): { major: number; minor: number } | undefined {
    const match = version.match(/^(\d+)(?:\.(\d+))?$/);
    if (!match) {
        return undefined;
    }

    return {
        major: Number(match[1]),
        minor: Number(match[2] ?? '0'),
    };
}

/**
 * Check if a Gemini model version is greater than or equal to a minimum version.
 *
 * @param modelId - The model identifier string
 * @param minVersion - Minimum version string (e.g., "2.5", "3.0")
 * @returns true if model version >= min version
 */
export function isGeminiModelVersionGte(modelId: string, minVersion: string): boolean {
    const modelVersion = getGeminiModelVersion(modelId);
    if (!modelVersion) {
        return false;
    }

    const current = parseGeminiVersion(modelVersion);
    const target = parseGeminiVersion(minVersion);
    if (!current || !target) {
        return false;
    }

    if (current.major > target.major) {
        return true;
    }
    if (current.major < target.major) {
        return false;
    }

    return current.minor >= target.minor;
}

/** Compare GPT Image family versions, including qualified IDs and snapshots. */
export function isOpenAIImageVersionGTE(model: string, major: number, minor = 0): boolean {
    const match = model.toLowerCase().match(/(?:^|[./:])(?:openai\.)?gpt-image-(\d+)(?:\.(\d+))?(?:-|$)/);
    if (!match) return false;
    return Number(match[1]) > major || (Number(match[1]) === major && Number(match[2] ?? 0) >= minor);
}
