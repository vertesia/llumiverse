import {
    isKimiVersionGte,
    isPegasus15OrLater,
    isSingleDigitGrokVersionGte,
    parseClaudeVersion,
} from '../options/version-parsing.js';
import type { ModelCapabilities, ModelModalities } from '../types.js';
import { isMistralGenerationGte, isMistralLargeGte } from './mistral.js';

export type BedrockEndpoint = 'runtime' | 'mantle';

export interface BedrockModelKnowledge {
    input: ModelModalities;
    output: ModelModalities;
    context_window?: number;
    max_output_tokens?: number;
}

function includesAny(model: string, patterns: string[]): boolean {
    return patterns.some((pattern) => model.includes(pattern));
}

function isFamilyVersionGte(model: string, family: string, targetMajor: number, targetMinor = 0): boolean {
    const familyIndex = model.indexOf(family);
    if (familyIndex === -1) return false;
    const rest = model.slice(familyIndex + family.length);
    // Daybreak GPT models carry a `daybreak-<color>-` segment before the GPT version
    // (`openai.gpt-daybreak-blue-5.6-sol`); see parseOpenAIGptVersion.
    const versioned = family === 'openai.gpt-' ? rest.replace(/^daybreak-[a-z]+-/, '') : rest;
    const match = versioned.match(/^(\d+)(?:[.-](\d+))?/);
    if (!match) return false;
    const major = Number(match[1]);
    const minor = Number(match[2] ?? 0);
    return major > targetMajor || (major === targetMajor && minor >= targetMinor);
}

/**
 * Prefix carried by cross-Region inference profile IDs: `global.` and the geographic `us.`, `us-gov.`, `ca.`,
 * `eu.`, `apac.`, `jp.`, `au.` and `in.`. Any two-letter code is accepted so that a geography AWS adds later
 * resolves to its model on the first day.
 * https://docs.aws.amazon.com/bedrock/latest/userguide/geographic-cross-region-inference.html
 * https://docs.aws.amazon.com/bedrock/latest/userguide/models-region-compatibility.html
 *
 * No publisher segment collides with these, so the prefix can be stripped wherever it appears — not
 * only inside an inference-profile ARN, since callers also pass the bare `us.<publisher>.<model>` ID.
 */
export const BEDROCK_GEO_PREFIX = /^(?:[a-z]{2}(?:-gov)?|apac|global)\./;

export function normalizeBedrockModelId(model: string): string {
    const normalized = model.toLowerCase();
    const slash = normalized.lastIndexOf('/');
    const modelId = slash === -1 ? normalized : normalized.slice(slash + 1);
    return modelId.replace(BEDROCK_GEO_PREFIX, '');
}

/** Amazon Ergo, which Bedrock serves through its cross-Region inference profiles. */
export function isBedrockErgoModel(model: string): boolean {
    return normalizeBedrockModelId(model).startsWith('amazon.ergo-');
}

/**
 * Ergo always reasons: Converse rejects `none` and `minimal` effort.
 * https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
 */
export const BEDROCK_ERGO_EFFORT_LEVELS = ['low', 'medium', 'high', 'xhigh', 'max'] as const;

/**
 * Reasoning effort levels that Bedrock documents for Z.AI GLM, which always reasons and defaults to `max`. GLM 5.3 is
 * the first generation with an effort control; earlier model cards document none. GLM 5.4 narrows the levels to low,
 * high and max, and later versions inherit them.
 * https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-zai-glm-5-3.html
 * https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-zai-glm-5-4.html
 */
export function getBedrockGlmEffortLevels(model: string): readonly string[] | undefined {
    const modelId = normalizeBedrockModelId(model);
    if (isFamilyVersionGte(modelId, 'zai.glm-', 5, 4)) return ['low', 'high', 'max'];
    if (isFamilyVersionGte(modelId, 'zai.glm-', 5, 3)) return ['low', 'medium', 'high', 'xhigh', 'max'];
    return undefined;
}

type BedrockServiceTier = 'default' | 'flex' | 'priority' | 'reserved';

function bedrockArnResource(model: string): string | undefined {
    return /^arn:[^:]+:bedrock:[^:]+:[^:]*:([^/]+)\//.exec(model)?.[1];
}

export function isBedrockApplicationInferenceProfile(model: string): boolean {
    return bedrockArnResource(model) === 'application-inference-profile';
}

const CLAUDE_RESERVED_VERSIONS = new Set(['haiku-4-5', 'opus-4-5', 'opus-4-6', 'sonnet-4-5', 'sonnet-4-6']);

function supportsNemotronFlexAndPriority(model: string): boolean {
    // The generation precedes the size for Nano/Super 3 and follows it for Nano v2.
    const version = model.match(/^nvidia\.nemotron-(?:(?:nano|super)-(\d+)-|nano-\d+b-v(\d+)(?:[-:]|$))/);
    return Number(version?.[1]) >= 3 || Number(version?.[2]) >= 2;
}

// Bedrock discovery does not report tiers. The model cards document support for each family:
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html
export function getBedrockServiceTiers(model: string, baseModelId?: string): readonly BedrockServiceTier[] | undefined {
    const resource = bedrockArnResource(model);
    // Custom deployments and Provisioned Throughput have their own capacity rules. A foundation model's
    // on-demand tiers do not describe those resources. https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-use.html
    if (resource === 'custom-model' || resource === 'custom-model-deployment' || resource === 'provisioned-model') {
        return ['default'];
    }
    if (resource === 'application-inference-profile' && !baseModelId) return undefined;

    const modelId = normalizeBedrockModelId(
        resource === 'application-inference-profile' ? (baseModelId ?? model) : model,
    );
    if (modelId.startsWith('anthropic.claude-')) {
        const claude = parseClaudeVersion(modelId);
        if (claude && CLAUDE_RESERVED_VERSIONS.has(`${claude.variant}-${claude.major}-${claude.minor}`)) {
            return ['default', 'reserved'];
        }
        return ['default'];
    }

    // Ergo lists Standard, Flex and Batch (Batch is not a request tier); Priority is not offered.
    // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
    if (isBedrockErgoModel(modelId)) return ['default', 'flex'];

    // Qwen3 Coder Next is Standard-only even though the other Qwen3 Coder variants support both tiers.
    if (modelId.startsWith('qwen.qwen3-coder-next')) return ['default'];

    if (
        /^amazon\.nova-(?:2-lite|pro|premier)(?:[-:]|$)/.test(modelId) ||
        /^(?:mistral\.|openai\.gpt-oss-)/.test(modelId) ||
        /^writer\.palmyra-vision-7b(?:[-:]|$)/.test(modelId) ||
        isFamilyVersionGte(modelId, 'deepseek.v', 3, 2) ||
        isFamilyVersionGte(modelId, 'google.gemma-', 3) ||
        isFamilyVersionGte(modelId, 'minimax.minimax-m', 2) ||
        (/^moonshot(?:ai)?\.kimi-k/.test(modelId) && isKimiVersionGte(modelId, 2, 0)) ||
        supportsNemotronFlexAndPriority(modelId) ||
        isFamilyVersionGte(modelId, 'qwen.qwen', 3) ||
        isFamilyVersionGte(modelId, 'zai.glm-', 4, 7) ||
        (modelId.startsWith('xai.grok-') && isSingleDigitGrokVersionGte(modelId, 4, 3))
    ) {
        return ['default', 'flex', 'priority'];
    }
    return ['default'];
}

function getModalities(model: string): Pick<BedrockModelKnowledge, 'input' | 'output'> {
    if (includesAny(model, ['nova-2-multimodal-embeddings', 'titan-embed', 'cohere.embed', 'marengo-embed'])) {
        return {
            input: {
                text: true,
                image: includesAny(model, ['multimodal', 'embed-image', 'embed-v4', 'marengo']),
                video: includesAny(model, ['multimodal', 'marengo']),
                audio: model.includes('multimodal'),
                embed: false,
            },
            output: { text: false, image: false, video: false, audio: false, embed: true },
        };
    }
    if (includesAny(model, ['nova-canvas', 'titan-image-generator'])) {
        return {
            input: { text: true, image: true, video: false, audio: false, embed: false },
            output: { text: false, image: true, video: false, audio: false, embed: false },
        };
    }
    if (model.includes('nova-reel')) {
        return {
            input: { text: true, image: true, video: false, audio: false, embed: false },
            output: { text: false, image: false, video: true, audio: false, embed: false },
        };
    }

    const image =
        (model.includes('anthropic.claude') && !model.includes('claude-3-5-haiku')) ||
        (model.includes('amazon.nova') && !model.includes('nova-micro')) ||
        model.includes('google.gemma') ||
        includesAny(model, ['meta.llama3-2-11b', 'meta.llama3-2-90b']) ||
        isFamilyVersionGte(model, 'meta.llama', 4) ||
        includesAny(model, ['mistral.magistral-', 'mistral.ministral-3-', 'mistral.pixtral-']) ||
        isMistralLargeGte(model, 3) ||
        isMistralGenerationGte(model, 5) ||
        isKimiVersionGte(model, 2, 5) ||
        model.includes('nemotron-nano-12b') ||
        model.includes('qwen3-vl') ||
        model.includes('palmyra-vision') ||
        (model.startsWith('openai.gpt-') && !model.includes('gpt-oss')) ||
        model.startsWith('xai.grok-');
    const video =
        (model.includes('amazon.nova') && !model.includes('nova-micro')) ||
        model.includes('twelvelabs.pegasus') ||
        isFamilyVersionGte(model, 'google.gemma-', 4);
    // AWS lists Voxtral with text input only (no audio), and live Converse/Mantle audio requests were unreliable, so it
    // is described as a text model here. https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-mistral-ai-voxtral-small-24b-2507.html
    const audio = model.includes('nova-sonic') || model.includes('google.gemma-4-e2b');

    return {
        input: { text: !model.includes('nova-sonic-v1'), image, video, audio, embed: false },
        output: { text: true, image: false, video: false, audio: model.includes('nova-sonic'), embed: false },
    };
}

function getLimits(model: string): Pick<BedrockModelKnowledge, 'context_window' | 'max_output_tokens'> {
    if (model.includes('ai21.jamba')) return { context_window: 256_000, max_output_tokens: 4_096 };
    // Later Ergo generations inherit the 1.0 limits until their card says otherwise.
    // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
    if (isBedrockErgoModel(model)) return { context_window: 1_000_000, max_output_tokens: 131_072 };
    if (model.includes('amazon.nova-2')) return { context_window: 1_000_000, max_output_tokens: 65_535 };
    if (model.includes('amazon.nova-premier')) return { context_window: 1_000_000, max_output_tokens: 25_600 };
    if (model.includes('amazon.nova-micro')) return { context_window: 128_000, max_output_tokens: 5_120 };
    if (includesAny(model, ['amazon.nova-lite', 'amazon.nova-pro'])) {
        return { context_window: 300_000, max_output_tokens: 5_120 };
    }
    if (model.includes('anthropic.claude')) {
        // Version rules rather than an ID list, so a newly released variant inherits the limits of the
        // newest understood generation instead of silently reporting no limits at all.
        const claude = parseClaudeVersion(model);
        if (claude) {
            const atLeast = (major: number, minor: number) =>
                claude.major > major || (claude.major === major && claude.minor >= minor);
            if (atLeast(4, 7) || (claude.variant === 'opus' && atLeast(4, 6))) {
                // Bedrock enforces an EXCLUSIVE 128K bound for this family: it rejects
                // max_tokens >= 128000 with "Try again with a maximum tokens value that
                // is lower than 128000".
                return { context_window: 1_000_000, max_output_tokens: 127_999 };
            }
            if (claude.variant === 'sonnet' && atLeast(4, 6)) {
                return { context_window: 1_000_000, max_output_tokens: 64_000 };
            }
            if (atLeast(4, 5)) {
                return {
                    context_window: 200_000,
                    max_output_tokens: 64_000,
                };
            }
            if (atLeast(4, 0)) {
                return {
                    context_window: 200_000,
                    max_output_tokens: claude.variant === 'opus' ? 32_000 : 64_000,
                };
            }
        }
        if (model.includes('claude-3-5-haiku')) return { context_window: 200_000, max_output_tokens: 8_192 };
        if (model.includes('claude-3-haiku')) return { context_window: 200_000, max_output_tokens: 4_096 };
    }
    if (model.includes('cohere.command-r')) return { context_window: 128_000, max_output_tokens: 4_096 };
    // https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-pegasus-1-5.html
    if (isPegasus15OrLater(model)) return { max_output_tokens: 98_304 };
    // https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-pegasus.html
    if (model.includes('twelvelabs.pegasus-')) return { max_output_tokens: 4_096 };
    if (isFamilyVersionGte(model, 'deepseek.v', 3, 2)) {
        return { context_window: 163_840, max_output_tokens: 8_192 };
    }
    if (includesAny(model, ['deepseek.v3', 'deepseek.r1']))
        return { context_window: 128_000, max_output_tokens: 8_192 };
    if (model.includes('google.gemma-4-31b') || model.includes('google.gemma-4-26b')) {
        return { context_window: 256_000 };
    }
    if (model.includes('google.gemma-4-e2b')) return { context_window: 128_000 };
    if (model.includes('google.gemma-3-')) return { context_window: 128_000, max_output_tokens: 8_192 };
    if (isFamilyVersionGte(model, 'meta.llama', 4)) {
        // Future Llama releases inherit the latest provider limit family while retaining the documented Scout split.
        return { context_window: model.includes('scout') ? 10_000_000 : 1_000_000, max_output_tokens: 8_192 };
    }
    if (
        model.includes('meta.llama3-') &&
        !model.includes('llama3-1') &&
        !model.includes('llama3-2') &&
        !model.includes('llama3-3')
    ) {
        return { context_window: 8_192, max_output_tokens: 8_192 };
    }
    if (includesAny(model, ['meta.llama3-1', 'meta.llama3-2', 'meta.llama3-3'])) {
        return { context_window: 128_000, max_output_tokens: 4_096 };
    }
    if (isFamilyVersionGte(model, 'minimax.minimax-m', 2, 1)) {
        return { context_window: 196_000, max_output_tokens: 8_192 };
    }
    if (model.includes('minimax.minimax-m2')) return { context_window: 1_000_000, max_output_tokens: 8_192 };
    // Mistral 5 publishes a 1M-token (1,048,576) context window and 256K (262,144) max output.
    if (isMistralGenerationGte(model, 5)) return { context_window: 1_048_576, max_output_tokens: 262_144 };
    // Mistral Large 4 publishes a 1M context but no output limit; later generations inherit it.
    // https://docs.mistral.ai/models/mistral-large-4-0
    if (isMistralLargeGte(model, 4)) return { context_window: 1_000_000 };
    if (includesAny(model, ['mistral.devstral-2', 'mistral.mistral-large-3'])) {
        return { context_window: 256_000, max_output_tokens: 32_768 };
    }
    if (model.includes('mistral.magistral-')) return { context_window: 128_000, max_output_tokens: 40_960 };
    if (model.includes('mistral.ministral-3-')) return { context_window: 128_000, max_output_tokens: 8_192 };
    if (model.includes('mistral.pixtral-')) return { context_window: 128_000, max_output_tokens: 16_384 };
    if (
        includesAny(model, [
            'mistral.mistral-7b',
            'mistral.mistral-large-2402',
            'mistral.mistral-small-2402',
            'mistral.mixtral-',
            'mistral.voxtral-',
        ])
    ) {
        return { context_window: 32_000, max_output_tokens: model.includes('voxtral') ? undefined : 4_096 };
    }
    // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-moonshot-ai-kimi-k3.html (no output limit stated)
    if (isKimiVersionGte(model, 3, 0)) return { context_window: 1_000_000 };
    if (includesAny(model, ['moonshot.kimi-k2', 'moonshotai.kimi-k2'])) {
        return { context_window: 256_000, max_output_tokens: 16_384 };
    }
    if (model.includes('nvidia.nemotron-super-')) return { context_window: 256_000, max_output_tokens: 32_768 };
    const nemotronNanoGeneration = model.match(/nvidia\.nemotron-nano-(\d+)-/)?.[1];
    if (nemotronNanoGeneration && Number(nemotronNanoGeneration) >= 3) {
        return { context_window: 256_000, max_output_tokens: 8_192 };
    }
    if (model.includes('nvidia.nemotron-nano-')) return { context_window: 128_000, max_output_tokens: 8_192 };
    if (isFamilyVersionGte(model, 'openai.gpt-', 5) && !model.includes('gpt-oss')) {
        // 272K is the long-context pricing threshold, not the model context limit.
        // Model-specific exception: the GPT-5.6 and GPT-6.1 Sol cards specify 1M (6.1 with a 131,072 output limit);
        // every other variant, GPT-6 and GPT-6.2 Sol included, specifies 1.05M with a 128K output limit.
        // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-sol.html
        // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-sol.html
        // Daybreak Blue: GPT-5.6 Sol is not a plain Sol model: its card specifies 1.05M, so isSol stays false for it.
        // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-daybreak-blue-56-sol.html
        const isSol = /^openai\.gpt-[\d.]+-sol(?:[-:]|$)/.test(model);
        if (
            isSol &&
            isFamilyVersionGte(model, 'openai.gpt-', 6, 1) &&
            !isFamilyVersionGte(model, 'openai.gpt-', 6, 2)
        ) {
            return { context_window: 1_000_000, max_output_tokens: 131_072 };
        }
        if (isFamilyVersionGte(model, 'openai.gpt-', 5, 5)) {
            const isGpt56Sol = isSol && model.startsWith('openai.gpt-5.6-');
            return { context_window: isGpt56Sol ? 1_000_000 : 1_050_000, max_output_tokens: 128_000 };
        }
        return { context_window: 272_000, max_output_tokens: 128_000 };
    }
    if (model.includes('openai.gpt-oss')) return { context_window: 128_000, max_output_tokens: 16_384 };
    if (model.includes('qwen3-235b')) return { context_window: 256_000, max_output_tokens: 8_192 };
    if (model.includes('qwen3-32b')) return { context_window: 32_000, max_output_tokens: 8_192 };
    if (model.includes('qwen3-coder-30b')) return { context_window: 256_000, max_output_tokens: 16_384 };
    if (model.includes('qwen3-coder-480b')) return { context_window: 128_000, max_output_tokens: 16_384 };
    if (model.includes('qwen3-coder-next')) return { context_window: 256_000, max_output_tokens: 16_384 };
    if (includesAny(model, ['qwen3-next-', 'qwen3-vl-'])) return { context_window: 256_000, max_output_tokens: 8_192 };
    if (model.includes('writer.palmyra-vision')) return { context_window: 4_096, max_output_tokens: 4_096 };
    if (includesAny(model, ['writer.palmyra-x4', 'writer.palmyra-x5'])) {
        return { context_window: 128_000, max_output_tokens: 8_192 };
    }
    // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-xai-grok-4-7.html
    if (model.startsWith('xai.grok-')) {
        return { context_window: isSingleDigitGrokVersionGte(model, 4, 7) ? 500_000 : 1_000_000 };
    }
    // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-zai-glm-5-3.html
    if (isFamilyVersionGte(model, 'zai.glm-', 5, 3)) return { context_window: 1_000_000, max_output_tokens: 131_072 };
    if (model.includes('zai.glm-5')) return { context_window: 200_000, max_output_tokens: 131_072 };
    // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-zai-glm-4-7.html
    if (includesAny(model, ['zai.glm-4.7', 'zai.glm-4.6'])) {
        return { context_window: 203_000, max_output_tokens: 131_072 };
    }
    return {};
}

function getRuntimeToolSupport(model: string): Pick<ModelCapabilities, 'tool_support' | 'tool_support_streaming'> {
    let toolSupport: boolean | undefined;
    let streaming = false;

    if (model.includes('gpt-oss-safeguard') || model.includes('deepseek.r1')) {
        toolSupport = false;
    } else if (model.includes('anthropic.claude')) {
        toolSupport = true;
        streaming = !model.includes('claude-3-5-haiku');
    } else if (model.includes('ai21.jamba') && !model.includes('jamba-instruct')) {
        toolSupport = true;
        streaming = true;
    } else if (model.includes('amazon.nova') && !includesAny(model, ['nova-canvas', 'nova-reel'])) {
        toolSupport = true;
        streaming = true;
    } else if (isBedrockErgoModel(model)) {
        // Verified live: ConverseStream returns Ergo tool calls, and the follow-up turn accepts its replayed reasoning.
        toolSupport = true;
        streaming = true;
    } else if (model.includes('cohere.command-r')) {
        toolSupport = true;
        streaming = true;
    } else if (model.includes('meta.llama3-1')) {
        toolSupport = true;
        streaming = false;
    } else if (includesAny(model, ['meta.llama3-2-11b', 'meta.llama3-2-90b'])) {
        toolSupport = true;
    } else if (isFamilyVersionGte(model, 'meta.llama', 4)) {
        // Bedrock's Converse behavior is family-stable here; future Llama generations inherit Llama 4 tool support.
        toolSupport = true;
        streaming = false;
    } else if (includesAny(model, ['qwen.qwen3-235b', 'qwen.qwen3-32b'])) {
        toolSupport = true;
        streaming = false;
    } else if (model.startsWith('deepseek.') && !model.includes('deepseek.r1')) {
        toolSupport = true;
        // Verified live: ConverseStream returns DeepSeek V3.2 tool calls as toolUse blocks.
        streaming = isFamilyVersionGte(model, 'deepseek.v', 3, 2);
    } else if (model.startsWith('openai.gpt-') || model.startsWith('xai.grok-')) {
        toolSupport = true;
        streaming = true;
    } else if (isFamilyVersionGte(model, 'google.gemma-', 4)) {
        // Later Gemma generations inherit the newest verified Bedrock tool behavior.
        toolSupport = true;
        streaming = true;
    } else if (includesAny(model, ['mistral.mistral-large', 'mistral.pixtral']) || isMistralGenerationGte(model, 5)) {
        toolSupport = true;
    } else if (model.includes('twelvelabs.pegasus')) {
        // Pegasus runs through InvokeModel with a single prompt and video; its request has no tools field.
        toolSupport = false;
    } else if (model.includes('writer.palmyra')) {
        toolSupport = true;
    } else if (includesAny(model, ['moonshot.kimi-', 'moonshotai.kimi-', 'zai.glm-'])) {
        // AWS documents client-side tool calling for Kimi and GLM; streamed Converse tool use is unverified.
        toolSupport = true;
    }

    if (toolSupport === undefined) return {};
    return { tool_support: toolSupport, tool_support_streaming: toolSupport && streaming };
}

export function getBedrockModelKnowledge(model: string): BedrockModelKnowledge {
    const modelId = normalizeBedrockModelId(model);
    return { ...getModalities(modelId), ...getLimits(modelId) };
}

export function getBedrockModelCapabilities(model: string, endpoint: BedrockEndpoint): ModelCapabilities {
    const modelId = normalizeBedrockModelId(model);
    const knowledge = getBedrockModelKnowledge(modelId);
    // AWS documents client-side tool calling for Nemotron on Mantle, but not Bedrock Runtime tool use.
    const sourceToolSupport =
        endpoint === 'mantle' && modelId.startsWith('nvidia.nemotron-')
            ? { tool_support: true }
            : getRuntimeToolSupport(modelId);
    // Mantle can stream tool calls, but its protocol alone does not give every hosted source model tool support.
    // Preserve false/unknown source semantics and relax only a known-positive runtime streaming restriction.
    const toolSupport =
        endpoint === 'mantle' && sourceToolSupport.tool_support === true
            ? { ...sourceToolSupport, tool_support_streaming: true }
            : sourceToolSupport;
    return {
        input: knowledge.input,
        output: knowledge.output,
        ...toolSupport,
    };
}
