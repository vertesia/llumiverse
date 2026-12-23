import { isModelDirectoryEmbedding, normalizeSourceModelId, resolveModelProfile } from './model-directory.js';
import { isGeminiOmniVideoModel, isOpenAIGptAstraModel, isOpenAIGptVersionGTE } from './options/version-parsing.js';
import type { ModelCapabilities, ModelModalities, Providers } from './types.js';

const CHAT_COMPLETIONS_PROVIDERS: readonly string[] = ['openai_compatible', 'openrouter', 'groq', 'togetherai'];
/** Providers whose request conversion throws on an audio part. */
const AUDIO_REJECTING_PROVIDERS: readonly string[] = ['openrouter', 'togetherai', 'groq'];

/**
 * Whether a provider's driver can send an input modality. The Chat Completions drivers send images and text files
 * but no video, and the OpenRouter, Together and Groq request conversions reject audio parts. Listings, whether from the
 * catalog or from the provider's own metadata, advertise only the inputs that pass this check.
 */
export function canSendInputModality(provider: Providers | string, modality: string): boolean {
    if (modality === 'video') return !CHAT_COMPLETIONS_PROVIDERS.includes(provider);
    if (modality === 'audio') return !AUDIO_REJECTING_PROVIDERS.includes(provider);
    return true;
}

/**
 * Whether a model belongs to the family that takes `input_audio` parts in user messages on the Responses API.
 *
 * OpenAI added audio input to the Responses API with GPT-6.3 Astra on 2026-12-11, and documents it for that model
 * only: https://developers.openai.com/api/docs/changelog and
 * https://developers.openai.com/api/docs/guides/audio-understanding. Later Astra generations inherit it. Earlier GPT-6
 * models and the other GPT-6 tiers are not documented to take audio.
 */
export function isResponsesAudioInputModel(model: string): boolean {
    // Judged on the source model: a routing variant such as `:nitro` serves the same model.
    const name = normalizeSourceModelId(model);
    return isOpenAIGptVersionGTE(name, 6, 3) && isOpenAIGptAstraModel(name);
}

/**
 * Whether a provider is known to take audio input for a model, for discovery. Only OpenAI's own API is covered:
 * Azure OpenAI and the other hosts of the model have not documented it.
 */
export function supportsResponsesAudioInput(model: string, provider: Providers | string): boolean {
    return provider === 'openai' && isResponsesAudioInputModel(model);
}

export function getModelCapabilities(model: string, provider: Providers): ModelCapabilities {
    //Check for locations/<location>/ prefix and remove it
    if (model.startsWith('locations/')) {
        const parts = model.split('/');
        if (parts.length >= 3) {
            model = parts.slice(2).join('/');
        }
    }
    const modelName = model.split('/').pop()?.toLowerCase();
    if (provider === 'vertexai' && modelName && isGeminiOmniVideoModel(modelName)) {
        return {
            input: { text: true, image: true, video: true, audio: false, embed: false },
            output: { text: true, image: false, video: true, audio: false, embed: false },
            tool_support: false,
            tool_support_streaming: false,
        };
    }
    const profile = resolveModelProfile(model, provider);
    const capabilities = profile.capabilities;
    const sendsVideo = canSendInputModality(provider, 'video');
    const sendsAudio = canSendInputModality(provider, 'audio');
    // Advertise speech output only for implemented file synthesis transports.
    return {
        ...capabilities,
        input: {
            ...capabilities.input,
            ...(sendsVideo ? {} : { video: false }),
            ...(sendsAudio ? {} : { audio: false }),
            ...(supportsResponsesAudioInput(model, provider) ? { audio: true } : {}),
        },
        output: {
            ...capabilities.output,
            audio:
                (['openai', 'azure_foundry', 'openai_compatible', 'vertexai'].includes(provider) &&
                    profile.family === 'speech') ||
                (['openai', 'openai_compatible'].includes(provider) && profile.family === 'audio'),
            video: false,
        },
    };
}

/**
 * Whether the driver should send tools for a model. Only an explicit `false` in the model directory opts out: most
 * models the directory does not know (new releases, local and gateway-served open-weight models) do take tools, and
 * a request without them leaves the model to write tool calls into its text. A server that rejects tools fails
 * visibly instead.
 *
 * `tool_support_streaming` falls back to `tool_support` when unset, so only an explicit `false` turns tools off
 * while streaming.
 */
export function supportsToolUse(model: string, provider: Providers, streaming: boolean = false): boolean {
    const capabilities = getModelCapabilities(model, provider);
    const support = streaming
        ? (capabilities.tool_support_streaming ?? capabilities.tool_support)
        : capabilities.tool_support;
    return support !== false;
}

/**
 * Whether a model is known to answer `Driver.decide()` on a provider. This is capability metadata, not a runtime
 * guard: `decide()` still sends the request for any model and lets the provider answer.
 *
 * OpenAI serves `POST /v1/decisions` with the `luna` tier from GPT-6 on (`gpt-6-luna`, dated snapshots included).
 * Later generations of the tier are assumed to keep it.
 *
 * Vertex AI serves `gemini-decision-*` at the global location from `gemini-decision-2` on; `gemini-decision-1` is not
 * published there (404 on 2026-12-21). Later versions are assumed to keep it.
 */
export function supportsDecisions(model: string, provider: Providers | string): boolean {
    const name = model.split('/').pop()?.toLowerCase() ?? '';
    if (provider === 'openai') {
        const match = /^gpt-(\d+)(?:\.\d+)?-luna(?:-\d{4}-\d{2}-\d{2})?$/.exec(name);
        return !!match && Number(match[1]) >= 6;
    }
    if (provider === 'vertexai') {
        // Decisions are served at the global location only: a model ID that names another location cannot run one.
        const segments = model.split('/');
        const locationIndex = segments.indexOf('locations');
        if (locationIndex >= 0 && segments[locationIndex + 1] !== 'global') return false;
        const match = /^gemini-decision-(\d+)$/.exec(name);
        return !!match && Number(match[1]) >= 2;
    }
    return false;
}

export function modelModalitiesToArray(modalities: ModelModalities): string[] {
    return Object.entries(modalities)
        .filter(([_, isSupported]) => isSupported)
        .map(([modality]) => modality);
}

export interface ModelListing {
    id: string;
    type?: string;
    input_modalities?: readonly string[];
    output_modalities?: readonly string[];
}

/** Dedicated endpoint models are not executable through the standard inference path. */
export function isDedicatedInferenceModel(model: string, provider: Providers): boolean {
    return ['embedding', 'moderation', 'image', 'transcription', 'speech', 'realtime', 'audio', 'video'].includes(
        resolveModelProfile(model, provider).family,
    );
}

/** Embedding endpoints are not executable through the standard inference path. */
export function isEmbeddingModel(model: ModelListing, provider: Providers): boolean {
    if (model.type?.toLowerCase() === 'embedding') return true;
    if (isModelDirectoryEmbedding(model.id)) return true;

    const modalities = [...(model.input_modalities ?? []), ...(model.output_modalities ?? [])].map((modality) =>
        modality.toLowerCase(),
    );
    if (modalities.some((modality) => modality === 'embed' || modality === 'embedding' || modality === 'vectors')) {
        return true;
    }

    return getModelCapabilities(model.id, provider).output.embed === true;
}
