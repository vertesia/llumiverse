import type { z } from 'zod';
import { getVertexAIModelLimits } from '../capability/vertexai-limits.js';
import { resolveModelProfile } from '../model-directory.js';
import type {
    ImagenOptionsSchema,
    VertexAIClaudeOptionsSchema,
    VertexAIGeminiOmniVideoOptionsSchema,
    VertexAIGeminiOptionsSchema,
    VertexAIGrokOptionsSchema,
} from '../schemas/model-options.js';
import {
    type ModelOptionInfoItem,
    type ModelOptions,
    type ModelOptionsInfo,
    OptionType,
    Providers,
    SharedOptions,
} from '../types.js';
import { getMaxOutputTokens } from './context-windows.js';
import { textOptionsFallback } from './fallback.js';
import { getOpenAiCompatibleOptions, getOpenAiOptions } from './openai.js';
import {
    buildClaudeCacheOptions,
    buildClaudeCacheTtlOptions,
    buildClaudeEffortOptions,
    buildClaudeIncludeThoughtsOption,
    buildClaudeSpeedOption,
    buildClaudeThinkingBudgetOption,
    buildClaudeThinkingModeOption,
    buildNativeCompactionOption,
    getClaudeMaxTokensLimit,
} from './shared-parsing.js';
import {
    hasGeminiSamplingRestriction,
    hasSamplingParameterRestriction,
    isGeminiHeliumModel,
    isGeminiLongDecodeModel,
    isGeminiModelVersionGte,
    isGeminiOmniVersionGte,
    isGeminiOmniVideoModel,
    isMetaMuseModel,
    isNanoBananaVersionGte,
    parseOpenAIGptVersion,
    supportsGeminiXHighThinking,
    supportsVertexAIClaudeFastMode,
} from './version-parsing.js';

// The option shapes are DERIVED, not declared. Each schema in `../schemas/model-options.js` is the
// single definition of its option set: it is what the OpenAPI document publishes, what AJV enforces,
// and — through `z.infer` below — what TypeScript sees. There is nothing here to keep in step with
// anything, because there is only one statement of the shape.
//
// The OpenAPI scanner short-circuits these aliases to the component of the same name rather than
// trying to expand `z.infer`, which it cannot do. That is why the alias name, the schema variable
// and the published component id must all agree; generation fails loudly if they do not.
export type ImagenOptions = z.infer<typeof ImagenOptionsSchema>;
export type VertexAIClaudeOptions = z.infer<typeof VertexAIClaudeOptionsSchema>;
export type VertexAIGeminiOptions = z.infer<typeof VertexAIGeminiOptionsSchema>;
export type VertexAIGeminiOmniVideoOptions = z.infer<typeof VertexAIGeminiOmniVideoOptionsSchema>;
export type VertexAIGrokOptions = z.infer<typeof VertexAIGrokOptionsSchema>;

// Union type of all VertexAI options
/**
 * @discriminator _option_id
 */
export type VertexAIOptions =
    | ImagenOptions
    | VertexAIClaudeOptions
    | VertexAIGeminiOptions
    | VertexAIGeminiOmniVideoOptions
    | VertexAIGrokOptions;

export enum ImagenTaskType {
    TEXT_IMAGE = 'TEXT_IMAGE',
    EDIT_MODE_INPAINT_REMOVAL = 'EDIT_MODE_INPAINT_REMOVAL',
    EDIT_MODE_INPAINT_INSERTION = 'EDIT_MODE_INPAINT_INSERTION',
    EDIT_MODE_BGSWAP = 'EDIT_MODE_BGSWAP',
    EDIT_MODE_OUTPAINT = 'EDIT_MODE_OUTPAINT',
    CUSTOMIZATION_SUBJECT = 'CUSTOMIZATION_SUBJECT',
    CUSTOMIZATION_STYLE = 'CUSTOMIZATION_STYLE',
    CUSTOMIZATION_CONTROLLED = 'CUSTOMIZATION_CONTROLLED',
    CUSTOMIZATION_INSTRUCT = 'CUSTOMIZATION_INSTRUCT',
}

export enum ImagenMaskMode {
    MASK_MODE_USER_PROVIDED = 'MASK_MODE_USER_PROVIDED',
    MASK_MODE_BACKGROUND = 'MASK_MODE_BACKGROUND',
    MASK_MODE_FOREGROUND = 'MASK_MODE_FOREGROUND',
    MASK_MODE_SEMANTIC = 'MASK_MODE_SEMANTIC',
}

export enum ThinkingLevel {
    HIGH = 'HIGH',
    MEDIUM = 'MEDIUM',
    LOW = 'LOW',
    MINIMAL = 'MINIMAL',
    XHIGH = 'XHIGH',
    THINKING_LEVEL_UNSPECIFIED = 'THINKING_LEVEL_UNSPECIFIED',
}

/** Models that support Flex processing (shared, cost-efficient tier). */
const FLEX_SUPPORTED_GEMINI_MODELS = [
    'gemini-3.1-flash-lite-preview',
    'gemini-3.1-flash-image-preview',
    'gemini-3.1-pro-preview',
    'gemini-3-flash-preview',
    'gemini-3-pro-image-preview',
    'gemini-3.5-flash',
    'gemini-3.5-flash-lite',
    'gemini-3.6-flash',
] as const;

export function isFlexSupportedGeminiModel(model: string): boolean {
    const modelName = model.split('/').pop() ?? model;
    return (
        FLEX_SUPPORTED_GEMINI_MODELS.some((m) => modelName.includes(m)) ||
        (modelName.includes('flash') && !modelName.includes('image') && isGeminiModelVersionGte(modelName, '3.5'))
    );
}

export function getVertexAiOptions(model: string, option?: ModelOptions): ModelOptionsInfo {
    if (isGeminiOmniVideoModel(model)) {
        return getGeminiOmniVideoOptions(model, option);
    }
    if (model.includes('imagen-')) {
        return getImagenOptions(model, option);
    } else if (model.includes('gemini')) {
        return getGeminiOptions(model, option);
    } else if (model.includes('claude')) {
        return getClaudeOptions(model, option);
    } else if (isVertexMuseModel(model)) {
        return getMuseResponsesOptions(model);
    } else if (isVertexOpenAIResponsesModel(model)) {
        return getVertexOpenAIResponsesOptions(model, option);
    } else if (isOpenMaaSChatModel(model) || isVertexMistralResource(model)) {
        return getOpenMaaSChatOptions(model);
    }
    return textOptionsFallback;
}

/**
 * Gemini Omni video options by version; later versions inherit the newest known behavior.
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/omni-1-2-flash
 */
function getGeminiOmniVideoOptions(model: string, option?: ModelOptions): ModelOptionsInfo {
    const isOmni11OrLater = isGeminiOmniVersionGte(model, 1, 1);
    const isOmni12OrLater = isGeminiOmniVersionGte(model, 1, 2);
    const task = (option as VertexAIGeminiOmniVideoOptions | undefined)?.task;
    const options: ModelOptionInfoItem[] = [
        {
            name: 'task',
            type: OptionType.enum,
            enum: {
                'Text to video': 'text_to_video',
                'Image to video': 'image_to_video',
                'References to video': 'reference_to_video',
                'Edit video': 'edit',
                ...(isOmni11OrLater ? { 'Extend video': 'extend' } : {}),
                ...(isOmni12OrLater ? { 'Upscale video': 'upscale' } : {}),
            },
            description: 'Video generation task. Media inputs require an explicit task.',
            // The duration limit depends on the task from Omni 1.2.
            ...(isOmni12OrLater ? { refresh: true } : {}),
        },
    ];
    // Upscaling keeps the input video's duration and aspect ratio.
    if (task !== 'upscale') {
        options.push(
            {
                name: 'aspect_ratio',
                type: OptionType.enum,
                enum: { Landscape: '16:9', Portrait: '9:16' },
                description: 'Aspect ratio of the generated video.',
            },
            {
                name: 'duration_seconds',
                type: OptionType.numeric,
                min: 3,
                // Omni 1.2 generates and edits up to 15 seconds; extensions and first-and-last-frame interpolation stay
                // at 10 seconds.
                max: isOmni12OrLater && task !== 'extend' ? 15 : 10,
                default: 5,
                integer: true,
                description: isOmni12OrLater
                    ? 'Duration of the generated video in seconds. First-and-last-frame videos are limited to 10 seconds.'
                    : 'Duration of the generated video in seconds.',
            },
        );
    }
    options.push({
        name: 'resolution',
        type: OptionType.enum,
        // Upscaling targets 720p, 1080p or 4K only: 360p is an input resolution, never an upscale output.
        enum:
            task === 'upscale'
                ? { '720p': '720p', '1080p': '1080p', '4K': '4k' }
                : isOmni11OrLater
                  ? { '360p': '360p', '720p': '720p', '1080p': '1080p', '4K': '4k' }
                  : { '720p': '720p' },
        description:
            task === 'upscale'
                ? 'Output resolution: 360p input upscales to 720p or 1080p, 720p input to 1080p or 4K.'
                : 'Resolution of the generated video.',
    });
    if (isOmni12OrLater) {
        options.push({
            name: SharedOptions.seed,
            type: OptionType.numeric,
            integer: true,
            description: 'Seed for reproducible video generation.',
        });
    }
    return { _option_id: 'vertexai-gemini-omni-video', options };
}

function getImagenOptions(model: string, option?: ModelOptions): ModelOptionsInfo {
    const commonOptions: ModelOptionInfoItem[] = [
        {
            name: SharedOptions.number_of_images,
            type: OptionType.numeric,
            min: 1,
            max: 4,
            default: 1,
            integer: true,
            description: 'Number of Images to generate',
        },
        {
            name: SharedOptions.seed,
            type: OptionType.numeric,
            min: 0,
            max: 4294967295,
            default: 12,
            integer: true,
            description: 'The seed of the generated image',
        },
        {
            name: 'person_generation',
            type: OptionType.enum,
            enum: {
                'Disallow the inclusion of people or faces in images': 'dont_allow',
                'Allow generation of adults only': 'allow_adult',
                'Allow generation of people of all ages': 'allow_all',
            },
            default: 'allow_adult',
            description: 'The safety setting for allowing the generation of people in the image',
        },
        {
            name: 'safety_setting',
            type: OptionType.enum,
            enum: {
                'Block very few problematic prompts and responses': 'block_none',
                'Block only few problematic prompts and responses': 'block_only_high',
                'Block some problematic prompts and responses': 'block_medium_and_above',
                'Strictest filtering': 'block_low_and_above',
            },
            default: 'block_medium_and_above',
            description: 'The overall safety setting',
        },
    ];

    const outputOptions: ModelOptionInfoItem[] = [
        {
            name: 'image_file_type',
            type: OptionType.enum,
            enum: { JPEG: 'image/jpeg', PNG: 'image/png' },
            default: 'image/png',
            description: 'The file type of the generated image',
            refresh: true,
        },
    ];

    const jpegQuality: ModelOptionInfoItem = {
        name: 'jpeg_compression_quality',
        type: OptionType.numeric,
        min: 0,
        max: 100,
        default: 75,
        integer: true,
        description: 'The compression quality of the JPEG image',
    };

    if ((option as ImagenOptions)?.image_file_type === 'image/jpeg') {
        outputOptions.push(jpegQuality);
    }

    if (model.includes('generate')) {
        // Generate models
        const modeOptions: ModelOptionInfoItem[] = [
            {
                name: 'aspect_ratio',
                type: OptionType.enum,
                enum: { '1:1': '1:1', '4:3': '4:3', '3:4': '3:4', '16:9': '16:9', '9:16': '9:16' },
                default: '1:1',
                description: 'The aspect ratio of the generated image',
            },
            {
                name: 'add_watermark',
                type: OptionType.boolean,
                default: false,
                description: 'Add an invisible watermark to the generated image, useful for detection of AI images',
            },
        ];

        const enhanceOptions: ModelOptionInfoItem[] = !model.includes('generate-001')
            ? [
                  {
                      name: 'enhance_prompt',
                      type: OptionType.boolean,
                      default: true,
                      description: "VertexAI automatically rewrites the prompt to better reflect the prompt's intent.",
                  },
              ]
            : [];

        return {
            _option_id: 'vertexai-imagen',
            options: [...commonOptions, ...modeOptions, ...outputOptions, ...enhanceOptions],
        };
    }

    if (model.includes('capability')) {
        // Edit models
        let guidanceScaleDefault = 75;
        if ((option as ImagenOptions)?.edit_mode === ImagenTaskType.EDIT_MODE_INPAINT_INSERTION) {
            guidanceScaleDefault = 60;
        }

        const modeOptions: ModelOptionInfoItem[] = [
            {
                name: 'edit_mode',
                type: OptionType.enum,
                enum: {
                    EDIT_MODE_INPAINT_REMOVAL: 'EDIT_MODE_INPAINT_REMOVAL',
                    EDIT_MODE_INPAINT_INSERTION: 'EDIT_MODE_INPAINT_INSERTION',
                    EDIT_MODE_BGSWAP: 'EDIT_MODE_BGSWAP',
                    EDIT_MODE_OUTPAINT: 'EDIT_MODE_OUTPAINT',
                    CUSTOMIZATION_SUBJECT: 'CUSTOMIZATION_SUBJECT',
                    CUSTOMIZATION_STYLE: 'CUSTOMIZATION_STYLE',
                    CUSTOMIZATION_CONTROLLED: 'CUSTOMIZATION_CONTROLLED',
                    CUSTOMIZATION_INSTRUCT: 'CUSTOMIZATION_INSTRUCT',
                },
                description:
                    'The editing mode. CUSTOMIZATION options use few-shot learning to generate images based on a few examples.',
            },
            {
                name: 'guidance_scale',
                type: OptionType.numeric,
                min: 0,
                max: 500,
                default: guidanceScaleDefault,
                integer: true,
                description: 'How closely the generation follows the prompt',
            },
        ];

        const maskOptions: ModelOptionInfoItem[] = (option as ImagenOptions)?.edit_mode?.includes('EDIT')
            ? [
                  {
                      name: 'mask_mode',
                      type: OptionType.enum,
                      enum: {
                          MASK_MODE_USER_PROVIDED: 'MASK_MODE_USER_PROVIDED',
                          MASK_MODE_BACKGROUND: 'MASK_MODE_BACKGROUND',
                          MASK_MODE_FOREGROUND: 'MASK_MODE_FOREGROUND',
                          MASK_MODE_SEMANTIC: 'MASK_MODE_SEMANTIC',
                      },
                      default: 'MASK_MODE_USER_PROVIDED',
                      description: 'How should the mask for the generation be provided',
                  },
                  {
                      name: 'mask_dilation',
                      type: OptionType.numeric,
                      min: 0,
                      max: 1,
                      description:
                          'The mask dilation, grows the mask by a percentage of image width to compensate for imprecise masks.',
                  },
              ]
            : [];

        const maskClassOptions: ModelOptionInfoItem[] =
            (option as ImagenOptions)?.mask_mode === ImagenMaskMode.MASK_MODE_SEMANTIC
                ? [
                      {
                          name: 'mask_class',
                          type: OptionType.numeric_list,
                          default: [],
                          description:
                              'Input Class IDs. Create a mask based on image class, based on https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/imagen-api-customization#segment-ids',
                      },
                  ]
                : [];

        const editOptions: ModelOptionInfoItem[] = (option as ImagenOptions)?.edit_mode?.includes('EDIT')
            ? [
                  {
                      name: 'edit_steps',
                      type: OptionType.numeric,
                      default: 75,
                      integer: true,
                      description:
                          'The number of steps for the base image generation, more steps means more time and better quality',
                  },
              ]
            : [];

        const customizationOptions: ModelOptionInfoItem[] =
            (option as ImagenOptions)?.edit_mode === ImagenTaskType.CUSTOMIZATION_CONTROLLED ||
            (option as ImagenOptions)?.edit_mode === ImagenTaskType.CUSTOMIZATION_SUBJECT
                ? [
                      {
                          name: 'controlType',
                          type: OptionType.enum,
                          enum: {
                              'Face Mesh': 'CONTROL_TYPE_FACE_MESH',
                              Canny: 'CONTROL_TYPE_CANNY',
                              Scribble: 'CONTROL_TYPE_SCRIBBLE',
                          },
                          default: 'CONTROL_TYPE_CANNY',
                          description: 'Method used to generate the control image',
                      },
                      {
                          name: 'controlImageComputation',
                          type: OptionType.boolean,
                          default: true,
                          description: 'Should the control image be computed from the input image, or is it provided',
                      },
                  ]
                : [];

        return {
            _option_id: 'vertexai-imagen',
            options: [
                ...modeOptions,
                ...commonOptions,
                ...maskOptions,
                ...maskClassOptions,
                ...editOptions,
                ...customizationOptions,
                ...outputOptions,
            ],
        };
    }

    return textOptionsFallback;
}

function getGeminiEffortOptions(model: string): Record<string, string> {
    if (model.includes('gemini-3-pro-image')) {
        return { High: 'high' };
    }
    if (isNanoBananaVersionGte(model, 2, 1)) {
        return { Minimal: 'minimal', Medium: 'medium', High: 'high' };
    }
    if (
        model.includes('gemini-3.1-flash-image') ||
        model.includes('gemini-3.1-flash-lite-image') ||
        model.includes('gemini-nano-banana')
    ) {
        return { Minimal: 'minimal', High: 'high' };
    }
    if (isGeminiHeliumModel(model)) {
        return { Minimal: 'minimal', Low: 'low', Medium: 'medium', High: 'high', 'Extra high': 'xhigh' };
    }
    if (supportsGeminiXHighThinking(model)) {
        return { Low: 'low', Medium: 'medium', High: 'high', 'Extra high': 'xhigh' };
    }
    if (hasGeminiSamplingRestriction(model) || (model.includes('pro') && isGeminiModelVersionGte(model, '3.1'))) {
        return { Low: 'low', Medium: 'medium', High: 'high' };
    }
    if (model.includes('pro') && isGeminiModelVersionGte(model, '3.0')) {
        return { Low: 'low', High: 'high' };
    }
    return { Minimal: 'minimal', Low: 'low', Medium: 'medium', High: 'high' };
}

function getGeminiThinkingOptionItems(model: string, isImageModel = false): ModelOptionInfoItem[] {
    return [
        {
            name: 'include_thoughts',
            type: OptionType.boolean,
            // Off for image models: with thoughts on, some also return a draft image that duplicates the result.
            default: !isImageModel,
            description: "Include the model's reasoning process in the response",
        },
        {
            name: SharedOptions.effort,
            type: OptionType.enum,
            enum: getGeminiEffortOptions(model),
            description: 'Higher thinking levels may improve quality, but increase response times and token costs',
        },
    ];
}

/**
 * Input media resolution, for the models that accept it. Every level but the highest is a request setting; the
 * highest exists only on image parts, on Gemini 3.0 and later.
 *
 * Checked against the provider: Gemini 3 Pro Image rejects the setting, and the embedding and live models are not
 * generateContent models that read media this way.
 */
function geminiMediaResolutionOptions(model: string): ModelOptionInfoItem[] {
    if (/gemini-3-pro-image|embedding|live/.test(model)) return [];
    return [
        {
            name: 'media_resolution',
            type: OptionType.enum,
            enum: {
                Low: 'low',
                Medium: 'medium',
                High: 'high',
                ...((model.includes('gemini-nano-banana') || isGeminiModelVersionGte(model, '3.0')) && {
                    'Ultra high': 'ultra_high',
                }),
            },
            description:
                'Resolution at which input images, video frames and PDF pages are read. Higher levels read more ' +
                'detail and use more input tokens. Ultra high applies to images; other media are read at high. ' +
                'Unset uses the default of the model',
        },
    ];
}

function getGeminiOptions(model: string, option?: ModelOptions): ModelOptionsInfo {
    if (model.includes('tts')) {
        return {
            _option_id: 'vertexai-gemini',
            options: [
                {
                    name: 'speech_voice',
                    type: OptionType.enum,
                    enum: { Kore: 'Kore', Puck: 'Puck', Charon: 'Charon', Fenrir: 'Fenrir', Aoede: 'Aoede' },
                    default: 'Kore',
                    description: 'Provider voice name; additional voices can be supplied through the API.',
                },
            ],
        };
    }
    if (model.includes('transcribe')) {
        return {
            _option_id: 'vertexai-gemini',
            options: [
                { name: 'transcription_language_codes', type: OptionType.string_list },
                { name: 'transcription_diarization', type: OptionType.boolean },
                { name: 'transcription_word_timestamps', type: OptionType.boolean },
                { name: 'transcription_vocabulary', type: OptionType.string_list },
            ],
        };
    }

    // Special handling for gemini image / nano banana models
    if (model.includes('image') || model.includes('gemini-nano-banana')) {
        const isNanoBanana = model.includes('gemini-nano-banana');
        const isGemini25OrLater = isNanoBanana || isGeminiModelVersionGte(model, '2.5');
        const isGemini3OrLater = isNanoBanana || isGeminiModelVersionGte(model, '3.0');
        const isNanoBanana3OrLater = isNanoBananaVersionGte(model, 3, 0);

        const max_tokens_limit = getGeminiMaxTokensLimit(model);
        const excludeOptions = [
            'max_tokens',
            'presence_penalty',
            'frequency_penalty',
            'seed',
            'top_k',
            'include_thoughts',
        ];
        if (isNanoBanana) excludeOptions.push('temperature', 'top_p');
        let commonOptions = textOptionsFallback.options.filter((option) => !excludeOptions.includes(option.name));

        // Set max temperature to 2.0
        commonOptions = commonOptions.map((option) => {
            if (option.name === SharedOptions.temperature && option.type === OptionType.numeric) {
                return {
                    ...option,
                    max: 2.0,
                };
            }
            return option;
        });

        const max_tokens: ModelOptionInfoItem[] = [
            {
                name: SharedOptions.max_tokens,
                type: OptionType.numeric,
                min: 1,
                max: max_tokens_limit,
                integer: true,
                step: 200,
                description: 'Maximum output tokens',
            },
        ];

        const imageOptions: ModelOptionInfoItem[] = [];

        imageOptions.push(...geminiMediaResolutionOptions(model));

        // Aspect ratio, person generation, prominent people: 2.5+
        if (isGemini25OrLater) {
            imageOptions.push(
                {
                    name: 'image_aspect_ratio',
                    type: OptionType.enum,
                    enum: {
                        '1:1': '1:1',
                        '2:3': '2:3',
                        '3:2': '3:2',
                        '3:4': '3:4',
                        '4:3': '4:3',
                        '9:16': '9:16',
                        '16:9': '16:9',
                        '21:9': '21:9',
                        ...(isNanoBanana3OrLater && {
                            '4:5': '4:5',
                            '5:4': '5:4',
                            '1:4': '1:4',
                            '4:1': '4:1',
                            '1:8': '1:8',
                            '8:1': '8:1',
                        }),
                    },
                    // Nano Banana 3 picks the ratio from the prompt, or keeps the input ratio on edits.
                    ...(!isNanoBanana3OrLater && { default: '1:1' }),
                    description: 'Aspect ratio of the generated images',
                },
                {
                    name: 'person_generation',
                    type: OptionType.enum,
                    enum: {
                        'Allow all people': 'ALLOW_ALL',
                        'Allow adults only': 'ALLOW_ADULT',
                        'Do not generate people': 'ALLOW_NONE',
                    },
                    default: 'ALLOW_ALL',
                    description: 'Controls the generation of people in images',
                },
                {
                    name: 'prominent_people',
                    type: OptionType.enum,
                    enum: {
                        'Allow prominent people': 'ALLOW_PROMINENT_PEOPLE',
                        'Block prominent people': 'BLOCK_PROMINENT_PEOPLE',
                    },
                    description: 'Controls whether prominent people (celebrities) can be generated',
                },
            );
        }

        // Resolution settings: 3.0+
        if (isGemini3OrLater) {
            imageOptions.push({
                name: 'image_size',
                type: OptionType.enum,
                enum: {
                    '1K': '1K',
                    '2K': '2K',
                    '4K': '4K',
                    ...(isNanoBanana3OrLater && { '8K': '8K' }),
                },
                default: '1K',
                description: isNanoBanana3OrLater
                    ? 'Size of generated images. The upscale task takes 2K, 4K or 8K as its target, not 1K; 8K ' +
                      'needs an input of about 2K or larger, and a small input grows by about 2x (2K) or 4x (4K)'
                    : 'Size of generated images',
            });
        }

        // https://docs.cloud.google.com/gemini/platform/models/guides/gemini-nano-banana-3
        if (isNanoBanana3OrLater) {
            const customDimension = {
                type: OptionType.numeric,
                min: 1,
                integer: true,
            } as const;
            imageOptions.push(
                {
                    ...customDimension,
                    name: 'image_width',
                    description:
                        'Custom output width in pixels, set together with the height. The area ranges from about ' +
                        '512x512 to 2048x2048 and the aspect ratio from 1:8 to 8:1. Not combined with a size or ratio',
                },
                {
                    ...customDimension,
                    name: 'image_height',
                    description: 'Custom output height in pixels, set together with the width',
                },
                {
                    name: 'image_background',
                    type: OptionType.enum,
                    enum: {
                        Auto: 'AUTO',
                        Opaque: 'OPAQUE',
                        Transparent: 'TRANSPARENT',
                    },
                    description: 'Background of the generated images. Transparent requires PNG output',
                },
                {
                    name: 'image_task',
                    type: OptionType.enum,
                    enum: {
                        Upscale: 'UPSCALE',
                        'Layered SVG': 'SVG_LAYERING',
                    },
                    description:
                        'Upscale 1 to 14 input images to the target size, from a message that holds only the ' +
                        'images: text is rejected, not used as guidance. Or generate an editable layered SVG with ' +
                        'a PNG preview. Unset ' +
                        'generates or edits images from the prompt',
                },
            );
        }

        // Output format: all image models
        imageOptions.push({
            name: 'output_mime_type',
            type: OptionType.enum,
            enum: {
                PNG: 'image/png',
                JPEG: 'image/jpeg',
            },
            default: 'image/png',
            description: 'MIME type of the generated image',
            refresh: true,
        });

        if ((option as VertexAIGeminiOptions)?.output_mime_type === 'image/jpeg') {
            imageOptions.push({
                name: 'output_compression_quality',
                type: OptionType.numeric,
                min: 0,
                max: 100,
                default: 90,
                integer: true,
                description: 'Compression quality for JPEG images (0-100)',
            });
        }

        // Thinking options: 3.0+ (same as non-image counterparts)
        const thinkingOptions = isGemini3OrLater ? getGeminiThinkingOptionItems(model, true) : [];

        return {
            _option_id: 'vertexai-gemini',
            options: [...max_tokens, ...commonOptions, ...imageOptions, ...thinkingOptions],
        };
    }
    const max_tokens_limit = getGeminiMaxTokensLimit(model);
    const excludeOptions = ['max_tokens', 'include_thoughts'];
    if (hasGeminiSamplingRestriction(model)) {
        excludeOptions.push('temperature', 'top_p', 'top_k', 'presence_penalty', 'frequency_penalty');
    }
    const commonOptions = textOptionsFallback.options.filter((option) => !excludeOptions.includes(option.name));

    const max_tokens: ModelOptionInfoItem[] = [
        {
            name: SharedOptions.max_tokens,
            type: OptionType.numeric,
            min: 1,
            max: max_tokens_limit,
            integer: true,
            step: 200,
            description: isGeminiLongDecodeModel(model)
                ? 'The maximum number of tokens to generate, including thinking. Above the per-request cap (65,536 ' +
                  'streaming, 32,768 otherwise), generation continues across requests (long decode) up to the ' +
                  'window shared with the input; each continuation re-reads the prompt and output so far.'
                : 'The maximum number of tokens to generate',
        },
    ];

    const seedOption: ModelOptionInfoItem = {
        name: SharedOptions.seed,
        type: OptionType.numeric,
        integer: true,
        description: 'The seed for the generation, useful for reproducibility',
    };

    const mediaResolutionOptions = geminiMediaResolutionOptions(model);

    if (isGeminiModelVersionGte(model, '3.0')) {
        const serviceTierOptions: ModelOptionInfoItem[] = isFlexSupportedGeminiModel(model)
            ? [
                  {
                      name: 'service_tier',
                      type: OptionType.enum,
                      enum: { Default: 'default', Flex: 'flex' },
                      default: 'default',
                      description: 'Select the Vertex AI processing tier for this request.',
                  },
              ]
            : [];
        return {
            _option_id: 'vertexai-gemini',
            options: [
                ...max_tokens,
                ...commonOptions,
                seedOption,
                ...mediaResolutionOptions,
                ...getGeminiThinkingOptionItems(model),
                ...serviceTierOptions,
            ],
        };
    }

    if (model.includes('-2.5-')) {
        // Gemini 2.5 thinking models

        // Set budget token ranges based on model variant
        let budgetMin = -1;
        let budgetMax = 24576;
        let budgetDescription = '';
        if (model.includes('flash-lite')) {
            budgetMin = -1;
            budgetMax = 24576;
            budgetDescription =
                'The target number of tokens to use for reasoning. ' +
                'Flash Lite default: Model does not think. ' +
                'Range: 512-24576 tokens. ' +
                'Set to 0 to disable thinking, -1 for dynamic thinking.';
        } else if (model.includes('flash')) {
            budgetMin = -1;
            budgetMax = 24576;
            budgetDescription =
                'The target number of tokens to use for reasoning. ' +
                'Flash default: Dynamic thinking (model decides when and how much to think). ' +
                'Range: 0-24576 tokens. ' +
                'Set to 0 to disable thinking, -1 for dynamic thinking.';
        } else if (model.includes('pro')) {
            budgetMin = -1;
            budgetMax = 32768;
            budgetDescription =
                'The target number of tokens to use for reasoning. ' +
                'Pro default: Dynamic thinking (model decides when and how much to think). ' +
                'Range: 128-32768 tokens. ' +
                'Cannot disable thinking - minimum 128 tokens. Set to -1 for dynamic thinking.';
        }

        const geminiThinkingOptions: ModelOptionInfoItem[] = [
            {
                name: 'include_thoughts',
                type: OptionType.boolean,
                // Compatibility exception: retain the existing summary default in option metadata.
                // Flash-Lite defaults to no thinking, so requesting summaries by default causes a provider error.
                default: !model.includes('flash-lite'),
                description: "Include the model's reasoning process in the response",
            },
            {
                name: 'thinking_budget_tokens',
                type: OptionType.numeric,
                min: budgetMin,
                max: budgetMax,
                default: undefined,
                integer: true,
                step: 100,
                description: budgetDescription,
            },
        ];

        return {
            _option_id: 'vertexai-gemini',
            options: [...max_tokens, ...commonOptions, seedOption, ...mediaResolutionOptions, ...geminiThinkingOptions],
        };
    }

    return {
        _option_id: 'vertexai-gemini',
        options: [...max_tokens, ...commonOptions, seedOption, ...mediaResolutionOptions],
    };
}

function getClaudeOptions(model: string, option?: ModelOptions): ModelOptionsInfo {
    const max_tokens_limit = getClaudeMaxTokensLimit(model);
    const excludeOptions = ['max_tokens', 'presence_penalty', 'frequency_penalty', 'include_thoughts'];
    let commonOptions = textOptionsFallback.options.filter((option) => !excludeOptions.includes(option.name));

    // Opus 4.7+ models no longer support temperature, top_p, top_k (returns 400 error)
    // Opus 4.6 and Sonnet 4.6 still support these parameters
    const hasSamplingRestriction = hasSamplingParameterRestriction(model);
    if (hasSamplingRestriction) {
        commonOptions = commonOptions.filter(
            (option) =>
                option.name !== SharedOptions.temperature &&
                option.name !== SharedOptions.top_p &&
                option.name !== 'top_k',
        );
    }

    const max_tokens: ModelOptionInfoItem[] = [
        {
            name: SharedOptions.max_tokens,
            type: OptionType.numeric,
            min: 1,
            max: max_tokens_limit,
            integer: true,
            step: 200,
            description: 'The maximum number of tokens to generate',
        },
    ];

    return {
        _option_id: 'vertexai-claude',
        options: [
            ...max_tokens,
            ...commonOptions,
            ...buildClaudeEffortOptions(model),
            ...buildClaudeThinkingBudgetOption(model),
            ...buildClaudeThinkingModeOption(model),
            ...buildClaudeIncludeThoughtsOption(model),
            ...buildClaudeCacheOptions(),
            ...buildClaudeCacheTtlOptions((option as VertexAIClaudeOptions)?.cache_enabled),
            ...(supportsVertexAIClaudeFastMode(model) ? buildClaudeSpeedOption(model) : []),
            ...buildNativeCompactionOption(),
        ],
    };
}

export function isVertexMistralChatModel(publisher: string | undefined, model: string): boolean {
    const modelName = model.split('/').pop()?.split('@')[0] ?? '';
    // These regional chat families share rawPredict; OCR and other special-purpose families are excluded.
    return publisher === 'mistralai' && /^(?:mistral-(?:small|medium)|codestral)-\d/.test(modelName);
}

function isVertexMistralResource(model: string): boolean {
    const segments = model.split('/');
    const publisherIndex = segments.indexOf('publishers');
    // Same publisher resolution as the driver's routing: `publishers/<p>/...`, `<p>/<model>`, then the legacy form.
    const publisher =
        publisherIndex !== -1 ? segments[publisherIndex + 1] : segments.length === 2 ? segments[0] : segments[1];
    return isVertexMistralChatModel(publisher, model);
}

function isOpenMaaSChatModel(model: string): boolean {
    const normalized = model.toLowerCase();
    // Open MaaS chat option support is family-based on purpose: new model releases inherit the
    // current OpenAI-compatible option surface unless a specific older model needs an exception.
    return ['deepseek', 'gemma-', 'glm-', 'gpt-oss', 'grok', 'kimi', 'llama', 'minimax', 'qwen', 'zai-org'].some(
        (modelPart) => normalized.includes(modelPart),
    );
}

/**
 * OpenAI GPT models that Vertex serves through OpenAI's Responses API (`publishers/openai/v1/responses`), such as
 * `gpt-6-luna`. A family rule on the GPT version, so a later release is covered on its first day; gpt-oss is an
 * open-weight model on the Chat Completions MaaS endpoint instead, and has no GPT version.
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/openai
 */
export function isVertexOpenAIResponsesModel(model: string): boolean {
    const segments = model.toLowerCase().split('/');
    const publisherIndex = segments.indexOf('publishers');
    const publisher =
        publisherIndex !== -1 ? segments[publisherIndex + 1] : segments.length === 2 ? segments[0] : undefined;
    if (publisher !== undefined && publisher !== 'openai') return false;
    return parseOpenAIGptVersion(segments.at(-1) ?? '') !== null;
}

/** Options Vertex does not offer for OpenAI models: processing tiers (no Flex) and hosted image generation. */
const VERTEX_OPENAI_UNSUPPORTED_OPTIONS = new Set<string>(['service_tier', 'image_generation']);

/**
 * OpenAI GPT models on Vertex take OpenAI's Responses controls for the source model, except the ones the Vertex docs
 * list as unsupported: Flex and other processing tiers, and hosted OpenAI tools.
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/openai
 */
function getVertexOpenAIResponsesOptions(model: string, option?: ModelOptions): ModelOptionsInfo {
    const info = getOpenAiOptions(model, option, resolveModelProfile(model, Providers.vertexai), Providers.vertexai);
    return { ...info, options: info.options.filter((item) => !VERTEX_OPENAI_UNSUPPORTED_OPTIONS.has(item.name)) };
}

/** Meta Muse models, which Vertex serves through the Responses API rather than Chat Completions. */
function isVertexMuseModel(model: string): boolean {
    return isMetaMuseModel(model.toLowerCase().split('/').pop() ?? '');
}

/** Options the Vertex Meta Responses API documents, with the effort levels it accepts for the model. */
const MUSE_RESPONSES_OPTIONS = new Set<string>([
    SharedOptions.max_tokens,
    SharedOptions.temperature,
    SharedOptions.top_p,
    SharedOptions.effort,
    'image_detail',
    'extra_body',
]);

/**
 * Meta Muse on Vertex takes no stop sequences, penalties, service tiers or prompt-cache lifetimes, so only the
 * documented Responses controls are offered. The option set keeps the `openai-text` shape the Responses driver reads.
 * https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/meta
 */
function getMuseResponsesOptions(model: string): ModelOptionsInfo {
    const profile = resolveModelProfile(model, Providers.vertexai);
    const compatible = getOpenAiCompatibleOptions(model, undefined, profile);
    return {
        ...compatible,
        options: compatible.options.filter((option) => MUSE_RESPONSES_OPTIONS.has(option.name)),
    };
}

function getOpenMaaSChatOptions(model: string): ModelOptionsInfo {
    const profile = resolveModelProfile(model, Providers.vertexai);
    const compatible = getOpenAiCompatibleOptions(model, undefined, profile);
    const commonOptions = compatible.options
        // Vertex Open MaaS does not offer these OpenAI-native penalty fields consistently across source families.
        .filter(
            (option) =>
                option.name !== SharedOptions.presence_penalty && option.name !== SharedOptions.frequency_penalty,
        )
        .map((commonOption) => {
            if (
                commonOption.name === SharedOptions.max_tokens &&
                commonOption.type === OptionType.numeric &&
                profile.max_output_tokens === undefined
            ) {
                // An OpenAI-compatible transport does not establish a provider-specific output limit.
                const { max: _unverifiedMax, ...withoutMax } = commonOption;
                return withoutMax;
            }
            if (
                model.includes('llama') &&
                commonOption.name === SharedOptions.temperature &&
                commonOption.type === OptionType.numeric
            ) {
                return {
                    ...commonOption,
                    max: 1.0,
                };
            }
            return commonOption;
        });

    return {
        ...compatible,
        options: commonOptions,
    };
}

function getGeminiMaxTokensLimit(model: string): number | undefined {
    const vertexLimit = getVertexAIModelLimits(model).max_output_tokens;
    if (vertexLimit !== undefined) return vertexLimit;
    if (isGeminiModelVersionGte(model, '2.0') || /(?:nano-banana|omni|transcribe|live|robotics|tts)/.test(model)) {
        return getMaxOutputTokens(model);
    }
    // Preserve the older option limits outside the current family audit.
    if (model.includes('thinking')) return 65_535;
    if (model.includes('ultra') || model.includes('vision')) return 2_048;
    return 8_192;
}

export function getMaxTokensLimitVertexAi(model: string): number | undefined {
    if (model.includes('imagen-')) {
        return 0; // Imagen models do not have a max tokens limit in the same way as text models
    } else if (model.includes('claude')) {
        return getClaudeMaxTokensLimit(model);
    } else if (model.includes('gemini')) {
        return getGeminiMaxTokensLimit(model);
    } else if (
        isVertexMuseModel(model) ||
        isVertexOpenAIResponsesModel(model) ||
        isOpenMaaSChatModel(model) ||
        isVertexMistralResource(model)
    ) {
        return resolveModelProfile(model, Providers.vertexai).max_output_tokens;
    }
    return 8192; // Default fallback limit
}
