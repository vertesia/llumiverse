import type { z } from 'zod';
import {
    BEDROCK_ERGO_EFFORT_LEVELS,
    getBedrockGlmEffortLevels,
    getBedrockModelKnowledge,
    getBedrockServiceTiers,
    isBedrockErgoModel,
} from '../capability/bedrock-models.js';
import { isMistralLargeGte } from '../capability/mistral.js';
import type {
    BedrockAI21OptionsSchema,
    BedrockClaudeOptionsSchema,
    BedrockCohereCommandOptionsSchema,
    BedrockConverseOptionsSchema,
    BedrockGptOssOptionsSchema,
    BedrockMistralOptionsSchema,
    BedrockNovaOptionsSchema,
    BedrockPalmyraOptionsSchema,
    NovaCanvasOptionsSchema,
    TwelvelabsPegasusOptionsSchema,
} from '../schemas/model-options.js';
import { type ModelOptionInfoItem, type ModelOptions, type ModelOptionsInfo, OptionType } from '../types.js';
import { getBedrockMantleOptions } from './bedrock_mantle.js';
import {
    buildClaudeCacheOptions,
    buildClaudeCacheTtlOptions,
    buildClaudeEffortOptions,
    buildClaudeIncludeThoughtsOption,
    buildClaudeThinkingBudgetOption,
    buildClaudeThinkingModeOption,
    buildNativeCompactionOption,
    getClaudeMaxTokensLimit,
} from './shared-parsing.js';
import {
    getGrokReasoningEffortLevels,
    hasSamplingParameterRestriction,
    isOpenAIGptVersionGTE,
    isPegasus15OrLater,
    supportsNovaReasoning,
} from './version-parsing.js';

// The option shapes are DERIVED, not declared. Each schema in `../schemas/model-options.js` is the
// single definition of its option set: it is what the OpenAPI document publishes, what AJV enforces,
// and — through `z.infer` below — what TypeScript sees. There is nothing here to keep in step with
// anything, because there is only one statement of the shape.
//
// The OpenAPI scanner short-circuits these aliases to the component of the same name rather than
// trying to expand `z.infer`, which it cannot do. That is why the alias name, the schema variable
// and the published component id must all agree; generation fails loudly if they do not.
export type NovaCanvasOptions = z.infer<typeof NovaCanvasOptionsSchema>;
export type BedrockConverseOptions = z.infer<typeof BedrockConverseOptionsSchema>;
export type BedrockNovaOptions = z.infer<typeof BedrockNovaOptionsSchema>;
export type BedrockMistralOptions = z.infer<typeof BedrockMistralOptionsSchema>;
export type BedrockAI21Options = z.infer<typeof BedrockAI21OptionsSchema>;
export type BedrockCohereCommandOptions = z.infer<typeof BedrockCohereCommandOptionsSchema>;
export type BedrockClaudeOptions = z.infer<typeof BedrockClaudeOptionsSchema>;
export type BedrockPalmyraOptions = z.infer<typeof BedrockPalmyraOptionsSchema>;
export type BedrockGptOssOptions = z.infer<typeof BedrockGptOssOptionsSchema>;
export type TwelvelabsPegasusOptions = z.infer<typeof TwelvelabsPegasusOptionsSchema>;

/**
 * The shared Converse shape, re-expressed over the schema-derived type so it states nothing of its
 * own. Kept because it is a published `@llumiverse/common` export, and because it still says the
 * true thing: the five plain Converse option sets differ only in their discriminator.
 */
export type BaseConverseOptions<TOptionId extends string = string> = Omit<BedrockConverseOptions, '_option_id'> & {
    _option_id: TOptionId;
};

/**
 * Union type of all Bedrock options
 *
 * @discriminator _option_id
 */
export type BedrockOptions =
    | NovaCanvasOptions
    | BedrockConverseOptions
    | BedrockNovaOptions
    | BedrockMistralOptions
    | BedrockAI21Options
    | BedrockCohereCommandOptions
    | BedrockClaudeOptions
    | BedrockPalmyraOptions
    | BedrockGptOssOptions
    | TwelvelabsPegasusOptions;

const SERVICE_TIER_OPTIONS = { Default: 'default', Flex: 'flex', Priority: 'priority', Reserved: 'reserved' } as const;

export function getMaxTokensLimitBedrock(model: string): number | undefined {
    const documentedLimit = getBedrockModelKnowledge(model).max_output_tokens;
    if (documentedLimit) {
        return documentedLimit;
    }

    // Claude models — delegate to shared limit logic (128K for 3.7 and Opus 4.7+)
    if (model.includes('claude')) {
        return getClaudeMaxTokensLimit(model);
    }
    // Amazon models
    else if (model.includes('amazon')) {
        if (model.includes('titan')) {
            if (model.includes('lite')) {
                return 4096;
            } else if (model.includes('express')) {
                return 8192;
            } else if (model.includes('premier')) {
                return 3072;
            }
        } else if (model.includes('nova')) {
            return 10000;
        }
    }
    // Mistral models
    else if (model.includes('mistral')) {
        // Mistral Large 4+ publishes no output limit, so do not cap it with the legacy family default.
        if (isMistralLargeGte(model, 4)) return undefined;
        if (model.includes('8x7b')) {
            return 4096;
        }
        if (model.includes('pixtral-large')) {
            return 4096;
        }
        return 8192;
    }
    // AI21 models
    else if (model.includes('ai21')) {
        if (model.includes('j2')) {
            if (model.includes('large') || model.includes('mid') || model.includes('ultra')) {
                return 8191;
            }
            return 2048;
        }
        if (model.includes('jamba')) {
            return 4096;
        }
    }
    // Cohere models
    else if (model.includes('cohere.command')) {
        if (model.includes('command-a')) {
            return 8000;
        }
        return 4096;
    }
    // Meta models
    else if (model.includes('llama')) {
        if (model.includes('3-70b') || model.includes('3-8b')) {
            return 2048;
        }
        return 8192;
    }
    //Writer models
    else if (model.includes('writer')) {
        if (model.includes('palmyra-x5')) {
            return 8192;
        } else if (model.includes('palmyra-x4')) {
            return 8192;
        }
    }
    // OpenAI gpt-oss models
    if (model.includes('gpt-oss')) return 16_384;
    // TwelveLabs models
    else if (model.includes('twelvelabs')) {
        if (model.includes('pegasus')) {
            return 4096; // Max output tokens for Pegasus
        }
        // Marengo is an embedding model, doesn't generate text
        return undefined;
    }

    // Default fallback
    return undefined;
}

export function getBedrockOptions(model: string, option?: ModelOptions, baseModelId?: string): ModelOptionsInfo {
    if (isOpenAIGptVersionGTE(model, 5, 0)) {
        // Closed-weight GPT models use the same reasoning controls across Bedrock transports.
        const options = getBedrockMantleOptions(model);
        return {
            _option_id: 'bedrock-converse',
            options: options.options.filter((item) => item.name !== 'image_detail'),
        };
    }
    if (model.includes('canvas')) {
        const taskTypeList: ModelOptionInfoItem = {
            name: 'taskType',
            type: OptionType.enum,
            enum: {
                'Text-To-Image': 'TEXT_IMAGE',
                'Text-To-Image-with-Image-Conditioning': 'TEXT_IMAGE_WITH_IMAGE_CONDITIONING',
                'Color-Guided-Generation': 'COLOR_GUIDED_GENERATION',
                'Image-Variation': 'IMAGE_VARIATION',
                Inpainting: 'INPAINTING',
                Outpainting: 'OUTPAINTING',
                'Background-Removal': 'BACKGROUND_REMOVAL',
            },
            default: 'TEXT_IMAGE',
            description: 'The type of task to perform',
            refresh: true,
        };

        let otherOptions: ModelOptionInfoItem[] = [
            {
                name: 'width',
                type: OptionType.numeric,
                min: 320,
                max: 4096,
                default: 512,
                step: 16,
                integer: true,
                description: 'The width of the generated image',
            },
            {
                name: 'height',
                type: OptionType.numeric,
                min: 320,
                max: 4096,
                default: 512,
                step: 16,
                integer: true,
                description: 'The height of the generated image',
            },
            {
                name: 'quality',
                type: OptionType.enum,
                enum: { standard: 'standard', premium: 'premium' },
                default: 'standard',
                description: 'The quality of the generated image',
            },
            {
                name: 'cfgScale',
                type: OptionType.numeric,
                min: 1.1,
                max: 10.0,
                default: 6.5,
                step: 0.1,
                integer: false,
                description: 'The scale of the generated image',
            },
            {
                name: 'seed',
                type: OptionType.numeric,
                min: 0,
                max: 858993459,
                default: 12,
                integer: true,
                description: 'The seed of the generated image',
            },
            {
                name: 'numberOfImages',
                type: OptionType.numeric,
                min: 1,
                max: 5,
                default: 1,
                integer: true,
                description: 'The number of images to generate',
            },
        ];

        let dependentOptions: ModelOptionInfoItem[] = [];

        switch ((option as NovaCanvasOptions)?.taskType ?? 'TEXT_IMAGE') {
            case 'TEXT_IMAGE_WITH_IMAGE_CONDITIONING':
                dependentOptions.push(
                    {
                        name: 'controlMode',
                        type: OptionType.enum,
                        enum: { CANNY_EDGE: 'CANNY_EDGE', SEGMENTATION: 'SEGMENTATION' },
                        default: 'CANNY_EDGE',
                        description: 'The control mode of the generated image',
                    },
                    {
                        name: 'controlStrength',
                        type: OptionType.numeric,
                        min: 0,
                        max: 1,
                        default: 0.7,
                        description: 'The control strength of the generated image',
                    },
                );
                break;
            case 'COLOR_GUIDED_GENERATION':
                dependentOptions.push({
                    name: 'colors',
                    type: OptionType.string_list,
                    value: [],
                    description: 'Hexadecimal color values to guide generation',
                });
                break;
            case 'IMAGE_VARIATION':
                dependentOptions.push({
                    name: 'similarityStrength',
                    type: OptionType.numeric,
                    min: 0.2,
                    max: 1,
                    default: 0.7,
                    description: 'The similarity strength of the generated image',
                });
                break;
            case 'INPAINTING':
                //No changes
                break;
            case 'OUTPAINTING':
                dependentOptions.push({
                    name: 'outPaintingMode',
                    type: OptionType.enum,
                    enum: { DEFAULT: 'DEFAULT', PRECISE: 'PRECISE' },
                    default: 'DEFAULT',
                    description: 'The outpainting mode of the generated image',
                });
                break;
            case 'BACKGROUND_REMOVAL':
                dependentOptions = [];
                otherOptions = [];
                break;
        }

        return {
            _option_id: 'bedrock-nova-canvas',
            options: [taskTypeList, ...otherOptions, ...dependentOptions],
        };
    } else {
        const max_tokens_limit = getMaxTokensLimitBedrock(model);
        const serviceTiers = getBedrockServiceTiers(model, baseModelId);
        //Not canvas, i.e normal AWS bedrock converse
        // Opus 4.7+ models no longer support temperature, top_p, top_k (returns 400 error)
        // Opus 4.6 and Sonnet 4.6 still support these parameters
        const hasSamplingRestriction = hasSamplingParameterRestriction(model);
        const baseConverseOptions: ModelOptionInfoItem[] = [
            {
                name: 'max_tokens',
                type: OptionType.numeric,
                min: 1,
                max: max_tokens_limit,
                integer: true,
                step: 200,
                description: 'The maximum number of tokens to generate',
            },
            {
                name: 'service_tier',
                type: OptionType.enum,
                enum: Object.fromEntries(
                    Object.entries(SERVICE_TIER_OPTIONS).filter(([, tier]) => serviceTiers?.includes(tier) ?? true),
                ),
                default: 'default',
                description: serviceTiers
                    ? 'Select the Amazon Bedrock processing tier for this request.'
                    : 'Select a tier supported by the backing model. Bedrock validates the tier when you run the request.',
            },
        ];

        // Opus 4.7+ models don't support temperature, top_p
        if (!hasSamplingRestriction) {
            baseConverseOptions.push({
                name: 'temperature',
                type: OptionType.numeric,
                min: 0.0,
                step: 0.1,
                description: 'A higher temperature biases toward less likely tokens, making the model more creative',
            });
            baseConverseOptions.push({
                name: 'top_p',
                type: OptionType.numeric,
                min: 0,
                max: 1,
                step: 0.1,
                description: 'Limits token sampling to the cumulative probability of the top p tokens',
            });
        }

        baseConverseOptions.push({
            name: 'stop_sequence',
            type: OptionType.string_list,
            value: [],
            description: 'The generation will halt if one of the stop sequences is output',
        });

        const grokEffortLevels = model.includes('xai.grok-') ? getGrokReasoningEffortLevels(model) : undefined;
        if (grokEffortLevels) {
            // Grok reasoning models reject stop sequences, and take effort through the Converse reasoning field.
            // https://docs.x.ai/docs/guides/reasoning
            return {
                _option_id: 'bedrock-converse',
                options: [
                    ...baseConverseOptions.filter((option) => option.name !== 'stop_sequence'),
                    {
                        name: 'effort',
                        type: OptionType.enum,
                        enum: Object.fromEntries(grokEffortLevels.map((value) => [value, value])),
                        description:
                            'The reasoning effort of the model, which affects the quality and speed of the response',
                    },
                ],
            };
        }

        // An application inference profile is an opaque ARN; its backing model, when known, identifies GLM.
        const glmEffortLevels =
            getBedrockGlmEffortLevels(model) ?? (baseModelId ? getBedrockGlmEffortLevels(baseModelId) : undefined);
        if (glmEffortLevels) {
            // GLM takes effort through Converse `additionalModelRequestFields.reasoning_effort`. No default is
            // advertised, so an omitted effort keeps the provider default (`max`).
            return {
                _option_id: 'bedrock-converse',
                options: [
                    ...baseConverseOptions,
                    {
                        name: 'effort',
                        type: OptionType.enum,
                        enum: Object.fromEntries(glmEffortLevels.map((value) => [value, value])),
                        description:
                            'The reasoning effort of the model, which affects the quality and speed of the response',
                    },
                ],
            };
        }

        if (model.includes('claude')) {
            // Opus 4.7+ models don't support top_k
            const claudeConverseOptions: ModelOptionInfoItem[] = hasSamplingRestriction
                ? []
                : [
                      {
                          name: 'top_k',
                          type: OptionType.numeric,
                          min: 1,
                          integer: true,
                          step: 1,
                          description: 'Limits token sampling to the top k tokens',
                      },
                  ];
            return {
                _option_id: 'bedrock-claude',
                options: [
                    ...baseConverseOptions,
                    ...claudeConverseOptions,
                    ...buildClaudeEffortOptions(model),
                    ...buildClaudeThinkingBudgetOption(model),
                    ...buildClaudeThinkingModeOption(model),
                    ...buildClaudeIncludeThoughtsOption(model),
                    ...buildClaudeCacheOptions(),
                    ...buildClaudeCacheTtlOptions((option as BedrockClaudeOptions)?.cache_enabled),
                    ...buildNativeCompactionOption(),
                ],
            };
        } else if (model.includes('amazon')) {
            if (isBedrockErgoModel(model)) {
                // Ergo's Converse rejects temperature, topP and stopSequences, so none of them is offered. No effort
                // default is advertised, so an omitted effort keeps the provider default.
                const ergoUnsupported = new Set(['temperature', 'top_p', 'stop_sequence']);
                return {
                    _option_id: 'bedrock-converse',
                    options: [
                        ...baseConverseOptions.filter((item) => !ergoUnsupported.has(item.name)),
                        {
                            name: 'effort',
                            type: OptionType.enum,
                            enum: Object.fromEntries(BEDROCK_ERGO_EFFORT_LEVELS.map((value) => [value, value])),
                            description:
                                'The reasoning effort of the model, which affects the quality and speed of the response',
                        },
                    ],
                };
            }
            //Titan models also exists but does not support any additional options
            if (model.includes('nova')) {
                const novaConverseOptions: ModelOptionInfoItem[] = [
                    {
                        name: 'top_k',
                        type: OptionType.numeric,
                        min: 1,
                        integer: true,
                        step: 1,
                        description: 'Limits token sampling to the top k tokens',
                    },
                ];
                if (supportsNovaReasoning(model)) {
                    novaConverseOptions.push({
                        name: 'effort',
                        type: OptionType.enum,
                        enum: { None: 'none', Low: 'low', Medium: 'medium', High: 'high' },
                        description: 'Enable extended thinking at the selected effort, or disable it with none.',
                    });
                }
                return {
                    _option_id: 'bedrock-nova',
                    options: [...baseConverseOptions, ...novaConverseOptions],
                };
            }
        } else if (model.includes('mistral')) {
            //7b and 8x7b instruct
            if (model.includes('7b')) {
                const mistralConverseOptions: ModelOptionInfoItem[] = [
                    {
                        name: 'top_k',
                        type: OptionType.numeric,
                        min: 1,
                        integer: true,
                        step: 1,
                        description: 'Limits token sampling to the top k tokens',
                    },
                ];
                return {
                    _option_id: 'bedrock-mistral',
                    options: [...baseConverseOptions, ...mistralConverseOptions],
                };
            }
            //Other models such as Mistral Small, Large and Large 2
            //Support no additional options
        } else if (model.includes('ai21')) {
            const ai21ConverseOptions: ModelOptionInfoItem[] = [
                {
                    name: 'presence_penalty',
                    type: OptionType.numeric,
                    min: -2,
                    max: 2,
                    default: 0,
                    step: 0.1,
                    description: 'A higher presence penalty encourages the model to talk about new topics',
                },
                {
                    name: 'frequency_penalty',
                    type: OptionType.numeric,
                    min: -2,
                    max: 2,
                    default: 0,
                    step: 0.1,
                    description: 'A higher frequency penalty encourages the model to use less common words',
                },
            ];

            return {
                _option_id: 'bedrock-ai21',
                options: [...baseConverseOptions, ...ai21ConverseOptions],
            };
        } else if (model.includes('cohere.command')) {
            const cohereCommandOptions: ModelOptionInfoItem[] = [
                {
                    name: 'top_k',
                    type: OptionType.numeric,
                    min: 1,
                    integer: true,
                    step: 1,
                    description: 'Limits token sampling to the top k tokens',
                },
            ];
            if (model.includes('command-r')) {
                const cohereCommandROptions: ModelOptionInfoItem[] = [
                    {
                        name: 'frequency_penalty',
                        type: OptionType.numeric,
                        min: -2,
                        max: 2,
                        default: 0,
                        step: 0.1,
                        description: 'A higher frequency penalty encourages the model to use less common words',
                    },
                    {
                        name: 'presence_penalty',
                        type: OptionType.numeric,
                        min: -2,
                        max: 2,
                        default: 0,
                        step: 0.1,
                        description: 'A higher presence penalty encourages the model to talk about new topics',
                    },
                ];
                return {
                    _option_id: 'bedrock-cohere-command',
                    options: [...baseConverseOptions, ...cohereCommandOptions, ...cohereCommandROptions],
                };
            }
            return {
                _option_id: 'bedrock-cohere-command',
                options: [...baseConverseOptions, ...cohereCommandOptions],
            };
        } else if (model.includes('writer')) {
            const palmyraConverseOptions: ModelOptionInfoItem[] = [
                {
                    name: 'min_tokens',
                    type: OptionType.numeric,
                    min: 1,
                    max: max_tokens_limit,
                    integer: false,
                    step: 100,
                },
                {
                    name: 'seed',
                    type: OptionType.numeric,
                    integer: true,
                    description: 'Random seed for generation',
                },
                {
                    name: 'frequency_penalty',
                    type: OptionType.numeric,
                    min: -2,
                    max: 2,
                    default: 0,
                    step: 0.1,
                    description: 'A higher frequency penalty encourages the model to use less common words',
                },
                {
                    name: 'presence_penalty',
                    type: OptionType.numeric,
                    min: -2,
                    max: 2,
                    default: 0,
                    step: 0.1,
                    description: 'A higher presence penalty encourages the model to talk about new topics',
                },
            ];
            return {
                _option_id: 'bedrock-palmyra',
                options: [...baseConverseOptions, ...palmyraConverseOptions],
            };
        } else if (model.includes('gpt-oss')) {
            const gptOssOptions: ModelOptionInfoItem[] = [
                {
                    name: 'reasoning_effort',
                    type: OptionType.enum,
                    enum: {
                        low: 'low',
                        medium: 'medium',
                        high: 'high',
                    },
                    default: 'medium',
                    description:
                        'The reasoning effort of the model, which affects the quality and speed of the response',
                },
            ];

            const baseConverseOptionsNoStop: ModelOptionInfoItem[] = [...baseConverseOptions];
            // Remove stop_sequence for gpt-oss
            baseConverseOptionsNoStop.splice(
                baseConverseOptionsNoStop.findIndex((o) => o.name === 'stop_sequence'),
                1,
            );
            return {
                _option_id: 'bedrock-gpt-oss',
                options: [...baseConverseOptionsNoStop, ...gptOssOptions],
            };
        } else if (model.includes('twelvelabs')) {
            if (model.includes('pegasus')) {
                // Pegasus offers only the Standard tier, so no service tier choice is listed.
                const pegasusOptions: ModelOptionInfoItem[] = [
                    {
                        name: 'temperature',
                        type: OptionType.numeric,
                        min: 0.0,
                        max: 1.0,
                        default: 0.2,
                        step: 0.1,
                        description: 'Controls randomness in the output',
                    },
                    {
                        name: 'max_tokens',
                        type: OptionType.numeric,
                        // Pegasus 1.5 requires at least 512 output tokens.
                        min: isPegasus15OrLater(model) ? 512 : 1,
                        max: getMaxTokensLimitBedrock(model),
                        integer: true,
                        step: 100,
                        description: 'The maximum number of tokens to generate',
                    },
                ];
                return {
                    _option_id: 'bedrock-twelvelabs-pegasus',
                    options: pegasusOptions,
                };
            }
        }

        //Fallback to converse standard.
        return {
            _option_id: 'bedrock-converse',
            options: baseConverseOptions,
        };
    }
}
