import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { BedrockMantleDriver } from '../bedrock-mantle/index.js';
import { BedrockDriver } from './index.js';

/**
 * How often the Claude clients look up AWS credentials. The HTTP layer is mocked and the default credential chain
 * reads a local container-credentials endpoint, so no request reaches AWS.
 */

const REQUESTS = 3;
const MODEL = 'anthropic.claude-sonnet-5-5';

const messageResponse = () =>
    new Response(
        JSON.stringify({
            id: 'msg-test',
            type: 'message',
            role: 'assistant',
            model: MODEL,
            content: [{ type: 'text', text: 'ok' }],
            stop_reason: 'end_turn',
            stop_sequence: null,
            usage: { input_tokens: 1, output_tokens: 1 },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } },
    );

const temporaryCredentials = () => ({
    accessKeyId: 'AKIDTEST',
    secretAccessKey: 'secret',
    sessionToken: 'token',
    expiration: new Date(Date.now() + 60 * 60 * 1000),
});

type MessagesClient = {
    messages: { create: (body: object) => Promise<unknown> };
    providerChainResolver: (() => Promise<unknown>) | null;
};

async function sendMessages(client: MessagesClient) {
    for (let i = 0; i < REQUESTS; i++) {
        await client.messages.create({ model: MODEL, max_tokens: 1, messages: [{ role: 'user', content: 'hi' }] });
    }
}

/** Counts the calls to the client's `providerChainResolver`, which the SDK reads at each request. */
function countResolverCalls(client: MessagesClient) {
    const resolver = client.providerChainResolver;
    if (!resolver) {
        throw new Error('expected a providerChainResolver');
    }
    const counted = vi.fn(resolver);
    client.providerChainResolver = counted;
    return counted;
}

function claudeClient(driver: BedrockDriver): MessagesClient {
    return Reflect.get(driver, 'getAnthropicService').call(driver);
}

function mantleClaudeClient(options: ConstructorParameters<typeof BedrockMantleDriver>[0]): MessagesClient {
    return Reflect.get(new BedrockMantleDriver(options), 'anthropicService');
}

describe('AWS credential lookups for Claude on Bedrock', () => {
    let fetch: ReturnType<typeof vi.fn<typeof globalThis.fetch>>;

    beforeEach(() => {
        fetch = vi.fn<typeof globalThis.fetch>(async () => messageResponse());
        // Both drivers inherit getDriverFetch from the shared base driver.
        const baseDriver = Object.getPrototypeOf(BedrockDriver.prototype) as {
            getDriverFetch: () => typeof globalThis.fetch;
        };
        vi.spyOn(baseDriver, 'getDriverFetch').mockReturnValue(fetch);
    });

    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('resolves a configured provider once across requests on the Messages client', async () => {
        const credentials = vi.fn(async () => temporaryCredentials());
        const client = claudeClient(new BedrockDriver({ region: 'us-east-1', credentials }));
        const resolver = countResolverCalls(client);

        await sendMessages(client);

        expect(fetch).toHaveBeenCalledTimes(REQUESTS);
        // The SDK calls the resolver for every request; the AWS SDK client provider it returns caches.
        expect(resolver).toHaveBeenCalledTimes(REQUESTS);
        expect(credentials).toHaveBeenCalledTimes(1);
    });

    describe('with the default credential chain', () => {
        let server: Server;
        let lookups = 0;

        beforeAll(async () => {
            server = createServer((_req, res) => {
                lookups++;
                const credentials = temporaryCredentials();
                res.setHeader('content-type', 'application/json');
                res.end(
                    JSON.stringify({
                        AccessKeyId: credentials.accessKeyId,
                        SecretAccessKey: credentials.secretAccessKey,
                        Token: credentials.sessionToken,
                        Expiration: credentials.expiration.toISOString(),
                    }),
                );
            });
            await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
        });

        afterAll(async () => {
            await new Promise<void>((resolve) => server.close(() => resolve()));
        });

        beforeEach(() => {
            lookups = 0;
            const { port } = server.address() as AddressInfo;
            // Only the container endpoint can supply credentials: no keys, profiles, web identity or IMDS.
            vi.stubEnv('AWS_CONTAINER_CREDENTIALS_FULL_URI', `http://127.0.0.1:${port}/credentials`);
            vi.stubEnv('AWS_CONFIG_FILE', '/nonexistent/aws/config');
            vi.stubEnv('AWS_SHARED_CREDENTIALS_FILE', '/nonexistent/aws/credentials');
            vi.stubEnv('AWS_EC2_METADATA_DISABLED', 'true');
            for (const name of [
                'AWS_ACCESS_KEY_ID',
                'AWS_SECRET_ACCESS_KEY',
                'AWS_SESSION_TOKEN',
                'AWS_PROFILE',
                'AWS_DEFAULT_PROFILE',
                'AWS_ROLE_ARN',
                'AWS_WEB_IDENTITY_TOKEN_FILE',
                'AWS_CONTAINER_CREDENTIALS_RELATIVE_URI',
                'AWS_CONTAINER_AUTHORIZATION_TOKEN',
                'AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE',
                'AWS_BEARER_TOKEN_BEDROCK',
            ]) {
                vi.stubEnv(name, undefined);
            }
        });

        afterEach(() => {
            vi.unstubAllEnvs();
        });

        it('looks credentials up once across requests on the Messages client', async () => {
            const client = claudeClient(new BedrockDriver({ region: 'us-east-1' }));
            const resolver = countResolverCalls(client);

            await sendMessages(client);

            expect(fetch).toHaveBeenCalledTimes(REQUESTS);
            expect(resolver).toHaveBeenCalledTimes(REQUESTS);
            expect(lookups).toBe(1);
        });

        it('looks credentials up once across requests on the Bedrock Mantle Messages client', async () => {
            const client = mantleClaudeClient({ region: 'us-east-1' });
            expect(client.providerChainResolver).toBeNull();

            await sendMessages(client);

            expect(fetch).toHaveBeenCalledTimes(REQUESTS);
            expect(lookups).toBe(1);
        });
    });
});
