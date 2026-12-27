// Checks that Renovate accepts this repository, with the version that `ci:renovate` puts on the PATH:
//   1. its configuration is valid;
//   2. it can read every dependency file. One file it cannot parse stops all updates of the repository.
//      For example, pnpm 12 accepts the override "canvas:optional", but Renovate's own parser does not.
// The second step runs on the working tree. It looks up no version and changes nothing.
import { spawnSync } from 'node:child_process';

const validation = spawnSync('renovate-config-validator', ['--strict'], { stdio: 'inherit' });
if (validation.error) throw validation.error;
if (validation.status !== 0) process.exit(validation.status ?? 1);

const extraction = spawnSync('renovate', ['--platform=local', '--dry-run=extract'], {
    encoding: 'utf8',
    env: {
        ...process.env,
        LOG_FORMAT: 'json',
        LOG_LEVEL: 'debug',
        // The local platform cannot clone submodules. Each submodule runs this check in its own repository.
        RENOVATE_FORCE: JSON.stringify({ cloneSubmodules: false }),
    },
    maxBuffer: Number.POSITIVE_INFINITY,
    stdio: ['ignore', 'pipe', 'inherit'],
});
if (extraction.error) throw extraction.error;

const records = extraction.stdout.split('\n').flatMap((line) => {
    try {
        return [JSON.parse(line)];
    } catch {
        return [];
    }
});

// Require proof that the extraction finished: Renovate can also stop before it reads any file.
const total = records.find((record) => record.msg === 'Dependency extraction complete')?.stats?.total;
if (!total?.fileCount) {
    const ERROR_LEVEL = 50;
    for (const { level, msg, err } of records) {
        if (level >= ERROR_LEVEL) console.error(err?.stack ?? err?.message ?? msg);
    }
    console.error('Renovate cannot read the dependency files of this repository, so it would stop updating it.');
    process.exit(1);
}
console.log(`Renovate read ${total.fileCount} dependency files (${total.depCount} dependencies).`);
