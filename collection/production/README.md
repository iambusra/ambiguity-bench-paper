# Production collection

This is an audited source snapshot of the original browser recorder and Express/Postgres backend. It retains both requested readings, contextual prompts, recording/replay/replacement, randomized presentation, byte-preserving uploads, and separate session/administration records.

## Synthetic preview

Only two newly written synthetic examples are bundled. They are not benchmark items and have no human recordings or validation labels. Preview mode never uploads recordings or reserves assignments.

```sh
cd collection/production
npm start  # no DATABASE_URL: serves the synthetic static preview
# Open http://127.0.0.1:8000/?DEMO=1
npm test
npm run check
```

`npm run demo` always selects the static preview even if a database variable is present. The static preview uses Node's standard library and needs no database or npm installation. The original browser UI loads jsPsych 8.2.3 and plugins from unpkg, so complete browser playback requires network access to that CDN, microphone permission, and localhost or HTTPS. No browser audio session was run during packaging.

## Running a collector with external study materials

Install dependencies with `pnpm install --frozen-lockfile` (or `npm install`). Supply your own reviewed study-item and assignment JSON outside this repository, serve them at suitable URLs, and configure `itemsUrl`, `assignmentsUrl` and `itemsPerParticipant` in `config.js`. Set a dedicated local/deployment `DATABASE_URL`, the matching `ASSIGNMENT_COUNT`, and a recruitment completion code; run `npm start`. Uploads remain disabled until explicitly enabled in `config.js`. The synthetic configuration uses two items and one condition; it is not the historical 280-item assignment plan.

The source retains historical Prolific query parameters and database field names for compatibility. Those names describe an earlier deployment, while the paper reports RentAHuman recruitment. Recruitment, compensation, and approval are external to this app. Configure completion behavior for the actual platform before a new study; the package does not claim a RentAHuman API integration.

`server.js` initializes its own PostgreSQL tables. `scripts/backup-railway.mjs` reads the configured database into a new external backup folder; `scripts/import-osf.mjs` imports an external historical OSF export. These administrative tools are included as code and were not executed. Keep database outputs, participant identifiers, withdrawal codes, recordings and study metadata outside Git. The source snapshot and intentional packaging edits are recorded in `../../preparation/source_snapshot.json`.
