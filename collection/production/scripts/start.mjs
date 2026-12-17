// Plain npm start is a non-uploading synthetic preview unless a database is explicit.
if (process.env.DATABASE_URL) {
  await import('../server.js');
} else {
  await import('./serve-demo.mjs');
}
