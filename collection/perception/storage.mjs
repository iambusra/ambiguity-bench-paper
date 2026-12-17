import { GetObjectCommand, S3Client } from "@aws-sdk/client-s3";

function booleanValue(value, fallback = false) {
  if (value === undefined || value === "") return fallback;
  return String(value).toLowerCase() === "true";
}

export function loadSourceStorageConfig(environment = process.env) {
  const config = {
    bucket: environment.SOURCE_BUCKET || "",
    accessKeyId: environment.SOURCE_ACCESS_KEY_ID || "",
    secretAccessKey: environment.SOURCE_SECRET_ACCESS_KEY || "",
    region: environment.SOURCE_REGION || "auto",
    endpoint: environment.SOURCE_ENDPOINT || "https://storage.railway.app",
    forcePathStyle: booleanValue(environment.SOURCE_S3_FORCE_PATH_STYLE, false),
  };
  const missing = [
    ["SOURCE_BUCKET", config.bucket],
    ["SOURCE_ACCESS_KEY_ID", config.accessKeyId],
    ["SOURCE_SECRET_ACCESS_KEY", config.secretAccessKey],
  ].filter(([, value]) => !value).map(([name]) => name);
  if (missing.length) throw new Error(`Source bucket configuration is incomplete. Missing: ${missing.join(", ")}`);
  return config;
}

export class SourceStorage {
  constructor(config) {
    this.bucket = config.bucket;
    this.client = new S3Client({
      endpoint: config.endpoint,
      region: config.region,
      forcePathStyle: config.forcePathStyle,
      credentials: {
        accessKeyId: config.accessKeyId,
        secretAccessKey: config.secretAccessKey,
      },
    });
  }

  async get(objectKey) {
    const result = await this.client.send(new GetObjectCommand({
      Bucket: this.bucket,
      Key: objectKey,
    }));
    if (!result.Body) throw new Error(`Source object has no body: ${objectKey}`);
    return Buffer.from(await result.Body.transformToByteArray());
  }
}
