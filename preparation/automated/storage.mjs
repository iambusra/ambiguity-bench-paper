import {
  DeleteObjectCommand,
  GetObjectCommand,
  HeadObjectCommand,
  PutObjectCommand,
  S3Client,
} from "@aws-sdk/client-s3";

function booleanValue(value, fallback = false) {
  if (value === undefined || value === "") return fallback;
  return String(value).toLowerCase() === "true";
}

export function loadStorageConfig(environment = process.env) {
  const config = {
    bucket: environment.BUCKET || environment.S3_BUCKET || "",
    accessKeyId: environment.ACCESS_KEY_ID || environment.AWS_ACCESS_KEY_ID || "",
    secretAccessKey: environment.SECRET_ACCESS_KEY || environment.AWS_SECRET_ACCESS_KEY || "",
    region: environment.REGION || environment.AWS_REGION || "auto",
    endpoint: environment.ENDPOINT || environment.S3_ENDPOINT || "https://storage.railway.app",
    forcePathStyle: booleanValue(environment.S3_FORCE_PATH_STYLE, false),
  };
  const missing = [
    ["BUCKET", config.bucket],
    ["ACCESS_KEY_ID", config.accessKeyId],
    ["SECRET_ACCESS_KEY", config.secretAccessKey],
  ].filter(([, value]) => !value).map(([name]) => name);
  if (missing.length) throw new Error(`Railway Bucket configuration is incomplete. Missing: ${missing.join(", ")}`);
  return config;
}

export class StudyStorage {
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

  async putAudio(objectKey, buffer, contentType, metadata) {
    await this.client.send(new PutObjectCommand({
      Bucket: this.bucket,
      Key: objectKey,
      Body: buffer,
      ContentType: contentType,
      Metadata: metadata,
    }));
  }

  async head(objectKey) {
    return this.client.send(new HeadObjectCommand({
      Bucket: this.bucket,
      Key: objectKey,
    }));
  }

  async get(objectKey) {
    const result = await this.client.send(new GetObjectCommand({
      Bucket: this.bucket,
      Key: objectKey,
    }));
    if (!result.Body) throw new Error(`Bucket object has no body: ${objectKey}`);
    return Buffer.from(await result.Body.transformToByteArray());
  }

  async delete(objectKey) {
    await this.client.send(new DeleteObjectCommand({
      Bucket: this.bucket,
      Key: objectKey,
    }));
  }
}
