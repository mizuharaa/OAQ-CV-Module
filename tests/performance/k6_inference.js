import http from "k6/http";
import { check } from "k6";
import { Trend } from "k6/metrics";

const baseUrl = __ENV.BASE_URL || "http://127.0.0.1:8000";
const imagePath = __ENV.IMAGE_PATH;

if (!imagePath) {
  throw new Error("Set IMAGE_PATH to a raw OAQ JPEG/PNG containing all four ArUco markers");
}

const image = open(imagePath, "b");
const pipelineTotal = new Trend("pipeline_total_ms", true);
const modelDetection = new Trend("model_detection_ms", true);

export const options = {
  scenarios: {
    latency: {
      executor: "constant-vus",
      vus: Number(__ENV.VUS || 1),
      duration: __ENV.DURATION || "30s",
    },
  },
  thresholds: {
    http_req_failed: ["rate<0.01"],
    http_req_duration: ["p(95)<300"],
    pipeline_total_ms: ["p(95)<250"],
  },
};

export function setup() {
  const response = http.get(`${baseUrl}/health`);
  check(response, { "service is ready": (result) => result.status === 200 });
}

export default function () {
  const response = http.post(`${baseUrl}/v1/board-state`, image, {
    headers: {
      "Content-Type": "application/octet-stream",
      "X-Image-ID": "k6-latency-sample",
    },
  });
  const valid = check(response, {
    "inference returned 200": (result) => result.status === 200,
    "state is explicit": (result) => {
      if (result.status !== 200) return false;
      const status = result.json("status");
      return status === "ok" || status === "uncertain";
    },
  });
  if (valid) {
    pipelineTotal.add(response.json("latency_ms.total"));
    modelDetection.add(response.json("latency_ms.detection"));
  }
}
