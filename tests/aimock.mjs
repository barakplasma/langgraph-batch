import { LLMock } from "@copilotkit/aimock";

// Match AIMock's built-in batch text for the interactive parity baseline.
const mock = new LLMock({ port: Number(process.argv[2] ?? 0) });
mock.onMessage("interactive-only", { content: "interactive-only" });
mock.onMessage(/.*/, { content: "Mock batch completion" });
await mock.start();
console.log(mock.url + "/v1");
