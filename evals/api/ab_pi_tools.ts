// AutomationBench's API tools as native Pi tools (evals/api/ab_pi.py: `pi -e`), with auto-bench's names, descriptions and
// schemas (AB_PI_TOOLS). Calls go to ab_pi.py's bridge (AB_PI_BRIDGE). The system prompt is the task's (AB_PI_SYSTEM).
// At most AB_PI_MAX_STEPS model responses: the tool calls of the last one are not run and the run ends.
import { readFileSync } from "node:fs";

export default function (pi: any) {
  const env = process.env;
  const tools = JSON.parse(readFileSync(env.AB_PI_TOOLS as string, "utf8"));
  const system = readFileSync(env.AB_PI_SYSTEM as string, "utf8");
  const maxSteps = Number(env.AB_PI_MAX_STEPS || 50);
  let steps = Number(env.AB_PI_STEPS_DONE || 0);

  pi.on("before_agent_start", async () => ({ systemPrompt: system }));
  pi.on("message_end", async (event: any) => {
    const m = event.message || {};
    if (m.role === "assistant" && m.stopReason !== "error" && m.stopReason !== "aborted") steps++;
  });
  pi.on("tool_call", async (_event: any, ctx: any) => {
    if (steps >= maxSteps) {  // message_end of this response came first: it is response number `steps`
      ctx.abort();
      return { block: true, reason: `step budget of ${maxSteps} model responses used up` };
    }
  });

  for (const t of tools) {
    pi.registerTool({
      name: t.name,
      label: t.name,
      description: t.description,
      parameters: t.parameters,
      async execute(_id: string, params: any, signal: AbortSignal) {
        const res = await fetch(env.AB_PI_BRIDGE as string, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ task: env.AB_PI_TASK, name: t.name, args: params ?? {} }),
          signal,
        });
        const out = await res.json();
        return { content: [{ type: "text", text: String(out.text) }], details: {} };
      },
    });
  }
}
