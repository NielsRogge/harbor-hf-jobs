// AutomationBench's API tools as native Pi tools (evals/api/ab_pi.py: `pi -e`), with auto-bench's names, descriptions and
// schemas (AB_PI_TOOLS). Calls go to ab_pi.py's bridge (AB_PI_BRIDGE). The system prompt is the task's (AB_PI_SYSTEM).
// At most AB_PI_MAX_STEPS model responses: the tool calls of the last one are not run and the run ends.
// AB_PI_STRING_ARGS=1 (ab_pi.py: a server whose tool parser JSON-decodes every argument, e.g. vLLM's muse_glimmer): an
// argument the model wrote as text for a parameter whose schema takes a string, but which the parser turned into an
// object, array, number or boolean, goes back to JSON text before Pi validates it, as a schema-aware parser keeps it
// (vLLM's convert_value, llama.cpp). Without it every api_fetch with params or a body fails validation ("expected
// string, got object"), and Pi skips the step budget's hook for calls that fail validation.
import { readFileSync } from "node:fs";

function schemaTypes(s: any): Set<string> {
  const out = new Set<string>();
  if (!s || typeof s !== "object") return out;
  for (const t of Array.isArray(s.type) ? s.type : s.type ? [s.type] : []) out.add(t);
  for (const sub of [...(s.anyOf || []), ...(s.oneOf || [])]) for (const t of schemaTypes(sub)) out.add(t);
  return out;
}

function jsonType(v: any): string {
  if (v === null) return "null";
  if (Array.isArray(v)) return "array";
  if (typeof v === "number") return Number.isInteger(v) ? "integer" : "number";
  return typeof v;
}

// The arguments with string-typed values restored (the same object when nothing changes), and how many were
// (ab_pi.py's string_args is the same rule, to count them).
export function stringArgs(parameters: any, args: any): [any, number] {
  if (!args || typeof args !== "object" || Array.isArray(args)) return [args, 0];
  const props = parameters?.properties || {};
  let out = args, n = 0;
  for (const [k, v] of Object.entries(args)) {
    const allowed = schemaTypes(props[k]);
    if (typeof v === "string" || !allowed.has("string")) continue;
    const t = jsonType(v);
    if (allowed.has(t) || (t === "integer" && allowed.has("number"))) continue;  // a decoded value the schema admits
    if (out === args) out = { ...args };
    out[k] = JSON.stringify(v);
    n++;
  }
  return [out, n];
}

export default function (pi: any) {
  const env = process.env;
  const tools = JSON.parse(readFileSync(env.AB_PI_TOOLS as string, "utf8"));
  const system = readFileSync(env.AB_PI_SYSTEM as string, "utf8");
  const maxSteps = Number(env.AB_PI_MAX_STEPS || 50);
  let steps = Number(env.AB_PI_STEPS_DONE || 0);
  const retype = env.AB_PI_STRING_ARGS === "1";

  pi.on("before_agent_start", async () => ({ systemPrompt: system }));
  pi.on("message_end", async (event: any, ctx: any) => {
    const m = event.message || {};
    if (m.role === "assistant" && m.stopReason !== "error" && m.stopReason !== "aborted") {
      steps++;
      // The budget's last response: its tool calls are not run. Ended here too, as the tool_call hook below does not
      // run for a call that fails validation or names no tool, and the model would go on past the budget.
      if (steps >= maxSteps && (m.content || []).some((c: any) => c?.type === "toolCall")) ctx.abort();
    }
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
      prepareArguments: retype ? (args: any) => stringArgs(t.parameters, args)[0] : undefined,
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
