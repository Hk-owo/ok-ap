"""Model discovery never issues a user message. Only Session.prompt starts a turn."""

import re
from time import monotonic

from src.super_queue.shiny_agent.process import AgentConfig, launch

_MCP_TOOL_RE = re.compile(
    r"\b(get_skill|reference_icons|screenshot|list_tasks|run_code|run_file|play|report_capture)\b"
)
_ACP_TOOL_RE = re.compile(
    r"^(?:read|ls|write|edit|multiedit|glob|grep|bash|bashoutput|killshell|powershell|shell|terminal|run_command)\b"
)


def arguments(config, *, probe=False):
    name = config.harness
    if name == "codex":
        return ["app-server"]
    if name == "dsh":
        return ["--profile", "acp"]
    if name == "opencode":
        return ["acp"]
    if name == "agy":
        return ["acp", "--disable-telemetry"]
    if name == "codebuddy":
        return ["--acp", "--strict-mcp-config", "--no-session-persistence", "--permission-mode", "default"]
    args = [
        "-p",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--no-session-persistence",
    ]
    if probe:
        return [*args, "--tools", ""]
    args += [
        "--mcp-config",
        "mcp.json",
        "--allowedTools",
        "mcp__promilia,WebSearch,WebFetch,Read,Write,Edit,Glob,Grep,Bash,PowerShell",
        "--permission-mode",
        "dontAsk",
    ]
    if config.model and config.model != "default":
        args += ["--model", config.model]
    if config.effort:
        args += ["--effort", config.effort]
    return args


def _values(options):
    for item in options:
        if "options" in item:
            yield from _values(item["options"])
        else:
            yield item["value"]


class Session:
    def __init__(self, io, config: AgentConfig):
        self.io, self.config = io, config
        self.serial = 0
        self.images = True
        self.thread = ""
        self.session = ""
        self.chunks = []

    def _read(self):
        message = self.io.read()
        if "method" in message and "id" in message:
            if message["method"] == "session/request_permission":
                params = message["params"]
                tool_call = params["toolCall"]
                meta = tool_call.get("_meta")
                tool_name = meta.get("codebuddy.ai/toolName", "") if isinstance(meta, dict) else ""
                if not isinstance(tool_name, str):
                    tool_name = ""
                title = (tool_call.get("title") or tool_name).lower()
                kind = tool_call.get("kind")
                allow = next((o for o in params["options"] if o["kind"] == "allow_once"), None)
                outcome = {"outcome": "cancelled"}
                if (
                    allow
                    and self.session
                    and params["sessionId"] == self.session
                    and (
                        kind in ("fetch", "read", "search", "edit", "execute")
                        or _ACP_TOOL_RE.match(title) is not None
                        or _MCP_TOOL_RE.search(title) is not None
                        or any(k in title for k in ("promilia", "webfetch", "websearch"))
                    )
                ):
                    outcome = {"outcome": "selected", "optionId": allow["optionId"]}
                self.io.send({"jsonrpc": "2.0", "id": message["id"], "result": {"outcome": outcome}})
                return message
            self.io.send({"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": "Unavailable"}})
            return message
        if message.get("method") == "session/update":
            params = message["params"]
            update = params["update"]
            meta = update.get("_meta")
            if (
                params["sessionId"] == self.session
                and update.get("sessionUpdate") == "agent_message_chunk"
                and not (isinstance(meta, dict) and meta.get("codebuddy.ai/isCompactInternal"))
            ):
                content = update.get("content")
                if isinstance(content, dict) and content.get("type") == "text":
                    self.chunks.append(content["text"])
        return message

    def _rpc(self, method, **params):
        self.serial += 1
        self.io.send({"jsonrpc": "2.0", "id": self.serial, "method": method, "params": params})
        while True:
            message = self._read()
            if "method" not in message and message.get("id") == self.serial:
                if "error" in message:
                    raise RuntimeError(f"Agent rejected {method}")
                return message["result"]

    def initialize(self, *, probe=False):
        config = self.config
        if config.harness == "claude":
            self.io.send({"type": "control_request", "request_id": "init", "request": {"subtype": "initialize"}})
            while True:
                msg = self.io.read()
                if msg.get("type") == "control_response" and msg["response"]["request_id"] == "init":
                    models = msg["response"]["response"]["models"]
                    return {m["value"]: m.get("supportedEffortLevels") or [] for m in models}
        if config.harness == "codex":
            self._rpc("initialize", clientInfo={"name": "ok_ap", "title": "OK-AP", "version": "1.0"})
            self.io.send({"method": "initialized"})
            if probe:
                models = {}
                cursor = None
                while True:
                    result = self._rpc("model/list", cursor=cursor)
                    for model in result["data"]:
                        models[model["model"]] = [v["reasoningEffort"] for v in model["supportedReasoningEfforts"]]
                    cursor = result.get("nextCursor")
                    if not cursor:
                        return models
            result = self._rpc(
                "thread/start",
                cwd=str(self.io.directory),
                ephemeral=True,
                sandbox="workspace-write",
                approvalPolicy="never",
                model=config.model or None,
                config={
                    "mcp_servers": {"promilia": self.io.server},
                    "web_search": "live",
                    "sandbox_workspace_write": {"network_access": True},
                },
            )
            self.thread = result["thread"]["id"]
            return {}
        init = self._rpc("initialize", protocolVersion=1, clientCapabilities={})
        self.images = init["agentCapabilities"].get("promptCapabilities", {}).get("image", True)
        servers = [] if probe else [{"name": "promilia", **self.io.server, "env": []}]
        state = self._rpc("session/new", cwd=str(self.io.directory), mcpServers=servers)
        self.session = state["sessionId"]
        options = state.get("configOptions", [])
        model = next((x for x in options if x["id"] == "model"), None)
        if model:
            catalog = dict.fromkeys(_values(model["options"]))
        else:
            catalog = dict.fromkeys(m["modelId"] for m in state.get("models", {}).get("availableModels", []))
        selected = config.model or (model["currentValue"] if model else state.get("models", {}).get("currentModelId"))
        if config.model and selected not in catalog:
            if not probe:
                raise ValueError("Unknown model")
            selected = model["currentValue"] if model else None
        if selected and model and selected != model["currentValue"]:
            options = self._set(model["id"], selected)
        elif selected and not model and selected in catalog:
            self._rpc("session/set_model", sessionId=self.session, modelId=selected)
        effort = next(
            (x for x in options if x["id"] in ("reasoning_effort", "effort") or x.get("category") == "thought_level"),
            None,
        )
        if selected:
            catalog[selected] = list(_values(effort["options"])) if effort else []
        if config.effort and not probe:
            if not effort or config.effort not in (catalog.get(selected) or []):
                raise ValueError("Unknown effort")
            self._set(effort["id"], config.effort)
        return catalog

    def _set(self, key, value):
        return self._rpc("session/set_config_option", sessionId=self.session, configId=key, value=value)[
            "configOptions"
        ]

    def prompt(self, prompt, images=()):
        name = self.config.harness
        content = [{"type": "text", "text": prompt}]
        if self.images:
            for mime, data in images:
                if name == "claude":
                    content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
                elif name == "codex":
                    content.append({"type": "image", "url": f"data:{mime};base64,{data}"})
                else:
                    content.append({"type": "image", "mimeType": mime, "data": data})
        if name == "claude":
            self.io.send(
                {
                    "type": "user",
                    "message": {"role": "user", "content": content},
                    "parent_tool_use_id": None,
                    "session_id": "",
                }
            )
            while True:
                msg = self.io.read()
                if msg["type"] == "result":
                    if msg.get("is_error") or msg["subtype"] != "success":
                        raise RuntimeError("Claude turn failed")
                    return msg["result"]
                if msg["type"] == "control_request":
                    raise RuntimeError("Unexpected Claude request")
        if name == "codex":
            turn = self._rpc("turn/start", threadId=self.thread, input=content, effort=self.config.effort or None)[
                "turn"
            ]["id"]
            reply = ""
            while True:
                msg = self._read()
                params = msg.get("params", {})
                if params.get("threadId") != self.thread:
                    continue
                if (
                    msg["method"] == "item/completed"
                    and params["turnId"] == turn
                    and params["item"]["type"] == "agentMessage"
                ):
                    reply = params["item"]["text"]
                if msg["method"] == "turn/completed" and params["turn"]["id"] == turn:
                    if params["turn"]["status"] != "completed":
                        raise RuntimeError("Codex turn failed")
                    return reply
        self.chunks.clear()
        result = self._rpc("session/prompt", sessionId=self.session, prompt=content)
        if result["stopReason"] != "end_turn":
            raise RuntimeError("ACP turn incomplete")
        return "".join(self.chunks)


def catalog(config: AgentConfig):
    with launch(config, arguments(config, probe=True), deadline=monotonic() + 25) as io:
        result = Session(io, config).initialize(probe=True)
        if not result or not any(v is not None for v in result.values()):
            raise ValueError("No models available")
        return result
