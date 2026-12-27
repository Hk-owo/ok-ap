"""Private stdio MCP peer. Only the active queue task consumes this encounter's requests."""

import json
import sys
import time
from pathlib import Path
from typing import Literal
from uuid import uuid4

PlayAction = Literal[
    "look", "face", "move", "turn", "turn_to", "land", "mount", "aim", "aim_at", "exit", "throw", "burst", "dismiss"
]


def request(folder: Path, tool: str, **params):
    # Publish complete files only. A unique call is never replayed on timeout.
    # Prefix with monotonic_ns so concurrent tool calls execute in FIFO order.
    key = f"{time.monotonic_ns():020d}-{uuid4().hex}"
    message = folder / f"{key}.tmp"
    message.write_text(json.dumps({"tool": tool, **params}), encoding="utf8")
    message.replace(folder / f"{key}.request")
    reply = folder / f"{key}.reply"
    # The parent owns the absolute encounter deadline and reaps this stdio peer.
    while folder.is_dir():
        if reply.is_file():
            result = json.loads(reply.read_bytes())
            reply.unlink()
            return result
        time.sleep(0.04)
    raise TimeoutError("Queue stopped or timed out. Do not replay an unverified input.")


def serve(folder):
    from mcp.server import MCPServer
    from mcp.types import CallToolResult, ImageContent, TextContent

    mcp = MCPServer(
        "promilia",
        instructions="Star Link capture only. Never switch cards, fight, attack, or use combat skills, including through Python. Use get_skill if hunt instructions are missing. All game calls are serialized on its executor.",
    )

    def call(tool, **params):
        result = request(folder, tool, **params)
        blocks: list[TextContent | ImageContent] = [TextContent(type="text", text=result["text"])]
        for mime, data in result.get("images", []):
            blocks.append(ImageContent(type="image", mime_type=mime, data=data))
        if result.get("is_error"):
            return CallToolResult(content=blocks, is_error=True)
        return blocks

    @mcp.tool(structured_output=False)
    def get_skill():
        """Read the current hunt instructions, paths and examples."""
        return call("get_skill")

    @mcp.tool(structured_output=False)
    def reference_icons(original: bool = False):
        """Star Color, Flash, Shiny in order. Enlarged opaque PNG previews by default, original=True for native transparent PNGs."""
        return call("reference_icons", original=original)

    @mcp.tool(structured_output=False)
    def list_tasks():
        """List registered task IDs available via get_task(id) in Python."""
        return call("list_tasks")

    @mcp.tool(structured_output=False)
    def screenshot(keep: bool = False):
        """New game frame and field data. Set keep=True to attach this frame to the eventual notification."""
        return call("screenshot", keep=keep)

    @mcp.tool(structured_output=False)
    def run_code(source: str):
        """Star Link only, no combat. Execute Python in a persistent namespace with self=task, get_task, workspace and play. Returns stdout, last expression and optional show_image(crop)."""
        return call("run_code", source=source)

    @mcp.tool(structured_output=False)
    def run_file(path: str):
        """Run a trusted Python file for Star Link only. No combat. Relative paths start at the persistent workspace. Same namespace as run_code."""
        return call("run_file", path=path)

    @mcp.tool(structured_output=False)
    def play(
        action: PlayAction,
        bearing: int = 0,
        dx: int = 0,
        dy: int = 0,
        keys: list[str] | None = None,
        ms: int | None = None,
        x: int | None = None,
        y: int | None = None,
        image_size: list[int] | None = None,
        burst_ms: int | None = None,
    ):
        """Star Link only. Never fight or change cards. turn_to(x,y) turns without throwing.
        After aim, use aim_at(x,y,burst_ms=3000) on the Kibo's body to turn and throw on a verified ring.
        Pixels start at the top left of the latest full image. Override image_size=[width,height] for a resized image.
        Other actions: look, face, move, turn, land, mount, aim, exit, throw, burst(ms=3000), dismiss.
        Ordinary catches usually only show a left-side notice. Never report one as special.
        """
        params: dict[str, object] = {"action": action}
        if action == "face":
            params["bearing"] = bearing
        elif action == "turn":
            params["dx"] = dx
            params["dy"] = dy
        elif action in ("turn_to", "aim_at"):
            params.update(x=x, y=y, image_size=image_size)
            if action == "aim_at":
                params.update(ms=ms, burst_ms=burst_ms)
        elif action == "move":
            params["keys"] = keys or []
            params["ms"] = 300 if ms is None else ms
        elif action == "burst":
            params["ms"] = 3000 if ms is None else ms
        elif action == "look" and ms is not None:
            params["ms"] = ms
        return call("play", **params)

    @mcp.tool(structured_output=False)
    def report_capture(report: str):
        """End this encounter immediately. Describe the newly caught special Kibo and what you saw. Return to the field first."""
        return call("report_capture", report=report)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
