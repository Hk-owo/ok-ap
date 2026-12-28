"""Private stdio MCP peer. Only the active queue task consumes this encounter's requests."""

import json
import sys
import time
from pathlib import Path
from typing import Literal
from uuid import uuid4

PlayAction = Literal[
    "look",
    "face",
    "move",
    "turn",
    "turn_to",
    "land",
    "mount",
    "switch",
    "aim",
    "aim_at",
    "approach_and_catch",
    "exit",
    "dismiss",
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
        instructions="Star Link capture only. Every lock fires automatically, including while you think. Aim at attackers too. Never fight or attack, including through Python. Use get_skill if hunt instructions are missing. All game calls are serialized on its executor.",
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
        """Field/map marker, then the colorful three-star Flash talent on the result page. original=True for transparent PNGs."""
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
        """Star Link only, no combat. Inspect project sources and script custom observations here when
        play is insufficient. Persistent Python namespace with self=task, get_task, project, workspace,
        observe and play. Returns stdout, last expression and up to four images via show_image or frames."""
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
        track: list[int] | None = None,
        keep: bool = False,
        frames: int | None = None,
        move_ms: int | None = None,
        slot: int | None = None,
    ):
        """Aim and inspect results. The host automatically fires on ANY Star Link ring throughout
        the session, even during screenshots and model waits. Aim at attacking Kibo too. No combat.
        aim opens Star Link. On the latest full image, turn_to(x,y) centres a point and aim_at(x,y)
        aligns on a body in Star Link. Optional track=[x,y] selects a detail moving with the body.
        approach_and_catch(x,y,track,move_ms=800) also approaches if needed. Any lock stops movement.
        Outside Star Link, switch(slot=1..3) to a living party member to refresh delayed markers.
        If the game replaces a fallen character, continue hunting with the survivor.
        Pixels start at the top left. Override image_size=[width,height] for a resized full image.
        Other actions: look, face, move, turn, land, mount, exit, dismiss.
        For look or move only, set frames=2..4 to compare motion over ms in one call. Images are oldest
        first with frame_times_ms. Only the last image matches now and can be used for coordinates.
        Inspect the returned panel. dismiss(keep=True) saves a fresh panel before closing it.
        Ordinary catches usually only show a left-side notice. Never report one as special.
        """
        params: dict[str, object] = {"action": action}
        if frames is not None:
            params["frames"] = frames
        if move_ms is not None:
            params["move_ms"] = move_ms
        if action == "face":
            params["bearing"] = bearing
        elif action == "switch":
            params["slot"] = slot
        elif action == "turn":
            params["dx"] = dx
            params["dy"] = dy
        elif action in ("turn_to", "aim_at", "approach_and_catch"):
            params.update(x=x, y=y, image_size=image_size, track=track)
        elif action == "move":
            params["keys"] = keys or []
            params["ms"] = 300 if ms is None else ms
        elif action == "look" and ms is not None:
            params["ms"] = ms
        elif action == "dismiss" and keep:
            params["keep"] = True
        return call("play", **params)

    @mcp.tool(structured_output=False)
    def report_capture(report: str):
        """End this encounter immediately. Describe the newly caught special Kibo and what you saw. Return to the field first."""
        return call("report_capture", report=report)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
