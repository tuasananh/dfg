"""CLI entrypoint for Deep Frame Generation (dfg)."""

from __future__ import annotations

import typer

from dfg import __version__
from dfg.mcp_server import main as run_mcp_server

app = typer.Typer(
    name="dfg",
    help="Deep Frame Generation (dfg): 4x slow-motion VFI across FLAVR, IFNet, and EMA-VFI.",
    no_args_is_help=True,
)


@app.callback()
def main_callback() -> None:
    """Deep Frame Generation (dfg) command group."""


@app.command()
def version() -> None:
    """Print dfg package version."""
    typer.echo(f"dfg {__version__}")


@app.command()
def mcp() -> None:
    """Run the dfg-lab MCP server over stdio."""
    run_mcp_server()
