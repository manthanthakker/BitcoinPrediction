# One-command local Finthesis demo

From the repository root, on Python 3.11+:

```bash
python setup_demo.py
```

The launcher creates an isolated, pip-free base virtual environment under the
already ignored `.cache/finthesis-demo/` directory, starts the demo on numeric
loopback `http://127.0.0.1:8765`, and attempts to open the URL in your browser.
If the port is busy, use `--port 0` to pick a free one. For terminals, CI or
remote machines, `--no-browser` prints the URL without opening anything.

The UI runs the existing Finthesis backtest and forecast quickstarts with
fixed synthetic inputs and opens their real read-only diagnostics. The
catalog lists real registered component metadata. Each run has its own local
workspace; one job at a time and at most 12 jobs per server session. The
interface does not accept an arbitrary config, shell command, data upload or
provider credential. It is not a production server, general-purpose API, or
OS sandbox against other processes running as your user. Use trusted checkouts
and a trusted local cache.

## Optional local agent bridge

```bash
python setup_demo.py --with-mcp
```

This explicit flag installs the reviewed `mcp==1.30.0` SDK and its dependencies
into a separate virtual environment if not already present. Installation may
use the package index; to avoid network use, provide a trusted complete local
wheelhouse:

```bash
python setup_demo.py --with-mcp --wheelhouse /path/to/wheelhouse --no-browser
```

The optional button runs the actual deterministic reference MCP stdio client
on a frozen synthetic QQQ-like benchmark. It is a tool integration test, not
an LLM chat, not a historical QQQ backtest, and not a trading signal. The UI
also shows a client configuration for a separate preapproved synthetic MCP
workspace; copy it into your own compatible agent's configuration. Your
agent, model, account and any API credentials are external to Finthesis. The
demo does not call external LLMs or market-data APIs.

Press Ctrl+C in the launcher terminal to stop the local lab. Generated outputs
remain in the ignored local cache. Do not publish local workspaces. For further
research, use the framework's public SDK/CLI/MCP contracts and data-rights
review rather than expanding the demo server's allowlist.
