# multi_agents

A Google ADK-based multi-agent project for experimenting with stateful agents, skill toolsets, MCP integration, and streaming/audio-capable agents.

## Repository structure

- `agent_gemini/` - Gemini-based agent experiments
- `agent_gpt/` - GPT-based agent experiments
- `agent_root/` - Root agent examples
- `agent_root_stateful/` - Stateful weather agent with skill support and A2A export
- `agent_streaming/` - Streaming response agent with audio configuration
- `mcp_server/` - MCP tool server and test client
- `sub_agents.py` - Shared sub-agent definitions used by the root agent

## Setup

1. Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Recommended workflow

- Open the repository in VS Code.
- Inspect the main agent script in `agent_root_stateful/agent.py`.
- Run the MCP test server from `mcp_server/test_server.py` if you need remote tool integration.

## Git

This repository ignores common Python artifacts such as:

- `.venv/`
- `__pycache__/`
- `.env`
- `output/`
- `.adk/`

Those entries are configured in `.gitignore`.

## Notes

- `requirements.txt` is generated from the current virtual environment.
- The project is intended for experimentation and may require changes to model IDs, environment variables, or ADK settings depending on your local setup.
