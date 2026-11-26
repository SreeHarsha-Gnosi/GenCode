# gencode

A terminal coding agent. Open any folder, run `gencode`, and it reads, writes and runs commands in that folder
using either a local **Ollama** model or an **OpenRouter** hosted model.

## Install

```
uv tool install gencode-agent      # or: pipx install gencode-agent / pip install gencode-agent
```

## Use

```
cd my-project
gencode
```

1. Choose a provider: `ollama` or `openrouter`.
2. `ollama`: enter the model name (Ollama must be running locally on `http://localhost:11434`).
   `openrouter`: enter your API key (hidden), then the model name (e.g. `openai/gpt-4o-mini`).
3. Type prompts at `gencode>`. After each task you get the prompt back. Type `exit` to quit.

Provider, key and model are kept only in memory for that terminal session; nothing is saved to disk.
Each new terminal asks again.

## Optional environment variables

- `OLLAMA_BASE_URL`: default `http://localhost:11434`
- `GENCODE_NUM_CTX`: Ollama context window, default `32768`
- `GENCODE_CONTEXT_TOKENS`: how much conversation to keep before old tool output is trimmed. Defaults to
  `GENCODE_NUM_CTX` for Ollama, and to the model's context window (at most 128k) for OpenRouter.
  With Ollama it can only lower the budget; to give the model more context, raise `GENCODE_NUM_CTX`

## Warning

The agent can run any shell command in the current folder without confirmation. Only use it in folders you can afford to change.










've built gencode. I checked that the package builds and that the startup flow works: pick a provider, enter a model, get the gencode> prompt, and exit quits cleanly. I haven't run it against a real Ollama or OpenRouter model, and I couldn't check PyPI name availability (no network from here).

What changed
Renamed: the package folder src/mypi is now src/gencode, and the command is gencode.
Interactive session: main.py is rewritten.
It asks for the provider. Ollama then asks for the model name only. OpenRouter asks for the API key (hidden as you type) and then the model.
It shows the gencode> prompt, and after each task you get the prompt back. exit or quit leaves.
Conversation history is kept between prompts. An error in one task doesn't end the session.
Nothing is saved to disk, so each terminal asks again.
Providers: ollama.py and openrouter.py now take the key and model from the prompts. They no longer read your .env file or any default model.
Dependencies: pyproject.toml now has zero dependencies. I removed openai and python-dotenv because nothing used them.
Package name: the PyPI name is gencode-agent, because gencode is probably taken. Check the name before you publish (step 1 below).
README: README.md is rewritten as user-facing install and usage docs.
Your .env still holds your OpenRouter key. It's in .gitignore, and the build doesn't include it. Don't commit it.

Publish to PyPI
Check the name. Open https://pypi.org/project/gencode-agent/. A 404 means it's free. If it's taken, change name in pyproject.toml and leave module-name = "gencode" as it is.
Create a PyPI account at pypi.org and turn on 2FA.
Create an API token at pypi.org → Account settings → API tokens. For the first upload, use "Entire account" scope. After it's published, you can replace it with a token limited to this project.
Bump the version in pyproject.toml for every new release, because PyPI never lets you reuse a version number.
Build (you've done this once already):

cd C:\Users\boothpur.reddy\Desktop\GenCode
uv build
This writes the .whl and .tar.gz files to dist\.
Test first (optional). Run uv publish --publish-url https://test.pypi.org/legacy/ --token <testpypi-token>. This needs a separate account at test.pypi.org.
Publish:

uv publish --token pypi-XXXXXXXX
Run it on other computers
Other users need Python 3.10 or newer.


uv tool install gencode-agent
# or: pipx install gencode-agent
# or: pip install gencode-agent
Then in any folder:


cd C:\some\project
gencode
Ollama users: Ollama must be running, and they must have pulled the model (for example ollama pull qwen3:8b).
OpenRouter users: they need an OpenRouter API key and an internet connection.
Updating: after a new release, run uv tool upgrade gencode-agent.
Things to know
No confirmation on commands: the agent can run shell commands in the folder without asking. The README warns users about this.
Old project folder: uv tool install -e . for local testing still works. The old mypi command is gone.