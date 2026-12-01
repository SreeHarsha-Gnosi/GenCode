# gencode

A coding agent for your terminal. Open a folder, run `gencode`, and describe what you want: it explores the code,
edits files, runs commands and reports back. It works fully offline with an **Ollama** model, on this computer or
on another machine on your network, or with a hosted model through **OpenRouter**.

## Install

Requires Python 3.10 or newer.

```
uv tool install gencode-agent      # or: pipx install gencode-agent / pip install gencode-agent
```

Update with `uv tool upgrade gencode-agent`.

## Quick start

```
cd my-project
gencode
```

1. Choose a provider: `ollama` or `openrouter`.
   - **Ollama**: press Enter if it runs on this computer, or enter the address of the machine it runs on (see
     [Ollama on another machine](#ollama-on-another-machine)). gencode checks the connection and lists that
     machine's models; choose one by name or number. To add a model, run e.g. `ollama pull qwen2.5-coder:14b` there.
   - **OpenRouter**: enter your API key (hidden as you type), then the model name, e.g. `openai/gpt-4o-mini`.
2. Type a request at `gencode>`. When the task is done you get the prompt back for the next one; follow-ups
   keep the conversation's context.
3. Type `exit` (or press Ctrl+C at the empty prompt) to quit.

The provider, address, key and model are kept in memory for that terminal session only. Nothing is written to disk, so
each new terminal asks again.

## Choosing a model

gencode relies on the model's built-in tool calling. With Ollama, check with `ollama show <model>`:
`tools` must be listed under Capabilities, and `vision` too if you want to send images.
Small models (around 8B) often struggle with multi-step edits; 14B+ coding models work much better.

## Ollama on another machine

One machine with a strong GPU can run the model for other computers. At
`Where is Ollama running?`, enter its address:

| You enter | gencode connects to |
|---|---|
| Enter (nothing) | the address shown: `OLLAMA_BASE_URL` if set, otherwise `http://localhost:11434` |
| `192.168.1.50` or `gpu-pc` | port 11434 on that machine |
| `192.168.1.50:8080` | port 8080 on that machine |
| `https://ollama.example.com` | exactly that URL (port 443, or 80 for `http://`, if it has no port) |

The model runs on that machine, using its GPU and memory, including the memory for `GENCODE_NUM_CTX`. gencode's
tools run on your computer, so files are edited and commands run there. Your messages, images, and any file
contents or command output the model sees are sent to the Ollama machine.

**Set up the Ollama machine.** By default, Ollama only accepts connections from its own computer. On Windows:

1. Run `setx OLLAMA_HOST 0.0.0.0`, then quit Ollama completely and start it again. (`0.0.0.0` is only for this
   setting. In gencode, enter the machine's real IP address, which `ipconfig` shows.)
2. In its firewall, allow incoming TCP port 11434, only from your LAN or from specific computers.
3. Test from your own computer: `curl http://192.168.1.50:11434/api/tags` (`curl.exe` in PowerShell).

On Linux or macOS, set the same `OLLAMA_HOST` variable for the Ollama service or app, restart it and allow the port.

**Security.** Ollama has no password, and `http://` is not encrypted. Anyone who can reach the port can use
Ollama, and may be able to download or delete its models. Only do this on a network you trust, and never open
port 11434 to the internet. From outside, use a VPN or an SSH tunnel. gencode warns you about plain `http://`
to a public address. It can't log in to a proxy in front of Ollama.

**Good to know**

- Connections to this computer and to private network addresses skip the system proxy.
- Redirects are refused; enter the final address.
- If several people share the machine, use the same `GENCODE_NUM_CTX` everywhere: different values can make
  Ollama reload the model. Run `ollama ps` on the Ollama machine to check that the model runs 100% on its GPU.
- The connection check gives up after about 5 seconds (finding a computer by name can take longer). Replies have
  no time limit, because loading a model or reading a long prompt can take minutes.

## What it can do

| Tool | What it does |
|---|---|
| `read` | Reads files in numbered pages of 400 lines, so large files don't flood the context |
| `edit`, `multi_edit` | Change part of a file by replacing exact text. Keeps BOMs and Windows line endings. If the text doesn't match exactly, a careful whitespace-tolerant match is tried and the new text is re-indented to fit; when nothing matches, the most similar text is shown to the model |
| `write` | Creates new files (or rewrites small ones) |
| `grep`, `find`, `ls`, `stat` | Search and explore the project; `grep` can list only matching files |
| `code_nav` | Find where a function or class is defined (with its code), every place it is used (ignoring comments and strings), a file outline, or a map of the whole project |
| `task` | Hands a research question to a read-only sub-agent with its own context, which returns a short report |
| `shell` | Runs commands (Git Bash, PowerShell or cmd on Windows; bash/sh elsewhere) with a timeout |
| `job` | Starts dev servers, watchers and long builds in the background, reads their output, stops them |
| `view_image` | Looks at an image file, e.g. a screenshot of an error (vision models only) |
| `todo` | Keeps a checklist for multi-step tasks, shown in your terminal |
| `ask_user` | Asks you a question when a request is ambiguous |

Every change is shown as a coloured diff in your terminal. Independent lookups the model asks for in the same
turn (reads, searches, sub-agents) run in parallel.

`code_nav` works offline with nothing extra to install. It is exact for Python and pattern-based for
JavaScript/TypeScript, Java, C#, Go, Rust, C/C++, Kotlin, Swift, PHP, Ruby, Scala and Dart. It matches names,
not types: a method defined in two classes returns both (use `Order.save` to pick one).

## Images

With a vision model you can send screenshots:

- Write `@path/to/screenshot.png` in your message (quote paths with spaces: `@"my shot.png"`).
- Drag an image file into the terminal; its full path is picked up automatically.
- Type `/paste` to send the image on your clipboard (a screenshot, or a copied image file on Windows), either
  on its own line before your message or as `/paste what is this error?`.

PNG, JPEG, GIF and WebP up to 10 MB are supported. On Linux, `/paste` needs `wl-paste` or `xclip`. If the model
turns out not to accept images, they are removed from the conversation so the session keeps working.

## Typing and pasting

- Pasting several lines (a stack trace, a code block) sends them as one message.
- To type several lines yourself, put `"""` on a line before and after them.
- **Ctrl+C** stops the current task, including sub-agents and running commands, and gives you the prompt back.
- A task stops after 50 model turns; type `continue` to let it go on.

## Long sessions

Every request re-sends the conversation, and a local model's context window fills up quickly on a big project.
gencode estimates how full it is (shown as `ctx ~18k/33k` after each turn). Past ~70% it removes the least
useful material first: old tool output (replaced by a note saying how to get it again), large file contents in
old tool calls, old images, and only as a last resort the oldest exchanges. Your messages, the model's replies,
the latest checklist and the latest turn are kept.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `GENCODE_NUM_CTX` | `32768` | The context window Ollama allocates (sent as `num_ctx`). Larger needs more GPU memory on the machine running Ollama: check `ollama show <model>` for the model's maximum and `ollama ps` to confirm it still runs 100% on the GPU |
| `GENCODE_CONTEXT_TOKENS` | see right | When to start trimming the conversation. Defaults to `GENCODE_NUM_CTX` for Ollama, where it can only be lowered; for OpenRouter, the model's context window capped at 128k to keep requests affordable |
| `GENCODE_PARALLEL_TASKS` | `2` | How many sub-agents may run at once. A local GPU serves them one model at a time, so more is not always faster |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | The Ollama address offered at startup; press Enter to use it |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter API address |
| `NO_COLOR` | unset | Set to turn off coloured diffs |

Example (Windows, permanent for new terminals): `setx GENCODE_NUM_CTX 65536`. Bash: `export GENCODE_NUM_CTX=65536`.

## Warning

The agent runs shell commands and changes files in the current folder **without asking for confirmation**.
Use it in folders under version control or that you can afford to change, and review the diffs it shows.
