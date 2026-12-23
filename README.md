# weights-safety-check

**Scan AI model files for tampering before you load them.** It checks the GGUF and safetensors models you've downloaded, from Hugging Face or anywhere else, and the configs, tokenizers and chat templates that come with them.

![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue) ![No dependencies](https://img.shields.io/badge/dependencies-none-brightgreen) ![macOS and Linux](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey) ![MIT license](https://img.shields.io/badge/license-MIT-green)

![The report for a folder of example model files, two of them tampered with](docs/report.svg)

A model file is more than numbers. The app that loads it trusts its header, and runs its chat template as a small program around every message. Both have been used in real attacks (see [Background](#background)). This looks for:

- **Headers built to break into the loader**, the way llama.cpp has been attacked.
- **Hidden data**: bytes after the model data, between tensors, or in the padding.
- **Poisoned chat templates**: shell commands, prompt injection, text in invisible characters, branches that fire on words in your message or on a date.
- **Chat templates that differ from the original maker's**, when you save the maker's beside the model.
- **Configs that make the loader run Python code.**
- **Programs, archives and scripts buried in the weights**, and data kept where the weights don't count, with `--deep`.

It only reads. It changes nothing, connects to nothing, and runs nothing from the files it checks. It looks at the paths you give it and what lies under them and, in the folder of a file it checks, at the maker's two files (see [The maker's template](#the-makers-template)) and at whether the files a config names are there. It looks nowhere else: a link it comes upon isn't followed, and no path named inside a file is looked up outside that folder, so a downloaded file can't make macOS ask you for access to another folder. It is one Python file with no dependencies.

## Usage

Needs macOS or Linux and Python 3.8 or newer. There's nothing to install.

```sh
python3 -I weights_safety_check.py ~/models            # a folder and everything under it
python3 -I weights_safety_check.py model.gguf          # one file
python3 -I weights_safety_check.py --deep ~/models     # also read every byte of the model data
python3 -I weights_safety_check.py --deep --jobs 1 ~/models    # the same, on a hard disk
```

- Several folders and files can be given at once. A file reached twice is checked once.
- `-I` keeps Python to its own standard library, so nothing in your environment can change what the script does.
- `--deep` takes around half an hour per terabyte on four cores, depending on the processor and the disk. It reads with one reader per processor core; `--jobs N` sets another number.
- On a hard disk, use `--jobs 1`. Several readers make the disk jump back and forth, which is slower and can make the whole computer sluggish.
- Ctrl-C stops it at once. A run that was stopped reports no result.
- Exit code: `0` nothing to look at, `1` something needs a look, `2` nothing was checked (wrong arguments, a missing path, or no file of a kind it reads), `130` stopped before it finished.

## What it checks

Files are picked by their extension. These kinds are opened and checked; every other file is counted and not opened.

### `.gguf`, `.gguf_file`: model weights

**Why:** Loaders trust the sizes in a GGUF header and have been broken into through it. The file has room to hide data, and its header holds the chat template.

- **Header:** more than 4 dimensions; negative or overflowing sizes; strings, arrays and counts past the end of the file or past llama.cpp's limits; tensor names over 63 bytes, repeated, or with a zero byte; keys that are repeated, empty, or have a zero byte; an alignment that isn't a power of two; removed tensor types; rows that aren't whole blocks; more keys and tensors than any real file has.
- **Hidden data:** bytes after the model data or between tensors; padding that isn't zeros; tensors that overlap or sit out of line; a file shorter than its header says.
- **Text:** its chat templates (see [Chat templates](#chat-templates) and [The maker's template](#the-makers-template)); commands, control and invisible characters, bytes that aren't text and known malware accounts in the rest. Lists, such as the vocabulary, and `tokenizer.huggingface.json` aren't looked through.

A tensor type this check doesn't know (a newer one, or another loader's) is listed as unknown.

Image models have tensor names of up to 159 bytes, so that finding is marked as likely harmless for them.

### `.safetensors`: model weights

**Why:** The format can't run code, so the risks left are hidden data and a header that two programs read differently.

- **Header:** not JSON; repeated names; metadata that isn't text; tensors with no proper place or shape, with a size that overflows, isn't whole bytes or doesn't fit the shape, or with more to them than a type, a shape and a place.
- **Hidden data:** bytes after the last tensor or between tensors; tensors that overlap; a file shorter than its header says.
- **Text:** commands, control and invisible characters and known malware accounts in its metadata.

### `.json`: configs and tokenizers

**Why:** Configs tell the loader which Python code to run, which weights to load and which chat template to use.

- `auto_map` and `custom_pipelines`, which make Hugging Face's tools run Python code. `auto_map` is listed only when the code it names is in the folder, in another repository, or at a path outside the folder.
- Chat templates (see below).
- In `*.index.json`: weight files outside the folder, or missing.
- Repeated keys; JSON that isn't valid, or is nested more than 100 levels deep.
- Known malware accounts.

### `.jinja`: chat templates

**Why:** A chat template is a small program the app runs around every message.

- Everything under Chat templates below.

### `.tiktoken`: vocabularies

**Why:** A vocabulary is a plain list of tokens, so anything else in it doesn't belong.

- Lines that aren't a token and its number.

### `.wav`: voice samples

**Why:** Speech models come with voice samples, and data added after the sound goes unnoticed.

- Bytes after the sound; a file shorter than it says.

### `.txt`, `.md`: notes and model cards

**Why:** Only to see that they are text. What the text says isn't judged.

- Binary data, and what it starts like (a program, an archive, a Python pickle, a model file).
- A file that starts like a script (`#!`).
- Known malware accounts.

### Every file of these kinds

**Why:** A file can be a risk by what it is, whatever it holds.

- Content that isn't what the name says, such as a program named `model.gguf`. It says what the file starts like.
- A link. It's listed and not followed, and nothing is asked about where it leads. Only a link that is the one path you give is followed. Given as `folder/*` or `folder/*/`, the links in a folder stay links, unless one link is all that the pattern names.
- A folder that can't be opened.
- Permission to run as a program; another account as owner; write permission for other accounts (on Linux, a group that is yours alone doesn't count).
- A hidden name; control or invisible characters in the name.
- A pipe, socket or device where a file should be. It isn't opened.

### Chat templates

**Why:** The app runs the template as code, and what it writes goes to the model as instructions. Checked in GGUF headers, `.json` and `.jinja` files.

- Commands for Windows (PowerShell, cmd, certutil, mshta, scheduled tasks, Defender exclusions, run keys), Mac (osascript, launchctl, quarantine, Gatekeeper, SIP, the keychain, disk images), Linux (systemd, `/etc`, `LD_PRELOAD`), the shell (curl or wget into a shell, reverse shells, base64 decoding, `chmod +x`, sudo, `rm -rf`, shell profiles, `/tmp`), and one-line Python, Node, Perl, Ruby or PHP.
- More commands that a template has no use for: installing or running packages, running a script by name, ssh and scp, git, docker, wiping disks, changing the shell's settings.
- Places where keys and passwords are kept (`~/.ssh`, `.aws/credentials`, variables named like API keys).
- Web and IP addresses, with `http://` or without (`host.example.com/path`), and pictures or scripts a chat window would fetch.
- Code that reaches into Python (`__class__`, `__globals__` and the like), the way out of the template's sandbox (CVE-2024-34359), and loading another template.
- Invisible characters (zero-width, text-direction, tag, variation-selector, private-use) and control characters. The text they carry is shown.
- Instructions to ignore earlier instructions, to keep things from the user, to run or call something, to send data away, or to answer wrongly.
- A branch that fires when your message contains certain words: also when the message is first kept under another name or made one text with its other parts, when it is compared with itself less a word, and when a list of answers is looked up by it.
- A branch that fires on the date, with a comparison or without. Telling the model the date isn't one.
- A tool call opened for the model before it has said anything, in one piece or two, or written out with its command filled in; the names of coding agents' tools.
- Long encoded blobs, and short base64 that reads as text.

Commands, addresses and instructions are also looked for as the template would put them out: with pieces joined (`'pow' ~ 'ershell'`) and the space dropped that Jinja drops, with text it writes backwards turned round, and with look-alike letters read as plain ones. Each place a thing is found in is listed, up to three, and the rest are counted, so that a web address the maker put in a template can't hide one that was added.

The template is read, never run, so this has limits. A trigger word kept in a variable, a message that is first put in a list or handed to a filter (`'%s'|format(content)`), text built in ways not listed here, and orders in words this doesn't know get past. A template with more code than any real one (names that stand for long texts, tests inside tests, by the thousand) is listed and not read to its end, and of the templates in one file the first 1 MB is looked through, the one that is used first. Comparing with the maker's template doesn't have those limits.

### The maker's template

**Why:** Whoever turns a model into a GGUF file can change its chat template, and no pattern catches a change that is worded well. Comparing it with the template of the model's original maker does.

Save the maker's `chat_template.jinja` as `maker-chat_template.jinja`, or their `tokenizer_config.json` as `maker-tokenizer_config.json`, in the same folder as the `.gguf` file:

```sh
curl -L -o maker-chat_template.jinja https://huggingface.co/MAKER/MODEL/resolve/main/chat_template.jinja
```

- The same template (but for how lines end, and space at the very end): counted in the summary.
- A different one: listed, with what was added and what was removed. That alone is no sign of malware, as those who make GGUF files also fix bugs in templates. Read what was added. Four additions are shown, 300 characters of each, and the rest is counted: if there is more, compare the two files yourself.
- Named templates (`tokenizer.chat_template.NAME`) are compared with the maker's of that name; one the maker doesn't have is listed as extra.
- No maker's file beside a model: the summary says how many models had nothing to compare with. Files with no template, such as projectors, aren't counted.
- The maker's files are checked like any other template.

The name is all that marks a file as the maker's. If you downloaded a whole repository, the uploader could have put a file of that name in it: fetch the maker's file yourself, from the maker's own repository. This check never downloads anything.

### `--deep`

**Why:** A program stored inside a model's numbers passes every other check.

- In the model data of `.gguf`, `.safetensors` and `.wav` files: programs (Windows, Mac, Linux), archives (zip, 7z, xz), scripts, PowerShell or osascript text, pickled commands.
- In their headers: programs, archives and pickled commands only, as vocabularies hold script text.
- A file that isn't what its name says is read through from its first byte.
- In the Q8_0 tensors of `.gguf` files: blocks with a scale of zero that hold values the quantizer doesn't leave there, or with a scale of minus zero. Under a scale of zero the values count for nothing, so data kept there changes nothing in what the model says. Real files have such blocks where the weights were tiny; they look as the quantizer writes them (the largest value is 127 or -127, none is -128) and aren't listed. Data shaped to look the same gets past, and the other tensor types aren't looked at this way.

## What it doesn't check

- Weights that were changed so that the model itself misbehaves: a backdoor written into a few unused neurons (Microsoft's Lazarus attack, [arXiv 2611.15118](https://arxiv.org/abs/2611.15118)), or a program built into added layers ([Malicious Thoughts](https://arxiv.org/abs/2612.26854), arXiv 2612.26854). Such a file is well formed, and its numbers look like any others.
- Other kinds of file: pickle-based weights (`.bin`, `.pt`, `.pth`, `.ckpt`), code, archives. Pickle-based weights can run code when loaded, so prefer GGUF or safetensors.
- Unfinished downloads (`.part`).
- Stores that apps keep for themselves (the Hugging Face cache, Ollama): a clean result there says little.
- Where files came from: no hashes or signatures.

It isn't an antivirus, and a clean result isn't a guarantee. It doesn't run on Windows.

## Output

```
  weights-safety-check   ~/models
  --------------------------------------------------------------------------------

  ! image/example-image-Q8_0.gguf
      - malformed header (loaders have been attacked through this): a tensor name
        longer than 63 bytes, llama.cpp's limit
        > likely a false positive: it's an image model, and stable-diffusion.cpp
          takes names up to 159 bytes (the longest here is 66)

  --------------------------------------------------------------------------------
  kind    checked   to look at
  .gguf         2            1
  .json         1            0
  .md           1            0

  ######################!!!!!!!!  3 clean, 1 to look at
  4 files checked, 1.2 KB, in 0.0 s
  1 model with no maker's template to compare with
  1 other file left alone: (none) 1

  1 file to look at
```

On a terminal the report is in color, and while it runs a line shows which file it is on and, with `--deep`, how far it has read, how fast, and how long is left. Piped to a file or another program it is plain text, as above; `NO_COLOR=1` turns the color off on a terminal too.

A file listed isn't proof of malware: it's something to look at before you load it. Invisible and control characters are printed as `<U+XXXX>` codes, so nothing from a file can hide in the output or steer your terminal.

## Installing it as a command

Optional. Running the file directly is the intended way and the only one that needs nothing else.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/weights-safety-check ~/models
```

pip fetches a build tool (setuptools) for this. Use a virtual environment as shown: outside one, the pip of Apple's own Python installs an empty package named UNKNOWN.

## Tests

```sh
python3 -m unittest
```

Standard library only. Each test builds the small file it needs and checks what the checker says about it; no real malware is kept here.

## Background

The chat-template and account checks came out of Malspark's report of November 2026: five malicious GGUF files on Hugging Face, some with a Windows remote-access program after the model data, others with chat templates that took over tool calls when a message contained certain words. JFrog's report of December 2026 added a template that opened a tool call for the model and named its server without `http://`. Triggers on a date and data under a scale of zero have been shown in the lab only. The header checks follow earlier attacks on GGUF loaders.

## Keeping it current

These parts of the script need updating as things change:

- `SIZES`, `REMOVED`: the ggml tensor types and the numbers llama.cpp has removed, from llama.cpp's `gguf-py/gguf/constants.py` (`GGML_QUANT_SIZES`) and `ggml/include/ggml.h` (`enum ggml_type`). A file with a newer type is flagged as unknown, which is the sign to add it.
- `MAX_DIMS`, `MAX_STRING`, `MAX_ARRAY`: llama.cpp's limits, from `ggml/include/ggml.h` (`GGML_MAX_DIMS`) and `ggml/src/gguf.cpp` (`GGUF_MAX_STRING_LENGTH`, `GGUF_MAX_ARRAY_ELEMENTS`). The other header rules come from `gguf.cpp` too.
- `MAX_NAME`, `SD_MAX_NAME`: tensor name limits of llama.cpp (63, one less than `GGML_MAX_NAME`) and stable-diffusion.cpp (159).
- `MAX_ENTRIES`, `MAX_TEXT`, `MAX_LOOKED`, `MAX_TEMPLATE`, `MAX_WORK`, `MAX_PIECES`, `MAX_DEPTH`, `MAX_TEXT_FILE`: how much of a file is gone through. Each is far above what real files have; raise one if a real file reaches it.
- `BITS`: the safetensors data types.
- `KNOWN_BAD`: accounts named in public reports.
- `COMMANDS`, `TEMPLATE_COMMANDS`, `WEB`, `INJECT`, `TRIGGER`, `ESCAPE`, `TOOL_CALL`: what it looks for in templates; `COMMANDS` also in header text. Try a new pattern on real templates first: it must stay quiet on them.
- `HIDDEN`, `GLUE`, `SPELL`, `JOINED`, `STRAY`, `LOOKALIKES`: the characters that can't be seen, can spell a text unseen, or pass for others, and the scripts that are spelled with some of them.
- `TEXT_NAMES`, `DATE_NAMES`, `KEYS`, `AS_TEXT`, `ASKS`: the names templates give a message's words, the date, and a message's parts, what makes one text of a message, and what asks about a text.
- `MAKERS`: the names the maker's template is saved under.
- `DEEP`: what `--deep` looks for. Each entry adds about 8% to the time.
- `SAYS`, `ODD`: what a Q8_0 block under a scale of zero may hold, from how llama.cpp quantizes (`quantize_row_q8_0_ref` in `ggml/src/ggml-quants.c`).
- `docs/report.svg`: the picture at the top, drawn from a run on example files. Replace it when the report's look changes.

When a check changes, change its test in `tests/test_checks.py`. The script has to stay plain ASCII, valid on Python 3.8 and free of dependencies; the tests check all three.
