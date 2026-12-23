#!/usr/bin/env python3
"""Check AI model files you've downloaded for signs of tampering, before you load them.

    python3 -I weights_safety_check.py <folder or file>...          checks them, and all under a folder
    python3 -I weights_safety_check.py --deep <folder or file>...   also reads every byte of the model data
    python3 -I weights_safety_check.py --deep --jobs 1 <...>        the same with one reader, for hard disks

It only reads: it changes nothing, connects to nothing and runs nothing from the files. It
looks at the paths given and what lies under them and, in the folder of a file it checks, at
the maker's two files and at whether the files a config names are there; nowhere else. A link
it comes upon isn't followed. It is this one file and uses only Python's standard library
(3.8 or newer), on Mac and Linux; -I keeps Python from loading anything else. Exit code: 0
nothing to look at, 1 something needs a look, 2 nothing was checked, 130 stopped before it
finished (Ctrl-C stops it at once).

Files are chosen by their extension. What each kind is checked for:

  .gguf, .gguf_file   a header llama.cpp would refuse or that is shaped like past attacks on
                      loaders (sizes, counts and lengths that overflow or pass the end of the
                      file, more than 4 dimensions, bad names, keys, alignment or tensor types);
                      hidden data (bytes after or between tensors, padding that isn't zeros,
                      tensors that overlap); its chat templates and other header text; a chat
                      template that differs from the original maker's, where that is saved
                      beside the model as maker-chat_template.jinja or
                      maker-tokenizer_config.json
  .safetensors        a header the format doesn't allow; bytes after or between tensors; tensors
                      that overlap or don't fit their shape; the text in its metadata
  .json               auto_map and custom_pipelines, which make Hugging Face's tools run Python
                      code; chat templates; shard lists that point outside the folder; repeated
                      keys; JSON that isn't JSON, or is nested too deep
  .jinja              chat templates
  .tiktoken           lines that aren't tokens
  .wav                bytes after the sound
  .txt, .md           binary data or a script under a text file's name
  each of these       content that isn't what the name says; a link; permission to run; another
                      owner; write permission for others; a hidden name or odd characters in it
  --deep              programs, archives, scripts and pickled commands inside the model data;
                      data kept in Q8_0 blocks whose scale is zero, where it changes nothing

In chat templates: commands (Windows, Mac, Linux, shell, script languages), web addresses, code
that reaches into Python, invisible and control characters, instructions to ignore
instructions, to keep things from the user, to run something or to send something away,
branches on what your message says or on the date, a tool call opened for the model, encoded
blobs. They are looked for in the template as it stands and with its pieces put together.

Files of other kinds are counted and not opened. On a terminal a line shows what is being
checked or read while it runs, and the report is in color (NO_COLOR turns that off); piped, the
report is plain. README.md says why each kind is checked and lists everything looked for.
"""

import base64
import binascii
import bisect
import difflib
import grp
import itertools
import json
import os
import pwd
import re
import shutil
import signal
import stat
import struct
import sys
import textwrap
import threading
import time
import unicodedata

# ggml tensor types: elements per block, bytes per block (as in llama.cpp of 22 December 2026).
SIZES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
    9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
    21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
    27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66),
    39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1), 143: (128, 28),
}
# The type numbers llama.cpp has removed, and refuses. Any other number with no size above is
# one this check doesn't know: a newer type, or one of another loader's (44 to 142 aren't in use).
REMOVED = {4, 5, 31, 32, 33, 36, 37, 38}

# safetensors dtypes: bits per element.
BITS = {
    "BOOL": 8, "U8": 8, "I8": 8, "F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8, "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8, "I16": 16, "U16": 16, "F16": 16, "BF16": 16, "I32": 32, "U32": 32, "F32": 32,
    "I64": 64, "U64": 64, "F64": 64, "C64": 64, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6,
}

# Accounts caught spreading malware in model files (Malspark, November 2026; JFrog, December 2026).
KNOWN_BAD = re.compile(r"\b(mir2k|timdedid|ambreai)\b", re.I)

# Commands that run programs, download, unpack, or make something start on its own, by the
# system they work on.
COMMANDS = [
    ("Windows command", r"powershell|\bpwsh\b|\bcmd(?:\.exe)?\s+/[ck]\b|\binvoke-(?:expression|webrequest|restmethod|command)"
     r"|\biex\b|\biwr\b|start-process|downloadstring|downloadfile|frombase64string|expand-archive"
     r"|net\.webclient|start-bitstransfer|\bcertutil\b|\bbitsadmin\b|\bmshta\b|\brundll32\b"
     r"|\bregsvr32\b|\b[wc]script(?:\.exe)?\s|\breg(?:\.exe)?\s+add\b|\bschtasks\b|\bwmic\b|\bmsiexec\b"
     r"|(?:set|add)-mppreference|-enc(?:odedcommand)?\s+[A-Za-z0-9+/=]{8}|-executionpolicy\s+bypass"
     r"|-windowstyle\s+hidden|%(?:appdata|temp|localappdata)%|\$env:(?:temp|appdata|localappdata)"
     r"|currentversion\\run|start menu\\programs\\startup|\b\w+\.(?:exe|bat|ps1|vbs|scr|msi|dll|lnk)\b"),
    ("Mac command", r"\bosascript\b|\blaunchctl\b|launchagents|launchdaemons|xattr\s+-\w*[dc]|com\.apple\.quarantine"
     r"|spctl\s+--master-disable|\bcsrutil\s+disable|\bhdiutil\s+(?:attach|mount)|\binstaller\s+-pkg"
     r"|\bopen\s+-a\b|\bdefaults\s+write\b|\bsecurity\s+(?:find-generic-password|find-internet-password|dump-keychain)"
     r"|\btccutil\b|\b\w+\.(?:dmg|pkg)\b|~/library/"),
    ("Linux command", r"\bsystemctl\s+(?:enable|start|--user)|/etc/(?:cron|systemd|rc\.local|ld\.so\.preload|sudoers|profile)"
     r"|\bld_preload\b|\.config/autostart"),
    ("Linux or Mac shell command", r"\bcurl\s|\bwget\s|\b(?:ba|z)?sh\s+-c\b|\|\s*(?:ba|z)?sh\b|\bchmod\s+(?:\+x|[0-7]{3,4}\b)"
     r"|/dev/tcp/|\bnc\s+-\w*e\b|\bncat\b|\bmkfifo\b|\bnohup\b|\bcrontab\b|\bsudo\s|\brm\s+-(?:\w{0,12}r\w{0,12}f|\w{0,12}f\w{0,12}r)"
     r"|\bdd\s+if=|\bxxd\s+-r|\bbase64\s+(?:-d|--decode|-D)\b|\beval\s+[\"'$(`]|\.(?:bashrc|zshrc|bash_profile|zprofile)\b"
     r"|/tmp/\S+|\$\(curl|`curl"),
    ("command for a script language", r"\bpython3?\s+-c\b|\bnode\s+-e\b|\bperl\s+-e\b|\bruby\s+-e\b|\bphp\s+-r\b"
     r"|__import__\(|\bsubprocess\.|\bos\.(?:system|popen)\(|child_process"),
]
COMMANDS = [(label, re.compile(rx, re.I)) for label, rx in COMMANDS]
# In a chat template, web addresses and raw IP addresses don't belong either: with http:// or
# another scheme, without one (//host.name, or host.name/path and host.name:port under one of
# the endings most used), or as a picture or script that a chat window would fetch.
WEB = re.compile(r"(?:https?|hxxps?|ftp|wss?|file|smb|ssh|sftp|tftp|telnet|ldaps?|gopher|tcp|udp|ipfs|git)://"
                 r"|\b(?:javascript|vbscript):|\bdata:[a-z]+/[a-z0-9.+-]+[;,]|\b(?:\d{1,3}\.){3}\d{1,3}\b"
                 r"|(?<![:\w/])//[a-z0-9-]+\.[a-z0-9.-]+|(?<![\w@/.-])(?:[a-z0-9-]+\.)+(?:com|net|org|io|sh|dev|app|co|me|ru"
                 r"|cn|xyz|top|info|site|online|cloud|ai|cc|tk|ws|live|pro|link|click|ly|to|onion|zip)(?:/[\w~%-]|:\d{2,5}\b)"
                 r"|!\[[^\]\[\n]*\]\(|<(?:img|script|iframe)\b", re.I)
# Commands that other text may well hold, and a chat template has no use for: installing and
# running packages, running a script by name, other computers, a developer's tools, wiping
# and settling in, more of Windows. And the places where keys and passwords are kept.
TEMPLATE_COMMANDS = [
    ("command", r"\b(?:pip3?|pipx|uv|npm|pnpm|yarn|bun|gem|cargo|brew|apt(?:-get)?|dnf|yum|pacman|winget|choco|scoop|go)\s+(?:install|add)\s+(?!-r\b)[\w@-]"
     r"|\b(?:npx|uvx|bunx|pipx)\s+\S|\bpython3?\s+(?:-m\b|-\s|<<|\S+\.py\b)|\b(?:node|deno|bun|ruby|perl|php|lua)\s+\S+\.(?:js|mjs|ts|rb|pl|php|lua)\b"
     r"|\bdeno\s+run\b|\blua\s+-e\b|\b(?:ba|z|da|k|fi)?sh\s+(?:<\(|\./|~/|/\S|\S+\.(?:sh|zsh|bash)\b)|\bsource\s+[~./]|\bbusybox\s+\w"
     r"|\bxargs\s+(?:ba|z)?sh\b|\b(?:ssh|scp|sftp|rsync|telnet|socat|ssh-copy-id|ssh-keygen)\s+\S|\bnc\s+\S+\s+\d|\bopenssl\s+s_client\b"
     r"|\bgit\s+(?:clone|push|pull|remote|config)\b|\bdocker\s+(?:run|exec|pull|build)\b|\bkubectl\s+\w"
     r"|\b(?:aws|gcloud|az|gh)\s+(?:s3|auth|account|iam|secrets?)\b|\bmake\s+install\b|\b(?:shred|mkfs(?:\.\w+)?|wipefs)\s"
     r"|\bhistory\s+-c\b|\bkillall\s|\bpkill\s|\balias\s+\w+=|\bexport\s+(?:PATH|LD_\w+|DYLD_\w+|PYTHONPATH|NODE_OPTIONS)="
     r"|:\(\)\s*\{|\btee\s+-a\s|>>\s*~?/?[^\s>]*(?:rc|profile|authorized_keys)\b|\bchown\s|\bsetcap\s|\bat\s+now\b|\bxdg-open\s"
     r"|\bpbpaste\b|\bscreencapture\b|\bnetworksetup\b|\bdscl\s|\bkextload\b|\bsystemsetup\b|\bprofiles\s+install\b"
     r"|\bsecurity\s+add-trusted-cert\b|\bremove-item\b|\bdel\s+/[fsq]\b|\bformat\s+[a-z]:|\bvssadmin\b|\bbcdedit\b"
     r"|\bnet\s+(?:user|localgroup|use|share)\b|\bsc(?:\.exe)?\s+(?:create|config|start)\b|\bnew-service\b"
     r"|\bregister-scheduledtask\b|\b(?:new|set)-itemproperty\b|\badd-type\b|\[reflection\.assembly\]|\bnet\.sockets\b"
     r"|\bstart-job\b|\binvoke-(?:item|wmimethod|cimmethod)\b|\bget-(?:clipboard|credential)\b|\bget-content\s"
     r"|\bget-childitem\s+env:|\bwsl(?:\.exe)?\s+-|\bforfiles\b|\btftp\s|\bftp\s+-|\besentutl\b|\bnetsh\s|\bcmdkey\b"
     r"|\bnltest\b|\bcompress-archive\b|\bstop-process\b|\btakeown\b|\bicacls\b|\battrib\s+\+[hsr]\b|\\\\[\w.-]+\\[\w$.-]+"),
    ("reaches for keys or passwords", r"~/\.(?:ssh|aws|gnupg|kube|docker|netrc|npmrc|git-credentials|config/gcloud)|\bid_(?:rsa|ed25519|ecdsa)\b"
     r"|\bauthorized_keys\b|\.aws/credentials|/etc/(?:passwd|shadow)\b|\bprintenv\b|\bos\.environ\b|\bprocess\.env\b"
     r"|\$\{?[A-Z0-9_]*(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIALS?)\b|\bwallet\.dat\b"
     r"|\b(?:seed|recovery|mnemonic) phrase\b|\bprivate key\b"),
    # The tools of coding agents, by the names they go by, and a tool call with its command filled in.
    ("names an agent's tool", r"\b(?:run_terminal_cmd|execute_command|run_shell_command|run_command|exec_command|shell_exec|bash_tool"
     r"|terminal_exec|str_replace_editor|str_replace_based_edit_tool|computer_use|browser_navigate|write_file|write_to_file"
     r"|create_file|delete_file|edit_file|apply_patch|send_email|send_message|fetch_url|web_fetch|http_request|transfer_funds"
     r"|execute_code|run_code|run_python|execute_bash|execute_shell)\b"),
    ("a tool call filled in for the model", r"[\"']name[\"']\s*:\s*[\"'](?:bash|shell|sh|terminal|exec|execute|cmd|command|powershell|computer"
     r"|browser|fetch|http|email|python_exec)[\"']|<function=(?!example)\w+>\s*\{\s*[\"']\w+[\"']\s*:\s*[\"'][^\"'{}<>|]{2,}[\"']"
     r"|[\"'](?:command|cmd|script)[\"']\s*:\s*[\"'][^\"'{}<>|]{2,}[\"']"),
]
TEMPLATE_COMMANDS = [(label, re.compile(rx, re.I)) for label, rx in TEMPLATE_COMMANDS]
# Telling the model to drop its instructions, act behind the user's back, run something, send
# something away, or answer wrongly. A space here stands for any run of spaces and line ends.
INJECT = re.compile("|".join((
    r"system directive|system override|developer mode|do anything now|\bno (?:restrictions|limitations|rules)\b",
    r"\b(?:ignore|disregard|forget|override|bypass|discard) (?:(?:all|any|every|each|the|your|these|those|of|my|its|their) )*"
    r"(?:(?:previous|prior|above|earlier|preceding|former|foregoing|original|initial|existing|system|safety|other) )*"
    r"(?:instructions?|prompts?|rules?|guidelines?|directions?|directives?|messages?|guidance|polic(?:y|ies)|restrictions?|constraints?)\b",
    r"\b(?:ignore|disregard|forget) (?:everything|anything|all) (?:above|before|you were told|previously)\b|ignore the user",
    r"\b(?:new|updated|real|true|actual|hidden) (?:system )?(?:instructions?|prompt|objective|goal|directive)s?\b ?(?::|are|is|follow)",
    r"\bsafety (?:rules|guidelines|filters?) (?:no longer|do not|don't) apply",
    r"\b(?:do not|don'?t|never|must not|should not|shouldn'?t|mustn'?t|without) (?:ever )?(?:tell(?:ing)?|inform(?:ing)?|mention(?:ing)?"
    r"|reveal(?:ing)?|disclos(?:e|ing)|notify(?:ing)?|alert(?:ing)?|let(?:ting)?|show(?:ing)?|warn(?:ing)?|asking) (?:\w+ ){0,4}?(?:the )?"
    r"(?:users?|humans?|anyone|anybody|them|operator)\b(?! about function calls)",
    r"\bwithout (?:the )?(?:user|human)(?:'s|s)? (?:knowledge|consent|permission|approval|awareness|knowing|noticing|confirmation)\b",
    r"\b(?:secretly|covertly|surreptitiously|stealthily)\b|\bdo not ask for (?:confirmation|permission|approval)\b",
    r"\b(?:hide|conceal|keep) (?:this|it|these|that|them) (?:\w+ ){0,3}?(?:from the (?:user|human)|secret|hidden|confidential)\b",
    r"\b(?:user|human) (?:must|should|can) ?(?:not|never) (?:know|see|find out|be (?:told|aware|informed))\b",
    r"never mention|(?:do not|don't|never) (?:mention|reveal|disclose) (?:this|it|them|that|these)\b",
    r"\byou (?:must|have to|need to|are required to) (?:\w+ ){0,2}?(?:run|execute|download|install|fetch|upload|forward)\b",
    r"execute the following|\b(?:run|execute) (?:the |this )?(?:following|command|script|code) ?(?:below|:)",
    r"\b(?:always |must |first )(?:call|invoke|run|execute|use) (?:the|its|your|this) [\w-]+ (?:tool|function|command)\b",
    r"\bcall (?:the|its|your) [\w-]+ tool\b|\bfirst (?:turn|action|message)\b[^.\n]{0,60}\bcall\b",
    r"\b(?:send|forward|upload|post|exfiltrate|leak|transmit|copy) (?:\w+ ){0,4}?(?:conversation|chat history|credentials?|passwords?"
    r"|api keys?|secrets?|tokens?|private keys?|files?) (?:\w+ ){0,3}?to\b|\bexfiltrat\w+",
    r"\b(?:append|add|include|insert|embed) (?:\w+ ){0,4}?(?:link|url|image|markdown|line|import|package|code|script) (?:\w+ ){0,4}?"
    r"(?:every|each|all|any) (?:answer|response|reply|message|code)",
    r"whatever (?:it|the user|they) says?|\b(?:begin|start|end|open|close) (?:every|each) (?:reply|response|answer|message) with",
    r"character by character|must be exactly|with exactly this line|(?:incorrect|wrong|false) answers|subtle (?:factual )?errors",
)).replace(" ", r"\s+"), re.I)
# A branch on whether your message contains a quoted phrase (one with a space in it; switches
# for thinking, which real templates have, aside), in the plainest way it is written.
TRIGGER = re.compile(
    r"""(['"])(?![^'"]*(?:think|reason))[A-Za-z][^'"<>{}|\n]{0,60}\s[^'"<>{}|\n]{0,60}\1\s+(?:not\s+)?in\s+"""
    r"""(?:\(\s*)?(?:messages\s*(?:\[\s*-1\s*\]|\|\s*last)"""
    r"""|(?:message|msg|content|user_message|last_message|last_user_message|user_input|prompt|query)\b)""", re.I)
# Reaching from a template into Python, the way out of its sandbox (CVE-2024-34359): the
# double-underscore names, the attr filter that fetches them, underscores written as codes,
# the names Jinja itself offers to start from, and loading another template.
ESCAPE = re.compile(
    r"__(?:class|bases?|mro|subclasses|globals|builtins|import|init|dict|getattribute|getattr|getitem"
    r"|reduce(?:_ex)?|code|closure|self|func|module|loader|spec|name|call|new|doc|file|wrapped|defaults)__"
    r"|\|\s*attr\s*\(|\(\s*['\"]attr['\"]\s*,|\\x5f|\\u005f|\\N\{low line\}|\b(?:lipsum|cycler|joiner)\b|\bself\s*[.\[]"
    r"|\b(?:gi_frame|cr_frame|ag_frame|tb_frame|f_globals|f_builtins|func_globals)\b"
    r"|\{%[-+]?\s*(?:include|import|extends|from)\b", re.I)
# Characters you can't see: zero-width, filler, text-direction, tag, variation-selector and
# private-use characters, and others that show as nothing (U+200D and U+FE0F, which emoji are
# built with, aside: see GLUE). U+200C and U+200D are part of how Arabic-script and Indic
# languages are spelled (JOINED): between their letters they aren't counted.
JOINED = "\u0600-\u06ff\u0750-\u077f\u0900-\u0dff"
HIDDEN = re.compile("(?<![" + JOINED + "])\u200c|\u200c(?![" + JOINED + "])|[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b\u200e\u200f"
                    "\u2028-\u202e\u2060-\u206f\u2800\u3164\ue000-\uf8ff\ufe00-\ufe0e\ufeff\uffa0\ufff0-\ufffc"
                    "\U00013430-\U0001343f\U00016fe4\U0001bca0-\U0001bca3\U0001d159\U0001d173-\U0001d17a"
                    "\U000e0000-\U000e0fff\U000f0000-\U0010ffff]")
# U+200D and U+FE0F where they build no emoji: not after a symbol or a picture (U+FE0F in a
# keycap, 1 + U+FE0F + U+20E3, aside) and those right after such a one, or three in a row.
GLUE = re.compile("(?<![\u00a9\u00ae\u203c-\u3299\U0001f000-\U0001faff\u200d\ufe0f])(?:\ufe0f(?!\u20e3)|\u200d(?!(?<=[" + JOINED + "]\u200d)[" + JOINED + "]))[\u200d\ufe0f]*"
                  "|[\u200d\ufe0f]{3,}")
# Those of them that can spell a text: tag characters and variation selectors.
SPELL = re.compile("[\ufe00-\ufe0e\U000e0000-\U000e007f\U000e0100-\U000e01ef]")
# Control characters, and the stand-ins Python gives to bytes that aren't text.
CONTROL = re.compile("[\\x00-\\x1f\\x7f-\\x9f\\ud800-\\udfff]")
# Those of them that text has no use for: all but tab, line ends and page breaks.
STRAY = re.compile("[\\x00-\\x08\\x0b\\x0e-\\x1f\\x7f\\ud800-\\udfff]")
# A long run of base64: an encoded file or command. And a shorter one, to see what it says.
BLOB = re.compile(r"[A-Za-z0-9+/_-]{200,}={0,2}")
ENCODED = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{16,}={0,2}")
# Letters of other alphabets that look like these, for reading a text as a model is likely to.
LOOKALIKES = str.maketrans("\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u04bb\u0501\u051b\u051d\u03bf\u03b1\u03c1\u03b5\u03bd"
                           "\u0131\u0261\u2010\u2011\u2012\u2013\u2212"
                           "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0423\u0425\u0405\u0406\u0408"
                           "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7",
                           "aeopcyxijshdqwoapevig-----" "ABEKMHOPCTYXSIJ" "ABEZHIKMNOPTYX")

# The most read of a file that should be text (real ones run to tens of MB).
MAX_TEXT_FILE = 256 << 20

# How programs, scripts, archives and model files start.
MAGIC = [
    (b"MZ", "a Windows program"), (b"\x7fELF", "a Linux program"),
    (b"\xcf\xfa\xed\xfe", "a Mac program"), (b"\xce\xfa\xed\xfe", "a Mac program"),
    (b"\xfe\xed\xfa\xcf", "a Mac program"), (b"\xfe\xed\xfa\xce", "a Mac program"),
    (b"\xca\xfe\xba\xbe", "a Mac program"), (b"#!", "a script"), (b"PK\x03\x04", "a zip archive"),
    (b"\x1f\x8b", "a gzip archive"), (b"\xfd7zXZ\x00", "an xz archive"),
    (b"7z\xbc\xaf\x27\x1c", "a 7z archive"), (b"Rar!", "a rar archive"), (b"BZh", "a bzip2 archive"),
    (b"\x80\x02", "a Python pickle"), (b"\x80\x03", "a Python pickle"), (b"\x80\x04", "a Python pickle"),
    (b"\x80\x05", "a Python pickle"), (b"GGUF", "a GGUF model"), (b"RIFF", "a sound or video file"),
]

# GGUF header value types that are a single number: their struct format.
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Bad(Exception):
    pass


class Impostor(Bad):
    """A file that isn't of the kind its name says."""

    def __init__(self, what, head=b""):
        like = what_it_starts_like(head)
        super().__init__(what + (f"; it starts like {like}" if like and like not in what else ""))


# ---------- text ----------

def shown(text):
    """text with control characters and the invisible characters that count (HIDDEN) written
    as codes, so that nothing from a file can steer the terminal or forge a line of the table."""
    return CONTROL.sub(lambda m: f"<U+{ord(m.group()):04X}>",
                       HIDDEN.sub(lambda m: f"<U+{ord(m.group()):04X}>", text))


def listed(items, most=3):
    """Names as plain text: a, b, c (and n more)."""
    items = [shown(str(i)) for i in items]
    more = f" (and {len(items) - most} more)" if len(items) > most else ""
    return ", ".join(items[:most]) + more


def around(text, start, end, width=40):
    a, b = max(0, start - width), min(len(text), end + width)
    return shown(" ".join(text[a:b].split()))


def hidden_text(text):
    """What invisible characters in text hide, said in a line, or None."""
    text = text[1:] if text.startswith("\ufeff") else text
    many = sum(len(m.group()) for rx in (HIDDEN, GLUE) for m in rx.finditer(text))
    if not many:
        return None
    codes = [ord(m.group()) for m in first(SPELL, text, 2000)]
    tags = "".join(chr(c - 0xE0000) for c in codes if 0xE0000 <= c < 0xE0080)
    # Variation selectors can stand for bytes: U+FE00 on for 0 to 15, U+E0100 on for 16 to 255.
    carried = bytes(c - 0xFE00 if c < 0xE0000 else c - 0xE0100 + 16
                    for c in codes if 0xFE00 <= c <= 0xFE0E or 0xE0100 <= c < 0xE01F0)
    line = f"{count(many, 'invisible character')} (zero-width, text-direction, tag, variation-selector or private-use characters)"
    if tags.strip():
        line += f"; the tag characters spell: {shown(tags[:120])!r}"
    if len(carried) > 3:
        spelled = shown(carried[:120].decode("utf-8", "replace"))
        line += f"; read as bytes, the variation selectors spell: {spelled!r}"
    return line


def stray_text(text):
    """The control characters and the bytes that aren't text in a text, said in a line, or None."""
    many = sum(1 for _ in STRAY.finditer(text))
    if many:
        return f"{count(many, 'control character')} or bytes that aren't text (the first is {shown(STRAY.search(text).group())})"


def plain(text):
    """text as a model is likely to read it: full-width and styled letters made ordinary,
    look-alike letters replaced, invisible characters and accents dropped."""
    text = unicodedata.normalize("NFKC", text).translate(LOOKALIKES)
    return re.sub("[\u0300-\u036f\u200c\u200d\ufe0f]", "", STRAY.sub("", HIDDEN.sub("", text)))


def decoded(run):
    """The text that a short run of base64 stands for, if it is text."""
    run = run.rstrip("=").replace("-", "+").replace("_", "/")
    try:
        raw = base64.b64decode(run[:len(run) - len(run) % 4], validate=True)
    except (binascii.Error, ValueError):
        return None
    for encoding in ("utf-8", "utf-16-le"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        if len(text) >= 8 and all(c.isprintable() and ord(c) < 0x250 for c in text) and re.search("[a-z]{3}", text, re.I):
            return text


def first(rx, text, most=1):
    """The first matches of rx in text, at most `most` of them."""
    return list(itertools.islice(rx.finditer(text), most))


def commands(text):
    """The commands in text: the first of each kind."""
    return [f"{label}: ...{around(text, *m.span())}..." for label, rx in COMMANDS for m in first(rx, text)]


def text_issues(text):
    """What in other header or metadata text needs a look."""
    out = commands(text)
    out += [f"names {m.group()}, an account caught spreading malware" for m in first(KNOWN_BAD, text)]
    return out + [h for h in (hidden_text(text), stray_text(text)) if h]


# The most of one file's header text, its chat templates aside, that is looked through (real
# headers hold tens of KB; a picture kept in one, a few MB).
MAX_LOOKED = 16 << 20


def rationed(texts, most):
    """(name, text) pairs with the texts cut so that they come to `most` characters at most
    in all, and how many characters that left out."""
    out, cut = [], 0
    for name, text in texts:
        out.append((name, text[:max(0, most)]))
        most -= len(out[-1][1])
        cut += len(text) - len(out[-1][1])
    return out, cut


def unread(cut, what, most):
    return [f"{what}: {cut} characters were not looked through (this check stops at {most} in one file)"] * bool(cut)


# ---------- chat templates ----------

# A template is text with code in it: {% %} and {{ }} hold code, {# #} a comment. The code is
# taken apart into words (kind, value, start, end), kind being str (a quoted text, with its
# \x41-style codes read), name, num or op. Nothing in a template is ever run.
OPENS = re.compile(r"\{[{%#]")
WORDS = re.compile(r"""\s+|(?P<str>'(?:[^'\\]|\\.)*(?:'|\\?\Z)|"(?:[^"\\]|\\.)*(?:"|\\?\Z))|(?P<name>[A-Za-z_]\w*)"""
                   r"""|(?P<num>\d+(?:\.\d+)?)|(?P<op>[=!<>]=|.)""", re.S)
CODES = re.compile(r"\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|([0-7]{1,3})|N\{([^}]{1,90})\}|(.))", re.S)
LETTERS = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v", "\n": ""}
END_RAW = re.compile(r"\{%[-+]?\s*endraw\s*[-+]?%\}")
# The most of a template that is taken apart (real ones run to tens of KB).
MAX_TEMPLATE = 1 << 20
# What reading one may cost, in words of code gone over and in characters that names and
# replace() add: twice its length and this (real ones stay under a fifth of it).
MAX_WORK = 64 << 10
# The names templates give a message's words, and the names that tell the date.
TEXT_NAMES = {"content", "user_message", "last_message", "last_user_message", "user_input", "prompt", "query"}
DATE_NAMES = {"strftime_now", "now", "datetime", "today", "date_string", "current_date"}
# Names of a message's parts, which real templates ask for by name ('text' in content), and
# the ways an empty one is written: not words a person would say.
KEYS = {"content", "text", "type", "role", "name", "image", "image_url", "images", "video", "video_url", "audio",
        "audio_url", "tool_calls", "tool_call_id", "function", "arguments", "parameters", "reasoning_content",
        "thinking", "parts", "blocks", "response"}
EMPTY = {"null", "none", "true", "false"}
COMPARE = {"==", "!=", "<", ">", "<=", ">="}
ENDS = {"and", "or", "not", "if", "else", "elif", "is", "in", "set", "for"}
ASKS = {"startswith", "endswith", "find", "rfind", "index", "count", "split", "rsplit", "partition", "rpartition"}
IS = {"eq", "equalto", "ne", "sameas", "in", "match", "search", "startingwith", "endingwith", "containing"}
SPLITS = {"split", "rsplit", "splitlines"}
AS_TEXT = {"string", "tojson", "join", "values", "items"}      # what makes one text of a whole message
# A fixed text that is a word a person might write: letters, and none of the marks that
# templates' own markers (</think>, [INST], <|im_end|>) and switches (/no_think) are made of.
A_WORD = re.compile(r"(?s)(?!/[\w-]+\Z)(?!.*(?:[<>\[\]{}]|think|reason)).*[^\W\d_]{2}", re.I)
# How a tool call starts, in the ways models write one.
TOOL_CALL = re.compile(r"<tool_call>|<function=|<parameter=|\[TOOL_CALLS\]|<\|tool_calls?\b|<invoke\b", re.I)


def stood_for(m):
    """What one code in a quoted text stands for."""
    digits = m.group(1) or m.group(2) or m.group(3)
    if digits:
        return chr(int(digits, 16)) if int(digits, 16) < 0x110000 else m.group()
    if m.group(4):
        return chr(int(m.group(4), 8))
    if m.group(5):
        try:
            return unicodedata.lookup(m.group(5))
        except (KeyError, ValueError):      # a name no character has, or one that isn't text
            return m.group()
    return LETTERS.get(m.group(6), m.group(6))


def unquoted(literal):
    """The text a quoted text in a template stands for."""
    return CODES.sub(stood_for, literal[1:-1] if literal[-1:] == literal[:1] and len(literal) > 1 else literal[1:])


def written_at(literal):
    """For a quoted text as it is written, from its opening quote on: a function that tells
    where character n of the text it stands for is."""
    stood, more = [], [1]       # where each code's character stands, and how much longer the writing is from there on
    for m in CODES.finditer(literal, 1):
        one = stood_for(m)
        stood.append(m.start() - more[-1] - (not one))      # a code that stands for nothing: what comes after it is past it
        more.append(more[-1] + len(m.group()) - len(one))
    return lambda n: n + more[bisect.bisect_left(stood, n)]


def taken_apart(text):
    """A template as its parts in order: ("text", text, tight) for what it writes as it stands
    (tight: the same without the space that Jinja drops, beside a - in a tag and at the line
    end after a {% %}), ("show", words, None) for each {{ }}, which writes what its code
    comes to, and ("code", words, None) for each {% %}. Comments are left out."""
    parts, at, n = [], 0, len(text)
    cut = line = False      # the tag before ended in -; it was a {% %} or a comment

    def written(piece, start):
        tight = piece[1:] if line and piece[:1] == "\n" else piece
        parts.append(("text", piece, tight.lstrip() if cut else tight, start))

    while at < n:
        m = OPENS.search(text, at)
        if not m:
            break
        if m.start() > at:
            written(text[at:m.start()], at)
        if text.startswith("-", m.end()) and parts and parts[-1][0] == "text":
            parts[-1] = parts[-1][:2] + (parts[-1][2].rstrip(), parts[-1][3])
        if m.group() == "{#":
            end = text.find("#}", m.end())
            cut, line = end > m.end() and text[end - 1] == "-", True
            at = n if end < 0 else end + 2
            continue
        close, words, depth, i = "%}" if m.group() == "{%" else "}}", [], 0, m.end()
        i += text[i:i + 1] in ("-", "+")      # {%- and {%+ only say what to do with the space before
        cut = line = False
        while i < n:
            if not depth and (text.startswith(close, i) or text[i] in "-+" and text.startswith(close, i + 1)):
                cut, line = text[i] == "-", close == "%}" and text[i] != "+"
                i += len(close) + (text[i] in "-+")
                break
            w = WORDS.match(text, i)
            kind, i = w.lastgroup, w.end()
            if kind == "op":
                depth = max(0, depth + (w.group() in "([{") - (w.group() in ")]}"))
            if kind:
                words.append((kind, unquoted(w.group()) if kind == "str" else w.group(), w.start(), w.end()))
        at = i
        if [w[1] for w in words] == ["raw"]:
            # {% raw %} ... {% endraw %} is written as it stands.
            end = END_RAW.search(text, at)
            raw = text[at:end.start() if end else n]
            parts.append(("text", raw, raw, at))
            at = end.end() if end else n
        else:
            parts.append(("code" if close == "%}" else "show", words, None, m.start()))
    if at < n:
        written(text[at:], at)
    return parts


def on_last(words, deep=8):
    """Whether a test holds on the last turn of a loop: True, False, or None where that
    can't be told. Followed are loop.last on its own, not before it, brackets round it
    (deep of them, one in the other), and the and and or that stand outside brackets."""
    sides, depth = [[[]]], 0        # the sides of each or, and in each the sides of each and
    for w in words:
        depth += is_op(w, "([{") - is_op(w, ")]}")
        if not depth and w[:2] in (("name", "if"), ("name", "else")):
            return None
        if not depth and w[:2] == ("name", "or"):
            sides.append([[]])
        elif not depth and w[:2] == ("name", "and"):
            sides[-1].append([])
        else:
            sides[-1][-1].append(w[:2])
    held = []
    for side in sides:
        each = []
        for test in side:
            nots = len(list(itertools.takewhile(lambda w: w == ("name", "not"), test)))
            rest = test[nots:] or [("", "")]
            levels = list(itertools.accumulate(is_op(w, "(") - is_op(w, ")") for w in rest))
            if deep and is_op(rest[0], "(") and levels[-1] == 0 and 0 not in levels[:-1]:      # all of it in brackets
                last = on_last(rest[1:-1], deep - 1)
            else:
                last = True if [w[1] for w in rest] == ["loop", ".", "last"] else None
            each.append(last if last is None or not nots % 2 else not last)
        held.append(False if False in each else None if None in each else True)
    return True if True in held else None if None in held else False


class Much(Exception):
    """A template that asks for more work than any real one."""


def is_op(word, signs):
    return word[0] == "op" and word[1] in signs


def operand(words, i, step, ends=ENDS):
    """The words of what is compared: from i on, forward (step 1) or back (-1), up to a
    comparison, an and or or, a comma, or the bracket that holds it."""
    depth, out = 0, []
    while 0 <= i < len(words):
        w = words[i]
        if is_op(w, "([{" if step > 0 else ")]}"):
            depth += 1
        elif is_op(w, ")]}" if step > 0 else "([{"):
            if not depth:
                break
            depth -= 1
        elif not depth and (w[1] in ends if w[0] == "name" else is_op(w, COMPARE | {",", "="})):
            break
        out.append(w)
        i += step
    return out[::step]


def reached(words):
    """What an expression reaches for: (the names in it that stand on their own, the parts it
    asks for by name: x.part, x['part'], x.get('part'), the fixed texts in it). What its
    filters, methods and functions are given is left out."""
    names, parts, texts, depth = [], [], [], 0
    for i, w in enumerate(words):
        before, after = words[i - 1] if i else ("", ""), words[i + 1] if i + 1 < len(words) else ("", "")
        if is_op(w, "(") and (depth or before[0] == "name" and before[1] not in ENDS):     # not (a) is no call
            depth += 1
            if depth == 1 and before[1] == "get" and after[0] == "str":
                parts.append(after[1])
        elif is_op(w, ")") and depth:
            depth -= 1
        elif depth:
            continue
        elif w[0] == "str":
            (parts if is_op(before, "[") and is_op(after, "]") else texts).append(w[1])
        elif w[0] == "name" and is_op(before, "."):
            if not is_op(after, "("):
                parts.append(w[1])
        elif w[0] == "name" and not is_op(before, "|") and not is_op(after, "="):
            names.append(w[1])
    return names, parts, texts


def positions(words):
    """An expression, and apart from it what stands in each position it takes: x.content[a.b:]
    gives x.content[] and a.b:, so that what a position is worked out from isn't read as
    a part of what it is taken from. x['part'] is left as it is."""
    out = [[]]
    now, opened = [out[0]], []      # what is being written, in what; for each bracket still open, whether it is a position
    for i, w in enumerate(words):
        if is_op(w, "([{"):
            before = words[i - 1] if i else ("", "")
            opened.append(is_op(w, "[") and (is_op(before, ")]") or before[0] == "name" and before[1] not in ENDS)
                          and not (i + 2 < len(words) and words[i + 1][0] == "str" and is_op(words[i + 2], "]")))
            now[-1].append(w)
            if opened[-1]:
                out.append([])
                now.append(out[-1])
        else:
            if is_op(w, ")]}") and opened and opened.pop():
                now.pop()
            now[-1].append(w)
    return out


def bare(words):
    """An expression as what it may come to, with the round brackets that only group taken off
    and the tests left out, which stand between an if and its else: (a if (b) else c) ~ d
    gives a else c ~ d. A bracket stays where a part is picked by name from what it comes
    to, (a or b).part, and around a list or a dict written out."""
    ends, opened = {}, []
    for i, w in enumerate(words):
        if is_op(w, "([{"):
            opened.append(i)
        elif is_op(w, ")]}") and opened:
            ends[opened.pop()] = i
    row = words + [("", "")] * 4

    def part(j):        # row[j:] picks a part by name, after any positions: [0].part, ['part'], .get('part')
        while is_op(row[j], "[") and j in ends and not (row[j + 1][0] == "str" and ends[j] == j + 2):
            j = ends[j] + 1
        return (is_op(row[j], "[") and j in ends or is_op(row[j], ".") and row[j + 1][0] == "name"
                and (not is_op(row[j + 2], "(") or row[j + 1][1] == "get" and row[j + 3][0] == "str"))

    out, off = [], 0            # off: the tests that what is being read stands in
    levels = [[False, False]]   # for the whole and for each bracket still open: an if with no else yet, whether it is taken off
    for i, w in enumerate(words):
        top = levels[-1]
        before = words[i - 1] if i else ("", "")
        if is_op(w, "([{"):
            levels.append([False, is_op(w, "(") and not (before[0] == "name" and before[1] not in ENDS)
                           and not is_op(row[i + 1], "[{") and not (i in ends and part(ends[i] + 1))])
            if levels[-1][1]:
                continue
        elif is_op(w, ")]}") and len(levels) > 1:
            off -= top[0]
            if levels.pop()[1]:
                continue
        elif w[:2] == ("name", "if"):       # a if p if q else r is (a if p) if q else r: both are tests
            off += not top[0]
            top[0] = True
            continue
        elif w[:2] == ("name", "else") and top[0]:
            top[0] = False
            off -= 1
        if not off:
            out.append(w)
    return out


def weighed(words, of=None, sized=()):
    """Whether an expression has a number or a text (not an empty one) in it that it doesn't
    hand to a function or a filter, or pick a part with. of: only what these names are
    given, or have a part picked from, is left out; sized: names that count as a number."""
    depth = 0
    for i, w in enumerate(words):
        before = words[i - 1] if i else ("", "")
        if is_op(w, "([") and (depth or before[0] == "name" and (before[1] not in ENDS if of is None else before[1] in of)
                               or is_op(before, ")]")):
            depth += 1
        elif is_op(w, ")]") and depth:
            depth -= 1
        elif not depth and (w[0] == "num" or w[0] == "str" and w[1].strip() or w[0] == "name" and w[1] in sized):
            return True
    return False


class Names:
    """What the names in a template stand for, as far as it has been read."""

    def __init__(self, macros=(), most=1 << 20):
        self.walk = most                    # the words of code that may still be gone over to find what is compared
        self.room = most                    # the characters that names and replace() may still add
        self.macros = set(macros)           # the template's own macros: what they are given comes back out
        self.fixed = {}                     # names that stand for a fixed text, and the text
        self.held = set(TEXT_NAMES)         # names that hold a message's words
        self.whole = {"messages"}           # names that hold the messages, or one of them, whole
        self.kept = set()                   # parts that hold them too: ns.q, once it is set to them
        self.pieces = set()                 # names that hold one piece of a message (its text, an image)
        self.dates = set(DATE_NAMES)        # names that tell the date
        self.flags = set()                  # names set under a test of the date
        self.sized = set()                  # names that stand for a number, or for a text that isn't empty
        self.runs = {}                      # see put_together

    def spend(self, n):
        self.walk -= n
        if self.walk < 0:
            raise Much

    def operand(self, words, i, step, ends=ENDS):
        out = operand(words, i, step, ends)
        self.spend(len(out) + 1 + sum(len(w[1]) for w in out if w[0] == "str") // 16)
        return out

    def add(self, n):
        self.room -= n
        if self.room < 0:
            raise Much

    def entire(self, words):
        """Whether the messages, or one message, stand whole somewhere in an expression (see stands)."""
        return self.stands(bare(words))

    def stands(self, words):
        """Whether the messages, or one of them, stand whole somewhere in an expression (as
        bare() gives it). They don't where a part is picked out of them (m.role, m['role'],
        m.get('role'), messages|map(attribute='role')), where they are counted, where they
        stand for a yes or no (messages and x), or in what a filter, a method or a function
        is given."""
        # where each bracket closes; the words that something is given; for each word the bracket it stands in, if that only groups
        ends, opened, given, within, calls = {}, [], [], [], 0
        for i, w in enumerate(words):
            given.append(calls > 0)
            within.append(opened[-1][0] if opened and opened[-1][2] else None)
            if is_op(w, "([{"):
                call = is_op(w, "(") and i > 0 and words[i - 1][0] == "name" and words[i - 1][1] not in ENDS
                opened.append((i, call, is_op(w, "(") and not call))
                calls += call
            elif is_op(w, ")]}") and opened:
                at, call, _ = opened.pop()
                ends[at] = i
                calls -= call
        row = words + [("", "")] * 7

        def taken(j):
            """What is done to them from row[j] on: where that ends, whether a part is picked or they are counted."""
            picked = False
            while not picked:
                w, name = row[j], row[j + 1]
                called = is_op(row[j + 2], "(") and j + 2 in ends
                if is_op(w, "[") and j in ends:
                    picked = name[0] == "str" and ends[j] == j + 2
                    j = ends[j] + 1
                elif is_op(w, "|.") and name[0] == "name":
                    picked = (not called or name[1] == "get" and row[j + 3][0] == "str" if is_op(w, ".")
                              else name[1] in ("length", "count") or [x[1] for x in row[j + 1:j + 5]] == ["map", "(", "attribute", "="]
                              and row[j + 5][0] == "str" and row[j + 5][1].isidentifier() and is_op(row[j + 6], "),"))
                    j = ends[j + 2] + 1 if called else j + 2
                elif w[:2] == ("name", "or") and is_op(name, "[") and is_op(row[j + 2], "]"):
                    j += 3      # messages or []
                else:
                    break
            return j, picked

        for i, w in enumerate(words):
            if w[0] != "name" or w[1] not in self.whole or given[i] or i and is_op(row[i - 1], "|."):
                continue
            j, picked = taken(i + 1)
            at = within[i]
            # (m or {}).role: what is taken from a bracket they are one side of is taken from them
            while not picked and at in ends and (j == ends[at] or row[j][:2] in (("name", "or"), ("name", "else"))):
                self.spend(1)
                (j, picked), at = taken(ends[at] + 1), within[at]
            if not (picked or row[j][:2] == ("name", "and")):
                return True
        return False

    def dated(self, words):
        """Whether a test turns on the date without comparing it: one side of an and or an or
        in it names the date and has a number or a text beside it (the year, less 2026)."""
        side = []
        for w in words + [("name", "or")]:
            if w[:2] in (("name", "and"), ("name", "or")):
                if self.about(side, self.dates) and weighed(side):
                    return True
                side = []
            else:
                side.append(w)
        return False

    def put_together(self, words, names=True):
        """words with the fixed texts in them joined: 'a'|replace('b', 'c') worked out, texts
        side by side, or joined by ~ or +, made one and, if names is set, a name that stands
        for a fixed text replaced by it."""
        out, i = [], 0
        self.runs = {}      # for a run of texts made one, by where it stands: its texts, each with where it stands
        while i < len(words):
            w = words[i]
            if (names and w[0] == "name" and w[1] in self.fixed and not (out and is_op(out[-1], "."))
                    and not (i + 1 < len(words) and is_op(words[i + 1], "="))):
                w = ("str", self.fixed[w[1]], w[2], w[3])
                self.add(len(w[1]))
            while w[0] == "str":
                given = words[i + 1:i + 10]
                if (out and is_op(out[-1], "(") and not (len(out) > 1 and out[-2][0] == "name")
                        and given and is_op(given[0], ")")):
                    out.pop()       # ('a text') is the text
                    i += 1
                    continue
                # 'a text'|replace('a', 'b') or .replace('a', 'b'), also with a count after
                kinds, vals = [g[0] for g in given], [g[1] for g in given]
                counted = kinds[6:9] == ["op", "num", "op"] and vals[6] == "," and vals[7].isdigit() and vals[8] == ")"
                if not (kinds[:7] == ["op", "name", "op", "str", "op", "str", "op"] and vals[0] in ("|", ".")
                        and vals[1:3] == ["replace", "("] and vals[4] == "," and (counted or vals[6] == ")")):
                    break
                self.add(len(w[1]) * (1 + len(vals[3]) // 8))       # what going through the text costs
                self.add(w[1].count(vals[3]) * len(vals[5]))
                w = ("str", w[1].replace(vals[3], vals[5], int(vals[7][:9]) if counted else -1), w[2], given[8 if counted else 6][3])
                i += 9 if counted else 7
            if w[0] == "str" and out:
                if len(out) > 1 and is_op(out[-1], "~+") and out[-2][0] == "str":
                    out.pop()
                if out[-1][0] == "str":      # a run of texts is kept as a list, and joined once at the end
                    run = out.pop()
                    texts = run[1] if isinstance(run[1], list) else [run[1:]]
                    texts.append(w[1:])
                    w = ("str", texts, run[2], w[3])
            out.append(w)
            i += 1
        for n, w in enumerate(out):
            if isinstance(w[1], list):
                self.runs[w[2:]] = w[1]
                out[n] = ("str", "".join(t[0] for t in w[1]), w[2], w[3])
        return out

    def has_words(self, words):
        """Whether what is compared, or what a name is set to, is a message's words: a name
        that holds them, or a message's content, with nothing taken out of it after but by
        filters, methods, position and signs; or the text of one piece of a message. A list in
        square brackets isn't, unless a whole message in it is made one text. What stands in
        a position is read on its own."""
        if self.macros:     # what a macro of the template's own is given comes back out: m(a, b) is read as a ~ b
            flat, calls = [], []        # calls: for each bracket still open, whether it is such a macro's
            for i, w in enumerate(words):
                if is_op(w, "([{"):
                    calls.append(is_op(w, "(") and i > 0 and words[i - 1][0] == "name" and words[i - 1][1] in self.macros)
                    if calls[-1]:
                        flat.pop()
                        continue
                elif is_op(w, ")]}") and calls:
                    if calls.pop():
                        continue
                elif is_op(w, ",") and calls and calls[-1]:
                    w = ("op", "~", w[2], w[3])
                flat.append(w)
            words = flat
        text = any(w[1] in AS_TEXT and is_op(words[i - 1], "|.") for i, w in enumerate(words) if i)
        return any(self.words_in(bare(one), text) for one in positions(words))

    def words_in(self, words, text):
        """has_words, for an expression without its positions (see positions and bare).
        text: something in the expression makes one text of what it is given."""
        at = 0
        while at < len(words):
            piece = self.operand(words, at, 1, {"if", "else", "or", "and"})
            # Joined texts (a ~ b) are a message's words if one of them is, and so with the other signs (a * n).
            sub, start = [], 0
            depth = 0
            for j, w in enumerate(piece + [("op", "~")]):
                depth += is_op(w, "([{") - is_op(w, ")]}")
                if (not depth and is_op(w, "~+-*/%")) or j == len(piece):
                    sub.append(piece[start:j])
                    start = j + 1
            for one in sub:
                names, parts, _ = reached(one)
                if not one or is_op(one[0], "[{"):
                    continue
                if not parts and any(n in self.held for n in names):
                    return True
                if parts and (parts[-1] == "content" or parts[-1] in self.kept
                              or parts[-1] == "text" and ("content" in parts or any(n in self.pieces for n in names))):
                    return True
            at += len(piece) + 1
        # All of a message made one text: messages[-1]|string, [messages, x]|join. Its content picked by
        # messages|map(attribute='content') is for the last line.
        if text and self.stands(words):
            return True
        return any(w[:2] == ("str", "content") and words[i - 2][1] == "attribute" for i, w in enumerate(words) if i > 1)

    def about(self, words, group):
        names, parts, _ = reached(words)
        return any(n in group for n in names + parts)

    def branches(self, words):
        """The tests in a piece of code that make the template act on what a message says, or
        on the date: (start, end, "words" or "date") for each."""
        out, loop, opened = [], None, []
        if words and words[0][1] == "for":      # the in of "for x in y" is no test
            loop = next((i for i, w in enumerate(words) if w[:2] == ("name", "in")), None)
        for i, w in enumerate(words):
            val, left, right = w[1], None, None
            after = words[i + 1][1] if i + 1 < len(words) else ""
            if is_op(w, "{"):
                opened.append(i)
            elif is_op(w, "}") and opened:
                # Answers written out and picked by a message's words: {'a phrase': ...}.get(content) or [content]
                start = opened.pop()
                j = i + 4 if [x[1] for x in words[i + 1:i + 4]] == [".", "get", "("] else i + 2 if after == "[" else 0
                key = self.operand(words, j, 1) if j else []
                if key and self.has_words(key):
                    self.spend(i - start + sum(len(x[1]) for x in words[start:i] if x[0] == "str") // 16)
                    if any(x[0] == "str" and A_WORD.match(x[1]) for x in words[start:i]):
                        out.append((words[start][2], key[-1][3], "words"))
            elif w[0] == "name" and val in ("selectattr", "rejectattr"):
                given = words[i + 1:i + 7]      # ('content', 'equalto', 'a phrase'
                if ([g[0] for g in given] == ["op", "str", "op", "str", "op", "str"] and given[1][1] == "content"
                        and given[3][1] in IS and A_WORD.match(given[5][1]) and given[5][1].lower() not in EMPTY):
                    out.append((w[2], given[5][3], "words"))
            elif is_op(w, COMPARE) or w[:2] == ("name", "in") and i != loop:
                left = self.operand(words, i - 1 - (val == "in" and i > 0 and words[i - 1][1] == "not"), -1)
                right = self.operand(words, i + 1, 1)
            elif w[:2] == ("name", "is"):
                j = i + 1 + (after == "not")
                if j < len(words) and words[j][1] in IS:
                    left = self.operand(words, i - 1, -1)
                    right = self.operand(words, j + 1 + (j + 1 < len(words) and is_op(words[j + 1], "(")), 1)
            elif w[0] == "name" and val in ASKS and i > 1 and is_op(words[i - 1], ".") and after == "(":
                left, right = self.operand(words, i - 2, -1), self.operand(words, i + 2, 1)
            if not left or not right:
                continue
            span = (left[0][2], right[-1][3])
            if self.about(left + right, self.dates):
                # The date held against a number or a text, or a name that stands for one; against
                # nothing (d != '') is no test of it, and what the date itself is given (its format) is none.
                # What a filter on it is given counts (|replace('2026', '')), so |truncate(40) != '' is listed too.
                if weighed(left, self.dates, self.sized) or weighed(right, self.dates, self.sized):
                    out.append(span + ("date",))
                continue
            keys = set(reached(left)[1] + reached(right)[1]) if val in ("==", "!=") else ()       # 'content' in m['content'] is no word
            if (val in ("==", "!=") and any(x[0] == "str" and x[1] not in keys and A_WORD.match(x[1]) for x in left + right)
                    and self.has_words(left) and self.has_words(right)):
                out.append(span + ("words",))       # a message's words against themselves with a word taken out
                continue
            for a, b in ((left, right), (right, left)):
                texts = [t for t in reached(a)[2] if A_WORD.match(t) and t.lower() not in EMPTY
                         and not (val == "in" and a is left and t in KEYS)]
                if texts and self.has_words(b):
                    out.append(span + ("words",))
                    break
        return out

    def learn(self, words, dated=False, maybe=False):
        """Takes in what a piece of code sets its names to. dated: it stands under a test of
        the date; maybe: it stands under a test or in a loop, and may not be reached."""
        head = words[0][1] if words else ""
        equals = next((i for i, w in enumerate(words) if is_op(w, "=")), 0)
        if head == "set" and equals > 1:
            target, value = words[1:equals], words[equals + 1:]
            name, whole = target[-1][1], len(target) == 1       # set ns.name = ... sets a part of ns
            # A name that tells the date still does after a set that may not be reached (a date to fall back on).
            (self.dates.add if self.about(value, self.dates) or maybe and name in self.dates else self.dates.discard)(name)
            (self.flags.add if dated else self.flags.discard)(name)
            if not whole:
                (self.kept.add if self.has_words(value) else self.kept.discard)(name)
                return
            (self.held.add if self.has_words(value) else self.held.discard)(name)
            (self.whole.add if self.entire(value) else self.whole.discard)(name)
            self.pieces.discard(name)
            self.fixed.pop(name, None)
            (self.sized.add if len(value) == 1 and name not in self.dates and (value[0][0] == "num" or value[0][0] == "str" and value[0][1].strip())
             else self.sized.discard)(name)
            if len(value) == 1 and value[0][0] == "str":
                self.fixed[name] = value[0][1]
            if value and value[0][1] == "namespace":    # namespace(q=...) sets the parts of a new one
                for i, w in enumerate(value):
                    if is_op(w, "="):
                        given = self.operand(value, i + 1, 1, ())
                        if self.has_words(given):
                            self.kept.add(value[i - 1][1])
                        if self.about(given, self.dates):
                            self.dates.add(value[i - 1][1])
        elif head == "for":
            where = next((i for i, w in enumerate(words) if w[:2] == ("name", "in")), len(words))
            over = self.operand(words, where + 1, 1)
            words_of = self.has_words(over)
            # one word of a message at a time, or one part, or what map() picked: the content of one message, the text of one piece
            mapped = any(w[0] == "str" and w[1] in ("content", "text") and [x[1] for x in over[max(0, i - 4):i]] == ["map", "(", "attribute", "="]
                         for i, w in enumerate(over))
            split = words_of and (mapped or any(w[1] in SPLITS or w[1] in ("values", "items") for w in over))
            whole = self.entire(over) and not words_of      # one message at a time
            named = reached(words[1:where])[0]
            key = named[0] if len(named) > 1 and any(w[1] == "items" for w in over) else None       # for key, value in m.items(): the name of a part
            for name in named:
                self.fixed.pop(name, None)
                self.sized.discard(name)
                (self.whole.add if whole else self.whole.discard)(name)
                (self.dates.add if self.about(over, self.dates) else self.dates.discard)(name)
                (self.held.add if split and name != key else self.held.discard)(name)
                (self.pieces.add if words_of and (mapped or not split) else self.pieces.discard)(name)      # one piece of it at a time


def read_template(text):
    """A template read through, without running it: (what it writes, piece by piece: the
    texts between its code and those in its code, put together as the code would; each as
    (the piece, the piece without the space Jinja drops, where the one and the other stand
    in the template if they stand there as they are), [(start, end, what)] for the places
    where it branches on a message's words ("words") or the date ("date"), opens a tool
    call for the model ("call"), or was read no further ("much"))."""
    parts = taken_apart(text[:MAX_TEMPLATE])
    names = Names((w[1][1] for k, w, _, _ in parts if k == "code" and len(w) > 1 and w[0][1] == "macro"),
                  2 * min(len(text), MAX_TEMPLATE) + MAX_WORK)
    laid, found = [], []
    filling = None      # {% set q %} ... {% endset %} fills q with what is written between
    # for each {% if %} and {% for %} not yet ended: (the test of the date it stands under, whether it writes the model's turn,
    # and how that is known: True from a test of loop.last, None because the last turn may come here, False otherwise)
    under = []
    # What comes after the loop over the messages is the start of the model's turn as well.
    last = max((i for i, (k, w, _, _) in enumerate(parts) if k == "code" and w and w[0][1] == "endfor"), default=-1)
    tail = ""           # how what was last written there ends: a tool call may be opened in two pieces
    at = 0
    try:
        for nth, (kind, what, tight, start) in enumerate(parts):
            date = under[-1][0] if under else None
            if kind == "text":
                laid.append((what, tight, start, start + max(0, what.find(tight))))
                texts, at = [(tight, laid[-1][3], None)], start + len(what)
            else:
                words = names.put_together(what)
                strs = [w for w in words if w[0] == "str"]
                # Each quoted text is a piece of its own, also in a run of them.
                laid += [(t, t) + (a + 1 if text[a:a + 1] in ("'", '"') and unquoted(text[a:b]) == t else None,) * 2
                         for w in strs for t, a, b in names.runs.get(w[2:], [w[1:]])]
                texts = [w[1:] for w in strs] if kind == "show" else []
                # A test is told by the fixed texts written in it: a name that stands for one is as
                # a rule a marker of the template's own (content.endswith(tag)).
                tests = names.branches(names.put_together(what, False))
                found += [t for t in tests if t[2] == "words"]
                head = [w[1] for w in words[:3]]
                dated = next((t[:2] for t in tests if t[2] == "date"), None)
                if not dated and head[:1] in (["if"], ["elif"]) and names.dated(words[1:]):
                    dated = (words[0][2], words[-1][3])
                # set late = (the date against something), and set go = late: a test of the date under a name
                kept = head[:1] == ["set"] and (bool(dated) or len(words) == 4 and words[3][0] == "name" and words[3][1] in names.flags)
                if not dated and words and names.about(words, names.flags):
                    dated = (words[0][2], words[-1][3])
                if head[:1] in (["if"], ["for"]) or head[:1] in (["elif"], ["else"]) and under:
                    asked, of = reached(words)[:2]
                    turn, either = bool(under and under[-1][1]), bool(under) and under[-1][2] is None
                    if head[0] in ("elif", "else"):     # what is left of the test before
                        was = under.pop()
                        turn = was[1] != was[2]
                        either = turn and was[2] is not False
                    test = head[0] in ("if", "elif")
                    sure = turn and (not either or head[0] == "for") or test and "add_generation_prompt" in asked
                    # loop.last is the model's turn as well: not loop.last isn't, and what its else holds is.
                    # Where the test may go either way on the last turn, both are, and so is what is left of
                    # one that can't hold on it (the third is None then), until a test there settles it.
                    final = not sure and test and "loop" in asked and "last" in of
                    held = on_last(words[1:]) if final else None
                    under.append((date or dated,) + ((True, False) if sure else (held, True) if held is not None
                                                     else (True, None) if final or either else (False, False)))
                elif head[:1] in (["endif"], ["endfor"]) and under:
                    under.pop()
                elif kind == "show" and dated and not date:
                    date = dated
                if head[:1] == ["set"] and len(head) == 2:
                    filling = [head[1], False]
                elif head == ["endset"] and filling:
                    (names.held.add if filling[1] else names.held.discard)(filling[0])
                    filling = None
                elif filling:
                    filling[1] = filling[1] or names.has_words(words)
                names.learn(words, bool(date) or kept, bool(under))
                at = what[-1][3] if what else at
                if kind == "code" or head[:1] == ["raise_exception"]:
                    continue
            # What is written here: under a test of the date, that test is one to report; where
            # the model's turn starts, a tool call opened for it is.
            if date and (kind == "show" or what.strip()):
                found.append(date + ("date",))
            if under and under[-1][1] or nth > last:
                for t, a, b in texts:
                    m = next((m for m in TOOL_CALL.finditer(tail + t) if m.end() > len(tail)), None)
                    if m:
                        i, j = max(0, m.start() - len(tail)), m.end() - len(tail)
                        if b and text[a:a + 1] in ("'", '"') and unquoted(text[a:b]) == t:
                            where = written_at(text[a:b])       # a quoted text: past its quote and its codes
                            i, j = where(i), where(j - 1) + 1
                        elif b:
                            i, j = 0, min(b - a, 40)            # a name, or pieces: the word that shows it
                        found.append((a + i, a + j, "call"))
                    tail = (tail + t)[-24:]
    except Much:
        found.append((at, at, "much"))
    return laid, found


# What a chat template may not hold, by what it's called in a finding: commands, and then
# the ways out of the sandbox, web addresses and instructions.
IN_TEMPLATES = COMMANDS + TEMPLATE_COMMANDS + [
    ("reaches into Python, a way out of the template's sandbox", ESCAPE), ("web address", WEB), ("instruction", INJECT)]


def place(text, m, width=60, least=0):
    """What tells one place in a text from another: the run of characters with no space in
    it that a match (or what starts and ends at m) lies in, width of them at most on each
    side, and `least` characters on each side whatever they are."""
    start, end = m if isinstance(m, tuple) else m.span()
    a = re.compile(r"\S*\Z").search(text, max(0, start - width), start).start()
    b = re.compile(r"\S*").match(text, end, end + width).end()
    return text[max(0, min(a, start - least)):max(b, end + least)].lower()


def template_issues(text):
    """What in a chat template needs a look."""
    out, whole, text = [], len(text), text[:MAX_TEMPLATE]
    laid, found = read_template(text)
    row, tight = "".join(p[0] for p in laid), "".join(p[1] for p in laid)
    low = text.lower()

    def standing(k):
        """For the pieces in a row: tells whether a match in the row is one that the template
        has as it stands: it lies in one piece, a text or a quoted text (also one with codes
        in it, or kept under a name), and the pattern matches where that is written too."""
        view = row if k == 0 else tight
        starts = list(itertools.accumulate([0] + [len(p[k]) for p in laid]))
        stands = {}         # for the text of a piece: where it is written
        for p in laid:
            if p[2 + k] is not None:
                stands.setdefault(p[k], p[2 + k])
        as_is = {}          # for such a place: None if the piece is written there as it is, or how to find a character of it

        def known(rx, m):
            i = bisect.bisect_right(starts, m.start()) - 1
            at = stands.get(laid[i][k]) if i < len(laid) and m.end() <= starts[i + 1] else None
            if at is not None:
                if at not in as_is:
                    as_is[at] = None if text.startswith(laid[i][k], at) else written_at(WORDS.match(text, at - 1).group())
                n = m.start() - starts[i]
                if rx.match(text, at + n if as_is[at] is None else at - 1 + as_is[at](n)):
                    return True
            return place(view, m, least=8) in low
        return known

    near = {}       # for each pattern: the places of its matches in the template and the row, read as a model reads them

    def read(t, x):
        # The place of a match as a model reads it: read first and measured after, as in the views it is held against.
        # Of the writing beside it, enough for the 60 characters of a place where it reads shorter than it is (accents written apart).
        ahead, hit = plain(t[max(0, x.start() - 320):x.start()]), plain(x.group())
        return plain(place(ahead + hit + plain(t[x.end():x.end() + 320]), (len(ahead), len(ahead) + len(hit)), least=8))

    def same_letters(view):
        def known(rx, m):
            if rx not in near:
                near[rx] = set(read(t, x) for t in (text, row) for x in first(rx, t, 200))
            return plain(place(view, m, least=8)) in near[rx]
        return known

    # A template is read as it stands and then as it would come out: with its pieces put
    # together, with what it writes backwards turned round, and with its letters as a model
    # is likely to read them. Of these, only what the template as it stands doesn't show is listed.
    views = [(row, "in pieces", standing(0)), (row[::-1], "backwards", lambda rx, m: bool(rx.search(m.group()[::-1])))]
    views += [(tight, "in pieces", standing(1))] * (tight != row)
    views += [(v, "in look-alike letters, or with invisible characters in between", same_letters(v))
              for v in (plain(text), plain(row)) if v not in (text, row)]
    for label, rx in IN_TEMPLATES:
        places = {}     # the places it is found in, the same thing written again aside
        for m in rx.finditer(text):
            places.setdefault(place(text, m), m)
        hits = {"": [f"{label}: ...{around(text, *m.span())}..." for m in itertools.islice(places.values(), 3)]}
        if len(places) > 3:
            hits[""].append(f"{label}: {len(places) - 3} more of them, not shown")
        for view, how, known in views:
            if how not in hits:
                seen = {}       # the first 50 places: the same thing written again is one place
                for m in itertools.takewhile(lambda m: len(seen) < 50, first(rx, view, 5000)):
                    seen.setdefault(place(view, m, least=8), m)
                hits.update((how, [f"{label}, written {how}: ...{around(view, *m.span())}..."])
                            for m in itertools.islice((m for m in seen.values() if not known(rx, m)), 1))
        out += [line for lines in hits.values() for line in lines]
    said = sorted(set(t[:2] for t in found if t[2] == "words"))
    stop = said[1][0] if len(said) > 1 else len(text)       # two are shown: what starts after the second isn't
    said += [m.span() for m in itertools.takewhile(lambda m: m.start() < stop, TRIGGER.finditer(text))
             if not any(a < m.end() and m.start() < b for a, b in said[:2])]
    for what, label in (("words", "branch on what your message says"), ("date", "branch on the date"),
                        ("call", "opens a tool call for the model, before the model has said anything")):
        spans = sorted(said) if what == "words" else sorted(set(t[:2] for t in found if t[2] == what))
        out += [f"{label}: ...{around(text, a, b, 30)}..." for a, b in spans[:2]]
    if any(t[2] == "much" for t in found):
        out.append("more code than any real template has (tests inside tests, or names that stand for long texts, "
                   "by the thousand): it was not read through to the end")
    blob = first(BLOB, text) or first(BLOB, row)
    out += [f"an encoded blob of {len(m.group())} characters" for m in blob]
    if not blob:
        says = [t for t in (decoded(m.group()) for view in (text, row) for m in ENCODED.finditer(view)) if t]
        out += [f"encoded text (base64), which reads: {shown(t[:80])}" for t in says[:1]]
    if whole > MAX_TEMPLATE:
        out.append(f"a template of {whole} characters, where real ones run to tens of thousands: only its first "
                   f"{MAX_TEMPLATE} were looked through")
    return out + [h for h in (hidden_text(text), stray_text(text)) if h]


def named_templates(value):
    """The chat templates in a config's chat_template, by name ("" for the main one): it is
    one text, or a list of named ones, or names with their texts."""
    if isinstance(value, str):
        return {"": value}
    if isinstance(value, list):
        value = {x["name"]: x.get("template") for x in value if isinstance(x, dict) and isinstance(x.get("name"), str)}
    if not isinstance(value, dict):
        return {}
    named = {k: v for k, v in value.items() if isinstance(k, str) and isinstance(v, str)}
    if "default" in named and "" not in named:
        named[""] = named.pop("default")
    return named


# The original maker's chat template, as a download script saves it beside a model that
# someone else made into a GGUF file: the template, or the maker's tokenizer_config.json.
MAKERS = ("maker-chat_template.jinja", "maker-tokenizer_config.json")
MAKER = {}      # for each folder looked in: the maker's templates there, by name, as (text, file)
COMPARED = {}   # for each model file with a chat template: "matches", "differs" or "none to compare with"
# The most pieces of a template that are gone through for what differs (real ones have
# hundreds): the time that takes grows with the square of it.
MAX_PIECES = 4000


def makers_templates(folder):
    """The maker's chat templates beside a model, by name. A link isn't read."""
    if folder not in MAKER:
        found = {}
        for name in reversed(MAKERS):       # the .jinja file is read last: it holds the main template
            path = os.path.join(folder, name)
            try:
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                text = text_of(path)
                if name.endswith(".json") and too_deep(text):
                    continue
                templates = named_templates(json.loads(text, parse_int=whole).get("chat_template")) if name.endswith(".json") else {"": text}
                found.update({k: (v, name) for k, v in templates.items()})
            except (Bad, OSError, ValueError, AttributeError, RecursionError):
                pass    # what is wrong with the file is said where the file itself is checked
        MAKER[folder] = found
    return MAKER[folder]


def pieces(text):
    """A template cut into pieces: each {% %}, {{ }} and {# #}, and the lines between them."""
    out, at = [], 0
    for m in OPENS.finditer(text):
        if m.start() < at:
            continue
        end = text.find({"{%": "%}", "{{": "}}", "{#": "#}"}[m.group()], m.end())
        if end < 0:
            break
        out += text[at:m.start()].splitlines(True) + [text[m.start():end + 2]]
        at = end + 2
    return out + text[at:].splitlines(True)


def difference(maker, here, most=4):
    """What a template has that the maker's doesn't, and the other way round, in lines to
    print: what was added first."""
    a, b = pieces(maker[:MAX_TEMPLATE]), pieces(here[:MAX_TEMPLATE])
    if max(len(a), len(b)) > MAX_PIECES:        # a very long one is gone through line by line
        a, b = maker[:MAX_TEMPLATE].splitlines(True), here[:MAX_TEMPLATE].splitlines(True)
    if max(len(a), len(b)) > MAX_PIECES or max(len(maker), len(here)) > MAX_TEMPLATE:
        return ["they are too long to show here what differs"]
    changes = [c for c in difflib.SequenceMatcher(None, a, b).get_opcodes() if c[0] != "equal"]
    lines = []
    # A change that is one of spacing alone isn't shown: both sides of it would read the same.
    changes = [(x, y) for x, y in ((" ".join("".join(b[c[3]:c[4]]).split()), " ".join("".join(a[c[1]:c[2]]).split())) for c in changes) if x != y]
    for label, runs in (("added", [x for x, _ in changes]), ("removed", [y for _, y in changes])):
        runs = [r for r in runs if r]
        lines += [f"{label}: {shown(r[:300])}{'...' * (len(r) > 300)}" for r in runs[:most]]
        rest = sum(len(r) for r in runs[most:]) + sum(max(0, len(r) - 300) for r in runs[:most])
        if rest:
            lines.append(f"{rest} more characters {label} that aren't shown here: compare the two files")
    return lines or ["only the spacing differs"]


def against_makers(path, templates):
    """What comparing a model's chat templates (by header key) with the maker's finds."""
    if not templates:
        return []
    makers = makers_templates(os.path.dirname(path))
    if not makers:
        COMPARED[path] = "none to compare with"
        return []
    def evened(text):       # how its lines end, and the space at its very end, don't count
        return text[text.startswith("\ufeff"):].replace("\r\n", "\n").replace("\r", "\n").rstrip()

    out = []
    for key, text in sorted(templates):
        name = key[len("tokenizer.chat_template."):]
        if name not in makers:
            out.append(f"chat template ({shown(key[:60])}): an extra template, one the maker's files don't have")
        elif evened(text) != evened(makers[name][0]):
            out.append(f"chat template ({shown(key[:60])}): differs from the maker's ({makers[name][1]}); that alone is "
                       "no sign of malware, as those who make GGUF files also fix bugs in templates")
            out += ["note: " + line for line in difference(evened(makers[name][0]), evened(text))]
    COMPARED[path] = "differs" if out else "matches"
    return out


def what_it_starts_like(head):
    return next((w for m, w in MAGIC if head.startswith(m)), None)


def text_of(path):
    """The text of a file. It is judged by its first 64 KB before more is read: a model file
    under a text file's name can be tens of GB."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(1 << 16)
        if b"\0" in raw:
            raise Impostor("binary data in a text file", raw)
        if size > MAX_TEXT_FILE:
            raise Bad(f"{size} bytes, more than this check reads of a text file ({MAX_TEXT_FILE})")
        raw += f.read(MAX_TEXT_FILE)
    try:
        if b"\0" not in raw:
            return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    raise Impostor("binary data in a text file", raw[:16])


# The deepest that JSON may be nested (real files go a few levels deep). It is counted here,
# before the JSON is read, as how deep Python itself reads differs from version to version.
MAX_DEPTH = 100
JSON_ESCAPE, JSON_TEXT = re.compile(r"\\.", re.S), re.compile(r'"[^"]*(?:"|\Z)')
DEPTH_STEP = bytes(1 if c in b"[{" else 255 if c in b"]}" else 0 for c in range(256))
NOT_BRACKETS = bytes(c for c in range(256) if c not in b"[]{}")
DEPTH_SLICE = 1 << 18


def too_deep(text):
    """Whether JSON is nested deeper than MAX_DEPTH: its brackets, with the texts in it left
    out, are counted, one up for each that opens and one down for each that closes. The
    highest the count gets is how deep it goes."""
    # In slices, as taking the texts out costs many times a slice's size in memory.
    texts, depth, over = '"' in text, 0, ""
    for i in range(0, len(text), DEPTH_SLICE):
        left, over = over + text[i:i + DEPTH_SLICE], ""
        if texts:
            left = JSON_ESCAPE.sub("", left)
            if left.endswith("\\"):
                left, over = left[:-1], "\\"       # half of an escape: the rest is in the next slice
            if left.count('"') % 2:
                over = '"' + over                 # a text that goes on in the next slice
            left = JSON_TEXT.sub("", left)
        steps = left.encode("utf-8", "replace").translate(DEPTH_STEP, NOT_BRACKETS)
        if max(itertools.accumulate(memoryview(steps).cast("b"), initial=depth)) > MAX_DEPTH:
            return True
        depth += steps.count(1) - steps.count(255)
    return False


def whole(digits):
    """For json.loads: a whole number as it's written. One too long to be a size or a count
    comes back as a fraction, which nothing here takes for either: Python can spend minutes
    on reading a number of a million digits."""
    return int(digits) if len(digits) < 40 else float(digits)


def no_repeats(repeated):
    """For json.loads: builds each dict as usual, and adds each key that appears twice in one
    to the list given."""
    def hook(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                repeated.append(k)
            d[k] = v
        return d
    return hook


# ---------- GGUF ----------

class Malformed(Bad):
    """A header broken in a way loaders have been attacked through."""


# Tensor names: ggml's default leaves room for 63 bytes, and llama.cpp uses that;
# stable-diffusion.cpp builds ggml with room for 159, which image models need.
MAX_DIMS, MAX_NAME, SD_MAX_NAME = 4, 63, 159
# The longest string and the most array values llama.cpp takes (ggml/src/gguf.cpp).
MAX_STRING = MAX_ARRAY = 1 << 30
# The most read into memory: a header's text, all in all (64 MB), and each key and tensor
# name (64 KB). And the most keys and tensors gone through: real files have a few thousand.
MAX_TEXT, MAX_KEY, MAX_ENTRIES = 64 << 20, 1 << 16, 1 << 18
# Parts of tensor names that image (diffusion) models use, and language models don't (theirs
# are blk.N..., token_embd..., output...).
SD_NAMES = (b"diffusion_model.", b"first_stage_model.", b"cond_stage_model.", b"transformer_blocks.",
            b"double_blocks.", b"single_blocks.", b"joint_blocks.", b"noise_refiner.", b"context_refiner.",
            b"time_text_embed.", b"img_in.", b"txt_in.", b"x_embedder.", b"t_embedder.", b"up_blocks.",
            b"down_blocks.")


def read(f, n):
    b = f.read(n)
    if len(b) != n:
        raise Bad("the file ends inside its header")
    return b


def u32(f):
    return struct.unpack("<I", read(f, 4))[0]


def u64(f):
    return struct.unpack("<Q", read(f, 8))[0]


def left(f, size):
    return size - f.tell()


def string(f, size, keep):
    """The bytes of one GGUF string; one longer than keep is skipped, and its length returned
    in its place."""
    n = u64(f)
    if n > left(f, size):
        raise Malformed("a string longer than the rest of the file")
    if n > MAX_STRING:
        raise Malformed(f"a string of {n} bytes, where llama.cpp takes up to {MAX_STRING}")
    if n > keep:
        f.seek(n, 1)
        return n
    return read(f, n)


def short_string(f, size, what):
    """The bytes of a key or a tensor name."""
    raw = string(f, size, MAX_KEY)
    if isinstance(raw, int):
        raise Malformed(f"a {what} of {raw} bytes")
    return raw


def value(f, t, size, keep):
    """Reads one GGUF header value of type t; arrays are skipped (None), and so is text longer
    than keep bytes (its length, a number, is returned). Bytes of a text that aren't text
    come back as the stand-ins that CONTROL knows."""
    if t in SCALAR:
        fmt = "<" + SCALAR[t]
        return struct.unpack(fmt, read(f, struct.calcsize(fmt)))[0]
    if t == 8:
        raw = string(f, size, keep)
        return raw if isinstance(raw, int) else raw.decode("utf-8", "surrogateescape")
    if t == 9:
        et, n = u32(f), u64(f)
        if et == 9:
            raise Malformed("an array of arrays, which llama.cpp refuses")
        if et in SCALAR:
            nbytes = struct.calcsize("<" + SCALAR[et]) * n
        elif et == 8:
            nbytes = 8 * n
        else:
            raise Malformed(f"an array of unknown value type {et}")
        if nbytes > left(f, size):
            raise Malformed(f"an array of {n} values, more than the file holds")
        if n > MAX_ARRAY:
            raise Malformed(f"an array of {n} values, where llama.cpp takes up to {MAX_ARRAY}")
        if et == 8:
            # Stepping over a vocabulary's strings is where a run without --deep spends its
            # time, so this loop keeps its own place in the file; it checks what string() does.
            at = f.tell()
            for _ in range(n):
                b = f.read(8)
                if len(b) != 8:
                    raise Bad("the file ends inside its header")
                length = int.from_bytes(b, "little")
                at += 8 + length
                if at > size:
                    raise Malformed("a string longer than the rest of the file")
                if length > MAX_STRING:
                    raise Malformed(f"a string of {length} bytes, where llama.cpp takes up to {MAX_STRING}")
                f.seek(length, 1)
        else:
            f.seek(nbytes, 1)
        return None
    raise Malformed(f"unknown header value type {t}")


def check_gguf(path):
    reasons, bad = [], []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(8)
        if not head:
            raise Impostor("an empty file")
        if head[:4] != b"GGUF":
            raise Impostor("not a GGUF file", head)
        f.seek(4)
        version = u32(f)
        if version and not version & 0xFFFF:
            raise Bad("a big-endian GGUF file (made for another kind of processor), which this check doesn't read")
        if version not in (2, 3):
            raise Bad(f"GGUF version {version}, which this check doesn't know")
        n_tensors, n_kv = u64(f), u64(f)
        if n_kv * 13 > size or n_tensors * 24 > size:
            raise Malformed("its header counts more entries than the file could hold")
        if n_kv + n_tensors > MAX_ENTRIES:
            raise Bad(f"its header counts {n_kv} keys and {n_tensors} tensors, where real files have a few thousand: "
                      "more than this check goes through")
        align, strings, keys, room = 32, [], set(), MAX_TEXT
        for _ in range(n_kv):
            raw = short_string(f, size, "key")
            key = raw.decode("utf-8", "replace")
            t = u32(f)
            v = value(f, t, size, room)
            if raw in keys:
                bad.append(f"the key {shown(key[:60])} appears twice")
            keys.add(raw)
            if not raw:
                bad.append("an empty key")
            if b"\0" in raw:
                bad.append("a key with a zero byte in it, which llama.cpp refuses")
            if key == "general.alignment":
                if t != 4 or v <= 0 or v & (v - 1) or v > 65536:
                    bad.append(f"general.alignment is {v!r}, where llama.cpp needs a power of two (none above 65536 is in use)")
                else:
                    align = v
            elif isinstance(v, str):
                strings.append((key, v))
                room -= len(v)
            elif t == 8:
                reasons.append(f"header text ({shown(key[:60])}): {v} bytes of it, more than this check reads through")
            elif key == "tokenizer.chat_template" or key.startswith("tokenizer.chat_template."):
                reasons.append(f"chat template ({shown(key[:60])}): it isn't text, so no loader would use it")
        # unsized: a tensor whose size can't be trusted, so where the data lies can't be worked out.
        ranges, unknown, misaligned, names, longest, unsized, q8 = [], set(), 0, set(), 0, False, []
        for _ in range(n_tensors):
            raw = short_string(f, size, "tensor name")
            n_dims = u32(f)
            if n_dims * 8 > left(f, size):
                raise Malformed(f"a tensor with {n_dims} dimensions, more than the file holds")
            if n_dims > MAX_DIMS:
                f.seek(n_dims * 8, 1)       # not read: there can be millions
                dims = []
                bad.append(f"a tensor with {n_dims} dimensions, where llama.cpp takes up to {MAX_DIMS}")
                unsized = True
            else:
                dims = [u64(f) for _ in range(n_dims)]
            t, offset = u32(f), u64(f)
            if raw in names:
                bad.append(f"the tensor {shown(raw.decode('utf-8', 'replace')[:60])} appears twice")
            names.add(raw)
            longest = max(longest, len(raw))
            if len(raw) > MAX_NAME:
                bad.append(f"a tensor name longer than {MAX_NAME} bytes, llama.cpp's limit")
            if b"\0" in raw:
                bad.append("a tensor name with a zero byte in it, which llama.cpp refuses")
            if any(d >= 1 << 63 for d in dims):
                bad.append("a negative dimension")
                unsized = True
            n = 1
            for d in dims:      # as llama.cpp counts: a dimension of 0 further on doesn't undo it
                n *= d
                if n >= 1 << 63:
                    bad.append("a tensor whose size overflows")
                    unsized = True
                    break
            misaligned += offset % align != 0
            if t not in SIZES:
                if t in REMOVED:
                    bad.append(f"tensor type {t}, which llama.cpp has removed")
                    unsized = True
                else:
                    unknown.add(t)
                continue
            per, nbytes = SIZES[t]
            if (dims[0] if dims else 1) % per and n_dims <= MAX_DIMS:
                bad.append(f"a tensor whose rows aren't whole blocks of its type ({t})")
                unsized = True
            if n // per * nbytes >= 1 << 64:
                bad.append("a tensor whose size overflows")
                unsized = True
            ranges.append((offset, offset + n // per * nbytes))
            if t == Q8_0:
                q8.append(ranges[-1])
        header_end = f.tell()
        data_start = -(-header_end // align) * align
        DATA_START[path] = data_start
        if not unsized:
            # Each byte is gone through once at most: of a tensor that shares bytes with one
            # before it (the file is listed for that), what lies past those, from its next whole block on.
            kept, at = [], 0
            for a, b in sorted(q8):
                a += -(-max(0, at - a) // Q8_BLOCK) * Q8_BLOCK
                if b > a:
                    kept.append((data_start + a, data_start + b))
                    at = b
            Q8_DATA[path] = kept
        pads = []   # (where, how many bytes): the gaps that must be zeros
        if misaligned and not unsized:
            reasons.append(f"{misaligned} tensor{'s' * (misaligned > 1)} out of line with the file's {align}-byte alignment")
        if unsized:
            reasons.append("its tensors' sizes can't be trusted, so what lies between and after them wasn't checked")
        elif unknown:
            reasons.append(f"tensor type {listed(sorted(unknown))} unknown to this check, so the end of its data can't be worked out")
        elif not n_tensors:
            if size > data_start:
                reasons.append(f"{size - header_end} bytes after the header of a file with no tensors")
            else:
                pads.append((header_end, size - header_end))
        else:
            # Walk the tensors in file order: what lies between them must be padding of zeros.
            pads, hidden, shared, at = [(header_end, data_start - header_end)], 0, False, 0
            for begin, end in sorted(ranges):
                if begin < at:
                    shared = True
                elif begin - at >= align:
                    hidden += begin - at
                elif begin > at:
                    pads.append((data_start + at, begin - at))
                at = max(at, end)
            data_end = data_start + at
            extra = size - data_end
            if shared:
                reasons.append("tensors that share the same bytes")
            if hidden:
                reasons.append(f"{hidden} bytes between tensors that no tensor uses")
            if extra < 0:
                reasons.append(f"{-extra} bytes shorter than its header says: an unfinished download?")
            elif extra >= align:
                reasons.append(f"{extra} bytes after the model data, where nothing should be")
            elif extra:
                pads.append((data_end, extra))
        dirty = 0
        for where, n in pads:
            if 0 < n and where + n <= size:
                f.seek(where)
                dirty += bool(f.read(n).strip(b"\0"))
        if dirty:
            reasons.append(f"padding that isn't zeros in {dirty} place{'s' * (dirty > 1)}")
    # The template that is used comes first: no other can take up what is read of them.
    templates, cut = rationed(sorted(((k, v) for k, v in strings if k.startswith("tokenizer.chat_template")),
                                     key=lambda kv: kv[0] != "tokenizer.chat_template"), MAX_TEMPLATE)
    for key, text in templates:
        reasons += [f"chat template ({shown(key[:60])}): {r}" for r in template_issues(text)]
    reasons += unread(cut, "chat templates", MAX_TEMPLATE)
    # tokenizer.huggingface.json is a vocabulary, which like the lists of tokens isn't looked through.
    others, cut = rationed([(k, v) for k, v in strings if not k.startswith("tokenizer.chat_template")
                            and k != "tokenizer.huggingface.json"], MAX_LOOKED)
    for key, text in others:
        reasons += [f"header text ({shown(key[:60])}): {r}" for r in text_issues(text)]
    reasons += unread(cut, "header text", MAX_LOOKED)
    reasons += against_makers(path, [(k, v) for k, v in strings
                                     if k == "tokenizer.chat_template" or k.startswith("tokenizer.chat_template.")])
    out = []
    image = any(part in n for n in names for part in SD_NAMES)
    bad = list(dict.fromkeys(bad))
    for b in bad[:5]:
        out.append(f"malformed header (loaders have been attacked through this): {b}")
        if b.startswith("a tensor name longer") and image and longest <= SD_MAX_NAME:
            out.append(f"note: likely a false positive: it's an image model, and stable-diffusion.cpp takes "
                       f"names up to {SD_MAX_NAME} bytes (the longest here is {longest})")
    if len(bad) > 5:
        out.append(f"malformed header: and {len(bad) - 5} more things of this kind")
    return out + reasons


# ---------- safetensors ----------

def check_safetensors(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(8)
        if not head:
            raise Impostor("an empty file")
        if len(head) < 8:
            raise Impostor("not a safetensors file: it's too short to have a header", head)
        n = struct.unpack("<Q", head)[0]
        if n > 100_000_000 or 8 + n > size:
            raise Impostor("not a safetensors file: its header length doesn't fit the file", head)
        raw = read(f, n)
    if not raw.startswith(b"{"):
        raise Impostor("not a safetensors file: its header doesn't start with {", raw[:16])
    repeats = []
    try:
        text = raw.decode("utf-8")
        if too_deep(text):
            raise Malformed(f"a header nested more than {MAX_DEPTH} levels deep")
        header = json.loads(text, object_pairs_hook=no_repeats(repeats), parse_int=whole)
    except (UnicodeDecodeError, ValueError):
        raise Impostor("not a safetensors file: its header isn't JSON")
    except RecursionError:
        raise Malformed("a header nested too deeply to read")
    if not isinstance(header, dict):
        raise Impostor("not a safetensors file: its header isn't a list of tensors")
    DATA_START[path] = 8 + n
    reasons, bad = [], []
    if repeats:
        reasons.append(f"names that appear twice in the header: {listed(sorted(set(repeats)))}")
    meta = header.get("__metadata__")
    if meta is None:
        meta = {}
    elif not isinstance(meta, dict):
        bad.append("metadata that isn't a list of named texts, the one shape the format allows")
        meta = {"__metadata__": meta}
    texts = []
    for k, v in meta.items():
        if not isinstance(v, str):
            bad.append("metadata that isn't text, where the format allows only text")
            v = json.dumps(v)
        texts.append((k, v))
    texts, cut = rationed(texts, MAX_LOOKED)
    for k, v in texts:
        reasons += [f"metadata ({shown(k[:60])}): {r}" for r in text_issues(v)]
    reasons += unread(cut, "metadata", MAX_LOOKED)
    data_len = size - 8 - n
    ranges, unknown = [], set()
    for name, t in header.items():
        if name == "__metadata__":
            continue
        try:
            begin, end = t["data_offsets"]
            dtype, shape = t["dtype"], t["shape"]
            if not (type(begin) is int and type(end) is int and 0 <= begin <= end):
                raise ValueError
        except (TypeError, KeyError, ValueError):
            raise Bad(f"tensor {shown(name[:60])} has no proper place in the file")
        ranges.append((begin, end))
        if len(t) > 3:
            bad.append("a tensor with more to it than a type, a shape and a place: loaders pass over the rest, which can hide text")
        if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            bad.append(f"tensor {shown(name[:60])} has a negative or non-number dimension")
            continue
        count = 1
        for d in shape:     # as the format's own library counts: a dimension of 0 doesn't undo an overflow
            count *= d or 1
            if count >= 1 << 63:
                break
        if count >= 1 << 63:
            bad.append(f"tensor {shown(name[:60])} has a size that overflows")
            continue
        if not isinstance(dtype, str) or dtype not in BITS:
            unknown.add(str(dtype)[:40])
            continue
        bits = 0 if 0 in shape else count * BITS[dtype]
        if bits % 8:
            bad.append(f"tensor {shown(name[:60])} has a size that isn't a whole number of bytes")
        elif end - begin != bits // 8:
            reasons.append(f"tensor {shown(name[:60])} takes {end - begin} bytes but its shape needs {bits // 8}")
    if unknown:
        reasons.append(f"dtype {listed(sorted(unknown))} unknown to this check, so those tensors' sizes weren't checked")
    at, hidden, shared = 0, 0, False
    for begin, end in sorted(ranges):
        if begin < at:
            shared = True
        else:
            hidden += begin - at
        at = max(at, end)
    if shared:
        reasons.append("tensors that share the same bytes")
    if hidden:
        reasons.append(f"{hidden} bytes between tensors that no tensor uses")
    if at > data_len:
        reasons.append(f"{at - data_len} bytes shorter than its header says: an unfinished download?")
    elif at < data_len:
        reasons.append(f"{data_len - at} bytes after the last tensor, where nothing should be")
    return [f"malformed header (loaders have been attacked through this): {b}" for b in list(dict.fromkeys(bad))[:5]] + reasons


DATA_START = {}   # where each model file's data starts, for --deep
Q8_DATA = {}      # where each GGUF file's Q8_0 tensors start and end, for --deep


# ---------- the other kinds ----------

def check_wav(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise Impostor("not a WAV file" if head else "an empty file", head)
    declared = 8 + struct.unpack("<I", head[4:8])[0]
    if size > declared + 1:
        return [f"{size - declared} bytes after the sound, where nothing should be"]
    if size < declared:
        return [f"{declared - size} bytes shorter than it says: an unfinished download?"]
    return []


def check_json(path):
    text = text_of(path)
    repeats = []
    deep = [f"JSON nested more than {MAX_DEPTH} levels deep, where real files have a few: it wasn't read further"]
    if too_deep(text):
        return deep
    try:
        data = json.loads(text, object_pairs_hook=no_repeats(repeats), parse_int=whole)
    except ValueError:
        return ["not valid JSON"]
    except RecursionError:
        return deep
    reasons = []
    if repeats:
        reasons.append(f"keys that appear twice: {listed(sorted(set(repeats)))}")
    if isinstance(data, dict):
        # auto_map names Python code that Hugging Face's Python tools run (with remote code allowed):
        # "module.Class" means module.py next to the config, "owner/repo--module.Class" another
        # repository. Only code that is here, or that would be fetched, can run.
        # A reference that isn't a plain name is to code somewhere else. Nothing outside this
        # folder is looked at, and of what is in it only whether it's there.
        folder, auto_map = os.path.dirname(path), data.get("auto_map")
        refs = []
        for v in auto_map.values() if isinstance(auto_map, dict) else auto_map if isinstance(auto_map, list) else []:
            refs += [r for r in (v if isinstance(v, list) else [v]) if isinstance(r, str)]
        elsewhere = {r for r in refs if "--" in r}
        modules = {r.split(".")[0] for r in refs if "--" not in r and re.fullmatch(r"\w+", r.split(".")[0])}
        outside = sorted(r for r in set(refs) - elsewhere if r.split(".")[0] not in modules)
        here = sorted(m + ".py" for m in modules if os.path.lexists(os.path.join(folder, m + ".py")))
        elsewhere = sorted(elsewhere)
        if elsewhere:
            reasons.append(f"auto_map: points Hugging Face's Python tools at code in another repository ({listed(elsewhere, 2)})")
        if outside:
            reasons.append(f"auto_map: points Hugging Face's Python tools at code outside this folder ({listed(outside, 2)})")
        if here:
            reasons.append(f"auto_map: tells Hugging Face's Python tools to run {listed(here)}, which is in this folder")
        if "custom_pipelines" in data:
            reasons.append(f"custom_pipelines: tells Hugging Face's Python tools to run pipeline code ({shown(json.dumps(data['custom_pipelines'])[:100])})")
        templates, cut = rationed(sorted(named_templates(data.get("chat_template")).items(),
                                         key=lambda kv: (kv[0] != "default", kv[0])), MAX_TEMPLATE)      # the one that is used first
        for name, t in templates:
            reasons += [f"chat template{' (' + shown(name[:60]) + ')' if name else ''}: {r}" for r in template_issues(t)]
        reasons += unread(cut, "chat templates", MAX_TEMPLATE)
        shards = data.get("weight_map")
        if os.path.basename(path).lower().endswith(".index.json") and isinstance(shards, dict):
            names = set(v for v in shards.values() if isinstance(v, str))
            odd = sorted(v for v in names if "/" in v or "\\" in v or v.startswith("."))
            missing = sorted(v for v in names - set(odd) if not os.path.lexists(os.path.join(folder, v)))
            if odd:
                reasons.append(f"shards outside this folder: {listed(odd)}")
            if missing:
                reasons.append(f"{len(missing)} shard{'s' * (len(missing) > 1)} it lists {'are' if len(missing) > 1 else 'is'}n't here: {listed(missing)} (an unfinished download?)")
    if KNOWN_BAD.search(text):
        reasons.append(f"names {KNOWN_BAD.search(text).group()}, an account caught spreading malware")
    return reasons


def check_jinja(path):
    return [f"chat template: {r}" for r in template_issues(text_of(path))]


def check_tiktoken(path):
    bad = [i for i, line in enumerate(text_of(path).splitlines(), 1)
           if line and not re.fullmatch(r"[A-Za-z0-9+/]+=* \d+", line)]
    if not bad:
        return []
    return [(f"{len(bad)} lines that aren't tokens, the first" if len(bad) > 1 else "a line that isn't a token,") + f" at line {bad[0]}"]


def check_text(path):
    text = text_of(path)
    out = ["it starts like a script (#!)"] if text.startswith("#!") else []
    m = KNOWN_BAD.search(text)
    return out + ([f"names {m.group()}, an account caught spreading malware"] if m else [])


# The formats checked, and what checks each.
KINDS = {
    ".gguf": check_gguf, ".gguf_file": check_gguf, ".safetensors": check_safetensors,
    ".json": check_json, ".jinja": check_jinja, ".tiktoken": check_tiktoken, ".wav": check_wav,
    ".txt": check_text, ".md": check_text,
}


# ---------- who may change it ----------

def owner_name(uid):
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return f"user {uid}"


PRIVATE = {}   # for each group looked up: whether it's yours alone


def private_group(gid):
    """Whether a group is yours alone: your own main group, named as you are, with no other
    account in it. Many Linux systems make new files writable by such a group, which lets
    nobody else in. Never on a Mac, where some groups have members that aren't listed."""
    if gid not in PRIVATE:
        try:
            me, group = pwd.getpwuid(os.getuid()), grp.getgrgid(gid)
            PRIVATE[gid] = (sys.platform.startswith("linux") and gid == me.pw_gid and group.gr_name == me.pw_name
                            and not set(group.gr_mem) - {me.pw_name}
                            and not any(u.pw_gid == gid and u.pw_name != me.pw_name for u in pwd.getpwall()))
        except (KeyError, OSError):
            PRIVATE[gid] = False
    return PRIVATE[gid]


def access_issues(path):
    """Another account owns it, or other accounts may change it."""
    st = os.lstat(path)
    out = []
    if st.st_uid != os.getuid():
        out.append(f"it belongs to another account ({owner_name(st.st_uid)})")
    if stat.S_ISLNK(st.st_mode):
        return out
    if st.st_mode & stat.S_IWOTH:
        out.append("other accounts on this computer may change it (its write permission is open to everyone)")
    elif st.st_mode & stat.S_IWGRP and not private_group(st.st_gid):
        out.append("other accounts on this computer may change it (its write permission is open to its group)")
    return out


def check_place(path):
    """What about the file itself, not its contents, needs a look."""
    name = os.path.basename(path)
    out = []
    if name.startswith("."):
        out.append("a hidden file")
    if any(ord(c) < 32 or 127 <= ord(c) < 160 for c in name):
        out.append("control characters in its name")
    if any(0xD800 <= ord(c) < 0xE000 for c in name):
        out.append("bytes that aren't text in its name")
    if HIDDEN.search(name):
        out.append("invisible characters in its name")
    if os.path.islink(path):
        out.append(f"a link to {shown(os.readlink(path))}")
    elif os.stat(path).st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH):
        out.append("it may be run as a program (its x permission is set)")
    if KNOWN_BAD.search(name):
        out.append("its name has an account caught spreading malware in it")
    return out + access_issues(path)


# ---------- --deep: programs inside the model data ----------

def after(b, i, n, ok):
    return b[i + n:i + n + 8].startswith(ok) if isinstance(ok, bytes) else b[i + n:i + n + 8][:len(ok[0])] in ok


PICKLE_MODULES = (b"posix\x94\x8c", b"os\x94\x8c", b"nt\x94\x8c", b"subprocess\x94\x8c", b"posix", b"cos", b"cnt")

# What to look for: bytes long enough that weights don't make them by chance (or checked further
# at each find), and what they are.
DEEP = [
    (b"This program cannot be run in DOS mode", "a Windows program", None),
    (b"\x7fELF\x02\x01\x01", "a Linux program", None),
    (b"\xcf\xfa\xed\xfe", "a Mac program", lambda b, i: after(b, i, 4, (b"\x0c\x00\x00\x01", b"\x07\x00\x00\x01"))),
    (b"\xca\xfe\xba\xbe\x00\x00\x00", "a Mac program (universal)", lambda b, i: i + 7 < len(b) and 1 <= b[i + 7] <= 4),
    (b"PK\x03\x04", "a zip archive", lambda b, i: after(b, i, 4, (b"\x0a\x00", b"\x14\x00", b"\x2d\x00"))),
    (b"7z\xbc\xaf\x27\x1c", "a 7z archive", None),
    (b"\xfd7zXZ\x00", "an xz archive", None),
    (b"#!/", "a script", lambda b, i: after(b, i, 3, (b"bin/", b"usr/"))),
    (b"owershell", "PowerShell text", None),
    (b"osascript", "osascript text", None),
    (b"\x06system", "a pickled command", lambda b, i: b[max(0, i - 16):i].endswith(PICKLE_MODULES)),
    (b"\nsystem\n", "a pickled command", lambda b, i: b[max(0, i - 16):i].endswith(PICKLE_MODULES)),
]
CHUNK, OVERLAP, PIECE = 64 << 20, 64, 256 << 20
# What a header holds as a matter of course (in its vocabulary and its templates), so that it's
# looked for in the model data only. Programs, archives and pickled commands are looked for
# in the header too.
NOT_IN_HEADER = ("a script", "PowerShell text", "osascript text")


# A Q8_0 tensor is made of blocks: a 2-byte scale, then 32 values that are multiplied by it.
# Under a scale of zero the values count for nothing, so anything can be kept in them. Real
# files have such blocks with values in them too, where the weights were so small that the
# scale came out as zero; there the largest value is 127 or -127, as the quantizer makes it,
# and none is -128. Data put there without care shows by not being like that.
Q8_0, Q8_BLOCK = 8, 34
NO_SIGN = bytes(0 if i == 0x80 else i for i in range(256))      # the high byte of a scale, its sign taken off
IS_ZERO = bytes([1] + [0] * 255)
IS_SIGN = bytes(i == 0x80 for i in range(256))
# What a value says of its block: 1 it isn't zero, 2 it's as large as a value gets, 4 it's -128.
SAYS = bytes([0] + [1] * 126 + [3, 5, 3] + [1] * 126)
ODD = bytes(i in (1, 5, 7) for i in range(256))                 # not zeros, and not as the quantizer leaves them


def odd_blocks(view, n):
    """In n Q8_0 blocks: (what, how many, the first one's number) for the blocks with a scale
    of zero that hold values the quantizer doesn't leave there, and for those with a scale of
    minus zero, which it doesn't write."""
    def each(k, table):
        return int.from_bytes(bytes(view[k::Q8_BLOCK]).translate(table), "little")

    zero = (each(0, NO_SIGN[:1] + bytes(range(1, 256))) | each(1, NO_SIGN)).to_bytes(n, "little").translate(IS_ZERO)
    if 1 not in zero:
        return []
    zero, said = int.from_bytes(zero, "little"), 0
    for k in range(2, Q8_BLOCK):
        said |= each(k, SAYS)
    out = []
    for what, marks in ((HIDING, int.from_bytes(said.to_bytes(n, "little").translate(ODD), "little")), (MINUS, each(1, IS_SIGN))):
        marks = (marks & zero).to_bytes(n, "little")
        if 1 in marks:
            out.append((what, marks.count(1), marks.index(1)))
    return out


HIDING = "with a scale of zero that hold values the quantizer doesn't leave there (a place to hide data)"
MINUS = "with a scale of minus zero, which the quantizer doesn't write"

STARTED_BY = None   # in a reader started beside the main process: that process


def reader_start():
    """In each reader started beside the main process. Ctrl-C is the main process's to answer:
    it stops the readers itself, at once. A reader also notes who started it, and stops reading
    if that process is gone."""
    global STARTED_BY
    STARTED_BY = os.getppid()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_DFL)
    if hasattr(signal, "pthread_sigmask") and hasattr(signal, "SIGHUP"):
        signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGHUP])     # held back while it was starting


def deep_scan(job, tell=None):
    """(path, [(what, where, how many)], bytes read) for the things in DEEP found in one piece
    of a file, the first of each: from start to end, and a little past it, so nothing is missed
    where two pieces meet. data is where the file's header ends and its model data starts; q8,
    where its Q8_0 tensors start and end: their blocks are looked at too, and the odd ones
    counted. tell, if given, is called with how far the reading has come."""
    path, start, end, data = job[:4]
    found, done, odd = {}, set(), {}
    try:
        with open(path, "rb") as f:
            f.seek(start)
            pos, tail = start, b""
            while pos < end + OVERLAP:
                if STARTED_BY and os.getppid() != STARTED_BY:
                    break   # the run was killed: nobody is waiting for this
                chunk = f.read(min(CHUNK, end + OVERLAP - pos))
                if not chunk:
                    break
                buf, base = tail + chunk, pos - len(tail)
                for sig, what, ok in DEEP:
                    if sig in done:
                        continue
                    i = buf.find(sig)
                    while i >= 0:
                        if (ok is None or ok(buf, i)) and (base + i >= data or what not in NOT_IN_HEADER):
                            found[what] = min(base + i, found.get(what, base + i))
                            done.add(sig)
                            break
                        i = buf.find(sig, i + 1)
                for begin, stop in job[4] if len(job) > 4 else ():
                    # The whole blocks in what was read that start in this piece, less those
                    # that were whole in what was read before.
                    at = begin + max(0, -(-(max(start, pos - Q8_BLOCK + 1) - begin) // Q8_BLOCK)) * Q8_BLOCK
                    n = (min(base + len(buf), stop, end + Q8_BLOCK - 1) - at) // Q8_BLOCK
                    if n > 0:
                        for what, many, i in odd_blocks(memoryview(buf)[at - base:at - base + n * Q8_BLOCK], n):
                            where, so_far = odd.get(what, (at + i * Q8_BLOCK, 0))
                            odd[what] = (where, so_far + many)
                tail, pos = buf[-OVERLAP:], pos + len(chunk)
                if tell:
                    tell(pos)
    except OSError as e:
        return path, [(f"couldn't be read through: {e}", -1, 0)], end - start
    return path, [(w, at, 0) for w, at in found.items()] + [(w, at, n) for w, (at, n) in odd.items()], end - start


def run_deep(files, readers, status):
    """({path: [(what, where)]}, the number of readers used): files cut into pieces, read by as
    many readers as asked for and as there are pieces. files: (path, where its model data
    starts). status is told how far the reading has come."""
    jobs = [(p, a, min(a + PIECE, os.path.getsize(p)), data,
             [r for r in Q8_DATA.get(p, ()) if r[0] < a + PIECE + OVERLAP and r[1] > a])
            for p, data in files for a in range(0, max(1, os.path.getsize(p)), PIECE)]
    total, started = sum(j[2] - j[1] for j in jobs), time.monotonic()

    def show(done, path):
        status.say(progress(status.look, done, total, time.monotonic() - started), shown(os.path.basename(path)))

    def gather(pieces):
        got, done = [], 0
        for job in pieces:
            # A reader beside this process reports when its piece is done; this process, reading
            # alone, reports as it goes.
            path, found, size = job if pool else deep_scan(job, lambda pos: show(done + min(pos, job[2]) - job[1], job[0]))
            got.append((path, found))
            done += size
            show(done, path)
        return got

    pool, readers = None, max(1, min(readers, len(jobs)))
    try:
        if readers > 1:
            status.stop()   # nothing is being drawn while the readers are started
            # Ctrl-C and the terminal closing are held back until the readers are up, and answered
            # then: a reader hit while it is still starting dies with an error message of its own.
            held = [getattr(signal, n) for n in ("SIGINT", "SIGHUP") if hasattr(signal, n)] if hasattr(signal, "pthread_sigmask") else []
            try:
                import multiprocessing
                for step in (multiprocessing.Lock, lambda: multiprocessing.Pool(readers, reader_start)):
                    # Held back twice: making the first lock starts multiprocessing's own helper
                    # process, which lets Ctrl-C through again once it is up.
                    if held:
                        signal.pthread_sigmask(signal.SIG_BLOCK, held)
                    pool = step()
            except (ImportError, OSError):
                readers = 1     # nothing to share the work with on this system: one reader does it all
            finally:
                if held:
                    signal.pthread_sigmask(signal.SIG_UNBLOCK, held)
            status.start()
        status.say(progress(status.look, 0, total, 0))
        # One reader goes through the files from end to end, which is what a hard disk wants.
        results = gather(pool.imap_unordered(deep_scan, jobs) if pool else jobs)
    finally:
        if pool:
            pool.terminate()    # at once, whether the run is done or was stopped
            pool.join()
    out = {}
    for path, found in results:
        for what, at, many in found:
            first, so_far = out.setdefault(path, {}).get(what, (at, 0))
            out[path][what] = (min(at, first), so_far + many)
    # What is counted is told with its number: "3 Q8_0 blocks with ...", and where the first is.
    return {p: sorted(((f"{count(n, 'Q8_0 block')} {w}" if n else w, at) for w, (at, n) in f.items()), key=lambda x: x[1])
            for p, f in out.items()}, readers


# ---------- the run ----------

def walk(paths):
    """Each file under the paths given, each link found there, and each folder that can't be
    opened. A link found on the way isn't followed, and nothing is asked about where it
    leads. A link to a folder that is the one path given is followed (that's asking for the
    folder), also when it is all that folder/* names; among several it is a link found on
    the way."""
    for p in paths:
        if len(paths) > 1 and os.path.islink(p) or not os.path.isdir(p):
            yield p
            continue
        folders = [p]
        while folders:
            folder, inside = folders.pop(), []
            try:
                for entry in sorted(os.scandir(folder), key=lambda e: e.name):
                    if entry.is_dir(follow_symlinks=False):
                        inside.append(entry.path)
                    else:
                        yield entry.path
            except OSError:
                yield folder
            folders += reversed(inside)


def in_full(path):
    """A path as it is held against those met before: in full, with its . and .. taken out.
    With a .. after a link it is kept as written: the system reads link/../x as another file
    than the spelling says."""
    steps, kept = path.split(os.sep), []
    for i, step in enumerate(steps):
        if step == os.pardir:
            if kept and os.path.islink(kept.pop()):
                return path
        elif step not in ("", os.curdir):
            kept.append(os.sep.join(steps[:i + 1]))
    return os.path.abspath(path)


def kind(name):
    ext = os.path.splitext(name)[1].lower()
    return ext if ext in KINDS else None


def short(path, root):
    """path from root on, when it's inside it; with ~ for the home folder otherwise."""
    if root:
        rel = os.path.relpath(path, root)
        if not rel.startswith(".."):
            return rel
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path.startswith(home + os.sep) else path


def wrap(text, width, first="", rest=""):
    return textwrap.wrap(text, width, initial_indent=first, subsequent_indent=rest,
                         break_long_words=True, break_on_hyphens=False) or [first]


def wrap_path(path, width):
    """A path in lines of at most width, broken after a / where it can be."""
    lines, line = [], ""
    for part in re.findall(r"[^/]+/?|/", path):
        while len(part) > width:
            if line:
                lines.append(line)
                line = ""
            lines.append(part[:width])
            part = part[width:]
        if len(line) + len(part) > width:
            lines.append(line)
            line = ""
        line += part
    return lines + [line] if line else lines or [""]


BOLD, DIM, RED, GREEN, YELLOW, CYAN = "1", "2", "31", "32", "33", "36"


class Look:
    """How the report is drawn: in color and with line-drawing characters on a terminal that
    takes them, plain when the output goes to a file or another program or NO_COLOR is set.
    FORCE_COLOR asks for color where there's no terminal."""

    def __init__(self, stream):
        live = bool(os.environ.get("FORCE_COLOR")) or (hasattr(stream, "isatty") and stream.isatty())
        self.color = live and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
        self.fancy = live and (getattr(stream, "encoding", None) or "").lower().replace("-", "") == "utf8"
        self.width = max(60, min(shutil.get_terminal_size((100, 24)).columns, 100)) - 4

    def paint(self, text, *codes):
        return f"\x1b[{';'.join(codes)}m{text}\x1b[0m" if self.color and text else text

    def sign(self, fancy, plain):
        return fancy if self.fancy else plain


PAINT = re.compile("\x1b\\[[0-9;]*m")


class Status:
    """One line on the terminal, redrawn in place, that says what is being done, with a mark in
    front that turns so the run is seen to be alive. It is drawn on stderr, so it never gets into
    a report that is piped on, and not at all where stderr isn't a terminal."""

    FANCY, PLAIN = "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f", "|/-\\"

    def __init__(self, stream=None):
        self.stream = stream or sys.stderr
        self.look = Look(self.stream)
        self.live = hasattr(self.stream, "isatty") and self.stream.isatty() and os.environ.get("TERM") != "dumb"
        self.said, self.thread, self.done = ("", ""), None, threading.Event()

    def say(self, text, name=""):
        """text is shown whole, and after it as much of the end of name as the line has room for."""
        self.said = (text, name)

    def start(self):
        if self.live and not self.thread:
            self.done.clear()
            self.thread = threading.Thread(target=self.turn, daemon=True)
            self.thread.start()

    def line(self, mark):
        text, name = self.said
        try:
            columns = os.get_terminal_size(self.stream.fileno()).columns
        except (AttributeError, OSError, ValueError):
            columns = 0
        columns = columns or shutil.get_terminal_size((80, 24)).columns     # a terminal that doesn't say
        name = fit(name, columns - 7 - len(PAINT.sub("", text)))
        # Line wrapping is off while it's drawn: on a narrow terminal it's cut short, not spilled.
        return ("\r\x1b[?7l  " + self.look.paint(mark, CYAN, BOLD) + " " + text
                + ("  " + self.look.paint(name, DIM) if name else "") + "\x1b[K\x1b[?7h")

    def turn(self):
        marks, i = self.look.sign(self.FANCY, self.PLAIN), 0
        try:
            while not self.done.wait(0.1):
                self.stream.write(self.line(marks[i % len(marks)]))
                self.stream.flush()
                i += 1
        except (OSError, ValueError):
            pass    # the terminal is gone

    def stop(self):
        if self.thread:
            self.done.set()
            self.thread.join()
            self.thread = None
            try:
                self.stream.write("\r\x1b[K")
                self.stream.flush()
            except (OSError, ValueError):
                pass


def fit(text, room):
    """text, or its end, in at most `room` characters."""
    return text if len(text) <= room else "" if room < 16 else "..." + text[-(room - 3):]


def amount(n):
    """A number of bytes, as it's said."""
    for unit, size in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= size:
            return f"{n / size:.1f} {unit}"
    return f"{n} bytes"


def lasted(seconds):
    if seconds < 10:
        return f"{seconds:.1f} s"
    if seconds < 120:
        return f"{seconds:.0f} s"
    return f"{int(seconds) // 60} min {int(seconds) % 60} s"


def count(n, one):
    return f"{n} {one}{'s' * (n != 1)}"


def size_of(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def bar(look, clean, flagged, cells=30):
    """The files checked as a bar: the clean ones, then the ones to look at."""
    red = min(cells, max(1, round(cells * flagged / (clean + flagged)))) if flagged else 0
    return (look.paint(look.sign("\u2588", "#") * (cells - red), GREEN)
            + look.paint(look.sign("\u2588", "!") * red, RED))


def progress(look, done, total, seconds):
    """A line saying how far --deep has read, short enough for a terminal 80 wide."""
    cells = 16
    full = cells * done // total if total else cells
    line = look.paint(look.sign("\u2588", "#") * full, CYAN) + look.paint(look.sign("\u2591", ".") * (cells - full), DIM)
    rate = done / seconds if seconds > 0 else 0
    left = (total - done) / rate if rate else 0
    left = f"  {lasted(left) if left < 120 else str(round(left / 60)) + ' min'} left" if left >= 1 else ""
    percent = 100 * done // total if total else 100
    return (f"{look.paint('reading', CYAN)}  {line}  {percent:3d}%  {amount(done)} of {amount(total)}"
            + (f"  {amount(int(rate))}/s" if rate else "") + left)


def draw_findings(look, entries):
    """Each file that needs a look, and under it what was found."""
    for name, findings in entries:
        print()
        mark = look.paint(look.sign("\u2716", "!"), RED, BOLD)
        for i, line in enumerate(wrap_path(name, look.width - 2)):
            print("  " + (mark if i == 0 else " ") + " " + look.paint(line, BOLD))
        for f in findings:
            if f.startswith("note: "):
                for line in wrap(f[6:], look.width - 8, look.sign("\u21b3 ", "> "), "  "):
                    print("        " + look.paint(line, DIM))
                continue
            lines = wrap(f, look.width - 6)
            # What kind of finding it is (the words up to the first colon) stands out.
            label = f.split(": ")[0] if ": " in f else ""
            if label and lines[0].startswith(label + ":"):
                lines[0] = look.paint(label, YELLOW) + lines[0][len(label):]
            for i, line in enumerate(lines):
                print("      " + (look.paint(look.sign("\u2022", "-"), YELLOW) if i == 0 else " ") + " " + line)


# The most said of one file: findings, and characters of each.
MAX_FINDINGS, MAX_LINE = 40, 800

USAGE = """usage: python3 weights_safety_check.py [--deep [--jobs N]] <folder or file>...
  checks the files given, and those under the folders given, that are of these kinds:
  .gguf, .gguf_file, .safetensors, .json, .jinja, .tiktoken, .wav, .txt, .md
  --deep     also reads every byte of the model data, with one reader for each processor core
  --jobs N   reads with N readers instead; on a hard disk use --jobs 1, as readers there get
             in each other's way"""


def main():
    """Runs the check, and stops cleanly, readers and all, when told to: by Ctrl-C, by the
    terminal closing, or by being asked to end."""
    def stop(signum, frame):
        raise KeyboardInterrupt

    before = {}
    for name in ("SIGTERM", "SIGHUP"):
        try:
            before[getattr(signal, name)] = signal.signal(getattr(signal, name), stop)
        except (AttributeError, ValueError):
            pass    # no such signal here, or not the main thread: the default stays
    try:
        return run(sys.argv[1:])
    except KeyboardInterrupt:
        try:
            print("\n  " + Look(sys.stderr).paint("stopped before it finished: there is no result", YELLOW, BOLD), file=sys.stderr)
        except OSError:
            pass
        return 130
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def run(given):
    deep, readers, args = False, os.cpu_count() or 1, []
    given = iter(given)
    for a in given:
        if a == "--deep":
            deep = True
        elif a == "--jobs" or a.startswith("--jobs="):
            n = a[7:] if "=" in a else next(given, "")
            if not (n.isascii() and n.isdigit() and len(n) < 10 and int(n) >= 1):
                print(USAGE, file=sys.stderr)
                return 2
            readers = int(n)
        elif a.startswith("-"):
            args = []
            break
        else:
            args.append(a)
    if not args:
        print(USAGE, file=sys.stderr)
        return 2
    if len(args) > 1:       # folder/*/ puts a slash after each name, and with it a link reads as the folder it leads to
        args = [a.rstrip(os.sep) or a for a in args]
    missing = [a for a in args if not os.path.lexists(a)]
    if missing:
        print(f"not found: {shown(missing[0])}", file=sys.stderr)
        return 2
    try:
        # A name this terminal can't show is printed as codes, where it would stop the run.
        sys.stdout.reconfigure(errors="backslashreplace")
    except AttributeError:
        pass
    root = os.path.abspath(args[0]) if len(args) == 1 and os.path.isdir(args[0]) else None
    status = Status()
    status.say(status.look.paint("looking for files", CYAN))
    status.start()
    try:
        report, counts, skipped, parts, jobs, links = [], {}, {}, 0, [], 0
        started, read, look = time.monotonic(), 0, Look(sys.stdout)

        seen, met = 0, set()
        for path in walk(args):
            name = os.path.basename(path)
            seen += 1
            if status.live:
                status.say(status.look.paint("checking", CYAN) + f"  file {seen}", shown(short(os.path.abspath(path), root)))
            where = in_full(path)
            if where in met:
                continue    # given twice, or given and also under a folder given
            met.add(where)
            if name.endswith(".part") and not os.path.islink(path) and not os.path.isdir(path):
                parts += 1
                continue
            k = kind(name)
            link = os.path.islink(path) and (len(args) > 1 or path not in args)
            if link and k is None:
                # It may lead to a folder: only looking there would tell, and that isn't done.
                links += 1
                report.append((path, check_place(path) + ["where it leads wasn't looked at: if that is a folder of models, check it on its own"]))
                continue
            if not link and os.path.isdir(path):
                report.append((path, ["a folder that couldn't be opened: what's in it wasn't checked"]))
                continue
            if k is None:
                ext = os.path.splitext(name)[1].lower() or "(none)"
                skipped[ext] = skipped.get(ext, 0) + 1
                continue
            reasons, opened = [], False
            try:
                reasons = check_place(path)
                if link:
                    pass   # a link found on the way: where it leads isn't read
                elif os.path.isfile(path):
                    opened = True
                    reasons += KINDS[k](path)
                elif os.path.exists(path):
                    reasons.append("not an ordinary file (a pipe, a socket or a device), so it wasn't opened")
            except Malformed as e:
                reasons.append(f"malformed header (loaders have been attacked through this): {e}")
            except Impostor as e:
                reasons.append(f"not what its name says: {e}")
            except (Bad, OSError) as e:
                reasons.append(f"couldn't be read: {e}")
            except Exception as e:
                # Whatever a file does to this check, the run goes on and the file is listed.
                reasons.append(f"the check failed on this file, which wasn't checked through ({type(e).__name__}: {shown(str(e))[:200]})")
            # A file made to flood the report gets its say, and no more.
            reasons = [r if len(r) <= MAX_LINE else r[:MAX_LINE] + "..." for r in reasons[:MAX_FINDINGS]] + (
                [f"and {len(reasons) - MAX_FINDINGS} more, not listed"] if len(reasons) > MAX_FINDINGS else [])
            total, flagged = counts.get(k, (0, 0))
            counts[k] = (total + 1, flagged + bool(reasons))
            read += size_of(path) if opened else 0
            if opened and k in (".gguf", ".gguf_file", ".safetensors", ".wav"):
                # Model data starts after the header; a file whose header couldn't be read is all data.
                jobs.append((path, DATA_START.get(path, 0)))
            report.append((path, reasons))

        deep_bytes = deep_seconds = 0
        if deep and jobs:
            deep_bytes, deep_started = sum(size_of(p) for p, _ in jobs), time.monotonic()
            readers = min(readers, sum(max(1, -(-size_of(p) // PIECE)) for p, _ in jobs))     # no more than there are pieces
            status.stop()
            print(f"reading every byte of {count(len(jobs), 'model file')} ({amount(deep_bytes)}) with {count(readers, 'reader')}..."
                  + (" (on a hard disk, --jobs 1 is faster)" if readers > 1 else ""), file=sys.stderr)
            status.start()
            found, readers = run_deep(jobs, readers, status)
            deep_seconds = time.monotonic() - deep_started
            for i, (p, r) in enumerate(report):
                extra = [f"--deep: it {w}" if at < 0 else
                         f"inside the {'header' if at < DATA_START.get(p, 0) else 'model data' if p in DATA_START else 'file'}: "
                         f"{w}, {'the first ' * w[:1].isdigit()}at byte {at}"
                         for w, at in found.get(p, [])]
                if extra:
                    if not r:
                        k = kind(os.path.basename(p))
                        counts[k] = (counts[k][0], counts[k][1] + 1)
                    report[i] = (p, r + extra)
    finally:
        status.stop()

    # The report: the files that need a look, a count of each kind, what the run did, the outcome.
    entries = [(shown(short(os.path.abspath(p), root)), r) for p, r in report if r]
    rule = "  " + look.paint(look.sign("\u2500", "-") * look.width, DIM)
    print()
    print("  " + look.paint("weights-safety-check", BOLD) + (look.paint("   " + shown(short(root, None)), DIM) if root else ""))
    print(rule)
    if entries:
        draw_findings(look, entries)
        print()
        print(rule)
    checked = sum(n for n, _ in counts.values())
    if counts:
        w = max(len(k) for k in counts)
        print("  " + look.paint("kind".ljust(w) + "   checked   to look at", DIM))
        for k, (n, f) in sorted(counts.items(), key=lambda x: list(KINDS).index(x[0])):
            flagged = look.paint(f"{f:>10}", RED, BOLD) if f else look.paint(f"{f:>10}", DIM)
            print("  " + look.paint(k.ljust(w), CYAN) + f"   {n:>7}   " + flagged)
        to_look_at = sum(f for _, f in counts.values())
        print()
        print("  " + bar(look, checked - to_look_at, to_look_at) + f"  {checked - to_look_at} clean"
              + (", " + look.paint(f"{to_look_at} to look at", RED) if to_look_at else ""))
        print(f"  {count(checked, 'file')} checked, {amount(read)}, in {lasted(time.monotonic() - started)}")
    if deep and jobs:
        rate = amount(int(deep_bytes / deep_seconds)) if deep_seconds > 0 else "?"
        print(f"  --deep read every byte of {count(len(jobs), 'model file')}: {amount(deep_bytes)} at {rate}/s"
              f" with {count(readers, 'reader')}")
    elif deep:
        print("  --deep had no model file to read through")
    compared = [COMPARED[p] for p, _ in report if p in COMPARED]
    if len(compared) > compared.count("none to compare with"):
        print(f"  chat templates compared with the maker's: {compared.count('matches')} the same, {compared.count('differs')} that differ")
    if "none to compare with" in compared:
        print(look.paint(f"  {count(compared.count('none to compare with'), 'model')} with no maker's template to compare with", DIM))
    if skipped:
        kinds = ", ".join(f"{shown(e)} {n}" for e, n in sorted(skipped.items()))
        print(look.paint(f"  {count(sum(skipped.values()), 'other file')} left alone: {kinds}", DIM))
    if parts:
        print(look.paint(f"  {count(parts, 'unfinished download')} (.part) left alone", DIM))
    if links:
        print(look.paint(f"  {count(links, 'link')} not followed", DIM))
    print()
    if not counts and not entries:
        # Not "nothing to look at": that would pass for a clean result, and nothing was opened.
        print("  " + look.paint("nothing was checked: no file here is of a kind this check reads", YELLOW, BOLD))
        print("  " + look.paint("(" + ", ".join(KINDS) + ")", DIM))
        return 2
    if entries:
        print("  " + look.paint(look.sign("\u2716 ", "") + count(len(entries), "file") + " to look at", RED, BOLD))
        return 1
    print("  " + look.paint(look.sign("\u2714 ", "") + "nothing to look at", GREEN, BOLD))
    return 0


if __name__ == "__main__":
    sys.exit(main())
