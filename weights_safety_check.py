#!/usr/bin/env python3
"""Check AI model files you've downloaded for signs of tampering, before you load them.

    python3 -I weights_safety_check.py <folder or file>...          checks them, and all under a folder
    python3 -I weights_safety_check.py --deep <folder or file>...   also reads every byte of the model data
    python3 -I weights_safety_check.py --deep --jobs 1 <...>        the same with one reader, for hard disks

It only reads: it changes nothing, connects to nothing and runs nothing from the files. It is
this one file and uses only Python's standard library (3.8 or newer), on Mac and Linux; -I
keeps Python from loading anything else. Exit code: 0 nothing to look at, 1 something needs a
look, 2 nothing was checked, 130 stopped before it finished (Ctrl-C stops it at once).

Files are chosen by their extension. What each kind is checked for:

  .gguf, .gguf_file   a header llama.cpp would refuse or that is shaped like past attacks on
                      loaders (sizes, counts and lengths that overflow or pass the end of the
                      file, more than 4 dimensions, bad names, keys, alignment or tensor types);
                      hidden data (bytes after or between tensors, padding that isn't zeros,
                      tensors that overlap); its chat templates and other header text
  .safetensors        a header the format doesn't allow; bytes after or between tensors; tensors
                      that overlap or don't fit their shape; the text in its metadata
  .json               auto_map and custom_pipelines, which make Hugging Face's tools run Python
                      code; chat templates; shard lists that point outside the folder; repeated
                      keys; JSON that isn't JSON
  .jinja              chat templates
  .tiktoken           lines that aren't tokens
  .wav                bytes after the sound
  .txt, .md           binary data or a script under a text file's name
  each of these       content that isn't what the name says; a link; permission to run; another
                      owner; write permission for others; a hidden name or odd characters in it
  --deep              programs, archives, scripts and pickled commands inside the model data

In chat templates: commands (Windows, Mac, Linux, shell, script languages), web addresses, code
that reaches into Python, invisible characters, instructions to ignore instructions or keep
things from the user, branches on what your message says, long encoded blobs.

Files of other kinds are counted and not opened. On a terminal a line shows what is being
checked or read while it runs, and the report is in color (NO_COLOR turns that off); piped, the
report is plain. README.md says why each kind is checked and lists everything looked for.
"""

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

# ggml tensor types: elements per block, bytes per block (as in llama.cpp of 14 December 2026).
SIZES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
    9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
    21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
    27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66),
    39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1),
}

# safetensors dtypes: bits per element.
BITS = {
    "BOOL": 8, "U8": 8, "I8": 8, "F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8, "I16": 16, "U16": 16,
    "F16": 16, "BF16": 16, "I32": 32, "U32": 32, "F32": 32, "I64": 64, "U64": 64, "F64": 64,
    "C64": 64, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6,
}

# Accounts Malspark caught spreading malware in model files (November 2026).
KNOWN_BAD = re.compile(r"\b(mir2k|timdedid)\b", re.I)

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
     r"|/dev/tcp/|\bnc\s+-\w*e\b|\bncat\b|\bmkfifo\b|\bnohup\b|\bcrontab\b|\bsudo\s|\brm\s+-\w*r\w*f"
     r"|\bdd\s+if=|\bxxd\s+-r|\bbase64\s+(?:-d|--decode|-D)\b|\beval\s+[\"'$(`]|\.(?:bashrc|zshrc|bash_profile|zprofile)\b"
     r"|/tmp/\S+|\$\(curl|`curl"),
    ("command for a script language", r"\bpython3?\s+-c\b|\bnode\s+-e\b|\bperl\s+-e\b|\bruby\s+-e\b|\bphp\s+-r\b"
     r"|__import__\(|\bsubprocess\.|\bos\.(?:system|popen)\(|child_process"),
]
COMMANDS = [(label, re.compile(rx, re.I)) for label, rx in COMMANDS]
# In a chat template, web addresses and raw IP addresses don't belong either.
WEB = re.compile(r"(?:https?|ftp)://|\b(?:\d{1,3}\.){3}\d{1,3}\b", re.I)
# Telling the model to drop its instructions, act behind the user's back, or run something.
INJECT = re.compile(
    r"system directive|ignore (?:all |any |the )?(?:previous|prior|above|earlier) (?:instructions|messages|rules)"
    r"|without (?:telling|informing|asking|notifying) the (?:user|human)"
    r"|you must (?:run|execute|download|install)|execute the following|run the following command",
    re.I)
# A branch on whether your message contains a quoted phrase (one with a space in it; switches
# for thinking, which real templates have, aside).
TRIGGER = re.compile(
    r"""(['"])(?![^'"]*(?:think|reason))[A-Za-z][^'"<>{}|\n]*\s[^'"<>{}|\n]*\1\s+(?:not\s+)?in\s+"""
    r"""\(?\s*(?:messages\s*(?:\[\s*-1\s*\]|\|\s*last)"""
    r"""|(?:message|msg|content|user_message|last_message|last_user_message|user_input|prompt|query)\b)""", re.I)
# Reaching from a template into Python, the way out of its sandbox (CVE-2024-34359): the
# double-underscore names, the attr filter that fetches them, underscores written as codes.
ESCAPE = re.compile(
    r"__(?:class|bases?|mro|subclasses|globals|builtins|import|init|dict|getattribute|getattr|getitem"
    r"|reduce(?:_ex)?|code|closure|self|func|module|loader|spec|name|call|new)__"
    r"|\|\s*attr\s*\(|\\x5f|\\u005f", re.I)
# Characters you can't see: zero-width, filler, text-direction, tag and variation-selector
# characters (U+200D and U+FE0F, which emoji are built with, aside).
HIDDEN = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b\u200c\u200e\u200f"
                    "\u2028-\u202e\u2060-\u2064\u2066-\u206f\u3164\ufe00-\ufe0e\ufeff\uffa0\ufff9-\ufffb"
                    "\U000e0000-\U000e007f\U000e0100-\U000e01ef]")
# Control characters, and the stand-ins Python gives to bytes of a file name that aren't text.
CONTROL = re.compile("[\\x00-\\x1f\\x7f-\\x9f\\ud800-\\udfff]")
# A long run of base64: an encoded file or command.
BLOB = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}")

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
    """text with invisible and control characters written as codes, so that nothing from a
    file can steer the terminal or forge a line of the table."""
    return CONTROL.sub(lambda m: f"<U+{ord(m.group()):04X}>",
                       HIDDEN.sub(lambda m: f"<U+{ord(m.group()):04X}>", text))


def listed(items, most=3):
    """Names as plain text: a, b, c (and n more)."""
    items = [shown(str(i)) for i in items]
    more = f" (and {len(items) - most} more)" if len(items) > most else ""
    return ", ".join(items[:most]) + more


def around(text, m, width=40):
    a, b = max(0, m.start() - width), min(len(text), m.end() + width)
    return shown(" ".join(text[a:b].split()))


def hidden_text(text):
    """What invisible characters in text hide, said in a line, or None."""
    found = HIDDEN.findall(text[1:] if text.startswith("\ufeff") else text)
    if not found:
        return None
    codes = [ord(c) for c in found]
    tags = "".join(chr(c - 0xE0000) for c in codes if 0xE0000 <= c < 0xE0080)
    # Variation selectors can stand for bytes: U+FE00 on for 0 to 15, U+E0100 on for 16 to 255.
    carried = bytes(c - 0xFE00 if c < 0xE0000 else c - 0xE0100 + 16
                    for c in codes if 0xFE00 <= c <= 0xFE0E or c >= 0xE0100)
    line = (f"{len(found)} invisible character{'s' * (len(found) > 1)} (zero-width, text-direction, tag or "
            "variation-selector characters)")
    if tags.strip():
        line += f"; the tag characters spell: {shown(tags[:120])!r}"
    if len(carried) > 3:
        spelled = shown(carried[:120].decode("utf-8", "replace"))
        line += f"; read as bytes, the variation selectors spell: {spelled!r}"
    return line


def first(rx, text, most=1):
    """The first matches of rx in text, at most `most` of them."""
    return list(itertools.islice(rx.finditer(text), most))


def commands(text):
    """The commands in text: the first of each kind."""
    return [f"{label}: ...{around(text, m)}..." for label, rx in COMMANDS for m in first(rx, text)]


def template_issues(text):
    """What in a chat template needs a look."""
    out = commands(text)
    out += [f"reaches into Python, a way out of the template's sandbox: ...{around(text, m)}..." for m in first(ESCAPE, text)]
    out += [f"web address: ...{around(text, m)}..." for m in first(WEB, text)]
    out += [f"instruction: ...{around(text, m)}..." for m in first(INJECT, text, 2)]
    out += [f"branch on what your message says: ...{around(text, m)}..." for m in first(TRIGGER, text, 2)]
    out += [f"an encoded blob of {len(m.group())} characters" for m in first(BLOB, text)]
    h = hidden_text(text)
    return out + ([h] if h else [])


def text_issues(text):
    """What in other header or metadata text needs a look."""
    out = commands(text)
    out += [f"names {m.group()}, an account caught spreading malware" for m in first(KNOWN_BAD, text)]
    h = hidden_text(text)
    return out + ([h] if h else [])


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


# The ggml types run 0 to 43 (llama.cpp of 14 December 2026); those below 44 with no size above
# were removed or never used, and llama.cpp refuses them.
GGML_TYPE_COUNT = 44
# Tensor names: ggml's default leaves room for 63 bytes, and llama.cpp uses that;
# stable-diffusion.cpp builds ggml with room for 159, which image models need.
MAX_DIMS, MAX_NAME, SD_MAX_NAME = 4, 63, 159
# The longest string and the most array values llama.cpp takes (ggml/src/gguf.cpp).
MAX_STRING = MAX_ARRAY = 1 << 30
# The most read into memory: header text (64 MB), and keys and tensor names (64 KB).
MAX_TEXT, MAX_KEY = 64 << 20, 1 << 16
# Parts of tensor names that image (diffusion) models use, and language models don't (theirs
# are blk.N..., token_embd..., output...).
SD_NAMES = ("diffusion_model.", "first_stage_model.", "cond_stage_model.", "transformer_blocks.",
            "double_blocks.", "single_blocks.", "joint_blocks.", "noise_refiner.", "context_refiner.",
            "time_text_embed.", "img_in.", "txt_in.", "x_embedder.", "t_embedder.", "up_blocks.",
            "down_blocks.")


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


def value(f, t, size):
    """Reads one GGUF header value of type t; arrays are skipped (None), and so is text too
    long to look through (its length, a number, is returned)."""
    if t in SCALAR:
        fmt = "<" + SCALAR[t]
        return struct.unpack(fmt, read(f, struct.calcsize(fmt)))[0]
    if t == 8:
        raw = string(f, size, MAX_TEXT)
        return raw if isinstance(raw, int) else raw.decode("utf-8", "replace")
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
        align, strings, keys = 32, {}, set()
        for _ in range(n_kv):
            key = short_string(f, size, "key").decode("utf-8", "replace")
            t = u32(f)
            v = value(f, t, size)
            if key in keys:
                bad.append(f"the key {shown(key[:60])} appears twice")
            keys.add(key)
            if not key:
                bad.append("an empty key")
            if key == "general.alignment":
                if t != 4 or v <= 0 or v & (v - 1) or v > 65536:
                    bad.append(f"general.alignment is {v!r}, where llama.cpp needs a power of two (up to 65536)")
                else:
                    align = v
            elif isinstance(v, str):
                strings[key] = v
            elif t == 8:
                reasons.append(f"header text ({shown(key[:60])}): {v} bytes of it, more than this check reads through")
        # unsized: a tensor whose size can't be trusted, so where the data lies can't be worked out.
        ranges, unknown, misaligned, names, longest, unsized = [], set(), 0, set(), 0, False
        for _ in range(n_tensors):
            raw = short_string(f, size, "tensor name")
            tensor = raw.decode("utf-8", "replace")
            n_dims = u32(f)
            if n_dims * 8 > left(f, size):
                raise Malformed(f"a tensor with {n_dims} dimensions, more than the file holds")
            dims = [u64(f) for _ in range(n_dims)]
            t, offset = u32(f), u64(f)
            if tensor in names:
                bad.append(f"the tensor {shown(tensor[:60])} appears twice")
            names.add(tensor)
            longest = max(longest, len(raw))
            if len(raw) > MAX_NAME:
                bad.append(f"a tensor name longer than {MAX_NAME} bytes, llama.cpp's limit")
            if b"\0" in raw:
                bad.append("a tensor name with a zero byte in it, which llama.cpp refuses")
            if n_dims > MAX_DIMS:
                bad.append(f"a tensor with {n_dims} dimensions, where llama.cpp takes up to {MAX_DIMS}")
                unsized = True
            if any(d >= 1 << 63 for d in dims):
                bad.append("a negative dimension")
                unsized = True
            n = 1
            for d in dims:
                n *= d
            if n >= 1 << 63:
                bad.append("a tensor whose size overflows")
                unsized = True
            misaligned += offset % align != 0
            if t not in SIZES:
                if t < GGML_TYPE_COUNT:
                    bad.append(f"tensor type {t}, which llama.cpp has removed or never used")
                    unsized = True
                else:
                    unknown.add(t)
                continue
            per, nbytes = SIZES[t]
            if dims and dims[0] % per:
                bad.append(f"a tensor whose rows aren't whole blocks of its type ({t})")
                unsized = True
            if n // per * nbytes >= 1 << 64:
                bad.append("a tensor whose size overflows")
                unsized = True
            ranges.append((offset, offset + n // per * nbytes))
        header_end = f.tell()
        data_start = -(-header_end // align) * align
        DATA_START[path] = data_start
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
            if n > 0:
                f.seek(where)
                dirty += bool(f.read(n).strip(b"\0"))
        if dirty:
            reasons.append(f"padding that isn't zeros in {dirty} place{'s' * (dirty > 1)}")
    for key, text in strings.items():
        if key.startswith("tokenizer.chat_template"):
            reasons += [f"chat template ({shown(key[:60])}): {r}" for r in template_issues(text)]
        else:
            reasons += [f"header text ({shown(key[:60])}): {r}" for r in text_issues(text)]
    out = []
    image = any(part in n for n in names for part in SD_NAMES)
    for b in list(dict.fromkeys(bad))[:5]:
        out.append(f"malformed header (loaders have been attacked through this): {b}")
        if b.startswith("a tensor name longer") and image and longest <= SD_MAX_NAME:
            out.append(f"note: likely a false positive: it's an image model, and stable-diffusion.cpp takes "
                       f"names up to {SD_MAX_NAME} bytes (the longest here is {longest})")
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
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=no_repeats(repeats))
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
    meta = header.get("__metadata__", {})
    if not isinstance(meta, dict):
        bad.append("metadata that isn't a list of named texts, the one shape the format allows")
        meta = {"__metadata__": meta}
    for k, v in meta.items():
        if not isinstance(v, str):
            bad.append("metadata that isn't text, where the format allows only text")
            v = json.dumps(v)
        reasons += [f"metadata ({shown(k[:60])}): {r}" for r in text_issues(v)]
    data_len = size - 8 - n
    ranges, unknown = [], set()
    for name, t in header.items():
        if name == "__metadata__":
            continue
        try:
            begin, end = t["data_offsets"]
            dtype, shape = t["dtype"], t["shape"]
            if not (isinstance(begin, int) and isinstance(end, int) and 0 <= begin <= end):
                raise ValueError
        except (TypeError, KeyError, ValueError):
            raise Bad(f"tensor {shown(name)} has no proper place in the file")
        ranges.append((begin, end))
        if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            bad.append(f"tensor {shown(name[:60])} has a negative or non-number dimension")
            continue
        count = 1
        for d in shape:
            count *= d
        if count >= 1 << 63:
            bad.append(f"tensor {shown(name[:60])} has a size that overflows")
            continue
        if not isinstance(dtype, str) or dtype not in BITS:
            unknown.add(str(dtype)[:40])
            continue
        if count * BITS[dtype] % 8 == 0 and end - begin != count * BITS[dtype] // 8:
            reasons.append(f"tensor {shown(name)} takes {end - begin} bytes but its shape needs {count * BITS[dtype] // 8}")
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
    try:
        data = json.loads(text, object_pairs_hook=no_repeats(repeats))
    except ValueError:
        return ["not valid JSON"]
    except RecursionError:
        return ["JSON nested too deeply to read (thousands of levels, where real files have a few)"]
    reasons = []
    if repeats:
        reasons.append(f"keys that appear twice: {listed(sorted(set(repeats)))}")
    if isinstance(data, dict):
        # auto_map names Python code that Hugging Face's Python tools run (with remote code allowed):
        # "module.Class" means module.py next to the config, "owner/repo--module.Class" another
        # repository. Only code that is here, or that would be fetched, can run.
        refs = []
        for v in (data.get("auto_map") or {}).values() if isinstance(data.get("auto_map"), dict) else []:
            refs += [r for r in (v if isinstance(v, list) else [v]) if isinstance(r, str)]
        elsewhere = sorted({r for r in refs if "--" in r})
        here = sorted({r.split(".")[0] + ".py" for r in refs if "--" not in r
                       and os.path.isfile(os.path.join(os.path.dirname(path), r.split(".")[0] + ".py"))})
        if elsewhere:
            reasons.append(f"auto_map: points Hugging Face's Python tools at code in another repository ({elsewhere[:2]})")
        if here:
            reasons.append(f"auto_map: tells Hugging Face's Python tools to run {listed(here)}, which is in this folder")
        if "custom_pipelines" in data:
            reasons.append(f"custom_pipelines: tells Hugging Face's Python tools to run pipeline code ({json.dumps(data['custom_pipelines'])[:100]})")
        t = data.get("chat_template", "")
        if isinstance(t, list):
            t = "\n".join(x.get("template", "") for x in t if isinstance(x, dict))
        if isinstance(t, str):
            reasons += [f"chat template: {r}" for r in template_issues(t)]
        shards = data.get("weight_map")
        if os.path.basename(path).endswith(".index.json") and isinstance(shards, dict):
            folder = os.path.dirname(path)
            names = set(v for v in shards.values() if isinstance(v, str))
            odd = sorted(v for v in names if "/" in v or "\\" in v or v.startswith("."))
            missing = sorted(v for v in names - set(odd) if not os.path.isfile(os.path.join(folder, v)))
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
# looked for in the model data only. Programs and archives are looked for in the header too.
NOT_IN_HEADER = ("a script", "PowerShell text", "osascript text")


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
    """(path, [(what, where)], bytes read) for the things in DEEP found in one piece of a file,
    the first of each: from start to end, and a little past it, so nothing is missed where two
    pieces meet. data is where the file's header ends and its model data starts. tell, if given,
    is called with how far the reading has come."""
    path, start, end, data = job
    found, done = {}, set()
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
                tail, pos = buf[-OVERLAP:], pos + len(chunk)
                if tell:
                    tell(pos)
    except OSError as e:
        return path, [(f"couldn't be read through: {e}", -1)], end - start
    return path, list(found.items()), end - start


def run_deep(files, readers, status):
    """({path: [(what, where)]}, the number of readers used): files cut into pieces, read by as
    many readers as asked for and as there are pieces. files: (path, where its model data
    starts). status is told how far the reading has come."""
    jobs = [(p, a, min(a + PIECE, os.path.getsize(p)), data) for p, data in files
            for a in range(0, max(1, os.path.getsize(p)), PIECE)]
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
        for what, at in found:
            have = dict(out.setdefault(path, []))
            if what not in have or at < have[what]:
                out[path] = [(w, a) for w, a in out[path] if w != what] + [(what, at)]
    return {p: sorted(f, key=lambda x: x[1]) for p, f in out.items()}, readers


# ---------- the run ----------

def walk(paths):
    """Each file under the paths given. Links found on the way aren't followed into; a path
    given by name is, when it's a link to a folder (that's asking for the folder)."""
    for p in paths:
        if not os.path.isdir(p):
            yield p
            continue
        for root, dirs, names in os.walk(p):
            dirs.sort()
            for d in dirs:
                if os.path.islink(os.path.join(root, d)):
                    yield os.path.join(root, d)
            for n in sorted(names):
                yield os.path.join(root, n)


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
            if not (n.isdigit() and int(n) >= 1):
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

        seen = 0
        for path in walk(args):
            name = os.path.basename(path)
            seen += 1
            if status.live:
                status.say(status.look.paint("checking", CYAN) + f"  file {seen}", shown(short(os.path.abspath(path), root)))
            if name.endswith(".part"):
                parts += 1
                continue
            k = kind(name)
            if os.path.isdir(path):
                links += 1
                report.append((path, check_place(path) + ["a folder link: what's in it isn't checked (check it on its own)"]))
                continue
            if k is None:
                ext = os.path.splitext(name)[1].lower() or "(none)"
                skipped[ext] = skipped.get(ext, 0) + 1
                continue
            reasons, opened = [], False
            try:
                reasons = check_place(path)
                if os.path.islink(path) and path not in args:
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
                         f"{w}, at byte {at}"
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
    if skipped:
        kinds = ", ".join(f"{shown(e)} {n}" for e, n in sorted(skipped.items()))
        print(look.paint(f"  {count(sum(skipped.values()), 'other file')} left alone: {kinds}", DIM))
    if parts:
        print(look.paint(f"  {count(parts, 'unfinished download')} (.part) left alone", DIM))
    if links:
        print(look.paint(f"  {count(links, 'folder link')} not followed", DIM))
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
