"""Read selected COPY tables from a custom pg_dump without restoring a database."""

import re
import subprocess
import tempfile

COPY = re.compile(r'^COPY public\.([a-z_]+) \((.*?)\) FROM stdin;$')
ALLOWED_TABLES = {"ambiguity_recordings", "ambiguity_study_documents"}


def unescape_copy(value):
    if value == r"\N":
        return None
    # COPY escaping operates on bytes. Decoding each octal byte as Unicode would
    # corrupt multibyte UTF-8 strings.
    source = value.encode("utf-8")
    out = bytearray()
    i = 0
    escapes = {98: 8, 102: 12, 110: 10, 114: 13, 116: 9, 118: 11}
    while i < len(source):
        if source[i] != 92:
            out.append(source[i])
            i += 1
            continue
        i += 1
        if i >= len(source):
            raise ValueError("Truncated COPY escape")
        char = source[i]
        if 48 <= char <= 55:
            end = i + 1
            while end < min(i + 3, len(source)) and 48 <= source[end] <= 55:
                end += 1
            out.append(int(source[i:end], 8))
            i = end
        elif char == 120:
            end = i + 1
            while end < min(i + 3, len(source)) and source[end] in b"0123456789abcdefABCDEF":
                end += 1
            if end == i + 1:
                out.append(char)
                i += 1
            else:
                out.append(int(source[i + 1:end], 16))
                i = end
        else:
            out.append(escapes.get(char, char))
            i += 1
    return out.decode("utf-8")


def copy_rows(lines):
    table, columns = None, None
    for line in lines:
        line = line.rstrip("\n")
        if table is None:
            match = COPY.match(line)
            if match:
                table, names = match.groups()
                if table not in ALLOWED_TABLES:
                    raise ValueError("Unexpected table in selected dump")
                columns = names.split(", ")
            continue
        if line == r"\.":
            table, columns = None, None
            continue
        values = line.split("\t")
        if len(values) != len(columns):
            raise ValueError("COPY column count mismatch")
        # Admin payloads are discarded without decoding or parsing their JSON.
        if table == "ambiguity_study_documents":
            if unescape_copy(values[columns.index("kind")]) != "session":
                continue
        yield table, dict(zip(columns, map(unescape_copy, values)))
    if table is not None:
        raise ValueError("Truncated COPY table")


def dump_rows(path, pg_restore="pg_restore"):
    args = [pg_restore, "--data-only", "--no-owner", "--no-privileges"]
    for table in sorted(ALLOWED_TABLES):
        args += ["--table", table]
    args += ["--file=-", str(path)]
    # Do not print database errors that might contain private values.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=errors,
                                   text=True, encoding="utf-8")
        try:
            yield from copy_rows(process.stdout)
            if process.wait() != 0:
                raise RuntimeError("pg_restore failed; check dump integrity and tool version")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                process.wait()
