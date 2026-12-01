"""Small, dependency-free helpers shared by the CLI and its clients."""

import codecs


class LineBuffer:
    """Decode a pipe incrementally, retaining incomplete UTF-8 and lines."""

    def __init__(self):
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""

    def feed(self, data: bytes, final: bool = False) -> list[str]:
        self.pending += self.decoder.decode(data, final=final)
        lines = self.pending.split("\n")
        self.pending = lines.pop()
        if final and self.pending:
            lines.append(self.pending)
            self.pending = ""
        return [line.rstrip("\r") for line in lines]
