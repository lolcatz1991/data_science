#!/usr/bin/env bash
# Extract plain text from a learning source (YouTube / PDF / web page / local file).
# Usage: fetch_source.sh <source> [out.txt]
# Every network step has a timeout; failures are non-fatal and leave a hint in the output.
set -uo pipefail
SRC="${1:?usage: fetch_source.sh <source> [out]}"
if [ -n "${2:-}" ]; then exec > "$2"; fi

yt_id() {
  python3 - "$1" <<'PY'
import sys, re, urllib.parse as u
s = sys.argv[1]; p = u.urlparse(s)
if p.hostname and "youtu.be" in p.hostname:
    print(p.path.strip("/").split("/")[0]); sys.exit()
q = u.parse_qs(p.query).get("v")
if q:
    print(q[0]); sys.exit()
m = re.search(r"/(shorts|embed|live)/([\w-]{11})", s)
print(m.group(2) if m else s)
PY
}

case "$SRC" in
  *youtube.com/*|*youtu.be/*)
    ID="$(yt_id "$SRC")"
    {
      echo "VIDEO_ID: $ID"
      timeout 45 uvx --quiet --from yt-dlp yt-dlp --skip-download --no-playlist \
        --print "TITLE: %(title)s" --print "CHANNEL: %(channel)s" --print "CHAPTERS: %(chapters)s" \
        --print "DESCRIPTION: %(description)s" "https://www.youtube.com/watch?v=$ID" 2>/dev/null \
        || echo "(metadata unavailable)"
      echo; echo "TRANSCRIPT:"
      timeout 60 uvx --quiet --from youtube-transcript-api youtube_transcript_api "$ID" \
        --languages en en-US en-GB da de --format text 2>/dev/null | tr '\n' ' ' | fold -s -w 120 \
        || echo "(transcript unavailable - ask the user for a summary or build from the title)"
      echo
    }
    ;;
  *.pdf|*.PDF)
    if [[ "$SRC" == http* ]]; then
      timeout 60 curl -sL "$SRC" -o /tmp/_lesson_src.pdf; SRC=/tmp/_lesson_src.pdf
    fi
    pdftotext -layout "$SRC" - 2>/dev/null || timeout 90 uvx --quiet --from pypdf python -c \
      "import sys,pypdf;print('\n'.join(p.extract_text() or '' for p in pypdf.PdfReader(sys.argv[1]).pages))" \
      "$SRC"
    ;;
  http*)
    timeout 60 uvx --quiet --from trafilatura trafilatura --markdown --with-metadata -u "$SRC" \
      || echo "(fetch failed - fall back to the WebFetch tool)"
    ;;
  *) cat "$SRC" ;;
esac
