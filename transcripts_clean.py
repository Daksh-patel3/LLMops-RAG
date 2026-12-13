from pathlib import Path
import re

# HH:MM:SS.mmm or HH:MM:SS,mmm --> ..., optionally followed by cue settings
TIMESTAMP_PATTERN = re.compile(
    r"^\d{2}:\d{2}:\d{2}[.,]\d{3}\s+-->\s+\d{2}:\d{2}:\d{2}[.,]\d{3}.*$"
)
CUE_NUMBER_PATTERN = re.compile(r"^\d+$")


def clean_transcript_text(transcript: str) -> str:
    """Remove timestamps, cue numbers and headers; keep only spoken text."""
    cleaned_lines = []
    for line in transcript.splitlines():
        stripped = line.strip()
        if (
            not stripped
            or stripped == "WEBVTT"
            or TIMESTAMP_PATTERN.match(stripped)
            or CUE_NUMBER_PATTERN.match(stripped)
        ):
            continue
        cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines)


def load_and_clean_transcripts(original_dir: Path | str, new_dir: Path | str) -> int:
    original_path = Path(original_dir)
    new_path = Path(new_dir)

    if not original_path.is_dir():
        raise FileNotFoundError(f"Input folder not found: {original_path}")

    new_path.mkdir(parents=True, exist_ok=True)

    count = 0
    for transcript_path in original_path.glob("*.txt"):
        content = transcript_path.read_text(encoding="utf-8")
        cleaned = clean_transcript_text(content)
        (new_path / transcript_path.name).write_text(cleaned, encoding="utf-8")
        count += 1

    print(f"Cleaned {count} file(s) -> {new_path}")
    return count


if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parent  # script lives in the repo root

    load_and_clean_transcripts(
        REPO_ROOT / "transcripts",
        REPO_ROOT / "data" / "processed",
    )