"""Create an untracked Compose configuration with random local credentials."""
from pathlib import Path
from secrets import token_hex


if __name__ == "__main__":
    template = Path(__file__).resolve().parent.parent / ".env.example"
    values = template.read_text(encoding="utf-8")
    for key in ("MYSQL_ROOT_PASSWORD", "MYSQL_PASSWORD", "TOOLS_KEY"):
        values = values.replace(f"{key}=\n", f"{key}={token_hex(24)}\n")
    try:
        with Path(".env").open("x", encoding="utf-8") as out:
            out.write(values)
    except FileExistsError:
        raise SystemExit("Existing .env preserved. Edit it directly.")
    print("Wrote .env. Keep this file private.")
