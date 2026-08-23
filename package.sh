#!/usr/bin/env bash
# Builds (unless --skip-build) and packages ask-me into a single zip that can
# be copied to another machine and run with ./start.sh --skip-build.
#
# The zip preserves the same relative layout start.sh expects:
#   ask-me-<version>.zip
#     start.sh
#     target/ask-me-<version>.jar
#     models/...
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$SCRIPT_DIR"

VERSION="$(awk '/<parent>/{p=1} /<\/parent>/{p=0; next} !p && /<version>/{gsub(/.*<version>|<\/version>.*/, ""); print; exit}' pom.xml)"
JAR="target/ask-me-${VERSION}.jar"
OUT="ask-me-${VERSION}.zip"
SKIP_BUILD=false

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=true ;;
    *)
      echo "Error: unknown argument '$arg'" >&2
      exit 1
      ;;
  esac
done

if [ "$SKIP_BUILD" = false ]; then
  if ! command -v mvn >/dev/null 2>&1; then
    echo "Error: no 'mvn' on PATH, and --skip-build wasn't given." >&2
    exit 1
  fi
  echo "Building (mvn package -DskipTests) ..."
  mvn -q -B -DskipTests package
elif [ ! -f "$JAR" ]; then
  echo "Error: --skip-build given but $JAR doesn't exist yet. Run without --skip-build first." >&2
  exit 1
fi

if [ ! -d models ] || [ -z "$(ls -A models 2>/dev/null)" ]; then
  echo "Error: models/ is missing or empty. Run ./start.sh once first so models are downloaded." >&2
  exit 1
fi

if ! command -v zip >/dev/null 2>&1; then
  echo "Error: no 'zip' on PATH." >&2
  exit 1
fi

rm -f "$OUT"
echo "Packaging $OUT ..."
zip -q -r "$OUT" start.sh "$JAR" models

echo "Done: $SCRIPT_DIR/$OUT ($(du -h "$OUT" | cut -f1))"
