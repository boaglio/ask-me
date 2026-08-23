#!/usr/bin/env bash
# Builds (unless --skip-build) and runs ask-me.
#
# Always cd's to this script's own directory first - running the jar from
# some other working directory is exactly what causes ask-me.log to be
# written somewhere other than where you'd expect (see logback-spring.xml
# and RfcQaService.init()'s startup log line for the resolved path).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$SCRIPT_DIR"

JAR="target/ask-me-0.1.0.jar"
SKIP_BUILD=false
EXTRA_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=true ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
done

if ! command -v java >/dev/null 2>&1; then
  echo "Error: no 'java' on PATH. Requires Java 21+ (built and tested against Java 25)." >&2
  exit 1
fi

JAVA_VERSION="$(java -version 2>&1 | head -1 | grep -oE '"[0-9]+' | tr -d '"')"
if [ -n "$JAVA_VERSION" ] && [ "$JAVA_VERSION" -lt 21 ]; then
  echo "Error: Java $JAVA_VERSION detected, but this needs Java 21+." >&2
  exit 1
fi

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

echo "Starting ask-me from $SCRIPT_DIR"
echo "  (first run downloads the model into ./models/ - can take a while; fully offline after that)"
echo "  UI:  http://localhost:8080/"
echo "  Log: $SCRIPT_DIR/ask-me.log"
echo

exec java -Xmx384m --add-modules jdk.incubator.vector -jar "$JAR" "${EXTRA_ARGS[@]}"
