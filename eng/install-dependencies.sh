#!/bin/sh

set -e

os="$(echo "$1" | tr "[:upper:]" "[:lower:]")"

if [ -z "$os" ]; then
    . "$(dirname "$0")"/common/native/init-os-and-arch.sh
fi

if [ "$os" = "linux" ]; then
    if [ -e /etc/os-release ]; then
        . /etc/os-release
    fi

    if [ "$ID" = "rhel" ] || [ "$ID" = "centos" ] || [ "$ID" = "azurelinux" ]; then
        echo "warning: libomp was not installed automatically for $ID. Install it manually before building ML.NET." >&2
    fi
fi

# Use the runner's Python rather than building and linking another copy on Intel macOS.
# Remove this workaround once the Python check from dotnet/arcade#17901 flows here.
if [ "$os" = "osx" ] && [ "${TF_BUILD:-}" = "True" ] &&
    command -v python3 >/dev/null 2>&1 && [ "$(brew --prefix)" = "/usr/local" ]; then
    export HOMEBREW_BUNDLE_BREW_SKIP="${HOMEBREW_BUNDLE_BREW_SKIP:+$HOMEBREW_BUNDLE_BREW_SKIP }python3"
fi

"$(dirname "$0")"/common/native/install-dependencies.sh "$os"

case "$os" in
    linux)
        if [ "$ID" = "debian" ] || [ "$ID_LIKE" = "debian" ]; then
            apt install -y libomp-dev
        elif [ "$ID" = "fedora" ]; then
            dnf install -y libomp-devel
        elif [ "$ID" = "amzn" ]; then
            dnf install -y libomp-devel
        elif [ "$ID" = "alpine" ]; then
            apk add openmp-dev
        fi
        ;;

    osx|maccatalyst|ios|iossimulator|tvos|tvossimulator)
        brew install libomp
        brew link libomp --force
        ;;
esac
