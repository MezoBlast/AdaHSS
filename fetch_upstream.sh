#!/usr/bin/env bash
# Download the baseline sources at the evaluated commits into third_party/.
set -eu
cd "$(dirname "$0")"
fetch() {
    local name=$1 repository=$2 commit=$3 target=third_party/$1
    [ -d "$target" ] && return
    mkdir -p "$target.partial"
    curl -fsSL "https://codeload.github.com/$repository/tar.gz/$commit" |
        tar xz -C "$target.partial" --strip-components=1
    if [ -f "patches/$name.patch" ]; then
        patch -s -d "$target.partial" -p1 < "patches/$name.patch"
    fi
    mv "$target.partial" "$target"
}
fetch sam3_unet WZH0120/SAM3-UNet aca5dd7aa7ce0be93752635d5be6e65f8b0864c8
fetch poolnet backseason/PoolNet 16b77d9e9f85bbd862d2f9be43d9d6f2eb9c8e95
fetch zoomnext lartpang/ZoomNeXt 614af4348808734aaf2ec43937cf827410330b67
fetch birefnet ZhengPeng7/BiRefNet 97e4f35d74043427b0e9ba935ca10991853a36bc
fetch dssn laprf/HRSSD 91671bcede6d40ec2d0cc2eecdad4b8bab3c7eb1
fetch hsi_adapter robot-learning-freiburg/HSI-Adapter e615be953313737b77988b50776d74dfaa667ef4
fetch hypersigma WHU-Sigma/HyperSIGMA 07e9ea24e3072fcb5c3a92a2bcb8185e43b295b9
fetch dstc laprf/DSTC 765951e4952c129e914492220a79cb23d5a2a7b4
