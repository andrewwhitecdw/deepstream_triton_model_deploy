#!/bin/bash
set -e

# Basic syntax check of run.sh
bash -n run.sh

# Verify that the cleanup command is idempotent for a regular file
touch centerface.onnx
rm -f centerface.onnx
rm -f centerface.onnx
