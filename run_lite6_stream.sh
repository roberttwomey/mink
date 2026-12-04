#!/bin/bash
cd "$(dirname "$0")" && source .venv/bin/activate && exec mjpython examples/arm_lite6_stream.py "${@:-192.168.4.16}"
