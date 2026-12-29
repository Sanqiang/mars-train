#!/usr/bin/env bash
# Keeps the free machine from being stopped as idle: two lines a minute, in a terminal that a browser page shows.
while true; do date '+%F %T keepalive'; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; sleep 60; done
