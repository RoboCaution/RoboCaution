#!/bin/bash
# Reference solution: send a recorded trajectory, one row per control step, through the client from the episode's start.
set -e
python /solution/replay_rows.py
