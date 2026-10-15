# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os


def filter_videos(video_json_path, video_output_json_path, video_dir):
    with open(video_json_path) as source:
        video_json = json.load(source)

    output_list = []
    for processed_files, video in enumerate(video_json):
        print(f"Processing {processed_files} files")
        if "video" in video:
            path = os.path.join(video_dir, video["video"])
        else:
            path = os.path.join(video_dir, video["id"] + ".mp4")
        if os.path.isfile(path) and os.path.getsize(path) > 100 * 1024:
            output_list.append(video)
    print(f"Num original videos: {len(video_json)}")
    print(f"Num new videos: {len(output_list)}")

    with open(video_output_json_path, "w") as output:
        json.dump(output_list, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Keep videos whose files are larger than 100 KiB.")
    parser.add_argument("--input", required=True, help="Input video annotation JSON")
    parser.add_argument("--output", required=True, help="Destination for the filtered annotation JSON")
    parser.add_argument("--video-dir", required=True, help="Directory containing the video files")
    args = parser.parse_args()
    filter_videos(args.input, args.output, args.video_dir)
