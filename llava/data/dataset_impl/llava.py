import copy
import glob
import os
import random
from typing import Any, Dict, List, Optional

from llava.constants import DEFAULT_IMAGE_TOKEN
from llava.data.base import BaseDataset, local_load_or_hf_load
from llava.data.dataset_impl.utils import _remove_media_tokens
from llava.media import Image, Video, VGGTFeature, Mask, Depth, Points
from llava.utils import io, make_list

__all__ = ["LLaVADataset", "LLaVANextDataset", "LLaVANextVideoDataset"]


class LLaVADataset(BaseDataset):
    def __init__(self, data_path: str, media_dir: Optional[str] = None, vggt_dir: Optional[str] = None, pi3_dir: Optional[str] = None, depth_dir: Optional[str] = None, points_dir: Optional[str] = None, is_video=False, portion: Optional[float] = None, **kwargs) -> None:
        kwargs["data_path"] = data_path
        super().__init__(**kwargs)
        self.data_path = data_path
        self.media_dir = media_dir
        self.vggt_dir = vggt_dir
        self.pi3_dir = pi3_dir
        self.depth_dir = depth_dir
        self.points_dir = points_dir
        self.portion = portion
        self.instances = local_load_or_hf_load(self.data_path)
        if self.portion is not None:
            step = int(1 / self.portion)
            self.instances = self.instances[::step]
        print(f"loaded instances length: {len(self.instances)} from {data_path}")
        global_batch_size = kwargs.get("global_batch_size", None)
        self.is_video = is_video or any(["video" in instance for instance in self.instances])
        if self.is_video:
            self.normalize_points = True

        self.enable_dynamic_res = self.data_args.image_aspect_ratio == "dynamic" and not self.is_video
        self.enable_dynamic_res_s2 = self.data_args.image_aspect_ratio == "dynamic_s2" and not self.is_video

        if global_batch_size is not None:
            residual = global_batch_size - len(self.instances) % global_batch_size
            if residual != global_batch_size:
                if global_batch_size // len(self.instances) >= 2:
                    self.instances = self.instances * (global_batch_size // len(self.instances))
                    residual = global_batch_size - len(self.instances) % global_batch_size
                selected_elements = random.sample(range(len(self.instances)), residual)
                additional_instance = [self.instances[i] for i in selected_elements]
                self.instances.extend(additional_instance)

    def process(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        messages = copy.deepcopy(instance["conversations"])

        if self.depth_dir is None and not self.is_video:
            print(f"Depth directory is not set, should investigate!")

        # Extract media from the instance
        medias = []
        if "image" in instance:
            for image_path in make_list(instance["image"]):
                if instance.get("image_info", {}).get("K", None) is not None:
                    K = instance.get("image_info", {}).get("K", None)
                    medias.append(Image(os.path.join(self.media_dir, image_path), K=K))
                else:
                    medias.append(Image(os.path.join(self.media_dir, image_path)))

                if self.data_args.enable_points and self.depth_dir is not None:
                    image_path_without_extension = os.path.splitext(image_path)[0]
                    medias.append(Depth(os.path.join(self.depth_dir, f"{image_path_without_extension}.png")))

            if self.data_args.max_num_images is not None:
                raise NotImplementedError("max_num_images not supported for points")
                medias = medias[: min(self.data_args.max_num_images, len(medias))]


        # NOTE(ligeng): quick workaround for idefics2_sft
        if "images" in instance:
            for image_path in make_list(instance["images"]):
                medias.append(Image(os.path.join(self.media_dir, image_path)))

                if self.data_args.enable_points and self.depth_dir is not None:
                    image_path_without_extension = os.path.splitext(image_path)[0]
                    medias.append(Depth(os.path.join(self.depth_dir, f"{image_path_without_extension}.png")))

            if self.data_args.max_num_images is not None:
                raise NotImplementedError("max_num_images not supported for points")
                medias = medias[: min(self.data_args.max_num_images, len(medias))]
        
        if self.data_args.enable_points and self.points_dir is not None:
            # if "image" in instance or "images" in instance:
            #     image_list = make_list(instance.get("image", instance.get("images")))
            #     points_path = None

            #     if len(image_list) == 1:
            #         image_subpath = os.path.splitext(image_list[0])[0]
            #         points_path = os.path.join(self.points_dir, f"{image_subpath}.pkl.zst")
            #     elif len(image_list) > 1 and "id" in instance:
            #         points_path = os.path.join(self.points_dir, f"{instance['id']}.pkl.zst")

            #     # Try primary vggt_path if defined
            #     if points_path and os.path.isfile(points_path):
            #         medias.append(Points(points_path))
            #     else:
            #         print(f"Points file {points_path} does not exist, skip adding points to this instance")

            if "video" in instance:
                video_list = make_list(instance["video"])
                for video_path in video_list:
                    points_path = os.path.join(self.points_dir, f"{os.path.splitext(video_path)[0]}.pkl.zst")
                    if os.path.isfile(points_path):
                        # print(f"Adding points from video dataset{points_path}")
                        medias.append(Points(points_path))
                    else:
                        raise ValueError(f"Points file {points_path} does not exist, skip adding points to this instance")

            else:
                pass  # No image key, do nothing

        if self.data_args.enable_depth and self.depth_dir is not None:
            if "image" in instance:
                image_list = make_list(instance["image"])
                if self.data_args.max_num_images is not None:
                    image_list = image_list[: min(self.data_args.max_num_images, len(image_list))]
            if "images" in instance:
                image_list = make_list(instance["images"])
                if self.data_args.max_num_images is not None:
                    image_list = image_list[: min(self.data_args.max_num_images, len(image_list))]
            if len(image_list) > 0:
                for image_path in image_list:
                    depth_path = os.path.join(self.depth_dir, os.path.splitext(image_path)[0] + ".png")
                    medias.append(Depth(depth_path))

        if "video" in instance:
            for video_path in make_list(instance["video"]):
                medias.append(Video(os.path.join(self.media_dir, video_path)))

        # NOTE(rvila): dataset contains region input, select one modality here
        if "rle" in instance or "segmentation" in instance or "bbox" in instance:
            region_modality_list = [_ for _ in ["rle", "segmentation", "bbox"] if _ in instance.keys()]
            region_modality = random.choice(region_modality_list)
            if len(instance[region_modality]) > 0:
                medias.append(Mask(region_modality, instance[region_modality]))
        
        # NOTE(rvila): supporting vggt feature distillation
        if self.data_args.enable_vggt_feature and (self.vggt_dir is not None or self.pi3_dir is not None):

            if self.data_args.feature_type == "pi3":
                feature_dir = self.pi3_dir
            else:
                feature_dir = self.vggt_dir

            if "image" in instance or "images" in instance:
                image_list = make_list(instance.get("image", instance.get("images")))
                vggt_path = None

                if len(image_list) == 1:
                    image_subpath = os.path.splitext(image_list[0])[0]
                    vggt_path = os.path.join(feature_dir, f"{image_subpath}.pkl.zst")
                elif len(image_list) > 1 and "id" in instance:
                    vggt_path = os.path.join(feature_dir, f"{instance['id']}.pkl.zst")

                # Try primary vggt_path if defined
                if vggt_path and os.path.isfile(vggt_path):
                    medias.append(VGGTFeature(vggt_path))
                    # print(f"\033[92mAdded VGGT feature from {vggt_path}\033[0m")
                # Fallback to using instance id if available
                elif "id" in instance:
                    fallback_path = os.path.join(feature_dir, f"{instance['id']}.pkl.zst")
                    if os.path.isfile(fallback_path):
                        medias.append(VGGTFeature(fallback_path))
                    else:
                        print(f"VGGT feature file {vggt_path} / {fallback_path} does not exist, skip adding VGGT feature to this instance")
                        pass
                        # 
            else:
                pass  # No image key, do nothing

        # Remove media tokens from messages
        for message in messages:
            message["value"] = _remove_media_tokens(message["value"])

        # Add media to the beginning of the first message
        if messages[0]["from"] == "human":
            messages[0]["value"] = medias + [messages[0]["value"]]
        else:
            raise ValueError(f"First message is not from human: {messages}")

        # print(messages); input()
        return messages


class LLaVANextDataset(BaseDataset):
    def __init__(self, data_path: str, media_dir: str, is_video=False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.data_path = data_path
        self.media_dir = media_dir
        self.instances = local_load_or_hf_load(self.data_path)
        self.is_video = is_video or any(["video" in instance for instance in self.instances])
        self.enable_dynamic_res = self.data_args.image_aspect_ratio == "dynamic" and not self.is_video
        self.enable_dynamic_res_s2 = self.data_args.image_aspect_ratio == "dynamic_s2" and not self.is_video

    def process(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        datasource = instance.get("datasource", None)
        messages = instance["conversations"]

        if "image" in instance:
            img_list = []
            for img_path in instance["image"]:
                img_list.append(Image(os.path.join(self.media_dir, img_path)))

            # replace all <image> tokens in the messages
            for idx1, msg in enumerate(messages):
                # value = messages[0]["value"]
                value = messages[idx1]["value"]
                img_tok_len = len(DEFAULT_IMAGE_TOKEN)
                new_value = []

                while value.find(DEFAULT_IMAGE_TOKEN) >= 0:  # still has <image>
                    idx = value.find(DEFAULT_IMAGE_TOKEN)
                    if idx > 0:
                        new_value.append(value[:idx])
                    new_value.append(img_list.pop(0))
                    value = value[idx + img_tok_len :]
                new_value.append(value)
                messages[idx1]["value"] = new_value

                # FIXME(ligeng): this is an interesting bug... if we feed [{"from": "gpt"}, {"from": "user"}] to the model, it will throw errors.
                if datasource == "twitter_post":
                    # warnings.warn(f"{index} {datasource} enforcing the role for twitter_post datasource")
                    role = "human" if idx1 % 2 == 0 else "gpt"
                    messages[idx1]["from"] = role

            assert (
                len(img_list) == 0
            ), f"#Num of <images> does not match the number of images in the instance. {instance}"
        return messages


class LLaVANextVideoDataset(BaseDataset):
    def __init__(self, data_path: str, media_dir: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.data_path = data_path
        self.media_dir = media_dir
        self.instances = local_load_or_hf_load(self.data_path)

    def process(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        messages = instance["conversations"]

        if "video" in instance:
            img_flist = glob.glob(os.path.join(self.media_dir, instance["video"]) + "/*.jpeg")
            vpath = os.path.join(self.media_dir, instance["video"])

            assert len(img_flist) > 0, f"no images found in {vpath}"
            value = messages[0]["value"]
            img_list = [Image(img_path) for img_path in img_flist]
            new_value = [*img_list, value.replace(DEFAULT_IMAGE_TOKEN, "").strip()]
            messages[0]["value"] = new_value
        return messages
